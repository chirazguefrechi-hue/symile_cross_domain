"""Shared data, encoders and Symile pretraining; cardiac fine-tuning utilities."""
import sys
for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass
import json
import math
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import warnings
from tqdm import tqdm

def safe_torch_save(obj, path, max_retries=3, retry_delay=2.0):
    import time
    tmp_path = f"{path}.tmp"
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            torch.save(obj, tmp_path)
            os.replace(tmp_path, path)
            return
        except Exception as e:
            last_err = e
            print(f"   ⚠️  Échec sauvegarde ({attempt}/{max_retries}) : {e}")
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            time.sleep(retry_delay)
    raise RuntimeError(
        f"❌ Échec de sauvegarde définitif après {max_retries} tentatives "
        f"vers {path}. Vérifier : espace disque disponible, synchronisation "
        f"OneDrive sur ce dossier (Downloads est souvent synchronisé par "
        f"défaut sur Windows), et antivirus/scan temps réel. Dernière "
        f"erreur : {last_err}"
    ) from last_err

def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
warnings.filterwarnings('ignore')

from config import DATA_ROOT
BASE_NPY = os.path.join(DATA_ROOT, "data_npy")
BASE_CSV = DATA_ROOT

PATH_IMG_TRAIN  = rf"{BASE_NPY}\train\cxr_train.npy"
PATH_IMG_VAL    = rf"{BASE_NPY}\val\cxr_val.npy"
PATH_LABS_TRAIN = rf"{BASE_NPY}\train\labs_percentiles_train.npy"
PATH_LABS_VAL   = rf"{BASE_NPY}\val\labs_percentiles_val.npy"
PATH_ECG_TRAIN  = rf"{BASE_NPY}\train\ecg_train.npy"
PATH_ECG_VAL    = rf"{BASE_NPY}\val\ecg_val.npy"
PATH_HADM_TRAIN = rf"{BASE_NPY}\train\hadm_id_train.npy"
PATH_HADM_VAL   = rf"{BASE_NPY}\val\hadm_id_val.npy"

PATH_SYMILE_CSV = rf"{BASE_CSV}\symile_mimic_data.csv"

PATH_LABELS_CSV = rf"{BASE_CSV}\labels.csv"

PATH_EXCLUDED_HADM = rf"{BASE_CSV}\hadm_id_a_exclure.csv"
PATH_LAB_MEANS_OUT = os.path.join(BASE_CSV, "v15", "lab_means_train_v15.npy")

EXPECTED_DROPPED = {"train": 342, "val": 19}
EXPECTED_KEPT    = {"train": 9658, "val": 731}

MODEL_SAVE_DIR = os.path.join(BASE_CSV, "v15")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

MODEL_PRETRAIN_PATH  = rf"{MODEL_SAVE_DIR}\model_pretrain_symile_v15.pth"
MODEL_TRIMODAL_PATH  = rf"{MODEL_SAVE_DIR}\model_trimodal_concat_cardiac_best_v15.pth"
MODEL_CXRONLY_PATH   = rf"{MODEL_SAVE_DIR}\model_cxr_only_cardiac_best_v15.pth"
MODEL_LABONLY_PATH   = rf"{MODEL_SAVE_DIR}\model_lab_only_cardiac_best_v15.pth"
MODEL_BIMOD_LAB_PATH = rf"{MODEL_SAVE_DIR}\model_bimodal_cxrlab_cardiac_best_v15.pth"
MODEL_BIMOD_ECG_PATH = rf"{MODEL_SAVE_DIR}\model_bimodal_cxrecg_cardiac_best_v15.pth"
MODEL_ECGONLY_PATH   = rf"{MODEL_SAVE_DIR}\model_ecg_only_cardiac_best_v15.pth"
RESULTS_SAVE_PATH    = rf"{MODEL_SAVE_DIR}\results_symile_cardiac_val_v15.json"

TASK_LABELS = ["HF", "AF", "IHD"]
N_LABELS = len(TASK_LABELS)

EMB_DIM   = 256
LAB_DIM   = 50
LAB_INPUT = 100
ECG_LEADS = 12
ECG_LEN   = 5000

PRETRAIN          = True
PRETRAIN_ONLY     = True
PRETRAIN_EPOCHS   = 80
PRETRAIN_BATCH    = 280
PRETRAIN_LR       = 1e-3
WEIGHT_DECAY_PT   = 1e-1
LOG_TAU_INIT      = -3.0
PROJ_DIM          = 8192
PRETRAIN_PATIENCE = 10

BATCH_SIZE    = 64
EPOCHS        = 50
PATIENCE      = 20
WARMUP_EPOCHS = 3

SKIP_PRETRAIN_IF_EXISTS = False
CXR_ONLY_USES_PRETRAIN  = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.10)),
])

def _to_binary(series, name):
    if series.dtype == bool:
        out = series.astype(int)
    elif series.dtype == object:
        out = series.astype(str).str.strip().str.lower().map(
            {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    else:
        out = (series.astype(float) > 0).astype(int)
    assert out.notna().all(), f"Valeurs non interprétables dans la colonne '{name}'"
    return out.astype(int)

def missingness_path(labs_path):
    d, f = os.path.split(str(labs_path))
    assert "labs_percentiles" in f, f"nom inattendu : {f}"
    return os.path.join(d, f.replace("labs_percentiles", "labs_missingness"))

def load_missingness(labs_path, expected_shape):
    p = missingness_path(labs_path)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"Fichier de valeurs manquantes introuvable : {p}\n"
            f"Adapter missingness_path() au nom réel du fichier dans data_npy.")
    m = np.load(p, mmap_mode="r")
    assert m.shape == tuple(expected_shape), f"forme {m.shape} ≠ {expected_shape} ({p})"
    sample = np.asarray(m[: min(len(m), 2000)])
    assert set(np.unique(sample)).issubset({0, 1, 0.0, 1.0, True, False}), \
        f"valeurs non binaires dans {p}"
    return m

class TrimodalDataset(Dataset):

    def __init__(self, npy_img, npy_labs, npy_ecg, npy_hadm,
                 csv_path, labels_csv_path, split="train", augment=False,
                 lab_percentile_means=None):
        self.augment = augment
        self.split   = split

        self.images   = np.load(npy_img,  mmap_mode='r')
        self.labs_npy = np.load(npy_labs, mmap_mode='r')
        self.ecg_npy  = np.load(npy_ecg,  mmap_mode='r')
        self.miss_npy = load_missingness(npy_labs, self.labs_npy.shape)
        hadm_ids      = np.load(npy_hadm).astype(np.int64)

        print(f"   🔍 ECG shape : {self.ecg_npy.shape}")
        assert self.labs_npy.shape[1] == LAB_DIM
        assert (len(hadm_ids) == self.images.shape[0]
                == self.labs_npy.shape[0] == self.ecg_npy.shape[0]), \
            "Nombre de lignes incohérent entre CXR / labs / ECG / hadm_id"

        df = pd.read_csv(csv_path, low_memory=False)
        assert {'hadm_id', 'subject_id'} <= set(df.columns), \
            f"{csv_path} doit contenir hadm_id et subject_id"
        df['hadm_id'] = df['hadm_id'].astype(np.int64)
        meta = df[['hadm_id', 'subject_id']].drop_duplicates('hadm_id')

        df_labels = pd.read_csv(labels_csv_path, low_memory=False)
        assert 'hadm_id' in df_labels.columns, f"hadm_id absent de {labels_csv_path}"
        df_labels['hadm_id'] = df_labels['hadm_id'].astype(np.int64)
        assert df_labels['hadm_id'].is_unique, "hadm_id dupliqués dans labels.csv"
        for col in TASK_LABELS:
            assert col in df_labels.columns, (
                f"Colonne '{col}' absente de {labels_csv_path} — vérifier que "
                f"labels.csv a bien été régénéré pour la tâche cardiaque.")
            df_labels[col] = _to_binary(df_labels[col], col)

        if PATH_EXCLUDED_HADM:
            assert os.path.exists(PATH_EXCLUDED_HADM), f"❌ Liste d'exclusion introuvable : {PATH_EXCLUDED_HADM}"
            excluded = set(pd.read_csv(PATH_EXCLUDED_HADM)['hadm_id'].astype(np.int64))
            leak = excluded & set(df_labels['hadm_id'])
            assert not leak, (f"❌ {len(leak)} admissions exclues figurent encore "
                              f"dans {labels_csv_path}")

        table = meta.merge(df_labels[['hadm_id'] + TASK_LABELS],
                           on='hadm_id', how='inner').set_index('hadm_id')

        keep = np.isin(hadm_ids, table.index.values)
        self.valid_indices = np.where(keep)[0]
        self.n_dropped     = int((~keep).sum())

        sel = table.loc[hadm_ids[self.valid_indices]]
        self.hadm_ids    = hadm_ids[self.valid_indices]
        self.labels      = sel[TASK_LABELS].to_numpy(dtype=np.float32)
        self.subject_ids = sel['subject_id'].to_numpy().astype(np.int64)
        assert len(np.unique(self.hadm_ids)) == len(self.hadm_ids), \
            f"[{split}] hadm_id dupliqués dans le split"

        obs = np.asarray(self.miss_npy[self.valid_indices], dtype=np.float32)
        frac_obs = float(obs.mean())
        print(f"   [{split}] labos observés : {frac_obs*100:.1f} % "
              f"(manquants : {(1-frac_obs)*100:.1f} %)")
        assert 0.0 < frac_obs < 1.0, \
            f"[{split}] masque de présence constant ({frac_obs:.3f}) : vérifier labs_missingness"
        if lab_percentile_means is None:
            lab_kept = np.asarray(self.labs_npy[self.valid_indices], dtype=np.float32)
            n_obs = obs.sum(axis=0)
            assert (n_obs > 0).all(), "un examen n'est jamais observé dans le train"
            self.lab_means = ((lab_kept * obs).sum(axis=0) / n_obs).astype(np.float32)
        else:
            self.lab_means = lab_percentile_means

        n = len(self.labels)
        print(f"   [{split}] ✅ {n:,} admissions retenues | "
              f"{self.n_dropped:,} lignes NPY écartées (absentes de labels.csv)")
        exp_drop = EXPECTED_DROPPED.get(split)
        exp_keep = EXPECTED_KEPT.get(split)
        if exp_drop is not None and self.n_dropped != exp_drop:
            raise AssertionError(f"[{split}] écartées = {self.n_dropped} (attendu {exp_drop}) "
                                 f"— vérifier labels.csv")
        if exp_keep is not None and n != exp_keep:
            raise AssertionError(f"[{split}] retenues = {n} (attendu {exp_keep}) "
                                 f"— vérifier labels.csv")
        prevalences = self.labels.mean(axis=0)
        for i, name in enumerate(TASK_LABELS):
            n_pos = int(self.labels[:, i].sum())
            print(f"      {name:6s} {prevalences[i]*100:5.1f}%  (n_pos={n_pos:5d})")

    def _load_cxr(self, npy_idx):
        img = torch.from_numpy(self.images[npy_idx].astype(np.float32))
        if img.dim() == 2:
            img = img.unsqueeze(0).repeat(3, 1, 1)
        elif img.dim() == 3 and img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.dim() == 3 and img.shape[0] not in [1, 3]:
            img = img.permute(2, 0, 1)
            if img.shape[0] == 1:
                img = img.repeat(3, 1, 1)
        if img.max() > 10.0:
            img  = img / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img  = (img - mean) / std
        if self.augment:
            img = TRAIN_TRANSFORMS(img)
        return img

    def _load_lab(self, npy_idx):

        if getattr(self, "miss_npy", None) is None:
            src = getattr(self.labs_npy, "filename", None)
            assert src, "miss_npy absent : charger labs_percentiles avec mmap_mode='r'"
            self.miss_npy = load_missingness(str(src), self.labs_npy.shape)
        raw = self.labs_npy[npy_idx].astype(np.float32)
        mask_present = np.asarray(self.miss_npy[npy_idx], dtype=np.float32)
        vals = np.where(mask_present > 0.5, raw, self.lab_means)
        lab_vec = np.concatenate([vals, mask_present])
        return torch.tensor(lab_vec, dtype=torch.float32)

    def _load_ecg(self, npy_idx):
        ecg = torch.tensor(self.ecg_npy[npy_idx].astype(np.float32))
        if ecg.dim() == 3 and ecg.shape[0] == 1:
            ecg = ecg.squeeze(0)
        if ecg.dim() == 2:
            if ecg.shape[0] == ECG_LEN and ecg.shape[1] == ECG_LEADS:
                ecg = ecg.permute(1, 0)
            elif ecg.shape[0] != ECG_LEADS:
                ecg = ecg.reshape(ECG_LEADS, ECG_LEN)
        ecg_max = ecg.abs().max()
        if ecg_max > 0:
            ecg = ecg / ecg_max
        return ecg

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        npy_idx = self.valid_indices[idx]
        img     = self._load_cxr(npy_idx)
        lab_vec = self._load_lab(npy_idx)
        ecg     = self._load_ecg(npy_idx)
        label   = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, lab_vec, ecg, label

class CXREncoder(nn.Module):
    def __init__(self, emb_dim=EMB_DIM):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        for name, param in backbone.named_parameters():
            param.requires_grad = (name.startswith("layer3")
                                   or name.startswith("layer4"))
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.proj     = nn.Sequential(
            nn.Linear(512, emb_dim),
            nn.LayerNorm(emb_dim)
        )

    def forward(self, x):
        return self.proj(torch.flatten(self.features(x), 1))

class LabEncoder(nn.Module):
    def __init__(self, in_dim=LAB_INPUT, emb_dim=EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 256),    nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, emb_dim), nn.LayerNorm(emb_dim)
        )

    def forward(self, x):
        return self.net(x)

class ECGResNet1D(nn.Module):
    def __init__(self, n_leads=ECG_LEADS, emb_dim=EMB_DIM):
        super().__init__()

        def conv_block(in_ch, out_ch, stride=1):
            return nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 7, stride=stride, padding=3, bias=False),
                nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True)
            )

        self.stem   = nn.Sequential(
            nn.Conv1d(n_leads, 32, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1)
        )
        self.layer1 = nn.Sequential(conv_block(32, 64),      conv_block(64, 64))
        self.layer2 = nn.Sequential(conv_block(64, 128, 2),  conv_block(128, 128))
        self.layer3 = nn.Sequential(conv_block(128, 256, 2), conv_block(256, 256))
        self.pool   = nn.AdaptiveAvgPool1d(1)
        self.proj   = nn.Sequential(nn.Linear(256, emb_dim), nn.LayerNorm(emb_dim))

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.stem(x))))
        return self.proj(self.pool(x).squeeze(-1))

class SymileLoss(nn.Module):

    def __init__(self, log_tau_init=LOG_TAU_INIT, negative_sampling="N2"):
        super().__init__()
        self.log_tau          = nn.Parameter(torch.tensor(log_tau_init))
        self.negative_sampling = negative_sampling

    @property
    def tau(self):
        return self.log_tau.exp()

    def _mip(self, a, b, c):
        return (a * b * c).sum(dim=-1)

    def _get_logits_on(self, anchor, b, c):
        B = anchor.size(0)
        perm_b = torch.randperm(B, device=anchor.device)
        perm_c = torch.randperm(B, device=anchor.device)
        b_shuf = b[perm_b]
        c_shuf = c[perm_c]

        mip_neg = anchor @ (b_shuf * c_shuf).T
        mip_pos = self._mip(anchor, b, c)

        logits = mip_neg.clone()
        logits.diagonal().copy_(mip_pos)

        return logits / self.tau

    def _get_logits_n2(self, anchor, b, c):
        B = anchor.size(0)

        bc = b.unsqueeze(1) * c.unsqueeze(0)
        bc_flat = bc.view(B * B, -1)
        mip_all = anchor @ bc_flat.T
        mip_all = mip_all.view(B, B, B)

        logits = mip_all.view(B, B * B)
        pos_idx = torch.arange(B, device=anchor.device) * B \
                + torch.arange(B, device=anchor.device)

        return logits / self.tau, pos_idx

    def forward(self, z_cxr, z_lab, z_ecg):
        if self.negative_sampling == "N2":
            loss = self._symile_n2(z_cxr, z_lab, z_ecg)
        else:
            loss = self._symile_on(z_cxr, z_lab, z_ecg)
        return loss, self.tau.item()

    def _symile_on(self, z_cxr, z_lab, z_ecg):
        B      = z_cxr.size(0)
        labels = torch.arange(B, device=z_cxr.device)

        l_cxr = F.cross_entropy(self._get_logits_on(z_cxr, z_lab, z_ecg), labels)
        l_lab = F.cross_entropy(self._get_logits_on(z_lab, z_cxr, z_ecg), labels)
        l_ecg = F.cross_entropy(self._get_logits_on(z_ecg, z_cxr, z_lab), labels)

        return (l_cxr + l_lab + l_ecg) / 3.0

    def _symile_n2(self, z_cxr, z_lab, z_ecg):
        def loss_anchor(anchor, b, c):
            logits, pos_idx = self._get_logits_n2(anchor, b, c)
            return F.cross_entropy(logits, pos_idx)

        l_cxr = loss_anchor(z_cxr, z_lab, z_ecg)
        l_lab = loss_anchor(z_lab, z_cxr, z_ecg)
        l_ecg = loss_anchor(z_ecg, z_cxr, z_lab)

        return (l_cxr + l_lab + l_ecg) / 3.0

class SymileContrastiveModel(nn.Module):
    def __init__(self, emb_dim=EMB_DIM, proj_dim=PROJ_DIM):
        super().__init__()
        self.enc_cxr = CXREncoder(emb_dim)
        self.enc_lab = LabEncoder(LAB_INPUT, emb_dim)
        self.enc_ecg = ECGResNet1D(ECG_LEADS, emb_dim)

        self.proj_cxr = nn.Sequential(
            nn.Linear(emb_dim, proj_dim), nn.LayerNorm(proj_dim)
        )
        self.proj_lab = nn.Sequential(
            nn.Linear(emb_dim, proj_dim), nn.LayerNorm(proj_dim)
        )
        self.proj_ecg = nn.Sequential(
            nn.Linear(emb_dim, proj_dim), nn.LayerNorm(proj_dim)
        )

        self.symile_loss = SymileLoss(
            log_tau_init=LOG_TAU_INIT,
            negative_sampling="N2"
        )

    def forward(self, cxr, labs, ecg):
        e_cxr = self.enc_cxr(cxr)
        e_lab = self.enc_lab(labs)
        e_ecg = self.enc_ecg(ecg)

        z_cxr = F.normalize(self.proj_cxr(e_cxr), dim=-1)
        z_lab = F.normalize(self.proj_lab(e_lab), dim=-1)
        z_ecg = F.normalize(self.proj_ecg(e_ecg), dim=-1)

        return (e_cxr, e_lab, e_ecg), (z_cxr, z_lab, z_ecg)

    def compute_loss(self, cxr, labs, ecg):
        _, (z_cxr, z_lab, z_ecg) = self(cxr, labs, ecg)
        return self.symile_loss(z_cxr, z_lab, z_ecg)

def check_contrastive_collapse(z_cxr, z_lab, z_ecg, threshold_sim=0.95):
    with torch.no_grad():
        sim_cxr_lab = F.cosine_similarity(z_cxr, z_lab).mean().item()
        sim_cxr_ecg = F.cosine_similarity(z_cxr, z_ecg).mean().item()
        sim_lab_ecg = F.cosine_similarity(z_lab, z_ecg).mean().item()
        sim_mean    = (sim_cxr_lab + sim_cxr_ecg + sim_lab_ecg) / 3.0

        norm_mean   = (z_cxr.norm(dim=-1).mean()
                       + z_lab.norm(dim=-1).mean()
                       + z_ecg.norm(dim=-1).mean()).item() / 3.0

        collapsed = (sim_mean > threshold_sim) or (norm_mean < 0.1)
    return {"sim_mean": sim_mean, "norm_mean": norm_mean, "collapsed": collapsed}

def pretrain_symile(model, train_loader, val_loader, device,
                    epochs=PRETRAIN_EPOCHS, lr=PRETRAIN_LR,
                    patience=PRETRAIN_PATIENCE):
    print("\n" + "=" * 70)
    print("SYMILE PRÉ-ENTRAÎNEMENT EXACT (Saporta et al., NeurIPS 2024)")
    print(f"  Scoring    : MIP trimodal simultané")
    print(f"  Négatifs   : O(N²) — {PRETRAIN_BATCH}² = {PRETRAIN_BATCH**2:,} / positif")
    print(f"  τ initiale : exp({LOG_TAU_INIT}) = {math.exp(LOG_TAU_INIT):.5f} (apprise)")
    print(f"  PROJ_DIM   : {PROJ_DIM}")
    print(f"  Epochs     : {epochs}  |  Batch : {PRETRAIN_BATCH}  |  LR : {lr}")
    print("=" * 70)

    optimizer = optim.AdamW([
        {"params": [p for n, p in model.enc_cxr.named_parameters()
                    if p.requires_grad], "lr": lr * 0.1},
        {"params": model.enc_lab.parameters(),       "lr": lr},
        {"params": model.enc_ecg.parameters(),       "lr": lr},
        {"params": model.proj_cxr.parameters(),      "lr": lr},
        {"params": model.proj_lab.parameters(),      "lr": lr},
        {"params": model.proj_ecg.parameters(),      "lr": lr},
        {"params": [model.symile_loss.log_tau],      "lr": lr},
    ], weight_decay=WEIGHT_DECAY_PT)

    scheduler     = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val_loss = float('inf')
    patience_ctr  = 0
    tau_history   = []

    for epoch in range(epochs):
        model.train()
        train_losses, train_taus = [], []
        for cxr, labs, ecg, _ in tqdm(
                train_loader, desc=f"Symile Epoch {epoch+1}/{epochs}"):
            cxr  = cxr.to(device)
            labs = labs.to(device)
            ecg  = ecg.to(device)

            optimizer.zero_grad()
            loss, tau = model.compute_loss(cxr, labs, ecg)
            loss.backward()
            with torch.no_grad():
                model.symile_loss.log_tau.clamp_(-10, 0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_losses.append(loss.item())
            train_taus.append(tau)

        model.eval()
        val_losses = []
        collapse_info = None
        with torch.no_grad():
            for cxr, labs, ecg, _ in val_loader:
                cxr  = cxr.to(device)
                labs = labs.to(device)
                ecg  = ecg.to(device)
                _, (z_cxr, z_lab, z_ecg) = model(cxr, labs, ecg)
                loss, _ = model.symile_loss(z_cxr, z_lab, z_ecg)
                val_losses.append(loss.item())
                if collapse_info is None:
                    collapse_info = check_contrastive_collapse(z_cxr, z_lab, z_ecg)

        scheduler.step()

        t_loss = np.mean(train_losses)
        v_loss = np.mean(val_losses)
        tau    = model.symile_loss.tau.item()
        tau_history.append(tau)

        collapse_flag = "⚠️COLLAPSE" if collapse_info["collapsed"] else "✅OK"
        print(f"  [Epoch {epoch+1:2d}] "
              f"Train={t_loss:.4f} | Val={v_loss:.4f} | τ={tau:.5f} | "
              f"sim={collapse_info['sim_mean']:.3f} "
              f"norm={collapse_info['norm_mean']:.3f} {collapse_flag}")

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            patience_ctr  = 0
            safe_torch_save(model.state_dict(), MODEL_PRETRAIN_PATH)
            print(f"  💾 Meilleur Symile (val_loss={v_loss:.4f}, τ={tau:.5f})")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  ⏹️  Early stopping Symile epoch {epoch+1}")
                break

    print(f"\n✅ Pré-entraînement Symile terminé")
    print(f"   Meilleure val_loss = {best_val_loss:.4f}")
    print(f"   τ finale           = {model.symile_loss.tau.item():.5f}")

    model.load_state_dict(torch.load(MODEL_PRETRAIN_PATH, map_location=device))
    return model, tau_history

class ConcatFusion(nn.Module):

    def __init__(self, emb_dim=EMB_DIM, n_labels=N_LABELS):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_labels)
        )

    def forward(self, e_cxr, e_lab, e_ecg):
        return self.classifier(torch.cat([e_cxr, e_lab, e_ecg], dim=-1))

class TrimodalConcatModel(nn.Module):

    def __init__(self, emb_dim=EMB_DIM, n_labels=N_LABELS):
        super().__init__()
        self.enc_cxr = CXREncoder(emb_dim)
        self.enc_lab = LabEncoder(LAB_INPUT, emb_dim)
        self.enc_ecg = ECGResNet1D(ECG_LEADS, emb_dim)
        self.fusion  = ConcatFusion(emb_dim=emb_dim, n_labels=n_labels)

    def load_pretrained_encoders(self, pretrain_model):
        self.enc_cxr.load_state_dict(pretrain_model.enc_cxr.state_dict())
        self.enc_lab.load_state_dict(pretrain_model.enc_lab.state_dict())
        self.enc_ecg.load_state_dict(pretrain_model.enc_ecg.state_dict())
        print("   ✅ Encodeurs initialisés depuis le pré-entraînement Symile")

    def forward(self, cxr, labs, ecg):
        logits = self.fusion(self.enc_cxr(cxr), self.enc_lab(labs), self.enc_ecg(ecg))

        return logits, None, None, None, None

TrimodalNoGateModel = TrimodalConcatModel

class BimodalCXRLabModel(nn.Module):

    def __init__(self, emb_dim=EMB_DIM, n_labels=N_LABELS):
        super().__init__()
        self.enc_cxr = CXREncoder(emb_dim)
        self.enc_lab = LabEncoder(LAB_INPUT, emb_dim)
        self.head = nn.Sequential(
            nn.Linear(emb_dim * 2, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, n_labels)
        )

    def load_pretrained_encoders(self, pretrain_model):
        self.enc_cxr.load_state_dict(pretrain_model.enc_cxr.state_dict())
        self.enc_lab.load_state_dict(pretrain_model.enc_lab.state_dict())
        print("   ✅ Encodeurs CXR+Lab initialisés depuis pré-entraînement Symile")

    def forward(self, cxr, labs=None, ecg=None):

        e = torch.cat([self.enc_cxr(cxr), self.enc_lab(labs)], dim=-1)
        return self.head(e), None, None, None, None

class BimodalCXRECGModel(nn.Module):

    def __init__(self, emb_dim=EMB_DIM, n_labels=N_LABELS):
        super().__init__()
        self.enc_cxr = CXREncoder(emb_dim)
        self.enc_ecg = ECGResNet1D(ECG_LEADS, emb_dim)
        self.head = nn.Sequential(
            nn.Linear(emb_dim * 2, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, n_labels)
        )

    def load_pretrained_encoders(self, pretrain_model):
        self.enc_cxr.load_state_dict(pretrain_model.enc_cxr.state_dict())
        self.enc_ecg.load_state_dict(pretrain_model.enc_ecg.state_dict())
        print("   ✅ Encodeurs CXR+ECG initialisés depuis pré-entraînement Symile")

    def forward(self, cxr, labs=None, ecg=None):

        e = torch.cat([self.enc_cxr(cxr), self.enc_ecg(ecg)], dim=-1)
        return self.head(e), None, None, None, None

class CXROnlyModel(nn.Module):
    def __init__(self, emb_dim=EMB_DIM, n_labels=N_LABELS):
        super().__init__()
        self.enc  = CXREncoder(emb_dim)
        self.head = nn.Sequential(
            nn.Linear(emb_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_labels)
        )

    def load_pretrained_encoders(self, pretrain_model):
        self.enc.load_state_dict(pretrain_model.enc_cxr.state_dict())
        print("   ✅ Encodeur CXR initialisé depuis le pré-entraînement Symile "
              "(ablation CXR-only)")

    def forward(self, cxr, labs=None, ecg=None):
        return self.head(self.enc(cxr)), None, None, None, None

class ECGOnlyModel(nn.Module):

    def __init__(self, emb_dim=EMB_DIM, n_labels=N_LABELS):
        super().__init__()
        self.enc_ecg = ECGResNet1D(ECG_LEADS, emb_dim)
        self.head = nn.Sequential(
            nn.Linear(emb_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_labels)
        )

    def load_pretrained_encoders(self, pretrain_model):
        self.enc_ecg.load_state_dict(pretrain_model.enc_ecg.state_dict())
        print("   ✅ Encodeur ECG initialisé depuis pré-entraînement Symile "
              "(ablation ECG-only)")

    def forward(self, cxr=None, labs=None, ecg=None):

        return self.head(self.enc_ecg(ecg)), None, None, None, None

class LabOnlyModel(nn.Module):

    def __init__(self, emb_dim=EMB_DIM, n_labels=N_LABELS):
        super().__init__()
        self.enc_lab = LabEncoder(LAB_INPUT, emb_dim)
        self.head = nn.Sequential(
            nn.Linear(emb_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_labels)
        )

    def load_pretrained_encoders(self, pretrain_model):
        self.enc_lab.load_state_dict(pretrain_model.enc_lab.state_dict())
        print("   ✅ Encodeur Lab initialisé depuis pré-entraînement Symile "
              "(ablation Lab-only)")

    def forward(self, cxr=None, labs=None, ecg=None):

        return self.head(self.enc_lab(labs)), None, None, None, None

def compute_class_weights(labels_array, max_weight=20.0):
    weights = []
    for c in range(labels_array.shape[1]):
        n_pos = labels_array[:, c].sum()
        n_neg = len(labels_array) - n_pos
        w = float(n_neg / max(n_pos, 1))
        w = min(w, max_weight)
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32)

def macro_auroc(targets, preds):
    aucs = []
    for c in range(targets.shape[1]):
        if targets[:, c].sum() > 0:
            try:
                aucs.append(roc_auc_score(targets[:, c], preds[:, c]))
            except Exception:
                pass
    return np.mean(aucs) if aucs else 0.0

def bootstrap_macro_auroc(targets, preds, n=2000):
    rng  = np.random.RandomState(42)
    N    = len(targets)
    aucs = []
    for _ in range(n):
        idx = rng.randint(0, N, N)
        try:
            aucs.append(macro_auroc(targets[idx], preds[idx]))
        except Exception:
            pass
    return np.percentile(aucs, [2.5, 97.5]) if aucs else [0.0, 1.0]

def bootstrap_paired_delta_auroc(targets, preds_a, preds_b, n=2000, seed=42):
    rng   = np.random.RandomState(seed)
    N     = len(targets)
    deltas = []
    for _ in range(n):
        idx = rng.randint(0, N, N)
        try:
            a = macro_auroc(targets[idx], preds_a[idx])
            b = macro_auroc(targets[idx], preds_b[idx])
            deltas.append(a - b)
        except Exception:
            pass
    if not deltas:
        return 0.0, [0.0, 0.0]
    deltas = np.array(deltas)
    ci = np.percentile(deltas, [2.5, 97.5])
    return float(deltas.mean()), [float(ci[0]), float(ci[1])]

def make_scheduler(optimizer, epochs, warmup_epochs=WARMUP_EPOCHS):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        return 1.0

    warmup = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=1e-6
    )
    return optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )

def evaluate(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for cxr, labs, ecg, labels in loader:
            logits = model(cxr.to(device), labs.to(device), ecg.to(device))[0]
            all_preds.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(labels.numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)

def train_one_model(model, train_loader, val_loader, criterion,
                    optimizer, scheduler, epochs, patience,
                    save_path, device, tag=""):
    best_auc, patience_ctr, best_data = 0.0, 0, {}

    for epoch in range(epochs):
        model.train()
        t_preds, t_targets = [], []

        for cxr, labs, ecg, labels in tqdm(
                train_loader, desc=f"{tag} Epoch {epoch+1}/{epochs}"):
            cxr, labs, ecg = cxr.to(device), labs.to(device), ecg.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(cxr, labs, ecg)[0]
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            t_preds.append(torch.sigmoid(logits).detach().cpu().numpy())
            t_targets.append(labels.cpu().numpy())

        train_auc = macro_auroc(np.concatenate(t_targets), np.concatenate(t_preds))
        v_preds, v_targets = evaluate(model, val_loader, device)
        val_auc = macro_auroc(v_targets, v_preds)

        scheduler.step()
        gap   = train_auc - val_auc
        flags = " ⚠️OVERFIT" if gap > 0.08 else ""
        print(f"\n[{tag} Epoch {epoch+1:2d}] "
              f"Train={train_auc:.4f} | Val={val_auc:.4f} | Δ={gap:+.4f}{flags}")

        if val_auc > best_auc:
            best_auc     = val_auc
            patience_ctr = 0
            safe_torch_save(model.state_dict(), save_path)
            best_data = {
                "preds": v_preds, "targets": v_targets,
                "epoch": epoch + 1,
                "val_auc": float(val_auc), "train_auc": float(train_auc),
                "gap_auc": float(gap),
            }
            print(f"   💾 Meilleur {tag} (AUROC={best_auc:.4f})")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"\n⏹️  Early stopping {tag} epoch {epoch+1}")
                break

    return best_auc, best_data

def print_dataset_stats(train_ds, val_ds):
    print("\n" + "=" * 70)
    print("📋 TABLEAU 1 — STATISTIQUES DATASET (Symile-MIMIC, labels ICD-9+10)")
    print("=" * 70)
    for name, ds in [("TRAIN", train_ds), ("VAL", val_ds)]:
        n = len(ds)
        print(f"\n  {name} — {n} admissions")
        print(f"  {'Label':6s}  {'Pos':>6}  {'Neg':>6}  {'Prev%':>7}  {'Ratio neg:pos':>14}")
        print(f"  {'-'*48}")
        for i, lbl in enumerate(TASK_LABELS):
            pos   = int(ds.labels[:, i].sum())
            neg   = n - pos
            prev  = 100.0 * pos / n
            ratio = neg / pos if pos > 0 else float('inf')
            print(f"  {lbl:6s}  {pos:>6}  {neg:>6}  {prev:>6.1f}%  {ratio:>10.1f}:1")
    print()

def plot_auroc_per_pathology(targets, preds, epoch, tag=""):
    aucs = []
    for c in range(N_LABELS):
        if targets[:, c].sum() > 0:
            try:
                aucs.append(roc_auc_score(targets[:, c], preds[:, c]))
            except Exception:
                aucs.append(0.5)
        else:
            aucs.append(np.nan)
    aucs  = np.array(aucs)
    order = np.argsort(aucs)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    colors  = ["#3B8BD4" if a >= 0.60 else "#E8593C" for a in aucs[order]]
    ax.barh(range(N_LABELS), aucs[order], color=colors, alpha=0.85)
    ax.set_yticks(range(N_LABELS))
    ax.set_yticklabels([TASK_LABELS[i] for i in order], fontsize=9)
    ax.axvline(0.5,  color='gray', ls='--', lw=1.2, alpha=0.6)
    ax.axvline(0.60, color='navy', ls=':',  lw=1.2, alpha=0.5)
    ax.set_xlabel("AUROC")
    ax.set_title(f"AUROC — {tag} | Epoch {epoch}\n"
                 f"Macro-AUROC = {np.nanmean(aucs):.4f}", fontweight='bold')
    ax.set_xlim([0, 1])
    ax.grid(axis='x', ls='--', alpha=0.3)
    plt.tight_layout()
    fname = f"fig1_auroc{tag}.png"
    fig.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"💾 {fname}")
    return aucs

def plot_tau_evolution(tau_history):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(tau_history)+1), tau_history,
            color='#9467BD', lw=2, marker='o', markersize=4)
    ax.axhline(0.07, color='gray', ls='--', alpha=0.5, label='τ CLIP standard (0.07)')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("τ (température Symile)")
    ax.set_title("Évolution de τ appris pendant le pré-entraînement Symile",
                 fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(ls='--', alpha=0.35)
    plt.tight_layout()
    fig.savefig("fig2_tau_evolution.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("💾 fig2_tau_evolution.png")

def plot_roc_curves(targets, preds, tag=""):
    aucs = sorted(
        [(roc_auc_score(targets[:, c], preds[:, c]), c)
         for c in range(N_LABELS) if targets[:, c].sum() > 0],
        reverse=True
    )[:6]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (auc_v, c) in zip(axes.flatten(), aucs):
        fpr, tpr, _ = roc_curve(targets[:, c], preds[:, c])
        ax.plot(fpr, tpr, color='#534AB7', lw=2, label=f"AUC={auc_v:.3f}")
        ax.fill_between(fpr, tpr, alpha=0.10, color='#534AB7')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
        ax.set_title(TASK_LABELS[c], fontsize=10, fontweight='bold')
        ax.set_xlabel("1-Spécificité", fontsize=8)
        ax.set_ylabel("Sensibilité", fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(ls='--', alpha=0.3)
    plt.suptitle(f"Courbes ROC Top 6 — {tag}", fontsize=12, fontweight='bold')
    plt.tight_layout()
    fname = f"fig7_roc{tag}.png"
    fig.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"💾 {fname}")

ARM_ORDER  = ["Lab-only", "CXR-only", "ECG-only", "CXR+Lab", "CXR+ECG", "Trimodal"]
ARM_LABELS = ["Lab only", "CXR only", "ECG only", "CXR + Lab", "CXR + ECG", "Trimodal"]
ARM_COLORS = ["#F5A623", "#A0A0A0", "#E8593C", "#FFCF77", "#3B8BD4", "#2D6A4F"]

def plot_all_arms_barplot(aucs_dict, ci_dict):
    vals    = [aucs_dict[k] for k in ARM_ORDER]
    errs_lo = [aucs_dict[k] - ci_dict[k][0] for k in ARM_ORDER]
    errs_hi = [ci_dict[k][1] - aucs_dict[k] for k in ARM_ORDER]

    fig, ax = plt.subplots(figsize=(10, 5))
    x    = np.arange(len(ARM_ORDER))
    bars = ax.bar(x, vals, color=ARM_COLORS, alpha=0.88, width=0.55,
                  yerr=[errs_lo, errs_hi], capsize=5,
                  error_kw={"elinewidth": 1.8, "ecolor": "black", "capthick": 1.8})
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(errs_hi) + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8.5,
                fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ARM_LABELS, fontsize=9)
    ax.set_ylabel("Macro-AUROC (validation set)", fontsize=11)
    ymin = max(0.0, min(vals) - 0.06)
    ymax = min(1.0, max(vals) + 0.07)
    ax.set_ylim([ymin, ymax])
    ax.set_title("Modality Contribution Analysis — 6-arm Ablation Study\n"
                 "Symile contrastive pretraining · HF / AF / IHD · Symile-MIMIC\n"
                 "Error bars: 95% CI (bootstrap, n=2 000)",
                 fontweight="bold", fontsize=10)
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.axvline(2.5, color="gray", ls=":", lw=1.2, alpha=0.5)
    ax.axvline(4.5, color="gray", ls=":", lw=1.2, alpha=0.5)
    for xpos, txt in [(1.0, "Unimodal"), (3.5, "Bimodal"), (5.0, "Trimodal")]:
        ax.text(xpos, ymin + 0.005, txt, ha="center", fontsize=8,
                color="gray", style="italic")
    plt.tight_layout()
    fig.savefig("fig9_all_arms_barplot.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("💾 fig9_all_arms_barplot.png")

def plot_roc_all_arms(targets_dict, preds_dict):
    styles = {"Lab-only": ":", "ECG-only": "--", "CXR-only": "--",
              "CXR+Lab": "-.", "CXR+ECG": "-.", "Trimodal": "-"}
    base_fpr = np.linspace(0, 1, 300)
    fig, ax  = plt.subplots(figsize=(7, 7))
    for key, label, color in zip(ARM_ORDER, ARM_LABELS, ARM_COLORS):
        targets, preds = targets_dict[key], preds_dict[key]
        tprs, aucs = [], []
        for c in range(N_LABELS):
            if targets[:, c].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(targets[:, c], preds[:, c])
            tprs.append(np.interp(base_fpr, fpr, tpr))
            aucs.append(roc_auc_score(targets[:, c], preds[:, c]))
        ax.plot(base_fpr, np.mean(tprs, axis=0), color=color, lw=2.2,
                ls=styles[key], label=f"{label}  (AUC = {np.mean(aucs):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Macro-averaged ROC Curves — 6-arm Ablation Study\n"
                 "HF / AF / IHD · Symile-MIMIC", fontweight="bold", fontsize=11)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.85)
    ax.grid(ls="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig("fig10_roc_all_arms.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("💾 fig10_roc_all_arms.png")

def plot_auroc_per_class_heatmap(auroc_per_arm):
    matrix = np.array([[auroc_per_arm[arm][c] for arm in ARM_ORDER]
                       for c in range(N_LABELS)])
    fig, ax = plt.subplots(figsize=(11, 3.5))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0.70, vmax=0.88, aspect="auto")
    plt.colorbar(im, ax=ax, label="AUROC")
    ax.set_xticks(range(len(ARM_ORDER)))
    ax.set_xticklabels(ARM_LABELS, fontsize=9)
    ax.set_yticks(range(N_LABELS))
    ax.set_yticklabels(TASK_LABELS, fontsize=10, fontweight="bold")
    for i in range(N_LABELS):
        for j in range(len(ARM_ORDER)):
            val = matrix[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9,
                    color="black" if 0.74 < val < 0.85 else "white",
                    fontweight="bold")
    ax.axvline(2.5, color="white", lw=2)
    ax.axvline(4.5, color="white", lw=2)
    ax.set_title("AUROC per Pathology × Ablation Arm (validation set)\n"
                 "HF / AF / IHD · Symile-MIMIC  |  Unimodal | Bimodal | Trimodal",
                 fontweight="bold", fontsize=10)
    plt.tight_layout()
    fig.savefig("fig11_auroc_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("💾 fig11_auroc_heatmap.png")

def _groups(*pairs):
    return [{"params": p, "lr": lr} for p, lr in pairs]

def main():
    set_seeds(42)

    print("\n" + "=" * 70)
    print("🚀 SYMILE TRIMODAL TRAIN v12 — HF/AF/IHD (sans gate, données cohérentes)")
    print("=" * 70)
    print(f"🖥️  Device : {DEVICE}")
    print(f"📐 EMB_DIM={EMB_DIM} | PROJ_DIM={PROJ_DIM}")
    print(f"🔬 τ_init=exp({LOG_TAU_INIT})={math.exp(LOG_TAU_INIT):.5f} (apprise)")

    print("\n📂 TRAIN :")
    train_ds = TrimodalDataset(
        PATH_IMG_TRAIN, PATH_LABS_TRAIN, PATH_ECG_TRAIN, PATH_HADM_TRAIN,
        PATH_SYMILE_CSV, PATH_LABELS_CSV, split="train", augment=True)
    np.save(PATH_LAB_MEANS_OUT, np.asarray(train_ds.lab_means, dtype=np.float32))
    print(f"💾 lab_means (train) sauvegardés : {PATH_LAB_MEANS_OUT}")
    print("\n📂 VAL :")
    val_ds = TrimodalDataset(
        PATH_IMG_VAL, PATH_LABS_VAL, PATH_ECG_VAL, PATH_HADM_VAL,
        PATH_SYMILE_CSV, PATH_LABELS_CSV, split="val", augment=False,
        lab_percentile_means=train_ds.lab_means)

    overlap_p = set(train_ds.subject_ids) & set(val_ds.subject_ids)
    overlap_h = set(train_ds.hadm_ids) & set(val_ds.hadm_ids)
    assert not overlap_p, f"❌ Fuite train/val : {len(overlap_p)} patients"
    assert not overlap_h, f"❌ Fuite train/val : {len(overlap_h)} admissions"
    print("\n✅ Zéro overlap patients / admissions train-val")

    print_dataset_stats(train_ds, val_ds)

    pretrain_loader = DataLoader(train_ds, batch_size=PRETRAIN_BATCH, shuffle=True,
                                 num_workers=0, pin_memory=True)
    pretrain_val_loader = DataLoader(val_ds, batch_size=PRETRAIN_BATCH, shuffle=False,
                                     num_workers=0, pin_memory=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)

    class_weights = compute_class_weights(train_ds.labels).to(DEVICE)
    print(f"⚖️  pos_weight (train) : "
          f"{dict(zip(TASK_LABELS, [round(float(w), 3) for w in class_weights]))}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)

    pretrain_model = SymileContrastiveModel(emb_dim=EMB_DIM, proj_dim=PROJ_DIM).to(DEVICE)
    tau_history = []
    if SKIP_PRETRAIN_IF_EXISTS and os.path.exists(MODEL_PRETRAIN_PATH):
        print(f"\n⚡ Checkpoint v12 trouvé : {MODEL_PRETRAIN_PATH} → chargement direct")
        pretrain_model.load_state_dict(torch.load(MODEL_PRETRAIN_PATH, map_location=DEVICE))
        pretrain_model.eval()
    elif PRETRAIN:
        pretrain_model, tau_history = pretrain_symile(
            pretrain_model, pretrain_loader, pretrain_val_loader, DEVICE)
    else:
        print("\n⏩ Chargement du pré-entraînement existant...")
        pretrain_model.load_state_dict(torch.load(MODEL_PRETRAIN_PATH, map_location=DEVICE))
    print(f"   τ = {pretrain_model.symile_loss.tau.item():.5f}")
    if PRETRAIN_ONLY:
        print(f"\n✅ V15 : pré-entraînement terminé → {MODEL_PRETRAIN_PATH}")
        print("   Étape suivante : symile_trimodal_train_seeds_v13_fixe.py (voir RUN_ORDER_v15.txt)")
        return

    def trainable(m):
        return [p for p in m.parameters() if p.requires_grad]

    m_tri = TrimodalConcatModel().to(DEVICE);  m_tri.load_pretrained_encoders(pretrain_model)
    m_bl  = BimodalCXRLabModel().to(DEVICE);   m_bl.load_pretrained_encoders(pretrain_model)
    m_be  = BimodalCXRECGModel().to(DEVICE);   m_be.load_pretrained_encoders(pretrain_model)
    m_cxr = CXROnlyModel().to(DEVICE)
    if CXR_ONLY_USES_PRETRAIN:
        m_cxr.load_pretrained_encoders(pretrain_model)
    m_ecg = ECGOnlyModel().to(DEVICE);         m_ecg.load_pretrained_encoders(pretrain_model)
    m_lab = LabOnlyModel().to(DEVICE);         m_lab.load_pretrained_encoders(pretrain_model)

    n_tr = sum(p.numel() for p in m_tri.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in m_tri.parameters())
    print(f"   Trimodal — params entraînables : {n_tr:,} / {n_all:,}")

    arms = [
        ("Trimodal", "[Trimodal]", m_tri, _groups(
            (trainable(m_tri.enc_cxr), 1e-4), (list(m_tri.enc_lab.parameters()), 5e-4),
            (list(m_tri.enc_ecg.parameters()), 2e-4), (list(m_tri.fusion.parameters()), 5e-4)),
            MODEL_TRIMODAL_PATH),
        ("CXR+Lab", "[Bimodal-CXR+Lab]", m_bl, _groups(
            (trainable(m_bl.enc_cxr), 1e-4), (list(m_bl.enc_lab.parameters()), 5e-4),
            (list(m_bl.head.parameters()), 5e-4)),
            MODEL_BIMOD_LAB_PATH),
        ("CXR+ECG", "[Bimodal-CXR+ECG]", m_be, _groups(
            (trainable(m_be.enc_cxr), 1e-4), (list(m_be.enc_ecg.parameters()), 2e-4),
            (list(m_be.head.parameters()), 5e-4)),
            MODEL_BIMOD_ECG_PATH),
        ("CXR-only", "[CXR-only]", m_cxr, _groups(
            (trainable(m_cxr.enc), 1e-4), (list(m_cxr.head.parameters()), 1e-3)),
            MODEL_CXRONLY_PATH),
        ("ECG-only", "[ECG-only]", m_ecg, _groups(
            (list(m_ecg.enc_ecg.parameters()), 2e-4), (list(m_ecg.head.parameters()), 5e-4)),
            MODEL_ECGONLY_PATH),
        ("Lab-only", "[Lab-only]", m_lab, _groups(
            (list(m_lab.enc_lab.parameters()), 2e-4), (list(m_lab.head.parameters()), 5e-4)),
            MODEL_LABONLY_PATH),
    ]

    best_auc, best_data = {}, {}
    for i, (key, tag, model, groups, path) in enumerate(arms, 1):
        print("\n" + "=" * 70)
        print(f"{i}/{len(arms)} — {key}")
        print("=" * 70)
        optimizer = optim.AdamW(groups, weight_decay=1e-2)
        scheduler = make_scheduler(optimizer, EPOCHS)
        best_auc[key], best_data[key] = train_one_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            EPOCHS, PATIENCE, path, DEVICE, tag=tag)

    print("\n" + "=" * 70)
    print("✅ RÉSULTATS v12 — validation (HF/AF/IHD)")
    print("=" * 70)

    preds   = {k: best_data[k]["preds"]   for k in best_data}
    targets = {k: best_data[k]["targets"] for k in best_data}
    ci      = {k: bootstrap_macro_auroc(targets[k], preds[k]) for k in best_data}

    for k in ARM_ORDER:
        print(f"📊 {k:9s} — AUROC : {best_auc[k]:.4f} "
              f"[{ci[k][0]:.4f}–{ci[k][1]:.4f}]  (epoch {best_data[k]['epoch']})")

    delta_specs = [
        ("Trimodal − CXR-only",   "Trimodal", "CXR-only"),
        ("Trimodal − CXR+ECG",    "Trimodal", "CXR+ECG"),
        ("Trimodal − CXR+Lab",    "Trimodal", "CXR+Lab"),
        ("Trimodal − ECG-only",   "Trimodal", "ECG-only"),
        ("Trimodal − Lab-only",   "Trimodal", "Lab-only"),
        ("CXR+ECG − ECG-only",    "CXR+ECG",  "ECG-only"),
        ("CXR+ECG − CXR-only",    "CXR+ECG",  "CXR-only"),
        ("CXR+Lab − CXR-only",    "CXR+Lab",  "CXR-only"),
        ("CXR+Lab − Lab-only",    "CXR+Lab",  "Lab-only"),
    ]
    deltas = {}
    print("\n📈 Deltas appariés (bootstrap n=2000) :")
    for name, a, b in delta_specs:
        assert np.array_equal(targets[a], targets[b]), \
            f"Cibles différentes entre {a} et {b} (ordre de validation incohérent)"
        mean, cint = bootstrap_paired_delta_auroc(targets[a], preds[a], preds[b])
        deltas[name] = {"mean": mean, "ic95": cint}
        print(f"   Δ {name:22s} = {mean:+.4f}  [{cint[0]:+.4f}, {cint[1]:+.4f}]")

    def safe_auc(t, p, c):
        return float(roc_auc_score(t[:, c], p[:, c])) if t[:, c].sum() > 0 else float('nan')

    auroc_per_arm = {k: [safe_auc(targets[k], preds[k], c) for c in range(N_LABELS)]
                     for k in ARM_ORDER}
    print("\n📈 AUROC par pathologie :")
    print("   " + "  ".join(f"{k:>9s}" for k in [""] + ARM_ORDER))
    for c in range(N_LABELS):
        print(f"   {TASK_LABELS[c]:>9s}  " +
              "  ".join(f"{auroc_per_arm[k][c]:9.3f}" for k in ARM_ORDER))

    tau_final = pretrain_model.symile_loss.tau.item()
    print(f"\n🌡️  τ finale Symile : {tau_final:.5f}")

    print("\n📊 Génération des figures...")
    tags = {"Trimodal": "_trimodal", "CXR+Lab": "_bimodal_cxrlab",
            "CXR+ECG": "_bimodal_cxrecg", "CXR-only": "_cxronly",
            "ECG-only": "_ecgonly", "Lab-only": "_labonly"}
    for k, t in tags.items():
        plot_auroc_per_pathology(targets[k], preds[k], best_data[k]["epoch"], tag=t)
    if tau_history:
        plot_tau_evolution(tau_history)
    plot_roc_curves(targets["Trimodal"], preds["Trimodal"], tag="_trimodal")
    plot_all_arms_barplot(best_auc, ci)
    plot_roc_all_arms(targets, preds)
    plot_auroc_per_class_heatmap(auroc_per_arm)

    summary = {
        "version": "symile_trimodal_cardiac_v12_nogate",
        "task": "Multi-label HF/AF/IHD classification (ICD-9+10, Symile-MIMIC)",
        "reference": "Saporta et al., NeurIPS 2024 — Contrasting with Symile",
        "cohort": {
            "labels_csv": PATH_LABELS_CSV,
            "n_train": len(train_ds), "n_val": len(val_ds),
            "n_dropped_train": train_ds.n_dropped, "n_dropped_val": val_ds.n_dropped,
            "prevalence_train": {l: float(train_ds.labels[:, i].mean())
                                 for i, l in enumerate(TASK_LABELS)},
            "prevalence_val": {l: float(val_ds.labels[:, i].mean())
                               for i, l in enumerate(TASK_LABELS)},
        },
        "hyperparameters": {
            "emb_dim": EMB_DIM, "proj_dim": PROJ_DIM,
            "pretrain_epochs": PRETRAIN_EPOCHS, "pretrain_batch": PRETRAIN_BATCH,
            "pretrain_lr": PRETRAIN_LR, "weight_decay_pretrain": WEIGHT_DECAY_PT,
            "log_tau_init": LOG_TAU_INIT, "tau_final": tau_final,
            "negative_sampling": "N2",
            "batch_size": BATCH_SIZE, "epochs": EPOCHS, "patience": PATIENCE,
            "cxr_only_uses_pretrain": CXR_ONLY_USES_PRETRAIN,
        },
        "arms": {
            k: {
                "best_epoch": best_data[k]["epoch"],
                "macro_auroc_val": float(best_auc[k]),
                "macro_auroc_ic95": [float(ci[k][0]), float(ci[k][1])],
                "auroc_per_class": dict(zip(TASK_LABELS, auroc_per_arm[k])),
            } for k in ARM_ORDER
        },
        "paired_deltas": deltas,
        "model_paths": {
            "pretrain": MODEL_PRETRAIN_PATH, "trimodal": MODEL_TRIMODAL_PATH,
            "bimodal_cxrlab": MODEL_BIMOD_LAB_PATH, "bimodal_cxrecg": MODEL_BIMOD_ECG_PATH,
            "cxr_only": MODEL_CXRONLY_PATH, "ecg_only": MODEL_ECGONLY_PATH,
            "lab_only": MODEL_LABONLY_PATH,
        },
    }
    with open(RESULTS_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n💾 {RESULTS_SAVE_PATH}")
    print("\n✅ Entraînement v12 terminé")
    print("⚠️  PROCHAINE ÉTAPE : exécuter le script de test UNE SEULE FOIS, avec la même")
    print("   classe TrimodalDataset (jointure labels.csv) et les checkpoints v12.")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
