"""Pretrain the pairwise CLIP control with the same encoders and settings as Symile."""
import sys as _sys
for _st in (_sys.stdout, _sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass

import importlib.util
import os
from importlib.machinery import SourceFileLoader

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")

def _load(name, path):
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

def main():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    T = _load("train_v15", BASE)

    class PairwiseCLIPLoss(nn.Module):
        def __init__(self, log_tau_init=T.LOG_TAU_INIT):
            super().__init__()
            self.log_tau = nn.Parameter(torch.tensor(log_tau_init))

        @property
        def tau(self):
            return self.log_tau.exp()

        def _pair(self, a, b):
            logits = a @ b.T / self.tau
            idx = torch.arange(a.size(0), device=a.device)
            return 0.5 * (F.cross_entropy(logits, idx) + F.cross_entropy(logits.T, idx))

        def forward(self, z_cxr, z_lab, z_ecg):
            loss = (self._pair(z_cxr, z_lab) + self._pair(z_cxr, z_ecg)
                    + self._pair(z_lab, z_ecg)) / 3.0
            return loss, self.tau.item()

    clip_path = os.path.join(T.MODEL_SAVE_DIR, "model_pretrain_clip_v15.pth")
    if os.path.exists(clip_path):
        raise SystemExit(f"{clip_path} existe déjà (supprimer pour relancer).")

    T.set_seeds(42)
    print("\n" + "=" * 70)
    print("CONTRÔLE CLIP PAR PAIRES — mêmes données / encodeurs / hyperparamètres que Symile v15")
    print("=" * 70)
    train_ds = T.TrimodalDataset(
        T.PATH_IMG_TRAIN, T.PATH_LABS_TRAIN, T.PATH_ECG_TRAIN, T.PATH_HADM_TRAIN,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="train", augment=True)
    val_ds = T.TrimodalDataset(
        T.PATH_IMG_VAL, T.PATH_LABS_VAL, T.PATH_ECG_VAL, T.PATH_HADM_VAL,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="val", augment=False,
        lab_percentile_means=train_ds.lab_means)
    assert not (set(train_ds.subject_ids) & set(val_ds.subject_ids)), "Fuite patient train/val"
    tl = DataLoader(train_ds, batch_size=T.PRETRAIN_BATCH, shuffle=True, num_workers=0, pin_memory=True)
    vl = DataLoader(val_ds, batch_size=T.PRETRAIN_BATCH, shuffle=False, num_workers=0, pin_memory=True)

    model = T.SymileContrastiveModel(emb_dim=T.EMB_DIM, proj_dim=T.PROJ_DIM).to(T.DEVICE)
    model.symile_loss = PairwiseCLIPLoss().to(T.DEVICE)

    symile_path = T.MODEL_PRETRAIN_PATH
    T.MODEL_PRETRAIN_PATH = clip_path
    try:
        model, tau_hist = T.pretrain_symile(model, tl, vl, T.DEVICE)
    finally:
        T.MODEL_PRETRAIN_PATH = symile_path
    print(f"\n✅ Pré-entraînement CLIP terminé → {clip_path}  (τ final = {model.symile_loss.tau.item():.5f})")
    print("   Étape suivante : symile_linear_probe_v14.py (détecte le checkpoint CLIP).")

if __name__ == "__main__":
    main()
