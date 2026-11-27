"""Fine-tune the Trimodal-NoPretrain control for the thoracic domain."""
import sys as _sys
for _st in (_sys.stdout, _sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass
import argparse
import importlib.util
import json
import os
from importlib.machinery import SourceFileLoader

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))

TRAIN_V12 = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")
COMMON    = os.path.join(HERE, "symile_thoracic_common_v13.py")

ARM_ORDER   = ["Lab-only", "CXR-only", "ECG-only",
               "CXR+Lab", "CXR+ECG", "ECG+Lab", "Trimodal"]
EXTRA_ARMS  = ["Trimodal-NoPretrain"]
ALL_ARMS    = ARM_ORDER + EXTRA_ARMS
KEY = {a: a.replace("+", "_").replace("-", "_") for a in ALL_ARMS}
DEFAULT_SEEDS = [101, 102, 103, 104, 105]

def _load(name, path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Script introuvable : {path}")
    loader = SourceFileLoader(name, path)
    spec   = importlib.util.spec_from_loader(name, loader)
    mod    = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

def seeds_dir(T):

    return os.path.join(T.MODEL_SAVE_DIR, "seeds_thoracic_v13")

def ckpt_path(T, arm, seed):
    return os.path.join(seeds_dir(T), f"model_{KEY[arm]}_thoracic_seed{seed}.pth")

def record_path(T, arm, seed):
    return os.path.join(seeds_dir(T), f"val_{KEY[arm]}_thoracic_seed{seed}.npz")

def found_seeds(T):
    d = seeds_dir(T)
    if not os.path.isdir(d):
        return []
    seeds = set()
    for f in os.listdir(d):
        if f.startswith("val_") and f.endswith(".npz") and "_seed" in f:
            try:
                seeds.add(int(f.rsplit("_seed", 1)[1][:-4]))
            except ValueError:
                pass
    return sorted(seeds)

def build_ecglab_model(T):

    class ECGLabModel(nn.Module):
        def __init__(self, emb_dim=T.EMB_DIM, n_labels=3):
            super().__init__()
            self.enc_ecg = T.ECGResNet1D(T.ECG_LEADS, emb_dim)
            self.enc_lab = T.LabEncoder(T.LAB_INPUT, emb_dim)
            self.head = nn.Sequential(
                nn.Linear(emb_dim * 2, 256), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(256, n_labels))

        def load_pretrained_encoders(self, pretrain_model):
            self.enc_ecg.load_state_dict(pretrain_model.enc_ecg.state_dict())
            self.enc_lab.load_state_dict(pretrain_model.enc_lab.state_dict())

        def forward(self, cxr=None, labs=None, ecg=None):
            e = torch.cat([self.enc_ecg(ecg), self.enc_lab(labs)], dim=-1)
            logits = self.head(e)
            return logits, None, None, None, None

    return ECGLabModel

def build_arm(T, ECGLabModel, arm, pretrain, n_labels=3):
    def trainable(m):
        return [p for p in m.parameters() if p.requires_grad]

    G = T._groups

    if arm == "Trimodal":
        m = T.TrimodalConcatModel(n_labels=n_labels).to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (trainable(m.enc_cxr), 1e-4),
            (list(m.enc_lab.parameters()), 5e-4),
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.fusion.parameters()), 5e-4),
        )

    elif arm == "CXR+Lab":
        m = T.BimodalCXRLabModel(n_labels=n_labels).to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (trainable(m.enc_cxr), 1e-4),
            (list(m.enc_lab.parameters()), 5e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "CXR+ECG":
        m = T.BimodalCXRECGModel(n_labels=n_labels).to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (trainable(m.enc_cxr), 1e-4),
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "ECG+Lab":
        m = ECGLabModel(n_labels=n_labels).to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.enc_lab.parameters()), 5e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "CXR-only":
        m = T.CXROnlyModel(n_labels=n_labels).to(T.DEVICE)
        if T.CXR_ONLY_USES_PRETRAIN:
            m.load_pretrained_encoders(pretrain)
        g = G(
            (trainable(m.enc), 1e-4),
            (list(m.head.parameters()), 1e-3),
        )

    elif arm == "ECG-only":
        m = T.ECGOnlyModel(n_labels=n_labels).to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "Lab-only":
        m = T.LabOnlyModel(n_labels=n_labels).to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (list(m.enc_lab.parameters()), 2e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "Trimodal-NoPretrain":

        m = T.TrimodalConcatModel(n_labels=n_labels).to(T.DEVICE)
        g = G(
            (trainable(m.enc_cxr), 1e-4),
            (list(m.enc_lab.parameters()), 5e-4),
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.fusion.parameters()), 5e-4),
        )

    else:
        raise ValueError(f"Bras inconnu : {arm}")

    return m, g

def load_records(T, seeds):
    out = {}
    for s in seeds:
        for a in ALL_ARMS:
            p = record_path(T, a, s)
            if os.path.exists(p):
                out.setdefault(s, {})[a] = np.load(p, allow_pickle=False)
    return out

def status(T, seeds):
    rec = load_records(T, seeds)
    print(f"\nÉtat d'avancement THORACIQUE ({seeds_dir(T)}) :")
    print(f"{'graine':>8s}  " + "  ".join(f"{a:>10s}" for a in ALL_ARMS))
    for s in seeds:
        print(f"{s:8d}  " + "  ".join(
            f"{float(rec[s][a]['val_auc']):10.4f}"
            if s in rec and a in rec[s]
            else f"{'--':>10s}"
            for a in ALL_ARMS
        ))

def summary(T, seeds, C):
    from sklearn.metrics import roc_auc_score

    rec = load_records(T, seeds)
    val = {a: {} for a in ALL_ARMS}
    pv  = {a: {} for a in ALL_ARMS}
    Y   = None

    for s in seeds:
        for a in ALL_ARMS:
            if s in rec and a in rec[s]:
                val[a][f"s{s}"] = float(rec[s][a]["val_auc"])
                pv[a][f"s{s}"]  = rec[s][a]["pval"]
                Y = rec[s][a]["y_val"]

    print("\nMacro-AUROC de VALIDATION THORACIQUE (exclus ignorés) par réplicat")
    reps = sorted({r for a in ALL_ARMS for r in val[a]})
    print(f"{'bras':12s}  " + "  ".join(f"{r:>7s}" for r in reps) + "   moyenne ± SD (n)")
    out = {}
    for a in ALL_ARMS:
        v = np.array([val[a][r] for r in reps if r in val[a]])
        sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        print(
            f"{a:12s}  "
            + "  ".join(
                f"{val[a][r]:7.4f}" if r in val[a] else f"{'--':>7s}"
                for r in reps
            )
            + f"   {v.mean():.4f} ± {sd:.4f} ({len(v)})"
        )
        out[a] = {"per_replicate": val[a], "mean": float(v.mean()),
                  "sd": sd, "n": int(len(v))}

    if Y is not None:
        print("\nPar label thoracique (moyenne des graines) :")
        for a in ALL_ARMS:
            per = []
            for r in reps:
                if r in pv[a]:
                    p = pv[a][r]
                    aucs = []
                    for c in range(3):
                        m = ~np.isnan(Y[:, c])
                        if m.sum() > 0 and 0 < Y[m, c].sum() < m.sum():
                            aucs.append(roc_auc_score(Y[m, c], p[m, c]))
                    if aucs:
                        per.append(aucs)
            if per:
                mv = np.mean(per, axis=0)
                print(f"  {a:12s} " +
                      "  ".join(f"{n}={x:.3f}" for n, x in zip(C.THORACIC_SHORT, mv)) +
                      f"   macro={mv.mean():.4f}")

    path = os.path.join(seeds_dir(T), "thoracic_seeds_summary_val_v13.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nRésumé sauvegardé : {path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=None, choices=ALL_ARMS)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    T = _load("train_v12", TRAIN_V12)
    C = _load("thoracic_common", COMMON)

    seeds = (
        args.seeds if args.seeds
        else (found_seeds(T) if (args.status or args.summary) else DEFAULT_SEEDS)
    )
    os.makedirs(seeds_dir(T), exist_ok=True)

    if args.status:
        return status(T, seeds)
    if args.summary:
        return summary(T, seeds, C)

    C.patch_v12_for_masked_labels(T)

    ECGLabModel = build_ecglab_model(T)
    arms = args.arms or ALL_ARMS
    print(f"Device : {T.DEVICE} | graines : {seeds} | bras : {arms}")

    table = C.load_raw_codes(T.PATH_SYMILE_CSV)

    print("\nTRAIN :")
    train_ds = T.TrimodalDataset(
        T.PATH_IMG_TRAIN, T.PATH_LABS_TRAIN, T.PATH_ECG_TRAIN, T.PATH_HADM_TRAIN,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="train", augment=True)
    C.attach_thoracic_labels(train_ds, table, "train")

    print("\nVAL :")
    val_ds = T.TrimodalDataset(
        T.PATH_IMG_VAL, T.PATH_LABS_VAL, T.PATH_ECG_VAL, T.PATH_HADM_VAL,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="val", augment=False,
        lab_percentile_means=train_ds.lab_means)
    C.attach_thoracic_labels(val_ds, table, "val")

    assert not (set(train_ds.subject_ids) & set(val_ds.subject_ids)), \
        "Fuite patient (subject_id) train/val"
    assert not (set(train_ds.hadm_ids) & set(val_ds.hadm_ids)), \
        "Fuite admission (hadm_id) train/val"

    kw = dict(num_workers=0, pin_memory=True)
    train_loader = DataLoader(train_ds, batch_size=T.BATCH_SIZE, shuffle=True, **kw)
    val_loader   = DataLoader(val_ds,   batch_size=T.BATCH_SIZE, shuffle=False, **kw)

    pw = C.pos_weights(train_ds.labels)
    print(f"\npos_weight par label : {dict(zip(C.THORACIC_SHORT, [round(float(x), 2) for x in pw]))}")
    criterion = C.make_masked_bce(pw).to(T.DEVICE)

    if not os.path.exists(T.MODEL_PRETRAIN_PATH):
        raise FileNotFoundError(
            f"Pré-entraînement v12 introuvable : {T.MODEL_PRETRAIN_PATH}\n"
            "Lancez d'abord symile_trimodal_train_hf_af_ihd_v15.py"
        )

    for seed in seeds:
        for arm in arms:
            rec_p = record_path(T, arm, seed)
            if os.path.exists(rec_p):
                print(f"\n[graine {seed}] {arm} : déjà fait → ignoré")
                continue

            print("\n" + "=" * 70)
            print(f"THORACIQUE — GRAINE {seed} — {arm}")
            print("=" * 70)

            T.set_seeds(seed)

            pretrain = T.SymileContrastiveModel(
                emb_dim=T.EMB_DIM, proj_dim=T.PROJ_DIM).to(T.DEVICE)
            pretrain.load_state_dict(
                torch.load(T.MODEL_PRETRAIN_PATH, map_location=T.DEVICE))
            pretrain.eval()

            model, groups = build_arm(T, ECGLabModel, arm, pretrain,
                                      n_labels=len(C.THORACIC))
            optimizer = optim.AdamW(groups, weight_decay=1e-2)
            scheduler = T.make_scheduler(optimizer, T.EPOCHS)

            best_auc, best = T.train_one_model(
                model, train_loader, val_loader, criterion,
                optimizer, scheduler,
                T.EPOCHS, T.PATIENCE,
                ckpt_path(T, arm, seed), T.DEVICE,
                tag=f"[TH {arm} s{seed}]")

            assert best["targets"].shape == val_ds.labels.shape, \
                f"Forme inattendue : {best['targets'].shape} vs {val_ds.labels.shape}"
            assert np.allclose(
                np.nan_to_num(best["targets"], nan=-999.0),
                np.nan_to_num(val_ds.labels,   nan=-999.0)
            ), "Labels de validation incohérents entre entraînement et dataset"

            np.savez_compressed(
                rec_p,
                pval=best["preds"],
                y_val=best["targets"],
                raw_val=val_ds.raw_codes,
                hadm_val=val_ds.hadm_ids,
                subject_val=val_ds.subject_ids,
                epoch=best["epoch"],
                val_auc=best_auc,
                seed=seed,
            )
            print(f"\n[graine {seed}] {arm} : macro-AUROC val = {best_auc:.4f} "
                  f"(epoch {best['epoch']})")

            del model, pretrain, optimizer, scheduler
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        status(T, seeds)

    print("\nTerminé.")
    print(f"Pour la synthèse : python {os.path.basename(__file__)} --summary")

if __name__ == "__main__":
    main()
