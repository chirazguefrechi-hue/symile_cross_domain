"""Fine-tune all modality subsets for the cardiac domain (seeds 101-104)."""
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
TRAIN_V12_SCRIPT = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")

ARM_ORDER = [
    "Lab-only", "CXR-only", "ECG-only",
    "CXR+Lab", "CXR+ECG", "ECG+Lab",
    "Trimodal", "Trimodal-NoPretrain",
]
KEY = {a: a.replace("+", "_").replace("-", "_") for a in ARM_ORDER}
DEFAULT_SEEDS = [101, 102, 103, 104]

def _load(name, path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Script introuvable : {path}")
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

def seeds_dir(T):

    return os.path.join(T.MODEL_SAVE_DIR, "seeds_v13")

def ckpt_path(T, arm, seed):
    return os.path.join(seeds_dir(T), f"model_{KEY[arm]}_seed{seed}.pth")

def record_path(T, arm, seed):
    return os.path.join(seeds_dir(T), f"val_{KEY[arm]}_seed{seed}.npz")

def build_ecglab_model(T):

    class ECGLabModel(nn.Module):
        def __init__(self, emb_dim=T.EMB_DIM, n_labels=T.N_LABELS):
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

def build_arm(T, ECGLabModel, arm, pretrain):
    def trainable(m):
        return [p for p in m.parameters() if p.requires_grad]

    G = T._groups

    if arm == "Trimodal":
        m = T.TrimodalConcatModel().to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (trainable(m.enc_cxr), 1e-4),
            (list(m.enc_lab.parameters()), 5e-4),
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.fusion.parameters()), 5e-4),
        )

    elif arm == "Trimodal-NoPretrain":

        m = T.TrimodalConcatModel().to(T.DEVICE)

        g = G(
            (trainable(m.enc_cxr), 1e-4),
            (list(m.enc_lab.parameters()), 5e-4),
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.fusion.parameters()), 5e-4),
        )

    elif arm == "CXR+Lab":
        m = T.BimodalCXRLabModel().to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (trainable(m.enc_cxr), 1e-4),
            (list(m.enc_lab.parameters()), 5e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "CXR+ECG":
        m = T.BimodalCXRECGModel().to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (trainable(m.enc_cxr), 1e-4),
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "ECG+Lab":
        m = ECGLabModel().to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.enc_lab.parameters()), 5e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "CXR-only":
        m = T.CXROnlyModel().to(T.DEVICE)
        if T.CXR_ONLY_USES_PRETRAIN:
            m.load_pretrained_encoders(pretrain)
        g = G(
            (trainable(m.enc), 1e-4),
            (list(m.head.parameters()), 1e-3),
        )

    elif arm == "ECG-only":
        m = T.ECGOnlyModel().to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (list(m.enc_ecg.parameters()), 2e-4),
            (list(m.head.parameters()), 5e-4),
        )

    elif arm == "Lab-only":
        m = T.LabOnlyModel().to(T.DEVICE)
        m.load_pretrained_encoders(pretrain)
        g = G(
            (list(m.enc_lab.parameters()), 2e-4),
            (list(m.head.parameters()), 5e-4),
        )

    else:
        raise ValueError(f"Bras inconnu : {arm}")

    return m, g

def load_records(T, seeds):
    out = {}
    for s in seeds:
        for a in ARM_ORDER:
            p = record_path(T, a, s)
            if os.path.exists(p):
                out.setdefault(s, {})[a] = np.load(p, allow_pickle=False)
    return out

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

def status(T, seeds):
    rec = load_records(T, seeds)
    print(f"\nÉtat d'avancement ({seeds_dir(T)}) :")
    print(f"{'graine':>8s}  " + "  ".join(f"{a:>18s}" for a in ARM_ORDER))
    for s in seeds:
        print(f"{s:8d}  " + "  ".join(
            f"{float(rec[s][a]['val_auc']):18.4f}"
            if s in rec and a in rec[s]
            else f"{'--':>18s}"
            for a in ARM_ORDER
        ))

def summary(T, seeds):
    from sklearn.metrics import roc_auc_score

    rec = load_records(T, seeds)
    val = {a: {} for a in ARM_ORDER}
    pv  = {a: {} for a in ARM_ORDER}
    Y   = None

    base = os.path.join(seeds_dir(T), "predictions_val_v12.npz")
    if os.path.exists(base):
        d = np.load(base, allow_pickle=False)
        Y = d["y_val"]
        for a in ARM_ORDER:
            key = "pval_" + KEY[a]
            if key in d:
                pv[a]["base"] = d[key]
                val[a]["base"] = float(
                    np.mean([roc_auc_score(Y[:, c], d[key][:, c]) for c in range(3)])
                )

    for s in seeds:
        for a in ARM_ORDER:
            if s in rec and a in rec[s]:
                val[a][f"s{s}"] = float(rec[s][a]["val_auc"])
                pv[a][f"s{s}"]  = rec[s][a]["pval"]
                Y = rec[s][a]["y_val"]

    print("\nMacro-AUROC de VALIDATION par réplicat")
    reps = sorted(
        {r for a in ARM_ORDER for r in val[a]},
        key=lambda r: (r != "base", r),
    )
    print(f"{'bras':20s}  " + "  ".join(f"{r:>7s}" for r in reps)
          + "   moyenne ± SD (n)")
    out = {}
    for a in ARM_ORDER:
        v = np.array([val[a][r] for r in reps if r in val[a]])
        sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        print(
            f"{a:20s}  "
            + "  ".join(
                f"{val[a][r]:7.4f}" if r in val[a] else f"{'--':>7s}"
                for r in reps
            )
            + f"   {v.mean():.4f} ± {sd:.4f} ({len(v)})"
        )
        out[a] = {
            "per_replicate": val[a],
            "mean": float(v.mean()),
            "sd": sd,
            "n": int(len(v)),
        }

    lf = {}
    if Y is not None:
        for r in reps:
            if all(r in pv[a] for a in ("Lab-only", "CXR-only", "ECG-only")):
                p = (pv["Lab-only"][r] + pv["CXR-only"][r] + pv["ECG-only"][r]) / 3.0
                lf[r] = float(
                    np.mean([roc_auc_score(Y[:, c], p[:, c]) for c in range(3)])
                )
    if lf:
        v = np.array(list(lf.values()))
        sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        print(
            f"{'LateFusion':20s}  "
            + "  ".join(f"{lf[r]:7.4f}" if r in lf else f"{'--':>7s}" for r in reps)
            + f"   {v.mean():.4f} ± {sd:.4f} ({len(v)})"
        )
        out["LateFusion"] = {
            "per_replicate": lf, "mean": float(v.mean()), "sd": sd, "n": int(len(v))
        }

    path = os.path.join(seeds_dir(T), "seeds_summary_val_v13.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nRésumé sauvegardé : {path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help=f"graines à entraîner (défaut {DEFAULT_SEEDS})")
    ap.add_argument("--arms", nargs="*", default=None, choices=ARM_ORDER)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    T = _load("train_v12", TRAIN_V12_SCRIPT)
    seeds = (
        args.seeds if args.seeds
        else (found_seeds(T) if (args.status or args.summary) else DEFAULT_SEEDS)
    )
    os.makedirs(seeds_dir(T), exist_ok=True)

    if args.status:
        return status(T, seeds)
    if args.summary:
        return summary(T, seeds)

    ECGLabModel = build_ecglab_model(T)

    assert list(T.TASK_LABELS) == ["HF", "AF", "IHD"]
    arms = args.arms or ARM_ORDER
    print(f"Device : {T.DEVICE} | graines : {seeds} | bras : {arms}")

    print("\nTRAIN :")
    train_ds = T.TrimodalDataset(
        T.PATH_IMG_TRAIN, T.PATH_LABS_TRAIN, T.PATH_ECG_TRAIN, T.PATH_HADM_TRAIN,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="train", augment=True,
    )
    print("\nVAL :")
    val_ds = T.TrimodalDataset(
        T.PATH_IMG_VAL, T.PATH_LABS_VAL, T.PATH_ECG_VAL, T.PATH_HADM_VAL,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="val", augment=False,
        lab_percentile_means=train_ds.lab_means,
    )

    assert not (set(train_ds.subject_ids) & set(val_ds.subject_ids)), \
        "❌ Fuite patient (subject_id) train/val"
    assert not (set(train_ds.hadm_ids) & set(val_ds.hadm_ids)), \
        "❌ Fuite admission (hadm_id) train/val"

    kw = dict(num_workers=0, pin_memory=True)
    train_loader = DataLoader(train_ds, batch_size=T.BATCH_SIZE, shuffle=True, **kw)
    val_loader   = DataLoader(val_ds,   batch_size=T.BATCH_SIZE, shuffle=False, **kw)
    class_weights = T.compute_class_weights(train_ds.labels).to(T.DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)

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
            print(f"GRAINE {seed} — {arm}")
            print("=" * 70)

            T.set_seeds(seed)

            pretrain = T.SymileContrastiveModel(
                emb_dim=T.EMB_DIM, proj_dim=T.PROJ_DIM
            ).to(T.DEVICE)
            pretrain.load_state_dict(
                torch.load(T.MODEL_PRETRAIN_PATH, map_location=T.DEVICE)
            )
            pretrain.eval()

            model, groups = build_arm(T, ECGLabModel, arm, pretrain)
            optimizer  = optim.AdamW(groups, weight_decay=1e-2)
            scheduler  = T.make_scheduler(optimizer, T.EPOCHS)

            best_auc, best = T.train_one_model(
                model, train_loader, val_loader, criterion,
                optimizer, scheduler,
                T.EPOCHS, T.PATIENCE,
                ckpt_path(T, arm, seed), T.DEVICE,
                tag=f"[{arm} s{seed}]",
            )

            assert best["targets"].shape == val_ds.labels.shape, \
                f"Forme inattendue : {best['targets'].shape} vs {val_ds.labels.shape}"
            assert np.allclose(best["targets"], val_ds.labels), \
                "Labels de validation incohérents entre entraînement et dataset"

            np.savez_compressed(
                rec_p,
                pval=best["preds"],
                y_val=best["targets"],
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
