"""Thoracic test inference for all arms and seeds."""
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))

EXPECTED_TEST_N = 454
TRAIN_V12 = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")
COMMON    = os.path.join(HERE, "symile_thoracic_common_v13.py")

ARM_ORDER = ["Lab-only", "CXR-only", "ECG-only",
             "CXR+Lab", "CXR+ECG", "ECG+Lab", "Trimodal",
             "Trimodal-NoPretrain"]
KEY = {a: a.replace("+", "_").replace("-", "_") for a in ARM_ORDER}
DEFAULT_SEEDS = [101, 102, 103, 104]
POP_VERSION = "fix2"

def is_current(path):
    if not os.path.exists(path):
        return False
    d = np.load(path, allow_pickle=False)
    return ("pop_version" in d.files and str(d["pop_version"]) == POP_VERSION
            and "raw_test" in d.files)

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

def test_record_path(T, arm, seed):
    return os.path.join(seeds_dir(T), f"test_{KEY[arm]}_thoracic_seed{seed}.npz")

def build_ecglab_model(T, n_labels=3):
    class ECGLabModel(nn.Module):
        def __init__(self, emb_dim=T.EMB_DIM, n_labels=n_labels):
            super().__init__()
            self.enc_ecg = T.ECGResNet1D(T.ECG_LEADS, emb_dim)
            self.enc_lab = T.LabEncoder(T.LAB_INPUT, emb_dim)
            self.head = nn.Sequential(
                nn.Linear(emb_dim * 2, 256), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(256, n_labels))
        def forward(self, cxr=None, labs=None, ecg=None):
            e = torch.cat([self.enc_ecg(ecg), self.enc_lab(labs)], dim=-1)
            return self.head(e), None, None, None, None
    return ECGLabModel

def load_model(T, ECGLabModel, arm, seed, n_labels=3):
    p = ckpt_path(T, arm, seed)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Checkpoint introuvable : {p}")

    if arm in ("Trimodal", "Trimodal-NoPretrain"):
        m = T.TrimodalConcatModel(n_labels=n_labels)
    elif arm == "CXR+Lab":
        m = T.BimodalCXRLabModel(n_labels=n_labels)
    elif arm == "CXR+ECG":
        m = T.BimodalCXRECGModel(n_labels=n_labels)
    elif arm == "ECG+Lab":
        m = ECGLabModel(n_labels=n_labels)
    elif arm == "CXR-only":
        m = T.CXROnlyModel(n_labels=n_labels)
    elif arm == "ECG-only":
        m = T.ECGOnlyModel(n_labels=n_labels)
    elif arm == "Lab-only":
        m = T.LabOnlyModel(n_labels=n_labels)
    else:
        raise ValueError(f"Bras inconnu : {arm}")

    m.load_state_dict(torch.load(p, map_location=T.DEVICE))
    m.to(T.DEVICE).eval()
    return m

@torch.no_grad()
def infer(model, loader, device):
    preds, targets = [], []
    for batch in loader:
        cxr, labs, ecg, y = batch[0], batch[1], batch[2], batch[3]
        out = model(cxr.to(device), labs.to(device), ecg.to(device))
        logits = out[0] if isinstance(out, (tuple, list)) else out
        preds.append(torch.sigmoid(logits).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(preds), np.concatenate(targets)

def masked_macro_auroc(y, p):
    aucs = []
    for c in range(y.shape[1]):
        m = ~np.isnan(y[:, c])
        if m.sum() > 0 and 0 < y[m, c].sum() < m.sum():
            aucs.append(roc_auc_score(y[m, c], p[m, c]))
    return float(np.mean(aucs)) if aucs else float("nan")

def summary(T, C, seeds):
    out = {}
    print("\nMacro-AUROC TEST THORACIQUE par réplicat")
    print(f"{'bras':20s}  " + "  ".join(f"s{s:>5d}" for s in seeds) + "   moyenne ± SD")
    for a in ARM_ORDER:
        vals, per = [], {}
        for s in seeds:
            p = test_record_path(T, a, s)
            if is_current(p):
                d = np.load(p, allow_pickle=False)
                auc = masked_macro_auroc(d["y_test"], d["ptest"])
                vals.append(auc)
                per[f"s{s}"] = auc
        if not vals:
            print(f"{a:20s}  (aucun fichier fix2)")
            continue
        v = np.array(vals)
        sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        print(f"{a:20s}  "
              + "  ".join(f"{per.get(f's{s}', float('nan')):7.4f}" for s in seeds)
              + f"   {v.mean():.4f} ± {sd:.4f}")
        out[a] = {"per_replicate": per, "mean": float(v.mean()),
                  "sd": sd, "n": int(len(v))}

    print("\nPar label thoracique (moyenne des graines) :")
    for a in ARM_ORDER:
        per_label = []
        for s in seeds:
            p = test_record_path(T, a, s)
            if is_current(p):
                d = np.load(p, allow_pickle=False)
                aucs = []
                for c in range(3):
                    m = ~np.isnan(d["y_test"][:, c])
                    if m.sum() > 0 and 0 < d["y_test"][m, c].sum() < m.sum():
                        aucs.append(roc_auc_score(d["y_test"][m, c], d["ptest"][m, c]))
                if aucs:
                    per_label.append(aucs)
        if per_label:
            mv = np.mean(per_label, axis=0)
            print(f"  {a:20s} "
                  + "  ".join(f"{n}={x:.3f}" for n, x in zip(C.THORACIC_SHORT, mv))
                  + f"   macro={mv.mean():.4f}")

    path = os.path.join(seeds_dir(T), "thoracic_seeds_summary_test_v13.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nRésumé sauvegardé : {path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=DEFAULT_SEEDS)
    ap.add_argument("--arms",  nargs="*", default=None, choices=ARM_ORDER)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    T = _load("train_v12", TRAIN_V12)
    C = _load("thoracic_common", COMMON)

    if args.summary:
        return summary(T, C, args.seeds)

    n_labels = len(C.THORACIC)
    ECGLabModel = build_ecglab_model(T, n_labels=n_labels)
    arms = args.arms or ARM_ORDER

    C.patch_v12_for_masked_labels(T)

    def to_test(p):
        if p is None:
            return None
        parts = list(os.path.normpath(p).split(os.sep))
        parts = ["test" if part == "train" else part for part in parts]
        p2 = os.sep.join(parts)
        base = os.path.basename(p2)
        base = base.replace("_train.", "_test.")
        return os.path.join(os.path.dirname(p2), base)

    PATH_IMG_TEST  = to_test(T.PATH_IMG_TRAIN)
    PATH_LABS_TEST = to_test(T.PATH_LABS_TRAIN)
    PATH_ECG_TEST  = to_test(T.PATH_ECG_TRAIN)
    PATH_HADM_TEST = to_test(T.PATH_HADM_TRAIN)
    print(f"Chemins test détectés :\n  {PATH_IMG_TEST}\n  {PATH_LABS_TEST}"
          f"\n  {PATH_ECG_TEST}\n  {PATH_HADM_TEST}")
    for p in [PATH_IMG_TEST, PATH_LABS_TEST, PATH_ECG_TEST, PATH_HADM_TEST]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Fichier test introuvable : {p}")

    print("Chargement du train pour lab_means...")
    train_ds = T.TrimodalDataset(
        T.PATH_IMG_TRAIN, T.PATH_LABS_TRAIN, T.PATH_ECG_TRAIN, T.PATH_HADM_TRAIN,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="train", augment=False)
    lab_means = train_ds.lab_means

    table = C.load_raw_codes(T.PATH_SYMILE_CSV)

    print("Chargement du TEST set thoracique...")

    class ThoracicTestDataset(T.TrimodalDataset):
        def __init__(self):
            import pandas as pd
            self.augment   = False
            self.split     = "test"
            self.lab_means = lab_means

            self.images   = np.load(PATH_IMG_TEST,  mmap_mode="r")
            self.labs_npy = np.load(PATH_LABS_TEST, mmap_mode="r")
            self.ecg_npy  = np.load(PATH_ECG_TEST,  mmap_mode="r")
            hadm_all = np.load(PATH_HADM_TEST).astype(np.int64)

            df = pd.read_csv(T.PATH_SYMILE_CSV, low_memory=False)
            df["hadm_id"] = df["hadm_id"].astype(np.int64)
            meta = df[["hadm_id", "subject_id"]].drop_duplicates("hadm_id")
            lab = pd.read_csv(T.PATH_LABELS_CSV, low_memory=False)
            lab["hadm_id"] = lab["hadm_id"].astype(np.int64)
            pop = meta.merge(lab[["hadm_id"]], on="hadm_id",
                             how="inner").set_index("hadm_id")

            mask = np.isin(hadm_all, pop.index.values)
            hadm_kept = hadm_all[mask]
            _, first  = np.unique(hadm_kept, return_index=True)
            order     = np.sort(first)
            self.valid_indices = np.where(mask)[0][order]
            self.hadm_ids      = hadm_all[self.valid_indices]
            self.subject_ids   = pop.loc[self.hadm_ids, "subject_id"] \
                                    .to_numpy().astype(np.int64)
            n_dup = int(mask.sum()) - len(self.hadm_ids)
            print(f"   [test thoracique] {len(self.hadm_ids)} admissions | "
                  f"{int((~mask).sum())} lignes NPY hors labels.csv | "
                  f"{n_dup} doublons écartés")

            hadm_before = self.hadm_ids.copy()
            idx_before  = self.valid_indices.copy()

            C.attach_thoracic_labels(self, table, "test")

            assert np.array_equal(self.hadm_ids, hadm_before), \
                "attach_thoracic_labels a modifié hadm_ids"
            assert np.array_equal(self.valid_indices, idx_before), \
                "attach_thoracic_labels a modifié valid_indices"
            assert self.labels.shape == (len(self.hadm_ids), len(C.THORACIC))
            assert hasattr(self, "raw_codes"), "raw_codes absent après attach"
            assert len(self.raw_codes) == len(self.hadm_ids)
            assert (self.subject_ids > 0).all(), "subject_id manquant en test"
            assert len(self.hadm_ids) == EXPECTED_TEST_N, \
                f"[test thoracique] {len(self.hadm_ids)} admissions (attendu {EXPECTED_TEST_N})"

        def __len__(self):
            return len(self.hadm_ids)

    test_ds     = ThoracicTestDataset()

    _val_ds = T.TrimodalDataset(
        T.PATH_IMG_VAL, T.PATH_LABS_VAL, T.PATH_ECG_VAL, T.PATH_HADM_VAL,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="val", augment=False,
        lab_percentile_means=train_ds.lab_means)
    for _nm, _ds in (("train", train_ds), ("val", _val_ds)):
        _p = set(test_ds.subject_ids.tolist()) & set(_ds.subject_ids.tolist())
        _h = set(test_ds.hadm_ids.tolist()) & set(_ds.hadm_ids.tolist())
        assert not _p and not _h, f"FUITE test/{_nm} : {len(_p)} patients, {len(_h)} admissions"
    print(f"   ✅ v15-LEAK : test disjoint de train et validation "
          f"({len(set(test_ds.subject_ids.tolist()))} patients de test)")
    del _val_ds
    test_loader = DataLoader(test_ds, batch_size=T.BATCH_SIZE,
                             shuffle=False, num_workers=0, pin_memory=True)
    print(f"Test set thoracique : {len(test_ds)} admissions")
    print(f"Device : {T.DEVICE} | graines : {args.seeds} | bras : {arms}")

    for seed in args.seeds:
        for arm in arms:
            out_p = test_record_path(T, arm, seed)
            if is_current(out_p):
                print(f"[s{seed}] {arm} : déjà fait (fix2) → ignoré")
                continue
            if os.path.exists(out_p):
                print(f"[s{seed}] {arm} : ancien fichier (pré-fix2) → recalcul")

            ck = ckpt_path(T, arm, seed)
            if not os.path.exists(ck):
                print(f"[s{seed}] {arm} : checkpoint introuvable → ignoré ({ck})")
                continue

            print(f"\n[s{seed}] {arm} — inférence test thoracique...")
            model = load_model(T, ECGLabModel, arm, seed, n_labels=n_labels)
            ptest, y_test = infer(model, test_loader, T.DEVICE)
            auc = masked_macro_auroc(y_test, ptest)
            print(f"[s{seed}] {arm} : macro-AUROC TEST (thoracique) = {auc:.4f}")

            np.savez_compressed(
                out_p,
                ptest=ptest,
                y_test=y_test,
                hadm_test=test_ds.hadm_ids,
                subject_test=test_ds.subject_ids,
                raw_test=np.asarray(test_ds.raw_codes),
                seed=seed,
                test_auc=auc,
                pop_version=POP_VERSION,
            )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\nTerminé. Pour le résumé :")
    print(f"  python {os.path.basename(__file__)} --summary")

if __name__ == "__main__":
    main()
