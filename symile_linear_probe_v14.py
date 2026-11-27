"""Linear probing and label efficiency of frozen Symile, CLIP and non-pretrained encoders."""
import argparse
import importlib.util
import json
import os
import sys
import time
from importlib.machinery import SourceFileLoader

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_V12 = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")
COMMON = os.path.join(HERE, "symile_thoracic_common_v13.py")

EXPECTED_TEST_N = 454
NP_SEEDS = [101, 102, 103, 104]
C_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
FRACTIONS = [0.01, 0.05, 0.10, 0.25]
N_REPEATS = 5
REPS = ["CXR", "ECG", "Lab", "Trimodal"]
CARDIAC = ["HF", "AF", "IHD"]
THOR_SHORT = ["PNA", "EDEMA", "EFFUSION"]

def _load(name, path):
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

def to_test(p):
    parts = ["test" if x == "train" else x for x in os.path.normpath(p).split(os.sep)]
    p2 = os.sep.join(parts)
    return os.path.join(os.path.dirname(p2), os.path.basename(p2).replace("_train.", "_test."))

def build_datasets(T):
    import pandas as pd
    train_ds = T.TrimodalDataset(
        T.PATH_IMG_TRAIN, T.PATH_LABS_TRAIN, T.PATH_ECG_TRAIN, T.PATH_HADM_TRAIN,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="train", augment=False)
    lab_means = train_ds.lab_means
    val_ds = T.TrimodalDataset(
        T.PATH_IMG_VAL, T.PATH_LABS_VAL, T.PATH_ECG_VAL, T.PATH_HADM_VAL,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="val", augment=False,
        lab_percentile_means=lab_means)

    P = {k: to_test(getattr(T, f"PATH_{k}_TRAIN")) for k in ("IMG", "LABS", "ECG", "HADM")}
    for p in P.values():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Fichier test introuvable : {p}")

    class TestDataset(T.TrimodalDataset):
        def __init__(self):
            self.augment, self.split, self.lab_means = False, "test", lab_means
            self.images = np.load(P["IMG"], mmap_mode="r")
            self.labs_npy = np.load(P["LABS"], mmap_mode="r")
            self.ecg_npy = np.load(P["ECG"], mmap_mode="r")
            hadm_all = np.load(P["HADM"]).astype(np.int64)
            df = pd.read_csv(T.PATH_SYMILE_CSV, low_memory=False)
            df["hadm_id"] = df["hadm_id"].astype(np.int64)
            meta = df[["hadm_id", "subject_id"]].drop_duplicates("hadm_id")
            lab = pd.read_csv(T.PATH_LABELS_CSV, low_memory=False)
            lab["hadm_id"] = lab["hadm_id"].astype(np.int64)
            for c in T.TASK_LABELS:
                lab[c] = T._to_binary(lab[c], c)
            table = meta.merge(lab[["hadm_id"] + list(T.TASK_LABELS)],
                               on="hadm_id", how="inner").set_index("hadm_id")
            mask = np.isin(hadm_all, table.index.values)
            _, first = np.unique(hadm_all[mask], return_index=True)
            self.valid_indices = np.where(mask)[0][np.sort(first)]
            self.hadm_ids = hadm_all[self.valid_indices]
            sel = table.loc[self.hadm_ids]
            self.labels = sel[list(T.TASK_LABELS)].to_numpy(dtype=np.float32)
            self.subject_ids = sel["subject_id"].to_numpy().astype(np.int64)
            assert len(self.hadm_ids) == EXPECTED_TEST_N, \
                f"[test] {len(self.hadm_ids)} admissions (attendu {EXPECTED_TEST_N})"

        def __len__(self):
            return len(self.hadm_ids)

    return train_ds, val_ds, TestDataset()

def build_encoders(T):
    sym = T.SymileContrastiveModel(emb_dim=T.EMB_DIM, proj_dim=T.PROJ_DIM)
    sym.load_state_dict(torch.load(T.MODEL_PRETRAIN_PATH, map_location="cpu"))
    sym.eval()
    nps = {}
    for s in NP_SEEDS:
        T.set_seeds(s)
        m = T.SymileContrastiveModel(emb_dim=T.EMB_DIM, proj_dim=T.PROJ_DIM)
        m.eval()
        nps[s] = m

    clip = None
    cp = os.path.join(T.MODEL_SAVE_DIR, "model_pretrain_clip_v15.pth")
    if os.path.exists(cp):
        clip = T.SymileContrastiveModel(emb_dim=T.EMB_DIM, proj_dim=T.PROJ_DIM)
        sd = torch.load(cp, map_location="cpu")
        sd = {k: v for k, v in sd.items() if not k.startswith("symile_loss.")}
        clip.load_state_dict(sd, strict=False)
        clip.eval()
        print(f"Contrôle CLIP chargé : {cp}")
    else:
        print("Contrôle CLIP absent (model_pretrain_clip_v15.pth) : comparaison CLIP ignorée.")
    return sym, nps, clip

@torch.no_grad()
def extract(T, ds, sym, nps, name, clip=None):
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    imnet_bb = nps[NP_SEEDS[0]].enc_cxr.features
    out = {k: [] for k in ["bb_sym", "bb_imnet", "ecg_sym", "lab_sym", "lab_raw", "y"]}
    for s in NP_SEEDS:
        out[f"ecg_np{s}"], out[f"lab_np{s}"] = [], []
    if clip is not None:
        out["bb_clip"], out["ecg_clip"], out["lab_clip"] = [], [], []
    t0 = time.time()
    for b, (img, lab, ecg, y) in enumerate(dl):
        out["bb_sym"].append(torch.flatten(sym.enc_cxr.features(img), 1).numpy())
        out["bb_imnet"].append(torch.flatten(imnet_bb(img), 1).numpy())
        out["ecg_sym"].append(sym.enc_ecg(ecg).numpy())
        out["lab_sym"].append(sym.enc_lab(lab).numpy())
        out["lab_raw"].append(lab.numpy())
        for s, m in nps.items():
            out[f"ecg_np{s}"].append(m.enc_ecg(ecg).numpy())
            out[f"lab_np{s}"].append(m.enc_lab(lab).numpy())
        if clip is not None:
            out["bb_clip"].append(torch.flatten(clip.enc_cxr.features(img), 1).numpy())
            out["ecg_clip"].append(clip.enc_ecg(ecg).numpy())
            out["lab_clip"].append(clip.enc_lab(lab).numpy())
        out["y"].append(y.numpy())
        if b % 20 == 0:
            print(f"   [{name}] lot {b + 1}/{len(dl)}  ({time.time() - t0:.0f} s)", flush=True)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["hadm"] = np.asarray(ds.hadm_ids, dtype=np.int64)
    res["subject"] = np.asarray(ds.subject_ids, dtype=np.int64)
    return res

@torch.no_grad()
def cxr_proj(enc, bb):
    return enc.proj(torch.from_numpy(bb)).numpy()

def representations(F, sym, nps, clip=None):
    R = {"Symile": {"CXR": cxr_proj(sym.enc_cxr, F["bb_sym"]),
                    "ECG": F["ecg_sym"], "Lab": F["lab_sym"]}}
    for s, m in nps.items():
        R[f"NoPretrain{s}"] = {"CXR": cxr_proj(m.enc_cxr, F["bb_imnet"]),
                               "ECG": F[f"ecg_np{s}"], "Lab": F[f"lab_np{s}"]}
    if clip is not None and "bb_clip" in F:
        R["CLIP"] = {"CXR": cxr_proj(clip.enc_cxr, F["bb_clip"]),
                     "ECG": F["ecg_clip"], "Lab": F["lab_clip"]}
    for k in R:
        R[k]["Trimodal"] = np.concatenate([R[k]["CXR"], R[k]["ECG"], R[k]["Lab"]], 1)
    R["Raw"] = {"Lab": F["lab_raw"]}
    return R

def auc_cols(Y, P):
    out = []
    for c in range(Y.shape[1]):
        m = ~np.isnan(Y[:, c])
        y = Y[m, c]
        out.append(roc_auc_score(y, P[m, c]) if 0 < y.sum() < len(y) else np.nan)
    return np.array(out)

def probe(Xtr, Ytr, Xva, Yva, Xte):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    Pva = np.zeros((len(Xva), Ytr.shape[1])); Pte = np.zeros((len(Xte), Ytr.shape[1]))
    chosen = []
    for c in range(Ytr.shape[1]):
        mtr, mva = ~np.isnan(Ytr[:, c]), ~np.isnan(Yva[:, c])
        best = (-1, None, None)
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=3000)
            clf.fit(Xtr[mtr], Ytr[mtr, c])
            a = roc_auc_score(Yva[mva, c], clf.predict_proba(Xva[mva])[:, 1])
            if a > best[0]:
                best = (a, C, clf)
        chosen.append(best[1])
        Pva[:, c] = best[2].predict_proba(Xva)[:, 1]
        Pte[:, c] = best[2].predict_proba(Xte)[:, 1]
    return Pva, Pte, chosen

def cluster_boot_indices(subjects, n_boot, seed=42):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(subjects, return_inverse=True)
    groups = [np.where(inv == g)[0] for g in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.choice(len(groups), size=len(groups), replace=True)
        yield np.concatenate([groups[g] for g in pick])

def boot_macro(Y, preds, subjects, n_boot):
    out = {k: [] for k in preds}
    for idx in cluster_boot_indices(subjects, n_boot):
        Yb = Y[idx]
        for k, P in preds.items():
            out[k].append(np.nanmean(auc_cols(Yb, P[idx])))
    return {k: np.array(v) for k, v in out.items()}

def ci(v):
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

def p_boot(d):
    d = d[~np.isnan(d)]; B = len(d)
    return float(min(1.0, 2 * min((np.sum(d <= 0) + 1) / (B + 1), (np.sum(d >= 0) + 1) / (B + 1))))

def subsample(Y, frac, rng, min_pos=5, tries=100):
    n = len(Y); k = max(int(round(frac * n)), 2 * min_pos)
    for _ in range(tries):
        idx = rng.choice(n, size=k, replace=False)
        ok = True
        for c in range(Y.shape[1]):
            y = Y[idx, c]; y = y[~np.isnan(y)]
            if y.sum() < min_pos or (len(y) - y.sum()) < min_pos:
                ok = False; break
        if ok:
            return idx
    raise RuntimeError(f"Impossible d'échantillonner {frac:.0%} avec {min_pos} positifs par label")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-fractions", action="store_true")
    ap.add_argument("--reextract", action="store_true")
    args = ap.parse_args()

    T = _load("train_v12", TRAIN_V12)
    C = _load("thoracic_common", COMMON)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    out_dir = os.path.join(T.MODEL_SAVE_DIR, "probe_v14")
    os.makedirs(out_dir, exist_ok=True)

    sym, nps, clip = build_encoders(T)
    feats = {}
    cache = {s: os.path.join(out_dir, f"feats_{s}.npz") for s in ("train", "val", "test")}
    stale = clip is not None and all(os.path.exists(p) for p in cache.values()) and \
        "bb_clip" not in np.load(cache["test"]).files
    if stale:
        print("Cache sans embeddings CLIP : nouvelle extraction.")
    if args.reextract or stale or not all(os.path.exists(p) for p in cache.values()):
        print("Extraction des embeddings (une seule fois)...")
        dss = dict(zip(("train", "val", "test"), build_datasets(T)))
        for s, ds in dss.items():
            feats[s] = extract(T, ds, sym, nps, s, clip)
            np.savez_compressed(cache[s], **feats[s])
            print(f"   [{s}] {len(ds)} admissions → {cache[s]}")
    else:
        print("Embeddings en cache :", out_dir)
        for s, p in cache.items():
            feats[s] = dict(np.load(p))
    assert len(feats["test"]["hadm"]) == EXPECTED_TEST_N

    table = C.load_raw_codes(T.PATH_SYMILE_CSV)
    Y = {}
    for s in feats:
        Y[s] = {"Cardiac": feats[s]["y"].astype(np.float64),
                "Thoracic": C.primary_labels(table.loc[feats[s]["hadm"]].to_numpy()).astype(np.float64)}
    R = {s: representations(feats[s], sym, nps, clip) for s in feats}
    subj = feats["test"]["subject"]
    print(f"Test : {len(subj)} admissions, {len(np.unique(subj))} patients")

    results = {"protocol": {
        "n_train": int(len(feats["train"]["hadm"])), "n_val": int(len(feats["val"]["hadm"])),
        "n_test": EXPECTED_TEST_N, "n_test_patients": int(len(np.unique(subj))),
        "embedding": "encoder output (256-d per modality, before Symile projection head); Trimodal = concatenation",
        "probe": "L2 logistic regression per label, standardized on train, C chosen on validation macro-AUROC",
        "C_grid": C_GRID, "nopretrain_seeds": NP_SEEDS, "n_boot": args.n_boot,
        "thoracic_policy": "primary (uncertain excluded, blank = negative)",
        "status": "exploratory, added after the primary analysis; test set used for evaluation only"}}

    print("\n" + "=" * 78)
    print("A. SONDE LINÉAIRE — 100 % du train, test (macro-AUROC [IC95])")
    print("=" * 78)
    full = {}
    for dom in ("Cardiac", "Thoracic"):
        names = CARDIAC if dom == "Cardiac" else THOR_SHORT
        full[dom] = {}
        for rep in REPS + ["Lab-raw"]:
            inits = ["Raw"] if rep == "Lab-raw" else ["Symile"] + [f"NoPretrain{s}" for s in NP_SEEDS]
            if rep != "Lab-raw" and "CLIP" in R["train"]:
                inits = inits + ["CLIP"]
            r = "Lab" if rep == "Lab-raw" else rep
            preds, info = {}, {}
            for ini in inits:
                Pva, Pte, Cs = probe(R["train"][ini][r], Y["train"][dom],
                                     R["val"][ini][r], Y["val"][dom], R["test"][ini][r])
                preds[ini] = Pte
                info[ini] = {"val_macro": float(np.nanmean(auc_cols(Y["val"][dom], Pva))),
                             "test_per_label": dict(zip(names, map(float, auc_cols(Y["test"][dom], Pte)))),
                             "C": Cs}
            B = boot_macro(Y["test"][dom], preds, subj, args.n_boot)
            entry = {}
            for ini in inits:
                pt = float(np.nanmean(auc_cols(Y["test"][dom], preds[ini])))
                entry[ini] = {"test_macro": pt, "test_macro_ic95": ci(B[ini]), **info[ini]}
            if rep != "Lab-raw":
                npk = [f"NoPretrain{s}" for s in NP_SEEDS]
                np_pts = [entry[k]["test_macro"] for k in npk]
                d = B["Symile"] - np.mean([B[k] for k in npk], axis=0)
                entry["NoPretrain_mean"] = {"test_macro": float(np.mean(np_pts)),
                                            "test_macro_sd_seeds": float(np.std(np_pts, ddof=1)),
                                            "test_macro_ic95": ci(np.mean([B[k] for k in npk], axis=0))}
                entry["delta_symile_minus_nopretrain"] = {
                    "point": entry["Symile"]["test_macro"] - float(np.mean(np_pts)),
                    "ic95": ci(d), "p_boot": p_boot(d)}
                s_, n_, dd = entry["Symile"], entry["NoPretrain_mean"], entry["delta_symile_minus_nopretrain"]
                print(f"{dom:9s} {rep:9s} Symile {s_['test_macro']:.3f} [{s_['test_macro_ic95'][0]:.3f}–{s_['test_macro_ic95'][1]:.3f}]"
                      f" | NoPretrain {n_['test_macro']:.3f}±{n_['test_macro_sd_seeds']:.3f}"
                      f" | Δ {dd['point']:+.3f} [{dd['ic95'][0]:+.3f}, {dd['ic95'][1]:+.3f}] p={dd['p_boot']:.3f}", flush=True)
                if "CLIP" in entry:
                    dc = B["Symile"] - B["CLIP"]
                    entry["delta_symile_minus_clip"] = {
                        "point": entry["Symile"]["test_macro"] - entry["CLIP"]["test_macro"],
                        "ic95": ci(dc), "p_boot": p_boot(dc)}
                    c_, dcc = entry["CLIP"], entry["delta_symile_minus_clip"]
                    print(f"   CLIP-control {dom:9s} {rep:9s} CLIP {c_['test_macro']:.3f} "
                          f"[{c_['test_macro_ic95'][0]:.3f}–{c_['test_macro_ic95'][1]:.3f}]"
                          f" | Δ Symile−CLIP {dcc['point']:+.3f} [{dcc['ic95'][0]:+.3f}, {dcc['ic95'][1]:+.3f}]"
                          f" p={dcc['p_boot']:.3f}", flush=True)
            else:
                e = entry["Raw"]
                print(f"{dom:9s} {'Lab brut':9s} {e['test_macro']:.3f} [{e['test_macro_ic95'][0]:.3f}–{e['test_macro_ic95'][1]:.3f}]", flush=True)
            full[dom][rep] = entry
    results["full_train"] = full

    if not args.no_fractions:
        print("\n" + "=" * 78)
        print(f"B. EFFICACITÉ EN LABELS — test macro-AUROC, moyenne ± ET sur {N_REPEATS} tirages")
        print("=" * 78)
        frac_res = {}
        ini_np = f"NoPretrain{NP_SEEDS[0]}"
        for dom in ("Cardiac", "Thoracic"):
            frac_res[dom] = {}
            for rep in REPS:
                frac_res[dom][rep] = {}
                for f in FRACTIONS:
                    vals = {"Symile": [], ini_np: []}
                    if "CLIP" in R["train"]:
                        vals["CLIP"] = []
                    for r in range(N_REPEATS):
                        idx = subsample(Y["train"][dom], f, np.random.default_rng(1000 + r))
                        for ini in vals:
                            _, Pte, _ = probe(R["train"][ini][rep][idx], Y["train"][dom][idx],
                                              R["val"][ini][rep], Y["val"][dom], R["test"][ini][rep])
                            vals[ini].append(float(np.nanmean(auc_cols(Y["test"][dom], Pte))))
                    d = np.array(vals["Symile"]) - np.array(vals[ini_np])
                    frac_res[dom][rep][f"{f:.2f}"] = {
                        "n_train": int(round(f * len(Y["train"][dom]))),
                        "Symile": vals["Symile"], "NoPretrain": vals[ini_np],
                        "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1))}
                    print(f"{dom:9s} {rep:9s} {f:5.0%}  Symile {np.mean(vals['Symile']):.3f}±{np.std(vals['Symile'], ddof=1):.3f}"
                          f" | NoPretrain {np.mean(vals[ini_np]):.3f}±{np.std(vals[ini_np], ddof=1):.3f}"
                          f" | Δ {d.mean():+.3f}±{d.std(ddof=1):.3f}", flush=True)
                    if "CLIP" in vals:
                        frac_res[dom][rep][f"{f:.2f}"]["CLIP"] = vals["CLIP"]
                        print(f"   CLIP-control {dom:9s} {rep:9s} {f:5.0%}  CLIP "
                              f"{np.mean(vals['CLIP']):.3f}±{np.std(vals['CLIP'], ddof=1):.3f}", flush=True)
                fr = full[dom][rep]
                frac_res[dom][rep]["1.00"] = {"Symile": [fr["Symile"]["test_macro"]],
                                              "NoPretrain": [fr[ini_np]["test_macro"]]}
        results["label_efficiency"] = frac_res
        results["protocol"]["fractions"] = FRACTIONS + [1.0]
        results["protocol"]["n_repeats"] = N_REPEATS
        results["protocol"]["fractions_nopretrain_seed"] = NP_SEEDS[0]

    results["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p = os.path.join(out_dir, "results_linear_probe_v14.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nRésultats : {p}")

if __name__ == "__main__":
    main()
