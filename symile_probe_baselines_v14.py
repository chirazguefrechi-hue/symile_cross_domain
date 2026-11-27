"""Linear-probe references without contrastive pretraining (ImageNet, raw laboratory values)."""
import importlib.util
import json
import os
import sys
from importlib.machinery import SourceFileLoader

import numpy as np

for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))

def _load(name, path):
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

def main():
    LP = _load("linear_probe_v14", os.path.join(HERE, "symile_linear_probe_v14.py"))
    T = LP._load("train_v12", LP.TRAIN_V12)
    C = LP._load("thoracic_common", LP.COMMON)
    out_dir = os.path.join(T.MODEL_SAVE_DIR, "probe_v14")
    F = {}
    for s in ("train", "val", "test"):
        p = os.path.join(out_dir, f"feats_{s}.npz")
        if not os.path.exists(p):
            sys.exit(f"Cache introuvable : {p} — lancer d'abord symile_linear_probe_v14.py")
        F[s] = dict(np.load(p))

    sym, nps, _clip = LP.build_encoders(T)
    table = C.load_raw_codes(T.PATH_SYMILE_CSV)
    Y = {s: {"Cardiac": F[s]["y"].astype(float),
             "Thoracic": C.primary_labels(table.loc[F[s]["hadm"]].to_numpy()).astype(float)}
         for s in F}
    s0 = LP.NP_SEEDS[0]

    def reps(f):
        sym_cxr = LP.cxr_proj(sym.enc_cxr, f["bb_sym"])
        return {
            "CXR Symile (256-d)":        sym_cxr,
            "CXR Symile backbone (512-d)": f["bb_sym"],
            "CXR ImageNet (512-d, raw)":  f["bb_imnet"],
            "Lab Symile":                 f["lab_sym"],
            "Lab raw percentiles":        f["lab_raw"],
            "Trimodal Symile":            np.concatenate([sym_cxr, f["ecg_sym"], f["lab_sym"]], 1),
            "Trimodal best non-Symile":   np.concatenate([f["bb_imnet"], f[f"ecg_np{s0}"], f["lab_raw"]], 1),
        }
    R = {s: reps(F[s]) for s in F}
    pairs = [("CXR Symile (256-d)", "CXR ImageNet (512-d, raw)"),
             ("CXR Symile backbone (512-d)", "CXR ImageNet (512-d, raw)"),
             ("Lab Symile", "Lab raw percentiles"),
             ("Trimodal Symile", "Trimodal best non-Symile")]
    subj = F["test"]["subject"]
    res = {}
    for dom in ("Cardiac", "Thoracic"):
        preds = {}
        for k in R["test"]:
            _, Pte, _ = LP.probe(R["train"][k], Y["train"][dom], R["val"][k], Y["val"][dom], R["test"][k])
            preds[k] = Pte
        B = LP.boot_macro(Y["test"][dom], preds, subj, 2000)
        print("\n" + "=" * 78 + f"\n{dom.upper()} — sonde linéaire, test macro-AUROC [IC95]\n" + "=" * 78)
        res[dom] = {}
        for k in preds:
            pt = float(np.nanmean(LP.auc_cols(Y["test"][dom], preds[k])))
            res[dom][k] = {"test_macro": pt, "ic95": LP.ci(B[k])}
            print(f"   {k:30s} {pt:.3f} [{res[dom][k]['ic95'][0]:.3f}–{res[dom][k]['ic95'][1]:.3f}]")
        print("   Deltas appariés :")
        for a, b in pairs:
            d = B[a] - B[b]
            pt = res[dom][a]["test_macro"] - res[dom][b]["test_macro"]
            res[dom][f"{a} − {b}"] = {"point": pt, "ic95": LP.ci(d), "p_boot": LP.p_boot(d)}
            print(f"   {a:28s} − {b:28s} {pt:+.3f} [{LP.ci(d)[0]:+.3f}, {LP.ci(d)[1]:+.3f}] p={LP.p_boot(d):.3f}")
    p = os.path.join(out_dir, "results_probe_baselines_v14.json")
    json.dump(res, open(p, "w", encoding="utf-8"), indent=2)
    print(f"\nRésultats : {p}")

if __name__ == "__main__":
    main()
