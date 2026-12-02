"""Patient-level bootstrap confidence intervals for the calibration of the trimodal model."""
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
    K = _load("calibration_v14", os.path.join(HERE, "symile_calibration_v14.py"))
    E = K._load("evaluate_fix2", K.EVAL)
    T = E._load("train_v12", E.TRAIN_V12)
    C = E._load("thoracic_common", E.COMMON)
    seeds, n_boot = E.DEFAULT_SEEDS, E.N_BOOT_DEFAULT

    Yc, Sc, Hc, Pc = E.load_cardiac_preds(T, seeds)
    Yt, St, Ht, Pt, _ = E.load_thoracic_preds(T, seeds)
    assert np.array_equal(Hc, Ht)
    Yvc, Pvc = K.load_val(E, T, seeds, "cardiac")
    Yvt, Pvt = K.load_val(E, T, seeds, "thoracic")
    fams = {"Cardiac": (Yc, Pc, Yvc, Pvc, list(E.CARDIAC)),
            "Thoracic": (Yt, Pt, Yvt, Pvt, list(C.THORACIC_SHORT))}
    keys = ["brier", "ece", "intercept_citl", "slope"]
    boots = list(E.cluster_indices(Sc, n_boot))

    res = {"n_boot": n_boot, "arm": "Trimodal",
           "note": "Platt scaling fitted once on the validation set; test admissions resampled by patient"}
    print(f"Trimodal model, test set, 95% patient-level bootstrap CI ({n_boot} resamples)")
    print(f"{'Label':9s} {'':5s} {'Brier':>21s} {'ECE':>21s} {'CITL':>23s} {'Slope':>21s}")
    for fam, (Y, P, Yv, Pv, names) in fams.items():
        res[fam] = {}
        for c, n in enumerate(names):
            mv = ~np.isnan(Yv[:, c])
            a, b = K.fit_logistic(K.logit(Pv["Trimodal"][mv, c]), Yv[mv, c])
            rec_all = 1 / (1 + np.exp(-(a + b * K.logit(P["Trimodal"][:, c]))))
            out = {}
            for kind, PP in (("raw", P["Trimodal"][:, c]), ("recalibrated", rec_all)):
                m = ~np.isnan(Y[:, c])
                point = K.calib(Y[m, c], PP[m])
                bs = {k: [] for k in keys}
                for idx in boots:
                    yb, pb = Y[idx, c], PP[idx]
                    mb = ~np.isnan(yb)
                    cb = K.calib(yb[mb], pb[mb])
                    for k in keys:
                        bs[k].append(cb[k])
                out[kind] = {k: {"value": point[k], "ic95": [float(x) for x in E.ci95(np.array(bs[k]))]}
                             for k in keys}
                row = "  ".join(f"{out[kind][k]['value']:+.3f} [{out[kind][k]['ic95'][0]:+.3f},{out[kind][k]['ic95'][1]:+.3f}]"
                                for k in keys)
                print(f"{n:9s} {kind[:5]:5s} {row}")
            res[fam][n] = out
    with open("results_calibration_ci_v15.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("\nResults: results_calibration_ci_v15.json")


if __name__ == "__main__":
    main()
