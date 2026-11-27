"""Result tables with patient-level bootstrap confidence intervals."""
import importlib.util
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
EVAL = os.path.join(HERE, "symile_thoracic_evaluate_test_v13_fix2.py")

def _load(name, path):
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

def fmt(v, lo, hi):
    return f"{v:.3f} [{lo:.3f}--{hi:.3f}]"

def main():
    E = _load("evaluate_fix2", EVAL)
    T = E._load("train_v12", E.TRAIN_V12)
    C = E._load("thoracic_common", E.COMMON)
    seeds, n_boot = E.DEFAULT_SEEDS, E.N_BOOT_DEFAULT

    Yc, Sc, Hc, Pc = E.load_cardiac_preds(T, seeds)
    Yt, St, Ht, Pt, _ = E.load_thoracic_preds(T, seeds)
    assert np.array_equal(Hc, Ht) and np.array_equal(Sc, St), \
        "admissions différentes entre familles (attendu : identiques)"
    Pc, Pt = E.add_late_fusion(Pc), E.add_late_fusion(Pt)
    S = Sc
    arms = E.ARM_ORDER + ["LateFusion", "Trimodal-NoPretrain"]

    fams = {"Cardiac": (Yc, Pc, list(E.CARDIAC)),
            "Thoracic": (Yt, Pt, list(C.THORACIC_SHORT))}
    out = {}
    for fam, (Y, P, names) in fams.items():
        b_auc, b_ap = E.boot_family(Y, P, S, n_boot, arms, with_ap=True)
        auc, ap = E.point_family(Y, P, arms)
        out[fam] = (b_auc, b_ap, auc, ap, names, Y)

        print("\n" + "=" * 74)
        print(f"{fam.upper()} — test AUROC (seed ensemble), IC95 bootstrap patient n={n_boot}")
        print("=" * 74)
        print("% Arm & Macro & " + " & ".join(names) + r" \\")
        for a in arms:
            m = np.nanmean(b_auc[a], axis=1)
            lo, hi = E.ci95(m)
            clo, chi = E.ci95(b_auc[a], axis=0)
            cells = [fmt(np.nanmean(auc[a]), lo, hi)] + \
                    [fmt(auc[a][c], clo[c], chi[c]) for c in range(len(names))]
            print(f"{a} & " + " & ".join(cells) + r" \\")

        print(f"\n{fam} — macro-AUPRC (prévalence par label : "
              + ", ".join(f"{n}={np.nanmean(Y[:, i][~np.isnan(Y[:, i])]):.3f}"
                          for i, n in enumerate(names)) + ")")
        for a in arms:
            m = np.nanmean(b_ap[a], axis=1)
            lo, hi = E.ci95(m)
            print(f"   {a:20s} {fmt(np.nanmean(ap[a]), lo, hi)}")

        print(f"\n{fam} — deltas appariés de macro-AUROC")
        macro_b = {a: np.nanmean(b_auc[a], axis=1) for a in arms}
        macro_p = {a: float(np.nanmean(auc[a])) for a in arms}
        bi = max(["CXR+Lab", "CXR+ECG", "ECG+Lab"], key=lambda a: macro_p[a])
        uni = max(["Lab-only", "CXR-only", "ECG-only"], key=lambda a: macro_p[a])
        for ref in ("LateFusion", bi, uni):
            d = macro_b["Trimodal"] - macro_b[ref]
            lo, hi = E.ci95(d)
            print(f"   Trimodal − {ref:12s} {macro_p['Trimodal'] - macro_p[ref]:+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}]  p boot = {E.boot_p(d):.4f}")

    print("\n" + "=" * 74)
    print("MACRO-AUROC PAR GRAINE (moyenne ± écart-type, 4 graines)")
    print("=" * 74)
    for fam, sub, suffix in (("Cardiac", "seeds_v13", ""),
                             ("Thoracic", "seeds_thoracic_v13", "_thoracic")):
        print(f"{fam}:")
        for a in E.ARM_ORDER + ["Trimodal-NoPretrain"]:
            vals = []
            for s in seeds:
                d = np.load(os.path.join(T.MODEL_SAVE_DIR, sub,
                                         f"test_{E.KEY[a]}{suffix}_seed{s}.npz"),
                            allow_pickle=False)
                vals.append(E.masked_macro_auroc(d["y_test"], d["ptest"]))
            print(f"   {a:20s} {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}")

if __name__ == "__main__":
    main()
