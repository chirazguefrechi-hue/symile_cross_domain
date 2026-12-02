"""Compare fine-tuned trimodal models initialized from other checkpoints with the Symile and NoSymile arms."""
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

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "symile_thoracic_evaluate_test_v13_fix2.py")


def _load(name, path):
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def load_variant(E, T, tag, fam, seeds, ref, arm="Trimodal"):
    sub, suffix = ("seeds_v13", "") if fam == "Cardiac" else ("seeds_thoracic_v13", "_thoracic")
    sdir = os.path.join(T.MODEL_SAVE_DIR, tag, sub)
    key = arm.replace("+", "_").replace("-", "_")
    paths = {arm: [os.path.join(sdir, f"test_{key}{suffix}_seed{s}.npz") for s in seeds]}
    Y, S, H, P, _ = E._load_family(paths, f"{fam} {tag}", check_fix2=(fam == "Thoracic"))
    assert np.array_equal(H, ref["H"]) and np.array_equal(S, ref["S"]), \
        f"[{tag}] admissions différentes de l'analyse principale"
    assert np.array_equal(np.nan_to_num(Y, nan=-9), np.nan_to_num(ref["Y"], nan=-9)), \
        f"[{tag}] labels différents de l'analyse principale"
    per_seed = [E.masked_macro_auroc(Y, np.load(p, allow_pickle=False)["ptest"])
                for p in paths[arm]]
    return P[arm], per_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True,
                    help="sous-dossiers de v15 contenant les modèles trimodaux à comparer")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--arm", default="Trimodal", help="bras comparé (Trimodal, Lab-only, ...)")
    a = ap.parse_args()

    E = _load("evaluate_fix2", EVAL)
    T = E._load("train_v12", E.TRAIN_V12)
    C = E._load("thoracic_common", E.COMMON)
    seeds = a.seeds or E.DEFAULT_SEEDS
    n_boot = a.n_boot or E.N_BOOT_DEFAULT

    Yc, Sc, Hc, Pc = E.load_cardiac_preds(T, seeds)
    Yt, St, Ht, Pt, _ = E.load_thoracic_preds(T, seeds)
    fams = {"Cardiac": (Yc, Sc, Hc, Pc, list(E.CARDIAC)),
            "Thoracic": (Yt, St, Ht, Pt, list(C.THORACIC_SHORT))}

    out = {"seeds": seeds, "n_boot": n_boot, "tags": a.tags, "arm": a.arm, "domains": {}}
    for fam, (Y, S, H, P, names) in fams.items():
        ref = {"Y": Y, "S": S, "H": H}
        if a.arm == "Trimodal":
            arms = {"Symile-init": P["Trimodal"], "NoSymile": P["Trimodal-NoPretrain"]}
        else:
            arms = {"Symile-init": P[a.arm]}
        refs = list(arms)
        seed_vals = {}
        for tag in a.tags:
            arms[tag], seed_vals[tag] = load_variant(E, T, tag, fam, seeds, ref, a.arm)
        names_arms = list(arms)
        auc, ap_ = E.point_family(Y, arms, names_arms)
        b_auc, _ = E.boot_family(Y, arms, S, n_boot, names_arms)
        macro_b = {k: np.nanmean(b_auc[k], axis=1) for k in names_arms}
        macro_p = {k: float(np.nanmean(auc[k])) for k in names_arms}

        print("\n" + "=" * 78)
        print(f"{fam.upper()} — bras {a.arm} — test AUROC (ensemble de {len(seeds)} graines), IC95 bootstrap patient n={n_boot}")
        print("=" * 78)
        print(f"{'bras':22s} {'macro':>24s}  " + "  ".join(f"{n:>10s}" for n in names))
        dom = {"labels": names, "arms": {}, "contrasts": {}}
        for k in names_arms:
            lo, hi = E.ci95(macro_b[k])
            print(f"{k:22s} {macro_p[k]:.3f} [{lo:.3f}, {hi:.3f}]      "
                  + "  ".join(f"{v:10.3f}" for v in auc[k]))
            dom["arms"][k] = {"macro": macro_p[k], "macro_ic95": [float(lo), float(hi)],
                              "per_label": dict(zip(names, map(float, auc[k]))),
                              "per_label_auprc": dict(zip(names, map(float, ap_[k])))}
            if k in seed_vals:
                v = np.array(seed_vals[k])
                dom["arms"][k]["per_seed_macro"] = v.tolist()
                print(f"{'':22s} par graine : {v.mean():.3f} ± {v.std(ddof=1):.3f}")

        print(f"\n{fam} — deltas appariés de macro-AUROC")
        for tag in a.tags:
            for refk in refs:
                d = macro_b[tag] - macro_b[refk]
                lo, hi = E.ci95(d)
                pt = macro_p[tag] - macro_p[refk]
                p = E.boot_p(d)
                print(f"   {tag} − {refk:12s} {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]  p boot = {p:.4f}")
                dom["contrasts"][f"{tag} - {refk}"] = {"point": pt, "ic95": [float(lo), float(hi)],
                                                       "p_boot": float(p)}
        out["domains"][fam] = dom

    path = os.path.join(T.MODEL_SAVE_DIR, f"results_compare_{a.arm}_{'_'.join(a.tags)}_v15.json" if a.arm != "Trimodal" else f"results_compare_init_{'_'.join(a.tags)}_v15.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nRésultats : {path}")


if __name__ == "__main__":
    main()
