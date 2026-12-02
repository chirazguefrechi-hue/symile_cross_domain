"""Summarize linear probes of Symile and CLIP checkpoints across pretraining seeds."""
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

REPS = ["CXR", "ECG", "Lab", "Trimodal"]
HERE = os.path.dirname(os.path.abspath(__file__))


def default_v15_dir():
    path = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")
    loader = SourceFileLoader("train_v12", path)
    spec = importlib.util.spec_from_loader("train_v12", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod.MODEL_SAVE_DIR


def msd(v):
    v = np.asarray(v, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v15_dir", nargs="?", default=None,
                    help="dossier v15 (par défaut : celui défini dans config.py)")
    ap.add_argument("--tags", nargs="+", default=["pt_s43", "pt_s44"])
    a = ap.parse_args()
    if a.v15_dir is None:
        a.v15_dir = default_v15_dir()

    runs = {"s42": os.path.join(a.v15_dir, "probe_v14", "results_linear_probe_v14.json")}
    runs.update({t: os.path.join(a.v15_dir, t, "probe_v14", "results_linear_probe_v14.json") for t in a.tags})
    R = {}
    for k, p in runs.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"{k} : {p}")
        R[k] = json.load(open(p, encoding="utf-8"))
        if "CLIP" not in R[k]["full_train"]["Cardiac"]["ECG"]:
            raise RuntimeError(f"{k} : pas de résultats CLIP dans {p}")
    keys = list(R)
    print(f"Graines de pré-entraînement : {keys}")

    out = {"runs": keys, "full_train": {}, "label_efficiency": {}}
    print("\n" + "=" * 96)
    print("A. SONDE LINÉAIRE, 100 % du train — macro-AUROC test par graine de pré-entraînement")
    print("=" * 96)
    for dom in ("Cardiac", "Thoracic"):
        out["full_train"][dom] = {}
        for rep in REPS:
            e = {k: R[k]["full_train"][dom][rep] for k in keys}
            sym = [e[k]["Symile"]["test_macro"] for k in keys]
            clip = [e[k]["CLIP"]["test_macro"] for k in keys]
            nop = [e[k]["NoPretrain_mean"]["test_macro"] for k in keys]
            dsc = [e[k]["delta_symile_minus_clip"]["point"] for k in keys]
            ci = [e[k]["delta_symile_minus_clip"]["ic95"] for k in keys]
            dsn = [e[k]["delta_symile_minus_nopretrain"]["point"] for k in keys]
            dcn = [c - n for c, n in zip(clip, nop)]
            n_clip = sum(hi < 0 for lo, hi in ci)
            n_sym = sum(lo > 0 for lo, hi in ci)
            m = {"Symile": msd(sym), "CLIP": msd(clip), "NoPretrain": msd(nop),
                 "Symile-CLIP": msd(dsc), "Symile-NoPretrain": msd(dsn), "CLIP-NoPretrain": msd(dcn)}
            print(f"\n{dom:9s} {rep:9s}")
            for nm, vals in (("Symile", sym), ("CLIP", clip), ("NoPretrain", nop)):
                print(f"   {nm:18s} " + "  ".join(f"{v:.3f}" for v in vals)
                      + f"   | {m[nm][0]:.3f} ± {m[nm][1]:.3f}")
            print(f"   {'Δ Symile−CLIP':18s} " + "  ".join(f"{v:+.3f}" for v in dsc)
                  + f"   | {m['Symile-CLIP'][0]:+.3f} ± {m['Symile-CLIP'][1]:.3f}"
                  + f"   (IC excluant 0 : CLIP > Symile {n_clip}/{len(keys)}, Symile > CLIP {n_sym}/{len(keys)})")
            print(f"   {'Δ Symile−NoPretr.':18s} " + "  ".join(f"{v:+.3f}" for v in dsn)
                  + f"   | {m['Symile-NoPretrain'][0]:+.3f} ± {m['Symile-NoPretrain'][1]:.3f}")
            print(f"   {'Δ CLIP−NoPretr.':18s} " + "  ".join(f"{v:+.3f}" for v in dcn)
                  + f"   | {m['CLIP-NoPretrain'][0]:+.3f} ± {m['CLIP-NoPretrain'][1]:.3f}")
            out["full_train"][dom][rep] = {
                "per_run": {k: {"Symile": s, "CLIP": c, "NoPretrain": n, "delta_symile_minus_clip": d,
                                "delta_symile_minus_clip_ic95": i}
                            for k, s, c, n, d, i in zip(keys, sym, clip, nop, dsc, ci)},
                "mean_sd": {nm: list(v) for nm, v in m.items()},
                "n_ci_clip_better": n_clip, "n_ci_symile_better": n_sym}

    print("\n" + "=" * 96)
    print("B. EFFICACITÉ EN LABELS — moyenne des tirages par graine, puis moyenne ± ET entre graines")
    print("=" * 96)
    for dom in ("Cardiac", "Thoracic"):
        out["label_efficiency"][dom] = {}
        for rep in REPS:
            out["label_efficiency"][dom][rep] = {}
            fr = [f for f in R[keys[0]]["label_efficiency"][dom][rep] if f != "1.00"]
            for f in fr:
                sym = [float(np.mean(R[k]["label_efficiency"][dom][rep][f]["Symile"])) for k in keys]
                clip = [float(np.mean(R[k]["label_efficiency"][dom][rep][f]["CLIP"])) for k in keys]
                nop = [float(np.mean(R[k]["label_efficiency"][dom][rep][f]["NoPretrain"])) for k in keys]
                ms, mc, mn = msd(sym), msd(clip), msd(nop)
                print(f"{dom:9s} {rep:9s} {float(f):5.0%}  Symile {ms[0]:.3f}±{ms[1]:.3f} | "
                      f"CLIP {mc[0]:.3f}±{mc[1]:.3f} | NoPretrain {mn[0]:.3f}±{mn[1]:.3f}")
                out["label_efficiency"][dom][rep][f] = {"Symile": sym, "CLIP": clip, "NoPretrain": nop}

    p = os.path.join(a.v15_dir, "results_pretrain_seeds_v15.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nRésultats : {p}")


if __name__ == "__main__":
    main()
