"""Calibration (Brier, ECE, CITL, slope) before and after Platt scaling; operating points."""
import importlib.util
import json
import os
import sys
from importlib.machinery import SourceFileLoader

import numpy as np
from sklearn.metrics import roc_curve

for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "symile_thoracic_evaluate_test_v13_fix2.py")
EPS = 1e-6

def _load(name, path):
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

def load_val(E, T, seeds, family):
    sub, suf = ("seeds_v13", "") if family == "cardiac" else ("seeds_thoracic_v13", "_thoracic")
    sdir = os.path.join(T.MODEL_SAVE_DIR, sub)
    ref, P = None, {}
    for a in E.ARM_ORDER + E.EXTRA_ARMS:
        ps = []
        for s in seeds:
            p = os.path.join(sdir, f"val_{E.KEY[a]}{suf}_seed{s}.npz")
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            d = np.load(p, allow_pickle=False)
            H = d["hadm_val"].astype(np.int64)
            if ref is None:
                ref = dict(H=H, Y=d["y_val"].astype(float))
            else:
                assert np.array_equal(H, ref["H"]), f"hadm_val différents ({p})"
            ps.append(d["pval"])
        P[a] = np.mean(ps, axis=0)
    P["LateFusion"] = (P["Lab-only"] + P["CXR-only"] + P["ECG-only"]) / 3.0
    return ref["Y"], P

def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))

def fit_logistic(x, y, offset=None, slope=True, iters=50):
    X = np.column_stack([np.ones_like(x), x]) if slope else np.ones((len(x), 1))
    off = np.zeros_like(x) if offset is None else offset
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta + off
        mu = 1 / (1 + np.exp(-eta))
        W = np.clip(mu * (1 - mu), 1e-9, None)
        g = X.T @ (y - mu)
        Hm = X.T @ (X * W[:, None])
        step = np.linalg.solve(Hm + 1e-9 * np.eye(len(beta)), g)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta

def ece(y, p, n_bins=10):
    q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)

def calib(y, p):
    lp = logit(p)
    citl = fit_logistic(lp, y, offset=lp, slope=False)[0]
    a, b = fit_logistic(lp, y)
    return {"prevalence": float(y.mean()), "mean_pred": float(p.mean()),
            "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p),
            "intercept_citl": float(citl), "slope": float(b)}

def platt(y_val, p_val, p_test):
    a, b = fit_logistic(logit(p_val), y_val)
    return 1 / (1 + np.exp(-(a + b * logit(p_test))))

def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])

def threshold_metrics(y, p, t):
    pred = p >= t
    tp = np.sum(pred & (y == 1)); fn = np.sum(~pred & (y == 1))
    tn = np.sum(~pred & (y == 0)); fp = np.sum(pred & (y == 0))
    div = lambda a, b: float(a / b) if b > 0 else np.nan
    return {"sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn)}

def main():
    E = _load("evaluate_fix2", EVAL)
    T = E._load("train_v12", E.TRAIN_V12)
    C = E._load("thoracic_common", E.COMMON)
    seeds, n_boot = E.DEFAULT_SEEDS, E.N_BOOT_DEFAULT

    Yc, Sc, Hc, Pc = E.load_cardiac_preds(T, seeds)
    Yt, St, Ht, Pt, _ = E.load_thoracic_preds(T, seeds)
    assert np.array_equal(Hc, Ht)
    Pc, Pt = E.add_late_fusion(Pc), E.add_late_fusion(Pt)
    Yvc, Pvc = load_val(E, T, seeds, "cardiac")
    Yvt, Pvt = load_val(E, T, seeds, "thoracic")
    S = Sc
    arms = E.ARM_ORDER + ["LateFusion", "Trimodal-NoPretrain"]
    fams = {"Cardiac": (Yc, Pc, Yvc, Pvc, list(E.CARDIAC)),
            "Thoracic": (Yt, Pt, Yvt, Pvt, list(C.THORACIC_SHORT))}

    res = {"n_test": int(len(Hc)), "n_boot": n_boot, "seeds": seeds,
           "note": "test predictions = seed ensemble; Platt recalibration and "
                   "thresholds fitted on validation only"}
    rel = {}
    for fam, (Y, P, Yv, Pv, names) in fams.items():
        res[fam] = {}
        print("\n" + "=" * 92)
        print(f"{fam.upper()} — calibration sur le test (brut → recalibré Platt sur la validation)")
        print("=" * 92)
        print(f"{'Bras':20s} {'Label':9s} {'Prév':>5s} {'Moy.p':>6s} {'Brier':>6s} {'ECE':>6s}"
              f" {'CITL':>6s} {'Pente':>6s} | {'Moy.p':>6s} {'Brier':>6s} {'ECE':>6s} {'CITL':>6s} {'Pente':>6s}")
        for a in arms:
            res[fam][a] = {}
            for c, n in enumerate(names):
                m, mv = ~np.isnan(Y[:, c]), ~np.isnan(Yv[:, c])
                y, p = Y[m, c], P[a][m, c]
                pr = platt(Yv[mv, c], Pv[a][mv, c], p)
                raw, rec = calib(y, p), calib(y, pr)
                res[fam][a][n] = {"raw": raw, "recalibrated": rec}
                print(f"{a:20s} {n:9s} {raw['prevalence']:5.3f} {raw['mean_pred']:6.3f} {raw['brier']:6.3f}"
                      f" {raw['ece']:6.3f} {raw['intercept_citl']:+6.2f} {raw['slope']:6.2f} |"
                      f" {rec['mean_pred']:6.3f} {rec['brier']:6.3f} {rec['ece']:6.3f}"
                      f" {rec['intercept_citl']:+6.2f} {rec['slope']:6.2f}")
                if a == "Trimodal":
                    rel[(fam, n)] = (y, p, pr)

        print(f"\n{fam} — Trimodal, seuil de Youden choisi sur la validation (test, IC95 bootstrap patient)")
        thr_res = {}
        for c, n in enumerate(names):
            m, mv = ~np.isnan(Y[:, c]), ~np.isnan(Yv[:, c])
            t = youden(Yv[mv, c], Pv["Trimodal"][mv, c])
            pt = threshold_metrics(Y[m, c], P["Trimodal"][m, c], t)
            bs = {k: [] for k in list(pt) + ["brier"]}
            for idx in E.cluster_indices(S, n_boot):
                yb, pb = Y[idx, c], P["Trimodal"][idx, c]
                mb = ~np.isnan(yb)
                yb, pb = yb[mb], pb[mb]
                for k, v in threshold_metrics(yb, pb, t).items():
                    bs[k].append(v)
                bs["brier"].append(np.mean((pb - yb) ** 2))
            out = {"threshold_val": t}
            for k, v in pt.items():
                lo, hi = E.ci95(np.array(bs[k], dtype=float))
                out[k] = {"value": v, "ic95": [float(lo), float(hi)]}
            lo, hi = E.ci95(np.array(bs["brier"]))
            out["brier_ic95"] = [float(lo), float(hi)]
            thr_res[n] = out
            print(f"   {n:9s} seuil={t:.3f}  Se={pt['sensitivity']:.3f} [{out['sensitivity']['ic95'][0]:.3f}–{out['sensitivity']['ic95'][1]:.3f}]"
                  f"  Sp={pt['specificity']:.3f} [{out['specificity']['ic95'][0]:.3f}–{out['specificity']['ic95'][1]:.3f}]"
                  f"  VPP={pt['ppv']:.3f}  VPN={pt['npv']:.3f}")
        res[fam]["Trimodal_threshold"] = thr_res

    with open("results_calibration_v14.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("\nRésultats : results_calibration_v14.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTE, GRID, RAW = "#1F2933", "#5F6B76", "#E3E6E8", "#9AA5B1"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.9), sharex=True, sharey=True)
    titles = {"PNA": "Pneumonia", "EDEMA": "Edema", "EFFUSION": "Pleural effusion"}

    def curve(y, p, n_bins=10):
        q = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, n_bins - 1)
        xs = [p[idx == b].mean() for b in range(n_bins) if (idx == b).any()]
        ys = [y[idx == b].mean() for b in range(n_bins) if (idx == b).any()]
        return xs, ys

    for ax, ((fam, n), (y, p, pr)) in zip(axes.ravel(), rel.items()):
        ax.plot([0, 1], [0, 1], color=MUTE, lw=0.6, ls=(0, (2, 2)))
        x1, y1 = curve(y, p); x2, y2 = curve(y, pr)
        ax.plot(x1, y1, "o-", color=RAW, ms=3, lw=1.0, label="Raw")
        ax.plot(x2, y2, "o-", color=INK, ms=3, lw=1.2, label="Recalibrated (validation)")
        ax.set_title(titles.get(n, n), fontsize=8.5, fontweight="bold", color=INK)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for ax in axes[1]: ax.set_xlabel("Mean predicted probability")
    for ax in axes[:, 0]: ax.set_ylabel("Observed frequency")
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=7)
    fig.text(0.005, 0.73, "Cardiac", rotation=90, color=MUTE, va="center")
    fig.text(0.005, 0.30, "Thoracic", rotation=90, color=MUTE, va="center")
    fig.tight_layout(rect=(0.015, 0, 1, 1))
    fig.savefig("figS2_calibration.pdf"); fig.savefig("figS2_calibration.png", dpi=200)
    print("Figure : figS2_calibration.pdf")

if __name__ == "__main__":
    main()
