"""Validation analyses: Shapley values, permutation ablation, Integrated Gradients."""
import sys as _sys
for _st in (_sys.stdout, _sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass
import argparse
import datetime
import importlib.util
import json
import os
from importlib.machinery import SourceFileLoader
from itertools import combinations
from math import factorial

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_V12_SCRIPT = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")

SEED = 42
TASKS   = ["HF", "AF", "IHD"]
PLAYERS = ["CXR", "Lab", "ECG"]
ARM_ORDER = ["Lab-only", "CXR-only", "ECG-only",
             "CXR+Lab", "CXR+ECG", "ECG+Lab", "Trimodal"]
KEY = {a: a.replace("+", "_").replace("-", "_") for a in ARM_ORDER}
COALITION_ARM = {
    frozenset(["Lab"]): "Lab-only",
    frozenset(["CXR"]): "CXR-only",
    frozenset(["ECG"]): "ECG-only",
    frozenset(["CXR", "Lab"]): "CXR+Lab",
    frozenset(["CXR", "ECG"]): "CXR+ECG",
    frozenset(["Lab", "ECG"]): "ECG+Lab",
    frozenset(PLAYERS): "Trimodal",
}
PLAYER_COLORS = {"CXR": "#A0A0A0", "Lab": "#F5A623", "ECG": "#E8593C"}

DELTA_SPECS = [
    ("Trimodal - ECG+Lab",    "Trimodal",   "ECG+Lab"),
    ("Trimodal - CXR+ECG",    "Trimodal",   "CXR+ECG"),
    ("ECG+Lab - CXR+ECG",     "ECG+Lab",    "CXR+ECG"),
    ("Trimodal - CXR+Lab",    "Trimodal",   "CXR+Lab"),
    ("Trimodal - ECG-only",   "Trimodal",   "ECG-only"),
    ("Trimodal - CXR-only",   "Trimodal",   "CXR-only"),
    ("Trimodal - Lab-only",   "Trimodal",   "Lab-only"),
    ("LateFusion - ECG+Lab",  "LateFusion", "ECG+Lab"),
    ("LateFusion - ECG-only", "LateFusion", "ECG-only"),
    ("LateFusion - Trimodal", "LateFusion", "Trimodal"),
]

def load_v12():
    if not os.path.isfile(TRAIN_V12_SCRIPT):
        raise FileNotFoundError(f"Script v12 introuvable : {TRAIN_V12_SCRIPT}")
    loader = SourceFileLoader("train_v12", TRAIN_V12_SCRIPT)
    spec = importlib.util.spec_from_loader("train_v12", loader)
    T = importlib.util.module_from_spec(spec)
    loader.exec_module(T)
    return T

def load_predictions_from_seeds(seeds_dir, seeds):
    Y, subj = None, None
    P = {a: [] for a in ARM_ORDER}

    for s in seeds:
        for a in ARM_ORDER:
            key = KEY[a]
            p = os.path.join(seeds_dir, f"val_{key}_seed{s}.npz")
            if not os.path.exists(p):
                raise FileNotFoundError(f"Fichier manquant : {p}")
            d = np.load(p, allow_pickle=False)
            P[a].append(d["pval"])
            if Y is None:
                Y = d["y_val"]
            if subj is None and "subject_val" in d:
                subj = d["subject_val"]

    P_mean = {}
    for a in ARM_ORDER:
        if P[a]:
            P_mean[a] = np.mean(P[a], axis=0)
        else:
            raise FileNotFoundError(
                f"Aucun fichier val_{KEY[a]}_seed*.npz trouvé dans {seeds_dir}")

    if Y is None:
        raise FileNotFoundError(f"Aucun fichier .npz trouvé dans {seeds_dir}")
    if subj is None:

        print("   ⚠️  subject_val absent des .npz — bootstrap par admission (pas par patient)")
        subj = np.arange(len(Y))

    return Y, subj, P_mean

def _auc(y, p):
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan

def aucs3(Y, p):
    return np.array([_auc(Y[:, c], p[:, c]) for c in range(3)])

def shapley(v):
    n = len(PLAYERS)
    phi = {}
    for i in PLAYERS:
        others = [p for p in PLAYERS if p != i]
        tot = 0.0
        for k in range(len(others) + 1):
            for combo in combinations(others, k):
                S_ = frozenset(combo)
                w = factorial(len(S_)) * factorial(n - len(S_) - 1) / factorial(n)
                tot += w * (v[S_ | {i}] - v[S_])
        phi[i] = tot
    return phi

def phi_from_values(vals):
    out = {p: np.zeros(4) for p in PLAYERS}
    for c in range(4):
        v = {S_: (float(a[c]) if c < 3 else float(np.nanmean(a)))
             for S_, a in vals.items()}
        ph = shapley(v)
        for p in PLAYERS:
            out[p][c] = ph[p]
    return out

def cluster_indices(subj, n, seed):
    rng = np.random.RandomState(seed)
    _, inv = np.unique(subj, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(inv.max() + 1)]
    G = len(groups)
    for _ in range(n):
        yield np.concatenate([groups[g] for g in rng.randint(0, G, G)])

def ci(x, axis=0):
    lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=axis)
    return lo, hi

def part_a(Y, subj, P, n_boot):
    P["LateFusion"] = (P["Lab-only"] + P["CXR-only"] + P["ECG-only"]) / 3.0
    arms = ARM_ORDER + ["LateFusion"]

    print("\n" + "=" * 72)
    print(f"PARTIE A — {len(Y)} admissions, {len(np.unique(subj))} patients, "
          f"bootstrap par patient n={n_boot}")
    print("=" * 72)

    auc_pt = {a: aucs3(Y, P[a]) for a in arms}

    vals_pt = {frozenset(): np.full(3, 0.5)}
    vals_pt.update({S_: auc_pt[a] for S_, a in COALITION_ARM.items()})
    phi_pt = phi_from_values(vals_pt)

    boot_auc = {a: np.full((n_boot, 3), np.nan) for a in arms}
    boot_phi = {p: np.full((n_boot, 4), np.nan) for p in PLAYERS}
    boot_d_lf = np.full(n_boot, np.nan)

    for b, idx in enumerate(cluster_indices(subj, n_boot, SEED)):
        y = Y[idx]
        cur = {a: aucs3(y, P[a][idx]) for a in arms}
        for a in arms:
            boot_auc[a][b] = cur[a]
        vals = {frozenset(): np.full(3, 0.5)}
        vals.update({S_: cur[a] for S_, a in COALITION_ARM.items()})
        ph = phi_from_values(vals)
        for p in PLAYERS:
            boot_phi[p][b] = ph[p]
        boot_d_lf[b] = (np.nanmean(cur["Trimodal"])
                        - np.nanmean(cur["LateFusion"]))

    res = {"n_admissions": int(len(Y)),
           "n_patients": int(len(np.unique(subj))),
           "n_boot": n_boot,
           "auroc": {}, "shapley_performance": {}, "late_fusion": {}}

    print("\n--- AUROC validation (macro et par pathologie), IC95 par patient ---")
    print(f"{'Bras':11s} {'Macro':>21s}  "
          + "  ".join(f"{t:>21s}" for t in TASKS))
    for a in arms:
        m = np.nanmean(boot_auc[a], axis=1)
        mlo, mhi = ci(m)
        clo, chi_ = ci(boot_auc[a])
        mp = float(np.nanmean(auc_pt[a]))
        print(f"{a:11s} {mp:.3f} [{mlo:.3f}-{mhi:.3f}]  "
              + "  ".join(
                  f"{auc_pt[a][c]:.3f} [{clo[c]:.3f}-{chi_[c]:.3f}]"
                  for c in range(3)))
        res["auroc"][a] = {
            "macro": mp,
            "macro_ic95": [float(mlo), float(mhi)],
            **{t: {"value": float(auc_pt[a][c]),
                   "ic95": [float(clo[c]), float(chi_[c])]}
               for c, t in enumerate(TASKS)}}

    lo, hi = ci(boot_d_lf)
    pt = float(np.nanmean(auc_pt["Trimodal"])
               - np.nanmean(auc_pt["LateFusion"]))
    res["late_fusion"] = {
        "delta_trimodal_minus_latefusion_macro_auroc": {
            "point": pt, "ic95": [float(lo), float(hi)]},
        "definition": "moyenne des probabilités Lab-only, CXR-only, ECG-only"}
    print(f"\nΔ macro-AUROC Trimodal − fusion tardive = {pt:+.4f} "
          f"[{lo:+.4f}, {hi:+.4f}]"
          + ("" if (lo > 0 or hi < 0) else "   (IC95 contient 0)"))

    print("\n--- Deltas appariés de macro-AUROC ---")
    res["paired_deltas"] = {}
    macro_b = {a: np.nanmean(boot_auc[a], axis=1) for a in arms}
    for name, a, b in DELTA_SPECS:
        dist = macro_b[a] - macro_b[b]
        lo_d, hi_d = np.percentile(dist, [2.5, 97.5])
        pt_d = float(np.nanmean(auc_pt[a]) - np.nanmean(auc_pt[b]))
        res["paired_deltas"][name] = {"point": pt_d,
                                      "ic95": [float(lo_d), float(hi_d)]}
        flag = ("" if (lo_d > 0 or hi_d < 0) else "   (IC95 contient 0)")
        print(f"   {name:24s} {pt_d:+.4f} [{lo_d:+.4f}, {hi_d:+.4f}]{flag}")

    print("\n--- Valeurs de Shapley (AUROC, v(∅)=0,5), IC95 par patient ---")
    cols = TASKS + ["Macro"]
    total_macro = float(np.nanmean(vals_pt[frozenset(PLAYERS)])) - 0.5
    for p in PLAYERS:
        lo_, hi_ = ci(boot_phi[p])
        share = phi_pt[p][3] / total_macro if total_macro > 0 else np.nan
        print(f"{p:9s} "
              + "  ".join(f"{phi_pt[p][c]:+.3f} [{lo_[c]:+.3f},{hi_[c]:+.3f}]"
                          for c in range(4))
              + f"   {share*100:5.1f} %")
        res["shapley_performance"][p] = {
            c: {"value": float(phi_pt[p][i]),
                "ic95": [float(lo_[i]), float(hi_[i])]}
            for i, c in enumerate(cols)}
        res["shapley_performance"][p]["share_of_macro_gain"] = float(share)

    chk = sum(phi_pt[p][3] for p in PLAYERS)
    print(f"Contrôle efficience : Σφ = {chk:.4f}  "
          f"vs  AUROC(Trimodal) − 0,5 = {total_macro:.4f}")
    return res, phi_pt, boot_phi

def build_val(T):
    lm = getattr(T, "PATH_LAB_MEANS_OUT", None)
    if lm and os.path.exists(lm):
        lab_means = np.load(lm)
    else:
        print("   lab_means : reconstruction depuis le train")
        tr = T.TrimodalDataset(
            T.PATH_IMG_TRAIN, T.PATH_LABS_TRAIN, T.PATH_ECG_TRAIN,
            T.PATH_HADM_TRAIN, T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV,
            split="train", augment=False)
        lab_means = tr.lab_means
    val = T.TrimodalDataset(
        T.PATH_IMG_VAL, T.PATH_LABS_VAL, T.PATH_ECG_VAL, T.PATH_HADM_VAL,
        T.PATH_SYMILE_CSV, T.PATH_LABELS_CSV, split="val", augment=False,
        lab_percentile_means=lab_means)
    return val, np.asarray(lab_means, dtype=np.float32)

def collect(model, loader, device):
    import torch
    model.eval()
    EC, EL, EE, LV = [], [], [], []
    with torch.no_grad():
        for batch in loader:

            cxr, labs, ecg = batch[0], batch[1], batch[2]
            EC.append(model.enc_cxr(cxr.to(device)).cpu())
            EL.append(model.enc_lab(labs.to(device)).cpu())
            EE.append(model.enc_ecg(ecg.to(device)).cpu())
            LV.append(labs)
    return [torch.cat(EC), torch.cat(EL), torch.cat(EE)], torch.cat(LV)

def part_b(tri, E, Y, device, n_perm, P_trimodal):
    import torch
    rng = np.random.RandomState(SEED)
    N = Y.shape[0]
    E_dev = [e.to(device) for e in E]

    def probs_from_emb(emb_list):
        with torch.no_grad():
            e_cxr, e_lab, e_ecg = emb_list

            if hasattr(tri, "fusion"):
                try:
                    logits = tri.fusion(e_cxr, e_lab, e_ecg)
                except TypeError:

                    fused = torch.cat(emb_list, dim=-1)
                    logits = tri.fusion(fused)
            elif hasattr(tri, "head"):
                try:
                    logits = tri.head(e_cxr, e_lab, e_ecg)
                except TypeError:
                    fused = torch.cat(emb_list, dim=-1)
                    logits = tri.head(fused)
            else:
                raise AttributeError(
                    "TrimodalConcatModel n'a ni 'fusion' ni 'head'")
            return torch.sigmoid(logits).cpu().numpy()

    full = probs_from_emb(E_dev)
    gap = float(np.max(np.abs(full - P_trimodal)))
    print(f"\n   Contrôle : écart max embeddings vs .npz = {gap:.2e}")
    if gap >= 5e-3:
        raise AssertionError(
            f"Écart {gap:.2e} entre le checkpoint rechargé et pval du .npz : "
            "checkpoint, graine ou ordre de validation incohérent.")

    vals = {}
    for k in range(len(PLAYERS) + 1):
        for kept in combinations(PLAYERS, k):
            kept = frozenset(kept)
            reps = 1 if len(kept) == len(PLAYERS) else n_perm
            acc = []
            for _ in range(reps):
                emb = [
                    e if name in kept
                    else e[torch.as_tensor(rng.permutation(N), device=device)]
                    for name, e in zip(PLAYERS, E_dev)
                ]
                acc.append(aucs3(Y, probs_from_emb(emb)))
            vals[kept] = np.mean(acc, axis=0)

    phi = phi_from_values(vals)

    print("\n" + "=" * 72)
    print(f"PARTIE B — Ablation par permutation (n_perm={n_perm})")
    print("=" * 72)
    for S_, a in sorted(vals.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
        name = "+".join(p for p in PLAYERS if p in S_) or "(aucune)"
        v = vals[S_]
        print(f"   {name:14s} macro={np.mean(v):.3f}   "
              f"HF={v[0]:.3f} AF={v[1]:.3f} IHD={v[2]:.3f}")

    print("\nShapley (ablation) | perte si permutée seule (macro) :")
    full_set = frozenset(PLAYERS)
    res = {
        "coalition_auroc": {
            "+".join(p for p in PLAYERS if p in S_) or "none": v.tolist()
            for S_, v in vals.items()},
        "shapley_ablation": {},
        "permutation_importance": {}}
    for p in PLAYERS:
        loss = vals[full_set] - vals[full_set - {p}]
        print(f"{p:9s} " + "  ".join(f"{phi[p][c]:+.3f}" for c in range(4))
              + f"   | perte macro={np.mean(loss):+.3f}")
        res["shapley_ablation"][p] = dict(zip(TASKS + ["Macro"],
                                              phi[p].tolist()))
        res["permutation_importance"][p] = dict(
            zip(TASKS + ["Macro"], loss.tolist() + [float(np.mean(loss))]))
    return res, phi

def integrated_gradients(f, x, baseline, cls, steps):
    import torch
    total = torch.zeros_like(x)
    for k in range(steps):
        a = (k + 0.5) / steps
        xi = (baseline + a * (x - baseline)).requires_grad_(True)
        g, = torch.autograd.grad(f(xi)[:, cls].sum(), xi)
        total += g.detach()
    return (x - baseline) * total / steps

def part_c(tri, labonly, E, LV, lab_means, device, steps, lab_names, topk=10):
    import torch
    N = LV.shape[0]
    n_lab = len(lab_means)
    base = torch.tensor(
        np.concatenate([np.nan_to_num(lab_means, nan=0.0),
                        np.ones(n_lab, dtype=np.float32)]),
        dtype=torch.float32, device=device).unsqueeze(0)

    attr = {k: np.zeros((N, 3, LV.shape[1]), np.float32)
            for k in ("Lab-only", "Trimodal")}
    comp_err = {k: [] for k in attr}
    tri.eval(); labonly.eval()

    for s in range(0, N, 128):
        sl = slice(s, s + 128)
        x = LV[sl].to(device)
        ec = E[0][sl].to(device)
        ee = E[2][sl].to(device)
        b = base.expand(x.shape[0], -1)

        def f_labonly(z):
            return labonly.head(labonly.enc_lab(z))

        def f_trimodal(z):

            e_lab_z = tri.enc_lab(z)
            if hasattr(tri, "fusion"):
                try:
                    return tri.fusion(ec, e_lab_z, ee)
                except TypeError:
                    return tri.fusion(torch.cat([ec, e_lab_z, ee], dim=-1))
            try:
                return tri.head(ec, e_lab_z, ee)
            except TypeError:
                return tri.head(torch.cat([ec, e_lab_z, ee], dim=-1))

        fns = {"Lab-only": f_labonly, "Trimodal": f_trimodal}
        for name, f in fns.items():
            with torch.no_grad():
                delta = f(x) - f(b)
            for c in range(3):
                ig = integrated_gradients(f, x, b, c, steps)
                attr[name][sl, c] = ig.detach().cpu().numpy()
                comp_err[name].append(
                    (ig.sum(1) - delta[:, c]).abs().detach().cpu().numpy())

    print("\n" + "=" * 72)
    print(f"PARTIE C — Integrated Gradients labos ({steps} pas)")
    print("=" * 72)
    res = {}
    for name in attr:
        err = float(np.concatenate(comp_err[name]).mean())
        print(f"\n[{name}] erreur complétude moy = {err:.4f}"
              + ("" if err < 0.05 else "   ⚠️ augmenter --ig-steps"))
        res[name] = {"completeness_error": err}
        for c, t in enumerate(TASKS):
            a = np.abs(attr[name][:, c, :])
            val_part  = a[:, :n_lab].mean(0)
            pres_part = a[:, n_lab:].mean(0)
            order = np.argsort(-(val_part + pres_part))[:topk]
            print(f"  {t} — top {topk} labos (|IG| : valeur | présence)")
            for i in order:
                print(f"     {lab_names[i]:28s} {val_part[i]:.4f} | {pres_part[i]:.4f}")
            share_pres = float(
                pres_part.sum() / (val_part.sum() + pres_part.sum() + 1e-12))
            print(f"     part PRÉSENCE : {share_pres*100:.1f} %")
            res[name][t] = {
                "top": [{"lab": lab_names[i], "index": int(i),
                         "value_part": float(val_part[i]),
                         "presence_part": float(pres_part[i])}
                        for i in order],
                "presence_share": share_pres}
    return res, attr

def make_figures(out_figs, phi_perf, boot_phi, phi_abl, ig_res):
    os.makedirs(out_figs, exist_ok=True)
    cols = TASKS + ["Macro"]
    panels = [("Shapley — arms trained separately", phi_perf, boot_phi)]
    if phi_abl is not None:
        panels.append(("Shapley — permutation ablation (Trimodal)", phi_abl, None))

    fig, axes = plt.subplots(1, len(panels),
                             figsize=(6.2 * len(panels), 4.3), squeeze=False)
    for ax, (title, phi, boot) in zip(axes[0], panels):
        x = np.arange(4)
        for j, p in enumerate(PLAYERS):
            vals = phi[p]
            err = None
            if boot is not None:
                lo, hi = ci(boot[p])
                err = [vals - lo, hi - vals]
            ax.bar(x + (j - 1) * 0.26, vals, 0.26,
                   color=PLAYER_COLORS[p], label=p, yerr=err, capsize=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(cols)
        ax.set_ylabel("Contribution to AUROC (Shapley)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(axis="y", ls="--", alpha=0.3)
    plt.suptitle("Modality contribution — validation set", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_figs, "figE1_shapley_modalities.png"), dpi=300)
    plt.close()

    if ig_res is not None:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
        for ax, t in zip(axes, TASKS):
            top = ig_res["Trimodal"][t]["top"][::-1]
            y = np.arange(len(top))
            v  = [r["value_part"]    for r in top]
            pr = [r["presence_part"] for r in top]
            ax.barh(y, v, color="#F5A623", label="measured value")
            ax.barh(y, pr, left=v, color="#7F7F7F", label="presence")
            ax.set_yticks(y)
            ax.set_yticklabels([r["lab"] for r in top], fontsize=8)
            ax.set_xlabel("Mean |Integrated Gradients| (logit)")
            ax.set_title(t, fontweight="bold")
            ax.grid(axis="x", ls="--", alpha=0.3)
            ax.legend(fontsize=7, loc="lower right")
        plt.suptitle("Top laboratory inputs — Trimodal, validation set",
                     fontweight="bold")
        plt.tight_layout()
        fig.savefig(os.path.join(out_figs, "figE2_lab_integrated_gradients.png"),
                    dpi=300)
        plt.close()

    print(f"Figures : {out_figs}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[101, 102, 103, 104])
    ap.add_argument("--n-boot",  type=int, default=1000)
    ap.add_argument("--n-perm",  type=int, default=50)
    ap.add_argument("--ig-steps", type=int, default=64)
    ap.add_argument("--lab-names", default=None,
                    help="fichier texte, un nom de labo par ligne (50 lignes)")
    ap.add_argument("--skip-model", action="store_true",
                    help="partie A seule (pas de torch)")
    ap.add_argument("--model-seed", type=int, default=None,
                    help="graine du modèle analysé en parties B/C "
                         "(défaut : première de --seeds)")
    args = ap.parse_args()
    if args.model_seed is None:
        args.model_seed = args.seeds[0]

    T = load_v12()
    seeds_dir_path = os.path.join(T.MODEL_SAVE_DIR, "seeds_v13")
    out_json = os.path.join(T.MODEL_SAVE_DIR, "results_explain_val_v13.json")
    out_figs = os.path.join(T.MODEL_SAVE_DIR, "figures_explain_val_v13")

    print(f"Lecture des prédictions depuis : {seeds_dir_path}")
    Y, subj, P = load_predictions_from_seeds(seeds_dir_path, args.seeds)

    res, phi_perf, boot_phi = part_a(Y, subj, P, args.n_boot)
    phi_abl, ig_res = None, None

    if not args.skip_model:
        import torch
        from torch.utils.data import DataLoader

        device = T.DEVICE
        val_ds, lab_means = build_val(T)

        ms = args.model_seed
        rec_tri = np.load(os.path.join(seeds_dir_path,
                                       f"val_Trimodal_seed{ms}.npz"),
                          allow_pickle=False)
        assert np.array_equal(val_ds.hadm_ids.astype(np.int64),
                              rec_tri["hadm_val"].astype(np.int64)), \
            "hadm_ids de val_ds différents (ou ordre différent) du .npz"
        assert np.allclose(rec_tri["y_val"], Y), "y_val différent entre graines"

        loader = DataLoader(val_ds, batch_size=T.BATCH_SIZE,
                            shuffle=False, num_workers=0, pin_memory=True)

        tri_path = os.path.join(seeds_dir_path, f"model_Trimodal_seed{ms}.pth")
        lab_path = os.path.join(seeds_dir_path, f"model_Lab_only_seed{ms}.pth")
        for p_ in (tri_path, lab_path):
            if not os.path.exists(p_):
                raise FileNotFoundError(f"Checkpoint introuvable : {p_}")
        print(f"   Parties B/C : modèles de la graine {ms}")

        tri = T.TrimodalConcatModel().to(device)
        tri.load_state_dict(torch.load(tri_path, map_location=device))

        labonly = T.LabOnlyModel().to(device)
        labonly.load_state_dict(torch.load(lab_path, map_location=device))

        E, LV = collect(tri, loader, device)

        res_b, phi_abl = part_b(tri, E, Y, device, args.n_perm,
                                rec_tri["pval"])
        res_b["model_seed"] = ms
        res["permutation_ablation"] = res_b

        n_lab = len(lab_means)
        if args.lab_names:
            with open(args.lab_names, encoding="utf-8") as f:
                lab_names = [ln.strip() for ln in f if ln.strip()]
            assert len(lab_names) == n_lab, \
                f"{len(lab_names)} noms pour {n_lab} labos"
        else:
            lab_names = [f"lab_{i:02d}" for i in range(n_lab)]

        ig_res, _ = part_c(tri, labonly, E, LV, lab_means, device,
                           args.ig_steps, lab_names)
        res["integrated_gradients_labs"] = ig_res

    make_figures(out_figs, phi_perf, boot_phi, phi_abl, ig_res)

    res["timestamp"] = datetime.datetime.now().isoformat()
    res["seeds_used"] = args.seeds
    res["part_A_aggregation"] = "ensemble (mean probabilities over seeds_used)"
    if not args.skip_model:
        res["parts_BC_model_seed"] = args.model_seed
    res["note"] = ("Validation set only. Shapley on AUROC of separately "
                   "trained arms (v(empty)=0.5); patient-level bootstrap. "
                   "Not causal.")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nRésultats : {out_json}")

if __name__ == "__main__":
    main()
