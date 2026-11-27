"""Test analysis: AUROC/AUPRC, Shapley values, dominance, pre-specified contrasts."""
import argparse
import datetime
import importlib.util
import json
import os
from importlib.machinery import SourceFileLoader
from itertools import combinations
from math import factorial

import sys

for _st in (sys.stdout, sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_V12 = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")
COMMON    = os.path.join(HERE, "symile_thoracic_common_v13.py")

SEED           = 42
N_BOOT_DEFAULT = 2000
N_BOOT_SENS    = 500

CARDIAC   = ["HF", "AF", "IHD"]
ARM_ORDER = ["Lab-only", "CXR-only", "ECG-only",
             "CXR+Lab", "CXR+ECG", "ECG+Lab", "Trimodal"]
ALL_ARMS  = ARM_ORDER + ["LateFusion"]
KEY       = {a: a.replace("+", "_").replace("-", "_") for a in ARM_ORDER}

PLAYERS = ["CXR", "Lab", "ECG"]
COALITION_ARM = {
    frozenset(["Lab"]):              "Lab-only",
    frozenset(["CXR"]):              "CXR-only",
    frozenset(["ECG"]):              "ECG-only",
    frozenset(["CXR", "Lab"]):       "CXR+Lab",
    frozenset(["CXR", "ECG"]):       "CXR+ECG",
    frozenset(["Lab", "ECG"]):       "ECG+Lab",
    frozenset(["CXR", "Lab", "ECG"]):"Trimodal",
}
PLAYER_COLORS = {"CXR": "#A0A0A0", "Lab": "#F5A623", "ECG": "#E8593C"}

DEFAULT_SEEDS = [101, 102, 103, 104]
EXTRA_ARMS    = ["Trimodal-NoPretrain"]
KEY.update({a: a.replace("+", "_").replace("-", "_") for a in EXTRA_ARMS})
POP_VERSION   = "fix2"

def _auc(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, p))

def _ap(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, p))

def cluster_indices(subject_ids, n_boot, seed=SEED):

    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(subject_ids, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(uniq))]
    for _ in range(n_boot):
        sampled = rng.choice(len(uniq), size=len(uniq), replace=True)
        yield np.concatenate([groups[k] for k in sampled])

def phi_from_values(vals):
    n = len(PLAYERS)
    phi = {p: np.zeros_like(list(vals.values())[0], dtype=float) for p in PLAYERS}
    for p in PLAYERS:
        others = [q for q in PLAYERS if q != p]
        for r in range(len(others) + 1):
            for S in combinations(others, r):
                S_set = frozenset(S)
                S_p   = frozenset(S) | {p}
                w = factorial(r) * factorial(n - r - 1) / factorial(n)
                v_S   = vals.get(S_set,   np.zeros_like(list(vals.values())[0]))
                v_Sp  = vals.get(S_p,     np.zeros_like(list(vals.values())[0]))
                phi[p] += w * (v_Sp - v_S)
    return phi

def build_ecglab_model(T, n_labels):
    import torch
    import torch.nn as nn

    class ECGLabModel(nn.Module):
        def __init__(self, emb_dim=T.EMB_DIM, n_labels=n_labels):
            super().__init__()
            self.enc_ecg = T.ECGResNet1D(T.ECG_LEADS, emb_dim)
            self.enc_lab = T.LabEncoder(T.LAB_INPUT, emb_dim)
            self.head = nn.Sequential(
                nn.Linear(emb_dim * 2, 256), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(256, n_labels))
        def forward(self, cxr=None, labs=None, ecg=None):
            import torch
            e = torch.cat([self.enc_ecg(ecg), self.enc_lab(labs)], dim=-1)
            return self.head(e), None, None, None, None
    return ECGLabModel

def _load(name, path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Script introuvable : {path}")
    loader = SourceFileLoader(name, path)
    spec   = importlib.util.spec_from_loader(name, loader)
    mod    = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

def explicit_from_raw(raw, y_primary, names):
    raw = np.asarray(raw, dtype=float)
    assert raw.shape == y_primary.shape, \
        f"raw_test {raw.shape} vs y_test {y_primary.shape}"
    is1, is0, isu = (raw == 1), (raw == 0), (raw == -1)
    blank = ~(is1 | is0 | isu)

    ok = (np.all(y_primary[is1] == 1) and np.all(y_primary[is0] == 0)
          and np.all(np.isnan(y_primary[isu])) and np.all(y_primary[blank] == 0))
    if not ok:
        raise AssertionError(
            "Encodage de raw_test incompatible avec la politique primaire "
            "(attendu : 1/0/−1, blanc = NaN). Vérifier symile_thoracic_common_v13.")

    y_exp = np.full(raw.shape, np.nan)
    y_exp[is1] = 1.0
    y_exp[is0] = 0.0
    for i, nm in enumerate(names):
        print(f"   {nm:20s} explicites 1={int(is1[:, i].sum()):4d} | "
              f"0={int(is0[:, i].sum()):4d} | incertains={int(isu[:, i].sum()):4d} | "
              f"blancs exclus={int(blank[:, i].sum()):4d}")
    if blank.sum() == 0:
        print("   ⚠️ aucun blanc dans raw_test : la sensibilité sera identique "
              "à l'analyse primaire.")
    return y_exp

def _load_family(paths_by_arm, family, check_fix2=False):
    ref, P, raw = None, {}, None
    for a, paths in paths_by_arm.items():
        P[a] = []
        for p in paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"[{family}] fichier introuvable : {p}")
            d = np.load(p, allow_pickle=False)
            if check_fix2 and not ("pop_version" in d.files
                                   and str(d["pop_version"]) == POP_VERSION):
                raise RuntimeError(
                    f"[{family}] {os.path.basename(p)} ne vient pas de la version "
                    f"fix2 → relancer symile_thoracic_test_seeds_v13_fix2.py")
            H = d["hadm_test"].astype(np.int64)
            if ref is None:
                ref = dict(H=H, S=d["subject_test"].astype(np.int64),
                           Y=d["y_test"].astype(float))
                if check_fix2:
                    raw = d["raw_test"]
            else:
                assert np.array_equal(H, ref["H"]), \
                    f"[{family}] hadm_ids différents ({os.path.basename(p)})"
                assert np.array_equal(d["subject_test"].astype(np.int64), ref["S"]), \
                    f"[{family}] subject_ids différents ({os.path.basename(p)})"
                assert np.array_equal(np.nan_to_num(d["y_test"], nan=-9),
                                      np.nan_to_num(ref["Y"], nan=-9)), \
                    f"[{family}] labels différents ({os.path.basename(p)})"
            P[a].append(d["ptest"])
    P_mean = {a: np.stack(v, axis=0).mean(axis=0) for a, v in P.items()}
    return ref["Y"], ref["S"], ref["H"], P_mean, raw

def load_cardiac_preds(T, seeds):
    sdir = os.path.join(T.MODEL_SAVE_DIR, "seeds_v13")
    paths = {a: [os.path.join(sdir, f"test_{KEY[a]}_seed{s}.npz") for s in seeds]
             for a in ARM_ORDER + EXTRA_ARMS}
    Y, S, H, P, _ = _load_family(paths, "cardiaque")
    return Y, S, H, P

def load_thoracic_preds(T, seeds):
    sdir = os.path.join(T.MODEL_SAVE_DIR, "seeds_thoracic_v13")
    paths = {a: [os.path.join(sdir, f"test_{KEY[a]}_thoracic_seed{s}.npz")
                 for s in seeds]
             for a in ARM_ORDER + EXTRA_ARMS}
    return _load_family(paths, "thoracique", check_fix2=True)

def add_late_fusion(P):
    P["LateFusion"] = (P["Lab-only"] + P["CXR-only"] + P["ECG-only"]) / 3.0
    return P

def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj

def boot_p(dist):
    dist = dist[~np.isnan(dist)]
    if len(dist) == 0:
        return float("nan")
    return min(1.0, 2 * (min((dist <= 0).sum(), (dist >= 0).sum()) + 1) / (len(dist) + 1))

def ci95(x, axis=0):
    lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=axis)
    return lo, hi

def masked_macro_auroc(y, p):
    aucs = []
    for c in range(y.shape[1]):
        m = ~np.isnan(y[:, c])
        if m.sum() > 0 and 0 < y[m, c].sum() < m.sum():
            aucs.append(roc_auc_score(y[m, c], p[m, c]))
    return float(np.mean(aucs)) if aucs else float("nan")

def point_family(Y, P, arms):
    K = Y.shape[1]
    auc = {}
    ap  = {}
    for a in arms:
        auc[a] = np.full(K, np.nan)
        ap[a]  = np.full(K, np.nan)
        for c in range(K):
            m = ~np.isnan(Y[:, c])
            if m.sum() > 0 and 0 < Y[m, c].sum() < m.sum():
                auc[a][c] = _auc(Y[m, c], P[a][m, c])
                ap[a][c]  = _ap(Y[m, c], P[a][m, c])
    return auc, ap

def boot_family(Y, P, S, n_boot, arms, with_ap=False):
    K = Y.shape[1]
    b_auc = {a: np.full((n_boot, K), np.nan) for a in arms}
    b_ap  = ({a: np.full((n_boot, K), np.nan) for a in arms}
             if with_ap else None)
    for b, idx in enumerate(cluster_indices(S, n_boot, SEED)):
        y = Y[idx]
        for a in arms:
            p = P[a][idx]
            for c in range(K):
                m = ~np.isnan(y[:, c])
                if not (m.sum() > 0 and 0 < y[m, c].sum() < m.sum()):
                    continue
                b_auc[a][b, c] = _auc(y[m, c], p[m, c])
                if with_ap:
                    b_ap[a][b, c] = _ap(y[m, c], p[m, c])
    return b_auc, b_ap

def phi_from_auc_dict(auc_by_arm):
    vals = {frozenset(): np.full(list(auc_by_arm.values())[0].shape, 0.5)}
    vals.update({S_: auc_by_arm[a] for S_, a in COALITION_ARM.items()})
    return phi_from_values(vals)

def phi_boot_from_bauc(b_auc):
    n_boot, K = b_auc["Trimodal"].shape
    out = {p: np.full((n_boot, K), np.nan) for p in PLAYERS}
    for b in range(n_boot):
        ph = phi_from_auc_dict({a: b_auc[a][b] for a in list(COALITION_ARM.values())})
        for p in PLAYERS:
            out[p][b] = ph[p]
    return out

def loo_boot_from_bauc(b_auc):
    tri = b_auc["Trimodal"]
    return {
        "CXR": tri - b_auc["ECG+Lab"],
        "ECG": tri - b_auc["CXR+Lab"],
        "Lab": tri - b_auc["CXR+ECG"],
    }

def analyze(T, C, seeds, n_boot):

    print("Chargement des prédictions cardiaques de test...")
    Yc, Sc, Hc, Pc_raw = load_cardiac_preds(T, seeds)
    Pc = add_late_fusion(Pc_raw)

    print("Chargement des prédictions thoraciques de test...")
    Yt, St, Ht, Pt_raw, Rt = load_thoracic_preds(T, seeds)
    Pt = add_late_fusion(Pt_raw)

    hc_set = set(Hc.tolist())
    ht_set = set(Ht.tolist())
    common = sorted(hc_set & ht_set)
    if len(common) == 0:
        raise AssertionError("Aucune admission commune entre cardiaque et thoracique.")
    n_only_c = len(hc_set - ht_set)
    n_only_t = len(ht_set - hc_set)
    if n_only_c or n_only_t:
        print(f"   ⚠️  Intersection : {len(common)} admissions communes "
              f"({n_only_c} cardiaque-seulement, {n_only_t} thoracique-seulement) "
              f"→ restriction à l'intersection")
    else:
        print("OK : mêmes admissions de test cardiaque et thoracique")

    common_arr = np.array(common, dtype=Hc.dtype)
    idx_c = np.array([np.where(Hc == h)[0][0] for h in common_arr])
    idx_t = np.array([np.where(Ht == h)[0][0] for h in common_arr])

    Yc = Yc[idx_c];  Sc = Sc[idx_c];  Hc = Hc[idx_c]
    Yt = Yt[idx_t];  St = St[idx_t];  Ht = Ht[idx_t];  Rt = Rt[idx_t]
    assert np.array_equal(Sc, St), "subject_ids différents entre familles"
    for a in list(Pc.keys()):
        Pc[a] = Pc[a][idx_c]
    for a in list(Pt.keys()):
        Pt[a] = Pt[a][idx_t]

    S = Sc
    n = len(S)
    TH = C.THORACIC_SHORT

    print("\nLabels explicites (sensibilité), construits depuis raw_test :")
    Yt_exp = explicit_from_raw(Rt, Yt, list(C.THORACIC))

    reps = [f"s{s}" for s in seeds]
    print("\n" + "=" * 74)
    print(f"ANALYSE THORACIQUE + DOMINANCE v13 : {n} admissions, "
          f"{len(np.unique(S))} patients uniques")
    print(f"réplicats {reps} | bootstrap par patient n={n_boot}")
    print("=" * 74)
    print("\nTest, labels thoraciques (politique primaire) :")
    for i, name in enumerate(C.THORACIC):
        col = Yt[:, i]
        print(f"   {name:20s} positifs={int(np.nansum(col)):3d} | "
              f"négatifs={int((col == 0).sum()):3d} | "
              f"exclus={int(np.isnan(col).sum()):3d}")

    res = {
        "n_admissions": n,
        "n_patients": int(len(np.unique(S))),
        "replicates": reps,
        "prediction_aggregation": "ensemble: mean of predicted probabilities "
                                  "over seeds " + ", ".join(reps),
        "n_boot": n_boot,
        "cardiac_labels": CARDIAC,
        "thoracic_labels": list(C.THORACIC),
        "pre_specified": [
            "G1 thoracic-minus-cardiac mean D > 0",
            "G2 AF: ECG > CXR",
            "G3 Pneumonia: CXR > ECG",
        ],
        "thoracic_arms": {},
        "dominance": {},
        "contrasts": {},
        "sensitivity_explicit": {},
    }

    print("\nBootstrap en cours (cardiaque + thoracique)...")
    b_c, _        = boot_family(Yc, Pc, S, n_boot, ALL_ARMS)
    b_t, b_t_ap   = boot_family(Yt, Pt, S, n_boot, ALL_ARMS, with_ap=True)
    auc_c, _      = point_family(Yc, Pc, ALL_ARMS)
    auc_t, ap_t   = point_family(Yt, Pt, ALL_ARMS)

    OUT_FIGS = os.path.join(T.MODEL_SAVE_DIR, "figures_thoracic_test_v13")
    OUT_JSON = os.path.join(T.MODEL_SAVE_DIR, "results_thoracic_TEST_v13.json")
    os.makedirs(OUT_FIGS, exist_ok=True)

    for lab, B, pts, key in (
        ("AUROC", b_t, auc_t, "auroc"),
        ("AUPRC", b_t_ap, ap_t, "auprc"),
    ):
        print(f"\n--- Famille thoracique : {lab} ---")
        print(f"{'Bras':11s} {'Macro':>21s}  " +
              "  ".join(f"{t:>21s}" for t in TH))
        for a in ALL_ARMS:
            m_all = np.nanmean(B[a], axis=1)
            lo_m, hi_m = ci95(m_all)
            pc = B[a]
            clo, chi = ci95(pc, axis=0)
            v = pts[a]
            print(f"{a:11s} {v.mean():.3f} [{lo_m:.3f}-{hi_m:.3f}]  " +
                  "  ".join(
                      f"{v[c]:.3f} [{clo[c]:.3f}-{chi[c]:.3f}]"
                      for c in range(len(TH))))
            r_ = res["thoracic_arms"].setdefault(a, {})
            r_[key + "_macro"] = float(v.mean())
            r_[key + "_macro_ic95"] = [float(lo_m), float(hi_m)]
            r_[key] = {
                t: {"value": float(v[c]), "ic95": [float(clo[c]), float(chi[c])]}
                for c, t in enumerate(TH)
            }
    print("(AUPRC d'un classifieur aléatoire = prévalence du label)")

    phi_c_pt = phi_from_auc_dict(auc_c)
    phi_t_pt = phi_from_auc_dict(auc_t)
    phi_c_b  = phi_boot_from_bauc(b_c)
    phi_t_b  = phi_boot_from_bauc(b_t)

    names6 = CARDIAC + list(TH)
    PHI   = {p: np.concatenate([phi_c_pt[p], phi_t_pt[p]]) for p in PLAYERS}
    PHI_B = {p: np.concatenate([phi_c_b[p], phi_t_b[p]], axis=1) for p in PLAYERS}
    D_pt  = PHI["CXR"] - PHI["ECG"]
    D_b   = PHI_B["CXR"] - PHI_B["ECG"]

    loo_c = loo_boot_from_bauc(b_c)
    loo_t = loo_boot_from_bauc(b_t)
    LOO_B = {m: np.concatenate([loo_c[m], loo_t[m]], axis=1) for m in loo_c}

    print("\n--- Valeurs de Shapley par pathologie (AUROC, v(∅)=0,5) ---")
    print(f"{'Pathologie':12s} {'CXR':>22s} {'Lab':>22s} {'ECG':>22s} "
          f"{'D = CXR−ECG':>24s}  dominante")
    for j, nm in enumerate(names6):
        lo_d, hi_d = ci95(D_b[:, j])
        cells = []
        for p in PLAYERS:
            l_, h_ = ci95(PHI_B[p][:, j])
            cells.append(f"{PHI[p][j]:+.3f} [{l_:+.3f},{h_:+.3f}]")
        dom = max(PLAYERS, key=lambda p: PHI[p][j])
        note = "" if (lo_d > 0 or hi_d < 0) else " (IC95 contient 0)"
        print(f"{nm:12s} {cells[0]:>22s} {cells[1]:>22s} {cells[2]:>22s} "
              f"{D_pt[j]:+.4f} [{lo_d:+.4f},{hi_d:+.4f}]{note}  {dom}")
        res["dominance"][nm] = {
            "family": "cardiac" if j < 3 else "thoracic",
            "phi": {
                p: {"value": float(PHI[p][j]),
                    "ic95": [float(x) for x in ci95(PHI_B[p][:, j])]}
                for p in PLAYERS
            },
            "D_cxr_minus_ecg": {
                "value": float(D_pt[j]),
                "ic95": [float(lo_d), float(hi_d)],
            },
            "dominant_modality": dom,
        }

    print("\n--- Contribution marginale au retrait (Trimodal − bras sans la modalité) ---")
    print(f"{'Pathologie':12s} {'Δ(CXR)':>10s} {'Δ(ECG)':>10s} {'Δ(Lab)':>10s}   "
          f"Δ(CXR)−Δ(ECG) IC95")
    for j, nm in enumerate(names6):
        lo_dd, hi_dd = ci95(LOO_B["CXR"][:, j] - LOO_B["ECG"][:, j])
        pt_loo = {}
        for m in ("CXR", "ECG", "Lab"):
            pt_loo[m] = float(LOO_B[m][:, j].mean())
        print(f"{nm:12s} {pt_loo['CXR']:+10.3f} {pt_loo['ECG']:+10.3f} "
              f"{pt_loo['Lab']:+10.3f}   "
              f"{pt_loo['CXR']-pt_loo['ECG']:+.3f} [{lo_dd:+.3f},{hi_dd:+.3f}]")
        res["dominance"][nm]["marginal_removal"] = {
            **pt_loo,
            "cxr_minus_ecg_ic95": [float(lo_dd), float(hi_dd)],
        }

    pneu_hits = [i for i, nm in enumerate(C.THORACIC) if "pneum" in nm.lower()]
    assert len(pneu_hits) == 1, f"Pneumonia introuvable dans {C.THORACIC}"
    pneu_j = 3 + pneu_hits[0]
    af_j = CARDIAC.index("AF")

    G_b = {
        "G1 thoracic - cardiac mean D": D_b[:, 3:].mean(1) - D_b[:, :3].mean(1),
        "G2 AF: ECG > CXR":            -D_b[:, af_j],
        "G3 Pneumonia: CXR > ECG":      D_b[:, pneu_j],
    }
    G_pt = {
        "G1 thoracic - cardiac mean D": float(D_pt[3:].mean() - D_pt[:3].mean()),
        "G2 AF: ECG > CXR":            float(-D_pt[af_j]),
        "G3 Pneumonia: CXR > ECG":      float(D_pt[pneu_j]),
    }
    p_raw = np.array([boot_p(v) for v in G_b.values()])
    p_adj = holm(p_raw)

    print("\n--- CONTRASTES PRÉ-SPÉCIFIÉS (famille de 3, Holm) ---")
    print(f"{'':34s} {'estimation':>11s} {'IC95':>22s} {'p brut':>8s} {'p Holm':>8s}")
    for (name, dist), pr, pa in zip(G_b.items(), p_raw, p_adj):
        lo_g, hi_g = ci95(dist)
        sig = "  *" if pa < 0.05 else ""
        print(f"{name:34s} {G_pt[name]:+11.4f} [{lo_g:+.4f}, {hi_g:+.4f}] "
              f"{pr:8.4f} {pa:8.4f}{sig}")
        res["contrasts"][name] = {
            "estimate": G_pt[name],
            "ic95": [float(lo_g), float(hi_g)],
            "p_boot": float(pr),
            "p_holm": float(pa),
            "significant_holm_0.05": bool(pa < 0.05),
        }

    print(f"\n--- SENSIBILITÉ (exploratoire) : labels explicites 0/1, "
          f"bootstrap n={N_BOOT_SENS} ---")
    for i, name in enumerate(C.THORACIC):
        col = Yt_exp[:, i]
        print(f"   {name:20s} positifs={int(np.nansum(col)):3d} | "
              f"négatifs explicites={int((col == 0).sum()):3d}")
    b_te, _ = boot_family(Yt_exp, Pt, S, N_BOOT_SENS, ALL_ARMS)
    auc_te, _ = point_family(Yt_exp, Pt, ALL_ARMS)
    phi_te_pt = phi_from_auc_dict(auc_te)
    phi_te_b  = phi_boot_from_bauc(b_te)
    D_te_pt   = phi_te_pt["CXR"] - phi_te_pt["ECG"]
    D_te_b    = phi_te_b["CXR"] - phi_te_b["ECG"]

    print(f"{'Label':12s} {'AUROC Trimodal':>17s} {'CXR-only':>10s} "
          f"{'ECG-only':>10s}   D = CXR−ECG")
    for i, nm in enumerate(TH):
        lo_t, hi_t = ci95(D_te_b[:, i])
        print(f"{nm:12s} {auc_te['Trimodal'][i]:17.3f} "
              f"{auc_te['CXR-only'][i]:10.3f} "
              f"{auc_te['ECG-only'][i]:10.3f}   "
              f"{D_te_pt[i]:+.3f} [{lo_t:+.3f},{hi_t:+.3f}]")
        res["sensitivity_explicit"][nm] = {
            "auroc_trimodal": float(auc_te["Trimodal"][i]),
            "D_cxr_minus_ecg": {
                "value": float(D_te_pt[i]),
                "ic95": [float(lo_t), float(hi_t)],
            },
        }

    print(f"\n--- SECONDAIRE (exploratoire, hors Holm) : "
          f"Trimodal − Trimodal-NoPretrain, macro-AUROC ---")
    res["secondary_pretrain"] = {}
    duo = ["Trimodal", "Trimodal-NoPretrain"]
    for fam, Y_, P_ in (("cardiac", Yc, Pc), ("thoracic", Yt, Pt)):
        b_, _  = boot_family(Y_, P_, S, n_boot, duo)
        pt_, _ = point_family(Y_, P_, duo)
        dist = np.nanmean(b_["Trimodal"], 1) - np.nanmean(b_["Trimodal-NoPretrain"], 1)
        est  = float(np.nanmean(pt_["Trimodal"]) - np.nanmean(pt_["Trimodal-NoPretrain"]))
        lo_s, hi_s = ci95(dist)
        p_s = boot_p(dist)
        print(f"   {fam:9s} Δ = {est:+.4f} [{lo_s:+.4f}, {hi_s:+.4f}]  p boot = {p_s:.4f}"
              f"   (Trimodal {np.nanmean(pt_['Trimodal']):.3f} | "
              f"NoPretrain {np.nanmean(pt_['Trimodal-NoPretrain']):.3f})")
        res["secondary_pretrain"][fam] = {
            "delta_macro_auroc": est, "ic95": [float(lo_s), float(hi_s)],
            "p_boot_unadjusted": float(p_s),
            "auroc_trimodal": float(np.nanmean(pt_["Trimodal"])),
            "auroc_nopretrain": float(np.nanmean(pt_["Trimodal-NoPretrain"])),
        }

    make_figures(res, names6, PHI, PHI_B, D_pt, D_b, b_t, auc_t,
                 list(TH), OUT_FIGS)

    res["timestamp"] = datetime.datetime.now().isoformat()
    res["note"] = (
        "Thoracic family (CheXpert Pneumonia, Edema, Pleural Effusion; "
        "primary policy: uncertain excluded, blank = negative) evaluated "
        "on the same de-duplicated test admissions as the cardiac family; "
        "contrasts G1-G3 pre-specified (Holm), patient-level bootstrap "
        "paired across families; thoracic labels derived from CXR report "
        "(positive control; G3 is expected by construction); all other "
        "analyses exploratory, including the Trimodal vs Trimodal-NoPretrain "
        "contrast (not Holm-adjusted). Predictions are seed ensembles "
        "(seeds 101-104 in both families; thoracic seed 105 not used). "
        "Sensitivity analysis uses explicit CheXpert codes only "
        "(uncertain and blank excluded)."
    )
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nRésultats : {OUT_JSON}\nFigures   : {OUT_FIGS}")
    return res

def make_figures(res, names6, PHI, PHI_B, D_pt, D_b, b_t, auc_t,
                 TH, OUT_FIGS):
    colors = PLAYER_COLORS

    fig, ax = plt.subplots(figsize=(11, 4.6))
    xx = np.arange(len(names6))
    for j_, p_ in enumerate(PLAYERS):
        lo, hi = ci95(PHI_B[p_])
        ax.bar(xx + (j_ - 1) * 0.27, PHI[p_], 0.27,
               color=colors[p_], label=p_,
               yerr=[PHI[p_] - lo, hi - PHI[p_]], capsize=3)
    ax.axvline(2.5, color="gray", ls=":", alpha=0.6)
    ax.set_xticks(xx)
    ax.set_xticklabels(names6)
    ax.set_ylabel("Shapley contribution to AUROC")
    ax.set_title(
        "Modality contribution by pathology — test set\n"
        "(cardiac diagnoses | thoracic imaging findings; "
        "95% CI patient-level bootstrap)",
        fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", ls="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "figD1_shapley_six_pathologies.png"), dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    lo_d, hi_d = ci95(D_b)
    cols = ["#3B8BD4"] * 3 + ["#2D6A4F"] * 3
    ax.axvline(0, color="k", lw=1)
    for j in range(6):
        ax.errorbar(D_pt[j], 5 - j,
                    xerr=[[D_pt[j] - lo_d[j]], [hi_d[j] - D_pt[j]]],
                    fmt="o", color=cols[j], capsize=4, ms=7, zorder=3)
    ax.set_yticks(np.arange(6)[::-1])
    ax.set_yticklabels(names6)
    ax.set_xlabel("D = Shapley(CXR) − Shapley(ECG)   (positive: CXR dominates)")
    ax.set_title("Which modality dominates, by pathology (test set)",
                 fontsize=10, fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "figD2_dominance_forest.png"), dpi=300)
    plt.close()

    if res.get("thoracic_arms"):
        arms = ALL_ARMS
        fig, ax = plt.subplots(figsize=(10, 4.6))
        for k, a in enumerate(arms):
            if a not in res["thoracic_arms"]:
                continue
            v   = [res["thoracic_arms"][a]["auroc"][t]["value"] for t in TH]
            lo_ = [res["thoracic_arms"][a]["auroc"][t]["ic95"][0] for t in TH]
            hi_ = [res["thoracic_arms"][a]["auroc"][t]["ic95"][1] for t in TH]
            x_  = np.arange(len(TH)) + (k - 3.5) * 0.1
            ax.bar(x_, v, 0.1, label=a,
                   yerr=[np.array(v) - lo_, np.array(hi_) - np.array(v)],
                   capsize=1.5)
        ax.set_xticks(np.arange(len(TH)))
        ax.set_xticklabels(TH)
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("AUROC (test set)")
        ax.set_title("Thoracic findings — AUROC by modality combination",
                     fontsize=10, fontweight="bold")
        ax.legend(fontsize=7, ncol=4)
        ax.grid(axis="y", ls="--", alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(OUT_FIGS, "figD3_thoracic_auroc.png"), dpi=300)
        plt.close()

    print("Figures : figD1 Shapley (6 pathologies) | "
          "figD2 dominance | figD3 AUROC thoraciques")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=DEFAULT_SEEDS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    args = ap.parse_args()

    T = _load("train_v12", TRAIN_V12)
    C = _load("thoracic_common", COMMON)

    analyze(T, C, args.seeds, args.n_boot)

if __name__ == "__main__":
    main()
