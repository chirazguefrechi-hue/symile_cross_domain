"""Figure: Shapley values and CXR-ECG dominance per pathology."""
import sys as _sys
for _st in (_sys.stdout, _sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"CXR": "#0072B2", "ECG": "#D55E00", "Lab": "#009E73"}
INK, MUTE, GRID = "#1F2933", "#5F6B76", "#E3E6E8"
ORDER = ["CXR", "ECG", "Lab"]
PATH = ["HF", "AF", "IHD", "Pneumonia", "Edema", "Effusion"]

import json, os, sys
JSON = sys.argv[1] if len(sys.argv) > 1 else "results_thoracic_TEST_v13.json"
if not os.path.exists(JSON):
    sys.exit(f"JSON introuvable : {JSON}")
R = json.load(open(JSON, encoding="utf-8"))
assert R["n_admissions"] == 454 and R["n_boot"] == 2000, "JSON inattendu"
KEYS = {"HF": "HF", "AF": "AF", "IHD": "IHD",
        "Pneumonia": "PNA", "Edema": "EDEMA", "Effusion": "EFFUSION"}
dom = R["dominance"]

PHI = {p: {m: (dom[k]["phi"][m]["value"], *dom[k]["phi"][m]["ic95"])
           for m in ORDER} for p, k in KEYS.items()}
D = {p: (dom[k]["D_cxr_minus_ecg"]["value"], *dom[k]["D_cxr_minus_ecg"]["ic95"])
     for p, k in KEYS.items()}

for p in PATH:
    assert abs(D[p][0] - (PHI[p]["CXR"][0] - PHI[p]["ECG"][0])) < 1e-9, p
print("Valeurs lues dans", JSON)
for p in PATH:
    print(f"  {p:10s} " + "  ".join(f"{m}={PHI[p][m][0]:.3f}" for m in ORDER)
          + f"   D={D[p][0]:+.3f} [{D[p][1]:+.3f}, {D[p][2]:+.3f}]")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.0),
                               gridspec_kw={"width_ratios": [1.55, 1]})

x = np.arange(len(PATH)); w = 0.26
for k, m in enumerate(ORDER):
    v = np.array([PHI[p][m][0] for p in PATH])
    lo = np.array([PHI[p][m][1] for p in PATH]); hi = np.array([PHI[p][m][2] for p in PATH])
    xs = x + (k - 1) * w
    ax1.bar(xs, v, w * 0.86, color=COL[m], label=m, zorder=2)
    ax1.errorbar(xs, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK,
                 elinewidth=0.7, capsize=1.6, zorder=3)
ax1.axhline(0, color=MUTE, lw=0.6, zorder=1)
ax1.axvline(2.5, color=MUTE, lw=0.6, ls=(0, (2, 2)), zorder=1)
LBL = {"Pneumonia": "Pneu-\nmonia", "Effusion": "Pleural\neffusion"}
ax1.set_xticks(x); ax1.set_xticklabels([LBL.get(p, p) for p in PATH])
ax1.set_ylabel("Shapley value (AUROC units)")
ax1.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax1.set_axisbelow(True)
for s in ("top", "right"): ax1.spines[s].set_visible(False)
ax1.set_ylim(-0.04, 0.31)
ax1.text(1, 0.305, "Cardiac", ha="center", va="top", color=MUTE)
ax1.text(4, 0.305, "Thoracic", ha="center", va="top", color=MUTE)
ax1.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.13),
           handlelength=1.2, columnspacing=1.2)
ax1.set_title("A", loc="left", fontweight="bold", x=-0.11, y=1.04)

ys = np.array([5, 4, 3, 1.6, 0.6, -0.4])
for yy, p in zip(ys, PATH):
    v, lo, hi = D[p]
    ax2.plot([lo, hi], [yy, yy], color=INK, lw=1.0, zorder=2)
    ax2.plot(v, yy, "o", ms=5, mfc=COL["CXR"] if v > 0 else COL["ECG"],
             mec="white", mew=0.8, zorder=3)
ax2.axvline(0, color=MUTE, lw=0.8)
ax2.set_yticks(ys); ax2.set_yticklabels([p if p != "Effusion" else "Pleural effusion" for p in PATH])
ax2.set_ylim(-1.1, 5.7)
ax2.set_xlabel(r"$D = \phi_{\mathrm{CXR}} - \phi_{\mathrm{ECG}}$")
ax2.xaxis.grid(True, color=GRID, lw=0.6); ax2.set_axisbelow(True)
for s in ("top", "right", "left"): ax2.spines[s].set_visible(False)
ax2.tick_params(axis="y", length=0)
ax2.text(-0.115, 5.55, "ECG dominates", color=COL["ECG"], ha="left", va="center", fontsize=7)
ax2.text(0.255, 5.55, "CXR dominates", color=COL["CXR"], ha="right", va="center", fontsize=7)
ax2.set_xlim(-0.12, 0.27)
ax2.axhline(2.3, color=MUTE, lw=0.6, ls=(0, (2, 2)))
ax2.text(0.265, 4.0, "Cardiac", color=MUTE, ha="right", va="center", fontsize=7)
ax2.text(-0.115, 0.6, "Thoracic", color=MUTE, ha="left", va="center", fontsize=7)
ax2.set_title("B", loc="left", fontweight="bold", x=-0.30, y=1.04)

fig.tight_layout(w_pad=2.0)
fig.savefig("fig2_shapley_dominance.pdf")
fig.savefig("fig2_shapley_dominance.png", dpi=200)
print("ok")
