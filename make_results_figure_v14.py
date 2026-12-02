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

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.4),
                               gridspec_kw={"width_ratios": [1.75, 1]})

x = np.arange(len(PATH)); w = 0.26
ax1.axvspan(2.5, 5.5, color="#F2F4F5", zorder=0)
for k, m in enumerate(ORDER):
    v = np.array([PHI[p][m][0] for p in PATH])
    lo = np.array([PHI[p][m][1] for p in PATH]); hi = np.array([PHI[p][m][2] for p in PATH])
    xs = x + (k - 1) * w
    ax1.bar(xs, v, w * 0.86, color=COL[m], label=m, zorder=2)
    ax1.errorbar(xs, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK,
                 elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=3)
ax1.axhline(0, color=MUTE, lw=0.6, zorder=1)
LBL = {"Pneumonia": "Pneu-\nmonia", "Effusion": "Pleural\neffusion"}
ax1.set_xticks(x); ax1.set_xticklabels([LBL.get(p, p) for p in PATH], fontsize=7.8)
ax1.set_xlim(-0.5, 5.5)
ax1.set_ylabel("Shapley value $\\phi$ (AUROC units)")
ax1.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax1.set_axisbelow(True)
for s_ in ("top", "right"): ax1.spines[s_].set_visible(False)
ax1.set_ylim(-0.04, 0.31)
ax1.text(1, 0.305, "Cardiac domain", ha="center", va="top", color=INK, fontsize=8)
ax1.text(4, 0.305, "Thoracic domain", ha="center", va="top", color=INK, fontsize=8)
ax1.legend(title="Modality", title_fontsize=7.5, frameon=False, ncol=3, loc="upper left",
           bbox_to_anchor=(0.0, 1.17), handlelength=1.2, columnspacing=1.2)
ax1.set_title("A", loc="left", fontweight="bold", x=-0.13, y=1.06)

ys = np.array([6.2, 5.2, 4.2, 2.0, 1.0, 0.0])
import matplotlib.transforms as mtransforms
TR = mtransforms.blended_transform_factory(ax2.transAxes, ax2.transData)
ax2.axhspan(-0.6, 2.6, color="#F2F4F5", zorder=0)
for yy, p in zip(ys, PATH):
    v, lo, hi = D[p]
    sig = lo > 0 or hi < 0
    c = COL["CXR"] if v > 0 else COL["ECG"]
    ax2.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK,
                 elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=2)
    ax2.plot(v, yy, "o", ms=6, mfc=c if sig else "white", mec=c, mew=1.3, zorder=3)
    ax2.text(1.03, yy, f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]", ha="left", va="center",
             fontsize=6.6, color=INK if sig else MUTE, transform=TR)
ax2.axvline(0, color=MUTE, lw=0.8, zorder=1)
ax2.set_yticks(ys); ax2.set_yticklabels([p if p != "Effusion" else "Pleural effusion" for p in PATH])
ax2.set_ylim(-0.7, 7.6)
ax2.set_xlabel(r"Dominance $D = \phi_{\mathrm{CXR}} - \phi_{\mathrm{ECG}}$ [95% CI]")
ax2.set_xlim(-0.12, 0.28); ax2.set_xticks([-0.1, 0, 0.1, 0.2])
ax2.xaxis.grid(True, color=GRID, lw=0.6); ax2.set_axisbelow(True)
for s_ in ("top", "right", "left"): ax2.spines[s_].set_visible(False)
ax2.tick_params(axis="y", length=0)
ax2.text(-0.005, 7.25, "\u2190 ECG dominates", color=COL["ECG"], ha="right", va="center", fontsize=7)
ax2.text(0.005, 7.25, "CXR dominates \u2192", color=COL["CXR"], ha="left", va="center", fontsize=7)
ax2.text(1.03, 7.25, "D [95% CI]", ha="left", va="center", fontsize=6.6, color=MUTE, transform=TR)
ax2.text(0.27, 6.75, "Cardiac", color=MUTE, ha="right", va="center", fontsize=7, style="italic")
ax2.text(0.27, 2.3, "Thoracic", color=MUTE, ha="right", va="center", fontsize=7, style="italic")
ax2.set_title("B", loc="left", fontweight="bold", x=-0.42, y=1.06)
from matplotlib.lines import Line2D
ax2.legend([Line2D([], [], marker="o", ls="none", mfc=INK, mec=INK, ms=5),
            Line2D([], [], marker="o", ls="none", mfc="white", mec=INK, ms=5)],
           ["CI excludes 0", "CI includes 0"], frameon=False, fontsize=6.6,
           loc="lower right", bbox_to_anchor=(1.45, 1.0), ncol=2, handletextpad=0.3)

fig.tight_layout(w_pad=1.5)
fig.subplots_adjust(right=0.81, wspace=0.62)
fig.savefig("fig2_shapley_dominance.pdf")
fig.savefig("fig2_shapley_dominance.png", dpi=200)
print("ok")
