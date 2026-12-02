"""Figure: label efficiency of frozen representations."""
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "."
LP = json.load(open(os.path.join(D, "results_linear_probe_v14.json"), encoding="utf-8"))
PB = json.load(open(os.path.join(D, "results_probe_baselines_v14.json"), encoding="utf-8"))

ft, fam = {}, None
for line in open(next(os.path.join(D, n) for n in ("09_results_tables.log", "v15_09_results_tables.log") if os.path.exists(os.path.join(D, n))), encoding="utf-8-sig"):
    if "test AUROC" in line:
        fam = "Cardiac" if line.upper().startswith("CARDIAC") else "Thoracic"
    m = re.match(r"^Trimodal & ([0-9.]+) ", line.strip())
    if m and fam:
        ft[fam] = float(m.group(1))

INK, MUTE, GRID = "#1F2933", "#5F6B76", "#E3E6E8"
COL = {"Symile": INK, "CLIP": "#0072B2", "NoPretrain": "#7B8794"}
LAB = {"Symile": "Symile, trimodal", "CLIP": "CLIP, pairwise",
       "NoPretrain": "Random ECG/Lab + ImageNet CXR encoders"}
MK = {"Symile": "o", "CLIP": "s", "NoPretrain": "^"}
LS = {"Symile": "-", "CLIP": "-", "NoPretrain": (0, (3, 2))}
xs = [1, 5, 10, 25, 100]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.4), sharey=True)
for ax, d in zip(axes, ("Cardiac", "Thoracic")):
    le, full = LP["label_efficiency"][d]["Trimodal"], LP["full_train"][d]["Trimodal"]
    series = {}
    for k in ("Symile", "CLIP", "NoPretrain"):
        m, s = [], []
        for f in ("0.01", "0.05", "0.10", "0.25"):
            v = np.array(le[f][k]); m.append(v.mean()); s.append(v.std(ddof=1))
        if k == "NoPretrain":
            m.append(full["NoPretrain101"]["test_macro"]); s.append(0.0)
        else:
            m.append(full[k]["test_macro"]); s.append(0.0)
        series[k] = (m, s)
        print(d, k, [round(x, 3) for x in m])
    ax.axhline(ft[d], color=MUTE, lw=0.7, ls=(0, (2, 2)))
    ax.text(1.05, ft[d] + 0.004, f"Fine-tuned trimodal model (Symile init.), {ft[d]:.3f}",
            color=MUTE, fontsize=6.3, va="bottom")
    for k in ("NoPretrain", "Symile", "CLIP"):
        m, s = series[k]
        ax.errorbar(xs, m, yerr=s, color=COL[k], marker=MK[k], ms=4.4, lw=1.5 if k != "NoPretrain" else 1.1,
                    ls=LS[k], capsize=2, label=LAB[k], mfc=COL[k] if k != "NoPretrain" else "white", mew=1.0)
    best = PB[d]["Trimodal best non-Symile"]["test_macro"]
    ax.plot(125, best, marker="D", ms=4.5, mfc="white", mec=INK, mew=1.0, ls="none",
            label="ImageNet CXR + raw labs + random ECG (100%)")
    ax.set_xscale("log"); ax.set_xlim(0.8, 160); ax.set_xticks(xs)
    ax.set_xticklabels([f"{x}%" for x in xs]); ax.minorticks_off()
    ax.set_title(f"{d} domain", fontsize=8.5, color=INK)
    ax.set_xlabel("Training labels used")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Test macro-AUROC\n(linear probe on frozen trimodal features)")
h, l = axes[0].get_legend_handles_labels()
from matplotlib.lines import Line2D
blank = Line2D([], [], ls="none")
hd = [blank, h[l.index(LAB["CLIP"])], h[l.index(LAB["Symile"])],
      blank, h[l.index(LAB["NoPretrain"])], h[l.index("ImageNet CXR + raw labs + random ECG (100%)")]]
lb = ["Contrastive pretraining", LAB["CLIP"], LAB["Symile"],
      "No contrastive pretraining", LAB["NoPretrain"], "ImageNet CXR + raw labs + random ECG (100%)"]
leg = fig.legend(hd, lb, frameon=False, loc="lower center", ncol=2, fontsize=6.8,
                 bbox_to_anchor=(0.5, -0.01), handlelength=2.4, columnspacing=2.5)
for t in (leg.get_texts()[0], leg.get_texts()[3]):
    t.set_fontweight("bold")
fig.tight_layout(w_pad=1.5, rect=(0, 0.14, 1, 1))
fig.savefig("fig4_label_efficiency.pdf"); fig.savefig("fig4_label_efficiency.png", dpi=200)
print("ok")
