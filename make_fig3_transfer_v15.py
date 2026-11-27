"""Figure: test macro-AUROC of every arm in both domains."""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = sys.argv[1] if len(sys.argv) > 1 else "results_tables.log"
COL = {"CXR": "#0072B2", "ECG": "#D55E00", "Lab": "#009E73"}
INK, MUTE, GRID, EMPTY = "#1F2933", "#5F6B76", "#E3E6E8", "#D5D9DC"

ARMS = [("Lab-only", "Lab", {"Lab"}), ("ECG-only", "ECG", {"ECG"}),
        ("CXR-only", "CXR", {"CXR"}), ("ECG+Lab", "ECG+Lab", {"ECG", "Lab"}),
        ("CXR+Lab", "CXR+Lab", {"CXR", "Lab"}), ("CXR+ECG", "CXR+ECG", {"CXR", "ECG"}),
        ("Trimodal", "Trimodal", {"CXR", "ECG", "Lab"}),
        ("Trimodal-NoPretrain", "Trimodal-NoPretrain", {"CXR", "ECG", "Lab"})]

vals, fam = {"Cardiac": {}, "Thoracic": {}}, None
row = re.compile(r"^([A-Za-z+\-]+) & ([0-9.]+) \[([0-9.]+)--([0-9.]+)\] &")
def read_text(path):
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or raw[1:2] == b"\x00":
        return raw.decode("utf-16", errors="replace")
    if raw[:3] == b"\xef\xbb\xbf":
        raw = raw[3:]
    return raw.decode("utf-8", errors="replace")

for line in read_text(LOG).splitlines():
    if "test AUROC" in line:
        fam = "Cardiac" if line.upper().startswith("CARDIAC") else "Thoracic"
    m = row.match(line.strip())
    if m and fam:
        vals[fam][m.group(1)] = tuple(float(m.group(i)) for i in (2, 3, 4))
for f in vals:
    miss = [a for a, _, _ in ARMS if a not in vals[f]]
    assert not miss, f"{f} : bras absents du log {miss}"
    print(f, {a: vals[f][a][0] for a, _, _ in ARMS})

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.1), sharey=True,
                         gridspec_kw={"width_ratios": [0.42, 1, 1], "wspace": 0.08})
ys = [7.6, 6.6, 5.6, 4.4, 3.4, 2.4, 1.2, 0.0]

axm = axes[0]
for y, (_, _, mods) in zip(ys, ARMS):
    for k, m in enumerate(["CXR", "ECG", "Lab"]):
        axm.scatter(k, y, s=34, marker="s", zorder=2,
                    color=COL[m] if m in mods else EMPTY)
axm.set_xlim(-0.6, 2.6)
axm.set_xticks([0, 1, 2]); axm.set_xticklabels(["CXR", "ECG", "Lab"])
axm.xaxis.tick_top()
for k, m in enumerate(["CXR", "ECG", "Lab"]):
    axm.get_xticklabels()[k].set_color(COL[m])
axm.set_yticks(ys); axm.set_yticklabels([lab for _, lab, _ in ARMS])
axm.tick_params(length=0)
for s in axm.spines.values(): s.set_visible(False)

for ax, f, title in ((axes[1], "Cardiac", "Cardiac domain"),
                     (axes[2], "Thoracic", "Thoracic domain")):
    tri = vals[f]["Trimodal"][0]
    ax.axvline(tri, color=MUTE, lw=0.6, ls=(0, (2, 2)), zorder=1)
    for y, (a, _, _) in zip(ys, ARMS):
        v, lo, hi = vals[f][a]
        main = a == "Trimodal"
        ax.plot([lo, hi], [y, y], color=INK, lw=1.0, zorder=2)
        ax.plot(v, y, "o", ms=6 if main else 4.5, zorder=3,
                mfc=INK if main else "white", mec=INK, mew=1.0)
        ax.text(hi + 0.006, y, f"{v:.3f}", va="center", fontsize=7, bbox=dict(fc="white", ec="none", pad=0.4),
                color=INK if main else MUTE, fontweight="bold" if main else None)
    ax.axhline(0.6, color=GRID, lw=0.8)
    ax.set_xlim(0.54, 0.92)
    ax.set_title(title, fontsize=8, color=INK, pad=14)
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Test macro-AUROC [95% CI]")
axes[0].set_ylim(-0.6, 8.2)
fig.subplots_adjust(left=0.195, right=0.98, top=0.84, bottom=0.15)
fig.savefig("fig3_transfer_arms.pdf")
fig.savefig("fig3_transfer_arms.png", dpi=200)
print("ok")
