"""Write the LaTeX bodies of the result tables (performance, contrasts, calibration, linear probes)."""
import json
import os
import re
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "."


def find(*names):
    for n in names:
        p = os.path.join(D, n)
        if os.path.exists(p):
            return p
    sys.exit(f"Missing input in {D}: {names[0]}")


def signed(x, nd=3):
    return f"$-${abs(x):.{nd}f}" if x < 0 else f"{x:.{nd}f}"


def plus(x, nd=3):
    return f"$-${abs(x):.{nd}f}" if x < 0 else f"$+${x:.{nd}f}"


def table_performance():
    lines = open(find("09_results_tables.log", "v15_09_results_tables.log"), encoding="utf-8-sig").read().splitlines()
    pat = r"([0-9.]+) \[([0-9.]+)--([0-9.]+)\]"
    auc, prc, fam = {}, {}, None
    for line in lines:
        if "test AUROC" in line:
            fam = "C" if line.upper().startswith("CARDIAC") else "T"
        m = re.match(r"^([A-Za-z+\-]+) & " + " & ".join([pat] * 4), line.strip())
        if m and fam:
            auc[(fam, m.group(1))] = m.groups()[1:]
    fam = None
    for line in lines:
        if "macro-AUPRC" in line:
            fam = "C" if line.startswith("Cardiac") else "T"
        if "deltas" in line:
            fam = None
        m = re.match(r"^\s+([A-Za-z+\-]+)\s+" + pat + "$", line.rstrip())
        if m and fam:
            prc[(fam, m.group(1))] = m.groups()[1:]
    arms = [("CXR-only", "CXR"), ("ECG-only", "ECG"), ("Lab-only", "Lab"), ("CXR+ECG", "CXR+ECG"),
            ("CXR+Lab", "CXR+Lab"), ("ECG+Lab", "ECG+Lab"), ("Trimodal", "Trimodal"), None,
            ("Trimodal-NoPretrain", "Trimodal-NoSymile")]
    heads = {"C": ("Cardiac domain", "HF & AF & IHD"), "T": ("Thoracic domain", "Pneumonia & Edema & Effusion")}

    def cell(v, i, bold=False):
        x = v[3 * i:3 * i + 3]
        return (f"\\textbf{{{x[0]}}}" if bold else x[0]) + f" [{x[1]}--{x[2]}]"

    out = []
    for f in "CT":
        if f == "T":
            out.append("\\midrule")
        out += [f"\\multicolumn{{6}}{{l}}{{\\emph{{{heads[f][0]}}}}} \\\\",
                f"Arm & Macro-AUROC & {heads[f][1]} & Macro-AUPRC \\\\", "\\midrule"]
        for a in arms:
            if a is None:
                out.append("\\cmidrule(lr){1-6}")
                continue
            k, n = a
            v, p = auc[(f, k)], prc[(f, k)]
            out.append(f"{n} & {cell(v, 0, k == 'Trimodal')} & {cell(v, 1)} & {cell(v, 2)} & {cell(v, 3)} "
                       f"& {p[0]} [{p[1]}--{p[2]}] \\\\")
    return "\n".join(out)


def table_contrasts():
    T = json.load(open(find("results_thoracic_TEST_v13.json"), encoding="utf-8"))
    C, S = T["contrasts"], T["secondary_pretrain"]

    def row(name, e, lo, hi, p, pfmt):
        return f"{name} & {signed(e)} [{signed(lo)}, {signed(hi)}] & {pfmt(p)} \\\\"

    p3 = lambda p: f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    out = ["\\multicolumn{3}{l}{\\emph{Pre-specified (Holm)}} \\\\"]
    for key, name in (("G1 thoracic - cardiac mean D", "G1: $\\bar D_{\\mathrm{thor}}-\\bar D_{\\mathrm{card}}$"),
                      ("G2 AF: ECG > CXR", "G2: AF, ECG $>$ CXR"),
                      ("G3 Pneumonia: CXR > ECG", "G3: PNA, CXR $>$ ECG")):
        c = C[key]
        out.append(row(name, c["estimate"], c["ic95"][0], c["ic95"][1], c["p_holm"], p3))
    out += ["\\midrule", "\\multicolumn{3}{l}{\\emph{Exploratory, Trimodal $-$ NoSymile}} \\\\"]
    for k, name in (("cardiac", "Cardiac"), ("thoracic", "Thoracic")):
        s = S[k]
        out.append(row(name, s["delta_macro_auroc"], s["ic95"][0], s["ic95"][1], s["p_boot_unadjusted"], p3))
    return "\n".join(out)


def table_calibration():
    nm = {"HF": "HF", "AF": "AF", "IHD": "IHD", "PNA": "Pneumonia", "EDEMA": "Edema", "EFFUSION": "Effusion"}
    base = {}
    num = r"([+\-0-9.]+)"
    for line in open(find("10_calibration.log", "v15_10_calibration.log"), encoding="utf-8-sig"):
        m = re.match(r"^Trimodal\s+(HF|AF|IHD|PNA|EDEMA|EFFUSION)\s+" + r"\s+".join([num] * 6) + r" \|\s+"
                     + r"\s+".join([num] * 5), line)
        if m:
            g = m.groups()
            base[g[0]] = {"raw": (g[1], g[2], g[3:7]), "recal": (g[1], g[7], g[8:12])}
    ci = r"([+\-][0-9.]+) \[([+\-][0-9.]+),([+\-][0-9.]+)\]"
    vals = {}
    for line in open(find("13_calibration_ci.log", "v15_13_calibration_ci.log"), encoding="utf-8-sig"):
        m = re.match(r"^(HF|AF|IHD|PNA|EDEMA|EFFUSION)\s+(raw|recal)\s+" + r"\s+".join([ci] * 4), line)
        if m:
            vals[(m.group(1), m.group(2))] = [float(x) for x in m.groups()[2:]]

    def fmt(point, v, nd):
        f = lambda x: (f"$-${abs(x):.{nd}f}" if x < 0 else f"{x:.{nd}f}")
        p = point.lstrip("+")
        p = "$-$" + p[1:] if p.startswith("-") else p
        return f"{p} [{f(v[1])}, {f(v[2])}]"

    rows = []
    for lab in ("HF", "AF", "IHD", "PNA", "EDEMA", "EFFUSION"):
        if lab == "PNA":
            rows.append("\\midrule")
        for kind in ("raw", "recal"):
            prev, mp, pts = base[lab][kind]
            v = vals[(lab, kind)]
            first = f"{nm[lab]} & {prev}" if kind == "raw" else " & "
            label = "Raw" if kind == "raw" else "Platt"
            rows.append(f"{first} & {label} & {mp} & {fmt(pts[0], v[0:3], 3)} & {fmt(pts[1], v[3:6], 3)} "
                        f"& {fmt(pts[2], v[6:9], 2)} & {fmt(pts[3], v[9:12], 2)} \\\\")
    return "\n".join(rows)


def table_probe():
    LP = json.load(open(find("results_linear_probe_v14.json"), encoding="utf-8"))["full_train"]
    PB = json.load(open(find("results_probe_baselines_v14.json"), encoding="utf-8"))
    best = {"CXR": ("CXR ImageNet (512-d, raw)", "CXR Symile (256-d) − CXR ImageNet (512-d, raw)"),
            "Lab": ("Lab raw percentiles", "Lab Symile − Lab raw percentiles"),
            "Trimodal": ("Trimodal best non-Symile", "Trimodal Symile − Trimodal best non-Symile")}
    ci = lambda d: f"{plus(d['point'])} [{signed(d['ic95'][0])}, {signed(d['ic95'][1])}]"
    out = []
    for dom in ("Cardiac", "Thoracic"):
        if dom == "Thoracic":
            out.append("\\midrule")
        out.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{dom} domain}}}} \\\\")
        for r in ("CXR", "ECG", "Lab", "Trimodal"):
            e = LP[dom][r]
            nm = e["NoPretrain_mean"]
            bv, bd = ("--", "--")
            if r in best:
                bv, bd = f"{PB[dom][best[r][0]]['test_macro']:.3f}", ci(PB[dom][best[r][1]])
            out.append(f"{r:8s} & {e['Symile']['test_macro']:.3f} & {e['CLIP']['test_macro']:.3f} & "
                       f"{nm['test_macro']:.3f}\\,$\\pm$\\,{nm['test_macro_sd_seeds']:.3f} & {bv} & "
                       f"{ci(e['delta_symile_minus_clip'])} & {ci(e['delta_symile_minus_nopretrain'])} & {bd} \\\\")
    return "\n".join(out)


parts = [("Test discrimination (tab:perf)", table_performance),
         ("Pre-specified contrasts (tab:contrasts)", table_contrasts),
         ("Calibration of the trimodal model (tab:calib)", table_calibration),
         ("Linear probes (tab:probe)", table_probe)]
with open("tables.tex", "w", encoding="utf-8") as fh:
    for title, fn in parts:
        fh.write(f"% ---- {title} ----\n{fn()}\n\n")
print("Written: tables.tex")
