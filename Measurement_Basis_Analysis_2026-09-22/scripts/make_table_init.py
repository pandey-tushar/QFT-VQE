# -*- coding: utf-8 -*-
"""Table 6: the initialisation-scale dependence of the TFIM reference effect."""
import json, os
R = "/tmp/qv/repo"; B = f"{R}/Measurement_Basis_Analysis_2026-09-22"
T = f"{B}/tex/tables"; os.makedirs(T, exist_ok=True)
d = json.load(open(f"{B}/data/init_scale_tfim.json"))
SHORT = {"TightBinding": "TightBinding", "XYModel": "XY", "HeisenbergXXX": "Heisenberg",
         "XXZModel": "XXZ", "TransverseIsing_h3": r"TFIM ($h{=}3$)"}
ORDER = ["TransverseIsing_h3", "TightBinding", "HeisenbergXXX"]
rows = []
for m in ORDER:
    for n in (4, 6):
        cells = []
        for tag in ("init_0.1", "init_pi"):
            r = next((x for x in d[tag] if x["model"] == m and x["n"] == n), None)
            if r is None:
                cells += ["---", "---", "---"]; continue
            rat = f"{r['median_ratio']:.1f}$\\times$"
            if r["median_ratio"] > 3 and r["wins"] >= 4:
                rat = r"\textbf{%s}" % rat
            cells += [f"{r['median_b']:.5f}", f"{r['median_a']:.5f}",
                      f"{rat} ({r['wins']}/{r['n_seeds']})"]
        rows.append(" & ".join([SHORT[m] if n == 4 else "", str(n)] + cells) + r" \\")
    rows.append(r"\addlinespace")
body = "\n".join(rows).rstrip()
open(f"{T}/T6_init.tex", "w").write("\n".join([
    r"\begin{table}[htbp]\centering\footnotesize",
    r"\caption[Table 6 --- initialisation scale and the TFIM reference effect]{"
    r"\textbf{Table 6 --- the TFIM reference effect appears only at small initialisation scale.} "
    r"\texttt{QFT-Only-Before} against \texttt{Standard}, paired by seed, 5 seeds per cell. Both "
    r"columns use \texttt{EfficientSU2\_linear} (reps 2), L-BFGS-B and \texttt{max\_iter}=150, so "
    r"the \emph{only} difference is the initialisation scale $s$ ($s=0.1$ from EXP-010, $s=\pi$ "
    r"from EXP-007). Ratio is the median of Standard/Before; bold marks a $>3\times$ gain won on at "
    r"least 4 of 5 seeds.}\label{tab:init}",
    r"\begin{tabular}{@{}lr|rrr|rrr@{}}", r"\toprule",
    r" & & \multicolumn{3}{c|}{\textbf{initialisation} $s=0.1$} & "
    r"\multicolumn{3}{c}{\textbf{initialisation} $s=\pi$} \\",
    r"\textbf{Model} & \textbf{$n$} & Standard & Before & ratio (wins) & "
    r"Standard & Before & ratio (wins) \\",
    r"\midrule", body, r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n")
print("wrote T6_init.tex")
