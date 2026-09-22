# -*- coding: utf-8 -*-
"""LaTeX tables for the measurement-basis report. All values read from the JSONs."""
from __future__ import annotations
import json, os, numpy as np
W = "/tmp/qftmb/work"
B = "/tmp/qftmb/repo/Measurement_Basis_Analysis_2026-09-22"
T = f"{B}/tex/tables"; os.makedirs(T, exist_ok=True)
SHORT = {"TightBinding": "TightBinding", "XYModel": "XY", "HeisenbergXXX": "Heisenberg",
         "XXZModel": "XXZ", "TransverseIsing_h3": r"TFIM ($h{=}3$)"}
MODELS = ["TightBinding", "XYModel", "HeisenbergXXX", "XXZModel", "TransverseIsing_h3"]
def esc(s): return str(s).replace("_", r"\_")
def sci(x, sig=1):
    """LaTeX scientific notation, e.g. $5.0\\times10^{-16}$."""
    if x == 0: return "$0$"
    e = int(np.floor(np.log10(abs(x)))); m = x / 10 ** e
    if -2 <= e <= 3: return f"${x:.{max(sig,2)}g}$"
    return f"${m:.{sig}f}\\times10^{{{e}}}$"
def emit(name, colspec, head, body, cap, short, label, size=r"\small", land=False):
    out = ([r"\begin{landscape}"] if land else []) + [
        r"\begin{table}[htbp]\centering" + size,
        r"\caption[%s]{%s}\label{%s}" % (short, cap, label),
        r"\begin{tabular}{%s}" % colspec, r"\toprule", head + r" \\", r"\midrule",
        body.rstrip(), r"\bottomrule", r"\end{tabular}", r"\end{table}"] + \
        ([r"\end{landscape}"] if land else [])
    open(f"{T}/{name}.tex", "w").write("\n".join(out) + "\n"); print("  ", name)

# ---- T1: bare Hamiltonian measurement cost ----
A = json.load(open(f"{W}/analysis_partA.json"))["bare"]
rows = []
for m in MODELS:
    r = sorted([x for x in A if x["model"] == m], key=lambda x: x["n"])
    terms = "/".join(str(x["n_terms"]) for x in r)
    rows.append(" & ".join([SHORT[m], terms, str(r[0]["n_qwc"]), str(r[0]["n_gc"]),
        f"{r[0]['shot_saving']:.2f}", f"{r[-1]['shot_saving']:.2f}",
        sci(r[-1]['shots_naive']), sci(r[-1]['shots_qwc'])]) + r" \\")
emit("T1_bare", "@{}lccccccc@{}",
     r"\textbf{Model} & \textbf{Terms, $n{=}4\!\to\!12$} & \textbf{QWC} & \textbf{GC} & "
     r"\textbf{save $n{=}4$} & \textbf{save $n{=}12$} & \textbf{shots naive} & \textbf{shots grp.}",
     "\n".join(rows),
     r"\textbf{Table 1 --- measurement cost of the bare Hamiltonians.} ``QWC'' is the number of "
     r"qubit-wise-commuting measurement settings (constant in $n$ for every model); ``GC'' the number "
     r"of generally commuting groups. ``Saving'' is shots$_{\rm naive}$/shots$_{\rm grouped}$ for "
     r"energy precision $\varepsilon=10^{-3}$ under variance-optimal allocation, evaluated at the "
     r"exact ground state. Shot counts are for $n=12$.",
     "Table 1 --- measurement cost of the bare Hamiltonians", "tab:bare", size=r"\footnotesize")

# ---- T2: per-qubit basis map ----
BM = json.load(open(f"{W}/basis_maps.json"))
rows = []
for rec in sorted(BM, key=lambda r: MODELS.index(r["model"])):
    for k, s in enumerate(rec["settings"]):
        gates = "none --- direct $Z$ readout" if s["n_rotation_gates"] == 0 else \
                ("$H$ on every qubit" if s["basis"][0] == "X" else "$S^{\\dagger}H$ on every qubit")
        rows.append(" & ".join([SHORT[rec["model"]] if k == 0 else "",
            str(s["index"]), r"\texttt{%s}" % s["basis"], str(s["n_terms"]),
            str(s["n_rotation_gates"]), gates]) + r" \\")
    rows.append(r"\addlinespace")
emit("T2_basis", "@{}llccp{1.5cm}p{4.6cm}@{}",
     r"\textbf{Model} & \textbf{Setting} & \textbf{Per-qubit basis} & \textbf{Terms} & "
     r"\textbf{Rotation gates} & \textbf{What to apply before readout}",
     "\n".join(rows),
     r"\textbf{Table 2 --- which qubit is measured in which basis.} The complete measurement "
     r"recipe at $n=6$. Each setting is one circuit execution. Every model turns out to need only "
     r"\emph{uniform} settings: within a setting every qubit takes the same basis, so no model "
     r"requires a mixed per-qubit pattern.",
     "Table 2 --- per-qubit measurement basis", "tab:basis", size=r"\footnotesize")

# ---- T3: transform effect on the observable ----
F = json.load(open(f"{W}/analysis_fsft.json"))
order = ["None", "QFT", "FFFT (DFT)", "FSFT (DST)"]
rows = []
for m in MODELS:
    cells = []
    for t in order:
        r = next(x for x in F if x["model"] == m and x["n"] == 6 and x["transform"] == t)
        mark = r"\textbf{" if r["offdiag"] < 1e-10 else ""
        end = "}" if mark else ""
        cells.append(f"{mark}{r['n_terms']}{end}")
        cells.append(f"{mark}{r['n_qwc']}{end}")
    rows.append(" & ".join([SHORT[m]] + cells) + r" \\")
emit("T3_transform", "@{}l|cc|cc|cc|cc@{}",
     r"\textbf{Model} & \multicolumn{2}{c|}{\textbf{no transform}} & \multicolumn{2}{c|}{\textbf{QFT}} & "
     r"\multicolumn{2}{c|}{\textbf{FFFT (DFT)}} & \multicolumn{2}{c}{\textbf{FSFT (DST)}} \\"
     "\n" + r" & terms & sett. & terms & sett. & terms & sett. & terms & sett.",
     "\n".join(rows),
     r"\textbf{Table 3 --- what each transform does to the measured operator} ($n=6$). Moving the "
     r"transform onto the observable replaces $H$ by $F^{\dagger}HF$. ``terms'' is the number of Pauli "
     r"terms, ``sett.'' the number of measurement settings. Bold marks exact diagonalisation. The QFT "
     r"makes every model far more expensive; the sine transform reduces the two free-fermion models "
     r"to a single setting.",
     "Table 3 --- transform effect on the observable", "tab:transform")

# ---- T4: boundary conditions ----
BC = json.load(open(f"{W}/analysis_bc.json"))
rows = []
for bc in ("open", "periodic"):
    for tr in ("FFFT (DFT)", "FSFT (DST)"):
        cells = []
        for n in (4, 6, 8):
            r = next(x for x in BC if x["boundary"] == bc and x["transform"] == tr and x["n"] == n)
            v = sci(r["offdiag"])
            cells.append((r"\textbf{%s}" % v) if r["diagonalised"] else v)
        r8 = next(x for x in BC if x["boundary"] == bc and x["transform"] == tr and x["n"] == 8)
        rows.append(" & ".join([bc, tr] + cells + [str(r8["n_terms"]), str(r8["n_qwc"]),
                    r"\textbf{yes}" if r8["diagonalised"] else "no"]) + r" \\")
emit("T4_bc", "@{}llcccccc@{}",
     r"\textbf{Boundary} & \textbf{Transform} & \textbf{offdiag $n{=}4$} & \textbf{$n{=}6$} & "
     r"\textbf{$n{=}8$} & \textbf{terms} & \textbf{settings} & \textbf{diagonalised?}",
     "\n".join(rows),
     r"\textbf{Table 4 --- boundary conditions decide which transform works.} Off-diagonal Frobenius "
     r"weight of the Jordan-Wigner tight-binding Hamiltonian after rotation; $0$ means the transform is "
     r"the exact eigenbasis. Term and setting counts are at $n=8$. Each transform diagonalises exactly "
     r"one boundary condition, and the project's chains are open.",
     "Table 4 --- boundary conditions and transforms", "tab:bc")
print("tables written (T5 pending Part C)")

# ---- T5: finite-shot VQE experiment ----
if os.path.exists(f"{W}/analysis_partC.json"):
    C = json.load(open(f"{W}/analysis_partC.json"))
    rng = np.random.default_rng(11)
    def boot(x):
        x = np.asarray(x, float)
        if len(x) < 2: return (np.nan, np.nan)
        b = rng.choice(x, (4000, len(x)), replace=True); m = np.median(b, axis=1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)
    def cliffs(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float)
        return ((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b))
    rows = []
    for m in MODELS:
        base = {r["seed"]: r["rel_error_pct"] for r in C if r["model"] == m and r["strategy"] == "naive"}
        for s in ("naive", "qwc", "adapted"):
            v = {r["seed"]: r["rel_error_pct"] for r in C if r["model"] == m and r["strategy"] == s}
            if not v: continue
            arr = np.array([v[k] for k in sorted(v)])
            ns = next(r["n_settings"] for r in C if r["model"] == m and r["strategy"] == s)
            sp = next(r["shots_per_setting"] for r in C if r["model"] == m and r["strategy"] == s)
            lo, hi = boot(arr)
            if s == "naive":
                extra = ["---", "---", "---"]
            else:
                common = sorted(set(v) & set(base))
                a = np.array([v[k] for k in common]); b = np.array([base[k] for k in common])
                wins = int((a < b).sum())
                extra = [f"{wins}/{len(common)}", f"{np.median(a-b):+.2f}", f"{cliffs(a,b):+.3f}"]
            rows.append(" & ".join([SHORT[m] if s == "naive" else "", r"\texttt{%s}" % s,
                str(ns), str(sp), f"{np.median(arr):.2f}",
                f"[{lo:.2f}, {hi:.2f}]"] + extra) + r" \\")
        rows.append(r"\addlinespace")
    emit("T5_shots", "@{}llccccccc@{}",
         r"\textbf{Model} & \textbf{Readout} & \textbf{Set.} & \textbf{Sh./set.} & "
         r"\textbf{Med.\ err} & \textbf{95\% CI} & \textbf{Wins} & "
         r"\textbf{Med.\ $\Delta$} & \textbf{$\delta$}",
         "\n".join(rows),
         r"\textbf{Table 5 --- VQE at a fixed 1024-shot budget per energy evaluation.} "
         r"$n=4$, \texttt{EfficientSU2\_linear} (reps 2), COBYLA, 150 iterations, 20 seeds, final "
         r"parameters re-scored exactly. \texttt{adapted} applies the fermionic sine transform and "
         r"reads a single all-$Z$ setting; it is only defined for the two models the FSFT exactly "
         r"diagonalises. Comparisons against \texttt{naive} are paired by seed; $\delta<0$ favours "
         r"the grouped readout.",
         "Table 5 --- finite-shot VQE experiment", "tab:shots", size=r"\footnotesize")
