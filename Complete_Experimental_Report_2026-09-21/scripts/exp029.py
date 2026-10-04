# -*- coding: utf-8 -*-
"""EXP-029: recompute every statistic from the (uncommitted) quiver CSV and emit the report chapter.

Usage: python3 exp029.py [path/to/qft_vqe_results_quiver.csv]
The CSV is not in the repository. Expected SHA-256 prefix: a1ab67525b0eb4a2.
"""
import sys, os, json, hashlib
from functools import reduce
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/qft_vqe_results_quiver.csv")
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(HERE)
sha = hashlib.sha256(open(CSV, "rb").read()).hexdigest()
assert sha.startswith("a1ab67525b0eb4a2"), f"unexpected file: {sha[:16]}"
q = pd.read_csv(CSV)
LAB = {('standard','none'):'Standard', ('approx_fractional','before'):'AQFT2Frac-Only-Before',
       ('approx_fractional','after'):'AQFT2Frac-Only-After', ('approx_fractional','sandwich'):'AQFT2Frac-Sandwich'}
q['method'] = [LAB.get((v, c), f"{v}-{c}") for v, c in zip(q.qft_variant, q.composition)]
rng = np.random.default_rng(0)   # seed 0 reproduces the interval in 1D_RESULTS.md
def boot(x, n=5000):
    x = np.asarray(x, float); b = rng.choice(x, (n, len(x)), replace=True); m = np.median(b, axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def cliffs(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))
O = dict(sha256_prefix=sha[:16], n=int(len(q)), seeds=q.seed.value_counts().to_dict(),
         models=q.model.value_counts().to_dict(), wall_h=float(q.wall_time_s.sum() / 3600),
         methods={m: dict(n=int(len(g)), median=float(g.rel_error.median()),
                          two_qubit=float(g.two_qubit_count.median()), depth=float(g.depth.median()))
                  for m, g in q.groupby('method') if m in LAB.values()})
key = ['model', 'param', 'n_qubits', 'ansatz', 'optimizer', 'seed']
P = q.pivot_table(index=key, columns='method', values='rel_error')
s = P[['AQFT2Frac-Only-Before', 'Standard']].dropna(); a, b = s['AQFT2Frac-Only-Before'], s.Standard
O['paired'] = dict(n=int(len(s)), win=float((a < b).mean()), ci=boot((a - b).values),
                   p=float(wilcoxon(a, b).pvalue), cliffs=cliffs(a.values, b.values),
                   median_ratio=float(np.median(b / a)), ratio_of_medians=float(b.median() / a.median()))
for lvl in ('optimizer', 'model'):
    O[f'by_{lvl}'] = {k: dict(n=int(len(g)), win=float((g['AQFT2Frac-Only-Before'] < g.Standard).mean()),
                              ratio=float(np.median(g.Standard / g['AQFT2Frac-Only-Before'])),
                              cliffs=cliffs(g['AQFT2Frac-Only-Before'].values, g.Standard.values))
                      for k, g in s.groupby(level=lvl)}
NA = {}
for model in ('TFIM', 'KitaevChain'):
    t = s.xs(model, level='model'); t = t.assign(r=t.Standard / t['AQFT2Frac-Only-Before'])
    NA[model] = {f"{an}|{p}": dict(ratio=float(g.r.median()), n=int(len(g)))
                 for (an, p), g in t.groupby(level=['ansatz', 'param'])}
O['by_ansatz_param'] = NA
# starting-state quality, using the notebook's own Hamiltonian definitions (n = 6, open chain)
I = np.eye(2); X = np.array([[0, 1], [1, 0]]); Z = np.diag([1., -1])
op = lambda n, d: reduce(np.kron, [d.get(i, I) for i in range(n)])
Htf = lambda n, h: sum(-op(n, {i: Z, i+1: Z}) for i in range(n-1)) + sum(-h * op(n, {i: X}) for i in range(n))
Hki = lambda n, mu: sum(-op(n, {i: X, i+1: X}) for i in range(n-1)) + sum(-mu * op(n, {i: Z}) for i in range(n))
n = 6; z = np.zeros(2**n); z[0] = 1; pl = np.ones(2**n) / np.sqrt(2**n); REF = {}
for name, Hf, ps in (('TFIM', Htf, [0.5, 1.0, 1.5, 2.0, 3.0]), ('KitaevChain', Hki, [0.5, 1.0, 2.0])):
    for p in ps:
        H = Hf(n, p); E0 = np.linalg.eigvalsh(H)[0]
        REF[f"{name}|{p}"] = dict(err0=float(abs(z @ H @ z - E0) / abs(E0)), errp=float(abs(pl @ H @ pl - E0) / abs(E0)))
O['reference'] = REF
os.makedirs(f"{B}/data", exist_ok=True)
json.dump(O, open(f"{B}/data/exp029.json", "w"), indent=1, default=str)

# ------------------------------------------------------------------ LaTeX
pc = lambda x: (r"$-$" + pc(-x)) if x < 0 else (f"{100*x:.3g}\\%" if 100*x < 1 else f"{100*x:.2f}\\%")
rx = lambda r: f"{r:.0f}$\\times$" if r >= 100 else f"{r:.1f}$\\times$"
vs = lambda r: (r"\textbf{" + rx(r) + " better}") if r >= 1 else rx(1/r) + " worse"
ar = lambda r: (r"$\uparrow$\textbf{" + rx(r) + "}") if r >= 1 else (r"$\downarrow$" + rx(1/r))
L = []; w = L.append
w(r"\chapter{A second uncatalogued experiment: the AQFT2Frac sweep (EXP-029)}")
w(r"\label{sec:exp029}"); w("")
w(r"\flag{Correction, 2026-10-04.} The first version of this report described EXP-013 --- the analysis "
  r"notebook and \path{1D_RESULTS.md} in \path{Oussama Benchmarking/} --- as a re-analysis of the committed "
  r"EXP-001 to EXP-008 data that added no new runs. \textbf{That was wrong.} It analyses a separate sweep of "
  rf"{O['n']:,} runs, catalogued here as \textbf{{EXP-029}}, which uses a model (\texttt{{KitaevChain}}), a transform "
  r"(\texttt{AQFT2Frac}) and two ans\"atze (HEA, HVA) found nowhere else in the repository. The completeness "
  r"audit missed it because neither its data nor the notebook that produced it was ever committed.".replace(",", "{,}", 0))
w("")
w(r"\section{Provenance}")
w(r"\begin{itemize}[leftmargin=1.4em,itemsep=2pt]")
w(r"\item \textbf{Data:} \path{qft_vqe_results_quiver.csv} --- \flag{not in the repository}. Verified against a "
  rf"local copy, SHA-256 prefix \texttt{{{O['sha256_prefix']}}}.")
w(r"\item \textbf{Generating notebook:} not committed. It is a later version of the committed "
  r"\path{qft_vqe_selfcontained_hpc_n=10.ipynb}, which lacks the \texttt{approx_fractional} variant.".replace("approx_fractional", r"approx\_fractional"))
w(r"\item \textbf{Analysis:} EXP-013, committed 2026-07-19 (\texttt{e50c2435}).")
w(r"\item \textbf{Execution date:} \NA. The local file is dated 2026-06-28, which is a file-system "
  r"timestamp, not an execution date.")
w(r"\item Every number in this chapter was recomputed from the local copy by \path{scripts/exp029.py} and "
  r"every point estimate reproduces \path{1D_RESULTS.md} exactly; bootstrap intervals agree to within "
  r"resampling noise. \flag{None of it can be reproduced from the repository alone.}")
w(r"\end{itemize}"); w("")
w(r"\section{Design}")
w(r"\begin{center}\small\begin{tabular}{@{}p{3.2cm}p{11.6cm}@{}}\toprule")
mods = ", ".join(f"{k} ({v})" for k, v in O['models'].items())
top = max(O['seeds'].values())
for k, v in [("Runs", rf"{O['n']:,}, 0 failures, {O['wall_h']:.1f} hours of compute"),
             ("Models", mods + r"; TFIM swept over $h\in\{0.5,1,1.5,2,3\}$, KitaevChain over $\mu\in\{0.5,1,2\}$ at $t=\Delta=1$, XXZ over $\Delta\in\{0.5,1,2\}$"),
             ("Sizes", "6 and 8 qubits, open boundaries"),
             ("Ans\\\"atze", r"RealAmplitudes, EfficientSU2\_linear, HEA, HVA (2 layers). \flag{HVA opens with a Hadamard on every qubit.}"),
             ("Optimizers", "COBYLA (472), QUIVER (462), SPSA (76); 150 iterations each"),
             ("Transforms", r"Standard; AQFT2Frac (controlled phases truncated at distance 2 and scaled by $\alpha=0.5$) before, after and sandwich, about 240 runs each; plus 2--6 runs each of other variants"),
             ("Seeds", rf"\flag{{Effectively one}}: {top} of {O['n']:,} runs use the same seed, one run per configuration"),
             ("Initialisation", r"Uniform$(-\pi,\pi)\times0.1$ --- small, so the starting state matters"),
             ("Metric", r"Relative error stored as a fraction; shown here as a percent"),
             ("Gate counts", r"\textbf{Recorded} --- depth, two-qubit count and total gates for every run. This is the only dataset in the project that measures circuit cost.")]:
    w(rf"\textbf{{{k}}} & {v} \\")
w(r"\bottomrule\end{tabular}\end{center}"); w("")
w(r"\section{Results}")
mt = O['methods']
w(r"\begin{center}\small\begin{tabular}{@{}lrrr@{}}\toprule")
w(r"\textbf{Method} & \textbf{Runs} & \textbf{Median error} & \textbf{Median two-qubit gates} \\\midrule")
for m in ['AQFT2Frac-Only-Before', 'Standard', 'AQFT2Frac-Sandwich', 'AQFT2Frac-Only-After']:
    w(rf"\texttt{{{m}}} & {mt[m]['n']} & {pc(mt[m]['median'])} & {mt[m]['two_qubit']:.0f} \\")
w(r"\bottomrule\end{tabular}\end{center}"); w("")
pp = O['paired']; bo = O['by_optimizer']; bm = O['by_model']
w(rf"Paired against Standard at the same configuration, \texttt{{AQFT2Frac-Only-Before}} wins "
  rf"\textbf{{{pp['win']:.0%}}} of {pp['n']} pairs. The 95\% CI on the median paired difference is "
  rf"[{pc(pp['ci'][0])}, {pc(pp['ci'][1])}], which excludes zero; Wilcoxon $p={pp['p']:.3f}$; Cliff's "
  rf"$\delta={pp['cliffs']:+.3f}$, a \emph{{negligible}} effect. It is the \textbf{{only dataset in the project}} "
  r"in which a transform arm beats Standard with a confidence interval separated from zero. The after "
  r"and sandwich compositions are worse than Standard.".replace("%", r"\%", 1))
w("")
w(r"\begin{center}\small\begin{tabular}{@{}llrrr@{}}\toprule")
w(r"\textbf{Split} & & \textbf{Pairs} & \textbf{Transform wins} & \textbf{Cliff's $\delta$} \\\midrule")
for lvl, d_, keys in (('optimizer', bo, ['COBYLA', 'QUIVER', 'SPSA']),
                      ('model', bm, ['TFIM', 'KitaevChain', 'TightBinding', 'XXZ', 'HeisenbergXXX', 'XY'])):
    for i, k in enumerate(keys):
        v = d_[k]
        w(rf"{('by ' + lvl) if i == 0 else ''} & \texttt{{{k}}} & {v['n']} & {v['win']:.0%} & ${v['cliffs']:+.3f}$ \\".replace("%", r"\%"))
    w(r"\addlinespace")
w(r"\bottomrule\end{tabular}\end{center}"); w("")
w(r"\noindent Three readings follow. The gain is \textbf{not QUIVER-specific} --- it is larger under COBYLA. "
  r"It is \textbf{model-specific}: present on TFIM (small effect) and KitaevChain (medium effect), "
  r"absent or reversed on the Heisenberg-type models and XY. And it is \textbf{not free}: the before-arm "
  rf"uses a median of {mt['AQFT2Frac-Only-Before']['two_qubit']:.0f} two-qubit gates against Standard's "
  rf"{mt['Standard']['two_qubit']:.0f}, more than twice as many, for a "
  rf"{mt['Standard']['median']/mt['AQFT2Frac-Only-Before']['median']:.2f}$\times$ improvement in median error.")
w("")
w(r"\section{Mechanism: mostly the starting state}")
w(r"\texttt{AQFT2Frac} applied before the ansatz maps $\ket{0\cdots0}$ to \emph{exactly} $\ket{+}^{\otimes n}$: "
  r"each controlled phase is controlled by a qubit still in $\ket{0}$ when it acts. So on these models it is a "
  r"starting-state change, and Chapter~\ref{sec:refstructure} predicts it should help exactly where "
  r"$\ket{+}^{\otimes n}$ is the better start. The HVA ansatz supplies a natural experiment: its own opening "
  r"Hadamard layer \emph{cancels} the transform, so on HVA the transform arm starts at $\ket{0}$ instead.")
w("")
R_ = O['reference']; NA = O['by_ansatz_param']
w(r"\begin{center}\footnotesize\begin{tabular}{@{}lccccc@{}}\toprule")
w(r"\textbf{TFIM}, transform vs Standard & $h=0.5$ & $1.0$ & $1.5$ & $2.0$ & $3.0$ \\\midrule")
w(r"error of $\ket{0}$ start & " + " & ".join(pc(R_[f'TFIM|{h}']['err0']) for h in [0.5,1.0,1.5,2.0,3.0]) + r" \\")
w(r"error of $\ket{+}$ start & " + " & ".join(pc(R_[f'TFIM|{h}']['errp']) for h in [0.5,1.0,1.5,2.0,3.0]) + r" \\\midrule")
for an, lab in [('RealAmplitudes', r'RealAmplitudes, starts $\ket{+}$'), ('EfficientSU2_linear', r'EfficientSU2, starts $\ket{+}$'),
                ('HEA', r'HEA, starts $\ket{+}$'), ('HVA', r'\textbf{HVA, starts $\ket{0}$}')]:
    w(lab + " & " + " & ".join(ar(NA['TFIM'][f'{an}|{h}']['ratio']) for h in [0.5, 1.0, 1.5, 2.0, 3.0]) + r" \\")
w(r"\bottomrule\end{tabular}\end{center}")
w(r"{\small $\uparrow$ = the transform arm wins by that factor; $\downarrow$ = it loses by that factor "
  r"(median paired ratio).}"); w("")
w(r"\noindent HVA is the clearest evidence. It is the only ansatz on which the transform lands on $\ket{0}$, and the "
  r"only one whose verdict flips: it wins where $\ket{0}$ is the better start ($h=0.5$) and loses by growing "
  r"margins as $\ket{+}$ becomes the better start. The other three win wherever $\ket{+}$ is better. "
  r"\flag{It is not the whole story}: at $h=0.5$ RealAmplitudes and HEA still win modestly from the worse "
  r"start. On TFIM the starting state is the dominant effect, not the only one.")
w("")
k = NA['KitaevChain']
w(r"\textbf{KitaevChain} ($-XX-\mu Z$, a TFIM with $X$ and $Z$ exchanged) is only partly explained. HVA again "
  rf"follows the rule --- {vs(k['HVA|0.5']['ratio'])} at $\mu=0.5$, where $\ket{{+}}$ is better, and "
  rf"{vs(k['HVA|2.0']['ratio'])} at $\mu=2$, where $\ket{{0}}$ is better. But the other ans\"atze also win "
  rf"from the \emph{{worse}} start (RealAmplitudes {vs(k['RealAmplitudes|2.0']['ratio'])} at $\mu=2$), which the "
  r"starting state does not explain.")
w("")
w(r"\noindent\textbf{Precision.} The per-ansatz cells hold 4--7 runs on a single seed. Treat the direction "
  r"of each result as indicative and the multipliers as unreliable.")
w("")
w(r"\section{What it changes in this report}")
w(r"\begin{itemize}[leftmargin=1.4em,itemsep=3pt]")
w(r"\item The 1D verdict is qualified, not reversed: no Fourier wrapper helps across models, but EXP-029 shows a "
  r"model-specific gain on TFIM and KitaevChain. On TFIM that gain is mostly a starting-state effect, "
  r"consistent with the project's central finding; on KitaevChain part of it is unexplained.")
w(r"\item The 2D verdict is unaffected.")
w(r"\item The claim that circuit cost was never measured is narrowed: it was never measured in any \emph{committed} "
  r"result file. EXP-029 records it, and committing that file would make it available.")
w(r"\item The completeness audit now counts 29 experiments, and its list of open items gains one.")
w(r"\end{itemize}")
open(f"{B}/tex/exp029.tex", "w").write("\n".join(L) + "\n")
print(f"wrote data/exp029.json and tex/exp029.tex  (paired win {pp['win']:.0%}, d {pp['cliffs']:+.3f})")

# ------------------------------------------------------------------ compact subsection for the short paper
S = []; v = S.append
v(r"\subsection{The one exception: an approximate-fractional sweep (EXP-029)}")
v(r"\label{sec:exp029short}")
v(rf"A sweep of {O['n']:,} runs --- six 1D models including \texttt{{KitaevChain}}, four ans\"atze, three "
  r"optimizers, 6 and 8 qubits --- tested \texttt{AQFT2Frac}, a QFT with its controlled phases truncated at "
  r"distance 2 and scaled by $\alpha=0.5$. \flag{Its data and generating notebook were never committed}; the "
  r"numbers below were verified against a local copy and reproduce the committed analysis exactly. It is "
  r"effectively single-seed.")
v("")
v(rf"It is the only dataset in which a transform arm beats Standard with a confidence interval separated from "
  rf"zero: \texttt{{AQFT2Frac-Only-Before}} wins {pp['win']:.0%} of {pp['n']} matched pairs, Wilcoxon "
  rf"$p={pp['p']:.3f}$, Cliff's $\delta={pp['cliffs']:+.3f}$ (negligible). The gain is model-specific --- "
  rf"TFIM {bm['TFIM']['win']:.0%} wins, KitaevChain {bm['KitaevChain']['win']:.0%}, while Heisenberg, XXZ "
  rf"and XY lose --- and it is \emph{{not}} QUIVER-specific (COBYLA {bo['COBYLA']['win']:.0%}, QUIVER "
  rf"{bo['QUIVER']['win']:.0%}).".replace("%", r"\%"))
v("")
v(r"\textbf{On TFIM it is mostly the starting state.} The transform maps $\ket{0\cdots0}$ to exactly "
  r"$\ket{+}^{\otimes n}$, which is close to the TFIM ground state at large field. The HVA ansatz opens with "
  r"its own Hadamard layer, which cancels the transform and sends that arm to $\ket{0}$ instead --- and HVA "
  rf"is the only ansatz whose verdict flips with the field: {vs(NA['TFIM']['HVA|0.5']['ratio'])} at $h=0.5$, "
  rf"{vs(NA['TFIM']['HVA|3.0']['ratio'])} at $h=3$. On KitaevChain HVA follows the same rule, but the other "
  r"ans\"atze also win from the worse start, so part of that gain is unexplained. Cells hold 4--7 runs on one "
  r"seed: trust the direction, not the multipliers.")
open(f"{B}/tex/exp029_short.tex", "w").write("\n".join(S) + "\n")
print("wrote tex/exp029_short.tex")
