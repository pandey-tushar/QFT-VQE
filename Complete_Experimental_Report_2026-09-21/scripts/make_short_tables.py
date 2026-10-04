# -*- coding: utf-8 -*-
"""Tables specific to the short design/methods/results paper (tex/tables/S*.tex)."""
import pandas as pd, numpy as np, os, csv, glob, itertools
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
B="Complete_Experimental_Report_2026-09-21"; T=f"{B}/tex/tables"; D="2D Experiments/results/"
BODIES={}
def w(n,b): BODIES[n]=b.rstrip(); print("  ",n)
rng=np.random.default_rng(2024)
def esc(x): return str(x).replace("_","\\_")
def boot(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    if len(x)<2: return (np.nan,np.nan)
    b=rng.choice(x,(4000,len(x)),replace=True); m=np.median(b,axis=1)
    return np.percentile(m,2.5),np.percentile(m,97.5)
def cliffs(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if not len(a) or not len(b): return np.nan
    return ((a[:,None]>b[None,:]).sum()-(a[:,None]<b[None,:]).sum())/(len(a)*len(b))

# ---------- S1: experimental design ----------
DES=[
 ("EXP-001","Does a QFT wrapper improve VQE accuracy?","5 spin/fermion","4--12","3","COBYLA, SPSA, L-BFGS-B","Std, Before, After, Sand.","0--4","3769"),
 ("EXP-002","Reduced-cost replication of EXP-001","3","4--8","2","COBYLA, L-BFGS-B","Std, Before, After, Sand.","0--4","720"),
 ("EXP-003","Five-model screen on \\texttt{lightning}","5","4, 6","2","COBYLA, L-BFGS-B","Std, Before, After, Sand.","0--4","800"),
 ("EXP-004","Baseline-only control (no transform arm)","5","4, 6","3","COBYLA, L-BFGS-B","Standard only","0--4","300"),
 ("EXP-006","Do truncated/fractional QFTs retain any gain?","3","4, 6","1","L-BFGS-B","11 arms incl. AQFT2/3, FracQFT","0--4","330"),
 ("EXP-007","Rerun of EXP-006 after the FracQFT fix","3","4, 6","1","L-BFGS-B","same 11 arms","0--4","330"),
 ("EXP-008","Is QUIVER robust to shot noise?","3","4","1","COBYLA, L-BFGS-B, QUIVER","Std, Sandwich","0--9","180"),
 ("EXP-009","Does that advantage survive without noise?","2","4, 6","1","L-BFGS-B, QUIVER","Std, Sand., FracQFT-Before","0--9","130"),
 ("EXP-010","Does a small init scale expose a reference gain?","3","4, 6","1","L-BFGS-B","Std, Before, After","0--4","90"),
 ("EXP-011","Is the final error governed by the start state?","5 (re-analysis)","4--12","3","all three","all 11 arms","0--4","4099"),
 ("EXP-014","Does the QFT diagonalise free fermions?","tight-binding","4, 6","---","--- (analytic)","QFT vs FFFT","---","5"),
 ("EXP-015","Positive control: can the pipeline hit $E_0$?","2D tight-binding","4","Givens","L-BFGS-B","none, FFFT","---","2"),
 ("EXP-017","Does the 2D gain survive reference matching?","2D Hubbard $2\\times3$","12","HVA $L{=}6$","L-BFGS-B","none, sandwich","3 seeds","24"),
 ("EXP-018","RQ1/RQ2/RQ3 on 2D Hubbard","2D Hubbard $2\\times3$","12","HVA $L{=}2,4,6$","L-BFGS-B","none + 4 transform arms","0--4","375"),
 ("EXP-019","Does the QFT help 2D spin models near $h_c$?","TFIM, Heis., XXZ","16","shallow","L-BFGS-B","none, Before, After, Sand.","uneven","253*"),
 ("EXP-020","Does the reference alone reproduce the effect?","2D Hubbard $2\\times3$","12","HVA $L{=}2,4,6$","L-BFGS-B","\\textbf{no transform}; 4 references","0--4","300"),
 ("EXP-029","Does an approximate-fractional QFT help across ans\\\"atze and optimizers?","6 incl.\\ KitaevChain","6, 8","4","COBYLA, QUIVER, SPSA","Std; AQFT2Frac before/after/sand.","1 (eff.)","1010*"),
 ("EXP-028","Independent reimplementation (recovered)","5","8--12","3","COBYLA, SPSA, L-BFGS-B","Std, Before, After, Sand.","42 only","54*"),
]
w("S1_design","\n".join(" & ".join(r)+" \\\\" for r in DES))

# ---------- S2: results summary, one line per question ----------
fb=pd.read_csv('results/full_benchmark_raw.csv')
p=fb.pivot_table(index=['model','n_sites','ansatz','optimizer','seed'],columns='method',values='rel_error_pct')
rows=[]
for m,lab in [('QFT-Only-Before','QFT-Only-Before'),('QFT-Only-After','QFT-Only-After'),('QFT-Sandwich','QFT-Sandwich')]:
    s=p[[m,'Standard']].dropna(); d=s[m]-s['Standard']; lo,hi=boot(d.values)
    rows.append(" & ".join(["EXP-001",f"\\texttt{{{lab}}}",str(len(s)),
        f"{int((s[m]<s['Standard']).sum())} ({(s[m]<s['Standard']).mean()*100:.1f}\\%)",
        f"{np.median(d):+.4f}",f"[{lo:+.3f}, {hi:+.3f}]",f"{cliffs(s[m].values,s['Standard'].values):+.3f}",
        "no effect" if abs(cliffs(s[m].values,s['Standard'].values))<0.147 else "adverse"])+" \\\\")
h=pd.read_csv(D+'phase1_hubbard.csv'); pv=h.pivot_table(index=['U','depth','seed'],columns='arm',values='rel_error')
for a in ['FFFT-Sandwich','FFFT-Before','FFFT-After','QFT-Before']:
    s=pv[[a,'none']].dropna(); d=s[a]-s['none']; lo,hi=boot(d.values); cd=cliffs(s[a].values,s['none'].values)
    rows.append(" & ".join(["EXP-018",f"\\texttt{{{a}}}",str(len(s)),
        f"{int((s[a]<s['none']).sum())} ({(s[a]<s['none']).mean()*100:.1f}\\%)",
        f"{np.median(d):+.4f}",f"[{lo:+.4f}, {hi:+.4f}]",f"{cd:+.3f}",
        "no effect" if abs(cd)<0.147 else "adverse"])+" \\\\")
sp=pd.read_csv(D+'stateprep_hubbard.csv'); pv2=sp.pivot_table(index=['U','depth','seed'],columns='arm',values='rel_error')
for a in ['neel','product','random']:
    s=pv2[[a,'hf']].dropna(); d=s[a]-s['hf']; lo,hi=boot(d.values); cd=cliffs(s[a].values,s['hf'].values)
    rows.append(" & ".join(["EXP-020",f"\\texttt{{{a}}} vs \\texttt{{hf}}",str(len(s)),
        f"{int((s[a]<s['hf']).sum())} ({(s[a]<s['hf']).mean()*100:.1f}\\%)",
        f"{np.median(d):+.4f}",f"[{lo:+.4f}, {hi:+.4f}]",f"{cd:+.3f}","adverse"])+" \\\\")
w("S2_summary","\n".join(rows))

# ---------- S3: per-model x method medians (1D) ----------
rows=[]
for mo,g in fb.groupby('model'):
    cells=[]
    for me in ['Standard','QFT-Only-Before','QFT-Only-After','QFT-Sandwich']:
        v=g[g.method==me].rel_error_pct
        cells.append(f"{v.median():.3f}" if len(v) else "--")
    best=min(range(4),key=lambda i: float(cells[i]) if cells[i]!="--" else 1e9)
    cells[best]=f"\\textbf{{{cells[best]}}}"
    pw=g.pivot_table(index=['n_sites','ansatz','optimizer','seed'],columns='method',values='rel_error_pct')
    s=pw[['QFT-Only-Before','Standard']].dropna()
    rows.append(" & ".join([f"\\texttt{{{esc(mo)}}}",str(len(g))]+cells+
        [f"{cliffs(s['QFT-Only-Before'].values,s['Standard'].values):+.3f}"])+" \\\\")
w("S3_bymodel","\n".join(rows))

# ---------- S4: per-optimizer x method medians (1D) ----------
rows=[]
for op,g in fb.groupby('optimizer'):
    cells=[]
    for me in ['Standard','QFT-Only-Before','QFT-Only-After','QFT-Sandwich']:
        v=g[g.method==me].rel_error_pct
        cells.append(f"{v.median():.3f}" if len(v) else "--")
    best=min(range(4),key=lambda i: float(cells[i]) if cells[i]!="--" else 1e9)
    cells[best]=f"\\textbf{{{cells[best]}}}"
    pw=g.pivot_table(index=['model','n_sites','ansatz','seed'],columns='method',values='rel_error_pct')
    s=pw[['QFT-Only-Before','Standard']].dropna()
    rows.append(" & ".join([f"\\texttt{{{esc(op)}}}",str(len(g))]+cells+
        [f"{cliffs(s['QFT-Only-Before'].values,s['Standard'].values):+.3f}"])+" \\\\")
w("S4_byoptimizer","\n".join(rows))

SPEC={
 "S1_design":dict(land=True,size=r"\footnotesize",colspec="@{}p{1.5cm}p{4.8cm}p{2.4cm}p{1.3cm}p{1.3cm}p{3.4cm}p{4.2cm}p{1.4cm}p{1.2cm}@{}",
   head=r"\textbf{Exp} & \textbf{Question asked} & \textbf{Models} & \textbf{Qubits} & \textbf{Ans\"atze} & \textbf{Optimizers} & \textbf{Arms} & \textbf{Seeds} & \textbf{Runs}",
   short="Table 1 --- experimental design",
   cap=r"\textbf{Table 1 --- experimental design.} The 18 experiments forming the experimental programme. Five further result-producing experiments are omitted here as non-experimental (a pipeline smoke test, two literature/analysis exercises, a superseded early run, and the write-up); all 29 are catalogued in the full report. ``Arms'' lists the levels of the factor under test. Starred run counts are partial: EXP-019 recorded 253 of 720 and its data file was not committed; EXP-028 survives only as 54 runs of a truncated log; EXP-029's 1{,}010 runs were never committed."),
 "S2_summary":dict(size=r"\small",colspec="@{}llrrrrrl@{}",
   head=r"\textbf{Exp} & \textbf{Arm vs baseline} & \textbf{Pairs} & \textbf{Wins} & \textbf{Median $\Delta$} & \textbf{95\% CI} & \textbf{Cliff's $\delta$} & \textbf{Reading}",
   short="Table 2 --- headline paired results",
   cap=r"\textbf{Table 2 --- headline paired results.} Every comparison is paired within matched cells. EXP-001 is in percentage points; the 2D rows are in fractional relative error. A negative median difference would favour the arm. $\delta>0$ means the arm is worse; $|\delta|<0.147$ is negligible."),
 "S3_bymodel":dict(size=r"\small",colspec="@{}lrrrrrr@{}",
   head=r"\textbf{Model} & \textbf{Runs} & \textbf{Standard} & \textbf{Before} & \textbf{After} & \textbf{Sandwich} & \textbf{$\delta$ Before}",
   short="Table 3 --- 1D median error by model and arm",
   cap=r"\textbf{Table 3 --- EXP-001 median relative error (\%) by model and transform arm.} Best per row in bold. The final column is Cliff's $\delta$ for \texttt{QFT-Only-Before} against \texttt{Standard}, paired within that model."),
 "S4_byoptimizer":dict(size=r"\small",colspec="@{}lrrrrrr@{}",
   head=r"\textbf{Optimizer} & \textbf{Runs} & \textbf{Standard} & \textbf{Before} & \textbf{After} & \textbf{Sandwich} & \textbf{$\delta$ Before}",
   short="Table 4 --- 1D median error by optimizer and arm",
   cap=r"\textbf{Table 4 --- EXP-001 median relative error (\%) by optimizer and transform arm.} Best per row in bold. Optimizer budgets are not matched: COBYLA is uncapped while SPSA and L-BFGS-B stop at 150 iterations."),
}
LAB={"S1_design":"tab:design","S2_summary":"tab:summary","S3_bymodel":"tab:bymodel","S4_byoptimizer":"tab:byopt"}
for name,body in BODIES.items():
    sp=SPEC[name]; out=[]
    if sp.get("land"): out.append(r"\begin{landscape}")
    out+=[r"\begin{table}[htbp]\centering"+(sp.get("size") or r"\small"),
          r"\caption[%s]{%s}\label{%s}"%(sp["short"],sp["cap"],LAB[name]),
          r"\begin{tabular}{%s}"%sp["colspec"],r"\toprule",sp["head"]+r" \\",r"\midrule",
          body,r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    if sp.get("land"): out.append(r"\end{landscape}")
    open(f"{T}/{name}.tex","w",encoding="utf-8").write("\n".join(out)+"\n")
print("wrapped",len(BODIES),"short tables")

print("short tables complete")
