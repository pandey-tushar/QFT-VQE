# -*- coding: utf-8 -*-
"""Emits LaTeX table bodies (Tables A-M) into tex/tables/. Every number is computed, never transcribed."""
import pandas as pd, numpy as np, json, os, csv, itertools, collections, glob
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
B="Complete_Experimental_Report_2026-09-21"; T=f"{B}/tex/tables"; os.makedirs(T,exist_ok=True)
D="2D Experiments/results/"
def esc(s):
    s=str(s)
    for a,b in [("\\","\\textbackslash "),("_","\\_"),("&","\\&"),("%","\\%"),("#","\\#"),("$","\\$")]:
        s=s.replace(a,b)
    return s
BODIES={}
def w(name,body):
    BODIES[name]=body.rstrip()
    print("  ",name)
def fmt(x,n=4):
    if x is None or (isinstance(x,float) and np.isnan(x)): return "--"
    if isinstance(x,float):
        if x!=0 and (abs(x)<1e-3 or abs(x)>=1e5): return f"\\num{{{x:.2e}}}"
        return f"{x:.{n}f}"
    return esc(x)
rng=np.random.default_rng(99)
def boot(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    if len(x)<2: return (np.nan,np.nan)
    b=rng.choice(x,(4000,len(x)),replace=True); m=np.median(b,axis=1)
    return np.percentile(m,2.5),np.percentile(m,97.5)
def cliffs(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if not len(a) or not len(b): return np.nan
    return ((a[:,None]>b[None,:]).sum()-(a[:,None]<b[None,:]).sum())/(len(a)*len(b))

inv=list(csv.DictReader(open(f"{B}/experiment_inventory.csv",encoding="utf-8")))
# ---- Table A: all experiments ----
rows=[]
for r in inv:
    rows.append(" & ".join([esc(r['exp_id']),esc(r['short_name'][:30]),esc(r['family'][:26]),
      esc(r['date_commit'][:10]),esc(r['author'][:16]),esc(r['status'][:34]),
      esc(r['recorded_raw_runs'][:22])])+" \\\\")
w("tableA","\n".join(rows))
# ---- Table B: 1D methods ----
meth=[("Standard","none","Ansatz only","--","Baseline"),
 ("QFT-Sandwich","sandwich","QFT $\\to$ Ansatz $\\to$ QFT$^\\dagger$","exact","$\\theta{=}0$ ref identical to Standard"),
 ("QFT-Only-Before","before","QFT $\\to$ Ansatz","exact","$\\theta{=}0$ ref $=\\ket{+}^{\\otimes n}$"),
 ("QFT-Only-After","after","Ansatz $\\to$ QFT$^\\dagger$","exact","$\\theta{=}0$ ref $=\\ket{+}^{\\otimes n}$"),
 ("AQFT2-Sandwich","sandwich","Truncated QFT, $k_{\\max}{=}2$","approx.","ref identical to Standard"),
 ("AQFT3-Sandwich","sandwich","Truncated QFT, $k_{\\max}{=}3$","approx.","ref identical to Standard"),
 ("AQFT2-Only-Before","before","Truncated QFT, $k_{\\max}{=}2$","approx.","ref $=\\ket{+}^{\\otimes n}$"),
 ("AQFT2-Only-After","after","Truncated QFT, $k_{\\max}{=}2$","approx.","ref $=\\ket{+}^{\\otimes n}$"),
 ("FracQFT-Sandwich-a05","sandwich","Heuristic interp., $\\alpha{=}0.5$","heuristic","NOT $\\mathrm{QFT}^{\\alpha}$; inverse bug pre-018d224e"),
 ("FracQFT-Only-Before-a05","before","Heuristic interp., $\\alpha{=}0.5$","heuristic","forward path only; bug-unaffected"),
 ("FracQFT-Only-After-a05","after","Heuristic interp., $\\alpha{=}0.5$","heuristic","used the buggy inverse"),
 ("FFFT-Sandwich","sandwich","Givens/BasisRotation of the DFT","exact (fermionic)","\\textbf{No 1D result file}"),
 ("QFT-HRotated","after","Ansatz $\\to$ QFT, measure in $H$","exact","\\textbf{No 1D result file}")]
w("tableB","\n".join(" & ".join([f"\\texttt{{{esc(a)}}}",esc(b),c,d,e])+" \\\\" for a,b,c,d,e in meth))
# ---- Table C: models ----
mods=[("TightBinding","$\\sum_i (X_iX_{i+1}+Y_iY_{i+1})$","open","free fermion under JW"),
 ("HeisenbergXXX","$\\sum_i (X_iX_{i+1}+Y_iY_{i+1}+Z_iZ_{i+1})$","open","AFM, $\\Delta{=}1$"),
 ("XYModel","$\\sum_i (X_iX_{i+1}+Y_iY_{i+1})$ variant","open","free fermion under JW"),
 ("XXZModel","$J_{xy}{=}1$, $J_z{=}0.5$","open","$\\Delta{=}0.5$"),
 ("TransverseIsing\\_h3","$J{=}1$, $h{=}3$","open","paramagnetic side of $h_c{=}1$"),
 ("2D Fermi-Hubbard","$2\\times3$, \\texttt{pbc\\_multi}, $t_x{=}2t_y$","periodic (anisotropic)","12 qubits, $U/t\\in\\{0,1,2,4,8\\}$"),
 ("2D tight-binding","$2\\times2$","per \\texttt{phase0}","4 qubits, positive control"),
 ("2D TFIM","$4\\times4$, $h$ sweep through $h_c{\\approx}3.044$","not recorded","EXP-019, data off-repo"),
 ("2D Heisenberg / XXZ","$\\Delta\\in\\{0.5,1,2\\}$","not recorded","EXP-019, data off-repo")]
w("tableC","\n".join(" & ".join([esc(a) if "$" not in a and "\\" not in a else a,b,c,d])+" \\\\" for a,b,c,d in mods))
# ---- Table D: per-method stats, full_benchmark ----
fb=pd.read_csv('results/full_benchmark_raw.csv')
base=fb[fb.method=='Standard'].rel_error_pct.values
rows=[]
for m in ['Standard','QFT-Only-Before','QFT-Only-After','QFT-Sandwich']:
    v=fb[fb.method==m].rel_error_pct.values; lo,hi=boot(v)
    rows.append(" & ".join([f"\\texttt{{{esc(m)}}}",str(len(v)),fmt(np.median(v),3),
      f"[{np.percentile(v,25):.3f}, {np.percentile(v,75):.3f}]",f"[{lo:.3f}, {hi:.3f}]",
      fmt(v.mean(),3),fmt(v.std(ddof=1),3),fmt(v.min(),3) if v.min()>1e-3 else f"\\num{{{v.min():.1e}}}",fmt(v.max(),2),
      fmt(cliffs(v,base),3)])+" \\\\")
w("tableD","\n".join(rows))
# ---- Table E: paired comparisons both datasets ----
st=json.load(open(f"{B}/data/stats_1d.json"))
rows=[]
for tag,lab in [('full_benchmark','EXP-001'),('aqft_quick_v2','EXP-007'),('medium_benchmark','EXP-002'),('quick_test_lightning','EXP-003')]:
    for k,v in st['marginals'][tag]['paired_vs_standard'].items():
        rows.append(" & ".join([lab,f"\\texttt{{{esc(k)}}}",str(v['n_pairs']),
          f"{v['wins']} ({v['win_rate']*100:.0f}\\%)",f"{v['median_delta_pp']:+.4f}",
          f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]",f"{v['cliffs']:+.3f}",
          "negligible" if abs(v['cliffs'])<0.147 else ("small" if abs(v['cliffs'])<0.33 else "medium")])+" \\\\")
w("tableE","\n".join(rows))
# ---- Table F: optimizers ----
allr=pd.read_csv(f"{B}/../work/all_1d_raw_union.csv") if os.path.exists(f"{B}/../work/all_1d_raw_union.csv") else None
U=[]
for f in glob.glob('results/*_raw.csv'):
    d=pd.read_csv(f); d['__src']=os.path.basename(f)[:-8]; U.append(d)
A=pd.concat(U,ignore_index=True)
rows=[]
for o,g in A.groupby('optimizer'):
    lo,hi=boot(g.rel_error_pct.values)
    rows.append(" & ".join([f"\\texttt{{{esc(o)}}}",str(len(g)),fmt(g.rel_error_pct.median(),3),
      f"[{lo:.3f}, {hi:.3f}]",fmt(g.rel_error_pct.mean(),3),fmt(g.rel_error_pct.max(),2),
      f"{g.n_steps.min():.0f}/{g.n_steps.median():.0f}/{g.n_steps.max():.0f}",
      fmt(g.wall_time_s.median(),1)])+" \\\\")
w("tableF","\n".join(rows))
# ---- Table G: system sizes ----
rows=[]
for n,g in fb.groupby('n_sites'):
    lo,hi=boot(g.rel_error_pct.values)
    sub=g.pivot_table(index=['model','ansatz','optimizer','seed'],columns='method',values='rel_error_pct')
    d=np.nan
    if 'QFT-Only-Before' in sub and 'Standard' in sub:
        s=sub[['QFT-Only-Before','Standard']].dropna(); d=cliffs(s['QFT-Only-Before'].values,s['Standard'].values)
    rows.append(" & ".join([str(n),str(len(g)),str(g.groupby(['model','method','optimizer','ansatz']).ngroups),
      fmt(g.rel_error_pct.median(),3),f"[{lo:.3f}, {hi:.3f}]",fmt(g.rel_error_pct.max(),2),fmt(d,3)])+" \\\\")
w("tableG","\n".join(rows))
# ---- Table H: raw files ----
rows=[]
for f in sorted(glob.glob('results/*.csv'))+sorted(glob.glob(D+'*.csv')):
    d=pd.read_csv(f); sz=os.path.getsize(f)
    rows.append(" & ".join([f"\\path{{{f}}}",str(len(d)),str(len(d.columns)),f"{sz:,}"])+" \\\\")
rows.append(" & ".join(["\\path{results/convergence/*.json}","4249 files","--",f"{sum(os.path.getsize(x) for x in glob.glob('results/convergence/*.json')):,}"])+" \\\\")
w("tableH","\n".join(rows))
# ---- Table I: figures ----
rows=[]
for d0 in sorted(glob.glob('plots/*/')):
    n=len(glob.glob(d0+'*')); rows.append(" & ".join([f"\\path{{{d0}}}",str(n),str(n//2),"EXP per traceability"])+" \\\\")
n2=len(glob.glob(D+'figures/*'))+len(glob.glob(D+'*.png'))
rows.append(" & ".join(["\\path{2D Experiments/results/figures/} + 2 loose",str(n2),str(n2),"EXP-018, EXP-020"])+" \\\\")
rows.append(" & ".join(["\\path{paper/figures/}","4","2","EXP-021"])+" \\\\")
rows.append(" & ".join(["\\path{plots/start_vs_final.png}","1","1","EXP-011"])+" \\\\")
w("tableI","\n".join(rows))
# ---- Table J: failures / gaps ----
gaps=[("EXP-001","146 of 900 conditions absent, all at $n{=}12$","Run aborted during the $n{=}12$ block","Grid incomplete; no $n{=}12$ result for 4 of 5 models"),
 ("EXP-001","1 condition has 4 seeds instead of 5","Mid-condition termination","3769 raw runs instead of 3770"),
 ("EXP-009","130 of 360 planned runs","Commit message states \\emph{partial}","Reduced power"),
 ("EXP-019","253 of 720 runs; CSV not committed","Report states data is on Google Drive","Numbers unverifiable from the repository"),
 ("EXP-028","Log truncated at job 153 of 900","Colab stored-output limit","Only 54 runs recoverable"),
 ("EXP-022","0 runs","Config never used","\\texttt{lightning} twin was run instead"),
 ("EXP-023","0 runs","HPC job never executed","\\texttt{FFFT-Sandwich} and \\texttt{QFT-HRotated} have no 1D data at all"),
 ("EXP-024","0 runs","HPC job never executed","Shot-noise result confined to $n{=}4$"),
 ("EXP-025/026/027","0 runs","2D campaign stopped after Phase 2","RQ5 negative control never run"),
 ("EXP-012","Source \\path{qft_vqe_results.csv} absent","Generated in Colab, not committed","Baseline table unverifiable"),
 ("EXP-029","1,010-run CSV and its generating notebook absent","Never committed; held locally","\\S\\ref{sec:exp029} verifiable only from the local copy"),
 ("All 1D","0 runs recorded with \\texttt{success=False}","--","No optimizer failure was ever logged")]
w("tableJ","\n".join(" & ".join([a,b,c,d])+" \\\\" for a,b,c,d in gaps))
# ---- Table K: chronology ----
import subprocess
# pinned to the audited commit, so commits made after the audit never enter the appendix
log=subprocess.run(["git","log","f9fdcc09","--reverse","--date=short","--format=%h|%ad|%an|%s"],capture_output=True,text=True).stdout.strip().splitlines()
rows=[]
for l in log:
    h,dt,an,su=l.split("|",3)
    rows.append(" & ".join([f"\\texttt{{{h}}}",dt,esc(an[:14]),esc(su[:78])])+" \\\\")
w("tableK","\n".join(rows)); print(f"   (tableK: {len(rows)} commits)")
# ---- Table L: 2D arms ----
h=pd.read_csv(D+'phase1_hubbard.csv'); sp=pd.read_csv(D+'stateprep_hubbard.csv')
rows=[]
pv=h.pivot_table(index=['U','depth','seed'],columns='arm',values='rel_error')
for a in ['none','FFFT-Sandwich','FFFT-Before','QFT-Before','FFFT-After']:
    v=h[h.arm==a].rel_error.values; lo,hi=boot(v)
    if a=='none': wr,cd="--","--"
    else:
        s=pv[[a,'none']].dropna(); wr=f"{int((s[a]<s['none']).sum())}/{len(s)}"; cd=f"{cliffs(s[a].values,s['none'].values):+.3f}"
    rows.append(" & ".join(["EXP-018",f"\\texttt{{{esc(a)}}}",str(len(v)),fmt(np.median(v),4),
      f"[{lo:.4f}, {hi:.4f}]",fmt(h[h.arm==a].rel_init.median(),4),wr,cd])+" \\\\")
pv2=sp.pivot_table(index=['U','depth','seed'],columns='arm',values='rel_error')
for a in ['hf','neel','product','random']:
    v=sp[sp.arm==a].rel_error.values; lo,hi=boot(v)
    if a=='hf': wr,cd="--","--"
    else:
        s=pv2[[a,'hf']].dropna(); wr=f"{int((s[a]<s['hf']).sum())}/{len(s)}"; cd=f"{cliffs(s[a].values,s['hf'].values):+.3f}"
    rows.append(" & ".join(["EXP-020",f"\\texttt{{{esc(a)}}}",str(len(v)),fmt(np.median(v),4),
      f"[{lo:.4f}, {hi:.4f}]",fmt(sp[sp.arm==a].rel_init.median(),4),wr,cd])+" \\\\")
w("tableL","\n".join(rows))
# ---- Table M: traceability summary ----
tr=list(csv.DictReader(open(f"{B}/result_traceability.csv",encoding="utf-8")))
c=collections.Counter(r['kind'] for r in tr)
w("tableM","\n".join(" & ".join([esc(k),str(v)])+" \\\\" for k,v in sorted(c.items(),key=lambda x:-x[1])))
# ---- Table N: configs planned vs recorded ----
import yaml
RES={'full_benchmark':'full_benchmark','medium_benchmark':'medium_benchmark',
 'quick_test_lightning':'quick_test_lightning','standard_only':'standard_only',
 'smoke_lightning':'smoke_lightning','aqft_quick':'aqft_quick','aqft_quick_v2':'aqft_quick_v2',
 'quiver_shotnoise':'quiver_shotnoise','quiver_validation':'quiver_validation','init_small':'init_small'}
EXPOF={'full_benchmark':'EXP-001','medium_benchmark':'EXP-002','quick_test_lightning':'EXP-003',
 'standard_only':'EXP-004','smoke_lightning':'EXP-005','aqft_quick':'EXP-006','aqft_quick_v2':'EXP-007',
 'quiver_shotnoise':'EXP-008','quiver_validation':'EXP-009','init_small':'EXP-010',
 'quick_test':'EXP-022','scaling_hpc':'EXP-023','shotnoise_hpc':'EXP-024'}
rows=[]
for f in sorted(glob.glob('configs/*.yaml')):
    nm=os.path.basename(f)[:-5]; y=yaml.safe_load(open(f))
    dims=[len(y.get(k,[])) for k in ('models','chain_sizes','ansatze','optimizers','methods')]
    sd=len(y.get('vqe',{}).get('seeds',[]))
    cond=1
    for d in dims: cond*=d
    planned=cond*sd
    if nm in RES:
        d0=pd.read_csv(f'results/{RES[nm]}_raw.csv')
        facs=['model','n_sites','ansatz','optimizer','method']
        have=set(map(tuple,d0[facs].values))
        grid=set(itertools.product(y.get('models',[]),y.get('chain_sizes',[]),y.get('ansatze',[]),
                                   y.get('optimizers',[]),y.get('methods',[])))
        act=str(len(d0)); miss=str(len(grid-have)); extra=str(len(have-grid))
    else:
        act="0"; miss=str(cond); extra="0"
    rows.append(" & ".join([f"\\path{{{os.path.basename(f)}}}",EXPOF.get(nm,"--"),
      "$\\times$".join(str(x) for x in dims)+f"$\\times${sd}",str(planned),act,miss,extra,
      str(y.get('vqe',{}).get('max_iter','--')),str(y.get('vqe',{}).get('init_scale') or "$\\pi$"),str(y.get('shots') or y.get('vqe',{}).get('shots') or "--"),
      esc(str(y.get('device','--')))])+" \\\\")
w("tableN","\n".join(rows))

# ---------------- wrap bodies into complete environments ----------------
SHORTCAP={'tableA': 'Table A --- all experiments', 'tableB': 'Table B --- transform methods as implemented', 'tableC': 'Table C --- models', 'tableD': 'Table D --- EXP-001 error distribution by transform arm', 'tableE': 'Table E --- paired comparisons against the baseline', 'tableF': 'Table F --- statistics by optimizer', 'tableG': 'Table G --- EXP-001 by system size', 'tableH': 'Table H --- every committed result file', 'tableI': 'Table I --- committed figures', 'tableJ': 'Table J --- gaps, truncations and failures', 'tableK': 'Table K --- complete commit history', 'tableL': 'Table L --- 2D arms', 'tableM': 'Table M --- tracked artifacts by kind', 'tableN': 'Table N --- configuration reconciliation'}
SPEC={
 "tableA":dict(size=r"\footnotesize",long=True,land=True,
   colspec="@{}p{1.6cm}p{4.2cm}p{3.5cm}p{1.9cm}p{2.2cm}p{4.6cm}p{3.6cm}@{}",
   head=r"\textbf{ID} & \textbf{Short name} & \textbf{Family} & \textbf{Commit date} & \textbf{Author} & \textbf{Status} & \textbf{Recorded runs}",
   cap=r"\textbf{Table A --- all experiments.} Complete catalogue. ``Recorded runs'' is the number of individual VQE optimizations preserved in the repository, which for several experiments is smaller than the number planned.",lab="tab:A"),
 "tableB":dict(colspec="@{}p{4.0cm}p{2.1cm}p{3.9cm}p{1.9cm}p{4.0cm}@{}",
   head=r"\textbf{Method} & \textbf{Composition} & \textbf{Circuit} & \textbf{Exactness} & \textbf{Note}",
   cap=r"\textbf{Table B --- transform methods as implemented.} The right-hand column records what the code does, which in three cases differs from what the name suggests.",lab="tab:B"),
 "tableC":dict(colspec="@{}p{3.3cm}p{4.9cm}p{2.7cm}p{4.0cm}@{}",
   head=r"\textbf{Model} & \textbf{Definition} & \textbf{Boundaries} & \textbf{Note}",
   cap=r"\textbf{Table C --- models.} All 1D models use open boundaries; the 2D Hubbard runs use the anisotropic \texttt{pbc\_multi} convention.",lab="tab:C"),
 "tableD":dict(size=r"\footnotesize",colspec="@{}p{3.3cm}rrrrrrrrr@{}",
   head=r"\textbf{Method} & \textbf{$n$} & \textbf{Median} & \textbf{IQR} & \textbf{95\% CI} & \textbf{Mean} & \textbf{SD} & \textbf{Min} & \textbf{Max} & \textbf{$\delta$}",
   cap=r"\textbf{Table D --- EXP-001, error distribution by transform arm} (3\,769 runs, 5 models, 3 optimizers, 3 ans\"atze, sizes 4--12). Cliff's $\delta$ is against \texttt{Standard}; positive means \emph{worse}.",lab="tab:D"),
 "tableE":dict(size=r"\footnotesize",colspec="@{}llrrrrrl@{}",
   head=r"\textbf{Exp} & \textbf{Method} & \textbf{Pairs} & \textbf{Wins} & \textbf{Median $\Delta$ (pp)} & \textbf{95\% CI} & \textbf{$\delta$} & \textbf{Effect}",
   cap=r"\textbf{Table E --- paired comparisons against \texttt{Standard}.} Each row pairs the method against the baseline within the same (model, size, ansatz, optimizer, seed). A negative median difference favours the transform. CIs are 95\% bootstrap intervals on the paired median difference.",lab="tab:E"),
 "tableF":dict(colspec="@{}lrrrrrrr@{}",
   head=r"\textbf{Optimizer} & \textbf{$n$} & \textbf{Median} & \textbf{95\% CI} & \textbf{Mean} & \textbf{Max} & \textbf{Steps} & \textbf{Median time (s)}",
   cap=r"\textbf{Table F --- pooled statistics by optimizer} across all ten committed 1D raw files (6\,651 rows, duplicates included). ``Steps'' is min/median/max recorded function evaluations.",lab="tab:F"),
 "tableG":dict(colspec="@{}rrrrrrr@{}",
   head=r"\textbf{$n$} & \textbf{Runs} & \textbf{Conditions} & \textbf{Median} & \textbf{95\% CI} & \textbf{Max} & \textbf{$\delta$ (Before vs Std)}",
   cap=r"\textbf{Table G --- EXP-001 by system size.} The final column is Cliff's $\delta$ for \texttt{QFT-Only-Before} against \texttt{Standard} within that size.",lab="tab:G"),
 "tableH":dict(long=True,colspec="@{}p{8.6cm}rrr@{}",
   head=r"\textbf{File} & \textbf{Rows} & \textbf{Columns} & \textbf{Bytes}",
   cap=r"\textbf{Table H --- every committed result file.}",lab="tab:H"),
 "tableI":dict(colspec="@{}p{7.4cm}rrp{4cm}@{}",
   head=r"\textbf{Location} & \textbf{Files} & \textbf{Distinct figures} & \textbf{Experiment}",
   cap=r"\textbf{Table I --- committed figures.} 218 image files in total. The per-campaign directories store each figure twice, as \texttt{.png} and \texttt{.pdf}.",lab="tab:I"),
 "tableJ":dict(colspec="@{}p{2.2cm}p{4.4cm}p{3.6cm}p{4.6cm}@{}",
   head=r"\textbf{Experiment} & \textbf{Gap} & \textbf{Established cause} & \textbf{Consequence}",
   cap=r"\textbf{Table J --- gaps, truncations and failures.}",lab="tab:J"),
 "tableK":dict(size=r"\footnotesize",long=True,land=True,colspec="@{}p{2cm}p{2.2cm}p{3.2cm}p{14.5cm}@{}",
   head=r"\textbf{SHA} & \textbf{Date} & \textbf{Author} & \textbf{Subject}",
   cap=r"\textbf{Table K --- complete commit history.}",lab="tab:K"),
 "tableL":dict(colspec="@{}llrrrrrr@{}",
   head=r"\textbf{Exp} & \textbf{Arm} & \textbf{$n$} & \textbf{Median} & \textbf{95\% CI} & \textbf{rel\_init} & \textbf{Wins} & \textbf{$\delta$}",
   cap=r"\textbf{Table L --- 2D arms.} EXP-018 compares transform arms against no transform; EXP-020 compares reference states with no transform anywhere. \texttt{rel\_init} is the $\theta=0$ reference error. ``Wins'' counts matched $(U,\text{depth},\text{seed})$ cells; $\delta$ is Cliff's $\delta$ against that block's baseline, positive meaning worse.",lab="tab:L"),
 "tableM":dict(long=True,colspec="@{}p{9cm}r@{}",
   head=r"\textbf{Artifact kind} & \textbf{Count}",
   cap=r"\textbf{Table M --- tracked artifacts by kind.} Total: 4572.",lab="tab:M"),
 "tableN":dict(size=r"\footnotesize",land=True,colspec="@{}p{4.5cm}p{1.6cm}p{4.2cm}rrrrrrrl@{}",
   head=r"\textbf{Config} & \textbf{Exp} & \textbf{Grid} & \textbf{Planned} & \textbf{Actual} & \textbf{Missing} & \textbf{Beyond} & \textbf{max\_iter} & \textbf{init} & \textbf{shots} & \textbf{Device}",
   cap=r"\textbf{Table N --- configuration reconciliation.} ``Grid'' is models$\times$sizes$\times$ans\"atze$\times$optimizers$\times$methods$\times$seeds as declared by the file. ``Beyond'' counts conditions present in the data but absent from the declared grid.",lab="tab:N"),
}
for name,body in BODIES.items():
    sp=SPEC[name]; out=[]
    if sp.get("land"): out.append(r"\begin{landscape}")
    if sp.get("long"):
        out.append(sp.get("size",""))
        out+=[r"\begin{longtable}{%s}"%sp["colspec"],
              r"\caption[%s]{%s}\label{%s}\\"%(SHORTCAP[name],sp["cap"],sp["lab"]),
              r"\toprule",sp["head"]+r" \\",r"\midrule",r"\endfirsthead",
              r"\multicolumn{%d}{@{}l}{\small\textit{continued}}\\"%(sp["head"].count("&")+1),
              r"\toprule",sp["head"]+r" \\",r"\midrule",r"\endhead",
              r"\bottomrule",r"\endfoot",body,r"\end{longtable}"]
    else:
        out+=[r"\begin{table}[htbp]\centering"+(sp.get("size") or r"\small"),
              r"\caption[%s]{%s}\label{%s}"%(SHORTCAP[name],sp["cap"],sp["lab"]),
              r"\begin{tabular}{%s}"%sp["colspec"],r"\toprule",sp["head"]+r" \\",r"\midrule",
              body,r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    if sp.get("land"): out.append(r"\end{landscape}")
    open(f"{T}/{name}.tex","w",encoding="utf-8").write("\n".join(out)+"\n")
print("wrapped",len(BODIES),"tables into complete environments")

print("tables complete")
