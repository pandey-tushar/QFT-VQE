import pandas as pd, numpy as np, json, os
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
D="2D Experiments/results/"; P=print
rng=np.random.default_rng(7)
def boot(x,n=5000):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    if len(x)<2: return (float('nan'),)*2
    b=rng.choice(x,(n,len(x)),replace=True); m=np.median(b,axis=1)
    return float(np.percentile(m,2.5)),float(np.percentile(m,97.5))
def cliffs(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if not len(a) or not len(b): return float('nan')
    return float(((a[:,None]>b[None,:]).sum()-(a[:,None]<b[None,:]).sum())/(len(a)*len(b)))
OUT={}
P("="*74); P("PHASE 0 — 2D tight-binding validation (positive control)")
p0=pd.read_csv(D+'phase0_tightbinding.csv'); P(p0.to_string(index=False))
OUT['phase0']=p0.to_dict('records')

P("\n"+"="*74); P("PHASE 1 — Fermi-Hubbard 2x3, 12 qubits")
h=pd.read_csv(D+'phase1_hubbard.csv')
P(f"cols: {list(h.columns)}")
P(f"rows={len(h)}  arms={sorted(h.arm.unique())}  U={sorted(h.U.unique())}  depth={sorted(h.depth.unique())} seeds={sorted(h.seed.unique())}")
P(f"grid check: {len(h.arm.unique())}x{len(h.U.unique())}x{len(h.depth.unique())}x{len(h.seed.unique())} = {len(h.arm.unique())*len(h.U.unique())*len(h.depth.unique())*len(h.seed.unique())}")
P("\nmedian rel_error by arm x U (depth pooled):")
P(h.pivot_table(index='arm',columns='U',values='rel_error',aggfunc='median').round(5).to_string())
P("\nmedian rel_error by arm x depth (U pooled):")
P(h.pivot_table(index='arm',columns='depth',values='rel_error',aggfunc='median').round(5).to_string())
P("\nmedian rel_init (theta=0 reference) by arm x U:")
if 'rel_init' in h: P(h.pivot_table(index='arm',columns='U',values='rel_init',aggfunc='median').round(5).to_string())
P("\nPaired vs 'none' baseline, per (U,depth,seed):")
pv=h.pivot_table(index=['U','depth','seed'],columns='arm',values='rel_error')
res={}
for a in pv.columns:
    if a=='none': continue
    s=pv[[a,'none']].dropna()
    d=s[a]-s['none']
    res[a]=dict(n=int(len(s)),wins=int((s[a]<s['none']).sum()),win_rate=float((s[a]<s['none']).mean()),
        median_delta=float(np.median(d)),ci=list(boot(d.values)),cliffs=cliffs(s[a].values,s['none'].values),
        median_arm=float(s[a].median()),median_none=float(s['none'].median()))
    P(f"  {a:15s} n={res[a]['n']:3d} wins={res[a]['wins']:3d} ({res[a]['win_rate']:.0%}) medΔ={res[a]['median_delta']:+.5f} CI[{res[a]['ci'][0]:+.5f},{res[a]['ci'][1]:+.5f}] δ={res[a]['cliffs']:+.3f}")
OUT['phase1']={'n':len(h),'paired_vs_none':res,
  'by_arm':{str(k):dict(n=int(len(g)),median=float(g.rel_error.median()),
     iqr=float(g.rel_error.quantile(.75)-g.rel_error.quantile(.25)),ci=list(boot(g.rel_error.values)),
     min=float(g.rel_error.min()),max=float(g.rel_error.max())) for k,g in h.groupby('arm')},
  'by_arm_U':{f"{a}|{u}":float(g.rel_error.median()) for (a,u),g in h.groupby(['arm','U'])},
  'by_arm_depth':{f"{a}|{d}":float(g.rel_error.median()) for (a,d),g in h.groupby(['arm','depth'])}}
P("\nby arm overall:")
for k,v in OUT['phase1']['by_arm'].items(): P(f"  {k:15s} n={v['n']:3d} med={v['median']:.5f} IQR={v['iqr']:.5f} CI[{v['ci'][0]:.5f},{v['ci'][1]:.5f}]")

for f in ['phase1_hubbard_2x2','phase1_hubbard_2x3_matched','phase1_offdiag_diagnostic',
          'phase1_rq3_pairs','phase1_rq3_spearman','phase1_verdict_summary','stateprep_summary']:
    P("\n"+"="*74); P(f"{f}.csv")
    d=pd.read_csv(D+f+'.csv'); P(f"cols: {list(d.columns)}"); P(d.to_string(index=False))
    OUT[f]=d.to_dict('records')

P("\n"+"="*74); P("STATE-PREP EXPERIMENT (Hubbard 2x3, references)")
sp=pd.read_csv(D+'stateprep_hubbard.csv')
P(f"cols: {list(sp.columns)}"); P(f"rows={len(sp)} arms={sorted(sp.arm.unique())}")
P("\nmedian rel_error by arm x U:"); P(sp.pivot_table(index='arm',columns='U',values='rel_error',aggfunc='median').round(5).to_string())
P("\nmedian rel_error by arm x depth:"); P(sp.pivot_table(index='arm',columns='depth',values='rel_error',aggfunc='median').round(5).to_string())
if 'rel_init' in sp:
    P("\nmedian rel_init by arm x U:"); P(sp.pivot_table(index='arm',columns='U',values='rel_init',aggfunc='median').round(5).to_string())
pv=sp.pivot_table(index=['U','depth','seed'],columns='arm',values='rel_error')
base='hf' if 'hf' in pv.columns else pv.columns[0]
sres={}
for a in pv.columns:
    if a==base: continue
    s=pv[[a,base]].dropna(); d=s[a]-s[base]
    sres[a]=dict(n=int(len(s)),wins=int((s[a]<s[base]).sum()),win_rate=float((s[a]<s[base]).mean()),
      median_delta=float(np.median(d)),ci=list(boot(d.values)),cliffs=cliffs(s[a].values,s[base].values))
    P(f"  {a:10s} vs {base}: n={sres[a]['n']:3d} wins={sres[a]['wins']:3d} ({sres[a]['win_rate']:.0%}) medΔ={sres[a]['median_delta']:+.5f} CI[{sres[a]['ci'][0]:+.5f},{sres[a]['ci'][1]:+.5f}] δ={sres[a]['cliffs']:+.3f}")
OUT['stateprep']={'baseline':base,'paired':sres,
  'by_arm':{str(k):dict(n=int(len(g)),median=float(g.rel_error.median()),
    iqr=float(g.rel_error.quantile(.75)-g.rel_error.quantile(.25)),ci=list(boot(g.rel_error.values))) for k,g in sp.groupby('arm')}}
if 'rel_init' in sp:
    OUT['stateprep']['rel_init_by_arm']={str(k):float(g.rel_init.median()) for k,g in sp.groupby('arm')}
    from scipy.stats import spearmanr
    r=spearmanr(sp.rel_init,sp.rel_error); OUT['stateprep']['spearman_init_vs_final']=[float(r.statistic),float(r.pvalue)]
    P(f"\n  Spearman(rel_init, rel_error) = {r.statistic:+.4f}, p={r.pvalue:.3g}, n={len(sp)}")
    P(f"  median rel_init by arm: {OUT['stateprep']['rel_init_by_arm']}")
json.dump(OUT,open('/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/work/stats_2d.json','w'),indent=1,default=str)
P("\nWROTE stats_2d.json")
