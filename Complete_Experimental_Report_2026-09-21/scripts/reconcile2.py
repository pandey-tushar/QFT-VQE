import pandas as pd, numpy as np, json, glob, os, collections
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
P=print
raws=['full_benchmark','medium_benchmark','quick_test_lightning','standard_only','aqft_quick',
      'aqft_quick_v2','init_small','quiver_shotnoise','quiver_validation','smoke_lightning']
D={}; 
for r in raws:
    d=pd.read_csv(f'results/{r}_raw.csv'); d['__src']=r; D[r]=d
allr=pd.concat(D.values(),ignore_index=True)
P("="*70); P("UNION OF ALL 1D RAW RUNS")
P(f"  total rows across 10 raw files: {len(allr)}")
P(f"  distinct run_key: {allr.run_key.nunique()}")
dup=allr.run_key.value_counts(); dup=dup[dup>1]
P(f"  run_keys appearing in >1 file: {len(dup)}  (total duplicated rows {int(dup.sum())})")
cross=collections.Counter()
for k,g in allr[allr.run_key.isin(dup.index)].groupby('run_key'):
    cross[tuple(sorted(g.__src.unique()))]+=1
P("  duplicate-source combinations:")
for k,v in sorted(cross.items(),key=lambda x:-x[1]): P(f"     {k}: {v}")
# do duplicates agree?
P("  numerical agreement of duplicated run_keys (rel_error_pct):")
agree=0;disagree=0;difs=[]
for k,g in allr[allr.run_key.isin(dup.index)].groupby('run_key'):
    v=g.rel_error_pct.values
    if np.allclose(v,v[0],rtol=1e-9,atol=1e-12): agree+=1
    else: disagree+=1; difs.append(float(np.ptp(v)))
P(f"     identical: {agree}   DIFFERENT: {disagree}")
if difs: P(f"     spread of differing: med={np.median(difs):.4g} max={max(difs):.4g}")
P(f"  overall unique physical runs (1D) = {allr.run_key.nunique()}")
P(f"  wall_time total (sum over all rows, hours) = {allr.wall_time_s.sum()/3600:.2f}")
P(f"  wall_time by source (h): { {k: round(v/3600,2) for k,v in allr.groupby('__src').wall_time_s.sum().items()} }")
P(f"  pennylane_version values: {sorted(allr.pennylane_version.astype(str).unique())}")
P(f"  success False rows: {int((~allr.success.astype(bool)).sum())}")
P(f"  n_steps: min={allr.n_steps.min()} med={allr.n_steps.median()} max={allr.n_steps.max()}")
P(f"  n_steps by optimizer:\n{allr.groupby('optimizer').n_steps.agg(['min','median','max','count']).to_string()}")
allr.to_csv('/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/work/all_1d_raw_union.csv',index=False)

P("="*70); P("START-ERROR DATASET (reference-vs-basis)")
se=pd.read_csv('results/start_error_1d.csv')
P(f"  rows {len(se)}  datasets: {se.dataset.value_counts().to_dict()}")
P("  rel_start (initial-state error %) by method, median:")
t=se.groupby('method').agg(n=('rel_start','size'),rel_start_med=('rel_start','median'),
    rel_final_med=('rel_final','median'),rel_ref_med=('rel_ref','median'))
P(t.round(4).to_string())
P("\n  rel_start by (model, method) median  [is the START state better?]")
pv=se.pivot_table(index='model',columns='method',values='rel_start',aggfunc='median')
P(pv.round(3).to_string())
P("\n  rel_final by (model, method) median")
pv2=se.pivot_table(index='model',columns='method',values='rel_final',aggfunc='median')
P(pv2.round(3).to_string())
P("\n  Spearman rho(rel_start, rel_final) overall and per model:")
from scipy.stats import spearmanr
r,p=spearmanr(se.rel_start,se.rel_final); P(f"     ALL: rho={r:.4f} p={p:.3g} n={len(se)}")
for m,g in se.groupby('model'):
    r,p=spearmanr(g.rel_start,g.rel_final); P(f"     {m}: rho={r:.4f} p={p:.3g} n={len(g)}")
P("\n  DO ALL '-Only-Before' METHODS COINCIDE AT START?  (rel_start by method, std within condition)")
key=['model','n_sites','ansatz','optimizer','seed']
bef=se[se.method.isin(['QFT-Only-Before','AQFT2-Only-Before','FracQFT-Only-Before-a05'])]
g=bef.groupby(key)['rel_start'].agg(['nunique','std','count'])
P(f"     conditions with >=2 before-methods: {int((g['count']>1).sum())}; max std of rel_start = {g['std'].max():.3g}")
