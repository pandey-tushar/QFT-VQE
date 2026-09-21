import pandas as pd, numpy as np, os
from scipy.stats import spearmanr
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
P=print
se=pd.read_csv('results/start_error_1d.csv')
key=['dataset','model','n_sites','ansatz','optimizer','seed','reps']
P("="*72); P("STRUCTURAL IDENTITY CHECKS ON THE theta=0 REFERENCE (rel_ref)")
piv=se.pivot_table(index=key,columns='method',values='rel_ref')
def cmp(a,b):
    if a not in piv or b not in piv: return f"  {a} vs {b}: not both present"
    s=piv[[a,b]].dropna()
    if not len(s): return f"  {a} vs {b}: no overlapping rows"
    d=(s[a]-s[b]).abs()
    return f"  {a:24s} vs {b:24s}: n={len(s):4d}  max|diff|={d.max():.3e}  IDENTICAL={bool(d.max()<1e-9)}"
for a,b in [('QFT-Sandwich','Standard'),('AQFT2-Sandwich','Standard'),('AQFT3-Sandwich','Standard'),
            ('QFT-Only-Before','QFT-Only-After'),('AQFT2-Only-Before','AQFT2-Only-After'),
            ('QFT-Only-Before','AQFT2-Only-Before'),('FracQFT-Sandwich-a05','Standard'),
            ('FracQFT-Only-Before-a05','FracQFT-Only-After-a05')]:
    P(cmp(a,b))
P("\n  distinct theta=0 reference states => number of unique rel_ref values per condition:")
P(f"    {piv.apply(lambda r: len(set(np.round(r.dropna(),12))),axis=1).value_counts().to_dict()}")

P("="*72); P("rel_ref BY METHOD, WITHIN DATASET (medians)")
for ds,g in se.groupby('dataset'):
    P(f"\n  -- {ds} (n={len(g)}) --")
    t=g.groupby('method').agg(n=('rel_ref','size'),ref_med=('rel_ref','median'),
        final_med=('rel_final','median'),final_iqr=('rel_final',lambda x:x.quantile(.75)-x.quantile(.25)))
    P(t.round(5).to_string())

P("="*72); P("SPEARMAN rel_ref vs rel_final  (the reference-quality hypothesis)")
for (ds,opt),g in se.groupby(['dataset','optimizer']):
    rr=spearmanr(g.rel_ref,g.rel_final); rs=spearmanr(g.rel_start,g.rel_final)
    P(f"  {ds:16s} {opt:9s} n={len(g):5d}  ref: rho={rr.statistic:+.3f} p={rr.pvalue:.2e}   randinit: rho={rs.statistic:+.3f} p={rs.pvalue:.2e}")
rr=spearmanr(se.rel_ref,se.rel_final); P(f"  {'ALL':16s} {'':9s} n={len(se):5d}  ref: rho={rr.statistic:+.3f} p={rr.pvalue:.2e}")
P("\n  per model (all optimizers), rel_ref vs rel_final:")
for m,g in se.groupby('model'):
    rr=spearmanr(g.rel_ref,g.rel_final); P(f"    {m:20s} n={len(g):5d} rho={rr.statistic:+.3f} p={rr.pvalue:.2e}")

P("="*72); P("WITHIN-SETTING: does best theta=0 reference predict best final?")
cell=['dataset','model','n_sites','ansatz','optimizer']
for (ds,opt),g in se.groupby(['dataset','optimizer']):
    hits=tot=0; k=0
    for _,c in g.groupby(cell):
        m=c.groupby('method')[['rel_ref','rel_final']].median()
        if m.rel_ref.nunique()<2: continue
        w=set(m.index[np.isclose(m.rel_ref,m.rel_ref.min())])
        hits+= m.rel_final.idxmin() in w; tot+=1; k=len(m)
    if tot: P(f"  {ds:16s} {opt:9s} {hits}/{tot} = {hits/tot:.0%}   (chance ~1/{k} = {1/k:.0%})")

P("="*72); P("DUPLICATE DISAGREEMENT: explained by max_iter/reps?")
raws=['full_benchmark','medium_benchmark','quick_test_lightning','standard_only','aqft_quick',
      'aqft_quick_v2','init_small','quiver_shotnoise','quiver_validation','smoke_lightning']
D=[]
for r in raws:
    d=pd.read_csv(f'results/{r}_raw.csv'); d['__src']=r; D.append(d)
A=pd.concat(D,ignore_index=True)
dup=A.run_key.value_counts(); dup=dup[dup>1]
sub=A[A.run_key.isin(dup.index)]
g=sub.groupby('run_key').agg(nmi=('max_iter','nunique'),nrep=('reps','nunique'),
    nerr=('rel_error_pct',lambda x: int(not np.allclose(x,x.iloc[0],rtol=1e-9,atol=1e-12))))
P(f"  duplicated keys: {len(g)}")
P(f"  differ numerically: {int(g.nerr.sum())}")
P(f"  of those, also differ in max_iter: {int(g[g.nerr==1].nmi.gt(1).sum())} ; differ in reps: {int(g[g.nerr==1].nrep.gt(1).sum())}")
P(f"  differ numerically BUT identical max_iter AND reps: {int(((g.nerr==1)&(g.nmi==1)&(g.nrep==1)).sum())}")
same=g[(g.nerr==1)&(g.nmi==1)&(g.nrep==1)].index
if len(same):
    ss=sub[sub.run_key.isin(same)]
    P(f"    their source combos: {ss.groupby('run_key').__src.apply(lambda x: tuple(sorted(x))).value_counts().to_dict()}")
    sp=ss.groupby('run_key').rel_error_pct.agg(lambda x: float(np.ptp(x)))
    P(f"    spread: med={sp.median():.4g} max={sp.max():.4g}")
