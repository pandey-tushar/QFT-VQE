import pandas as pd, numpy as np, json, glob, os, re, itertools, collections
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"
os.chdir(R)
P=lambda *a: print(*a)

# ---------- 1. full_benchmark completeness ----------
d=pd.read_csv('results/full_benchmark.csv')
P("="*70); P("FULL BENCHMARK COMPLETENESS")
facs=['model','method','optimizer','ansatz','n_sites']
lv={f:sorted(d[f].unique(),key=str) for f in facs}
for f in facs: P(f"  {f}: {lv[f]}")
full=set(itertools.product(*[lv[f] for f in facs]))
have=set(map(tuple,d[facs].values))
P(f"  full grid = {len(full)} conditions ; present = {len(have)} ; MISSING = {len(full)-len(have)}")
miss=sorted(full-have,key=str)
mc=collections.Counter()
for m in miss: mc[(m[3],m[4])]+=1
P("  missing broken down by (ansatz, n_sites):")
for k,v in sorted(mc.items(),key=str): P(f"     {k}: {v}")
mc2=collections.Counter((m[0],) for m in miss); P(f"  by model: {dict(mc2)}")
P(f"  n_seeds distribution: {d['n_seeds'].value_counts().to_dict()}")
short=d[d.n_seeds<5]
P(f"  conditions with <5 seeds: {len(short)}")
if len(short): P(short[facs+['n_seeds']].to_string(index=False))
json.dump([list(map(str,m)) for m in miss],open('/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/work/fb_missing.json','w'),indent=0)

# ---------- 2. aqft_quick v1 vs v2 (FracQFT inverse bug) ----------
P("="*70); P("AQFT_QUICK v1 vs v2  (FracQFT inverse-bug rerun)")
a=pd.read_csv('results/aqft_quick_raw.csv'); b=pd.read_csv('results/aqft_quick_v2_raw.csv')
k=['model','method','optimizer','ansatz','n_sites','seed']
m=a.merge(b,on=k,suffixes=('_v1','_v2'))
P(f"  matched rows: {len(m)} of {len(a)}/{len(b)}")
m['same']=np.isclose(m.rel_error_pct_v1,m.rel_error_pct_v2,rtol=1e-9,atol=1e-12)
g=m.groupby('method')['same'].agg(['sum','count'])
g['changed']=g['count']-g['sum']
P(g.to_string())
ch=m[~m.same]
P(f"  TOTAL rows changed between v1 and v2: {len(ch)}")
if len(ch):
    P("  per-method median |v1-v2| rel_error_pct:")
    ch2=ch.assign(dif=(ch.rel_error_pct_v2-ch.rel_error_pct_v1).abs())
    P(ch2.groupby('method')['dif'].agg(['count','median','max']).to_string())

# ---------- 3. convergence JSON census ----------
P("="*70); P("CONVERGENCE JSON CENSUS")
fs=sorted(glob.glob('results/convergence/*.json'))
P(f"  files: {len(fs)}")
rows=[]
pat=re.compile(r'^(?P<model>[^_]+(?:_[^_]+)*?)__(?P<nq>\d+)q__(?P<ansatz>.+?)__(?P<opt>[A-Za-z_]+)__(?P<method>.+?)__seed(?P<seed>\d+)(?P<extra>.*)$')
bad=0
for f in fs:
    stem=os.path.basename(f)[:-5]
    mm=pat.match(stem)
    if not mm: bad+=1; rows.append({'file':f,'parsed':False}); continue
    g=mm.groupdict(); g['file']=f; g['parsed']=True; rows.append(g)
cv=pd.DataFrame(rows)
P(f"  unparsed filenames: {bad}")
ok=cv[cv.parsed]
for c in ['model','nq','ansatz','opt','method','extra']:
    u=sorted(ok[c].astype(str).unique())
    P(f"  {c} ({len(u)}): {u if len(u)<=20 else u[:20]}")
P(f"  seeds: {sorted(ok['seed'].astype(int).unique())}")
# lengths
L=[]
for f in fs[:0]: pass
import random
samp=random.Random(0).sample(fs,min(400,len(fs)))
for f in samp:
    try:
        j=json.load(open(f)); L.append(len(j) if isinstance(j,list) else len(j.get('convergence',[])))
    except Exception: pass
P(f"  convergence-trace length over {len(L)} sampled files: min={min(L)} med={int(np.median(L))} max={max(L)}")
ok.to_csv('/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/work/convergence_index.csv',index=False)

# ---------- 4. start_error_1d vs raw union ----------
P("="*70); P("start_error_1d.csv RECONCILIATION")
se=pd.read_csv('results/start_error_1d.csv')
P(f"  cols: {list(se.columns)}")
raws=['full_benchmark','medium_benchmark','quick_test_lightning','standard_only','aqft_quick','aqft_quick_v2','init_small','quiver_shotnoise','quiver_validation','smoke_lightning']
tot=0
for r in raws:
    n=len(pd.read_csv(f'results/{r}_raw.csv')); tot+=n
P(f"  sum of all *_raw.csv rows = {tot} ; start_error_1d rows = {len(se)} ; convergence json = {len(fs)}")
