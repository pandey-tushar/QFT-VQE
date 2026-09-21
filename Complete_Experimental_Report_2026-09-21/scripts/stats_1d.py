import pandas as pd, numpy as np, json, os, itertools
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
rng=np.random.default_rng(12345)
def boot(x,n=5000):
    x=np.asarray(x,float)
    if len(x)<2: return (float('nan'),float('nan'))
    b=rng.choice(x,(n,len(x)),replace=True)
    m=np.median(b,axis=1); return float(np.percentile(m,2.5)),float(np.percentile(m,97.5))
def cliffs(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)==0 or len(b)==0: return float('nan')
    gt=sum((a[:,None]>b[None,:]).sum(axis=1)); lt=sum((a[:,None]<b[None,:]).sum(axis=1))
    return float((gt-lt)/(len(a)*len(b)))
OUT={}
def desc(x):
    x=np.asarray(pd.to_numeric(x,errors='coerce'),float); x=x[~np.isnan(x)]
    if len(x)==0: return None
    lo,hi=boot(x)
    return dict(n=int(len(x)),median=float(np.median(x)),q1=float(np.percentile(x,25)),
        q3=float(np.percentile(x,75)),iqr=float(np.percentile(x,75)-np.percentile(x,25)),
        mean=float(x.mean()),std=float(x.std(ddof=1)) if len(x)>1 else None,
        min=float(x.min()),max=float(x.max()),ci_lo=lo,ci_hi=hi)

FILES={'full_benchmark':'results/full_benchmark_raw.csv','medium_benchmark':'results/medium_benchmark_raw.csv',
 'quick_test_lightning':'results/quick_test_lightning_raw.csv','standard_only':'results/standard_only_raw.csv',
 'aqft_quick':'results/aqft_quick_raw.csv','aqft_quick_v2':'results/aqft_quick_v2_raw.csv',
 'init_small':'results/init_small_raw.csv','quiver_shotnoise':'results/quiver_shotnoise_raw.csv',
 'quiver_validation':'results/quiver_validation_raw.csv','smoke_lightning':'results/smoke_lightning_raw.csv'}
for k,f in FILES.items():
    d=pd.read_csv(f); OUT.setdefault('datasets',{})[k]={'n_runs':int(len(d)),'overall':desc(d.rel_error_pct),
      'wall_time_h':float(d.wall_time_s.sum()/3600)}

# --- Table B/C/D/E/F: marginals on the two main datasets ---
def marg(d,tag):
    o={}
    for fac in ['method','optimizer','ansatz','model','n_sites']:
        if fac not in d: continue
        o[fac]={str(k):desc(g.rel_error_pct) for k,g in d.groupby(fac)}
    base=d[d.method=='Standard'].rel_error_pct.values
    o['cliffs_vs_standard_overall']={str(k):cliffs(g.rel_error_pct.values,base) for k,g in d.groupby('method')}
    # paired: per (model,opt,ansatz,size,seed) method vs Standard
    key=['model','n_sites','ansatz','optimizer','seed']
    p=d.pivot_table(index=key,columns='method',values='rel_error_pct')
    pr={}
    if 'Standard' in p:
        for m in p.columns:
            if m=='Standard': continue
            s=p[[m,'Standard']].dropna()
            if len(s)<3: continue
            dlt=s[m]-s['Standard']
            wins=int((s[m]<s['Standard']).sum())
            pr[m]=dict(n_pairs=int(len(s)),wins=wins,win_rate=float(wins/len(s)),
                median_delta_pp=float(np.median(dlt)),ci=list(boot(dlt.values)),
                cliffs=cliffs(s[m].values,s['Standard'].values))
    o['paired_vs_standard']=pr
    OUT.setdefault('marginals',{})[tag]=o

fb=pd.read_csv(FILES['full_benchmark']); marg(fb,'full_benchmark')
aq=pd.read_csv(FILES['aqft_quick_v2']); marg(aq,'aqft_quick_v2')
md=pd.read_csv(FILES['medium_benchmark']); marg(md,'medium_benchmark')
ql=pd.read_csv(FILES['quick_test_lightning']); marg(ql,'quick_test_lightning')

# --- per (model x method) and (optimizer x method) cells on full_benchmark ---
def cells(d,idx,tag):
    o={}
    for (a,b),g in d.groupby([idx,'method']):
        o.setdefault(str(a),{})[str(b)]=desc(g.rel_error_pct)
    OUT.setdefault('cells',{})[tag]=o
for idx in ['model','optimizer','ansatz','n_sites']:
    cells(fb,idx,f'full_benchmark__{idx}_x_method')
cells(aq,'model','aqft_quick_v2__model_x_method')

# --- shot noise study (the QUIVER headline) ---
sn=pd.read_csv(FILES['quiver_shotnoise'])
OUT['shotnoise']={'by_optimizer':{str(k):desc(g.rel_error_pct) for k,g in sn.groupby('optimizer')},
  'by_opt_method':{f"{a}|{b}":desc(g.rel_error_pct) for (a,b),g in sn.groupby(['optimizer','method'])},
  'by_opt_model':{f"{a}|{b}":desc(g.rel_error_pct) for (a,b),g in sn.groupby(['optimizer','model'])}}
qv=pd.read_csv(FILES['quiver_validation'])
OUT['quiver_noiseless']={'by_optimizer':{str(k):desc(g.rel_error_pct) for k,g in qv.groupby('optimizer')},
  'by_opt_method':{f"{a}|{b}":desc(g.rel_error_pct) for (a,b),g in qv.groupby(['optimizer','method'])},
  'cells':{f"{r.model}|{r.n_sites}|{r.method}|{r.optimizer}":None for r in qv.itertuples()}}
# quiver validation paired vs L_BFGS_B
p=qv.pivot_table(index=['model','n_sites','method','seed'],columns='optimizer',values='rel_error_pct').dropna()
if len(p): OUT['quiver_noiseless']['paired_QUIVER_vs_LBFGSB']=dict(n=int(len(p)),
   wins=int((p['QUIVER']<p['L_BFGS_B']).sum()),median_delta=float(np.median(p['QUIVER']-p['L_BFGS_B'])),
   cliffs=cliffs(p['QUIVER'].values,p['L_BFGS_B'].values))

# --- init_scale study ---
ini=pd.read_csv(FILES['init_small']); 
sub=aq[aq.method.isin(['Standard','QFT-Only-Before','QFT-Only-After'])&aq.n_sites.isin([4,6])]
OUT['init_scale']={'init0.1':{str(k):desc(g.rel_error_pct) for k,g in ini.groupby('method')},
  'default_pi_matched':{str(k):desc(g.rel_error_pct) for k,g in sub.groupby('method')}}
k=['model','n_sites','ansatz','optimizer','method','seed']
mg=ini.merge(sub,on=k,suffixes=('_s01','_pi'))
mg['d']=mg.rel_error_pct_s01-mg.rel_error_pct_pi
OUT['init_scale']['paired_n']=int(len(mg))
OUT['init_scale']['paired']={str(m):dict(n=int(len(g)),median_s01=float(g.rel_error_pct_s01.median()),
  median_pi=float(g.rel_error_pct_pi.median()),median_delta=float(g.d.median()),
  frac_s01_better=float((g.d<0).mean()),max_abs_delta=float(g.d.abs().max()),
  cliffs=cliffs(g.rel_error_pct_s01.values,g.rel_error_pct_pi.values)) for m,g in mg.groupby('method')}
json.dump(OUT,open('/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/work/stats_1d.json','w'),indent=1,default=str)
print("WROTE stats_1d.json")
print("\n--- full_benchmark paired vs Standard ---")
for m,v in OUT['marginals']['full_benchmark']['paired_vs_standard'].items():
    print(f"  {m:24s} n={v['n_pairs']:4d} wins={v['wins']:4d} ({v['win_rate']:.1%}) medΔ={v['median_delta_pp']:+.4f}pp CI[{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] δ={v['cliffs']:+.3f}")
print("\n--- aqft_quick_v2 paired vs Standard ---")
for m,v in OUT['marginals']['aqft_quick_v2']['paired_vs_standard'].items():
    print(f"  {m:24s} n={v['n_pairs']:4d} wins={v['wins']:4d} ({v['win_rate']:.1%}) medΔ={v['median_delta_pp']:+.4f}pp CI[{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] δ={v['cliffs']:+.3f}")
print("\n--- shot noise by optimizer ---")
for k,v in OUT['shotnoise']['by_optimizer'].items(): print(f"  {k:9s} n={v['n']:3d} med={v['median']:7.3f} IQR={v['iqr']:7.3f} CI[{v['ci_lo']:.2f},{v['ci_hi']:.2f}] max={v['max']:.1f}")
print("\n--- QUIVER noiseless validation ---")
for k,v in OUT['quiver_noiseless']['by_optimizer'].items(): print(f"  {k:9s} n={v['n']:3d} med={v['median']:7.4f} IQR={v['iqr']:7.4f}")
print(f"  paired: {OUT['quiver_noiseless'].get('paired_QUIVER_vs_LBFGSB')}")
print("\n--- init_scale ---"); print(json.dumps(OUT['init_scale'].get('paired'),indent=1))
