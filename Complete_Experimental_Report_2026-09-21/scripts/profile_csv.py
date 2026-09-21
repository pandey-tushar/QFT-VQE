import pandas as pd, numpy as np, json, os, glob, sys
R=os.path.dirname(os.path.abspath(__file__))+"/../QFTVQE"
os.chdir(R)
out={}
files=sorted(glob.glob('results/*.csv'))+sorted(glob.glob('2D Experiments/results/*.csv'))
for f in files:
    try: d=pd.read_csv(f)
    except Exception as e:
        out[f]={'error':str(e)}; continue
    info={'rows':int(len(d)),'cols':list(d.columns)}
    for c in ['model','method','optimizer','ansatz','n_sites','n_qubits','seed','reps','max_iter',
              'arm','transform','state_prep','U','depth','param_val','shots','ref','reference','init_scale']:
        if c in d.columns:
            u=d[c].dropna().unique()
            info[c]=sorted(map(str,u)) if len(u)<=25 else f"{len(u)} unique"
    if 'success' in d.columns:
        info['success_true']=int(d['success'].sum()); info['success_false']=int((~d['success'].astype(bool)).sum())
    if 'n_seeds' in d.columns:
        info['n_seeds_vals']=sorted(map(int,d['n_seeds'].dropna().unique()))
        info['total_raw_runs_implied']=int(d['n_seeds'].sum())
    for c in d.columns:
        if 'rel_error' in c or c in ('rel_errors_pct',):
            s=pd.to_numeric(d[c],errors='coerce').dropna()
            if len(s): info[f'stat_{c}']={'n':int(len(s)),'min':float(s.min()),'med':float(s.median()),
                'mean':float(s.mean()),'max':float(s.max()),'std':float(s.std()) if len(s)>1 else None}
    out[f]=info
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'csv_profile.json'),'w'),indent=1,default=str)
for f,i in out.items():
    print(f"\n### {f}  rows={i.get('rows')}")
    for k in ['model','method','optimizer','ansatz','n_sites','n_qubits','arm','transform','state_prep','U','depth','param_val','seed','shots','reps','max_iter']:
        if k in i: print(f"   {k}: {i[k]}")
    for k in i:
        if k.startswith('stat_'): s=i[k]; print(f"   {k}: n={s['n']} med={s['med']:.4g} mean={s['mean']:.4g} min={s['min']:.4g} max={s['max']:.4g}")
    if 'success_false' in i: print(f"   success: {i['success_true']} ok / {i['success_false']} FAILED")
    if 'total_raw_runs_implied' in i: print(f"   n_seeds per row: {i['n_seeds_vals']} -> implied raw runs = {i['total_raw_runs_implied']}")
