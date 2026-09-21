# -*- coding: utf-8 -*-
"""Recovers the run log embedded in QFT_Helps_VQE_Example_2.ipynb into a CSV (EXP-028)."""
import json,re,csv,os
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"
OUT=os.path.join(R,"Complete_Experimental_Report_2026-09-21")
j=json.load(open(os.path.join(R,'QFT_Helps_VQE_Example_2.ipynb')))
txt=[]
for c in j['cells']:
    for o in c.get('outputs',[]):
        t=o.get('text') or o.get('data',{}).get('text/plain')
        if t: txt.append(''.join(t) if isinstance(t,list) else t)
blob="\n".join(txt)
pat=re.compile(r'\[(\d+)/(\d+)\]\s+(?:✓\s+)?(\S+)\s+\|\s+(\S+)\s+(\S+)\s+(\d+)-site\s+\|\s+err=\s*([\d.]+)%\s+\|\s+([\d.]+)s\s+\|\s+\[(\w+)\]')
rows=[]
for m in pat.finditer(blob):
    rows.append(dict(job_index=int(m.group(1)),job_total=int(m.group(2)),method=m.group(3),
        model=m.group(4),optimizer=m.group(5),n_sites=int(m.group(6)),
        rel_error_pct=float(m.group(7)),wall_time_s=float(m.group(8)),status=m.group(9)))
# exact energies
ex=re.compile(r'(\w+)\s*\|\s*(\d+)-site \| Exact E = (-?[\d.]+)')
exact=[dict(model=a,n_sites=int(b),exact_energy=float(c)) for a,b,c in ex.findall(blob)]
os.makedirs(os.path.join(OUT,"data"),exist_ok=True)
with open(os.path.join(OUT,"data","EXP-028_recovered_runlog.csv"),"w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
with open(os.path.join(OUT,"data","EXP-028_recovered_exact_energies.csv"),"w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=["model","n_sites","exact_energy"]); w.writeheader(); [w.writerow(r) for r in exact]
print(f"recovered runs: {len(rows)} of {rows[0]['job_total'] if rows else '?'} planned")
print(f"recovered exact energies: {len(exact)}")
import collections, statistics
print("models:",sorted({r['model'] for r in rows}))
print("methods:",sorted({r['method'] for r in rows}))
print("optimizers:",sorted({r['optimizer'] for r in rows}))
print("sizes:",sorted({r['n_sites'] for r in rows}))
print("status:",dict(collections.Counter(r['status'] for r in rows)))
print(f"highest job index reached: {max(r['job_index'] for r in rows)}")
print(f"wall time recovered: {sum(r['wall_time_s'] for r in rows)/3600:.2f} h")
print("\nmedian rel_error_pct by method:")
by=collections.defaultdict(list)
for r in rows: by[r['method']].append(r['rel_error_pct'])
for k,v in sorted(by.items()): print(f"   {k:20s} n={len(v):3d} median={statistics.median(v):7.3f} mean={statistics.mean(v):7.3f} min={min(v):6.2f} max={max(v):7.2f}")
print("\nmedian rel_error_pct by optimizer:")
by=collections.defaultdict(list)
for r in rows: by[r['optimizer']].append(r['rel_error_pct'])
for k,v in sorted(by.items()): print(f"   {k:10s} n={len(v):3d} median={statistics.median(v):7.3f}")
print("\npaired vs Standard within (model,optimizer,n_sites,job block of 4):")
blocks=collections.defaultdict(dict)
for r in rows: blocks[(r['model'],r['optimizer'],r['n_sites'],(r['job_index']-1)//4)][r['method']]=r['rel_error_pct']
res=collections.defaultdict(lambda:[0,0,[]])
for k,d in blocks.items():
    if 'Standard' not in d: continue
    for m,v in d.items():
        if m=='Standard': continue
        res[m][0]+=1; res[m][1]+= (v<d['Standard']); res[m][2].append(v-d['Standard'])
for m,(n,w,ds) in sorted(res.items()):
    print(f"   {m:20s} n={n:3d} wins={w:3d} ({w/n:.0%}) median delta={statistics.median(ds):+.3f} pp")
print("\nexact energies recovered:")
for e in exact: print(f"   {e['model']:22s} {e['n_sites']:2d}-site  E={e['exact_energy']}")
