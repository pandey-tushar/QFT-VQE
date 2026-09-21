import pandas as pd, numpy as np, os
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
OUT="Complete_Experimental_Report_2026-09-21"
rec=pd.read_csv(f"{OUT}/data/EXP-028_recovered_exact_energies.csv")
fb=pd.read_csv('results/full_benchmark_raw.csv')
committed=fb.groupby(['model','n_sites']).exact_energy.agg(['nunique','first']).reset_index()
m=rec.merge(committed,left_on=['model','n_sites'],right_on=['model','n_sites'],how='left')
m['abs_diff']=(m.exact_energy-m['first']).abs()
print("Cross-validation: independent Colab notebook (EXP-028) vs committed package (EXP-001)")
print(m[['model','n_sites','exact_energy','first','abs_diff','nunique']].to_string(index=False))
ok=m.dropna(subset=['first'])
print(f"\nmatched pairs: {len(ok)} / {len(m)}")
print(f"max |difference|: {ok.abs_diff.max():.3e}")
print(f"all agree to 1e-5: {bool((ok.abs_diff<1e-5).all())}")
uniq=bool((committed.loc[:,"nunique"]==1).all())
print("exact_energy unique per (model,size) in committed data:",uniq)
# also check internal consistency across ALL committed raw files
import glob
allx=[]
for f in glob.glob('results/*_raw.csv'):
    d=pd.read_csv(f); d['__f']=f; allx.append(d[['model','n_sites','exact_energy','__f']])
A=pd.concat(allx)
g=A.groupby(['model','n_sites']).exact_energy.agg(['nunique','min','max'])
g['spread']=g['max']-g['min']
print("\nInternal consistency of exact_energy across ALL committed raw CSVs:")
print(g.to_string())
print(f"max spread across files: {g.spread.max():.3e}")
