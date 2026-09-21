import pandas as pd, numpy as np, os
os.chdir("/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE")
ini=pd.read_csv('results/init_small_raw.csv')
aq=pd.read_csv('results/aqft_quick_v2_raw.csv')
sub=aq[aq.method.isin(['Standard','QFT-Only-Before','QFT-Only-After'])]
k=['model','n_sites','ansatz','optimizer','method','seed']
m=ini.merge(sub,on=k,suffixes=('_s01','_pi'))
print("paired rows:",len(m), " (init_small",len(ini),", matched pi subset",len(sub),")")
m['d']=m.rel_error_pct_s01-m.rel_error_pct_pi
print(m.groupby('method').agg(n=('d','size'),med_s01=('rel_error_pct_s01','median'),
   med_pi=('rel_error_pct_pi','median'),med_delta=('d','median'),
   frac_s01_better=('d',lambda x:(x<0).mean()),max_abs=('d',lambda x: x.abs().max())).round(4).to_string())
print("\nfraction of pairs identical to 1e-9:", float(np.isclose(m.rel_error_pct_s01,m.rel_error_pct_pi,rtol=1e-9,atol=1e-12).mean()))
print("\nby model:"); print(m.groupby(['model','method'])['d'].median().round(4).to_string())
