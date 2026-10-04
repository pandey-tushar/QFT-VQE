import pandas as pd,glob,os,json,csv,subprocess,re
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
B="Complete_Experimental_Report_2026-09-21"
tex=open(f"{B}/tex/main.tex").read()
def claim(label,stated,actual,fmt="{}"):
    ok = (abs(stated-actual)<1e-9) if isinstance(stated,float) else stated==actual
    print(f"  [{'OK ' if ok else 'MISMATCH'}] {label:52s} report={stated}  data={actual}")
    return ok
bad=0
# counts
rows=sum(len(pd.read_csv(f)) for f in glob.glob('results/*_raw.csv'))
bad+= not claim("1D raw rows",6651,rows)
keys=set()
for f in glob.glob('results/*_raw.csv'): keys|=set(pd.read_csv(f).run_key)
bad+= not claim("distinct run keys",4249,len(keys))
bad+= not claim("convergence JSONs",4249,len(glob.glob('results/convergence/*.json')))
bad+= not claim("overwritten traces",2402,rows-len(keys))
bad+= not claim("committed images",218,len([f for f in glob.glob('plots/**/*',recursive=True) if os.path.isfile(f) and f.endswith(('.png','.pdf'))])+len(glob.glob('2D Experiments/results/figures/*'))+len(glob.glob('2D Experiments/results/*.png'))+len(glob.glob('paper/figures/*')))
# the report audits the repository AS OF commit f9fdcc09: count the files in that commit's tree,
# so folders added afterwards (this report, the measurement-basis analysis) never affect the check
tracked=subprocess.run(["git","ls-tree","-r","--name-only","f9fdcc09"],capture_output=True,text=True).stdout.splitlines()
bad+= not claim("tracked files at audited commit f9fdcc09",4572,len(tracked))
bad+= not claim("commits up to f9fdcc09",87,int(subprocess.run(["git","rev-list","--count","f9fdcc09"],capture_output=True,text=True).stdout.strip()))
inv=list(csv.DictReader(open(f"{B}/experiment_inventory.csv")))
bad+= not claim("experiments in inventory",29,len(inv))
bad+= not claim("planned-not-run experiments",6,sum(1 for r in inv if r['status'].startswith('PLANNED')))
bad+= not claim("families",14,len({r['family'] for r in inv}))
bad+= not claim("fields per experiment",45,len(inv[0]))
tr=list(csv.DictReader(open(f"{B}/result_traceability.csv")))
bad+= not claim("traceability rows",4572,len(tr))
bad+= not claim("unattributed artifacts",0,sum(1 for r in tr if r['exp_id']=='UNMAPPED'))
# 2D runs
n2=len(pd.read_csv('2D Experiments/results/phase1_hubbard.csv'))+len(pd.read_csv('2D Experiments/results/stateprep_hubbard.csv'))+24+2
bad+= not claim("2D runs",701,n2)
# wall time
wt=sum(pd.read_csv(f).wall_time_s.sum() for f in glob.glob('results/*_raw.csv'))/3600
bad+= not claim("wall-clock hours (0.01)",320.84,round(wt,2))
# EXP-001 stats
fb=pd.read_csv('results/full_benchmark_raw.csv')
bad+= not claim("EXP-001 raw runs",3769,len(fb))
bad+= not claim("EXP-001 conditions",754,fb.groupby(['model','method','optimizer','ansatz','n_sites']).ngroups)
p=fb.pivot_table(index=['model','n_sites','ansatz','optimizer','seed'],columns='method',values='rel_error_pct')
s=p[['QFT-Only-Before','Standard']].dropna()
bad+= not claim("Before pairs",945,len(s))
bad+= not claim("Before wins",501,int((s['QFT-Only-Before']<s['Standard']).sum()))
# failures
fails=sum(int((~pd.read_csv(f).success.astype(bool)).sum()) for f in glob.glob('results/*_raw.csv'))
bad+= not claim("failed runs",0,fails)
# start_error
se=pd.read_csv('results/start_error_1d.csv'); bad+= not claim("start_error rows",4099,len(se))
# planned not run
import yaml
tot=0
for c in ['quick_test','scaling_hpc','shotnoise_hpc']:
    y=yaml.safe_load(open(f'configs/{c}.yaml')); n=1
    for k in ('models','chain_sizes','ansatze','optimizers','methods'): n*=len(y.get(k,[]))
    tot+=n*len(y.get('vqe',{}).get('seeds',[]))
bad+= not claim("planned-not-run 1D runs",3800,tot)
# EXP-028
rl=pd.read_csv(f"{B}/data/EXP-028_recovered_runlog.csv")
bad+= not claim("EXP-028 recovered runs",54,len(rl))
bad+= not claim("EXP-028 max job index",153,int(rl.job_index.max()))
bad+= not claim("EXP-028 exact energies",25,len(pd.read_csv(f"{B}/data/EXP-028_recovered_exact_energies.csv")))

# ---- EXP-029 (2026-10-04): only checkable where the uncommitted CSV exists locally
import os, hashlib
QCSV=os.path.expanduser("~/Downloads/qft_vqe_results_quiver.csv")
e29=[r for r in inv if r['exp_id']=='EXP-029'][0]; e13=[r for r in inv if r['exp_id']=='EXP-013'][0]
bad+= not claim("EXP-029 runs recorded in inventory","1010",e29['recorded_raw_runs'])
bad+= not claim("EXP-013 now points at EXP-029",'EXP-029',e13['depends_on'])
if os.path.exists(QCSV):
    q=pd.read_csv(QCSV)
    bad+= not claim("quiver CSV identity (sha256 prefix)","a1ab67525b0eb4a2",hashlib.sha256(open(QCSV,'rb').read()).hexdigest()[:16])
    bad+= not claim("quiver CSV rows",1010,len(q))
    bad+= not claim("quiver CSV failures",0,int((~q.success.astype(bool)).sum()))
    J=json.load(open(f"{B}/data/exp029.json"))
    bad+= not claim("EXP-029 paired wins (pct, 1dp)",61.2,round(100*J['paired']['win'],1))
    bad+= not claim("EXP-029 Cliff's delta",-0.125,round(J['paired']['cliffs'],3))
    bad+= not claim("EXP-029 Wilcoxon p",0.045,round(J['paired']['p'],3))
else:
    print("  [SKIP] quiver CSV not found locally -- EXP-029 numbers cannot be re-checked")

print(f"\n{'ALL CONSISTENT' if bad==0 else str(bad)+' MISMATCHES'}")
