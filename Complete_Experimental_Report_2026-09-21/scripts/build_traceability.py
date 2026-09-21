# -*- coding: utf-8 -*-
"""result_traceability.csv: every committed artifact -> experiment -> config -> code -> commit."""
import csv,os,json,hashlib
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"
OUT=os.path.join(R,"Complete_Experimental_Report_2026-09-21")
prov={}
for line in open(os.path.join(OUT,"data","provenance.tsv"),encoding="utf-8"):
    p=line.rstrip("\n").split("\t")
    if len(p)>=4: prov[p[0]]=dict(added=p[1],last=p[2],n=p[3])
MAP=[  # (path-prefix or exact, exp_id, config, producing code, artifact kind)
 ("results/full_benchmark","EXP-001","configs/full_benchmark.yaml","run_experiment.py + qft_vqe/runner.py","result CSV"),
 ("plots/full_benchmark/","EXP-001","configs/full_benchmark.yaml","plot_results.py + qft_vqe/plotting.py","figure"),
 ("results/medium_benchmark","EXP-002","configs/medium_benchmark.yaml","run_experiment.py + qft_vqe/runner.py","result CSV"),
 ("plots/medium_benchmark/","EXP-002","configs/medium_benchmark.yaml","plot_results.py","figure"),
 ("results/quick_test_lightning","EXP-003","configs/quick_test_lightning.yaml","run_experiment.py","result CSV"),
 ("plots/quick_test_lightning/","EXP-003","configs/quick_test_lightning.yaml","plot_results.py","figure"),
 ("plots/test_ql_overview/","EXP-003","configs/quick_test_lightning.yaml","plot_results.py","figure"),
 ("results/standard_only","EXP-004","configs/standard_only.yaml","run_experiment.py","result CSV"),
 ("plots/standard_only/","EXP-004","configs/standard_only.yaml","plot_results.py","figure"),
 ("plots/test_overview/","EXP-004","configs/standard_only.yaml","plot_results.py","figure"),
 ("results/smoke_lightning","EXP-005","configs/smoke_lightning.yaml","run_experiment.py","result CSV"),
 ("results/aqft_quick_v2","EXP-007","configs/aqft_quick_v2.yaml","run_experiment.py","result CSV"),
 ("results/aqft_quick","EXP-006","configs/aqft_quick.yaml","run_experiment.py","result CSV"),
 ("plots/aqft_quick/","EXP-006","configs/aqft_quick.yaml","plot_results.py","figure"),
 ("results/quiver_shotnoise","EXP-008","configs/quiver_shotnoise.yaml","run_experiment.py","result CSV"),
 ("plots/quiver_shotnoise/","EXP-008","configs/quiver_shotnoise.yaml","plot_results.py","figure"),
 ("results/quiver_validation","EXP-009","configs/quiver_validation.yaml","run_experiment.py","result CSV"),
 ("results/init_small","EXP-010","configs/init_small.yaml","run_experiment.py","result CSV"),
 ("results/start_error_1d.csv","EXP-011","full_benchmark.yaml + aqft_quick_v2.yaml","scripts/start_error.py","analysis CSV"),
 ("plots/start_vs_final.png","EXP-011","-","scripts/start_error.py","figure"),
 ("results/convergence/","EXP-001..EXP-010","various","qft_vqe/runner.py","convergence trace JSON"),
 ("Oussama Benchmarking/comparison_baselines.py","EXP-012","in-notebook QUICK=True","comparison_baselines.py","code"),
 ("Oussama Benchmarking/results.md","EXP-012","in-notebook QUICK=True","comparison_baselines.py","result document"),
 ("Oussama Benchmarking/qft_vqe_selfcontained_hpc_n=10.ipynb","EXP-012","in-notebook","notebook","notebook"),
 ("Oussama Benchmarking/qft_vqe_analysis.ipynb","EXP-013","-","notebook","notebook"),
 ("Oussama Benchmarking/1D_RESULTS.md","EXP-013","-","qft_vqe_analysis.ipynb","result document"),
 ("Oussama Benchmarking/1D_QFT_VQE_report","EXP-013","-","qft_vqe_analysis.ipynb","report"),
 ("Oussama Benchmarking/README.md","EXP-012","-","-","documentation"),
 ("2D Experiments/code/verify_ffft_vs_qft.py","EXP-014","-","verify_ffft_vs_qft.py","code"),
 ("2D Experiments/results/phase0_tightbinding.csv","EXP-015","2D Experiments/configs/phase0_validation.yaml","phase0.ipynb","result CSV"),
 ("2D Experiments/2D_phase0_hubbard_report.pdf","EXP-015","-","phase0.ipynb","report"),
 ("2D Experiments/results/phase1_hubbard_2x2.csv","EXP-016","2D Experiments/configs/phase1_hubbard.yaml","phase0.ipynb","result CSV"),
 ("2D Experiments/results/phase1_hubbard_2x3_matched.csv","EXP-017","2D Experiments/configs/phase1_hubbard.yaml","phase0.ipynb","result CSV"),
 ("2D Experiments/results/phase1_2x3_rq1.png","EXP-017","-","phase0.ipynb","figure"),
 ("2D Experiments/code/phase0.ipynb","EXP-015/016/017","phase0_validation.yaml; phase1_hubbard.yaml","notebook","notebook"),
 ("2D Experiments/results/phase1_hubbard.csv","EXP-018","2D Experiments/configs/phase1_hubbard.yaml","phase1.ipynb","result CSV"),
 ("2D Experiments/results/phase1_verdict_summary.csv","EXP-018","-","phase1.ipynb","analysis CSV"),
 ("2D Experiments/results/phase1_cliffs_delta.csv","EXP-018","-","phase1.ipynb","analysis CSV"),
 ("2D Experiments/results/phase1_rq3_pairs.csv","EXP-018","-","phase1.ipynb","analysis CSV"),
 ("2D Experiments/results/phase1_rq3_spearman.csv","EXP-018","-","phase1.ipynb","analysis CSV"),
 ("2D Experiments/results/phase1_offdiag_diagnostic.csv","EXP-018","-","phase1.ipynb","analysis CSV"),
 ("2D Experiments/results/phase1_2x3_L-BFGS-B_rq1.png","EXP-018","-","phase1.ipynb","figure"),
 ("2D Experiments/results/figures/fig","EXP-018","-","phase1.ipynb","figure"),
 ("2D Experiments/results/figures/gain_","EXP-018","-","phase1.ipynb","figure"),
 ("2D Experiments/2D_phase1_hubbard_report.pdf","EXP-018","-","phase1.ipynb","report"),
 ("2D Experiments/code/phase1.ipynb","EXP-018","2D Experiments/configs/phase1_hubbard.yaml","notebook","notebook"),
 ("2D Experiments/code/phase2.ipynb","EXP-019","2D Experiments/configs/phase2_spin.yaml","notebook","notebook (0 stored outputs)"),
 ("2D Experiments/2D_phase2_spin_report_PRELIMINARY.pdf","EXP-019","2D Experiments/configs/phase2_spin.yaml","phase2.ipynb","report (ONLY surviving record of EXP-019)"),
 ("2D Experiments/results/stateprep","EXP-020","2D Experiments/STATEPREP_SPEC.md","2D Experiments/code/stateprep.py","result CSV"),
 ("2D Experiments/results/figures/stateprep_rel_error.png","EXP-020","-","stateprep.py","figure"),
 ("2D Experiments/code/stateprep.py","EXP-020","STATEPREP_SPEC.md","stateprep.py","code"),
 ("2D Experiments/STATEPREP_SPEC.md","EXP-020","-","-","specification"),
 ("paper/","EXP-021","-","paper/make_figures.py","paper artifact"),
 ("configs/quick_test.yaml","EXP-022","-","-","config (unused)"),
 ("configs/scaling_hpc.yaml","EXP-023","-","-","config (unused)"),
 ("scripts/run_scaling.slurm","EXP-023","configs/scaling_hpc.yaml","-","job script (unused)"),
 ("configs/shotnoise_hpc.yaml","EXP-024","-","-","config (unused)"),
 ("scripts/run_shotnoise.slurm","EXP-024","configs/shotnoise_hpc.yaml","-","job script (unused)"),
 ("2D Experiments/configs/phase3_kitaev.yaml","EXP-025","-","-","config (unused)"),
 ("2D Experiments/configs/phase4_disorder.yaml","EXP-026","-","-","config (unused)"),
 ("2D Experiments/configs/phase5_scaling.yaml","EXP-027","-","-","config (unused)"),
 ("configs/full_benchmark.yaml","EXP-001","-","-","config"),
 ("configs/medium_benchmark.yaml","EXP-002","-","-","config"),
 ("configs/quick_test_lightning.yaml","EXP-003","-","-","config"),
 ("configs/standard_only.yaml","EXP-004","-","-","config"),
 ("configs/smoke_lightning.yaml","EXP-005","-","-","config"),
 ("configs/aqft_quick.yaml","EXP-006","-","-","config"),
 ("configs/aqft_quick_v2.yaml","EXP-007","-","-","config"),
 ("configs/quiver_shotnoise.yaml","EXP-008","-","-","config"),
 ("configs/quiver_validation.yaml","EXP-009","-","-","config"),
 ("configs/init_small.yaml","EXP-010","-","-","config"),
 ("QFT_Helps_VQE_Example_2.ipynb","EXP-028","in-notebook constants","self-contained notebook","notebook (result-bearing; no CSV)"),
 ("HYPOTHESIS.md","PROJECT","-","-","pre-registration document"),
 ("FINDINGS.md","PROJECT","-","-","findings document"),
 ("PERFORMANCE.md","PROJECT","-","-","performance notes"),
 ("REFERENCE.md","PROJECT","-","-","API reference"),
 ("HPC.md","PROJECT","-","-","HPC instructions"),
 ("IDEAS.md","PROJECT","-","-","ideas backlog"),
 ("README.md","PROJECT","-","-","repository README"),
 ("LICENSE","PROJECT","-","-","licence"),
 ("requirements.txt","PROJECT","-","-","environment specification"),
 ("2D_Experiments","PROJECT","-","-","stray 1-byte file (single newline); no content"),
 (".gitignore","PROJECT","-","-","vcs metadata"),
 ("plots/.gitkeep","PROJECT","-","-","vcs placeholder"),
 ("results/.gitkeep","PROJECT","-","-","vcs placeholder"),
 ("2D Experiments/results/.gitkeep","PROJECT","-","-","vcs placeholder"),
 ("qft_vqe/","ENGINE","-","-","engine module"),
 ("run_experiment.py","ENGINE","-","-","engine entry point"),
 ("plot_results.py","ENGINE","-","-","plotting entry point"),
 ("scripts/start_error.py","EXP-011","-","-","analysis script"),
 ("2D Experiments/configs/phase0_validation.yaml","EXP-015","-","-","config"),
 ("2D Experiments/configs/phase1_hubbard.yaml","EXP-016/017/018","-","-","config"),
 ("2D Experiments/configs/phase2_spin.yaml","EXP-019","-","-","config"),
 ("2D Experiments/README.md","EXP-014..019","-","-","documentation"),
 ("2D Experiments/RESULTS.md","EXP-014..020","-","-","documentation"),
 ("2D Experiments/MODELS.md","F7-F10","-","-","documentation"),
 ("2D Experiments/PLAN.md","F7-F12","-","-","documentation"),
]
def lookup(path):
    best=None
    for pre,e,c,code,kind in MAP:
        if path==pre or path.startswith(pre):
            if best is None or len(pre)>len(best[0]): best=(pre,e,c,code,kind)
    return best[1:] if best else ("UNMAPPED","-","-","unclassified")
rows=[];unmapped=[]
import subprocess
os.chdir(R)
files=subprocess.run(["git","ls-files"],capture_output=True,text=True).stdout.splitlines()
for f in files:
    e,c,code,kind=lookup(f)
    if e=="UNMAPPED": unmapped.append(f)
    p=prov.get(f,{})
    fp=os.path.join(R,f); size=os.path.getsize(fp) if os.path.exists(fp) else ""
    sha=""
    if os.path.exists(fp) and size and size<60_000_000 and not f.startswith("results/convergence/"):
        sha=hashlib.sha256(open(fp,'rb').read()).hexdigest()[:16]
    rows.append(dict(artifact=f,kind=kind,exp_id=e,config=c,producing_code=code,
        bytes=size,sha256_16=sha,commit_added=p.get("added",""),commit_last=p.get("last",""),n_commits=p.get("n","")))
with open(os.path.join(OUT,"result_traceability.csv"),"w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh,fieldnames=["artifact","kind","exp_id","config","producing_code","bytes","sha256_16","commit_added","commit_last","n_commits"])
    w.writeheader(); [w.writerow(r) for r in rows]
print(f"tracked artifacts: {len(rows)}")
print(f"unmapped: {len(unmapped)}")
for u in unmapped[:30]: print("   UNMAPPED:",u)
import collections
print("\nby kind:")
for k,v in sorted(collections.Counter(r['kind'] for r in rows).items(),key=lambda x:-x[1]): print(f"   {k}: {v}")
print("\nby exp_id (top):")
for k,v in sorted(collections.Counter(r['exp_id'] for r in rows).items(),key=lambda x:-x[1])[:15]: print(f"   {k}: {v}")
