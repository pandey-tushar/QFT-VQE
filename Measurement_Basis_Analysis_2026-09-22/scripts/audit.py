# -*- coding: utf-8 -*-
"""Verify every headline number in the report against the JSON outputs."""
import json, numpy as np, os
W = "/tmp/qv/repo/Measurement_Basis_Analysis_2026-09-22/data"
ok = 0; bad = 0
def ck(label, stated, actual, tol=0):
    global ok, bad
    good = (abs(stated - actual) <= tol) if isinstance(stated, (int, float)) and not isinstance(stated, bool) else stated == actual
    print(f"  [{'OK ' if good else 'MISMATCH'}] {label:48s} report={stated}  data={actual}")
    ok += good; bad += (not good)

A = json.load(open(f"{W}/analysis_partA.json"))["bare"]
g = lambda m, n, k: next(x[k] for x in A if x["model"] == m and x["n"] == n)
ck("TightBinding settings (all n)", True, all(g("TightBinding", n, "n_qwc") == 2 for n in (4,6,8,10,12)))
ck("Heisenberg settings (all n)", True, all(g("HeisenbergXXX", n, "n_qwc") == 3 for n in (4,6,8,10,12)))
ck("TFIM settings (all n)", True, all(g("TransverseIsing_h3", n, "n_qwc") == 2 for n in (4,6,8,10,12)))
ck("min shot saving (n=4)", 2.00, round(min(g(m,4,"shot_saving") for m in
   ["TightBinding","XYModel","HeisenbergXXX","XXZModel","TransverseIsing_h3"]), 2), 0.01)
ck("max shot saving (n=12)", 9.78, round(max(g(m,12,"shot_saving") for m in
   ["TightBinding","XYModel","HeisenbergXXX","XXZModel","TransverseIsing_h3"]), 2), 0.01)
ck("max E0 error vs repo", True, max(x["E0_err"] for x in A) < 2.3e-13)

F = json.load(open(f"{W}/analysis_fsft.json"))
h = lambda m, t, k: next(x[k] for x in F if x["model"] == m and x["n"] == 6 and x["transform"] == t)
ck("TightBinding bare terms/settings n=6", (10, 2), (h("TightBinding","None","n_terms"), h("TightBinding","None","n_qwc")))
ck("TightBinding QFT terms/settings n=6", (904, 63), (h("TightBinding","QFT","n_terms"), h("TightBinding","QFT","n_qwc")))
ck("QFT settings blowup factor", 31.5, round(h("TightBinding","QFT","n_qwc")/h("TightBinding","None","n_qwc"),1), 0.1)
ck("FSFT TightBinding -> 1 setting, all-Z", (1, True), (h("TightBinding","FSFT (DST)","n_qwc"), h("TightBinding","FSFT (DST)","all_Z")))
ck("FSFT XY -> 1 setting, all-Z", (1, True), (h("XYModel","FSFT (DST)","n_qwc"), h("XYModel","FSFT (DST)","all_Z")))
ck("FSFT rotation gates on TightBinding", 0, h("TightBinding","FSFT (DST)","rotation_gates"))
ck("FSFT makes TFIM worse", True, h("TransverseIsing_h3","FSFT (DST)","offdiag") > h("TransverseIsing_h3","None","offdiag"))
Bp = json.load(open(f"{W}/analysis_partB.json"))
hb = next(x for x in Bp if x["transform"]=="Hadamard-layer" and x["n"]==6 and x["model"]=="TightBinding")
ck("Hadamard layer leaves cost unchanged", (10, 2), (hb["n_terms_rot"], hb["n_qwc_rot"]))

BC = json.load(open(f"{W}/analysis_bc.json"))
b = lambda bc, t, n, k: next(x[k] for x in BC if x["boundary"]==bc and x["transform"]==t and x["n"]==n)
ck("FSFT diagonalises OPEN at n=4,6,8", True, all(b("open","FSFT (DST)",n,"diagonalised") for n in (4,6,8)))
ck("FFFT FAILS on OPEN at n=4,6,8", True, all(not b("open","FFFT (DFT)",n,"diagonalised") for n in (4,6,8)))
ck("FFFT diagonalises PERIODIC at n=4,6,8", True, all(b("periodic","FFFT (DFT)",n,"diagonalised") for n in (4,6,8)))
ck("FFFT open offdiag range", True, 0.35 <= b("open","FFFT (DFT)",8,"offdiag") and b("open","FFFT (DFT)",4,"offdiag") <= 0.50)
CJ = json.load(open(f"{W}/crosscheck_jw.json"))
ck("spin H == JW fermion H exactly", 0.0, max(x["max_abs_difference"] for x in CJ))

C = json.load(open(f"{W}/analysis_partC.json"))
ck("Part C total runs", 240, len(C))
ck("Part C seeds", 20, len({r["seed"] for r in C}))
def med(m, s): 
    v=[r["rel_error_pct"] for r in C if r["model"]==m and r["strategy"]==s]; return round(float(np.median(v)),2)
ck("TightBinding naive/qwc/adapted medians", (45.55, 40.52, 28.99),
   (med("TightBinding","naive"), med("TightBinding","qwc"), med("TightBinding","adapted")))
ck("TFIM naive/qwc medians", (35.46, 15.25), (med("TransverseIsing_h3","naive"), med("TransverseIsing_h3","qwc")))
def wins(m, s):
    base={r["seed"]:r["rel_error_pct"] for r in C if r["model"]==m and r["strategy"]=="naive"}
    v={r["seed"]:r["rel_error_pct"] for r in C if r["model"]==m and r["strategy"]==s}
    c=sorted(set(v)&set(base)); return sum(1 for k in c if v[k]<base[k])
ck("qwc wins >= 15/20 on every model", True,
   all(wins(m,"qwc") >= 15 for m in ["TightBinding","XYModel","HeisenbergXXX","XXZModel","TransverseIsing_h3"]))

CJ = json.load(open(f"{W}/commutation.json"))
CT = json.load(open(f"{W}/commutation_transforms.json"))
cj = lambda m, n, k: CJ[m][str(n)][k]
ct = lambda m, t, k: next(x[k] for x in CT if x["model"] == m and x["transform"] == t)
ck("commute+anticommute == all pairs (no 3rd case)", True,
   all(cj(m,8,"n_commuting")+cj(m,8,"n_anticommuting") == cj(m,8,"n_pairs") for m in
       ["TightBinding","XYModel","HeisenbergXXX","XXZModel","TransverseIsing_h3"]))
ck("TFIM has zero commute-but-not-QWC pairs", 0, cj("TransverseIsing_h3",8,"n_commuting_not_qwc"))
ck("Heisenberg commute-but-not-QWC at n=8", 21, cj("HeisenbergXXX",8,"n_commuting_not_qwc"))
ck("bare commuting fraction is structured (>0.8 at n=8)", True,
   all(cj(m,8,"frac_commuting") > 0.8 for m in ["TightBinding","HeisenbergXXX","TransverseIsing_h3"]))
ck("interior/edge conflict ratio == 4 (TightBinding n=8)", 4.0,
   max(cj("TightBinding",8,"per_qubit_conflicts"))/min(cj("TightBinding",8,"per_qubit_conflicts")))
ck("Hadamard layer preserves commutation structure", True,
   all(abs(ct(m,"Hadamard-layer","frac_commuting") - ct(m,"None","frac_commuting")) < 1e-12
       for m in ["TightBinding","HeisenbergXXX","TransverseIsing_h3"]))
ck("every Fourier transform lands at the random 50% baseline", True,
   all(0.48 <= ct(m,t,"frac_commuting") <= 0.52
       for m in ["TightBinding","HeisenbergXXX","TransverseIsing_h3"]
       for t in ["QFT","AQFT2","AQFT3","FracQFT-a05"]))
ck("FSFT gives TightBinding 100% commuting, 1 setting", (1.0, 1),
   (ct("TightBinding","FSFT (DST)","frac_commuting"), ct("TightBinding","FSFT (DST)","settings_qwc")))


ck("sine helps ONLY TightBinding and XY (2 of 5)", ["TightBinding","XYModel"],
   sorted([m for m in ["TightBinding","XYModel","HeisenbergXXX","XXZModel","TransverseIsing_h3"]
    if next(x["n_qwc"] for x in F if x["model"]==m and x["n"]==6 and x["transform"]=="FSFT (DST)")
     < next(x["n_qwc"] for x in F if x["model"]==m and x["n"]==6 and x["transform"]=="None")],
    key=["TightBinding","XYModel"].index if False else None))
for _m, _f in [("HeisenbergXXX", 13), ("XXZModel", 13), ("TransverseIsing_h3", 73)]:
    _b = next(x["n_qwc"] for x in F if x["model"]==_m and x["n"]==6 and x["transform"]=="None")
    _s = next(x["n_qwc"] for x in F if x["model"]==_m and x["n"]==6 and x["transform"]=="FSFT (DST)")
    ck(f"sine makes {_m} ~{_f}x worse", _f, round(_s/_b), 0)


import pandas as pd
RR = "/tmp/qv/repo"
IS = json.load(open(f"{W}/init_scale_tfim.json"))
g = lambda tag, m, n, k: next(x[k] for x in IS[tag] if x["model"] == m and x["n"] == n)
ck("TFIM init 0.1 n=4 ratio ~8x", 8.0, round(g("init_0.1","TransverseIsing_h3",4,"median_ratio"),1), 0.1)
ck("TFIM init 0.1 n=6 ratio ~26x", 26.4, round(g("init_0.1","TransverseIsing_h3",6,"median_ratio"),1), 0.1)
ck("TFIM init 0.1 n=6 wins all seeds", 5, g("init_0.1","TransverseIsing_h3",6,"wins"))
ck("TFIM effect GONE at init pi (n=6)", True, g("init_pi","TransverseIsing_h3",6,"median_ratio") < 1.0)
ck("FFFT/HRotated appear in NO 1D result file", True,
   not any(("FFFT" in m or "HRotated" in m)
           for f in __import__("glob").glob(f"{RR}/results/*_raw.csv")
           for m in pd.read_csv(f).method.unique()))
ck("2D Hubbard lattice is PERIODIC (pbc_multi)", ["pbc_multi"],
   sorted(pd.read_csv(f"{RR}/2D Experiments/results/phase1_hubbard.csv").convention.unique()))
ck("2D stateprep lattice is PERIODIC", ["pbc_multi"],
   sorted(pd.read_csv(f"{RR}/2D Experiments/results/stateprep_hubbard.csv").convention.unique()))

print(f"\n{ok} checks passed, {bad} failed -> {'ALL CONSISTENT' if bad==0 else 'INCONSISTENT'}")
