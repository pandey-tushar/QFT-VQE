# -*- coding: utf-8 -*-
"""Figures for the measurement-basis analysis."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, json, os
W = "/tmp/qftmb/work"
OUT = "/tmp/qftmb/repo/Measurement_Basis_Analysis_2026-09-22/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "figure.dpi": 160, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": .3, "grid.linewidth": .4})
def save(f, n): f.savefig(f"{OUT}/{n}.pdf"); f.savefig(f"{OUT}/{n}.png"); plt.close(f); print(" wrote", n)
MODELS = ["TightBinding", "XYModel", "HeisenbergXXX", "XXZModel", "TransverseIsing_h3"]
SHORT = {"TightBinding": "TightBinding", "XYModel": "XY", "HeisenbergXXX": "Heisenberg",
         "XXZModel": "XXZ", "TransverseIsing_h3": "TFIM ($h{=}3$)"}

# ---- M1: settings and shot cost for the bare Hamiltonians ----
A = json.load(open(f"{W}/analysis_partA.json"))["bare"]
fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.9))
for m in MODELS:
    r = [x for x in A if x["model"] == m]
    ns = [x["n"] for x in r]
    ax[0].plot(ns, [x["n_terms"] for x in r], "o-", ms=3.5, lw=1.1, label=SHORT[m])
    ax[1].plot(ns, [x["n_qwc"] for x in r], "o-", ms=3.5, lw=1.1)
    ax[2].plot(ns, [x["shot_saving"] for x in r], "o-", ms=3.5, lw=1.1)
ax[0].set_xlabel("qubits"); ax[0].set_ylabel("Pauli terms"); ax[0].set_title("Terms in $H$", fontsize=8.5)
ax[0].legend(fontsize=6.5)
ax[1].set_xlabel("qubits"); ax[1].set_ylabel("measurement settings")
ax[1].set_title("Settings needed (QWC groups)", fontsize=8.5); ax[1].set_ylim(0, 4.5)
ax[2].set_xlabel("qubits"); ax[2].set_ylabel(r"shots$_{\rm naive}$ / shots$_{\rm grouped}$")
ax[2].set_title("Shot saving from grouping", fontsize=8.5)
save(fig, "M1_bare_cost")

# ---- M2: what each transform does to the observable ----
Fj = json.load(open(f"{W}/analysis_fsft.json"))
order = ["None", "QFT", "FFFT (DFT)", "FSFT (DST)"]
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.0))
w = 0.2
for k, t in enumerate(order):
    xs = np.arange(len(MODELS)) + (k - 1.5) * w
    terms = [next(r["n_terms"] for r in Fj if r["model"] == m and r["n"] == 6 and r["transform"] == t) for m in MODELS]
    grp = [next(r["n_qwc"] for r in Fj if r["model"] == m and r["n"] == 6 and r["transform"] == t) for m in MODELS]
    off = [next(r["offdiag"] for r in Fj if r["model"] == m and r["n"] == 6 and r["transform"] == t) for m in MODELS]
    ax[0].bar(xs, terms, w, label=t); ax[1].bar(xs, grp, w); ax[2].bar(xs, np.clip(off, 1e-17, None), w)
for a, ttl, yl in zip(ax, ["Pauli terms in the measured operator",
                           "Measurement settings required",
                           "Off-diagonal weight (0 = diagonalised)"],
                      ["terms", "settings", "off-diagonal fraction"]):
    a.set_xticks(range(len(MODELS))); a.set_xticklabels([SHORT[m] for m in MODELS], rotation=22, fontsize=6.5)
    a.set_title(ttl, fontsize=8.5); a.set_ylabel(yl)
ax[0].set_yscale("log"); ax[1].set_yscale("log"); ax[2].set_yscale("log")
ax[0].legend(fontsize=6.5); fig.suptitle("Effect of moving each transform onto the observable ($n=6$)", fontsize=9)
save(fig, "M2_transform_cost")

# ---- M3: boundary conditions decide which transform works ----
BC = json.load(open(f"{W}/analysis_bc.json"))
fig, ax = plt.subplots(figsize=(5.4, 3.0))
labs, vals, cols = [], [], []
for bc in ("open", "periodic"):
    for tr in ("FFFT (DFT)", "FSFT (DST)"):
        r = [x for x in BC if x["boundary"] == bc and x["transform"] == tr and x["n"] == 6][0]
        labs.append(f"{bc}\n{tr.split()[0]}"); vals.append(max(r["offdiag"], 1e-17))
        cols.append("#1f4e79" if r["offdiag"] < 1e-10 else "#c0504d")
ax.bar(range(4), vals, 0.6, color=cols)
ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=7)
ax.set_ylabel("off-diagonal weight"); ax.axhline(1e-10, color="k", ls="--", lw=.8)
ax.set_title("Each transform diagonalises only its own boundary condition\n(tight-binding, $n=6$)", fontsize=8.5)
save(fig, "M3_boundary")

# ---- M4: the shot-noise VQE experiment ----
C = json.load(open(f"{W}/analysis_partC.json"))
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
strats = ["naive", "qwc", "adapted"]
colors = {"naive": "#c0504d", "qwc": "#1f4e79", "adapted": "#2e7d32"}
xs = np.arange(len(MODELS))
for k, s in enumerate(strats):
    med, lo, hi, present = [], [], [], []
    for m in MODELS:
        v = [r["rel_error_pct"] for r in C if r["model"] == m and r["strategy"] == s]
        if not v: med.append(np.nan); lo.append(0); hi.append(0); continue
        med.append(np.median(v)); lo.append(np.median(v) - np.percentile(v, 25))
        hi.append(np.percentile(v, 75) - np.median(v))
    ax[0].bar(xs + (k - 1) * 0.26, med, 0.26, yerr=[lo, hi], capsize=2,
              color=colors[s], label=s, error_kw={"lw": .7})
ax[0].set_xticks(xs); ax[0].set_xticklabels([SHORT[m] for m in MODELS], rotation=22, fontsize=6.5)
ax[0].set_ylabel("median rel. error (%)"); ax[0].legend(fontsize=6.5)
ax[0].set_title(f"VQE at a fixed {C[0]['total_shots']}-shot budget", fontsize=8.5)
for k, s in enumerate(strats):
    v = [r["n_settings"] for r in C if r["strategy"] == s]
    m = [r["shots_per_setting"] for r in C if r["strategy"] == s]
    if v: ax[1].scatter(v, m, s=22, color=colors[s], label=s, alpha=.8)
ax[1].set_xlabel("measurement settings"); ax[1].set_ylabel("shots per setting")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].legend(fontsize=6.5)
ax[1].set_title("Fewer settings buys more shots each", fontsize=8.5)
save(fig, "M4_shot_experiment")
print("figures done")
