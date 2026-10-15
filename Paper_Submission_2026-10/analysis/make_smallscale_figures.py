"""Copy of paper/make_figures.py for the combined paper (output redirected to shared/figures/smallscale, "Néel" accent).

Figures and quoted statistics for the APS short paper. Run from the repo root:
    python paper/make_figures.py
Reads existing CSVs only (no new runs). Writes paper/figures/fig1_start_vs_final.{pdf,png}
and paper/figures/fig2_hubbard_prep_vs_wrapper.{pdf,png}, and prints every number the text quotes.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Paper_Submission_2026-10" / "shared" / "figures" / "smallscale"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
                     "mathtext.fontset": "cm", "axes.linewidth": 0.6})

FLOOR = 1e-7
d1 = pd.read_csv(ROOT / "results" / "start_error_1d.csv")
p1 = pd.read_csv(ROOT / "2D Experiments" / "results" / "phase1_hubbard.csv")
sp = pd.read_csv(ROOT / "2D Experiments" / "results" / "stateprep_hubbard.csv")
small_path = ROOT / "results" / "init_small_raw.csv"
MODEL_NAMES = {"TransverseIsing_h3": "TFIM $h/J=3$", "TightBinding": "tight binding",
               "HeisenbergXXX": "Heisenberg", "XXZModel": "XXZ", "XYModel": "XY"}
REF_ARMS = [("hf", "#000000", "free-fermion (FFFT) ref"), ("neel", "#56B4E9", "Néel-like product ref"),
            ("product", "#E69F00", "clustered product ref"), ("random", "#999999", "random ref")]
REF_ARMS = [a for a in REF_ARMS if a[0] in set(sp["arm"])]


def cliffs(x, y, tol=0.0):
    """P(x > y) - P(x < y); differences within tol count as ties."""
    d = np.asarray(x, float)[:, None] - np.asarray(y, float)[None, :]
    s = np.sign(d); s[np.abs(d) <= tol] = 0
    return float(np.mean(s))


TOL_1D = 1e-3  # percentage points: 1D differences below this are optimizer-tolerance noise


# ---- Fig 1: reference error vs final error ------------------------------------------
# (a) 1D: full_benchmark only (one sweep, no double counting), L-BFGS-B, colored by model
fb = d1[(d1["dataset"] == "full_benchmark") & (d1["optimizer"] == "L_BFGS_B")]
m1 = fb.groupby(["model", "n_sites", "ansatz", "method"])[["rel_ref", "rel_final"]].median().reset_index()
rho_fb = spearmanr(fb["rel_ref"], fb["rel_final"])
# (b) 2D: wrapper test + state-prep references
wr = p1[p1["optimizer"] == "L-BFGS-B"]
rho_wr = spearmanr(wr["rel_init"], wr["rel_error"])
hub = pd.concat([
    wr.assign(label=lambda x: x["arm"].replace({"none": "Fermi sea, no transform"})),
    sp[sp["arm"] != "hf"].assign(label=lambda x: x["arm"].map({a: l for a, _, l in REF_ARMS})),
], ignore_index=True)
rho_hub = spearmanr(hub["rel_init"], hub["rel_error"])
m2 = hub.groupby(["label", "U", "depth"])[["rel_init", "rel_error"]].median().reset_index()

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
cols1 = {"TransverseIsing_h3": "#D55E00", "TightBinding": "#0072B2", "HeisenbergXXX": "#009E73",
         "XXZModel": "#CC79A7", "XYModel": "#E69F00"}
for k, c in cols1.items():
    g = m1[m1["model"] == k]
    ax[0].scatter(g["rel_ref"].clip(lower=FLOOR), g["rel_final"].clip(lower=FLOOR), s=10,
                  color=c, alpha=0.75, lw=0, label=MODEL_NAMES[k])
ax[0].set_title("(a) 1D chains, init $\\theta\\in[-\\pi,\\pi]$, L-BFGS-B", fontsize=8)

cols2 = {"Fermi sea, no transform": ("#000000", "o"), "FFFT-Before": ("#D55E00", "o"),
         "FFFT-After": ("#0072B2", "o"), "FFFT-Sandwich": ("#009E73", "o"), "QFT-Before": ("#CC79A7", "D"),
         "Néel-like product ref": ("#56B4E9", "s"), "clustered product ref": ("#E69F00", "s"),
         "random ref": ("#999999", "s")}
for k, (c, mk) in cols2.items():
    g = m2[m2["label"] == k]
    if g.empty: continue
    hollow = k == "QFT-Before"
    ax[1].scatter(g["rel_init"].clip(lower=FLOOR), g["rel_error"].clip(lower=FLOOR), s=22 if hollow else 12,
                  marker=mk, facecolors="none" if hollow else c, edgecolors=c, linewidths=0.8 if hollow else 0,
                  alpha=0.85, label=k)
ax[1].set_title("(b) 2D Hubbard $2\\times3$, init $\\theta\\in[-0.5,0.5]$, L-BFGS-B", fontsize=8)

for a in ax:
    a.set_xscale("log"); a.set_yscale("log")
    a.plot([FLOOR, 3], [FLOOR, 3], "k--", lw=0.6, alpha=0.5)
    a.set_xlabel(r"reference error $|E(\theta{=}0)-E_0|/|E_0|$")
    a.set_ylabel(r"final error $|E_\mathrm{VQE}-E_0|/|E_0|$")
    a.grid(alpha=0.25, lw=0.4, which="major")
ax[0].legend(loc="upper left", frameon=False)
ax[1].legend(loc="upper left", frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "fig1_start_vs_final.pdf")
fig.savefig(OUT / "fig1_start_vs_final.png", dpi=200)

# ---- Fig 2: Hubbard, transform as wrapper vs as state prep (L = 6) -------------------
L = 6
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
w6 = wr[wr["depth"] == L]
for arm, c in [("none", "#000000"), ("FFFT-Sandwich", "#009E73"), ("FFFT-Before", "#D55E00"),
               ("FFFT-After", "#0072B2"), ("QFT-Before", "#CC79A7")]:
    g = w6[w6["arm"] == arm].groupby("U")["rel_error"]
    med, lo, hi = g.median(), g.quantile(0.25), g.quantile(0.75)
    ax[0].errorbar(med.index, med.clip(lower=FLOOR), yerr=[(med - lo).clip(lower=0), hi - med],
                   fmt="o-", ms=3, lw=1, capsize=1.5, color=c,
                   label="no transform" if arm == "none" else arm)
ax[0].set_title("(a) transform wraps the ansatz (Fermi-sea input)", fontsize=8)

pr = sp[sp["depth"] == L]
for arm, c, lab in REF_ARMS:
    g = pr[pr["arm"] == arm].groupby("U")
    med, lo, hi = g["rel_error"].median(), g["rel_error"].quantile(0.25), g["rel_error"].quantile(0.75)
    ax[1].errorbar(med.index, med.clip(lower=FLOOR), yerr=[(med - lo).clip(lower=0), hi - med],
                   fmt="o-", ms=3, lw=1, capsize=1.5, color=c, label=lab)
    ini = g["rel_init"].median()
    ax[1].plot(ini.index, ini.clip(lower=FLOOR), ":", color=c, lw=0.9)
h1, _ = ax[1].get_legend_handles_labels()
h1 += [Line2D([], [], color="k", lw=1, label="final"), Line2D([], [], color="k", lw=0.9, ls=":", label="reference")]
ax[1].set_title("(b) no transform, only the reference changes", fontsize=8)

for a in ax:
    a.set_yscale("log"); a.set_xlabel("$U/t$"); a.grid(alpha=0.25, lw=0.4)
    a.set_xticks([0, 1, 2, 4, 8])
ax[0].set_ylabel(f"relative error (HVA depth $L$={L})")
ax[0].legend(frameon=False, loc="lower right")
ax[1].legend(handles=h1, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig2_hubbard_prep_vs_wrapper.pdf")
fig.savefig(OUT / "fig2_hubbard_prep_vs_wrapper.png", dpi=200)

# ---- numbers quoted in the text ------------------------------------------------------
print("== Fig 1 / correlations")
print(f"1D full_benchmark L-BFGS-B pooled rho={rho_fb.statistic:.3f} n={len(fb)} "
      f"distinct refs={fb['rel_ref'].round(10).nunique()}")
for m, g in fb.groupby("model"):
    print(f"   within {m:20s} rho={spearmanr(g['rel_ref'], g['rel_final']).statistic:+.2f} n={len(g)}")
for opt in ["COBYLA", "SPSA"]:
    g = d1[(d1["dataset"] == "full_benchmark") & (d1["optimizer"] == opt)]
    print(f"   {opt} pooled rho={spearmanr(g['rel_ref'], g['rel_final']).statistic:+.2f}")
print(f"   random-start rho (all 1D rows) = {spearmanr(d1['rel_start'], d1['rel_final']).statistic:+.2f}, "
      f"median rel_start = {d1['rel_start'].median():.2f}")
print(f"2D wrapper rho={rho_wr.statistic:.3f} n={len(wr)}; wrapper+state-prep refs rho={rho_hub.statistic:.3f} n={len(hub)}")

print("\n== wrapper test: none vs transformed arms, Cliff's delta (all U, L)")
n_tot, n_m1, exc = 0, 0, []
for (U, Ld), g in wr.groupby(["U", "depth"]):
    for a in ["FFFT-Sandwich", "FFFT-Before", "FFFT-After", "QFT-Before"]:
        c = cliffs(g[g["arm"] == "none"]["rel_error"], g[g["arm"] == a]["rel_error"]); n_tot += 1
        if c == -1: n_m1 += 1
        else: exc.append((U, Ld, a, round(c, 2)))
print(f"   delta=-1 in {n_m1}/{n_tot}; exceptions {exc}")

print("\n== state-prep test: hf vs other references, Cliff's delta")
for a, _, _ in REF_ARMS:
    if a == "hf": continue
    ds = [cliffs(g[g["arm"] == "hf"]["rel_error"], g[g["arm"] == a]["rel_error"])
          for _, g in sp.groupby(["U", "depth"]) if (g["arm"] == a).any()]
    print(f"   hf vs {a:8s}: delta=-1 in {sum(np.isclose(ds, -1))}/{len(ds)} cells, values {sorted(set(np.round(ds, 2)))}")
med = sp.pivot_table(index=["depth", "U"], columns="arm", values="rel_error", aggfunc="median")
ini = sp.pivot_table(index="U", columns="arm", values="rel_init", aggfunc="median")
print(med.to_string(float_format=lambda v: f"{v:.3g}"))
print("median reference error by U:\n" + ini.to_string(float_format=lambda v: f"{v:.3g}"))

rs = [spearmanr(g["rel_ref"], g["rel_final"]).statistic
      for _, g in fb.groupby(["model", "n_sites", "ansatz"]) if g["rel_ref"].round(8).nunique() > 1]
print(f"   within fixed (model, n, ansatz), full_benchmark L-BFGS-B: mean rho={np.nanmean(rs):+.2f} over {len(rs)} settings")

print("\n== Table I: aqft_quick_v2 (init [-pi,pi]) vs init_small ([-0.1,0.1]), medians in %, "
      "Cliff's delta vs Standard (negative = transform lower)")
v2 = d1[(d1["dataset"] == "aqft_quick_v2") & d1["method"].isin(["Standard", "QFT-Only-Before", "QFT-Only-After"])]
t = v2.groupby(["model", "n_sites", "method"]).agg(ref=("rel_ref", "median"), wide=("rel_final", "median")).mul(100)
runs = {"wide": v2.assign(err=v2["rel_final"] * 100)}
if small_path.exists():
    s = pd.read_csv(small_path); s = s[s["success"].astype(bool)]
    t["small"] = s.groupby(["model", "n_sites", "method"])["rel_error_pct"].median()
    runs["small"] = s.assign(err=s["rel_error_pct"])
print(t.unstack("method").round(4).to_string())
for name, df in runs.items():
    for (m, n), g in df.groupby(["model", "n_sites"]):
        st = g[g["method"] == "Standard"]["err"]
        ds = {k: cliffs(g[g["method"] == k]["err"], st, TOL_1D) for k in ["QFT-Only-Before", "QFT-Only-After"]}
        print(f"   {name:5s} {m:20s} n={n}  delta before={ds['QFT-Only-Before']:+.2f}  after={ds['QFT-Only-After']:+.2f}")
qa = v2[v2["method"] == "QFT-Only-Before"].set_index(["model", "n_sites", "seed"])["rel_final"]
qb = d1[(d1["dataset"] == "aqft_quick_v2") & (d1["method"] == "AQFT2-Only-Before")].set_index(["model", "n_sites", "seed"])["rel_final"]
print(f"   QFT-before vs AQFT2-before max |final diff| = {(qa - qb).abs().max():.1e}")
print("saved figures to", OUT)
