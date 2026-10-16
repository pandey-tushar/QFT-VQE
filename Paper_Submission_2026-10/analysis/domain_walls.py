"""Direct look at the trapped normal-start states on the Kitaev twin (Delta = 1, mu = 0.5), ordered along X.

From the stored final angles (results/stage6c*_x.jsonl) the exact MPS of every stationary run is rebuilt and the local
order <X_i> and the bond correlator <X_i X_{i+1}> are computed along the chain. A domain wall is a bond where the sign
of <X_i> changes between neighboring "+X" and "-X" regions. Two independent counts are compared:
  k_energy  = round(dE / u), the energy-quantization count of Sec. VI.E (u fitted as in make_paper_numbers.py),
  k_profile = number of sign changes of the smoothed local order <X_i> along the chain.
Writes figures/fig_domain_walls.pdf, generated/numbers_walls.tex and analysis/domain_walls.csv.
"""
import json, os, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
HPC = os.path.join(HERE, "..", "..", "HPC_Experiment_2026-10-06")
sys.path.insert(0, os.path.join(HPC, "code"))
sys.path.insert(0, os.path.join(HPC, "report"))
from mps_vqe import MPSAnsatzEnergy           # noqa: E402
from make_figures import OI                   # noqa: E402

SH = os.path.join(HERE, "..", "shared")
X = np.array([[0.0, 1.0], [1.0, 0.0]]); I2 = np.eye(2)


def local_profiles(A):
    """<X_i> and <X_i X_{i+1}> for a normalized MPS given as tensors (l, s, r)."""
    n = len(A)
    def transfer(k, O):
        return np.einsum("asb,st,ctd->acbd", A[k], O, A[k].conj())       # (l, l', r, r')
    L = [np.ones((1, 1))]
    for k in range(n):
        L.append(np.einsum("ac,acbd->bd", L[-1], transfer(k, I2)))
    R = [np.ones((1, 1))]
    for k in range(n - 1, -1, -1):
        R.append(np.einsum("acbd,bd->ac", transfer(k, I2), R[-1]))
    R = R[::-1]                                                          # R[k] = environment right of site k-1
    norm = float(np.real(L[n][0, 0]))
    x = np.array([np.real(np.einsum("ac,acbd,bd->", L[k], transfer(k, X), R[k + 1])) for k in range(n)]) / norm
    xx = np.array([np.real(np.einsum("ac,acbd,bdef,ef->", L[k], transfer(k, X), transfer(k + 1, X), R[k + 2]))
                   for k in range(n - 1)]) / norm
    return x, xx, norm


def main():
    res = os.path.join(HPC, "results")
    d = pd.concat([pd.read_csv(os.path.join(res, f)) for f in ("stage6c.csv", "stage6c_small.csv")], ignore_index=True)
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    X_ = {}
    for f in ("stage6c_x.jsonl", "stage6c_small_x.jsonl"):
        for line in open(os.path.join(res, f)):
            r = json.loads(line); X_[r["run_key"]] = np.array(r["x"])
    g = d[(d.model == "KitaevChain") & (d.param == 0.5) & (d.delta == 1.0) & (d.n_qubits >= 16)].copy()
    g["dE"] = g.final_energy - g.exact_energy
    trapped = g[(g.arm == "plain") & (g.dE > 0.5)]
    unit = float(np.median(trapped.dE / np.round(trapped.dE / 1.18)))
    rows, prof = [], {}
    for r in g.itertuples():
        sim = MPSAnsatzEnergy("KitaevChain", int(r.n_qubits), 0.5, 1.0, r.arm == "hadamard")
        A = [np.array(a) for a in sim.state(X_[r.run_key])]
        x, xx, norm = local_profiles(A)
        # domain walls: sign changes of <X_i> once it is clearly nonzero (|<X_i>| > 0.3), ignoring the sign pattern at the edges
        s = np.sign(x[np.abs(x) > 0.3])
        k_prof = int((s[1:] != s[:-1]).sum()) if s.size > 1 else 0
        # wall shape: a run of consecutive bonds with <X_i X_i+1> < 0.7 is one wall; "sharp" if it reaches ~0 (one site
        # with <X_i> ~ 0 between the domains), "relaxed" otherwise (spread over a few bonds)
        low = np.r_[False, xx < 0.7, False]
        starts, ends = np.flatnonzero(~low[:-1] & low[1:]), np.flatnonzero(low[:-1] & ~low[1:])
        mins = [xx[a:b].min() for a, b in zip(starts, ends)]
        rows.append(dict(n=int(r.n_qubits), arm=r.arm, seed=int(r.seed), dE=float(r.dE), k_energy=int(round(r.dE / unit)),
                         k_profile=k_prof, n_sharp=int(sum(m < 0.2 for m in mins)), n_relaxed=int(sum(m >= 0.2 for m in mins)),
                         min_xx=float(xx.min()), mean_abs_x=float(np.abs(x).mean()), norm=norm))
        prof[(int(r.n_qubits), r.arm, int(r.seed))] = (x, xx)
    T = pd.DataFrame(rows).sort_values(["n", "arm", "dE"])
    T.to_csv(os.path.join(HERE, "domain_walls.csv"), index=False)
    pl = T[T.arm == "plain"]
    agree = int((pl.k_energy == pl.k_profile).sum())
    print(T[T.n == 100].to_string(index=False))
    print(f"unit {unit:.3f}; normal-start runs where the two counts agree: {agree} of {len(pl)}")
    # energy = sum of wall energies? least-squares fit dE = n_relaxed * u_r + n_sharp * u_s over all normal-start runs
    seg_agree = int((pl.n_sharp + pl.n_relaxed == pl.k_profile).sum())
    (u_r, u_s), *_ = np.linalg.lstsq(pl[["n_relaxed", "n_sharp"]].to_numpy(float), pl.dE.to_numpy(), rcond=None)
    resid = pl.dE - (pl.n_relaxed * u_r + pl.n_sharp * u_s)
    print(f"walls by bond profile = sign changes in {seg_agree}/{len(pl)}; u_relaxed {u_r:.3f}, u_sharp {u_s:.3f}, "
          f"max |resid| {np.abs(resid).max():.3f}; runs with sharp walls {int((pl.n_sharp > 0).sum())}, total sharp {pl.n_sharp.sum()}, relaxed {pl.n_relaxed.sum()}")
    print(pl.assign(resid=resid.round(3))[["n", "seed", "dE", "k_energy", "k_profile", "n_relaxed", "n_sharp", "resid"]].to_string(index=False))
    # figure: <X_i> along the chain at n = 100, every normal-start seed (sorted by energy) and one Hadamard seed
    n0 = 100
    sub = T[(T.n == n0) & (T.arm == "plain")].sort_values("dE")
    had = T[(T.n == n0) & (T.arm == "hadamard")].iloc[0]
    M = np.array([prof[(n0, "plain", s)][0] for s in sub.seed])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest",
                   extent=[0.5, n0 + 0.5, len(sub) - 0.5, -0.5])
    ax.set_yticks(range(len(sub))); ax.set_yticklabels([f"{a + b}" + ("s" if b else "") for a, b in zip(sub.n_relaxed, sub.n_sharp)], fontsize=6.5)
    ax.set_ylabel("walls (s: sharp)"); ax.set_xlabel("site $i$")
    ax.set_title(r"(a) $\langle X_i\rangle$, normal start, 10 seeds, $n=100$", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=6)
    ax = axes[1]
    x_h = prof[(n0, "hadamard", int(had.seed))][0]
    worst = sub.iloc[len(sub) // 2]
    x_w = prof[(n0, "plain", int(worst.seed))][0]
    ax.plot(np.arange(1, n0 + 1), x_h, "-", color=OI[3], lw=1.0, label="Hadamard start")
    ax.plot(np.arange(1, n0 + 1), x_w, "-", color=OI[0], lw=1.0, label=f"normal start ({int(worst.n_relaxed + worst.n_sharp)} walls)")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("site $i$"); ax.set_ylabel(r"$\langle X_i\rangle$"); ax.set_ylim(-1.1, 1.75); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_title("(b) one seed of each start", fontsize=8); ax.legend(frameon=False, fontsize=6.5, loc="upper center", ncol=1)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(SH, "figures", "fig_domain_walls.pdf")); plt.close(fig)
    with open(os.path.join(SH, "generated", "numbers_walls.tex"), "w") as fh:
        fh.write(f"\\newcommand{{\\wallAgree}}{{{agree}}}\n\\newcommand{{\\wallRuns}}{{{len(pl)}}}\n")
        fh.write(f"\\newcommand{{\\wallHadMeanAbsX}}{{{T[T.arm == 'hadamard'].mean_abs_x.median():.2f}}}\n")
        fh.write(f"\\newcommand{{\\wallSegAgree}}{{{seg_agree}}}\n\\newcommand{{\\wallUnitRelaxed}}{{{u_r:.2f}}}\n")
        fh.write(f"\\newcommand{{\\wallUnitSharp}}{{{u_s:.2f}}}\n\\newcommand{{\\wallResidMax}}{{{np.abs(resid).max():.2f}}}\n")
        fh.write(f"\\newcommand{{\\wallSharpRuns}}{{{int((pl.n_sharp > 0).sum())}}}\n\\newcommand{{\\wallSharpOnlyRuns}}{{{int(((pl.n_sharp > 0) & (pl.n_relaxed == 0)).sum())}}}\n")
        fh.write(f"\\newcommand{{\\wallTotal}}{{{int(pl.n_sharp.sum() + pl.n_relaxed.sum())}}}\n\\newcommand{{\\wallTotalSharp}}{{{int(pl.n_sharp.sum())}}}\n")


if __name__ == "__main__":
    main()
