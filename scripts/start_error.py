"""
Start error vs final error across the VQE runs we have.

The question: does the final VQE error just follow how close the circuit starts
to the ground state? 1D runs don't log a start energy, so it is recomputed here
from the seed (the runner draws init params as rng(seed).uniform(-pi, pi)).
Two start points per 1D run:
    rel_start : energy at the actual random init params (where the optimizer began)
    rel_ref   : energy at theta = 0 (the reference state the method puts you in,
                e.g. |0..0> for Standard, QFT|0..0> = |+..+> for QFT-Only-Before)
2D Phase 1 rows already carry rel_init (theta = 0 reference, matched-reference HVA).

Usage:
    python scripts/start_error.py
Writes results/start_error_1d.csv and plots/start_vs_final.png, prints Spearman stats.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qft_vqe.ansatze import count_params  # noqa: E402
from qft_vqe.circuits import build_qnode  # noqa: E402
from qft_vqe.hamiltonians import HAMILTONIAN_BUILDERS, build_pl_hamiltonian  # noqa: E402

DATASETS_1D = [
    ("full_benchmark", "configs/full_benchmark.yaml"),
    ("aqft_quick_v2", "configs/aqft_quick_v2.yaml"),
]
PHASE1_CSV = ROOT / "2D Experiments" / "results" / "phase1_hubbard.csv"
OUT_CSV = ROOT / "results" / "start_error_1d.csv"
OUT_PNG = ROOT / "plots" / "start_vs_final.png"


def start_energies_1d() -> pd.DataFrame:
    frames = []
    for name, cfg_path in DATASETS_1D:
        raw = ROOT / "results" / f"{name}_raw.csv"
        if not raw.exists():
            print(f"skip {name}: {raw} not found")
            continue
        cfg = yaml.safe_load(open(ROOT / cfg_path))
        ham_params = cfg.get("hamiltonian_params", {})
        df = pd.read_csv(raw)
        df = df[df["success"].astype(bool)].copy()
        df["dataset"] = name

        cache: dict[tuple, tuple[float, float]] = {}
        keys = df[["model", "n_sites", "ansatz", "method", "reps", "seed"]].drop_duplicates()
        print(f"{name}: {len(df)} runs, {len(keys)} unique start states")
        circuits: dict[tuple, object] = {}
        for i, (model, n, ansatz, method, reps, seed) in enumerate(keys.itertuples(index=False)):
            ckey = (model, n, ansatz, method, reps)
            if ckey not in circuits:
                terms = HAMILTONIAN_BUILDERS[model](n, **ham_params.get(model, {}))
                H = build_pl_hamiltonian(n, terms)
                circuits[ckey] = build_qnode(n, H, method, ansatz, reps, "default.qubit")
            circ = circuits[ckey]
            n_params = count_params(ansatz, n, reps)
            init = np.random.default_rng(seed).uniform(-np.pi, np.pi, n_params)
            cache[ckey + (seed,)] = (float(circ(init)), float(circ(np.zeros(n_params))))
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(keys)}", flush=True)

        e = [cache[(r.model, r.n_sites, r.ansatz, r.method, r.reps, r.seed)]
             for r in df.itertuples(index=False)]
        df["E_start"] = [x[0] for x in e]
        df["E_ref"] = [x[1] for x in e]
        E0 = df["exact_energy"].abs()
        df["rel_start"] = (df["E_start"] - df["exact_energy"]).abs() / E0
        df["rel_ref"] = (df["E_ref"] - df["exact_energy"]).abs() / E0
        df["rel_final"] = df["rel_error_pct"] / 100.0
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def check_1d(df: pd.DataFrame) -> None:
    # L-BFGS-B is a descent method started at the init params, so its final energy
    # can't be above the recomputed start. If the seed->params reconstruction were
    # wrong this would fail on a large fraction of rows.
    lb = df[df["optimizer"] == "L_BFGS_B"]
    bad = (lb["final_energy"] > lb["E_start"] + 1e-6).mean()
    print(f"check: L-BFGS-B rows with final above recomputed start = {bad:.1%} (expect ~0%)")


def spearman_table(df1: pd.DataFrame, p1: pd.DataFrame) -> None:
    print("\nSpearman rho, per-run (all seeds):")
    for (ds, opt), g in df1.groupby(["dataset", "optimizer"]):
        r_ref = spearmanr(g["rel_ref"], g["rel_final"])
        r_st = spearmanr(g["rel_start"], g["rel_final"])
        print(f"  1D {ds:15s} {opt:9s} n={len(g):4d}  "
              f"ref(theta=0): rho={r_ref.statistic:+.2f} p={r_ref.pvalue:.1e}   "
              f"random start: rho={r_st.statistic:+.2f} p={r_st.pvalue:.1e}")
    for opt, g in p1.groupby("optimizer"):
        r = spearmanr(g["rel_init"], g["rel_error"])
        print(f"  2D phase1 Hubbard {opt:9s} n={len(g):4d}  "
              f"ref(theta=0): rho={r.statistic:+.2f} p={r.pvalue:.1e}")

    # Within one setting (model, size, ansatz, optimizer), does the method with the
    # best reference also end up best? Chance level = 1 / number of methods.
    print("\nWithin-setting: method with best theta=0 reference is also best final (median over seeds):")
    cell = ["dataset", "model", "n_sites", "ansatz", "optimizer"]
    for (ds, opt), g in df1.groupby(["dataset", "optimizer"]):
        hits, total, k = 0, 0, 0
        for _, c in g.groupby(cell):
            m = c.groupby("method")[["rel_ref", "rel_final"]].median()
            if m["rel_ref"].nunique() < 2:
                continue
            best_ref = m["rel_ref"].min()
            winners = set(m.index[np.isclose(m["rel_ref"], best_ref)])
            hits += m["rel_final"].idxmin() in winners
            total += 1
            k = len(m)
        if total:
            print(f"  1D {ds:15s} {opt:9s} {hits}/{total} settings ({hits / total:.0%})")


def plot(df1: pd.DataFrame, p1: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    floor = 1e-6
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    lb = df1[df1["optimizer"] == "L_BFGS_B"]
    cell = ["dataset", "model", "n_sites", "ansatz", "method"]
    med = lb.groupby(cell)[["rel_ref", "rel_start", "rel_final"]].median().reset_index()

    for ax, col, title in (
        (axes[0], "rel_ref", "1D, start = theta=0 reference"),
        (axes[1], "rel_start", "1D, start = random init params"),
    ):
        for method, g in med.groupby("method"):
            ax.scatter(g[col].clip(lower=floor), g["rel_final"].clip(lower=floor),
                       s=18, alpha=0.7, label=method)
        ax.set_title(f"{title}\n(L-BFGS-B, median over seeds per setting)")
        ax.set_xlabel("start relative error")

    pm = p1.groupby(["U", "arm", "depth", "optimizer"])[["rel_init", "rel_error"]].median().reset_index()
    for arm, g in pm.groupby("arm"):
        axes[2].scatter(g["rel_init"].clip(lower=floor), g["rel_error"].clip(lower=floor),
                        s=24, alpha=0.8, label=arm)
    axes[2].set_title("2D Hubbard 2x3 (Phase 1), start = theta=0 reference\n(median over seeds per U/arm/depth)")
    axes[2].set_xlabel("start relative error (rel_init)")

    for ax in axes:
        ax.set_xscale("log"); ax.set_yscale("log")
        lo = floor
        ax.plot([lo, 2], [lo, 2], "k--", lw=0.8, alpha=0.5)
        ax.set_ylabel("final relative error")
        ax.grid(alpha=0.3, which="both", lw=0.4)
    axes[0].legend(fontsize=6, ncol=2, loc="lower right")
    axes[2].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    OUT_PNG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"\nsaved {OUT_PNG}")


def main() -> None:
    df1 = start_energies_1d()
    check_1d(df1)
    df1.to_csv(OUT_CSV, index=False)
    print(f"saved {OUT_CSV}")
    p1 = pd.read_csv(PHASE1_CSV)
    spearman_table(df1, p1)
    plot(df1, p1)


if __name__ == "__main__":
    main()
