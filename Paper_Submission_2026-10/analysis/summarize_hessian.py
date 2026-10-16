"""Summarise hessian_check.csv into ../shared/generated/numbers_hessian.tex (macros \\hessChecked and \\hessText).

A stop counts as a local minimum (up to flat directions) if no Hessian eigenvalue is below -TOL (TOL = 1e-6, the
finite-difference resolution: central differences with h = 1e-4 of an exact gradient); eigenvalues with |lambda| <= TOL
are reported as flat directions. Run after hessian_check.py has finished.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "shared", "generated")
BETTER = [("KitaevChain", 0.5, 0.5), ("KitaevChain", 0.5, 1.0), ("KitaevChain", 1.0, 0.5)]   # (param, delta) pairs below


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def main():
    d = pd.read_csv(os.path.join(HERE, "hessian_check.csv"))
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    n = len(d)
    neg = d[d.n_negative > 0]
    dE = (d.energy_recomputed - d.energy_stored).abs().max()
    better = np.zeros(len(d), bool)
    for m, p, dl in BETTER:
        better |= ((d.model == m) & (d.param == p) & (d.delta == dl)).values
    worse_runs = d[better & (d.arm == "plain")]
    flat_med = int(d.n_near_zero.median()); flat_max = int(d.n_near_zero.max())
    ratio = (d.lambda_min.abs() / d.lambda_max).max()
    wflat = int(worse_runs.n_near_zero.max())
    many = d[d.n_near_zero > 2]
    groups = sorted({(r.model, r.param, r.arm) for r in many.itertuples()})
    if len(neg) == 0:
        text = (f"None of the {n} Hessians has an eigenvalue below $-10^{{-6}}$, the resolution of the finite-difference "
                f"Hessian (lowest eigenvalue ${sci(d.lambda_min.min())}$; largest eigenvalues ${sci(d.lambda_max.min())}$ to "
                f"${sci(d.lambda_max.max())}$). All {len(worse_runs)} normal-start stops on the three Kitaev problems where the "
                f"Hadamard start ends lower therefore satisfy the second-order necessary condition for a minimum, with at most "
                f"{wflat} flat directions (eigenvalues within $\\pm10^{{-6}}$ of zero); in the {int((worse_runs.n_near_zero > 0).sum())} "
                f"of them that have a flat direction, a degenerate saddle along it cannot be excluded.")
        if groups == [("TFIM", 0.5, "hadamard")]:
            text += (f" The Hadamard-start stops on the TFIM at $h=0.5$ are much flatter, with up to "
                     f"{int(many.n_near_zero.max())} flat directions in {len(many)} of its {int(((d.model == 'TFIM') & (d.param == 0.5) & (d.arm == 'hadamard')).sum())} "
                     f"runs, so there the Hessian cannot distinguish a minimum from a degenerate saddle.")
        elif len(groups):
            text += f" Some runs ({len(many)}) have more than two flat directions."
    else:
        wneg = worse_runs[worse_runs.n_negative > 0]
        text = (f"{n - len(neg)} of the {n} Hessians have no eigenvalue below $-10^{{-6}}$, the resolution of the "
                f"finite-difference Hessian; {len(neg)} have negative curvature (lowest eigenvalue "
                f"${sci(neg.lambda_min.min())}$), so those stops are saddle points. Of the {len(worse_runs)} normal-start stops on "
                f"the three Kitaev problems where the Hadamard start ends lower, {len(worse_runs) - len(wneg)} are local minima "
                f"and {len(wneg)} are saddles.")
    print("groups with >2 flat directions:", groups, len(many))
    with open(os.path.join(GEN, "numbers_hessian.tex"), "w") as fh:
        fh.write(f"\\newcommand{{\\hessChecked}}{{{n}}}\n")
        fh.write(f"\\newcommand{{\\hessText}}{{{text}}}\n")
        fh.write(f"\\newcommand{{\\hessWorseRuns}}{{{len(worse_runs)}}}\n")
        fh.write(f"\\newcommand{{\\hessWorseFlat}}{{{wflat}}}\n")
        fh.write(f"\\newcommand{{\\hessTfFlat}}{{{int(many.n_near_zero.max()) if len(many) else 0}}}\n")
    print(text)
    print(f"max |E_recomputed - E_stored| = {dE:.1e}; max |lambda_min|/lambda_max = {ratio:.1e}")
    print(d.groupby(["n_qubits", "arm"]).agg(runs=("run_key", "size"), neg=("n_negative", lambda s: int((s > 0).sum())),
                                            lmin=("lambda_min", "min"), flat=("n_near_zero", "median")).to_string())


if __name__ == "__main__":
    main()
