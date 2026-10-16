"""What the iteration counts of Stage 6C would cost on cloud hardware (an illustration, not a measurement).

Assumptions (stated in the paper): every L-BFGS-B evaluation (n_fev, as recorded) needs the energy and a parameter-shift
gradient, i.e. 2P + 1 circuits with P = 3n angles; each circuit is measured in G qubit-wise-commuting settings
(TFIM: ZZ and X, G = 2; Kitaev Delta = 1: XX and Z, G = 2; Kitaev Delta = 0.5: XX, YY and Z, G = 3) as one task of S = 1000
shots; no batching. Prices: Amazon Braket public price list, accessed 2026-10-16: $0.30 per task; per shot from
$0.000425 (Rigetti Cepheus) to $0.08 (IonQ Forte). Medians over the 10 seeds of each cell, runs to the stationary stop.
Writes generated/numbers_cost.tex.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "HPC_Experiment_2026-10-06", "results")
GEN = os.path.join(HERE, "..", "shared", "generated")
S, TASK, SHOT_LO, SHOT_HI = 1000, 0.30, 0.000425, 0.08


def settings(model, delta):
    return 2 if model == "TFIM" or delta == 1.0 else 3


def main():
    d = pd.concat([pd.read_csv(os.path.join(RES, f)) for f in ("stage6c.csv", "stage6c_small.csv")], ignore_index=True)
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    d["G"] = [settings(m, dl) for m, dl in zip(d.model, d.delta)]
    d["tasks"] = d.n_fev * (2 * 3 * d.n_qubits + 1) * d.G
    cell = d.groupby(["model", "param", d.delta.fillna(-1), "n_qubits", "arm"]).tasks.median().unstack()
    cell["ratio"] = cell.plain / cell.hadamard
    N = {}
    for n, w in ((32, "ThirtyTwo"), (100, "Hundred")):
        c = cell.xs(n, level="n_qubits")
        for arm, a in (("hadamard", "Had"), ("plain", "Normal")):
            t = c[arm].median()                      # median over the 11 problems of the per-cell median
            N[f"cost{w}{a}Tasks"] = f"{t / 1e6:.1f}\\,M" if t >= 1e6 else f"{t / 1e3:,.0f}\\,k"
            N[f"cost{w}{a}Lo"] = f"{t * (TASK + S * SHOT_LO) / 1e6:,.1f}"   # million USD
            N[f"cost{w}{a}Hi"] = f"{t * (TASK + S * SHOT_HI) / 1e6:,.0f}"
        N[f"cost{w}RatioMin"] = f"{c.ratio.min():.1f}"; N[f"cost{w}RatioMax"] = f"{c.ratio.max():.0f}"
        N[f"cost{w}RatioMedian"] = f"{c.ratio.median():.0f}"
        print(n, c.round(0).to_string())
    with open(os.path.join(GEN, "numbers_cost.tex"), "w") as fh:
        for k, v in N.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in N.items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
