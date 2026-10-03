# -*- coding: utf-8 -*-
"""Why the 1D TFIM result depends entirely on the initialisation scale.

QFT-Only-Before starts the circuit at |+...+> = QFT|0...0>. For the transverse
field Ising model at h=3 that state is already ~96% of the ground state, so the
arm should win -- but ONLY if the optimizer is not started somewhere random
first. This compares the two committed initialisation scales directly.
"""
from __future__ import annotations
import sys, json
import numpy as np, pandas as pd
R = "/tmp/qv/repo"
sys.path.insert(0, R)

def load(name):
    return pd.read_csv(f"{R}/results/{name}_raw.csv")

def paired(df, model, n, a="QFT-Only-Before", b="Standard"):
    g = df[(df.model == model) & (df.n_sites == n)]
    p = g.pivot_table(index="seed", columns="method", values="rel_error_pct")
    if a not in p or b not in p:
        return None
    p = p[[a, b]].dropna()
    ratio = p[b] / p[a].replace(0, np.nan)
    return dict(model=model, n=int(n), n_seeds=int(len(p)),
                median_a=float(p[a].median()), median_b=float(p[b].median()),
                wins=int((p[a] < p[b]).sum()),
                median_ratio=float(np.nanmedian(ratio)))

if __name__ == "__main__":
    small = load("init_small")          # init_scale = 0.1
    wide = load("aqft_quick_v2")        # init_scale = pi, same max_iter/ansatz/optimizer
    out = {"init_0.1": [], "init_pi": []}
    print("QFT-Only-Before vs Standard, by initialisation scale")
    print("(both: EfficientSU2_linear reps=2, L-BFGS-B, max_iter=150, 5 seeds)\n")
    for tag, df in (("init_0.1", small), ("init_pi", wide)):
        print(f"--- initialisation scale = {'0.1' if tag=='init_0.1' else 'pi'} ---")
        print(f"{'model':20s} {'n':>2} {'Standard':>11} {'QFT-Before':>11} {'ratio':>8} {'wins':>6}")
        for m in sorted(small.model.unique()):
            for n in sorted(small.n_sites.unique()):
                r = paired(df, m, n)
                if r is None:
                    continue
                out[tag].append(r)
                flag = "  <<<" if r["median_ratio"] > 3 else ""
                print(f"{m:20s} {r['n']:>2} {r['median_b']:>11.5f} {r['median_a']:>11.5f} "
                      f"{r['median_ratio']:>7.1f}x {r['wins']}/{r['n_seeds']:<4}{flag}")
        print()
    json.dump(out, open(f"{R}/Measurement_Basis_Analysis_2026-09-22/data/init_scale_tfim.json", "w"),
              indent=1)
    print("wrote init_scale_tfim.json")
