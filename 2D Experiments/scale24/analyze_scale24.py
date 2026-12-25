"""Evaluate the pre-registered predictions (PREREGISTRATION.md) on the 3x4 runs downloaded from Kaggle.

    python analyze_scale24.py      -> results/scale24_summary.csv, results/scale24_verdict.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KAG = HERE / "results" / "kaggle"
SHARDS = ["qftvqe-h24-u0/out/runs.csv", "qftvqe-h24-gpua/out/u1/runs.csv", "qftvqe-h24-gpua/out/u2/runs.csv",
          "qftvqe-h24-gpub/out/u4/runs.csv", "qftvqe-h24-gpub/out/u8/runs.csv"]
ARMS = ["hf", "product", "random", "neel", "sandwich"]; US = [0.0, 1.0, 2.0, 4.0, 8.0]; LS = [2, 4, 6]; SEEDS = range(5)

EXPECTED = {f"3x4|U{u:g}|{a}|L{l}|s{s}" for u in US for a in ARMS for l in LS for s in SEEDS}


def load_runs():
    """All 3x4 runs from the five Kaggle shards (one row per run_key)."""
    df = pd.concat([pd.read_csv(KAG / s) for s in SHARDS], ignore_index=True)
    assert df.run_key.is_unique, "duplicate run keys"
    return df


def main():
  df = load_runs()
  expected = EXPECTED
  missing = expected - set(df.run_key)
  out = []
  P = lambda *a: out.append(" ".join(str(x) for x in a))
  P(f"runs: {len(df)} of {len(expected)} expected; missing: {len(missing)}")
  P(f"E_vqe >= E0 in every run: {(df.E_vqe >= df.E0 - 1e-8).all()};  runs at the 200-iteration cap: "
    f"{int(df.hit_cap.sum())} of {len(df)}")

  cell = df.groupby(["arm", "U", "depth"]).agg(med=("rel_error", "median"), cap=("hit_cap", "sum"),
                                                n=("rel_error", "size")).reset_index()
  cell.to_csv(HERE / "results" / "scale24_summary.csv", index=False)
  M = cell.pivot_table(index=["U", "depth"], columns="arm", values="med")
  C = cell.pivot_table(index=["U", "depth"], columns="arm", values="cap")

  P("\nmedian rel_error per cell (5 seeds); [k] = runs of 5 at the iteration cap")
  hdr = f"{'U':>4} {'L':>2} " + " ".join(f"{a:>16}" for a in ARMS); P(hdr)
  for (u, l), r in M.iterrows():
      P(f"{u:>4g} {l:>2} " + " ".join(f"{r[a]:>12.3e} [{int(C.loc[(u, l), a])}]" for a in ARMS))


  def verdict(name, mask, rows):
      k = int(mask.sum()); n = len(mask)
      P(f"\n{name}: {'HOLDS' if k == n else 'DOES NOT HOLD'} ({k} of {n} cells)")
      for (u, l), ok in mask.items():
          if not ok:
              P(f"   fails at U={u:g} L={l}: " + ", ".join(f"{a} {M.loc[(u, l), a]:.3e}" for a in rows))


  verdict("P1 hf < product, all 15 cells", M.hf < M["product"], ["hf", "product"])
  verdict("P2 hf < random, all 15 cells", M.hf < M.random, ["hf", "random"])
  Mu = M[M.index.get_level_values(0) > 0]
  verdict("P3 sandwich > hf, 12 cells with U > 0", Mu.sandwich > Mu.hf, ["hf", "sandwich"])
  P("\n(extra, not pre-registered) hf < neel:", int((M.hf < M.neel).sum()), "of", len(M), "cells")

  P("\nP4 (descriptive) ratio product / hf of the median errors:")
  for u in US:
      P(f"   U={u:g}: " + "  ".join(f"L={l}: {M.loc[(u, l), 'product'] / max(M.loc[(u, l), 'hf'], 1e-300):.3g}x" for l in LS))
  u0 = df[(df.U == 0) & df.arm.isin(["hf", "sandwich"])]
  P(f"\nsanity (pre-registered) U=0, theta=0: hf / sandwich max rel_init = {u0.rel_init.max():.1e}  "
    f"({'PASS' if u0.rel_init.max() < 1e-10 else 'FAIL'}, < 1e-10)")
  bad = u0[u0.rel_error > 1e-8]
  P(f"   U=0 VQE runs from the random init that did not return to the exact state: {len(bad)} of {len(u0)}: "
    + "; ".join(f"{r.arm} L={r.depth} s{r.seed} rel {r.rel_error:.2e}" for r in bad.itertuples()))
  P("\nNeel vs hf at U=8 (not pre-registered): " + "  ".join(
      f"L={l}: neel {M.loc[(8.0, l), 'neel']:.3e} vs hf {M.loc[(8.0, l), 'hf']:.3e}" for l in LS))
  txt = "\n".join(out); print(txt); (HERE / "results" / "scale24_verdict.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
