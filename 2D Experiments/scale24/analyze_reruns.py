"""Amendment 1 (PREREGISTRATION.md): the 64 runs that stopped at the 200-iteration cap, rerun with maxiter 1000.

    python analyze_reruns.py      -> results/rerun_verdict.txt, results/rerun_summary.csv

Checks, in order:
  1. the reruns are exactly the capped runs of the 375 (no more, no fewer);
  2. reproduction: the energy after 200 iterations of each rerun equals the stored 200-iteration result
     (reported separately for runs on the same backend as the original and on the other backend);
  3. the predictions P1-P3, the P4 ratios and the Neel comparison on the merged data
     (the 311 uncapped runs as stored, the 64 capped runs replaced by their 1000-iteration result).
The 200-iteration analysis (analyze_scale24.py) stays the pre-fixed one; this is the amendment.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_scale24 import ARMS, HERE, KAG, LS, US, load_runs

REPRO_TOL = 1e-6   # a rerun "reproduces" if |E_200(rerun) - E_vqe(stored)| / |E0| < REPRO_TOL (same as the 2x3 gate)


def load_reruns():
    files = sorted(KAG.glob("qftvqe-h24-rerun-*/out/shard*/reruns.csv"))
    rr = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert rr.run_key.is_unique, "duplicate rerun keys"
    return rr


def load_merged():
    """The 375 runs with every capped run replaced by its 1000-iteration rerun (columns as in load_runs)."""
    df = load_runs().set_index("run_key")
    rr = load_reruns().set_index("run_key")
    assert set(rr.index) == set(df.index[df.hit_cap]), "reruns != capped runs"
    cols = [c for c in df.columns if c in rr.columns]
    df.loc[rr.index, cols] = rr[cols].values
    df["cap1000"] = False
    df.loc[rr.index, "cap1000"] = rr.hit_cap.astype(bool)
    df["rerun"] = df.index.isin(rr.index)
    return df.reset_index()


def cliff(a, b):
    a = np.asarray(a)[:, None]; b = np.asarray(b)[None, :]
    return float((a > b).mean() - (a < b).mean())


def main():
    out = []
    P = lambda *a: out.append(" ".join(str(x) for x in a))
    old = load_runs()
    rr = load_reruns()
    capped = set(old.run_key[old.hit_cap])
    P(f"reruns: {len(rr)}; capped runs in the 375: {len(capped)}; same set: {set(rr.run_key) == capped}")
    P(f"maxiter {sorted(rr.maxiter.unique())}, check_iter {sorted(rr.check_iter.unique())}")

    # 2. reproduction at 200 iterations
    o = old.set_index("run_key").loc[rr.run_key]
    rr["E_old"] = o.E_vqe.values
    rr["rel_old"] = o.rel_error.values
    rr["gpu_old"] = o.host.str.contains("cuda").values
    rr["gpu_new"] = rr.host.str.contains("cuda")
    rr["same_backend"] = rr.gpu_old == rr.gpu_new
    rr["repro"] = (rr.E_at_check - rr.E_old).abs() / rr.E0.abs()
    P(f"\nreproduction: |E after 200 iterations (rerun) - stored E| / |E0|  (tolerance {REPRO_TOL:g})")
    for name, g in [("same backend", rr[rr.same_backend]), ("other backend", rr[~rr.same_backend])]:
        if len(g):
            ok = g.repro < REPRO_TOL
            P(f"   {name}: {int(ok.sum())} of {len(g)} reproduce; max {g.repro.max():.1e}, median {g.repro.median():.1e}")
            for r in g[~ok].itertuples():
                P(f"      differs: {r.run_key}  {r.repro:.1e}")
    P(f"   E after 200 iterations missing (run stopped before 200): {int(rr.E_at_check.isna().sum())}")

    # what the extra iterations did
    rr["gain"] = rr.rel_old / rr.rel_error
    P(f"\n1000-iteration reruns: {int(rr.hit_cap.sum())} of {len(rr)} reached 1000 iterations; "
      f"E lower than at 200 in {int((rr.E_vqe < rr.E_old - 1e-12).sum())}; E higher in {int((rr.E_vqe > rr.E_old + 1e-9).sum())}")
    P(f"   iterations used: median {rr.nit.median():.0f}, max {rr.nit.max()}")
    for a, g in rr.groupby("arm"):
        P(f"   {a:9s} n={len(g):2d}  at 1000: {int(g.hit_cap.sum()):2d}  rel_error 200 -> 1000, median ratio "
          f"{g.gain.median():.2f}x (min {g.gain.min():.2f}x, max {g.gain.max():.2f}x)")

    # 3. predictions on the merged data
    df = load_merged()
    med = df.groupby(["arm", "U", "depth"]).rel_error.median()
    med0 = old.groupby(["arm", "U", "depth"]).rel_error.median()
    runs = {k: v.sort_values("seed").rel_error.values for k, v in df.groupby(["arm", "U", "depth"])}
    cells = [(u, l) for u in US for l in LS]; cells_u = [c for c in cells if c[0] > 0]
    d = lambda a, b, u, l: cliff(runs[(a, u, l)], runs[(b, u, l)])

    def verdict(name, oks, cs):
        k = sum(oks); P(f"\n{name}: {'HOLDS' if k == len(cs) else 'DOES NOT HOLD'} ({k} of {len(cs)} cells)")
        for ok, (u, l) in zip(oks, cs):
            if not ok:
                P(f"   fails at U={u:g} L={l}")
    P("\n=== merged: 311 uncapped runs as stored + 64 capped runs at maxiter 1000 ===")
    verdict("P1 hf < product", [med["hf", u, l] < med["product", u, l] for u, l in cells], cells)
    verdict("P2 hf < random", [med["hf", u, l] < med["random", u, l] for u, l in cells], cells)
    verdict("P3 sandwich > hf (U > 0)", [med["sandwich", u, l] > med["hf", u, l] for u, l in cells_u], cells_u)
    P(f"   Cliff delta = -1 for hf vs product and vs random: "
      f"{sum(d('hf', 'product', u, l) == -1 and d('hf', 'random', u, l) == -1 for u, l in cells)} of 15; "
      f"delta = +1 for sandwich vs hf: {sum(d('sandwich', 'hf', u, l) == 1 for u, l in cells_u)} of 12")
    P("\nP4 ratio product / hf of the medians (merged):")
    for u in US:
        P(f"   U={u:g}: " + "  ".join(f"L={l}: {med['product', u, l] / max(med['hf', u, l], 1e-300):.3g}x" for l in LS))
    P("\nNeel vs hf (merged): " + "  ".join(
        f"U=8 L={l}: neel {med['neel', 8.0, l]:.3g} vs hf {med['hf', 8.0, l]:.3g} (delta {d('neel', 'hf', 8.0, l):+.2f})"
        for l in LS))
    P(f"   hf better than neel with delta = -1... neel worse with delta = +1 in "
      f"{sum(d('neel', 'hf', u, l) == 1 for u, l in cells if u <= 4)} of 12 cells with U <= 4")

    P("\nmedian rel_error per cell: 200 iterations -> merged (only cells with a rerun); [k] = runs at 1000")
    capc = df.groupby(["arm", "U", "depth"]).cap1000.sum()
    rer = df.groupby(["arm", "U", "depth"]).rerun.sum()
    rows = []
    for a in ARMS:
        for u, l in cells:
            if rer[a, u, l]:
                rows.append(dict(arm=a, U=u, L=l, reruns=int(rer[a, u, l]), med200=med0[a, u, l], med1000=med[a, u, l],
                                 at1000=int(capc[a, u, l])))
                P(f"   {a:9s} U={u:g} L={l}: {med0[a, u, l]:.3e} -> {med[a, u, l]:.3e}  "
                  f"({int(rer[a, u, l])} rerun, [{int(capc[a, u, l])}])")
    pd.DataFrame(rows).to_csv(HERE / "results" / "rerun_summary.csv", index=False)
    txt = "\n".join(out); print(txt); (HERE / "results" / "rerun_verdict.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
