"""Stage 6C analysis (design in README, 'Stage 6C' and 'Stage 6C extension').

Both starts with tight tolerances (ftol 1e-15, gtol 1e-10). Rules fixed before the runs:
  catch-up at convergence  r_c = median error (normal) / median error (Hadamard); catches up if r_c <= 1.1,
                           does not if r_c >= 2, partial otherwise;
  per seed                 the normal start reaches the Hadamard answer if its error <= 1.1 x the same seed's
                           Hadamard error;
  stationary               stopped before the cap with gradient 2-norm <= 1e-5; a worse local minimum is a
                           stationary normal-start run with >= 2 x the same seed's Hadamard error;
  speed                    s = median iterations (normal) / median iterations (Hadamard), per cell;
  extension                s grows with n on a problem if the slope of log s vs log n over n = 16..100 is positive
                           and s(100) >= 2 s(16); headline only if this holds on >= 8 of 11 problems.
Reads ../results/stage6c.csv and, if present, ../results/stage6c_small.csv; writes ../results/stage6c_summary.json.
"""
import json, os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
GRAD_TOL = 1e-5


def lab(m, p, d):
    return f"TFIM h={p:g}" if m == "TFIM" else f"Kitaev d={d:g} mu={p:g}"


def load():
    fs = [f for f in ("stage6c.csv", "stage6c_small.csv") if os.path.exists(os.path.join(RES, f))]
    d = pd.concat([pd.read_csv(os.path.join(RES, f)) for f in fs], ignore_index=True)
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce").fillna(-1)
    d["capped"] = d.hit_cap.astype(str).str.lower().eq("true")
    d["stationary"] = (~d.capped) & (d.grad_norm <= GRAD_TOL)
    return d


def verdict(r):
    return "catches up" if r <= 1.1 else ("does not catch up" if r >= 2 else "partial")


def main():
    d = load()
    cells = []
    for (m, p, dl, n), g in d.groupby(["model", "param", "delta", "n_qubits"]):
        a = g[g.arm == "plain"].set_index("seed").sort_index(); h = g[g.arm == "hadamard"].set_index("seed").sort_index()
        ea, eh = a.rel_error_pct, h.rel_error_pct.reindex(a.index)
        r = ea.median() / eh.median()
        cells.append(dict(
            problem=lab(m, p, None if dl == -1 else dl), n=int(n),
            med_normal=float(ea.median()), med_hadamard=float(eh.median()), ratio=float(r), verdict=verdict(r),
            reach=int((ea <= 1.1 * eh).sum()),
            worse_minima=int(((ea >= 2 * eh) & a.stationary).sum()),
            normal_better=int((ea <= eh / 1.1).sum()), normal_better_2x=int((eh >= 2 * ea).sum()),
            iters_normal=float(a.n_iter.median()), iters_hadamard=float(h.n_iter.median()),
            speed=float(a.n_iter.median() / h.n_iter.median()),
            stationary_normal=int(a.stationary.sum()), stationary_hadamard=int(h.stationary.sum()),
            capped=int(a.capped.sum() + h.capped.sum()),
            max_grad_norm=float(max(a.grad_norm.max(), h.grad_norm.max())),
            # the normal start on the way (same run): error after 150 / 1000 / 5000 iterations over the converged Hadamard error
            ratio_at_150=float(a.err_150.median() / eh.median()), ratio_at_1000=float(a.err_1000.median() / eh.median()),
            ratio_at_5000=float(a.err_5000.median() / eh.median()),
            # fixed budget for both (the Stage-2 comparison, recomputed from these runs)
            ratio_both_150=float(a.err_150.median() / h.err_150.median())))
    C = pd.DataFrame(cells)
    out = {"cells": cells, "summary": {}}
    S = out["summary"]
    S["runs"] = int(len(d)); S["errors"] = int(d.opt_message.astype(str).str.startswith("ERROR").sum())
    S["capped_runs"] = int(d.capped.sum()); S["stationary_runs"] = int(d.stationary.sum())
    S["max_grad_norm"] = float(d.grad_norm.max()); S["median_grad_norm"] = float(d.grad_norm.median())
    S["stop_messages"] = d.opt_message.value_counts().to_dict()
    S["verdicts"] = {int(n): C[C.n == n].verdict.value_counts().to_dict() for n in sorted(C.n.unique())}
    same = C[(C.ratio <= 1.1) & (C.ratio >= 1 / 1.1)]             # both starts end at the same answer
    S["same_answer_cells"] = {int(n): sorted(same[same.n == n].problem) for n in sorted(C.n.unique())}
    S["speed_range_same_answer"] = {int(n): [float(same[same.n == n].speed.min()), float(same[same.n == n].speed.max())]
                                    for n in sorted(C.n.unique()) if (same.n == n).any()}
    S["speed_range_all"] = {int(n): [float(C[C.n == n].speed.min()), float(C[C.n == n].speed.max())] for n in sorted(C.n.unique())}
    S["iters_hadamard_pooled_median"] = {int(n): float(g.n_iter.median()) for n, g in d[d.arm == "hadamard"].groupby("n_qubits")}
    S["iters_normal_pooled_median"] = {int(n): float(g.n_iter.median()) for n, g in d[d.arm == "plain"].groupby("n_qubits")}
    # extension rule: does the speed ratio grow with n?
    grow = {}
    for prob, g in C.groupby("problem"):
        g = g[g.n >= 16].sort_values("n")
        if set((16, 100)) <= set(g.n):
            slope = float(np.polyfit(np.log(g.n), np.log(g.speed), 1)[0])
            s16, s100 = float(g[g.n == 16].speed.iloc[0]), float(g[g.n == 100].speed.iloc[0])
            grow[prob] = dict(slope=slope, s16=s16, s100=s100, grows=bool(slope > 0 and s100 >= 2 * s16))
    if grow:
        S["speed_growth"] = grow; S["speed_grows_count"] = int(sum(v["grows"] for v in grow.values()))
        S["speed_growth_headline"] = bool(S["speed_grows_count"] >= 8)
    json.dump(out, open(os.path.join(RES, "stage6c_summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(C[["problem", "n", "med_normal", "med_hadamard", "ratio", "verdict", "reach", "worse_minima", "normal_better",
             "iters_normal", "iters_hadamard", "speed", "ratio_at_5000", "ratio_both_150"]].round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in S.items() if k != "speed_growth"}, indent=1))
    if grow:
        print(pd.DataFrame(grow).T.round(3).to_string())


if __name__ == "__main__":
    main()
