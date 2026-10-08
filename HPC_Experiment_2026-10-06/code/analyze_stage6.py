"""Stage 6 analysis (design in README, 'Stage 6').

6A: normal start with up to 5000 iterations (n = 64, 100) vs the Stage-2 Hadamard start (150 iterations):
    catch-up ratio r = median(normal, 5000) / median(Hadamard, 150); catches up if r <= 1.1, does not if r >= 2.
    Also: fraction of runs stopped before the cap, and the 1000-iteration (Stage 3) ratio for comparison.
6B: Hadamard start vs the control arms (wide, wide_had, wide_first, minus) at n = 16, 32, 64, 100, success rule
    (>= 8/10 seeds and median >= 2x lower); 'specific' if it beats wide and wide_first where it beats the normal start.
Writes ../results/stage6_summary.json.
"""
import json, os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
K = ["model", "param", "delta", "n_qubits", "seed"]


def lab(m, p, d):
    return f"TFIM h={p:g}" if m == "TFIM" else f"Kitaev d={d:g} mu={p:g}"


def tie(a, b):
    return np.abs(a - b) <= np.maximum(1e-9, 0.01 * np.minimum(a, b))


def load(name, **filt):
    d = pd.read_csv(os.path.join(RES, name))
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce").fillna(-1)
    for k, v in filt.items():
        d = d[d[k] == v]
    return d


def main():
    s2 = load("stage2_mps.csv", max_iter=150)
    s3 = load("stage3_check2_large.csv")
    s6 = load("stage6.csv")
    had = s2[s2.arm == "hadamard"].set_index(K).rel_error_pct
    out = {"6A": [], "6B": []}
    a6 = s6[s6.stage == "S6A"]
    for (m, p, d, n), g in a6.groupby(["model", "param", "delta", "n_qubits"]):
        h = had.xs((m, p, d, n), level=["model", "param", "delta", "n_qubits"])
        g = g.set_index("seed")
        r = g.rel_error_pct.median() / h.median()
        g3 = s3[(s3.model == m) & (s3.param == p) & (s3.delta == d) & (s3.n_qubits == n)]
        r3 = g3.rel_error_pct.median() / h.median()
        idx = g.index.intersection(h.index)
        wins = int(((h[idx].values < g.rel_error_pct[idx].values) & ~tie(h[idx].values, g.rel_error_pct[idx].values)).sum())
        out["6A"].append(dict(problem=lab(m, p, None if d == -1 else d), n=int(n), med_normal5000=float(g.rel_error_pct.median()),
                              med_hadamard150=float(h.median()), ratio=float(r), ratio_1000=float(r3),
                              verdict="catches up" if r <= 1.1 else ("does not catch up" if r >= 2 else "partial"),
                              hadamard_wins=wins, capped=float(g.hit_cap.astype(str).str.lower().eq("true").mean()),
                              median_iters=float(g.n_iter.median()), median_grad_norm=float(g.grad_norm.median())))
    b6 = s6[s6.stage == "S6B"]
    W = b6.pivot_table(index=K, columns="arm", values="rel_error_pct").reset_index()
    P = s2[s2.arm == "plain"][K + ["rel_error_pct"]].rename(columns={"rel_error_pct": "normal"})
    H = s2[s2.arm == "hadamard"][K + ["rel_error_pct"]].rename(columns={"rel_error_pct": "hadamard"})
    D = W.merge(H, on=K).merge(P, on=K)
    for (m, p, d, n), g in D.groupby(["model", "param", "delta", "n_qubits"]):
        hb = g.hadamard.values
        row = dict(problem=lab(m, p, None if d == -1 else d), n=int(n), med_hadamard=float(np.median(hb)))
        for arm in ("normal", "wide", "wide_had", "wide_first", "minus"):
            a = g[arm].values
            w = int(((hb < a) & ~tie(a, hb)).sum())
            row[f"med_{arm}"] = float(np.median(a)); row[f"ratio_{arm}"] = float(np.median(a) / np.median(hb))
            row[f"beats_{arm}"] = bool(w >= 8 and np.median(a) >= 2 * np.median(hb))
        out["6B"].append(row)
    A, B = pd.DataFrame(out["6A"]), pd.DataFrame(out["6B"])
    big = B[(B.n >= 32) & B.beats_normal]
    out["summary"] = {
        "6A_verdicts": {int(n): A[A.n == n].verdict.value_counts().to_dict() for n in (64, 100)},
        "6A_capped_frac": {int(n): float(A[A.n == n].capped.mean()) for n in (64, 100)},
        "6B_cells_hadamard_beats_normal_n32plus": len(big),
        "6B_beats_wide": int(big.beats_wide.sum()), "6B_beats_wide_had": int(big.beats_wide_had.sum()),
        "6B_beats_wide_first": int(big.beats_wide_first.sum()),
        "6B_specific": int((big.beats_wide & big.beats_wide_first).sum()),
        "6B_minus_within_2x": int(((B[B.n >= 32].ratio_minus >= 0.5) & (B[B.n >= 32].ratio_minus <= 2)).sum()),
        "6B_cells_n32plus": int((B.n >= 32).sum()),
        "6B_wide_ratio_range_beaten_cells": [float(big.ratio_wide.min()), float(big.ratio_wide.max())],
        "6B_wide_ratio_median_beaten_cells": float(big.ratio_wide.median()),
        "6B_wide_ratio_under10": int((big.ratio_wide < 10).sum()), "6B_wide_ratio_over100": int((big.ratio_wide > 100).sum()),
        "6B_wide_first_within_2x_n32plus": int(((B[B.n >= 32].ratio_wide_first >= 0.5) & (B[B.n >= 32].ratio_wide_first <= 2)).sum()),
        "6B_minus_within_2x_n16": int(((B[B.n == 16].ratio_minus >= 0.5) & (B[B.n == 16].ratio_minus <= 2)).sum()),
        # the pre-registered rule is per size: specific at a size if it beats wide and wide_first on every problem
        # where it beats the normal start
        "6B_per_size": {int(n): dict(cells=int(len(g)), beats_wide=int(g.beats_wide.sum()), beats_wide_had=int(g.beats_wide_had.sum()),
                                     beats_wide_first=int(g.beats_wide_first.sum()),
                                     specific=bool(len(g) > 0 and (g.beats_wide & g.beats_wide_first).all()))
                        for n, g in B[B.beats_normal].groupby("n")},
        "6B_capped_frac": {arm: {int(n): float(g.hit_cap.astype(str).str.lower().eq("true").mean()) for n, g in b6[b6.arm == arm].groupby("n_qubits")}
                           for arm in ("wide", "wide_had", "wide_first", "minus")},
    }
    json.dump(out, open(os.path.join(RES, "stage6_summary.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    print(A.round(4).to_string(index=False))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
