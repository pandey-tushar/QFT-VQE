"""Stage 5A analysis (rings): pre-registered success rule per (problem, n) and the Check-2
rule for the 1000-iteration normal start at n = 32, 100; plus a ring-vs-open comparison at
n = 100 (open chain: Stage 2). Writes ../results/stage5_summary.json."""
import json, os
import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def prob(m, p, d):
    return f"TFIM h={p:g}" if m == "TFIM" else f"Kitaev d={d:g} mu={p:g}"


def tie(a, b):
    return np.abs(a - b) <= np.maximum(1e-9, 0.01 * np.minimum(a, b))


def main():
    r = pd.read_csv(os.path.join(RES, "stage5_ring.csv"))
    r = r[~r.opt_message.astype(str).str.startswith("ERROR")].copy()
    r["delta"] = pd.to_numeric(r["delta"], errors="coerce")
    r["problem"] = [prob(m, p, d) for m, p, d in zip(r.model, r.param, r.delta)]
    rule = []
    for (pr, n), g in r[r.max_iter == 150].groupby(["problem", "n_qubits"]):
        p = g.pivot_table(index="seed", columns="arm", values="rel_error_pct").dropna()
        a, b = p["plain"].values, p["hadamard"].values
        w = int(((b < a) & ~tie(a, b)).sum())
        rule.append(dict(problem=pr, n=int(n), med_normal=float(np.median(a)), med_hadamard=float(np.median(b)),
                         gain=float(np.median(a) / np.median(b)), hadamard_wins=w,
                         passes=bool(len(p) == 10 and w >= 8 and np.median(a) >= 2 * np.median(b))))
    chk = []
    for (pr, n), g in r[r.n_qubits.isin([32, 100])].groupby(["problem", "n_qubits"]):
        p1000 = g[(g.arm == "plain") & (g.max_iter == 1000)]
        h150 = g[(g.arm == "hadamard") & (g.max_iter == 150)]
        ratio = p1000.rel_error_pct.median() / h150.rel_error_pct.median()
        chk.append(dict(problem=pr, n=int(n), med_normal1000=float(p1000.rel_error_pct.median()),
                        med_hadamard150=float(h150.rel_error_pct.median()), ratio=float(ratio),
                        verdict="catches up" if ratio <= 1.1 else ("does not catch up" if ratio >= 2 else "partial"),
                        normal1000_capped=float((p1000.n_iter >= 1000).mean())))
    s2 = pd.read_csv(os.path.join(RES, "stage2_mps.csv"))
    s2["delta"] = pd.to_numeric(s2["delta"], errors="coerce")
    s2["problem"] = [prob(m, p, d) for m, p, d in zip(s2.model, s2.param, s2.delta)]
    o = s2[s2.n_qubits == 100].groupby(["problem", "arm"]).rel_error_pct.median().unstack()
    q = r[(r.n_qubits == 100) & (r.max_iter == 150)].groupby(["problem", "arm"]).rel_error_pct.median().unstack()
    cmp_ = pd.concat({"open": o, "ring": q}, axis=1)
    cmp_.columns = [f"{a}_{b}" for a, b in cmp_.columns]
    out = {"rule": rule, "check2": chk, "ring_vs_open_n100": cmp_.reset_index().to_dict("records"),
           "passes_per_n": pd.DataFrame(rule).groupby("n").passes.sum().astype(int).to_dict()}
    json.dump(out, open(os.path.join(RES, "stage5_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(out["passes_per_n"]))
    print(pd.DataFrame(chk).groupby("n").verdict.value_counts().unstack(fill_value=0))


if __name__ == "__main__":
    main()
