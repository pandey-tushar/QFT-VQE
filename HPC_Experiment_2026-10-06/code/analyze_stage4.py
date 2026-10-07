"""Stage 4 analysis: the four pre-registered questions and the compression-accuracy study.

Input: ../results/stage4_depth.csv (ERROR rows dropped; every key has a successful row),
       ../results/stage4_accuracy.csv.
Output: ../results/stage4_summary.json and printed tables.
Errors are always the TRUE circuit error (E_true; compressed runs re-evaluated exactly).
Rules (README, fixed before the results): 5 seeds per cell.
 Q1 depth: L = 4 or 6 has a median error >= 2x lower than L = 2 (same start, exact runs).
 Q2 Hadamard start with depth (exact arms only, per amendment 3): wins >= 4/5 seeds and
    median >= 2x lower.
 Q3 compressed VQE at L = 6: median true error within a factor 1.1 of the exact arm
    ("matches") -- judged separately for each start.
 Q4 beyond exact cost: L = 8 (svd chi = 32) median >= 2x lower than L = 6 exact (each start).
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def label(m, p, d):
    return f"TFIM h={p:g}" if m == "TFIM" else f"Kitaev d={d:g} mu={p:g}"


def tie(a, b):
    return np.abs(a - b) <= np.maximum(1e-9, 0.01 * np.minimum(a, b))


def load():
    d = pd.read_csv(os.path.join(RES, "stage4_depth.csv"))
    d = d[~d.opt_message.astype(str).str.startswith("ERROR")].drop_duplicates("run_key", keep="last")
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    d["problem"] = [label(m, p, x) for m, p, x in zip(d.model, d.param, d.delta)]
    d["arm_cfg"] = d.method + d.chi.fillna(0).astype(int).astype(str).replace("0", "")
    return d


def cell(d, problem, n, L, arm, cfg):
    g = d[(d.problem == problem) & (d.n_qubits == n) & (d.layers == L) & (d.arm == arm) & (d.arm_cfg == cfg)]
    return g.set_index("seed").rel_error_pct.sort_index()


def main():
    d = load()
    probs = sorted(d.problem.unique())
    out = {"Q1": [], "Q2": [], "Q3": [], "Q4": []}
    for prob in probs:
        for n in (32, 100):
            for arm in ("plain", "hadamard"):
                e2 = cell(d, prob, n, 2, arm, "exact")
                for L in (4, 6):
                    eL = cell(d, prob, n, L, arm, "exact")
                    out["Q1"].append(dict(problem=prob, n=n, start=arm, L=L, med_L2=e2.median(),
                                          med_L=eL.median(), gain=e2.median() / eL.median(),
                                          deeper_better=bool(e2.median() >= 2 * eL.median())))
                # Q3 compressed vs exact at L = 6
                ex6 = cell(d, prob, n, 6, arm, "exact")
                for cfg in ("svd16", "svd32", "cutoff64"):
                    c = cell(d, prob, n, 6, arm, cfg)
                    r = c.median() / ex6.median()
                    out["Q3"].append(dict(problem=prob, n=n, start=arm, setting=cfg,
                                          med_exact=ex6.median(), med_comp=c.median(), ratio=r,
                                          verdict="matches" if r <= 1.1 else ("better" if r < 1 / 1.1 else "worse")))
                # Q4 L = 8 compressed vs L = 6 exact
                e8 = cell(d, prob, n, 8, arm, "svd32")
                out["Q4"].append(dict(problem=prob, n=n, start=arm, med_L6_exact=ex6.median(),
                                      med_L8_svd32=e8.median(), gain=ex6.median() / e8.median(),
                                      L8_better=bool(ex6.median() >= 2 * e8.median())))
            # Q2 Hadamard vs normal per depth (exact only)
            for L in (2, 4, 6):
                a = cell(d, prob, n, L, "plain", "exact"); b = cell(d, prob, n, L, "hadamard", "exact")
                idx = a.index.intersection(b.index)
                a, b = a[idx], b[idx]
                t = tie(a.values, b.values)
                w = int(((b.values < a.values) & ~t).sum())
                out["Q2"].append(dict(problem=prob, n=n, L=L, med_normal=a.median(), med_hadamard=b.median(),
                                      gain=a.median() / b.median(), hadamard_wins=w, seeds=len(idx),
                                      passes=bool(w >= 4 and a.median() >= 2 * b.median())))
    # Part A: compression accuracy
    acc = pd.read_csv(os.path.join(RES, "stage4_accuracy.csv"))
    acc["setting"] = np.where(acc.method == "cutoff", "cutoff eps=" + acc.eps.astype(str),
                              acc.method + " chi=" + acc.chi.astype(str))
    A = (acc.groupby(["n_qubits", "layers", "angles", "arm", "setting"])
         .agg(med_energy_err=("energy_rel_err", "median"), med_infid=("infidelity", "median"),
              mean_bond=("mean_bond", "median"), time_s=("time_s", "median")).reset_index())
    out["A"] = A.to_dict("records")
    json.dump(out, open(os.path.join(RES, "stage4_summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    for k in ("Q1", "Q2", "Q3", "Q4"):
        print(f"\n===== {k}"); print(pd.DataFrame(out[k]).round(5).to_string(index=False))
    print("\n===== Part A (median over problems/seeds), start + optimised angles")
    piv = A[A.angles.isin(["start", "optimised"])].pivot_table(
        index=["n_qubits", "layers", "angles", "arm"], columns="setting", values="med_energy_err")
    print(piv.applymap(lambda x: f"{x:.1e}").to_string())


if __name__ == "__main__":
    main()
