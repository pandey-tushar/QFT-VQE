"""Analyse Stage 1 (statevector) and Stage 2 (exact MPS) results.

Writes ../results/summary_table.csv, ../results/summary.json and figures in ../figures/.
Success rule (fixed before the runs): at a given (problem, n) the Hadamard start counts
as better if it wins in at least 8 of 10 seeds AND its median error is at least 2x lower.
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROBLEMS, problem_label

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")


def load():
    parts = []
    for f in ("stage1_statevector.csv", "stage2_mps.csv"):
        p = os.path.join(RES, f)
        if os.path.exists(p):
            parts.append(pd.read_csv(p))
    d = pd.concat(parts, ignore_index=True)
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    d["problem"] = [problem_label(m, p, None if np.isnan(dl) else dl)
                    for m, p, dl in zip(d.model, d.param, d.delta)]
    return d


def tie(a, b):
    return np.abs(a - b) <= np.maximum(1e-9, 0.01 * np.minimum(a, b))


def paired(d):
    rows = []
    main = d[d.max_iter == 150]
    # Stage 1 is the primary source up to 20 qubits; Stage 2 above that.
    for (stage, prob, n), g in main.groupby(["stage", "problem", "n_qubits"]):
        p = g.pivot_table(index="seed", columns="arm", values="rel_error_pct")
        if not {"plain", "hadamard"} <= set(p.columns):
            continue
        p = p.dropna(subset=["plain", "hadamard"])
        a, b = p["plain"].values, p["hadamard"].values
        t = tie(a, b)
        wins, losses = int(((b < a) & ~t).sum()), int(((b > a) & ~t).sum())
        ma, mb = float(np.median(a)), float(np.median(b))
        cap = g[g.arm == "plain"].hit_cap.astype(str).str.lower().eq("true").mean()
        rows.append(dict(stage=stage, problem=prob, n_qubits=n, seeds=len(p),
                         median_plain=ma, median_hadamard=mb,
                         ratio=ma / mb if mb > 0 else np.inf,
                         hadamard_wins=wins, hadamard_losses=losses, ties=int(t.sum()),
                         plain_hit_cap_frac=float(cap),
                         passes_rule=bool(len(p) == 10 and wins >= 8 and ma >= 2 * mb)))
    return pd.DataFrame(rows)


def checks(d):
    out = {}
    s1 = d[d.stage == "S1"]
    # check 1: AQFT2Frac-Before must equal Hadamard start (n = 8)
    c1 = s1[(s1.n_qubits == 8) & s1.arm.isin(["hadamard", "aqft2frac_before"])].pivot_table(
        index=["problem", "seed"], columns="arm", values="final_energy").dropna()
    if len(c1):
        out["check1_pairs"] = len(c1)
        out["check1_max_abs_energy_diff"] = float((c1.hadamard - c1.aqft2frac_before).abs().max())
    # check 2: does the normal start catch up with 1000 iterations?
    rows = []
    for (prob, n), g in s1[s1.n_qubits.isin([12, 16])].groupby(["problem", "n_qubits"]):
        p1000 = g[(g.arm == "plain") & (g.max_iter == 1000)].set_index("seed").rel_error_pct
        h150 = g[(g.arm == "hadamard") & (g.max_iter == 150)].set_index("seed").rel_error_pct
        p150 = g[(g.arm == "plain") & (g.max_iter == 150)].set_index("seed").rel_error_pct
        idx = p1000.index.intersection(h150.index).intersection(p150.index)
        if len(idx) == 0:
            continue
        rows.append(dict(problem=prob, n_qubits=n, seeds=len(idx),
                         median_plain150=float(p150[idx].median()),
                         median_plain1000=float(p1000[idx].median()),
                         median_hadamard150=float(h150[idx].median()),
                         hadamard150_beats_plain1000=int(((h150[idx] < p1000[idx]) &
                                                          ~tie(h150[idx], p1000[idx])).sum())))
    out["check2"] = rows
    # overlap: Stage 1 statevector vs Stage 2 MPS at n = 16, 20 (same seeds and starts)
    k = ["model", "param", "delta", "n_qubits", "arm", "seed", "max_iter"]
    a = d[d.stage == "S1"].copy(); b = d[d.stage == "S2"].copy()
    for x in (a, b):
        x["delta"] = x["delta"].fillna(-1)
    m = a.merge(b, on=k, suffixes=("_sv", "_mps"))
    if len(m):
        conv = m[m.hit_cap_sv.astype(str).str.lower().eq("false") &
                 m.hit_cap_mps.astype(str).str.lower().eq("false")]
        out["overlap_runs"] = len(m)
        out["overlap_converged_runs"] = len(conv)
        out["overlap_converged_max_rel_error_diff_pct_points"] = float(
            (conv.rel_error_pct_sv - conv.rel_error_pct_mps).abs().max()) if len(conv) else None
        out["overlap_all_median_abs_diff_pct_points"] = float(
            (m.rel_error_pct_sv - m.rel_error_pct_mps).abs().median())
    return out


def primary(tab):
    """Statevector (Stage 1) up to 16 qubits, exact MPS (Stage 2) from 20 qubits."""
    return tab[((tab.stage == "S1") & (tab.n_qubits <= 16)) | ((tab.stage == "S2") & (tab.n_qubits >= 20))]


def figure_iterations(d):
    m = d[(d.max_iter == 150) & d.arm.isin(["plain", "hadamard"])]
    m = m[((m.stage == "S1") & (m.n_qubits <= 16)) | ((m.stage == "S2") & (m.n_qubits >= 20))]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for arm, lab, st in (("plain", "normal start", "o--"), ("hadamard", "Hadamard start", "s-")):
        g = m[m.arm == arm].groupby("n_qubits").n_iter
        ax.plot(g.median().index, g.median().values, st, label=f"{lab} (median)")
        ax.fill_between(g.quantile(0.1).index, g.quantile(0.1).values, g.quantile(0.9).values, alpha=0.15)
    ax.axhline(150, color="k", ls=":", label="iteration limit (150)")
    ax.set_xscale("log"); ax.set_xticks([8, 12, 16, 20, 32, 64, 100]); ax.set_xticklabels([8, 12, 16, 20, 32, 64, 100])
    ax.set_xlabel("qubits"); ax.set_ylabel("L-BFGS-B iterations used"); ax.grid(alpha=0.3)
    ax.set_title("Iterations needed (all 11 problems x 10 seeds; band = 10th-90th percentile)")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "F3_iterations_vs_qubits.png"), dpi=150); plt.close(fig)


def figure_check2(ch):
    c = pd.DataFrame(ch["check2"])
    if c.empty:
        return
    c["n_qubits"] = c.n_qubits.astype(int)
    c = c[c.n_qubits == 16].sort_values("problem")
    x = np.arange(len(c)); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - w, c.median_plain150, w, label="normal start, 150 iterations")
    ax.bar(x, c.median_plain1000, w, label="normal start, 1000 iterations")
    ax.bar(x + w, c.median_hadamard150, w, label="Hadamard start, 150 iterations")
    ax.set_xticks(x); ax.set_xticklabels(c.problem, rotation=30, ha="right", fontsize=8)
    ax.set_yscale("log"); ax.set_ylabel("median relative error (%)"); ax.grid(alpha=0.3, axis="y")
    ax.set_title("Check 2 at 16 qubits: does the normal start catch up with 6.7x more iterations?")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "F4_check2_16q.png"), dpi=150); plt.close(fig)


def figures(tab):
    os.makedirs(FIG, exist_ok=True)
    fams = [("TFIM", "TFIM (h)"), ("Kitaev d=1 ", "KitaevChain t=Δ=1 (μ)"),
            ("Kitaev d=0.5", "KitaevChain Δ=0.5 (μ)")]
    t = primary(tab)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True)
    for ax, (key, title) in zip(axes, fams):
        sub = t[t.problem.str.startswith(key)]
        for i, (prob, g) in enumerate(sub.groupby("problem")):
            g = g.sort_values("n_qubits"); c = f"C{i}"
            lab = prob.split(" ")[-1]
            ax.plot(g.n_qubits, g.median_plain, "o--", color=c, alpha=0.6, label=f"{lab} normal")
            ax.plot(g.n_qubits, g.median_hadamard, "s-", color=c, label=f"{lab} Hadamard")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title)
        ax.set_xticks([8, 12, 16, 20, 32, 64, 100]); ax.set_xticklabels([8, 12, 16, 20, 32, 64, 100])
        ax.set_xlabel("qubits"); ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    axes[0].set_ylabel("median relative error (%) over 10 seeds")
    fig.suptitle("Normal start (dashed) vs Hadamard start (solid); RealAmplitudes, L-BFGS-B, 150 iterations")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F1_error_vs_qubits.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (prob, g) in enumerate(t.groupby("problem")):
        g = g.sort_values("n_qubits")
        ax.plot(g.n_qubits, g.ratio, "o-", label=prob)
    ax.axhline(2, color="k", ls=":", label="2x (success threshold)"); ax.axhline(1, color="grey", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("qubits")
    ax.set_xticks([8, 12, 16, 20, 32, 64, 100]); ax.set_xticklabels([8, 12, 16, 20, 32, 64, 100])
    ax.set_ylabel("median error: normal / Hadamard"); ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, ncol=2); ax.set_title("How many times lower the error is with the Hadamard start")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F2_gain_vs_qubits.png"), dpi=150); plt.close(fig)


def main():
    d = load()
    tab = paired(d)
    tab.sort_values(["problem", "n_qubits", "stage"]).to_csv(os.path.join(RES, "summary_table.csv"), index=False)
    ch = checks(d)
    json.dump({"runs": {s: int((d.stage == s).sum()) for s in ("S1", "S2")}, "checks": ch,
               "rule_passed": int(tab.passes_rule.sum()), "rule_cells": len(tab)},
              open(os.path.join(RES, "summary.json"), "w"), indent=1, default=int)
    figures(tab)
    figure_iterations(d)
    figure_check2(ch)
    pt = primary(tab)
    print("\nSuccess rule passed (statevector <=16 q, MPS >=20 q):")
    print(pt.pivot_table(index="problem", columns="n_qubits", values="passes_rule", aggfunc="first")
          .replace({True: "PASS", False: "-"}).to_string())
    print("passes per size:", pt.groupby("n_qubits").passes_rule.sum().to_dict(), "of 11")
    pd.set_option("display.width", 220)
    print(tab.sort_values(["problem", "n_qubits", "stage"]).round(5).to_string(index=False))
    print(json.dumps(ch, indent=1, default=str))


if __name__ == "__main__":
    main()
