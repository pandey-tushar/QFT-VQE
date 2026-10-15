"""Figures, table and numbers for Stage 6C (both starts with tight tolerances) and its size extension.

Outputs: figures/fig_pair.pdf (lead example at 150 iterations and at convergence), figures/fig_iters.pdf
(iterations to the tight stop versus size), generated/table_stage6c.tex, generated/numbers_stage6c.tex.
Run after code/analyze_stage6.py and code/analyze_stage6c.py.
"""
import json, os, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from make_figures import FIG, GEN, RES, OI, label, load, primary, paired_table, select
from make_figures_followup import PROB_ORDER, FAM_KEYS, fam_color

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from common import exact_energy

SIZES = [8, 12, 16, 20, 32, 64, 100]
WORD = {8: "Eight", 12: "Twelve", 16: "Sixteen", 20: "Twenty", 32: "ThirtyTwo", 64: "SixtyFour", 100: "Hundred"}


def load6c():
    fs = [f for f in ("stage6c.csv", "stage6c_small.csv") if os.path.exists(os.path.join(RES, f))]
    d = pd.concat([pd.read_csv(os.path.join(RES, f)) for f in fs], ignore_index=True)
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    return d


def sel(f, m, dl, p):
    return f[(f.model == m) & (f.param == p) & ((f.delta.isna()) if dl is None else (f.delta == dl))]


def cell(C, m, dl, p, n):
    return C[(C.problem == label(m, dl, p, tex=False)) & (C.n == n)].iloc[0]


def fig_pair(tab, d6):
    """Top: 150 iterations (Stages 1-2). Bottom: both starts run to a stationary point (Stage 6C)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.7), sharey=True, sharex=True)
    probs = ((("TFIM", None, 0.5), r"TFIM, $h=0.5$"), (("KitaevChain", 1.0, 0.5), r"Kitaev $\Delta=1$, $\mu=0.5$ (same spectrum)"))
    for j, ((m, dl, p), name) in enumerate(probs):
        g = select(tab, m, dl, p).sort_values("n")
        ax = axes[0, j]
        ax.plot(g.n, g.med_plain, "--o", color=OI[0], mfc="white", label=r"normal start $|0\rangle^{\otimes n}$")
        ax.plot(g.n, g.med_had, "-s", color=OI[3], label=r"Hadamard start $|+\rangle^{\otimes n}$")
        ax.set_title(f"({'ab'[j]}) {name}, 150 iterations")
        last = g[g.n == 100].iloc[0]
        ax.text(0.97, 0.06, (f"Hadamard start {last.gain:,.0f}$\\times$ lower at $n=100$" if last.gain >= 2 else
                             f"no gain ({last.gain:.2f}$\\times$ at $n=100$)"), transform=ax.transAxes, ha="right", fontsize=8)
        ax = axes[1, j]
        c = sel(d6, m, dl, p).groupby(["n_qubits", "arm"]).rel_error_pct.median().unstack()
        ax.plot(c.index, c["plain"], "--o", color=OI[0], mfc="white")
        ax.plot(c.index, c["hadamard"], "-s", color=OI[3])
        ax.set_title(f"({'cd'[j]}) {name}, converged")
        r = c.loc[100, "plain"] / c.loc[100, "hadamard"]
        ax.text(0.97, 0.06, (f"Hadamard start {r:,.0f}$\\times$ lower at $n=100$" if r >= 1 else
                             f"normal start {1 / r:,.0f}$\\times$ lower at $n=100$"), transform=ax.transAxes, ha="right", fontsize=8)
        ax.set_xlabel("number of qubits $n$")
    for ax in axes.ravel():
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.minorticks_off()
        ax.set_xlim(7.2, 125); ax.set_ylim(8e-4, 30)
    for ax in axes[:, 0]:
        ax.set_ylabel("median relative error (%)")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7.5)
    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig_pair.pdf")); plt.close(fig)


def fig_iters(d6, C):
    """(a) iterations to the tight stop for both starts; (b) their ratio for each problem."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    for arm, c, ls, mk, mfc, lab in (("plain", OI[0], "--", "o", "white", "normal start"), ("hadamard", OI[3], "-", "s", None, "Hadamard start")):
        g = d6[d6.arm == arm].groupby("n_qubits").n_iter
        q = g.quantile([0.1, 0.5, 0.9]).unstack()
        ax.fill_between(q.index, q[0.1], q[0.9], color=c, alpha=0.15, lw=0)
        ax.plot(q.index, q[0.5], ls + mk, color=c, mfc=mfc, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of qubits $n$")
    ax.set_ylabel("L-BFGS-B iterations to the tight stop"); ax.set_title("(a) all problems and seeds (median, 10th–90th percentile)")
    ax.legend(loc="upper left", frameon=False)
    ax = axes[1]
    for (m, dl, p) in PROB_ORDER:
        g = C[C.problem == label(m, dl, p, tex=False)].sort_values("n")
        c = fam_color(m, dl)
        ax.plot(g.n, g.speed, "-", color=c, lw=0.8, alpha=0.7)
        for _, r in g.iterrows():
            same = 1 / 1.1 <= r.ratio <= 1.1
            ax.plot(r.n, r.speed, "o", ms=3.5, color=c, mfc=c if same else "white")
    ax.axhline(1, color="k", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of qubits $n$")
    ax.set_ylabel("iterations, normal / Hadamard"); ax.set_title("(b) each problem")
    h = [Line2D([], [], color=fam_color(*k), marker="o", lw=0.8, label=lab) for k, lab in
         zip(FAM_KEYS, ["TFIM", "Kitaev $\\Delta=1$", "Kitaev $\\Delta=0.5$"])]
    h += [Line2D([], [], color="0.4", marker="o", ls="", mfc="white", label="starts end at different answers")]
    ax.set_ylim(0.06, 400)
    ax.legend(handles=h, loc="lower right", frameon=False, fontsize=7, ncol=2)
    sizes = sorted(d6.n_qubits.unique())
    for ax in axes:
        ax.set_xticks(sizes); ax.set_xticklabels(sizes); ax.minorticks_off(); ax.set_xlim(sizes[0] / 1.15, sizes[-1] * 1.15)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, "fig_iters.pdf")); plt.close(fig)


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def fmt(r):
    return f"{r:.3f}" if r < 0.1 else (f"{r:.2f}" if r < 10 else f"{r:,.0f}")


def product_state_errors(m, dl, p, n=100):
    """Energy error (%) of the bare product states |0...0> and |+...+> (no rotations)."""
    E0 = exact_energy(m, n, p, dl)
    if m == "TFIM":                                   # -sum ZZ - h sum X
        e0, ep = -(n - 1), -p * n
    else:                                             # -(1+d)/2 sum XX - (1-d)/2 sum YY - mu sum Z
        e0, ep = -p * n, -0.5 * (1 + dl) * (n - 1)
    return 100 * abs(e0 - E0) / abs(E0), 100 * abs(ep - E0) / abs(E0)


def main():
    d = load(); tab = paired_table(primary(d))
    d6 = load6c()
    S = json.load(open(os.path.join(RES, "stage6c_summary.json")))
    C = pd.DataFrame(S["cells"]); sm = S["summary"]
    A = pd.DataFrame(json.load(open(os.path.join(RES, "stage6_summary.json")))["6A"])
    fig_pair(tab, d6); fig_iters(d6, C)
    N = {}
    N["sixCRuns"] = f"{int((d6.n_qubits >= 64).sum())}"; N["sixCRunsAll"] = f"{len(d6):,}"
    b6 = d6[d6.n_qubits >= 64]                                 # the pre-registered 440 runs
    N["sixCGradMax"] = sci(b6.grad_norm.max()); N["sixCGradMedian"] = sci(b6.grad_norm.median())
    N["sixCGradMaxAll"] = sci(d6.grad_norm.max())
    N["sixCCapped"] = int(b6.hit_cap.astype(str).str.lower().eq("true").sum())
    N["sixCCappedAll"] = int(d6.hit_cap.astype(str).str.lower().eq("true").sum())
    N["sixCStationaryAll"] = f"{int(((d6.grad_norm <= 1e-5) & ~d6.hit_cap.astype(str).str.lower().eq('true')).sum()):,}"
    N["sixCAbnormal"] = int(d6[d6.n_qubits >= 64].opt_message.str.contains("ABNORMAL").sum())
    sym = {"catches up": r"\,\textsc{c}", "partial": r"\,\textsc{p}", "does not catch up": r"\,\textbf{\textsc{n}}"}
    for n in (64, 100):
        w = WORD[n]; g = C[C.n == n]
        N["sixC" + w + "C"] = int((g.verdict == "catches up").sum()); N["sixC" + w + "P"] = int((g.verdict == "partial").sum())
        N["sixC" + w + "N"] = int((g.verdict == "does not catch up").sum())
        same = g[(g.ratio <= 1.1) & (g.ratio >= 1 / 1.1)]
        N["sixCSame" + w] = len(same)
        sp = lambda x: f"{x:.1f}" if x < 10 else f"{x:.0f}"
        N["sixCSpeedSameMin" + w] = sp(same.speed.min()); N["sixCSpeedSameMax" + w] = sp(same.speed.max())
        N["sixCItHad" + w] = f"{sm['iters_hadamard_pooled_median'][str(n)]:,.0f}"
        N["sixCItNormal" + w] = f"{sm['iters_normal_pooled_median'][str(n)]:,.0f}"
        a = A[A.n == n].set_index("problem").verdict
        flipped = [p for p in g.problem if a[p] == "does not catch up" and g.set_index("problem").verdict[p] == "catches up"]
        N["sixCFlipped" + w] = len(flipped); print(n, "6A 'does not' -> 6C 'catches up':", flipped)
        tf = cell(C, "TFIM", None, 0.5, n); ki = cell(C, "KitaevChain", 1.0, 0.5, n)
        N["sixCTfBetter" + w] = f"{1 / tf.ratio:.0f}"; N["sixCKiRatio" + w] = f"{ki.ratio:,.0f}"
        N["sixCKiReach" + w] = int(ki.reach); N["sixCTfSeeds" + w] = int(tf.normal_better)
        N["sixCWorseSeeds" + w] = int(g.worse_minima.sum())
    tf = cell(C, "TFIM", None, 0.5, 100); ki = cell(C, "KitaevChain", 1.0, 0.5, 100)
    N["sixCTfNormal"] = f"{tf.med_normal:.4f}"; N["sixCTfHad"] = f"{tf.med_hadamard:.3f}"
    N["sixCKiNormal"] = f"{ki.med_normal:.2f}"; N["sixCKiHad"] = f"{ki.med_hadamard:.4f}"
    N["sixCTfItNormal"] = f"{tf.iters_normal:,.0f}"; N["sixCTfItHad"] = f"{tf.iters_hadamard:,.0f}"
    N["sixCKiItNormal"] = f"{ki.iters_normal:,.0f}"; N["sixCKiItHad"] = f"{ki.iters_hadamard:,.0f}"
    big = C[C.n >= 64]
    no = big[big.verdict == "does not catch up"]
    N["sixCNoMin"] = f"{no.ratio.min():.1f}"; N["sixCNoMax"] = f"{no.ratio.max():,.0f}"
    N["sixCNoProblems"] = no.problem.nunique()
    N["sixCNoWorseSeeds"] = int(no.worse_minima.sum()); N["sixCNoSeeds"] = 10 * len(no)
    pa = big[big.verdict == "partial"]
    N["sixCPartialMin"] = f"{pa.ratio.min():.2f}"; N["sixCPartialMax"] = f"{pa.ratio.max():.2f}"
    N["sixCSpeedAllMin"] = f"{big.speed.min():.1f}"; N["sixCSpeedAllMax"] = f"{big.speed.max():.0f}"
    N["sixCHundredSpeedMin"] = f"{big[big.n == 100].speed.min():.1f}"; N["sixCHundredSpeedMax"] = f"{big[big.n == 100].speed.max():.0f}"
    w = big.pivot(index="problem", columns="n", values="speed")
    N["sixCSpeedGrowsBig"] = int((w[100] > w[64]).sum())
    N["sixCSpeedGrowsFactorMin"] = f"{(w[100] / w[64]).min():.1f}"; N["sixCSpeedGrowsFactorMax"] = f"{(w[100] / w[64]).max():.1f}"
    fe = d6[d6.n_qubits >= 64].groupby(["model", "param", d6.delta.fillna(-1), "n_qubits", "arm"]).n_fev.median().unstack()
    N["sixCFevMin"] = f"{(fe.plain / fe.hadamard).min():.1f}"; N["sixCFevMax"] = f"{(fe.plain / fe.hadamard).max():.0f}"
    mixed = big[(big.verdict == "catches up") & (big.worse_minima > 0)]
    print("catch-up cells with some seeds at a worse stationary point:\n", mixed[["problem", "n", "reach", "worse_minima"]].to_string(index=False))
    # bare product states (no rotations): which one is closer to the ground state?
    for key, (m, dl, p) in (("Tf", ("TFIM", None, 0.5)), ("Ki", ("KitaevChain", 1.0, 0.5)),
                            ("KiTwoA", ("KitaevChain", 1.0, 2.0)), ("KiTwoB", ("KitaevChain", 0.5, 2.0))):
        e0, ep = product_state_errors(m, dl, p)
        N["prodZero" + key] = f"{e0:.0f}"; N["prodPlus" + key] = f"{ep:.0f}"
    print("bare product-state energy errors at n=100 (|0..0>, |+..+>):")
    for (m, dl, p) in PROB_ORDER:
        e0, ep = product_state_errors(m, dl, p); c = cell(C, m, dl, p, 100)
        print(f"  {label(m, dl, p, tex=False):22s} {e0:6.1f} {ep:6.1f}   r_c = {c.ratio:.3g}")
    # size extension
    sizes = sorted(C.n.unique())
    N["sixCSizes"] = len(sizes)
    if "speed_growth" in sm:
        G = pd.DataFrame(sm["speed_growth"]).T
        N["sixCGrowCount"] = int(sm["speed_grows_count"]); N["sixCSlopeMin"] = f"{G.slope.min():.2f}"; N["sixCSlopeMax"] = f"{G.slope.max():.2f}"
        N["sixCSlopeMedian"] = f"{G.slope.median():.2f}"
        for n in sizes:
            g = C[C.n == n]; wd = WORD[n]
            N["sixCExt" + wd + "C"] = int((g.verdict == "catches up").sum()); N["sixCExt" + wd + "P"] = int((g.verdict == "partial").sum())
            N["sixCExt" + wd + "N"] = int((g.verdict == "does not catch up").sum())
            N["sixCExtSpeedMedian" + wd] = f"{g.speed.median():.1f}"
            N["sixCExtItHad" + wd] = f"{sm['iters_hadamard_pooled_median'][str(n)]:,.0f}"
            N["sixCExtItNormal" + wd] = f"{sm['iters_normal_pooled_median'][str(n)]:,.0f}"
        print(G.round(3).to_string())
        N["sixCSixteenSpeedMin"] = f"{G.s16.min():.1f}"; N["sixCSixteenSpeedMax"] = f"{G.s16.max():.0f}"
        # pooled iteration counts: log-log slope over n = 16..100
        for arm, key in (("plain", "Normal"), ("hadamard", "Had")):
            q = d6[(d6.arm == arm) & (d6.n_qubits >= 16)].groupby("n_qubits").n_iter.median()
            N["sixCPooledSlope" + key] = f"{np.polyfit(np.log(q.index), np.log(q.values), 1)[0]:.2f}"
        hq = d6[d6.arm == "hadamard"].groupby("n_qubits").n_iter.median(); nq = d6[d6.arm == "plain"].groupby("n_qubits").n_iter.median()
        N["sixCItHadLo"] = f"{hq.min():,.0f}"; N["sixCItHadHi"] = f"{hq.max():,.0f}"
        N["sixCItNormalLo"] = f"{nq.min():,.0f}"; N["sixCItNormalHi"] = f"{nq.max():,.0f}"
        N["sixCItNormalPerQubit"] = f"{(nq[nq.index >= 16] / nq.index[nq.index >= 16]).mean():.0f}"
        # the key pair across sizes
        tfr = C[C.problem == "TFIM h=0.5"].set_index("n").ratio; kir = C[C.problem == "Kitaev d=1 mu=0.5"].set_index("n").ratio
        N["sixCTfBetterTwelve"] = f"{1 / tfr[12]:.1f}"; N["sixCTfRatioEight"] = f"{tfr[8]:.2f}"
        N["sixCKiRatioSmallMax"] = f"{kir[kir.index <= 16].max():.2f}"; N["sixCKiRatioTwenty"] = f"{kir[20]:,.0f}"
        N["sixCKiRatioMax"] = f"{kir.max():,.0f}"
        small = C[C.n <= 16]
        N["sixCSmallNo"] = int((small.verdict == "does not catch up").sum()); N["sixCSmallRatioMax"] = f"{small.ratio.max():.2f}"
        print("first size with 'does not catch up':", C[C.verdict == "does not catch up"].groupby("problem").n.min().to_dict())
        print("cells with s < 1:", C[C.speed < 1][["problem", "n", "speed"]].round(2).values.tolist())
        # checks added after the independent review of the Stage-6C text
        sl = {p_: np.polyfit(np.log(g[g.n <= 32].n), np.log(g[g.n <= 32].speed), 1)[0] for p_, g in C.groupby("problem")}
        N["sixCSmallSlopePos"] = int(sum(v > 0 for v in sl.values()))            # sizes run after the rule was fixed
        print("slope over 8..32 not positive:", [k for k, v in sl.items() if v <= 0])
        for key, prob in (("KiTwoA", "Kitaev d=1 mu=2"), ("KiTwoB", "Kitaev d=0.5 mu=2")):
            g = C[C.problem == prob].set_index("n").speed
            N["sixCSpeed" + key + "Eight"] = f"{g[8]:.1f}"; N["sixCSpeed" + key + "ThirtyTwo"] = f"{g[32]:.1f}"
        N["sixCSoonerBig"] = int((C[C.n >= 20].speed > 1).sum()); N["sixCSoonerBigTotal"] = int((C.n >= 20).sum())
        N["sixCSoonerSmall"] = int((C[C.n <= 16].speed > 1).sum()); N["sixCSoonerSmallTotal"] = int((C.n <= 16).sum())
        hh = d6[(d6.arm == "hadamard") & (d6.n_qubits >= 12)]
        N["sixCHadWithin"] = f"{100 * (hh.err_150 <= 1.1 * hh.rel_error_pct).mean():.0f}"
        samep = set(big[(big.ratio <= 1.1) & (big.ratio >= 1 / 1.1)].problem)
        pl = d6[(d6.arm == "plain") & (d6.n_qubits >= 64)].copy()
        pl["problem"] = [label(m_, None if pd.isna(dl_) else dl_, p_, tex=False) for m_, dl_, p_ in zip(pl.model, pl.delta, pl.param)]
        pl = pl[pl.problem.isin(samep)]
        N["sixCNormalWithin"] = f"{100 * (pl.err_1000 <= 1.1 * pl.rel_error_pct).mean():.0f}"
        def ratios(m_, dl_, p_, n_):
            g = sel(d6[d6.n_qubits == n_], m_, dl_, p_)
            a_ = g[g.arm == "plain"].set_index("seed").rel_error_pct; h_ = g[g.arm == "hadamard"].set_index("seed").rel_error_pct
            return (a_ / h_.reindex(a_.index))
        r15 = ratios("TFIM", None, 1.5, 100); r3 = ratios("TFIM", None, 3.0, 100)
        N["sixCWorseTfA"] = int((r15 >= 2).sum()); N["sixCWorseTfARatio"] = f"{r15[r15 >= 2].median():.0f}"
        N["sixCWorseTfB"] = int((r3 >= 2).sum()); N["sixCWorseTfBMin"] = f"{r3[r3 >= 2].min():,.0f}"; N["sixCWorseTfBMax"] = f"{r3[r3 >= 2].max():,.0f}"
        same100 = big[(big.n == 100) & (big.ratio <= 1.1) & (big.ratio >= 1 / 1.1)]
        N["sixCSameWorseSeeds"] = int(same100.worse_minima.sum()); N["sixCSameSeeds"] = 10 * len(same100)
        N["sixCSameWorseSeedsSixtyFour"] = int(big[(big.n == 64) & (big.ratio <= 1.1) & (big.ratio >= 1 / 1.1)].worse_minima.sum())
        for n_, wd in ((64, "SixtyFour"), (100, "Hundred")):
            g = sel(d6[(d6.n_qubits == n_) & (d6.arm == "hadamard")], "TFIM", None, 0.5)
            N["sixCTfHadSlow" + wd] = int((g.n_iter > 1000).sum())
        ab = d6[d6.opt_message.str.contains("ABNORMAL")]
        N["sixCAbnormalAll"] = len(ab); N["sixCAbnormalGrad"] = sci(ab.grad_norm.max())
        kd = cell(C, "KitaevChain", 0.5, 0.5, 100); N["sixCKdRatioHundred"] = f"{kd.ratio:.0f}"
        N["pairKdGain"] = f"{select(tab, 'KitaevChain', 0.5, 0.5).set_index('n').gain[100]:.1f}"
        a_ = cell(C, "TFIM", None, 0.5, 100).med_normal; b_ = cell(C, "KitaevChain", 1.0, 0.5, 100).med_hadamard
        a2 = cell(C, "TFIM", None, 0.5, 64).med_normal; b2 = cell(C, "KitaevChain", 1.0, 0.5, 64).med_hadamard
        N["sixCBestDiffMax"] = f"{100 * max(abs(a_ / b_ - 1), abs(a2 / b2 - 1)):.1f}"
    # table: 6A (default tolerances) next to 6C (tight tolerances)
    lines = [r"\begin{tabular}{@{}l rr r r r | rr r r r@{}}", r"\toprule",
             r" & \multicolumn{5}{c|}{$n=64$} & \multicolumn{5}{c}{$n=100$}\\",
             r"Problem & $r_{5000}$ & $r_{\mathrm c}$ & reach & iter. & $s$ & $r_{5000}$ & $r_{\mathrm c}$ & reach & iter. & $s$\\", r"\midrule"]
    for (m, dl, p) in PROB_ORDER:
        cs = []
        for n in (64, 100):
            c = cell(C, m, dl, p, n); a = A[(A.problem == c.problem) & (A.n == n)].iloc[0]
            cs += [fmt(a.ratio) + sym[a.verdict], fmt(c.ratio) + sym[c.verdict], f"{c.reach}",
                   f"{c.iters_normal:,.0f}/{c.iters_hadamard:,.0f}", f"{c.speed:.0f}" if c.speed >= 10 else f"{c.speed:.1f}"]
        lines.append(label(m, dl, p) + " & " + " & ".join(cs) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_stage6c.tex"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(GEN, "numbers_stage6c.tex"), "w") as fh:
        for k, v in N.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in N.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
