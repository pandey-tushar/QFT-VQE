"""Numbers, tables and figures that the combined paper adds to the large-scale report.

Reads only result files of the HPC experiment (no new runs) and writes into ../shared:
  generated/numbers_paper.tex       macros: paired tests, bootstrap intervals, wall time, reversed-ladder iterations
  generated/table_reverse_iters.tex reversed-ladder check at n = 12 with errors and iterations
  generated/table_key100.tex        compact table at n = 100 (fixed-budget gain, converged ratio, speed, verdict)
  figures/fig_speed_answer.pdf      (a) fixed-budget gain vs converged ratio, (b) per-seed final errors at n = 100
  figures/fig_pair_paper.pdf        the key pair at 150 iterations and at convergence (labels as in the paper)
Statistics fixed before computing (PLAN.md 5.4): two-sided exact sign test per cell on seed-paired errors, ties
(|a-b| <= max(1e-9, 1 % of the smaller)) dropped; Holm correction across the 11 problems within each size;
paired bootstrap (10,000 resamples, numpy seed 2026) for the 95 % interval of the median ratio.
Run: python make_paper_numbers.py
"""
import json, os, sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(HERE, "..", "..", "HPC_Experiment_2026-10-06", "report")
sys.path.insert(0, REP)
from make_figures import RES, OI, label, load, primary, paired_table, select, tie   # noqa: E402
from make_figures_followup import PROB_ORDER, FAM_KEYS, fam_color                   # noqa: E402

SH = os.path.join(HERE, "..", "shared")
GEN, FIG = os.path.join(SH, "generated"), os.path.join(SH, "figures")
WORD = {12: "Twelve", 16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour", 100: "Hundred"}
RNG = np.random.default_rng(2026)


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def sign_test(a, b):
    """Two-sided exact sign test on paired errors a (normal) vs b (Hadamard); ties dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = tie(a, b); w = int(((b < a) & ~t).sum()); l = int(((b > a) & ~t).sum())
    return (binomtest(w, w + l, 0.5).pvalue if w + l else 1.0), w, l


def boot_ci(a, b, reps=10000):
    a, b = np.asarray(a, float), np.asarray(b, float); k = len(a)
    idx = RNG.integers(0, k, size=(reps, k))
    r = np.median(a[idx], axis=1) / np.median(b[idx], axis=1)
    return np.percentile(r, [2.5, 97.5])


def load6c():
    fs = [os.path.join(RES, f) for f in ("stage6c.csv", "stage6c_small.csv")]
    d = pd.concat([pd.read_csv(f) for f in fs if os.path.exists(f)], ignore_index=True)
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    return d


def sel(f, m, dl, p, ncol="n_qubits"):
    return f[(f.model == m) & (f.param == p) & ((f.delta.isna()) if dl is None else (f.delta == dl))]


def pairs(f, m, dl, p, n, ncol="n_qubits", val="rel_error_pct"):
    g = sel(f, m, dl, p)
    g = g[g[ncol] == n]
    q = g.pivot_table(index="seed", columns="arm", values=val).dropna()
    return q["plain"].values, q["hadamard"].values


def main():
    N = {}
    d = load(); p = primary(d); tab = paired_table(p)
    d6 = load6c()
    S = json.load(open(os.path.join(RES, "stage6c_summary.json")))
    C = pd.DataFrame(S["cells"])
    # ---------------- fixed budget (150 iterations): sign tests, Holm within size, all-cells Holm
    allp = []
    for n in (32, 64, 100):
        ps, ws = [], []
        for (m, dl, pr) in PROB_ORDER:
            g = p[(p.max_iter == 150) & (p.n_qubits == n)]
            g = sel(g, m, dl, pr).pivot_table(index="seed", columns="arm", values="rel_error_pct").dropna()
            pv, w, l = sign_test(g["plain"], g["hadamard"]); ps.append(pv); ws.append((w, l))
        adj = holm(ps); allp += ps
        N["statFB" + WORD[n] + "Reject"] = int((adj < 0.05).sum())
        N["statFB" + WORD[n] + "MinP"] = f"{min(ps):.1e}".replace("e-0", r"\times10^{-") + "}"
    N["statFBAllReject"] = int((holm(allp) < 0.05).sum()); N["statFBAllCells"] = len(allp)
    # bootstrap CI of the median gain at n = 100 (fixed budget), min lower bound over cells meeting the rule
    lows = []
    for (m, dl, pr) in PROB_ORDER:
        g = sel(p[(p.max_iter == 150) & (p.n_qubits == 100)], m, dl, pr).pivot_table(index="seed", columns="arm", values="rel_error_pct").dropna()
        lo, hi = boot_ci(g["plain"], g["hadamard"])
        if not (m == "TFIM" and pr == 0.5):
            lows.append(lo)
    N["statFBHundredCILowMin"] = f"{min(lows):.1f}"
    # ---------------- converged (Stage 6C) at 64 and 100: sign tests on final errors, Holm within size
    for n in (64, 100):
        ps, dirs = [], []
        for (m, dl, pr) in PROB_ORDER:
            a, b = pairs(d6, m, dl, pr, n)
            pv, w, l = sign_test(a, b); ps.append(pv); dirs.append(w > l)
        adj = holm(ps)
        same = [1 / 1.1 <= C[(C.problem == label(m, dl, pr, tex=False)) & (C.n == n)].ratio.iloc[0] <= 1.1 for (m, dl, pr) in PROB_ORDER]
        sig_same = [(label(m, dl, pr, tex=False), C[(C.problem == label(m, dl, pr, tex=False)) & (C.n == n)].ratio.iloc[0])
                    for (m, dl, pr), s_, a_ in zip(PROB_ORDER, same, adj) if s_ and a_ < 0.05]
        N["statC" + WORD[n] + "SameSig"] = len(sig_same)
        if sig_same:
            N["statC" + WORD[n] + "SameSigPct"] = f"{100 * abs(1 - sig_same[0][1]):.1f}"
            print(n, "same-answer cells with a significant paired difference:", sig_same)
        N["statC" + WORD[n] + "RejectHad"] = int(((adj < 0.05) & np.array(dirs)).sum())
        N["statC" + WORD[n] + "RejectNormal"] = int(((adj < 0.05) & ~np.array(dirs)).sum())
    ci = {}
    for (m, dl, pr) in PROB_ORDER:
        a, b = pairs(d6, m, dl, pr, 100); ci[label(m, dl, pr, tex=False)] = boot_ci(a, b)
    N["statCKiCILow"] = f"{ci['Kitaev d=1 mu=0.5'][0]:,.0f}"; N["statCKiCIHigh"] = f"{ci['Kitaev d=1 mu=0.5'][1]:,.0f}"
    N["statCTfCILow"] = f"{1 / ci['TFIM h=0.5'][1]:.0f}"; N["statCTfCIHigh"] = f"{1 / ci['TFIM h=0.5'][0]:.0f}"
    # ---------------- wall time (converged runs, n = 100)
    wt = []
    for (m, dl, pr) in PROB_ORDER:
        a, b = pairs(d6, m, dl, pr, 100, val="wall_time_s"); wt.append(np.median(a) / np.median(b))
    N["wallRatioMin"] = f"{min(wt):.1f}"; N["wallRatioMax"] = f"{max(wt):.0f}"
    # ---------------- per-site absolute error at convergence, n = 100
    d6["abs_site"] = (d6.final_energy - d6.exact_energy).abs() / d6.n_qubits
    g = d6[(d6.n_qubits == 100) & (d6.arm == "hadamard")].groupby(["model", "param", d6.delta.fillna(-1)]).abs_site.median()
    N["absSiteHadMin"] = f"{g.min():.1e}".replace("e-0", r"\times10^{-") + "}"; N["absSiteHadMax"] = f"{g.max():.1e}".replace("e-0", r"\times10^{-") + "}"
    # ---------------- reversed ladder at n = 12: errors and iterations
    rv = pd.read_csv(os.path.join(RES, "reverse_ladder_n12.csv")); rv["delta"] = pd.to_numeric(rv["delta"], errors="coerce")
    lines = [r"\begin{tabular}{@{}l rrrr r | rrrr r@{}}", r"\toprule",
             r" & \multicolumn{5}{c|}{forward ladder (this study)} & \multicolumn{5}{c}{reversed ladder (Qiskit default)}\\",
             r" & \multicolumn{2}{c}{error (\%)} & \multicolumn{2}{c}{iterations} & & \multicolumn{2}{c}{error (\%)} & \multicolumn{2}{c}{iterations} & \\",
             r"Problem & $\ket{+}$ & $\ket{0}$ & $\ket{+}$ & $\ket{0}$ & $\ket{+}$ wins & $\ket{+}$ & $\ket{0}$ & $\ket{+}$ & $\ket{0}$ & $\ket{+}$ wins\\", r"\midrule"]
    it_rev_zero, it_fwd_plus = [], []
    fmt = lambda x: f"{x:.3g}"
    for (m, dl, pr), g in rv.groupby(["model", rv.delta.fillna(-1), "param"]):
        dl = None if dl == -1 else dl
        cells = []
        for lad in ("forward", "reverse"):
            h = g[(g.ladder == lad)].pivot_table(index="seed", columns="start", values="rel_error_pct")
            it = g[(g.ladder == lad)].groupby("start").n_iter.median()
            w = int(((h["plus"] < h["zero"]) & ~tie(h["plus"].values, h["zero"].values)).sum())
            cells += [fmt(h["plus"].median()), fmt(h["zero"].median()), f"{it['plus']:.0f}", f"{it['zero']:.0f}", f"{w}/{len(h)}"]
            if lad == "reverse": it_rev_zero.append(it["zero"])
            else: it_fwd_plus.append(it["plus"])
        lines.append(label(m, dl, pr) + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_reverse_iters.tex"), "w").write("\n".join(lines) + "\n")
    N["revItZeroMin"] = f"{min(it_rev_zero):.0f}"; N["revItZeroMax"] = f"{max(it_rev_zero):.0f}"
    N["revItPlusFwdMin"] = f"{min(it_fwd_plus):.0f}"; N["revItPlusFwdMax"] = f"{max(it_fwd_plus):.0f}"
    # ---------------- compact table at n = 100
    sym = {"catches up": r"\textsc{c}", "partial": r"\textsc{p}", "does not catch up": r"\textbf{\textsc{n}}"}
    def grp(r):
        if 1 / 1.1 <= r <= 1.1: return "same"
        return "Hadamard" if r > 1.1 else "normal"
    lines = [r"\begin{tabular}{@{}l r r r r l@{}}", r"\toprule",
             r"Problem & gain$_{150}$ & $r_{\mathrm c}$ & $s$ & reach & lower final error\\", r"\midrule"]
    for (m, dl, pr) in PROB_ORDER:
        t = select(tab, m, dl, pr); t = t[t.n == 100].iloc[0]
        c = C[(C.problem == label(m, dl, pr, tex=False)) & (C.n == 100)].iloc[0]
        f = lambda x: f"{x:.3f}" if x < 0.1 else (f"{x:.2f}" if x < 10 else f"{x:,.0f}")
        g_ = grp(c.ratio)
        who = {"same": "same (median)", "Hadamard": "Hadamard start", "normal": "normal start"}[g_]
        if c.verdict == "partial": who = "partial"
        lines.append(label(m, dl, pr) + f" & {f(t.gain)} & {f(c.ratio)} & {c.speed:.0f} & {int(c.reach)} & {who}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_key100.tex"), "w").write("\n".join(lines) + "\n")
    # ---------------- figure: speed versus answer
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    norm = LogNorm(vmin=3, vmax=200); cmap = plt.get_cmap("viridis")
    for (m, dl, pr) in PROB_ORDER:
        for n, filled in ((64, False), (100, True)):
            t = select(tab, m, dl, pr); t = t[t.n == n].iloc[0]
            c = C[(C.problem == label(m, dl, pr, tex=False)) & (C.n == n)].iloc[0]
            col = cmap(norm(c.speed))
            ax.scatter(t.gain, c.ratio, s=30, marker="o", facecolor=col if filled else "white", edgecolor=col, linewidths=1.1, zorder=3)
            if n == 100:
                txt = (f"I{pr:g}" if m == "TFIM" else (f"K{pr:g}" if dl == 1.0 else f"K'{pr:g}"))
                off = {"I0.5": (4, -3), "I1": (-6, 7), "I1.5": (-14, 5), "I2": (-4, -10), "I3": (3, 3), "K0.5": (4, 2),
                       "K1": (4, 2), "K2": (2, 5), "K'0.5": (4, 2), "K'1": (4, -2), "K'2": (-12, -10)}[txt]
                ax.annotate(txt, (t.gain, c.ratio), xytext=off, textcoords="offset points", fontsize=6.5, color="0.2")
    ax.axhspan(1 / 1.1, 1.1, color="0.88", lw=0, zorder=0)
    xs = np.array([0.5, 2e4]); ax.plot(xs, xs, "--", color="0.5", lw=0.8, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.6, 1.5e4); ax.set_ylim(0.04, 2e3)
    ax.set_xlabel("gain after 150 iterations (normal / Hadamard)"); ax.set_ylabel(r"converged ratio $r_{\mathrm{c}}$ (normal / Hadamard)")
    ax.text(1.6e3, 0.62, "same answer", fontsize=6.5, color="0.35"); ax.text(1.5e3, 3e2, "$y=x$", fontsize=6.5, color="0.4")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); cb = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("iteration ratio $s$", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.set_title("(a) speed or answer? (open: 64, filled: 100 qubits)", fontsize=8)
    ax.text(0.98, 0.03, "I: TFIM $h$;  K: Kitaev $\\Delta=1$, $\\mu$;  K$'$: $\\Delta=0.5$, $\\mu$", transform=ax.transAxes,
            ha="right", fontsize=5.8, color="0.3")
    ax = axes[1]
    colors = {"same": OI[2], "Hadamard": OI[3], "partial": OI[4], "normal": OI[0]}
    for (m, dl, pr) in PROB_ORDER:
        c = C[(C.problem == label(m, dl, pr, tex=False)) & (C.n == 100)].iloc[0]
        a, b = pairs(d6, m, dl, pr, 100)
        g_ = "partial" if c.verdict == "partial" else grp(c.ratio)
        ax.scatter(b, a, s=9, color=colors[g_], alpha=0.85, lw=0, zorder=3)
    xs = np.array([1e-4, 30])
    for k, ls in ((1, "-"), (1.1, ":"), (2, "--")):
        ax.plot(xs, k * xs, ls, color="0.45", lw=0.7, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(2e-4, 2); ax.set_ylim(2e-4, 30)
    ax.set_xlabel("Hadamard start, final error (%)"); ax.set_ylabel("normal start, final error (%)")
    ax.set_title("(b) every seed at 100 qubits, converged", fontsize=8)
    h = [Line2D([], [], marker="o", ls="", color=colors[k], label=lab) for k, lab in
         (("same", "same answer (median)"), ("Hadamard", "Hadamard start lower"), ("partial", "partial"), ("normal", "normal start lower"))]
    h += [Line2D([], [], ls=ls, color="0.45", label=lab) for ls, lab in (("-", "$y=x$"), (":", r"$y=1.1x$"), ("--", "$y=2x$"))]
    ax.legend(handles=h, loc="lower right", frameon=False, fontsize=6)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, "fig_speed_answer.pdf")); plt.close(fig)
    # ---------------- figure: key pair (labels as in the paper)
    SIZES = [8, 12, 16, 20, 32, 64, 100]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharey=True, sharex=True)
    probs = ((("TFIM", None, 0.5), r"TFIM, $h=0.5$"), (("KitaevChain", 1.0, 0.5), r"Kitaev $\Delta=1$, $\mu=0.5$ (same spectrum)"))
    for j, ((m, dl, pr), name) in enumerate(probs):
        g = select(tab, m, dl, pr).sort_values("n"); ax = axes[0, j]
        ax.plot(g.n, g.med_plain, "--o", color=OI[0], mfc="white", label=r"normal start $|0\rangle^{\otimes n}$")
        ax.plot(g.n, g.med_had, "-s", color=OI[3], label=r"Hadamard start $|+\rangle^{\otimes n}$")
        last = g[g.n == 100].iloc[0]
        ax.text(0.97, 0.06, f"gain {last.gain:,.2f}$\\times$ at $n=100$" if last.gain < 10 else f"gain {last.gain:,.0f}$\\times$ at $n=100$",
                transform=ax.transAxes, ha="right", fontsize=8)
        ax.set_title(f"({'ab'[j]}) {name}, 150 iterations", fontsize=8.5)
        ax = axes[1, j]
        c = sel(d6, m, dl, pr).groupby(["n_qubits", "arm"]).rel_error_pct.median().unstack()
        ax.plot(c.index, c["plain"], "--o", color=OI[0], mfc="white"); ax.plot(c.index, c["hadamard"], "-s", color=OI[3])
        r = c.loc[100, "plain"] / c.loc[100, "hadamard"]
        ax.text(0.97, 0.06, (f"Hadamard start {r:,.0f}$\\times$ lower at $n=100$" if r >= 1 else f"normal start {1 / r:,.0f}$\\times$ lower at $n=100$"),
                transform=ax.transAxes, ha="right", fontsize=8)
        ax.set_title(f"({'cd'[j]}) {name}, run to a stationary point", fontsize=8.5); ax.set_xlabel("number of qubits $n$")
    for ax in axes.ravel():
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.minorticks_off()
        ax.set_xlim(7.2, 125); ax.set_ylim(8e-4, 30)
    for ax in axes[:, 0]:
        ax.set_ylabel("median relative error (%)")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7.5)
    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig_pair_paper.pdf")); plt.close(fig)
    # ---------------- Hubbard wrapper test: only the FFFT sandwich keeps the reference (Fermi sea)
    hub = pd.read_csv(os.path.join(HERE, "..", "..", "2D Experiments", "results", "phase1_hubbard.csv"))
    def cliffs(x, y):
        dd = np.asarray(x, float)[:, None] - np.asarray(y, float)[None, :]
        return float(np.mean(np.sign(dd)))
    sd, ba, sdU = [], [], []
    for (U, L), g in hub.groupby(["U", "depth"]):
        none = g[g.arm == "none"].rel_error.values
        dlt = cliffs(g[g.arm == "FFFT-Sandwich"].rel_error.values, none)      # delta of the sandwich against no transform
        sd.append(dlt); sdU.append(U)
        ba += [cliffs(g[g.arm == a].rel_error.values, none) for a in ("FFFT-Before", "FFFT-After")]
    sd = np.array(sd); sdU = np.array(sdU)
    zero_max = float(hub[(hub.U == 0) & hub.arm.isin(["none", "FFFT-Sandwich"])].rel_error.max())
    N["hubSandCells"] = int((sdU > 0).sum()); N["hubSandWorse"] = int(((sd > 0) & (sdU > 0)).sum())
    N["hubSandPlusOne"] = int(((sd == 1) & (sdU > 0)).sum()); N["hubZeroMax"] = f"{zero_max:.0e}".replace("e-", r"\times10^{-") + "}"
    N["hubBeforeAfterPlusOne"] = int((np.array(ba) == 1).sum()); N["hubBeforeAfterTotal"] = len(ba)
    N["hubBeforeAfterRef"] = f"{hub[hub.arm.isin(['FFFT-Before', 'FFFT-After'])].rel_init.median():.2f}"
    # ---------------- trapped domain walls: Kitaev Delta=1, mu=0.5 (the TFIM twin), normal start, stationary runs
    kk = sel(d6, "KitaevChain", 1.0, 0.5); kk = kk[kk.arm == "plain"].copy()
    kk["dE"] = kk.final_energy - kk.exact_energy
    trapped = kk[kk.dE > 0.5]
    unit = float(np.median(trapped.dE / np.round(trapped.dE / 1.18)))
    kk["k"] = np.round(kk.dE / unit).astype(int)
    resid = float(np.abs(kk.dE - kk.k * unit)[kk.k > 0].max())
    tr = kk[kk.k > 0]; dev = np.abs(tr.dE / unit - tr.k)
    N["kinkUnit"] = f"{unit:.2f}"; N["kinkResid"] = f"{resid:.2f}"
    N["kinkTrapped"] = len(tr); N["kinkClose"] = int((dev <= 0.05).sum())
    print("trapped runs off the integer pattern:", tr[dev > 0.05][["n_qubits", "seed", "dE"]].values.tolist())
    on = kk[(kk.k == 0) | (np.abs(kk.dE / unit - kk.k) <= 0.05)]
    N["kinkMaxHundred"] = int(on[on.n_qubits == 100].k.max())
    off = kk[(kk.k > 0) & (np.abs(kk.dE / unit - kk.k) > 0.05)]
    N["kinkOffHundred"] = f"{(off[off.n_qubits == 100].dE / unit).max():.1f}" if (off.n_qubits == 100).any() else "none"
    for n_, wd in ((16, "Sixteen"), (20, "Twenty"), (32, "ThirtyTwo"), (64, "SixtyFour"), (100, "Hundred")):
        g = kk[kk.n_qubits == n_]
        N["kinkMean" + wd] = f"{g.k.mean():.1f}"; N["kinkZero" + wd] = int((g.k == 0).sum())
    print("kink counts by n:", kk.groupby("n_qubits").k.apply(lambda v: sorted(v.tolist())).to_dict(), "unit", unit, "resid", resid)
    # ---------------- ordered Kitaev chains (mu = 0.5): seed pairs with the normal start >= 2x worse, stationary
    ow = C[C.problem.isin(["Kitaev d=1 mu=0.5", "Kitaev d=0.5 mu=0.5"]) & C.n.isin([64, 100])]
    N["orderedWorse"] = int(ow.worse_minima.sum()); N["orderedPairs"] = 10 * len(ow)
    # ---------------- stage-3 table (Appendix D) with the two-sided verdict of Sec. IV
    import re
    t3 = open(os.path.join(GEN, "table_stage3.tex")).read()
    def relab(mt):
        v = float(mt.group(1).replace(",", ""))
        return mt.group(0).replace(r"\textsc{c}", r"\textsc{l}") if v < 1 / 1.1 else mt.group(0)
    t3 = re.sub(r"([0-9][0-9,]*\.?[0-9]*)\\,\\textsc\{c\}", relab, t3)
    open(os.path.join(GEN, "table_stage3_paper.tex"), "w").write(t3)
    N["stageThreeLowerCells"] = t3.count(r"\textsc{l}")
    # ---------------- growth rule restricted to 8-32 qubits: slope sign and the full rule (slope > 0 and s(32) >= 2 s(8))
    sp = C.pivot(index="problem", columns="n", values="speed")
    sl = {pp: np.polyfit(np.log([8, 12, 16, 20, 32]), np.log(sp.loc[pp, [8, 12, 16, 20, 32]].values), 1)[0] for pp in sp.index}
    N["growSmallFull"] = int(sum(sl[pp] > 0 and sp.loc[pp, 32] >= 2 * sp.loc[pp, 8] for pp in sp.index))
    # ---------------- ring runs at 150 iterations
    rg = pd.read_csv(os.path.join(RES, "stage5_ring.csv"))
    N["ringRunsFixed"] = f"{int((rg.max_iter == 150).sum()):,}"
    # ---------------- stationary table (paper version: a reversal is marked as such, not as 'catches up')
    A6 = pd.DataFrame(json.load(open(os.path.join(RES, "stage6_summary.json")))["6A"])
    def vsym(r):
        if r < 1 / 1.1: return r"\,\textsc{l}"
        return r"\,\textsc{c}" if r <= 1.1 else (r"\,\textbf{\textsc{n}}" if r >= 2 else r"\,\textsc{p}")
    fm = lambda r: f"{r:.3f}" if r < 0.1 else (f"{r:.2f}" if r < 10 else f"{r:,.0f}")
    lines = [r"\begin{tabular}{@{}l rr r r r | rr r r r@{}}", r"\toprule",
             r" & \multicolumn{5}{c|}{$n=64$} & \multicolumn{5}{c}{$n=100$}\\",
             r"Problem & $r_{5000}$ & $r_{\mathrm c}$ & reach & iter. & $s$ & $r_{5000}$ & $r_{\mathrm c}$ & reach & iter. & $s$\\", r"\midrule"]
    for (m, dl, pr) in PROB_ORDER:
        cs = []
        for n_ in (64, 100):
            c = C[(C.problem == label(m, dl, pr, tex=False)) & (C.n == n_)].iloc[0]
            a = A6[(A6.problem == c.problem) & (A6.n == n_)].iloc[0]
            cs += [fm(a.ratio) + vsym(a.ratio), fm(c.ratio) + vsym(c.ratio), f"{c.reach}",
                   f"{c.iters_normal:,.0f}/{c.iters_hadamard:,.0f}", f"{c.speed:.0f}" if c.speed >= 10 else f"{c.speed:.1f}"]
        lines.append(label(m, dl, pr) + " & " + " & ".join(cs) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_stationary.tex"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(GEN, "numbers_paper.tex"), "w") as fh:
        for k, v in N.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in N.items():
        print(f"{k:26s} {v}")


if __name__ == "__main__":
    main()
