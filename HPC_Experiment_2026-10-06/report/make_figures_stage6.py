"""Figures, tables and numbers for the lead example and Stage 6 (from the result files).

Outputs: figures/fig_pair.pdf (lead example: TFIM h=0.5 vs Kitaev Delta=1, mu=0.5),
figures/fig_controls.pdf (Stage 6B start arms at n=100), generated/table_stage6a.tex,
generated/numbers_stage6.tex.
"""
import json, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from make_figures import FIG, GEN, RES, OI, label, load, primary, paired_table, select
from make_figures_followup import PROB_ORDER

SIZES = [8, 12, 16, 20, 32, 64, 100]


def fig_pair(tab):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (m, d, p), title in ((axes[0], ("TFIM", None, 0.5), r"(a) TFIM, $h=0.5$"),
                                 (axes[1], ("KitaevChain", 1.0, 0.5), r"(b) Kitaev $\Delta=1$, $\mu=0.5$ (same spectrum)")):
        g = select(tab, m, d, p).sort_values("n")
        ax.plot(g.n, g.med_plain, "--o", color=OI[0], mfc="white", label=r"normal start $\ket{0}^{\otimes n}$".replace(r"\ket{0}", r"|0\rangle"))
        ax.plot(g.n, g.med_had, "-s", color=OI[3], label=r"Hadamard start $|+\rangle^{\otimes n}$")
        last = g[g.n == 100].iloc[0]
        if last.gain >= 10:
            ax.annotate(f"{last.gain:,.0f}$\\times$", xy=(100, np.sqrt(last.med_plain * last.med_had)),
                        xytext=(60, np.sqrt(last.med_plain * last.med_had)), fontsize=8.5, ha="right", va="center")
            ax.annotate("", xy=(100, last.med_had), xytext=(100, last.med_plain),
                        arrowprops=dict(arrowstyle="<->", color="0.4", lw=0.8))
        else:
            ax.text(30, 0.6, f"no gain ({last.gain:.2f}$\\times$ at $n=100$)", fontsize=8.5, ha="center")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.minorticks_off()
        ax.set_xlim(7.2, 125); ax.set_xlabel("number of qubits $n$"); ax.set_title(title)
    axes[0].set_ylabel("median relative error (%)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(os.path.join(FIG, "fig_pair.pdf")); plt.close(fig)


def load_s6():
    s6 = pd.read_csv(os.path.join(RES, "stage6.csv"))
    s6["delta"] = pd.to_numeric(s6["delta"], errors="coerce")
    return s6


def fig_controls(d):
    s2 = d[(d.stage == "S2") & (d.max_iter == 150) & (d.n_qubits == 100)]
    s6 = load_s6(); s6 = s6[(s6.stage == "S6B") & (s6.n_qubits == 100)]
    arms = [("plain", s2, "o", OI[0], "white", "normal ($|0\\rangle$, small angles)"),
            ("wide", s6, "x", "0.35", None, "wide: all angles $U(-\\pi,\\pi)$"),
            ("wide_had", s6, "+", "0.6", None, "wide + Hadamard"),
            ("wide_first", s6, "^", OI[4], "white", "wide first layer only"),
            ("minus", s6, "D", OI[2], "white", "$|-\\rangle^{\\otimes n}$ start"),
            ("hadamard", s2, "s", OI[3], None, "Hadamard start")]
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    y = np.arange(len(PROB_ORDER))[::-1]
    for yi, (m, dl, p) in zip(y, PROB_ORDER):
        for arm, src, mk, c, mfc, _ in arms:
            g = src[(src.model == m) & (src.param == p) & ((src.delta.isna()) if dl is None else (src.delta == dl)) & (src.arm == arm)]
            kw = dict(marker=mk, s=26 if mk in "x+" else 20, color=c, zorder=4 if arm == "hadamard" else 3)
            if mfc == "white":
                kw = dict(marker=mk, s=20, facecolor="white", edgecolor=c, zorder=3)
            if arm == "minus":                      # drawn as a larger outline so it stays visible on top of the square
                kw = dict(marker="D", s=62, facecolor="none", edgecolor=c, linewidths=1.2, zorder=5)
            ax.scatter(g.rel_error_pct.median(), yi, **kw)
    ax.set_yticks(y); ax.set_yticklabels([label(m, dl, p) for m, dl, p in PROB_ORDER], fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlabel("median relative error at $n=100$ (%), 10 seeds, 150 iterations")
    for yy in (y[4] - 0.5, y[7] - 0.5):
        ax.axhline(yy, color="0.75", lw=0.5)
    ax.tick_params(right=False)
    h = [Line2D([], [], marker=mk, ls="", color=c, markerfacecolor=("white" if mfc == "white" else c), label=lab)
         for _, _, mk, c, mfc, lab in arms]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_controls.pdf")); plt.close(fig)


def main():
    d = load(); p = primary(d); tab = paired_table(p)
    tab = tab.rename(columns={"n": "n"})
    fig_pair(tab)
    fig_controls(d)
    s = json.load(open(os.path.join(RES, "stage6_summary.json")))
    A = pd.DataFrame(s["6A"]); B = pd.DataFrame(s["6B"])
    N = {}
    tf = select(tab, "TFIM", None, 0.5).set_index("n"); ki = select(tab, "KitaevChain", 1.0, 0.5).set_index("n")
    N["pairTfGain"] = f"{tf.gain[100]:.2f}"; N["pairKiGain"] = f"{ki.gain[100]:,.0f}"
    N["pairTfHad"] = f"{tf.med_had[100]:.3f}"; N["pairTfPlain"] = f"{tf.med_plain[100]:.3f}"
    N["pairKiHad"] = f"{ki.med_had[100]:.4f}"; N["pairKiPlain"] = f"{ki.med_plain[100]:.2f}"
    for n, w in ((64, "SixtyFour"), (100, "Hundred")):
        g = A[A.n == n]
        N["sixA" + w + "C"] = int((g.verdict == "catches up").sum()); N["sixA" + w + "P"] = int((g.verdict == "partial").sum())
        N["sixA" + w + "N"] = int((g.verdict == "does not catch up").sum())
        N["sixA" + w + "Cap"] = f"{100 * g.capped.mean():.0f}"
    cu = A[A.verdict == "catches up"]; no = A[A.verdict == "does not catch up"]
    N["sixAItMin"] = f"{cu.median_iters.min():,.0f}"; N["sixAItMax"] = f"{cu.median_iters.max():,.0f}"
    N["sixANoMin"] = f"{no.ratio.min():.1f}"; N["sixANoMax"] = f"{no.ratio.max():,.0f}"
    N["sixANoWins"] = int((no.hadamard_wins >= 8).sum()); N["sixANoTotal"] = len(no)
    N["sixAProblemsCatchBoth"] = int(A.groupby("problem").verdict.apply(lambda v: (v == "catches up").all()).sum())
    N["sixANotBoth"] = int(A.groupby("problem").verdict.apply(lambda v: (v == "does not catch up").all()).sum())
    sm = s["summary"]
    N["sixBCells"] = sm["6B_cells_hadamard_beats_normal_n32plus"]; N["sixBWide"] = sm["6B_beats_wide"]
    N["sixBWideHad"] = sm["6B_beats_wide_had"]; N["sixBWideFirst"] = sm["6B_beats_wide_first"]
    N["sixBMinus"] = sm["6B_minus_within_2x"]; N["sixBAll"] = sm["6B_cells_n32plus"]
    b = B[B.n >= 32]; bb = b[b.beats_normal]                 # the cells where the Hadamard start beats the normal start
    N["sixBWideMin"] = f"{bb.ratio_wide.min():.1f}"; N["sixBWideMax"] = f"{bb.ratio_wide.max():,.0f}"
    N["sixBWideUnderTen"] = int((bb.ratio_wide < 10).sum()); N["sixBWideOverHundred"] = int((bb.ratio_wide > 100).sum())
    print("wide < 10x:", sorted(set(bb[bb.ratio_wide < 10].problem)))
    N["sixBMinusMin"] = f"{b.ratio_minus.min():.2f}"; N["sixBMinusMax"] = f"{b.ratio_minus.max():.2f}"
    N["sixBMinusSixteen"] = sm["6B_minus_within_2x_n16"]; N["sixBWideFirstWithinTwo"] = sm["6B_wide_first_within_2x_n32plus"]
    for n, w in ((16, "Sixteen"), (32, "ThirtyTwo"), (64, "SixtyFour"), (100, "Hundred")):
        ps = sm["6B_per_size"][str(n)]
        N["sixBCells" + w] = ps["cells"]; N["sixBWide" + w] = ps["beats_wide"]
        N["sixBWideHad" + w] = ps["beats_wide_had"]; N["sixBWideFirst" + w] = ps["beats_wide_first"]
    cf = sm["6B_capped_frac"]
    caps = [cf[a][str(n)] for a in ("wide", "wide_had", "wide_first") for n in (32, 64, 100)]
    N["sixBCapMin"] = f"{100 * min(caps):.0f}"; N["sixBCapMax"] = f"{100 * max(caps):.0f}"
    N["sixBCapMinus"] = f"{100 * max(cf['minus'][str(n)] for n in (32, 64, 100)):.0f}"
    # 6A: per-cell speed (normal-start iterations / Hadamard iterations, same cell), gradient norms, seeds that reach
    d2 = load(); h150 = d2[(d2.stage == "S2") & (d2.max_iter == 150) & (d2.arm == "hadamard")]
    s6 = load_s6(); a6 = s6[s6.stage == "S6A"]
    hit, reach, ncap = [], [], []
    for _, row in A.iterrows():
        m, dl, pr = next(k for k in PROB_ORDER if label(*k, tex=False) == row.problem)
        sel = lambda f: f[(f.model == m) & (f.param == pr) & ((f.delta.isna()) if dl is None else (f.delta == dl)) & (f.n_qubits == row.n)]
        hh = sel(h150).set_index("seed"); nn = sel(a6).set_index("seed")
        hit.append(hh.n_iter.median())
        reach.append(int((nn.rel_error_pct <= 1.1 * hh.rel_error_pct.reindex(nn.index)).sum()))
        ncap.append(int(nn.hit_cap.astype(str).str.lower().eq("true").sum()))
    A["had_iters"] = hit; A["reach"] = reach; A["ncap"] = ncap; A["speed"] = A.median_iters / A.had_iters
    cu = A[A.verdict == "catches up"]
    N["sixASpeedMin"] = f"{cu.speed.min():.1f}"; N["sixASpeedMax"] = f"{cu.speed.max():.0f}"
    N["sixASpeedMinOther"] = f"{cu[cu.problem != 'TFIM h=0.5'].speed.min():.0f}"
    N["sixATfSpeedSixtyFour"] = f"{cu[(cu.problem == 'TFIM h=0.5') & (cu.n == 64)].speed.iloc[0]:.1f}"
    N["sixATfSpeedHundred"] = f"{cu[(cu.problem == 'TFIM h=0.5') & (cu.n == 100)].speed.iloc[0]:.1f}"
    N["sixAGradMin"] = f"{A.median_grad_norm.min():.1e}".replace("e-0", r"\times10^{-") + "}"
    N["sixAGradMax"] = f"{A.median_grad_norm.max():.1e}".replace("e-0", r"\times10^{-") + "}"
    pa = A[A.verdict == "partial"]
    N["sixAPartialSixtyFour"] = f"{pa[pa.n == 64].ratio.iloc[0]:.2f}"; N["sixAPartialHundred"] = f"{pa[pa.n == 100].ratio.iloc[0]:.2f}"
    print(A[["problem", "n", "ratio", "verdict", "median_iters", "had_iters", "speed", "reach", "ncap", "median_grad_norm"]].round(3).to_string())
    # lead example: largest TFIM h=0.5 gain from 12 qubits on
    N["pairTfMaxTwelve"] = f"{tf.gain[tf.index >= 12].max():.1f}"
    N["pairTfEight"] = f"{tf.gain[8]:.2f}"; N["pairKiEight"] = f"{ki.gain[8]:.2f}"
    # table 6A: catch-up ratio with 1000 (Stage 3) and up to 5000 iterations (Stage 6A)
    sym = {"catches up": r"\,\textsc{c}", "partial": r"\,\textsc{p}", "does not catch up": r"\,\textbf{\textsc{n}}"}
    fmt = lambda r: f"{r:.2f}" if r < 10 else f"{r:,.0f}"
    vv = lambda r: "catches up" if r <= 1.1 else ("does not catch up" if r >= 2 else "partial")
    lines = [r"\begin{tabular}{@{}l rr r r | rr r r@{}}", r"\toprule",
             r" & \multicolumn{4}{c|}{$n=64$} & \multicolumn{4}{c}{$n=100$}\\",
             r"Problem & $r_{1000}$ & $r_{5000}$ & iter. & reach & $r_{1000}$ & $r_{5000}$ & iter. & reach\\", r"\midrule"]
    for (m, dl, pr) in PROB_ORDER:
        lab = label(m, dl, pr, tex=False)
        cells = []
        for n in (64, 100):
            row = A[(A.problem == lab) & (A.n == n)].iloc[0]
            dag = r"$^\dagger$" if row.ncap >= 5 else ""
            cells += [fmt(row.ratio_1000) + sym[vv(row.ratio_1000)], fmt(row.ratio) + dag + sym[row.verdict],
                      f"{row.median_iters:,.0f}/{row.had_iters:,.0f}", f"{row.reach}"]
        lines.append(label(m, dl, pr) + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_stage6a.tex"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(GEN, "numbers_stage6.tex"), "w") as fh:
        for k, v in N.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in N.items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
