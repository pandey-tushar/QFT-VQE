"""Analysis of the chemistry test (rules in ../CHEMISTRY_DESIGN.md, fixed before the runs; amendment 1 adds hf_comp).

Speed (rule A): per geometry and start, s_ladder = median iterations to the stationary stop (forward) / (reversed); the
reversed ladder is "faster" if s_ladder >= 2 and it stops sooner in >= 8 of 10 seed pairs. Prediction A: true for the HF
start in >= 12 of 18 geometries (also evaluated for hf_comp).
Answer: median final error per arm (mHa), seeds within chemical accuracy (1.6 mHa), best arm per geometry, and the success
rule (>= 8/10 seed wins, >= 2x lower median error) of each start against the pre-registered HF start, same ladder.
Writes ../shared/generated/numbers_chem.tex, ../shared/generated/table_chem.tex, ../shared/figures/fig_chem.pdf.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "HPC_Experiment_2026-10-06", "report"))
from make_figures import OI   # noqa: E402

SH = os.path.join(HERE, "..", "shared")
CHEM_ACC = 1.6
NAMES = {"hf": "X-gate HF", "hf_comp": "compensated HF", "zero": r"$|0\rangle^{\otimes n}$", "plus": r"$|+\rangle^{\otimes n}$"}


def tex_sci(v, digits=0):
    """LaTeX scientific notation, e.g. 3e-09 -> \\ensuremath{3\\times10^{-9}}, -1e-03 -> \\ensuremath{-10^{-3}}."""
    m, e = f"{v:.{digits}e}".split("e")
    e = int(e)
    if m.lstrip("-") in ("1", "1." + "0" * digits):
        return f"\\ensuremath{{{'-' if m.startswith('-') else ''}10^{{{e}}}}}"
    return f"\\ensuremath{{{m}\\times10^{{{e}}}}}"


def main():
    d = pd.read_csv(os.path.join(HERE, "chem_results.csv"))
    d["geo"] = d.molecule + " " + d.geom.map(lambda g: f"{g:g}")
    N = {"chemRuns": len(d), "chemCapped": int(d.hit_cap.astype(str).str.lower().eq("true").sum()),
         "chemGradMax": tex_sci(d.grad_norm.max(), 1)}
    geos = sorted(dict.fromkeys(d.geo), key=lambda g: (("H4", "H6", "H2O", "N2").index(g.split()[0]), float(g.split()[1])))
    # ---------------- rule A: ladder direction and speed
    rows = []
    for geo in geos:
        for st in ("hf", "hf_comp", "zero", "plus"):
            g = d[(d.geo == geo) & (d.start == st)]
            f = g[g.ladder == "forward"].set_index("seed").sort_index(); r = g[g.ladder == "reversed"].set_index("seed").sort_index()
            s = f.n_iter.median() / r.n_iter.median()
            sooner = int((r.n_iter < f.n_iter.reindex(r.index)).sum())
            rows.append(dict(geo=geo, start=st, s_ladder=s, sooner=sooner, faster=bool(s >= 2 and sooner >= 8),
                             err_f=f.err_mHa.median(), err_r=r.err_mHa.median(),
                             acc_f=int((f.err_mHa <= CHEM_ACC).sum()), acc_r=int((r.err_mHa <= CHEM_ACC).sum()),
                             it_f=f.n_iter.median(), it_r=r.n_iter.median()))
    A = pd.DataFrame(rows)
    for st, key in (("hf", "Hf"), ("hf_comp", "HfComp"), ("zero", "Zero"), ("plus", "Plus")):
        a = A[A.start == st]
        N[f"chemFaster{key}"] = int(a.faster.sum()); N[f"chemSpeedMin{key}"] = f"{a.s_ladder.min():.1f}"
        N[f"chemSpeedMax{key}"] = f"{a.s_ladder.max():.0f}"; N[f"chemSpeedMed{key}"] = f"{a.s_ladder.median():.1f}"
        N[f"chemLowerErrRev{key}"] = int((a.err_r < a.err_f).sum())
    N["chemGeoms"] = len(geos)
    # ---------------- answer: best arm per geometry, chemical accuracy
    # HF energy error per geometry (zero-angle output of hf_comp = |HF>)
    hfe = d[d.start == "hf_comp"].groupby("geo").apply(lambda g: 1e3 * (g.E_zero_angle.iloc[0] - g.E0.iloc[0]))
    med = d.groupby(["geo", "start", "ladder"]).err_mHa.median().unstack(["start", "ladder"])
    best = med.idxmin(axis=1)
    N["chemBestHfComp"] = int(sum(b[0] == "hf_comp" for b in best)); N["chemBestHf"] = int(sum(b[0] == "hf" for b in best))
    N["chemBestPlus"] = int(sum(b[0] == "plus" for b in best)); N["chemBestZero"] = int(sum(b[0] == "zero" for b in best))
    N["chemBestReversed"] = int(sum(b[1] == "reversed" for b in best))
    acc = d.assign(ok=d.err_mHa <= CHEM_ACC).groupby(["start", "ladder"]).ok.sum()
    for (st, lad), v in acc.items():
        N[f"chemAcc{st.replace('_', '').title()}{lad.title()}"] = int(v)
    N["chemAccTotalPerArm"] = int(len(d) / 8)
    N["chemAccAll"] = int((d.err_mHa <= CHEM_ACC).sum()); N["chemErrMin"] = f"{d.err_mHa.min():.1f}"
    N["chemAccGeoms"] = int(d[d.err_mHa <= CHEM_ACC].geo.nunique())
    # ties: arms within 1% of the best median error count as best
    bmin = med.min(axis=1)
    tied = med.le(bmin * 1.01 + 1e-9, axis=0)
    starts_best = tied.T.groupby(level=0).any().T                       # geometry x start: best or tied for best
    for st, key in (("hf", "Hf"), ("hf_comp", "HfComp"), ("zero", "Zero"), ("plus", "Plus")):
        N[f"chemBestTied{key}"] = int(starts_best[st].sum())
    # near-equilibrium vs stretched (CHEMISTRY_DESIGN.md: stretched bonds = strongly correlated regime). Split chosen after
    # the runs, by the HF error: below 0.3 Ha (all <= 0.25 Ha) vs above (all >= 0.32 Ha); it coincides with R <= 1.5 A for
    # the H chains, <= 1.5x for H2O and the N2 equilibrium 1.1 A
    eq = [g for g in geos if hfe[g] < 300]
    st_ = [g for g in geos if g not in eq]
    N["chemEqGeoms"] = len(eq); N["chemStretchGeoms"] = len(st_)
    N["chemBestHfCompEq"] = int(starts_best.loc[eq, "hf_comp"].sum()); N["chemBestHfCompStretch"] = int(starts_best.loc[st_, "hf_comp"].sum())
    N["chemBestPlusEq"] = int(starts_best.loc[eq, "plus"].sum()); N["chemBestPlusStretch"] = int(starts_best.loc[st_, "plus"].sum())
    # fraction of the correlation energy (E_HF - E0) recovered by the best arm
    corr = pd.Series({g: hfe[g] for g in geos})
    frac = 1 - bmin / corr
    N["chemCorrRecEqMin"] = f"{max(0.0, 100 * frac[eq].min()):.0f}"; N["chemCorrRecEqMax"] = f"{100 * frac[eq].max():.0f}"
    N["chemCorrRecStretchMin"] = f"{100 * frac[st_].min():.0f}"; N["chemCorrRecStretchMax"] = f"{100 * frac[st_].max():.0f}"
    print("correlation energy recovered by the best arm (%):"); print((100 * frac).round(1).to_string())
    # speed cells of the compensated HF start: same answer? ending at the HF energy?
    hc = A[(A.start == "hf_comp")].set_index("geo")
    fast = hc[hc.faster]
    same = (fast.err_r / fast.err_f).between(1 / 1.1, 1.1)
    at_hf = (fast.err_r - corr[fast.index]).abs() < 0.1
    N["chemHfErrEqMax"] = f"{hfe[eq].max():.0f}"; N["chemHfErrStretchMin"] = f"{hfe[st_].min():.0f}"
    N["chemCorrRecEqMedian"] = f"{100 * frac[eq].median():.0f}"
    # mirror check (after the runs): with the |+> start the forward ladder is the local one; forward faster if
    # s_ladder <= 1/2 and forward stops sooner in >= 8 of 10 seed pairs
    pl = A[A.start == "plus"]
    N["chemFwdFasterPlus"] = int(((pl.s_ladder <= 0.5) & (pl.sooner <= 2)).sum())
    N["chemFwdFasterPlusSame"] = int(((pl.s_ladder <= 0.5) & (pl.sooner <= 2) & (pl.err_f / pl.err_r).between(1 / 1.1, 1.1)).sum())
    N["chemFastSame"] = int(same.sum()); N["chemFastAtHF"] = int(at_hf.sum())
    N["chemFastItRevMin"] = f"{fast.it_r.min():.0f}"; N["chemFastItRevMax"] = f"{fast.it_r.max():.0f}"
    N["chemFastItFwdMin"] = f"{fast.it_f.min():.0f}"; N["chemFastItFwdMax"] = f"{fast.it_f.max():.0f}"
    print("faster cells (compensated HF):"); print(fast.assign(same=same, at_hf=at_hf)[["s_ladder", "sooner", "err_f", "err_r", "it_f", "it_r", "same", "at_hf"]].round(2).to_string())
    # success rule (>= 8/10 seed wins and >= 2x lower median error), each start against the compensated HF start, same ladder
    wins = {}
    for geo in geos:
        for lad in ("forward", "reversed"):
            ref = d[(d.geo == geo) & (d.start == "hf_comp") & (d.ladder == lad)].set_index("seed").err_mHa.sort_index()
            for st in ("hf", "zero", "plus"):
                o = d[(d.geo == geo) & (d.start == st) & (d.ladder == lad)].set_index("seed").err_mHa.sort_index()
                beat = (o < ref).sum() >= 8 and o.median() * 2 <= ref.median()
                lose = (ref < o).sum() >= 8 and ref.median() * 2 <= o.median()
                wins[(geo, lad, st)] = 1 if beat else (-1 if lose else 0)
    W = pd.Series(wins)
    for st, key in (("hf", "Hf"), ("zero", "Zero"), ("plus", "Plus")):
        w = W.xs(st, level=2)
        N[f"chemSucc{key}Beats"] = int((w == 1).sum()); N[f"chemSucc{key}Loses"] = int((w == -1).sum())
        N[f"chemSucc{key}BeatsEq"] = int((w[w.index.get_level_values(0).isin(eq)] == 1).sum())
    N["chemSuccCells"] = 2 * len(geos)
    print(W.unstack(level=[1, 2]).to_string())
    print(A.round(2).to_string(index=False)); print(best.to_string()); print(acc.to_string())
    # ---------------- table: per geometry, HF error, median final errors of the 8 arms (mHa), best arm
    lines = [r"\begin{tabular}{@{}l r rr rr rr rr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{X-gate HF} & \multicolumn{2}{c}{comp.\ HF} & \multicolumn{2}{c}{$\ket{0}^{\otimes n}$} & \multicolumn{2}{c}{$\ket{+}^{\otimes n}$}\\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
             r"Geometry & $E_{\rm HF}-E_0$ & fwd & rev & fwd & rev & fwd & rev & fwd & rev\\", r"\midrule"]
    f3 = lambda x: f"{x:.1f}" if x < 100 else f"{x:,.0f}"
    from chem_pyscf import STRETCHED
    rebuilt = {f"{m} {g:g}" for m, g in STRETCHED}
    for geo in geos:
        cells = []
        for st in ("hf", "hf_comp", "zero", "plus"):
            for lad in ("forward", "reversed"):
                v = med.loc[geo, (st, lad)]; s = f3(v)
                cells.append(r"\textbf{" + s + "}" if tied.loc[geo, (st, lad)] else s)
        lines.append(geo.replace("H2O", r"H$_2$O").replace("N2", r"N$_2$").replace("H4", r"H$_4$").replace("H6", r"H$_6$")
                     + (r"$^\dagger$" if geo in rebuilt else "") + f" & {f3(hfe[geo])} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(SH, "generated", "table_chem.tex"), "w").write("\n".join(lines) + "\n")
    # ---------------- figure: (a) ladder speed ratio per geometry and start; (b) final errors against the HF energy
    order = geos
    xs = np.arange(len(order)); lab = [g.replace("H2O", "H$_2$O").replace("N2", "N$_2$").replace("H4", "H$_4$").replace("H6", "H$_6$") for g in order]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    def shade(ax):
        for i, g in enumerate(order):
            if g in eq:
                ax.axvspan(i - 0.5, i + 0.5, color="0.92", lw=0, zorder=0)
        for k in (5, 10, 14):
            ax.axvline(k - 0.5, color="0.6", lw=0.5)
        ax.set_xticks(xs); ax.set_xticklabels(lab, rotation=90, fontsize=6); ax.set_xlim(-0.6, len(order) - 0.4)
    ax = axes[0]; shade(ax)
    for i, (st, c, mk) in enumerate((("hf", OI[0], "o"), ("hf_comp", OI[3], "s"), ("zero", "0.5", "^"), ("plus", OI[2], "D"))):
        a = A[A.start == st].set_index("geo").loc[order]
        ax.scatter(xs + (i - 1.5) * 0.15, a.s_ladder, marker=mk, s=14, color=c, label=NAMES[st], zorder=3)
    ax.axhline(1, color="0.4", lw=0.7, ls=":"); ax.axhline(2, color="0.4", lw=0.7, ls="--"); ax.axhline(0.5, color="0.4", lw=0.7, ls="--")
    ax.set_yscale("log"); ax.set_ylim(0.05, 40)
    ax.set_ylabel("iterations: forward / reversed ladder"); ax.set_title("(a) speed: which ladder stops sooner", fontsize=8)
    ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=2, handletextpad=0.2, columnspacing=0.8)
    ax = axes[1]; shade(ax)
    for k, m in enumerate(("H4", "H6", "H2O", "N2")):                   # one line per molecule
        ii = [i for i, g in enumerate(order) if g.split()[0] == m]
        ax.plot(xs[ii], corr.loc[[order[i] for i in ii]], "-", color="k", lw=1.0, label="Hartree\u2013Fock energy" if k == 0 else None, zorder=2)
    ax.plot(xs, [med.loc[g, ("hf_comp", "reversed")] for g in order], "s", ms=4.5, mfc="none", color=OI[3], label="compensated HF, reversed", zorder=3)
    ax.plot(xs, [med.loc[g, ("hf_comp", "forward")] for g in order], "s", ms=2.8, color=OI[0], label="compensated HF, forward", zorder=4)
    other = [min(med.loc[g, (st, lad)] for st in ("hf", "zero", "plus") for lad in ("forward", "reversed")) for g in order]
    ax.plot(xs, other, "D", ms=2.8, color=OI[2], label="best other start (any ladder)", zorder=4)
    ax.axhline(CHEM_ACC, color="0.4", lw=0.7, ls=":")
    ax.set_yscale("log"); ax.set_ylim(0.5, 2e4)
    ax.set_ylabel("median final error (mHa)"); ax.set_title("(b) answer: error at the stationary stop", fontsize=8)
    ax.legend(frameon=False, fontsize=6, loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(SH, "figures", "fig_chem.pdf")); plt.close(fig)
    with open(os.path.join(SH, "generated", "numbers_chem.tex"), "w") as fh:
        for k, v in N.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in N.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
