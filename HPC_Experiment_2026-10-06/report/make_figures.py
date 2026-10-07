"""Figures, tables and numbers for the LaTeX report, generated from the result CSVs.

Outputs (in this folder): figures/*.pdf, generated/table_100q.tex,
generated/table_check2.tex, generated/numbers.tex.
Primary data: statevector (Stage 1) for n <= 16, exact MPS (Stage 2) for n >= 20.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "figures"); GEN = os.path.join(HERE, "generated")
os.makedirs(FIG, exist_ok=True); os.makedirs(GEN, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "lines.linewidth": 1.3, "lines.markersize": 4, "xtick.direction": "in",
    "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]
SIZES = [8, 12, 16, 20, 32, 64, 100]
FAMILIES = [("TFIM", None, r"TFIM", "h"), ("KitaevChain", 1.0, r"Kitaev, $\Delta=1$", r"\mu"),
            ("KitaevChain", 0.5, r"Kitaev, $\Delta=0.5$", r"\mu")]


# ------------------------------------------------------------------ data
def load():
    a = pd.read_csv(os.path.join(RES, "stage1_statevector.csv"))
    b = pd.read_csv(os.path.join(RES, "stage2_mps.csv"))
    d = pd.concat([a, b], ignore_index=True)
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    d["cap"] = d.hit_cap.astype(str).str.lower().eq("true")
    d["fam"] = [(m, None if np.isnan(x) else x) for m, x in zip(d.model, d.delta)]
    d["start_err"] = 100 * (d.E_init - d.exact_energy).abs() / d.exact_energy.abs()
    return d


def primary(d):
    return d[((d.stage == "S1") & (d.n_qubits <= 16)) | ((d.stage == "S2") & (d.n_qubits >= 20))]


def tie(a, b):
    return np.abs(a - b) <= np.maximum(1e-9, 0.01 * np.minimum(a, b))


def label(model, delta, param, tex=True):
    if model == "TFIM":
        return rf"TFIM, $h={param:g}$" if tex else f"TFIM h={param:g}"
    return (rf"Kitaev $\Delta={delta:g}$, $\mu={param:g}$" if tex
            else f"Kitaev d={delta:g} mu={param:g}")


def paired_table(p):
    rows = []
    m = p[(p.max_iter == 150) & p.arm.isin(["plain", "hadamard"])]
    for (model, delta, param, n), g in m.groupby(["model", "delta", "param", "n_qubits"], dropna=False):
        q = g.pivot_table(index="seed", columns="arm", values="rel_error_pct").dropna()
        s = g.pivot_table(index="seed", columns="arm", values="start_err").reindex(q.index)
        a, b = q["plain"].values, q["hadamard"].values
        t = tie(a, b)
        w, l = int(((b < a) & ~t).sum()), int(((b > a) & ~t).sum())
        ma, mb = np.median(a), np.median(b)
        rows.append(dict(model=model, delta=None if pd.isna(delta) else delta, param=param,
                         n=n, seeds=len(q), med_plain=ma, med_had=mb, gain=ma / mb,
                         wins=w, losses=l, ties=int(t.sum()),
                         start_plain=np.median(s["plain"]), start_had=np.median(s["hadamard"]),
                         passes=bool(len(q) == 10 and w >= 8 and ma >= 2 * mb)))
    return pd.DataFrame(rows)


def problem_order(tab):
    keys = []
    for model, delta, _, _ in FAMILIES:
        sub = tab[(tab.model == model) & ((tab.delta == delta) if delta is not None else tab.delta.isna())]
        for prm in sorted(sub.param.unique()):
            keys.append((model, delta, prm))
    return keys


def select(tab, model, delta, param):
    sel = (tab.model == model) & (tab.param == param)
    sel &= tab.delta.isna() if delta is None else (tab.delta == delta)
    return tab[sel]


# ------------------------------------------------------------------ figures
def fig_error_scaling(tab):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), sharey=True)
    for k, (ax, (model, delta, title, sym)) in enumerate(zip(axes, FAMILIES)):
        sub = tab[(tab.model == model) & ((tab.delta == delta) if delta is not None else tab.delta.isna())]
        handles = []
        for i, prm in enumerate(sorted(sub.param.unique())):
            g = sub[sub.param == prm].sort_values("n"); c = OI[i]
            ax.plot(g.n, g.med_plain, ls="--", marker="o", mfc="white", color=c, lw=1.0, alpha=0.9)
            ax.plot(g.n, g.med_had, ls="-", marker="s", color=c)
            handles.append(Line2D([], [], color=c, lw=1.6, label=rf"${sym}={prm:g}$"))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.minorticks_off()
        ax.set_xlim(7.2, 112); ax.set_xlabel("number of qubits $n$")
        ax.set_title(f"({'abc'[k]}) " + title)
        ax.set_ylim(2e-4, 3e2)
        ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.3, ncol=3,
                  borderaxespad=0.3, labelspacing=0.2, columnspacing=0.8, handletextpad=0.4)
    axes[0].set_ylabel("median relative error (%)")
    style = [Line2D([], [], color="0.3", ls="--", marker="o", mfc="white", label="normal start $|0\\rangle^{\\otimes n}$"),
             Line2D([], [], color="0.3", ls="-", marker="s", label="Hadamard start $|+\\rangle^{\\otimes n}$")]
    fig.legend(handles=style, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "fig_error_scaling.pdf")); plt.close(fig)


def fmt_gain(g):
    if g >= 1000:
        return f"{g/1000:.1f}k"
    if g >= 100:
        return f"{g:.0f}"
    if g >= 10:
        return f"{g:.0f}"
    return f"{g:.1f}"


def fig_gain_heatmap(tab):
    keys = problem_order(tab)
    M = np.full((len(keys), len(SIZES)), np.nan); P = np.zeros_like(M, dtype=bool)
    for i, (m, dl, pr) in enumerate(keys):
        for j, n in enumerate(SIZES):
            r = select(tab, m, dl, pr); r = r[r.n == n]
            if len(r):
                M[i, j] = r.gain.iloc[0]; P[i, j] = r.passes.iloc[0]
    fig, ax = plt.subplots(figsize=(3.42, 3.1))
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=4.0)
    im = ax.imshow(np.log10(M), cmap="RdBu_r", norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            col = "white" if abs(np.log10(v)) > 2.3 else "black"
            ax.text(j, i, fmt_gain(v), ha="center", va="center", fontsize=6.5, color=col,
                    fontweight="bold" if P[i, j] else "normal", style="normal" if P[i, j] else "italic")
            if not P[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="0.45",
                                           lw=0.6, ls=":"))
    ax.set_xticks(range(len(SIZES))); ax.set_xticklabels(SIZES)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([label(m, dl, pr) for m, dl, pr in keys], fontsize=7)
    ax.set_xlabel("number of qubits $n$")
    for y in (4.5, 7.5):
        ax.axhline(y, color="k", lw=0.8)
    ax.tick_params(top=False, right=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=[-1, 0, 1, 2, 3, 4])
    cb.ax.set_yticklabels(["0.1", "1", "10", "$10^2$", "$10^3$", "$10^4$"])
    cb.set_label("gain (normal / Hadamard)")
    fig.savefig(os.path.join(FIG, "fig_gain_heatmap.pdf")); plt.close(fig)


def fig_paired(p):
    m = p[(p.max_iter == 150) & (p.n_qubits == 100)]
    q = m.pivot_table(index=["model", "delta", "param", "seed"], columns="arm",
                      values="rel_error_pct", dropna=False).reset_index().dropna(subset=["plain", "hadamard"])
    fig, ax = plt.subplots(figsize=(2.57, 2.7))
    marks = ["o", "^", "s"]
    for k, (model, delta, title, _) in enumerate(FAMILIES):
        g = q[(q.model == model) & ((q.delta == delta) if delta is not None else q.delta.isna())]
        ax.scatter(g.plain, g.hadamard, s=14, marker=marks[k], color=OI[k], alpha=0.85,
                   edgecolor="none", label=title)
    lo, hi = 1e-4, 30
    xs = np.array([lo, hi])
    ax.plot(xs, xs, "k-", lw=0.8)
    for f in (10, 1000):
        ax.plot(xs, xs / f, color="0.55", lw=0.6, ls=":")
    ax.text(5e-4, 5e-4 * 2.0, "equal error", fontsize=6.5, rotation=45, ha="left", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("normal start: relative error (%)"); ax.set_ylabel("Hadamard start: relative error (%)")
    ax.legend(loc="upper left", frameon=False, borderaxespad=0.3)
    ax.set_title(r"$n=100$: 110 seed pairs")
    fig.savefig(os.path.join(FIG, "fig_paired_100q.pdf")); plt.close(fig)


def check2_table(d):
    s1 = d[(d.stage == "S1") & d.n_qubits.isin([12, 16])]
    rows = []
    for (model, delta, param, n), g in s1.groupby(["model", "delta", "param", "n_qubits"], dropna=False):
        pick = lambda arm, it: g[(g.arm == arm) & (g.max_iter == it)].set_index("seed").rel_error_pct
        p150, p1000, h150 = pick("plain", 150), pick("plain", 1000), pick("hadamard", 150)
        it = lambda arm, mi: g[(g.arm == arm) & (g.max_iter == mi)].n_iter.median()
        idx = p150.index.intersection(p1000.index).intersection(h150.index)
        r = p1000[idx].median() / h150[idx].median()
        verdict = "catches up" if r <= 1.1 else ("does not catch up" if r >= 2 else "partial")
        rows.append(dict(model=model, delta=None if pd.isna(delta) else delta, param=param, n=n,
                         p150=p150[idx].median(), p1000=p1000[idx].median(), h150=h150[idx].median(),
                         ratio=r, beats=int(((h150[idx] < p1000[idx]) & ~tie(h150[idx], p1000[idx])).sum()),
                         verdict=verdict, it_p1000=it("plain", 1000), it_h150=it("hadamard", 150)))
    return pd.DataFrame(rows)


def fig_speed(p, c2):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    m = p[(p.max_iter == 150) & p.arm.isin(["plain", "hadamard"])]
    for arm, lab, c, ls, mk in (("plain", "normal start", OI[0], "--", "o"),
                                ("hadamard", "Hadamard start", OI[3], "-", "s")):
        g = m[m.arm == arm].groupby("n_qubits").n_iter
        ax.fill_between(g.median().index, g.quantile(0.1).values, g.quantile(0.9).values,
                        color=c, alpha=0.15, lw=0)
        ax.plot(g.median().index, g.median().values, ls=ls, marker=mk, color=c,
                mfc="white" if arm == "plain" else c, label=lab)
    ax.axhline(150, color="k", ls=":", lw=0.8)
    ax.text(100, 143, "iteration limit", ha="right", va="top", fontsize=7)
    ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES); ax.minorticks_off()
    ax.set_xlabel("number of qubits $n$"); ax.set_ylabel("L-BFGS-B iterations used")
    ax.set_ylim(0, 160); ax.legend(loc="center right", frameon=False)
    ax.set_title("(a) Iterations used (median, 10th–90th percentile)")

    c = c2[c2.n == 16].copy()
    keys = [k for k in problem_order(c.rename(columns={}))]
    y = np.arange(len(keys))[::-1]
    for yi, (mdl, dl, pr) in zip(y, keys):
        r = select(c, mdl, dl, pr).iloc[0]
        bx.plot([r.h150, r.p150], [yi, yi], color="0.8", lw=0.8, zorder=1)
        bx.scatter(r.p150, yi, marker="o", s=18, facecolor="white", edgecolor=OI[0], zorder=3)
        bx.scatter(r.p1000, yi, marker="D", s=16, color="0.35", zorder=3)
        bx.scatter(r.h150, yi, marker="s", s=18, color=OI[3], zorder=4)
    bx.set_yticks(y); bx.set_yticklabels([label(m_, d_, p_) for m_, d_, p_ in keys], fontsize=7)
    bx.set_xscale("log"); bx.set_xlabel("median relative error at $n=16$ (%)")
    bx.tick_params(right=False)
    for yy in (y[4] - 0.5, y[7] - 0.5):
        bx.axhline(yy, color="0.6", lw=0.5)
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=OI[0], label="normal, 150 it."),
         Line2D([], [], marker="D", ls="", color="0.35", label="normal, 1000 it."),
         Line2D([], [], marker="s", ls="", color=OI[3], label="Hadamard, 150 it.")]
    bx.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False,
              handletextpad=0.3, columnspacing=1.0)
    bx.set_title(r"(b) Check 2 at $n=16$: normal start given 1000 iterations")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, "fig_speed_check2.pdf")); plt.close(fig)


# ------------------------------------------------------------------ tables / numbers
def pct(x):
    if x >= 1:
        return f"{x:.2f}"
    if x >= 0.01:
        return f"{x:.3f}"
    if x >= 1e-3:
        return f"{x:#.2g}"
    e = int(np.floor(np.log10(x)))
    return rf"{x / 10**e:.1f}\,{{\times}}10^{{{e}}}"


def num(x):
    s = pct(x)
    return f"${s}$" if "times" in s else s


def table_100q(tab):
    t = tab[tab.n == 100]
    lines = []
    for m, dl, pr in problem_order(t):
        r = select(t, m, dl, pr).iloc[0]
        wins = f"{r.wins}/10" + (f" ({r.ties} tie)" if r.ties == 1 else (f" ({r.ties} ties)" if r.ties else ""))
        gain = f"{r.gain:,.0f}" if r.gain >= 100 else f"{r.gain:.1f}"
        lines.append(f"{label(m, dl, pr)} & {r.start_plain:.0f} & {r.start_had:.0f} & "
                     f"{num(r.med_plain)} & {num(r.med_had)} & {gain} & {wins} \\\\")
    head = (r"\begin{tabular}{@{}lrrrrrl@{}}" "\n" r"\toprule" "\n"
            r" & \multicolumn{2}{c}{start error (\%)} & \multicolumn{2}{c}{final error (\%)} & & \\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
            r"Problem & normal & Hadamard & normal & Hadamard & gain & Hadamard wins\\" "\n" r"\midrule" "\n")
    open(os.path.join(GEN, "table_100q.tex"), "w").write(
        head + "\n".join(lines) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def table_check2(c2):
    lines = []
    for m, dl, pr in problem_order(c2):
        for n in (12, 16):
            r = select(c2, m, dl, pr); r = r[r.n == n].iloc[0]
            name = label(m, dl, pr) if n == 12 else ""
            v = r.verdict if n == 16 else ""
            lines.append(f"{name} & {n} & {num(r.p150)} & {num(r.p1000)} & {num(r.h150)} & "
                         f"{r.ratio:.2f} & {r.beats}/10 & {v} \\\\")
        lines.append(r"\addlinespace[1pt]")
    head = (r"\begin{tabular}{@{}lrrrrrrl@{}}" "\n" r"\toprule" "\n"
            r"Problem & $n$ & normal 150 & normal 1000 & Hadamard 150 & ratio & wins & verdict ($n=16$)\\" "\n"
            r"\midrule" "\n")
    open(os.path.join(GEN, "table_check2.tex"), "w").write(
        head + "\n".join(lines[:-1]) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def numbers(d, p, tab, c2):
    N = {}
    N["NrunsSone"] = int((d.stage == "S1").sum()); N["NrunsStwo"] = int((d.stage == "S2").sum())
    s1 = d[d.stage == "S1"]
    c1 = s1[(s1.n_qubits == 8) & s1.arm.isin(["hadamard", "aqft2frac_before"])].pivot_table(
        index=["model", "delta", "param", "seed"], columns="arm", values="final_energy", dropna=False).dropna()
    N["checkOnePairs"] = len(c1)
    N["checkOneMaxdE"] = f"{(c1.hadamard - c1.aqft2frac_before).abs().max():.1g}"
    k = ["model", "param", "delta", "n_qubits", "arm", "seed", "max_iter"]
    a = d[d.stage == "S1"].copy(); b = d[d.stage == "S2"].copy()
    for x in (a, b):
        x["delta"] = x["delta"].fillna(-1)
    mm = a.merge(b, on=k, suffixes=("_sv", "_mps"))
    conv = mm[~mm.cap_sv & ~mm.cap_mps]
    N["overlapRuns"] = len(mm); N["overlapConv"] = len(conv)
    N["overlapConvMax"] = sci((conv.rel_error_pct_sv - conv.rel_error_pct_mps).abs().max())
    N["overlapMed"] = sci((mm.rel_error_pct_sv - mm.rel_error_pct_mps).abs().median())
    m = p[(p.max_iter == 150) & p.arm.isin(["plain", "hadamard"])]
    N["capPlain"] = f"{100 * m[m.arm == 'plain'].cap.mean():.0f}"
    N["capPlainHundred"] = f"{100 * m[(m.arm == 'plain') & (m.n_qubits == 100)].cap.mean():.0f}"
    N["capHad"] = f"{100 * m[m.arm == 'hadamard'].cap.mean():.1f}"
    N["itHad"] = f"{m[m.arm == 'hadamard'].n_iter.median():.0f}"
    for n, w in zip(SIZES, ["Eight", "Twelve", "Sixteen", "Twenty", "ThirtyTwo", "SixtyFour", "Hundred"]):
        N["pass" + w] = int(tab[tab.n == n].passes.sum())
    big = tab[(tab.n >= 32) & tab.passes]
    N["gainMinBig"] = f"{big.gain.min():.1f}"; N["gainMaxBig"] = f"{big.gain.max():,.0f}"
    c16 = c2[c2.n == 16]
    for v, w in (("catches up", "Catch"), ("partial", "Partial"), ("does not catch up", "NoCatch")):
        N["checkTwo" + w] = int((c16.verdict == v).sum())
    cu = c16[c16.verdict == "catches up"]
    N["ckItNormMin"] = f"{cu.it_p1000.min():.0f}"; N["ckItNormMax"] = f"{cu.it_p1000.max():.0f}"
    N["ckItHadMin"] = f"{cu.it_h150.min():.0f}"; N["ckItHadMax"] = f"{cu.it_h150.max():.0f}"
    rr = cu.it_p1000 / cu.it_h150
    N["ckSpeedMin"] = f"{rr.min():.0f}"; N["ckSpeedMax"] = f"{rr.max():.0f}"
    tf3 = select(tab, "TFIM", None, 3.0).set_index("n")
    N["tfThreeHadEight"] = pct(tf3.med_had[8]); N["tfThreeHadHundred"] = pct(tf3.med_had[100])
    N["tfThreePlainEight"] = pct(tf3.med_plain[8]); N["tfThreePlainHundred"] = pct(tf3.med_plain[100])
    kd = select(tab, "KitaevChain", 0.5, 2.0).set_index("n")
    N["kdStartPlain"] = f"{kd.start_plain[100]:.0f}"; N["kdStartHad"] = f"{kd.start_had[100]:.0f}"
    N["kdGain"] = f"{kd.gain[100]:.0f}"
    # per-seed gains in the passing cells at n >= 32 (the macro range above is over MEDIANS)
    pp = p[(p.max_iter == 150) & p.arm.isin(["plain", "hadamard"]) & (p.n_qubits >= 32)]
    pv = pp.pivot_table(index=["model", "delta", "param", "n_qubits", "seed"], columns="arm",
                        values="rel_error_pct", dropna=False).dropna().reset_index()
    passing = set(map(tuple, tab[(tab.n >= 32) & tab.passes][["model", "param", "n"]].values.tolist()))
    pv = pv[[(m, pr, n) in passing for m, pr, n in zip(pv.model, pv.param, pv.n_qubits)]]
    r = pv.plain / pv.hadamard
    N["gainSeedMinBig"] = f"{r.min():.1f}"; N["gainSeedMaxBig"] = f"{r.max():,.0f}"
    hi = m[m.arm == "hadamard"].groupby("n_qubits").n_iter.median()
    N["itHadMin"] = f"{hi.min():.0f}"; N["itHadMax"] = f"{hi.max():.0f}"
    # how much the median error grows from n = 8 to n = 100 (per problem), for each start
    gr = tab.set_index(["model", "delta", "param", "n"])
    g8 = tab[tab.n == 8].set_index(["model", "delta", "param"]); g100 = tab[tab.n == 100].set_index(["model", "delta", "param"])
    N["hadGrowMax"] = f"{(g100.med_had / g8.med_had).max():.1f}"; N["plainGrowMax"] = f"{(g100.med_plain / g8.med_plain).max():.0f}"
    g32 = tab[tab.n == 32].set_index(["model", "delta", "param"])
    N["gainGrowCount"] = int((g100.gain > g32.gain).sum())
    capped = mm[mm.cap_sv | mm.cap_mps]
    rel = (capped.rel_error_pct_sv - capped.rel_error_pct_mps).abs() / capped[["rel_error_pct_sv", "rel_error_pct_mps"]].min(axis=1)
    N["overlapCapMedRel"] = f"{100 * rel.median():.1f}"
    N["overlapCapMaxPP"] = f"{(capped.rel_error_pct_sv - capped.rel_error_pct_mps).abs().max():.1f}"
    import json
    v = json.load(open(os.path.join(RES, "validation_mps.json")))["summary"]
    N["valChecks"] = v["checks"]; N["valE"] = sci(v["max_energy_diff"]); N["valG"] = sci(v["max_gradient_diff"])
    with open(os.path.join(GEN, "numbers.tex"), "w") as fh:
        for key, val in N.items():
            fh.write(f"\\newcommand{{\\{key}}}{{{val}}}\n")
    return N


def sci(x):
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x)))); mnt = x / 10 ** e
    return rf"{mnt:.1f}\times 10^{{{e}}}"


def main():
    d = load(); p = primary(d)
    tab = paired_table(p); c2 = check2_table(d)
    fig_error_scaling(tab); fig_gain_heatmap(tab); fig_paired(p); fig_speed(p, c2)
    table_100q(tab); table_check2(c2)
    N = numbers(d, p, tab, c2)
    for k, v in N.items():
        print(f"{k:20s} {v}")
    print(c2[c2.n == 16][["model", "delta", "param", "p150", "p1000", "h150", "ratio", "verdict"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
