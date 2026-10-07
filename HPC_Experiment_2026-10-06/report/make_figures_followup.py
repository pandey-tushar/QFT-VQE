"""Figures, tables and numbers for the follow-up stages (3, 4, 5), from the result files.

Outputs: figures/fig_check2_scaling.pdf, fig_depth.pdf, fig_compression.pdf,
fig_ring_heatmap.pdf; generated/table_stage3.tex, table_depth.tex, table_q3.tex,
table_ring_fft.tex, numbers_followup.tex.
Error = true relative error (%) of the circuit state; Stage-4 compressed runs were
re-evaluated with the exact simulator.
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from make_figures import (FIG, GEN, RES, OI, label, tie, sci, pct, num, fmt_gain)

FAM_KEYS = [("TFIM", None), ("KitaevChain", 1.0), ("KitaevChain", 0.5)]
PROB_ORDER = ([("TFIM", None, h) for h in (0.5, 1.0, 1.5, 2.0, 3.0)]
              + [("KitaevChain", 1.0, m) for m in (0.5, 1.0, 2.0)]
              + [("KitaevChain", 0.5, m) for m in (0.5, 1.0, 2.0)])


def _delta(x):
    return pd.to_numeric(x, errors="coerce")


def _key(m, d, p):
    return (m, None if (d is None or (isinstance(d, float) and np.isnan(d))) else float(d), float(p))


def fam_color(m, d):
    return {("TFIM", None): OI[0], ("KitaevChain", 1.0): OI[1], ("KitaevChain", 0.5): OI[2]}[(m, d)]


# ------------------------------------------------------------------ Stage 3 (+ Check 2 at 12/16)
def stage3_table():
    s1 = pd.read_csv(os.path.join(RES, "stage1_statevector.csv")); s1["delta"] = _delta(s1["delta"])
    s2 = pd.read_csv(os.path.join(RES, "stage2_mps.csv")); s2["delta"] = _delta(s2["delta"])
    s3 = pd.read_csv(os.path.join(RES, "stage3_check2_large.csv")); s3["delta"] = _delta(s3["delta"])
    s5 = pd.read_csv(os.path.join(RES, "stage5_ring.csv")); s5["delta"] = _delta(s5["delta"])
    s5 = s5[~s5.opt_message.astype(str).str.startswith("ERROR")]
    rows = []
    for (m, d, p) in PROB_ORDER:
        sel = lambda x: x[(x.model == m) & (x.param == p) & ((x.delta.isna()) if d is None else (x.delta == d))]
        a1, a2, a3, a5 = sel(s1), sel(s2), sel(s3), sel(s5)
        for n in (12, 16):
            g = a1[a1.n_qubits == n]
            p1000 = g[(g.arm == "plain") & (g.max_iter == 1000)]; h150 = g[(g.arm == "hadamard") & (g.max_iter == 150)]
            rows.append(dict(m=m, d=d, p=p, n=n, chain="open", ratio=p1000.rel_error_pct.median() / h150.rel_error_pct.median(),
                             capped=float((p1000.n_iter >= 1000).mean())))
        for n in (32, 64, 100):
            p1000 = a3[a3.n_qubits == n]; h150 = a2[(a2.n_qubits == n) & (a2.arm == "hadamard")]
            rows.append(dict(m=m, d=d, p=p, n=n, chain="open", ratio=p1000.rel_error_pct.median() / h150.rel_error_pct.median(),
                             capped=float((p1000.n_iter >= 1000).mean())))
        for n in (32, 100):
            g = a5[a5.n_qubits == n]
            p1000 = g[(g.arm == "plain") & (g.max_iter == 1000)]; h150 = g[(g.arm == "hadamard") & (g.max_iter == 150)]
            rows.append(dict(m=m, d=d, p=p, n=n, chain="ring", ratio=p1000.rel_error_pct.median() / h150.rel_error_pct.median(),
                             capped=float((p1000.n_iter >= 1000).mean())))
    t = pd.DataFrame(rows)
    t["verdict"] = np.where(t.ratio <= 1.1, "C", np.where(t.ratio >= 2, "N", "P"))
    return t


def fig_check2_scaling(t):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.6, 1]), sharey=True)
    for ax, chain, sizes, title in ((axes[0], "open", [12, 16, 32, 64, 100], "(a) open chains"),
                                    (axes[1], "ring", [32, 100], "(b) rings")):
        for (m, d, p) in PROB_ORDER:
            g = t[(t.m == m) & (t.p == p) & ((t.d.isna()) if d is None else (t.d == d)) & (t.chain == chain)].sort_values("n")
            c = fam_color(m, d)
            ax.plot(g.n, g.ratio, "-", color=c, lw=0.8, alpha=0.7)
            for _, r in g.iterrows():
                ax.plot(r.n, r.ratio, "o", ms=3.5, color=c, mfc=c if r.capped < 0.5 else "white")
        ax.axhspan(1 / 1.5, 1.1, color="0.85", lw=0); ax.axhline(2, color="k", ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(sizes); ax.minorticks_off()
        ax.set_xlim(sizes[0] / 1.15, sizes[-1] * 1.15); ax.set_ylim(0.5, 6e3); ax.set_xlabel("number of qubits $n$"); ax.set_title(title)
    axes[0].set_ylabel(r"median error ratio $r$" + "\n" + r"(normal, 1000 it.) / (Hadamard, 150 it.)")
    axes[0].text(11.2, 0.76, "catches up ($r\\leq1.1$)", fontsize=7, color="0.3")
    axes[0].text(11.2, 2.25, "does not catch up ($r\\geq2$)", fontsize=7, color="0.2")
    h = [Line2D([], [], color=fam_color(*k), marker="o", lw=0.8, label=lab) for k, lab in
         zip(FAM_KEYS, ["TFIM", "Kitaev $\\Delta=1$", "Kitaev $\\Delta=0.5$"])]
    h += [Line2D([], [], color="0.4", marker="o", ls="", mfc="white", label="$\\geq$ half of normal-start runs at the 1000 cap")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=7.5)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(os.path.join(FIG, "fig_check2_scaling.pdf")); plt.close(fig)


def table_stage3(t):
    def cell(m, d, p, n, chain):
        r = t[(t.m == m) & (t.p == p) & ((t.d.isna()) if d is None else (t.d == d)) & (t.n == n) & (t.chain == chain)].iloc[0]
        s = f"{r.ratio:.2f}" if r.ratio < 10 else f"{r.ratio:,.0f}"
        sym = {"C": r"\,\textsc{c}", "P": r"\,\textsc{p}", "N": r"\,\textbf{\textsc{n}}"}[r.verdict]
        return s + sym + (r"$^\dagger$" if r.capped >= 0.5 else "")
    lines = [r"\begin{tabular}{@{}lrrrrr|rr@{}}", r"\toprule",
             r" & \multicolumn{5}{c|}{open chain} & \multicolumn{2}{c}{ring}\\",
             r"Problem & $n=12$ & $16$ & $32$ & $64$ & $100$ & $32$ & $100$\\", r"\midrule"]
    for (m, d, p) in PROB_ORDER:
        cs = [cell(m, d, p, n, "open") for n in (12, 16, 32, 64, 100)] + [cell(m, d, p, n, "ring") for n in (32, 100)]
        lines.append(label(m, d, p) + " & " + " & ".join(cs) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_stage3.tex"), "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ Stage 4
def load_s4():
    d = pd.read_csv(os.path.join(RES, "stage4_depth.csv"))
    d = d[~d.opt_message.astype(str).str.startswith("ERROR")].drop_duplicates("run_key", keep="last")
    d["delta"] = _delta(d["delta"])
    d["cfg"] = d.method + d.chi.fillna(0).astype(int).astype(str).replace("0", "")
    return d


S4_PROBS = [("TFIM", None, 0.5), ("TFIM", None, 1.0), ("KitaevChain", 0.5, 0.5), ("KitaevChain", 0.5, 1.0)]


def s4_cell(d, m, dl, p, n, L, arm, cfg):
    g = d[(d.model == m) & (d.param == p) & ((d.delta.isna()) if dl is None else (d.delta == dl)) &
          (d.n_qubits == n) & (d.layers == L) & (d.arm == arm) & (d.cfg == cfg)]
    return g.set_index("seed").rel_error_pct.sort_index()


def fig_depth(d):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.35), sharey=True)
    for ax, (m, dl, p) in zip(axes, S4_PROBS):
        for arm, c, mk in (("plain", OI[0], "o"), ("hadamard", OI[3], "s")):
            for n, ls, a in ((100, "-", 1.0), (32, "--", 0.55)):
                xs, ys = [], []
                for L in (2, 4, 6):
                    e = s4_cell(d, m, dl, p, n, L, arm, "exact"); xs.append(L); ys.append(e.median())
                    if n == 100:
                        ax.plot([L] * len(e), e.values, mk, ms=2, color=c, alpha=0.35, mfc="none")
                ax.plot(xs, ys, ls, marker=mk, color=c, alpha=a, mfc=c if n == 100 else "white")
                e8 = s4_cell(d, m, dl, p, n, 8, arm, "svd32")
                ax.plot([6, 8], [ys[-1], e8.median()], ":", color=c, alpha=a)
                ax.plot(8, e8.median(), mk, color=c, alpha=a, mfc="white")
        ax.set_yscale("log"); ax.set_xticks([2, 4, 6, 8]); ax.set_xlabel("layers $L$")
        ax.set_title(label(m, dl, p), fontsize=8.5)
    axes[0].set_ylabel("median relative error (%)")
    h = [Line2D([], [], color=OI[0], marker="o", label="normal start"),
         Line2D([], [], color=OI[3], marker="s", label="Hadamard start"),
         Line2D([], [], color="0.3", ls="-", label="$n=100$"), Line2D([], [], color="0.3", ls="--", label="$n=32$"),
         Line2D([], [], color="0.3", ls=":", marker="o", mfc="white", label="$L=8$: SVD $\\chi=32$")]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.09), fontsize=7.5)
    fig.tight_layout(w_pad=0.3)
    fig.savefig(os.path.join(FIG, "fig_depth.pdf")); plt.close(fig)


def table_depth(d):
    lines = [r"\begin{tabular}{@{}llrrrr|rrr@{}}", r"\toprule",
             r" & & \multicolumn{4}{c|}{median error (\%), $n=100$} & \multicolumn{3}{c}{Hadamard gain (wins/5)}\\",
             r"Problem & start & $L=2$ & $L=4$ & $L=6$ & $L=8^\ast$ & $L=2$ & $L=4$ & $L=6$\\", r"\midrule"]
    for (m, dl, p) in S4_PROBS:
        for arm, nm in (("plain", "normal"), ("hadamard", "Hadamard")):
            es = [num(s4_cell(d, m, dl, p, 100, L, arm, "exact").median()) for L in (2, 4, 6)]
            es.append(num(s4_cell(d, m, dl, p, 100, 8, arm, "svd32").median()))
            gains = []
            if arm == "plain":
                for L in (2, 4, 6):
                    a = s4_cell(d, m, dl, p, 100, L, "plain", "exact"); b = s4_cell(d, m, dl, p, 100, L, "hadamard", "exact")
                    w = int(((b.values < a.values) & ~tie(a.values, b.values)).sum())
                    g = a.median() / b.median()
                    gains.append(f"\\multirow{{2}}{{*}}{{{g:.1f} ({w})}}" if g < 100 else f"\\multirow{{2}}{{*}}{{{g:,.0f} ({w})}}")
            else:
                gains = ["", "", ""]
            name = label(m, dl, p) if arm == "plain" else ""
            lines.append(f"{name} & {nm} & " + " & ".join(es) + " & " + " & ".join(gains) + r"\\")
        lines.append(r"\addlinespace[2pt]")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_depth.tex"), "w").write("\n".join(lines) + "\n")


def q_stats(d):
    q1 = []; q2 = []; q3 = []; q4 = []
    for (m, dl, p) in S4_PROBS:
        for n in (32, 100):
            for arm in ("plain", "hadamard"):
                e2 = s4_cell(d, m, dl, p, n, 2, arm, "exact")
                for L in (4, 6):
                    eL = s4_cell(d, m, dl, p, n, L, arm, "exact")
                    q1.append(dict(m=m, d=dl, p=p, n=n, arm=arm, L=L, gain=e2.median() / eL.median()))
                ex6 = s4_cell(d, m, dl, p, n, 6, arm, "exact")
                for cfg in ("svd16", "svd32", "cutoff64"):
                    q3.append(dict(arm=arm, cfg=cfg, n=n, ratio=s4_cell(d, m, dl, p, n, 6, arm, cfg).median() / ex6.median()))
                q4.append(dict(arm=arm, n=n, gain=ex6.median() / s4_cell(d, m, dl, p, n, 8, arm, "svd32").median()))
            for L in (2, 4, 6):
                a = s4_cell(d, m, dl, p, n, L, "plain", "exact"); b = s4_cell(d, m, dl, p, n, L, "hadamard", "exact")
                w = int(((b.values < a.values) & ~tie(a.values, b.values)).sum())
                q2.append(dict(m=m, p=p, n=n, L=L, wins=w, gain=a.median() / b.median(),
                               passes=bool(w >= 4 and a.median() >= 2 * b.median())))
    return pd.DataFrame(q1), pd.DataFrame(q2), pd.DataFrame(q3), pd.DataFrame(q4)


def table_q3(q3):
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Start & SVD $\chi=16$ & SVD $\chi=32$ & cutoff $\varepsilon=10^{-6}$\\", r"\midrule"]
    for arm, nm in (("hadamard", "Hadamard"), ("plain", "normal")):
        cells = []
        for cfg in ("svd16", "svd32", "cutoff64"):
            g = q3[(q3.arm == arm) & (q3.cfg == cfg)]
            k = int((g.ratio <= 1.1).sum())
            cells.append(f"{k}/{len(g)} \\; ({g.ratio.max():.2f})")
        lines.append(f"{nm} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_q3.tex"), "w").write("\n".join(lines) + "\n")


def fig_compression():
    a = pd.read_csv(os.path.join(RES, "stage4_accuracy.csv"))
    a = a[(a.n_qubits == 100) & (a.layers == 6)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, angles, title in ((axes[0], "start", "(a) VQE start angles"), (axes[1], "optimised", "(b) optimised angles")):
        for arm, c in (("plain", OI[0]), ("hadamard", OI[3])):
            g = a[(a.angles == angles) & (a.arm == arm)]
            for meth, mk, ls in (("svd", "o", "-"), ("fit", "^", "--")):
                s = g[g.method == meth].groupby("chi").agg(b=("mean_bond", "median"), e=("energy_rel_err", "median")).reset_index()
                ax.plot(s.b, np.maximum(s.e, 1e-16), ls, marker=mk, color=c, mfc="white" if meth == "fit" else c, ms=4)
            s = g[g.method == "cutoff"].groupby("eps").agg(b=("mean_bond", "median"), e=("energy_rel_err", "median")).reset_index()
            ax.plot(s.b, np.maximum(s.e, 1e-16), "D", color=c, ms=4, mfc="none")
        ax.axvline(64, color="0.5", ls=":", lw=0.8); ax.text(60, 3e-15, "exact\nbond 64", fontsize=6.5, ha="right", color="0.4")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylim(1e-16, 5)
        ax.set_xlabel("mean bond dimension"); ax.set_title(title)
    axes[0].set_ylabel("relative energy error vs exact state")
    h = [Line2D([], [], color=OI[0], lw=1.5, label="normal start"), Line2D([], [], color=OI[3], lw=1.5, label="Hadamard start"),
         Line2D([], [], color="0.3", marker="o", label="SVD ($\\chi=4$–32)"),
         Line2D([], [], color="0.3", marker="^", ls="--", mfc="white", label="variational fit"),
         Line2D([], [], color="0.3", marker="D", ls="", mfc="none", label="adaptive cutoff ($\\varepsilon=10^{-4}$–$10^{-8}$)")]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=7)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(os.path.join(FIG, "fig_compression.pdf")); plt.close(fig)
    return a


# ------------------------------------------------------------------ Stage 5
def ring_table():
    r = pd.read_csv(os.path.join(RES, "stage5_ring.csv"))
    r = r[~r.opt_message.astype(str).str.startswith("ERROR")]; r["delta"] = _delta(r["delta"])
    rows = []
    for (m, d, p) in PROB_ORDER:
        for n in (8, 16, 32, 64, 100):
            g = r[(r.model == m) & (r.param == p) & ((r.delta.isna()) if d is None else (r.delta == d)) &
                  (r.n_qubits == n) & (r.max_iter == 150)]
            q = g.pivot_table(index="seed", columns="arm", values="rel_error_pct").dropna()
            a, b = q["plain"].values, q["hadamard"].values
            w = int(((b < a) & ~tie(a, b)).sum())
            rows.append(dict(m=m, d=d, p=p, n=n, med_plain=np.median(a), med_had=np.median(b), gain=np.median(a) / np.median(b),
                             wins=w, passes=bool(len(q) == 10 and w >= 8 and np.median(a) >= 2 * np.median(b))))
    return pd.DataFrame(rows), r


def fig_ring_heatmap(rt):
    sizes = [8, 16, 32, 64, 100]
    M = np.full((len(PROB_ORDER), len(sizes)), np.nan); P = np.zeros_like(M, dtype=bool)
    for i, (m, d, p) in enumerate(PROB_ORDER):
        for j, n in enumerate(sizes):
            r = rt[(rt.m == m) & (rt.p == p) & ((rt.d.isna()) if d is None else (rt.d == d)) & (rt.n == n)].iloc[0]
            M[i, j], P[i, j] = r.gain, r.passes
    fig, ax = plt.subplots(figsize=(3.42, 3.1))
    im = ax.imshow(np.log10(M), cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=4.0), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; col = "white" if abs(np.log10(v)) > 2.3 else "black"
            ax.text(j, i, fmt_gain(v), ha="center", va="center", fontsize=6.5, color=col,
                    fontweight="bold" if P[i, j] else "normal", style="normal" if P[i, j] else "italic")
            if not P[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="0.45", lw=0.6, ls=":"))
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels(sizes)
    ax.set_yticks(range(len(PROB_ORDER))); ax.set_yticklabels([label(m, d, p) for m, d, p in PROB_ORDER], fontsize=7)
    ax.set_xlabel("number of qubits $n$ (ring)")
    for y in (4.5, 7.5):
        ax.axhline(y, color="k", lw=0.8)
    ax.tick_params(top=False, right=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=[-1, 0, 1, 2, 3, 4])
    cb.ax.set_yticklabels(["0.1", "1", "10", "$10^2$", "$10^3$", "$10^4$"]); cb.set_label("gain (normal / Hadamard)")
    fig.savefig(os.path.join(FIG, "fig_ring_heatmap.pdf")); plt.close(fig)


def table_ring_fft():
    f = pd.read_csv(os.path.join(RES, "stage5_ring_fft.csv"))
    f = f[f.n == 6]
    names = {"none": "none", "QFT": "QFT", "FFFT-P": "FFFT, periodic $k$", "FFFT-A": "FFFT, antiperiodic $k$"}
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Model ($n=6$ ring) & transform & off-diag. & even sector & odd sector & g.s.\ weight & settings\\", r"\midrule"]
    for model in ("TightBinding", "Heisenberg", "TFIM-JW"):
        for tr in ("none", "QFT", "FFFT-P", "FFFT-A"):
            r = f[(f.model == model) & (f["transform"] == tr)].iloc[0]
            fmt = lambda x: "--" if pd.isna(x) else (f"{x:.2f}" if x > 1e-12 else "0")
            lines.append(f"{model if tr == 'none' else ''} & {names[tr]} & {fmt(r.off_all)} & {fmt(r.off_even)} & "
                         f"{fmt(r.off_odd)} & {r.gs_basis:.2f} & {int(r.settings)}\\\\")
        lines.append(r"\addlinespace[2pt]")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_ring_fft.tex"), "w").write("\n".join(lines) + "\n")
    return pd.read_csv(os.path.join(RES, "stage5_ring_fft.csv"))


def table_reverse():
    r = pd.read_csv(os.path.join(RES, "reverse_ladder_n12.csv")); r["delta"] = _delta(r["delta"])
    lines = [r"\begin{tabular}{@{}lrrr|rrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c|}{forward ladder (this study)} & \multicolumn{3}{c}{reversed ladder (Qiskit default)}\\",
             r"Problem ($n=12$) & $\ket{0}$ & $\ket{+}$ & $\ket{+}$ wins & $\ket{0}$ & $\ket{+}$ & $\ket{+}$ wins\\", r"\midrule"]
    for (m, d, p) in [("TFIM", None, 1.0), ("TFIM", None, 2.0), ("KitaevChain", 0.5, 0.5), ("KitaevChain", 0.5, 2.0)]:
        g = r[(r.model == m) & (r.param == p) & ((r.delta.isna()) if d is None else (r.delta == d))]
        cells = []
        for lad in ("forward", "reverse"):
            z = g[(g.ladder == lad) & (g.start == "zero")].sort_values("seed").rel_error_pct.values
            pl = g[(g.ladder == lad) & (g.start == "plus")].sort_values("seed").rel_error_pct.values
            cells += [num(np.median(z)), num(np.median(pl)), f"{int((pl < z).sum())}/5"]
        lines.append(label(m, d, p) + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(GEN, "table_reverse.tex"), "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ numbers
def main():
    N = {}
    t3 = stage3_table(); fig_check2_scaling(t3); table_stage3(t3)
    for n in (32, 64, 100):
        g = t3[(t3.chain == "open") & (t3.n == n)]
        N[f"sThree{['', 'A', 'B', 'C'][[32, 64, 100].index(n) + 1]}C"] = int((g.verdict == "C").sum())
        N[f"sThree{['', 'A', 'B', 'C'][[32, 64, 100].index(n) + 1]}P"] = int((g.verdict == "P").sum())
        N[f"sThree{['', 'A', 'B', 'C'][[32, 64, 100].index(n) + 1]}N"] = int((g.verdict == "N").sum())
        N[f"sThreeCap{['A', 'B', 'C'][[32, 64, 100].index(n)]}"] = f"{100 * t3[(t3.chain == 'open') & (t3.n == n)].capped.mean():.0f}"
    for n, w in ((12, "Twelve"), (16, "Sixteen")):
        g = t3[(t3.chain == "open") & (t3.n == n)]
        N["sThree" + w + "C"] = int((g.verdict == "C").sum())
    big = t3[(t3.chain == "open") & (t3.n.isin([64, 100])) & (t3.verdict == "N")]
    N["sThreeNcapped"] = int((big.capped >= 0.8).sum()); N["sThreeNtotal"] = len(big)
    rg = t3[(t3.chain == "ring") & (t3.n == 100)]
    N["ringCheckN"] = int((rg.verdict == "N").sum())
    rg32 = t3[(t3.chain == "ring") & (t3.n == 32)]
    N["ringCheckThirtyTwoC"] = int((rg32.verdict == "C").sum()); N["ringCheckThirtyTwoP"] = int((rg32.verdict == "P").sum())
    N["ringCheckThirtyTwoN"] = int((rg32.verdict == "N").sum())
    d = load_s4(); fig_depth(d); table_depth(d)
    q1, q2, q3, q4 = q_stats(d); table_q3(q3)
    N["qOneTrue"] = int((q1.gain >= 2).sum()); N["qOneTotal"] = len(q1)
    tf = q1[(q1.m == "TFIM") & (q1.p == 0.5) & (q1.arm == "hadamard")]
    N["qOneTfMin"] = f"{tf.gain.min():.0f}"; N["qOneTfMax"] = f"{tf.gain.max():.0f}"
    other = q1[~((q1.m == "TFIM") & (q1.p == 0.5)) & (q1.arm == "hadamard")]
    N["qOneOtherMax"] = f"{100 * (other.gain.max() - 1):.0f}"
    N["qTwoPass"] = int(q2.passes.sum()); N["qTwoTotal"] = len(q2); N["qTwoAllWins"] = int((q2.wins == 5).sum())
    q2h = q2[(q2.n == 100)]
    N["qTwoGainMinH"] = f"{q2h[q2h.passes].gain.min():.1f}"; N["qTwoGainMaxH"] = f"{q2h.gain.max():.0f}"
    N["qFourGainMaxH"] = f"{q4[q4.arm == 'hadamard'].gain.max():.2f}"; N["qFourGainMinH"] = f"{q4[q4.arm == 'hadamard'].gain.min():.2f}"
    N["qFourBetter"] = int((q4.gain >= 2).sum()); N["qFourTotal"] = len(q4)
    ex = d[d.method == "exact"]
    N["capNormLsix"] = f"{100 * ex[(ex.arm == 'plain') & (ex.layers == 6)].hit_cap.mean():.0f}"
    N["capNormLfour"] = f"{100 * ex[(ex.arm == 'plain') & (ex.layers == 4)].hit_cap.mean():.0f}"
    N["capHadLfour"] = f"{100 * ex[(ex.arm == 'hadamard') & (ex.layers == 4)].hit_cap.mean():.0f}"
    N["capHadLsix"] = f"{100 * ex[(ex.arm == 'hadamard') & (ex.layers == 6)].hit_cap.mean():.0f}"
    e8 = d[(d.layers == 8)]
    N["capHadLeight"] = f"{100 * e8[e8.arm == 'hadamard'].hit_cap.mean():.0f}"
    acc = fig_compression()
    s = acc[(acc.angles == "start")]
    med = lambda g: g.energy_rel_err.median()
    N["paNormStartSvd"] = f"{100 * med(s[(s.arm == 'plain') & (s.method == 'svd') & (s.chi == 32)]):.0f}"
    N["paHadStartSvd"] = sci(100 * med(s[(s.arm == "hadamard") & (s.method == "svd") & (s.chi == 32)]))   # in %
    N["paNormStartBond"] = f"{s[(s.arm == 'plain') & (s.method == 'cutoff') & (s.eps == 1e-6)].mean_bond.median():.0f}"
    N["paHadStartBond"] = f"{s[(s.arm == 'hadamard') & (s.method == 'cutoff') & (s.eps == 1e-6)].mean_bond.median():.0f}"
    o = acc[acc.angles == "optimised"]
    N["paOptBondMax"] = f"{o[(o.method == 'cutoff') & (o.eps == 1e-6)].groupby('arm').mean_bond.median().max():.0f}"
    N["paOptSvdSixteen"] = sci(100 * max(med(o[(o.method == "svd") & (o.chi == 16) & (o.arm == a)]) for a in ("plain", "hadamard")))   # in %
    st = acc[acc.angles == "start"]
    fs = st[st.method.isin(["fit", "svd"])].groupby(["arm", "chi", "method"]).energy_rel_err.median().unstack()
    N["paFitGain"] = f"{100 * (1 - (fs['fit'] / fs['svd'])).max():.0f}"
    ft = acc[acc.method == "fit"].time_s.median() / acc[acc.method == "svd"].time_s.median()
    N["paFitSlow"] = f"{ft:.0f}"
    rt, r = ring_table(); fig_ring_heatmap(rt)
    for n, w in zip((8, 16, 32, 64, 100), ("Eight", "Sixteen", "ThirtyTwo", "SixtyFour", "Hundred")):
        N["ringPass" + w] = int(rt[rt.n == n].passes.sum())
    r8 = rt[rt.n == 8]
    N["ringEightWorse"] = int((r8.gain < 1).sum()); N["ringEightWorstRatio"] = f"{(1 / r8.gain).max():.1f}"
    rb = rt[(rt.n == 100) & rt.passes]
    N["ringGainMin"] = f"{rb.gain.min():.1f}"; N["ringGainMax"] = f"{rb.gain.max():,.0f}"
    N["ringRuns"] = len(r)
    f = table_ring_fft()
    tb = f[(f.model == "TightBinding") & (f.n == 6)].set_index("transform")
    N["fftTbNone"] = int(tb.settings["none"]); N["fftTbQFT"] = int(tb.settings["QFT"])
    N["fftTbFFFT"] = int(min(tb.settings["FFFT-P"], tb.settings["FFFT-A"]))
    ff = f[(f.model.isin(["TightBinding", "XY"])) & f["transform"].str.startswith("FFFT")]
    N["fftOffMin"] = f"{ff.off_all.min():.2f}"
    table_reverse()
    with open(os.path.join(GEN, "numbers_followup.tex"), "w") as fh:
        for k, v in N.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in N.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
