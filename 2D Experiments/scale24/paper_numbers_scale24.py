"""Numbers and table of the 3x4 (24-qubit) Hubbard scale-up for the paper, generated from the run files.

    python paper_numbers_scale24.py OUTDIR   -> OUTDIR/numbers_hub24.tex, OUTDIR/table_hub24.tex

Every number of the 3x4 paragraph and table comes from here (runs downloaded from Kaggle, see
analyze_scale24.py for the pre-registered verdicts, and results/gate_2x3_rerun.csv for the 2x3 gate).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_reruns import REPRO_TOL as RERUN_TOL, load_merged, load_reruns
from analyze_scale24 import HERE, LS, US, load_runs

REPRO_TOL = 1e-6          # a stored 2x3 run "reproduces" if |rel_old - rel_new| < REPRO_TOL
CAP_MAJORITY = 3          # table mark: at least this many of the 5 runs stopped at the iteration cap
EXACT_FLOOR = 1e-9        # errors below this are printed as "< 1e-9" (exact to round-off)


def cliff(a, b):
    """Cliff's delta P(a > b) - P(a < b) over all seed pairs."""
    a = np.asarray(a)[:, None]; b = np.asarray(b)[None, :]
    return float((a > b).mean() - (a < b).mean())


def fdelta(x):
    """Cliff's delta as printed in the paper: -1 / +1 exactly, otherwise two decimals with sign."""
    return f"{x:+.0f}" if abs(abs(x) - 1) < 1e-12 else f"{x:+.2f}"


def sig2(x):
    """Two significant digits (three decimals for values that would round to 1.0, e.g. 0.9992)."""
    if x < EXACT_FLOOR:
        return r"$<10^{-9}$"
    if 0.995 <= x < 1.005:
        return f"{x:.3f}"
    x2 = float(f"{x:.2g}")                       # round first, so 0.0996 prints as 0.10, not 0.100
    d = max(0, -math.floor(math.log10(x2)) + 1)
    return f"{x2:.{d}f}"


def pct_up(x):
    """A relative change as a percentage, rounded UP to one decimal (so the printed value is an upper bound)."""
    return f"{math.ceil(abs(x) * 1000 - 1e-9) / 10:.1f}"


def rerun_macros(df):
    """Amendment 1: the capped runs rerun with maxiter 1000 (see analyze_reruns.py)."""
    rr = load_reruns()
    o = df.set_index("run_key").loc[rr.run_key]
    same = (o.host.str.contains("cuda").values == rr.host.str.contains("cuda").values)
    repro = ((rr.E_at_check - o.E_vqe.values).abs() / rr.E0.abs()).values
    mg = load_merged()
    m0 = df.groupby(["arm", "U", "depth"]).rel_error.median()
    m1 = mg.groupby(["arm", "U", "depth"]).rel_error.median()
    chg = (m1 / m0 - 1).abs()
    runs = {k: v.sort_values("seed").rel_error.values for k, v in mg.groupby(["arm", "U", "depth"])}
    d = lambda a, b, u, l: cliff(runs[(a, u, l)], runs[(b, u, l)])
    cells = [(u, l) for u in US for l in LS]; cells_u = [c for c in cells if c[0] > 0]
    return {
        "hubRerunPrepDeltaCells": sum(m1["hf", u, l] < m1["product", u, l] and m1["hf", u, l] < m1["random", u, l]
                                      and d("hf", "product", u, l) == -1 and d("hf", "random", u, l) == -1
                                      for u, l in cells),
        "hubRerunSandDeltaCells": sum(m1["sandwich", u, l] > m1["hf", u, l] and d("sandwich", "hf", u, l) == 1
                                      for u, l in cells_u),
        "hubRerunNeelDeltaEight": ", ".join(fdelta(d("neel", "hf", 8.0, l)) for l in LS),
        "hubRerunNeelEightSix": sig2(m1["neel", 8.0, 6]), "hubRerunHfEightSix": sig2(m1["hf", 8.0, 6]),
        "hubRerunMaxIter": int(rr.maxiter.iloc[0]),
        "hubRerunConv": int((~rr.hit_cap.astype(bool)).sum()),
        "hubRerunNitMed": f"{rr.nit.median():.0f}",
        "hubRerunMaxChange": pct_up(chg.max()),
        "hubRerunSandChange": pct_up(chg["sandwich"].max()),
        "hubRerunHfChange": pct_up(chg["hf"].max()),
        "hubRerunSameN": int(same.sum()),
        "hubRerunSameExact": int((repro[same] == 0).sum()),
        "hubRerunOtherN": int((~same).sum()),
        "hubRerunOtherSame": int((repro[~same] < RERUN_TOL).sum()),
        "hubRerunHours": f"{rr.wall_s.sum() / 3600:.0f}",
    }


def main(outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    assert len(df) == 375, len(df)
    df["ref_err"] = (df.E_ref - df.E0).abs() / df.E0.abs()
    med = df.groupby(["arm", "U", "depth"]).rel_error.median()
    cap = df.groupby(["arm", "U", "depth"]).hit_cap.sum()
    runs = {k: v.sort_values("seed").rel_error.values for k, v in df.groupby(["arm", "U", "depth"])}
    cells = [(u, l) for u in US for l in LS]
    cells_u = [(u, l) for (u, l) in cells if u > 0]
    d = lambda a, b, u, l: cliff(runs[(a, u, l)], runs[(b, u, l)])

    prep = sum(med["hf", u, l] < med["product", u, l] and med["hf", u, l] < med["random", u, l] for u, l in cells)
    prep_d = sum(d("hf", "product", u, l) == -1 and d("hf", "random", u, l) == -1 for u, l in cells)
    sand = sum(med["sandwich", u, l] > med["hf", u, l] for u, l in cells_u)
    sand_d = sum(d("sandwich", "hf", u, l) == 1 for u, l in cells_u)
    neel_worse_d = sum(d("neel", "hf", u, l) == 1 for u, l in cells if u <= 4)
    ref = df.groupby(["arm", "U"]).ref_err.median()
    ratio = lambda u, l: med["product", u, l] / med["hf", u, l]
    u0 = df[(df.U == 0) & df.arm.isin(["hf", "sandwich"])]
    gate = pd.read_csv(HERE / "results" / "gate_2x3_rerun.csv")
    same = gate.abs_diff < REPRO_TOL

    # share of the starting (reference) error that the optimization removes: 1 - median final error / reference error
    removed = lambda a, u, l: 1 - med[a, u, l] / ref[a, u]
    sand_rm = [removed("sandwich", u, l) for u, l in cells_u]
    hf_rm6 = [removed("hf", u, 6) for u in US if u > 0]

    m = {
        "hubBigSandRemovedMin": f"{100 * min(sand_rm):.0f}", "hubBigSandRemovedMax": f"{100 * max(sand_rm):.0f}",
        "hubBigHfRemovedSixMin": f"{100 * min(hf_rm6):.0f}", "hubBigHfRemovedSixMax": f"{100 * max(hf_rm6):.0f}",
        "hubBigRuns": len(df),
        "hubBigCapRuns": int(df.hit_cap.sum()),
        "hubBigPrepCells": prep, "hubBigPrepDeltaCells": prep_d,
        "hubBigSandCells": sand, "hubBigSandDeltaCells": sand_d, "hubBigSandTotal": len(cells_u),
        "hubBigSandCapSix": int(sum(cap["sandwich", u, 6] for u in US if u > 0)),
        "hubBigHfCapSix": int(sum(cap["hf", u, 6] for u in US if u > 0)),
        "hubBigSandCapShallow": int(sum(cap["sandwich", u, l] for u, l in cells_u if l < 6)),
        "hubBigSixTotal": 5 * len([u for u in US if u > 0]),
        "hubBigShallowTotal": 5 * len([c for c in cells_u if c[1] < 6]),
        "hubBigHfFourTwo": sig2(med["hf", 4.0, 2]), "hubBigProdFourTwo": sig2(med["product", 4.0, 2]),
        "hubBigHfFourSix": sig2(med["hf", 4.0, 6]), "hubBigProdFourSix": sig2(med["product", 4.0, 6]),
        "hubBigSandFour": sig2(med["sandwich", 4.0, 2]),
        "hubBigSandEightSix": sig2(med["sandwich", 8.0, 6]), "hubBigHfEightSix": sig2(med["hf", 8.0, 6]),
        "hubBigNeelEightSix": sig2(med["neel", 8.0, 6]),
        "hubBigNeelDeltaEightSix": fdelta(d('neel', 'hf', 8.0, 6)),
        "hubBigNeelDeltaEightTwo": fdelta(d('neel', 'hf', 8.0, 2)),
        "hubBigNeelDeltaEightFour": fdelta(d('neel', 'hf', 8.0, 4)),
        "hubBigNeelWorseCells": neel_worse_d, "hubBigNeelWorseTotal": len([c for c in cells if c[0] <= 4]),
        "hubBigRefNeelEight": sig2(ref["neel", 8.0]), "hubBigRefHfEight": sig2(ref["hf", 8.0]),
        "hubBigRatioOneSix": f"{ratio(1.0, 6):.0f}", "hubBigRatioEightSix": f"{ratio(8.0, 6):.1f}",
        "hubBigRatioEightTwo": f"{ratio(8.0, 2):.1f}",
        "hubBigUzeroOff": int((u0.rel_error > 1e-8).sum()), "hubBigUzeroTotal": len(u0),
        "hubBigUzeroRefMax": f"{u0.rel_init.max():.0e}".replace("e-", r"\times10^{-") + "}",
        "hubGateSame": int(same.sum()), "hubGateTotal": len(gate),
        "hubGateSameMedian": f"{gate.abs_diff[same].median():.0e}".replace("e-", r"\times10^{-") + "}",
    }
    m.update(rerun_macros(df))
    for u in US:
        tag = {0: "Zero", 1: "One", 2: "Two", 4: "Four", 8: "Eight"}[int(u)]
        m[f"hubBigEzero{tag}"] = f"{df[df.U == u].E0.iloc[0]:.4f}"
    tex = "% generated by 2D Experiments/scale24/paper_numbers_scale24.py -- do not edit\n"
    tex += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())
    (outdir / "numbers_hub24.tex").write_text(tex)

    arms = ["hf", "product", "random", "neel", "sandwich"]
    rows = []
    for u in US:
        for l in LS:
            cellv = []
            for a in arms:
                s = sig2(med[a, u, l])
                if cap[a, u, l] >= CAP_MAJORITY:
                    s += r"$^{c}$"
                cellv.append(s)
            lead = f"{u:g}" if l == LS[0] else ""
            rows.append(f"{lead} & {l} & " + " & ".join(cellv) + r" \\")
        rows.append(r"$\epsilon_{\rm ref}$ & & " + " & ".join(
            sig2(ref[a, u]) for a in arms) + r" \\")
        if u != US[-1]:
            rows.append(r"\midrule")
    tab = ["% generated by 2D Experiments/scale24/paper_numbers_scale24.py -- do not edit",
           r"\begin{tabular}{@{}rrlllll@{}}", r"\toprule",
           r"$U/t$ & $L$ & FF & clustered & random & N\'eel & sandwich \\", r"\midrule", *rows,
           r"\bottomrule", r"\end{tabular}", ""]
    (outdir / "table_hub24.tex").write_text("\n".join(tab))
    print(tex)
    print("\n".join(tab))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "results" / "paper")
