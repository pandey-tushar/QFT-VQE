"""Statistical inference for method comparisons (finding F5).

Why pairing by seed is valid: for a fixed (model, n_sites, ansatz, optimizer),
every method draws its initial ansatz parameters from the SAME rng stream
(``default_rng(seed)``) with the same parameter count, so matched seeds share
identical starting points — differences are attributable to the method, and
paired tests (Wilcoxon signed-rank) apply. (Trainable-alpha methods append an
extra parameter initialized deterministically at 0.5, preserving the shared
ansatz-parameter draw.)

Conventions:
  * "win" of method A over baseline B = strictly smaller metric (error).
  * Win-rate CIs are Wilson score intervals (binomtest.proportion_ci).
  * Family-wise error across many method-vs-baseline comparisons is controlled
    with Holm-Bonferroni (step-down).
  * Effect size: median log10(metric_A / metric_B) with a bootstrap CI —
    robust to the heavy right tails of VQE error distributions.

No PennyLane imports here: this module is pure pandas/numpy/scipy and runs on
any results CSV, including pre-upgrade legacy files.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

PAIR_COLUMNS = ["model", "n_sites", "ansatz", "optimizer", "seed"]


@dataclass(frozen=True)
class StatResult:
    """Paired-test outcome for one method-vs-baseline comparison."""

    n: int
    p_value: float
    median_diff: float
    median_log10_ratio: float


def pair_methods(
    df_raw: pd.DataFrame,
    method_a: str,
    method_b: str,
    metric: str = "rel_error_pct",
) -> pd.DataFrame:
    """Inner-join method A and B rows on (model, n_sites, ansatz, optimizer, seed).

    Returns a DataFrame with columns PAIR_COLUMNS + [metric_a, metric_b].
    Unmatched runs (e.g. failed or missing seeds) are dropped by the join.
    """
    df = df_raw
    if "success" in df.columns:
        df = df[df["success"].astype(bool)]
    a = df[df["method"] == method_a][PAIR_COLUMNS + [metric]].rename(
        columns={metric: "metric_a"}
    )
    b = df[df["method"] == method_b][PAIR_COLUMNS + [metric]].rename(
        columns={metric: "metric_b"}
    )
    return a.merge(b, on=PAIR_COLUMNS, how="inner")


def wilcoxon_paired(paired: pd.DataFrame) -> StatResult:
    """Two-sided Wilcoxon signed-rank test on metric_a - metric_b."""
    a = paired["metric_a"].to_numpy(dtype=float)
    b = paired["metric_b"].to_numpy(dtype=float)
    diff = a - b
    if len(diff) < 5 or np.allclose(diff, 0.0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(np.maximum(a, 1e-300) / np.maximum(b, 1e-300))
    return StatResult(
        n=len(diff),
        p_value=p,
        median_diff=float(np.median(diff)),
        median_log10_ratio=float(np.median(log_ratio)),
    )


def bootstrap_ci(
    values: np.ndarray,
    stat=np.median,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of `stat` over `values` (deterministic per seed)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = np.asarray([stat(values[row]) for row in idx])
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def binomial_win_ci(wins: int, total: int, ci: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a win rate (the honest version of '53% wins')."""
    res = stats.binomtest(wins, total).proportion_ci(
        confidence_level=ci, method="wilson"
    )
    return float(res.low), float(res.high)


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (family-wise error control).

    adjusted_(i) = max_{j<=i} min(1, (m - j + 1) * p_(j)) in ascending p order.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def method_comparison_table(
    df_raw: pd.DataFrame,
    baseline: str = "Standard",
    metric: str = "rel_error_pct",
) -> pd.DataFrame:
    """Per-method comparison against the baseline with full inference.

    Columns: method, n_pairs, win_rate (+ Wilson CI), Wilcoxon p (raw and
    Holm-adjusted across the method family), median metric difference, and
    median log10 metric ratio with a bootstrap CI.
    """
    methods = [m for m in df_raw["method"].unique() if m != baseline]
    rows = []
    for method in sorted(methods):
        paired = pair_methods(df_raw, method, baseline, metric=metric)
        if paired.empty:
            continue
        res = wilcoxon_paired(paired)
        wins = int((paired["metric_a"] < paired["metric_b"]).sum())
        win_lo, win_hi = binomial_win_ci(wins, res.n)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.log10(
                np.maximum(paired["metric_a"].to_numpy(), 1e-300)
                / np.maximum(paired["metric_b"].to_numpy(), 1e-300)
            )
        ratio_lo, ratio_hi = bootstrap_ci(log_ratio)
        rows.append({
            "method": method,
            "baseline": baseline,
            "metric": metric,
            "n_pairs": res.n,
            "wins": wins,
            "win_rate": wins / res.n,
            "win_ci_low": win_lo,
            "win_ci_high": win_hi,
            "p_wilcoxon": res.p_value,
            "median_diff": res.median_diff,
            "median_log10_ratio": res.median_log10_ratio,
            "log10_ratio_ci_low": ratio_lo,
            "log10_ratio_ci_high": ratio_hi,
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = holm_bonferroni(table["p_wilcoxon"].to_numpy())
        table["significant_5pct"] = table["p_holm"] < 0.05
    return table
