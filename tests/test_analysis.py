"""Statistical-inference helpers (finding F5) and physics metrics (F6).

The headline review example: "QFT-Only-Before beats Standard on 53% of
matched configs" — with ~32 paired configs the Wilson binomial CI straddles
50%, i.e. the claim is statistically indistinguishable from a coin flip.
``binomial_win_ci(17, 32)`` containing 0.5 is pinned below.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qft_vqe.analysis import (
    binomial_win_ci,
    bootstrap_ci,
    holm_bonferroni,
    method_comparison_table,
    pair_methods,
    wilcoxon_paired,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _synthetic_raw(shift: float, n_seeds: int = 20, seed: int = 0) -> pd.DataFrame:
    """Two methods over a config grid; method B's error is shifted by `shift`."""
    rng = np.random.default_rng(seed)
    rows = []
    for model in ["A", "B"]:
        for n_sites in [4, 6]:
            for s in range(n_seeds):
                base = rng.lognormal(mean=0.0, sigma=0.5)
                rows.append(dict(model=model, n_sites=n_sites, ansatz="X",
                                 optimizer="O", seed=s, method="Standard",
                                 rel_error_pct=base, success=True))
                rows.append(dict(model=model, n_sites=n_sites, ansatz="X",
                                 optimizer="O", seed=s, method="New",
                                 rel_error_pct=max(base + shift, 1e-12), success=True))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------

def test_pair_methods_joins_on_seed() -> None:
    df = _synthetic_raw(shift=-0.1)
    paired = pair_methods(df, "New", "Standard", metric="rel_error_pct")
    # 2 models x 2 sizes x 20 seeds
    assert len(paired) == 80
    assert {"metric_a", "metric_b"} <= set(paired.columns)


def test_pair_methods_drops_unmatched_seeds() -> None:
    df = _synthetic_raw(shift=0.0)
    df = df[~((df["method"] == "New") & (df["seed"] > 9))]  # half the New runs missing
    paired = pair_methods(df, "New", "Standard", metric="rel_error_pct")
    assert len(paired) == 40


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def test_wilcoxon_detects_planted_shift() -> None:
    df = _synthetic_raw(shift=-0.3)
    paired = pair_methods(df, "New", "Standard", metric="rel_error_pct")
    res = wilcoxon_paired(paired)
    assert res.p_value < 1e-6
    assert res.median_diff < 0  # New better (smaller error)


def test_wilcoxon_null_is_insignificant() -> None:
    rng = np.random.default_rng(7)
    df = _synthetic_raw(shift=0.0)
    # add independent noise so differences are symmetric around zero
    noise = rng.normal(0, 0.05, len(df))
    df["rel_error_pct"] = np.maximum(df["rel_error_pct"] + noise, 1e-12)
    paired = pair_methods(df, "New", "Standard", metric="rel_error_pct")
    res = wilcoxon_paired(paired)
    assert res.p_value > 0.01


def test_binomial_win_ci_53pct_straddles_half() -> None:
    """The README's '53% win rate' over ~32 paired configs: CI contains 0.5."""
    lo, hi = binomial_win_ci(17, 32)
    assert lo < 0.5 < hi


def test_binomial_win_ci_decisive_case() -> None:
    lo, hi = binomial_win_ci(95, 100)
    assert lo > 0.85


def test_bootstrap_ci_covers_median() -> None:
    rng = np.random.default_rng(0)
    x = rng.lognormal(0, 0.4, 500)
    lo, hi = bootstrap_ci(x, stat=np.median, n_boot=2000, seed=1)
    assert lo < float(np.median(x)) < hi
    assert hi - lo < 0.3  # informative at n=500


def test_bootstrap_ci_deterministic_with_seed() -> None:
    x = np.arange(50, dtype=float)
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)


def test_holm_bonferroni_hand_example() -> None:
    """Hand-checked: sorted p (0.01, 0.02, 0.03) -> adjusted (0.03, 0.04, 0.04)."""
    adj = holm_bonferroni(np.array([0.02, 0.03, 0.01]))
    np.testing.assert_allclose(adj, [0.04, 0.04, 0.03])
    assert np.all(adj <= 1.0)


def test_method_comparison_table_shape() -> None:
    df = _synthetic_raw(shift=-0.3)
    table = method_comparison_table(df, baseline="Standard")
    assert set(table["method"]) == {"New"}
    row = table.iloc[0]
    assert row["n_pairs"] == 80
    assert row["win_rate"] > 0.9
    assert row["win_ci_low"] <= row["win_rate"] <= row["win_ci_high"]
    assert row["p_holm"] < 1e-4
    assert "median_log10_ratio" in table.columns


# ---------------------------------------------------------------------------
# Backward compatibility with committed legacy CSVs
# ---------------------------------------------------------------------------

LEGACY_RAW = REPO_ROOT / "results" / "full_benchmark_raw.csv"


@pytest.mark.skipif(not LEGACY_RAW.exists(), reason="legacy CSV not present")
def test_aggregation_handles_legacy_csv(tmp_path: Path) -> None:
    from qft_vqe.runner import aggregate_raw_to_summary

    out = tmp_path / "summary.csv"
    df = aggregate_raw_to_summary(LEGACY_RAW, out)
    assert len(df) > 0
    assert out.exists()


@pytest.mark.skipif(not LEGACY_RAW.exists(), reason="legacy CSV not present")
def test_comparison_table_runs_on_legacy_csv() -> None:
    df = pd.read_csv(LEGACY_RAW)
    table = method_comparison_table(df, baseline="Standard")
    assert len(table) > 0
    assert (table["n_pairs"] > 0).all()
