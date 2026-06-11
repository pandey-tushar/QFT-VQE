from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

# Headless guard (F9): on display-less Linux (SLURM nodes) force the Agg
# backend BEFORE pyplot is imported, otherwise figure creation can hang.
if sys.platform == "linux" and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
import colorsys
import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_MARKER_CYCLE = "osv^<>DPpXhd*H8"


def _hash_style(method: str) -> tuple[str, str]:
    """Deterministic (color, marker) for method names without a curated style."""
    digest = hashlib.md5(method.encode()).digest()
    hue = digest[0] / 255.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.75)
    color = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
    marker = _MARKER_CYCLE[digest[1] % len(_MARKER_CYCLE)]
    return color, marker


class _ColorDict(dict):
    """Curated colors with a deterministic fallback (no KeyError for new methods)."""

    def __missing__(self, method: str) -> str:
        return _hash_style(method)[0]


class _MarkerDict(dict):
    def __missing__(self, method: str) -> str:
        return _hash_style(method)[1]


METHOD_COLORS = _ColorDict({
    "Standard":                "#3498db",
    "QFT-Sandwich":            "#e74c3c",
    "QFT-Only-Before":         "#2ecc71",
    "QFT-Only-After":          "#f39c12",
    # AQFT family — purples
    "AQFT2-Sandwich":          "#9b59b6",
    "AQFT3-Sandwich":          "#8e44ad",
    "AQFT2-Only-Before":       "#af7ac5",
    "AQFT2-Only-After":        "#7d3c98",
    # Fractional QFT family — teals
    "FracQFT-Sandwich-a05":    "#1abc9c",
    "FracQFT-Only-Before-a05": "#16a085",
    "FracQFT-Only-After-a05":  "#0e6655",
    # Controls — greys
    "Hadamard-Before":         "#7f8c8d",
    "Hadamard-Sandwich":       "#95a5a6",
    "RandomEntangler-Before":  "#34495e",
    "RandomEntangler-Sandwich": "#2c3e50",
    # Fermionic transforms — oranges/browns
    "FFT-Sandwich":            "#d35400",
    "FFT-Only-Before":         "#e67e22",
    "FFT-Only-After":          "#a04000",
    # True fractional QFT — pinks
    "TrueFracQFT-Sandwich-a05":    "#c0392b",
    "TrueFracQFT-Only-Before-a05": "#e91e63",
    "TrueFracQFT-Only-After-a05":  "#ad1457",
    "FracQFT-Sandwich-train":  "#27ae60",
})
METHOD_MARKERS = _MarkerDict({
    "Standard":                "o",
    "QFT-Sandwich":            "s",
    "QFT-Only-Before":         "^",
    "QFT-Only-After":          "D",
    "AQFT2-Sandwich":          "p",
    "AQFT3-Sandwich":          "P",
    "AQFT2-Only-Before":       "v",
    "AQFT2-Only-After":        "<",
    "FracQFT-Sandwich-a05":    "h",
    "FracQFT-Only-Before-a05": ">",
    "FracQFT-Only-After-a05":  "X",
})
QFT_METHODS = [
    "QFT-Sandwich", "QFT-Only-Before", "QFT-Only-After",
    "AQFT2-Sandwich", "AQFT3-Sandwich", "AQFT2-Only-Before", "AQFT2-Only-After",
    "FracQFT-Sandwich-a05", "FracQFT-Only-Before-a05", "FracQFT-Only-After-a05",
]
ALL_METHODS_ORDERED = ["Standard"] + QFT_METHODS


def method_style(method: str) -> tuple[str, str]:
    """(color, marker) for any method name — curated if known, deterministic otherwise."""
    return METHOD_COLORS[method], METHOD_MARKERS[method]


def ordered_methods(present) -> list[str]:
    """Order methods for plotting: Standard first, curated order next, new ones last.

    Replaces ``[m for m in ALL_METHODS_ORDERED if m in present]``, which
    silently DROPPED any method not in the hardcoded list.
    """
    present = list(dict.fromkeys(present))
    known = [m for m in ALL_METHODS_ORDERED if m in present]
    extra = sorted(m for m in present if m not in ALL_METHODS_ORDERED)
    return known + extra

sns.set_theme(style="whitegrid", font_scale=1.1)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_results(results_path: Path) -> pd.DataFrame:
    """Load aggregated summary CSV; parse JSON array columns."""
    df = pd.read_csv(results_path)
    for col in ["seeds", "rel_errors_pct", "abs_errors", "final_energies", "wall_times_s"]:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: json.loads(x) if isinstance(x, str) else x
            )
    return df


def expand_to_per_seed(df: pd.DataFrame) -> pd.DataFrame:
    """Expand aggregated DataFrame to one row per (config, seed) for violin plots."""
    rows = []
    for _, row in df.iterrows():
        seeds = row.get("seeds") or []
        rel_errs = row.get("rel_errors_pct") or []
        abs_errs = row.get("abs_errors") or []
        for i, seed in enumerate(seeds):
            rows.append({
                "model": row["model"],
                "n_sites": row["n_sites"],
                "ansatz": row["ansatz"],
                "method": row["method"],
                "optimizer": row["optimizer"],
                "seed": seed,
                "rel_error_pct": rel_errs[i] if i < len(rel_errs) else float("nan"),
                "abs_error": abs_errs[i] if i < len(abs_errs) else float("nan"),
            })
    return pd.DataFrame(rows)


def _save(fig: plt.Figure, output_dir: Path | None, name: str) -> None:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"{name}.png", dpi=150, bbox_inches="tight")
        fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _load_curve(path: Path) -> tuple[list[float], list[int]]:
    """Read a convergence JSON; supports both the legacy plain-list format and
    the new {'energies': [...], 'eval_indices': [...]} format."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        energies = data["energies"]
        evals = data.get("eval_indices") or list(range(1, len(energies) + 1))
        return energies, evals
    return data, list(range(1, len(data) + 1))


def _find_convergence_files(
    convergence_dir: Path, model: str, n_sites: int, ansatz: str,
    optimizer: str, method: str, seed,
) -> list[Path]:
    """Locate convergence files by glob prefix/suffix instead of reconstructing
    the exact run_key — robust to run_key format extensions (reps/budget/hash
    segments added between method and seed)."""
    pattern = f"{model}__{n_sites}q__{ansatz}__{optimizer}__{method}__*seed{seed}.json"
    exact = convergence_dir / (
        f"{model}__{n_sites}q__{ansatz}__{optimizer}__{method}__seed{seed}.json"
    )
    hits = [exact] if exact.exists() else []
    hits += [p for p in convergence_dir.glob(pattern) if p != exact]
    return hits


# ---------------------------------------------------------------------------
# Plot 1 — Scaling: mean ± std error vs n_sites per method (one panel/model)
# ---------------------------------------------------------------------------

def plot_scaling(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    models = sorted(df["model"].unique())
    methods = ordered_methods(df["method"].unique())
    chain_sizes = sorted(df["n_sites"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharey=False)
    if len(models) == 1:
        axes = [axes]

    # Median/IQR headline (heavy-tailed error distributions); falls back to
    # mean/std for legacy summary CSVs without the median columns.
    use_median = "median_rel_error" in df.columns
    center_col = "median_rel_error" if use_median else "mean_rel_error"
    spread_col = "iqr_rel_error" if use_median else "std_rel_error"

    for ax, model in zip(axes, models, strict=False):
        sub = df[df["model"] == model]
        for method in methods:
            m_sub = sub[sub["method"] == method]
            center = m_sub.groupby("n_sites")[center_col].median().reindex(chain_sizes)
            spread = m_sub.groupby("n_sites")[spread_col].median().reindex(chain_sizes)
            ax.errorbar(
                chain_sizes, center, yerr=spread,
                marker=METHOD_MARKERS[method],
                color=METHOD_COLORS[method],
                label=method, capsize=4, linewidth=1.8, markersize=7, alpha=0.9,
            )
        ax.set_title(model, fontweight="bold")
        ax.set_xlabel("Chain size (qubits)")
        ax.set_ylabel("Rel. error (%)")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.set_xticks(chain_sizes)

    stat_label = "median ± IQR" if use_median else "mean ± std"
    fig.suptitle(f"Error Scaling vs System Size  ({stat_label} across seeds)",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "01_scaling")
    return fig


# ---------------------------------------------------------------------------
# Plot 2 — Win-rate heatmaps: QFT method vs Standard (one heatmap/QFT variant)
# ---------------------------------------------------------------------------

def plot_win_rate_heatmap(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    models = sorted(df["model"].unique())
    chain_sizes = sorted(df["n_sites"].unique())
    df[df["method"] == "Standard"].set_index(["model", "n_sites", "ansatz", "optimizer"])

    fig, axes = plt.subplots(1, len(QFT_METHODS), figsize=(7 * len(QFT_METHODS), 5))
    if len(QFT_METHODS) == 1:
        axes = [axes]

    for ax, method in zip(axes, QFT_METHODS, strict=False):
        win_matrix = np.full((len(models), len(chain_sizes)), np.nan)
        for i, model in enumerate(models):
            for j, n in enumerate(chain_sizes):
                qft_rows = df[
                    (df["model"] == model) & (df["n_sites"] == n) & (df["method"] == method)
                ]
                std_rows = df[
                    (df["model"] == model) & (df["n_sites"] == n) & (df["method"] == "Standard")
                ]
                if len(qft_rows) and len(std_rows):
                    wins = (
                        qft_rows["mean_rel_error"].values[:, None]
                        < std_rows["mean_rel_error"].values[None, :]
                    ).sum()
                    total = len(qft_rows) * len(std_rows)
                    win_matrix[i, j] = 100 * wins / total

        im = ax.imshow(win_matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)
        for i in range(len(models)):
            for j in range(len(chain_sizes)):
                val = win_matrix[i, j]
                if not np.isnan(val):
                    color = "white" if val > 65 or val < 35 else "black"
                    ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                            fontsize=10, fontweight="bold", color=color)

        ax.set_xticks(range(len(chain_sizes)))
        ax.set_xticklabels(chain_sizes)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([m[:14] for m in models], fontsize=8)
        ax.set_title(f"{method}\nWin rate vs Standard", fontweight="bold")
        plt.colorbar(im, ax=ax, shrink=0.8, label="Win %")

    fig.suptitle("QFT Method Win Rates  (% of ansatz×optimizer configs where QFT wins)",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "02_win_rate_heatmap")
    return fig


# ---------------------------------------------------------------------------
# Plot 3 — Optimizer comparison grouped bar (one panel per n_sites)
# ---------------------------------------------------------------------------

def plot_optimizer_comparison(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    chain_sizes = sorted(df["n_sites"].unique())
    methods = ordered_methods(df["method"].unique())
    optimizers = sorted(df["optimizer"].unique())

    fig, axes = plt.subplots(1, len(chain_sizes), figsize=(6 * len(chain_sizes), 5), sharey=False)
    if len(chain_sizes) == 1:
        axes = [axes]

    palette = sns.color_palette("Set2", len(optimizers))
    opt_colors = dict(zip(optimizers, palette, strict=False))

    for ax, n in zip(axes, chain_sizes, strict=False):
        sub = df[df["n_sites"] == n]
        x = np.arange(len(methods))
        width = 0.8 / len(optimizers)
        for k, opt in enumerate(optimizers):
            opt_sub = sub[sub["optimizer"] == opt]
            means = [opt_sub[opt_sub["method"] == m]["mean_rel_error"].mean() for m in methods]
            stds  = [opt_sub[opt_sub["method"] == m]["std_rel_error"].mean() for m in methods]
            ax.bar(
                x + k * width - 0.4 + width / 2,
                means, width, yerr=stds,
                label=opt, color=opt_colors[opt], alpha=0.85, capsize=3,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
        ax.set_title(f"{n}-qubit chain", fontweight="bold")
        ax.set_ylabel("Mean rel. error (%)")
        ax.legend(title="Optimizer", fontsize=8)

    fig.suptitle("Optimizer Comparison by Method and System Size",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "03_optimizer_comparison")
    return fig


# ---------------------------------------------------------------------------
# Plot 4 — Violin / box plot of per-seed error distribution per method
# ---------------------------------------------------------------------------

def plot_error_distribution(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    df_seed = expand_to_per_seed(df)
    methods = ordered_methods(df_seed["method"].unique())
    palette = {m: METHOD_COLORS[m] for m in methods}

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(
        data=df_seed, x="method", y="rel_error_pct",
        order=methods, hue="method", palette=palette, legend=False,
        inner="box", cut=0, ax=ax,
    )
    ax.set_xlabel("Method")
    ax.set_ylabel("Rel. error per seed (%)")
    ax.set_title("Error Distribution Across Seeds per Method", fontweight="bold")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=15, ha="right")

    plt.tight_layout()
    _save(fig, output_dir, "04_error_distribution")
    return fig


# ---------------------------------------------------------------------------
# Plot 5 — Scatter: Standard error vs QFT-Sandwich error (one point per config)
# ---------------------------------------------------------------------------

def plot_improvement_scatter(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, len(QFT_METHODS), figsize=(6 * len(QFT_METHODS), 5))
    if len(QFT_METHODS) == 1:
        axes = [axes]

    std_df = df[df["method"] == "Standard"][
        ["model", "n_sites", "ansatz", "optimizer", "mean_rel_error"]
    ].rename(columns={"mean_rel_error": "std_err"})

    for ax, method in zip(axes, QFT_METHODS, strict=False):
        qft_df = df[df["method"] == method][
            ["model", "n_sites", "ansatz", "optimizer", "mean_rel_error"]
        ].rename(columns={"mean_rel_error": "qft_err"})

        merged = std_df.merge(qft_df, on=["model", "n_sites", "ansatz", "optimizer"])
        if merged.empty:
            continue

        [METHOD_COLORS.get(m, "grey") for m in
                  [method] * len(merged)]
        max_val = max(merged["std_err"].max(), merged["qft_err"].max()) * 1.05
        ax.scatter(merged["std_err"], merged["qft_err"],
                   c=METHOD_COLORS[method], alpha=0.6, s=40, edgecolors="none")
        ax.plot([0, max_val], [0, max_val], "k--", linewidth=1, alpha=0.4, label="Equal")
        ax.fill_between([0, max_val], [0, 0], [0, max_val],
                        alpha=0.06, color="green", label="QFT wins")
        ax.fill_between([0, max_val], [0, max_val], [max_val, max_val],
                        alpha=0.06, color="red", label="Standard wins")
        ax.set_xlabel("Standard error (%)")
        ax.set_ylabel(f"{method} error (%)")
        ax.set_title(method, fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("Standard vs QFT Method Error  (below diagonal = QFT wins)",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "05_improvement_scatter")
    return fig


# ---------------------------------------------------------------------------
# Plot 6 — Relative improvement bar chart: (std_err - qft_err) / std_err
# ---------------------------------------------------------------------------

def plot_relative_improvement(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    std_df = df[df["method"] == "Standard"][
        ["model", "n_sites", "ansatz", "optimizer", "mean_rel_error"]
    ].rename(columns={"mean_rel_error": "std_err"})

    records = []
    for method in QFT_METHODS:
        qft_df = df[df["method"] == method][
            ["model", "n_sites", "ansatz", "optimizer", "mean_rel_error"]
        ].rename(columns={"mean_rel_error": "qft_err"})
        merged = std_df.merge(qft_df, on=["model", "n_sites", "ansatz", "optimizer"])
        if merged.empty:
            continue
        merged["rel_improvement"] = (
            (merged["std_err"] - merged["qft_err"]) / merged["std_err"].clip(lower=1e-10) * 100
        )
        for model in merged["model"].unique():
            m_sub = merged[merged["model"] == model]
            records.append({
                "method": method,
                "model": model,
                "mean_improvement": m_sub["rel_improvement"].mean(),
                "std_improvement": m_sub["rel_improvement"].std(),
            })

    if not records:
        return plt.figure()

    df_imp = pd.DataFrame(records)
    models = sorted(df_imp["model"].unique())
    methods = [m for m in QFT_METHODS if m in df_imp["method"].unique()]
    x = np.arange(len(models))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(12, 5))
    for k, method in enumerate(methods):
        sub = df_imp[df_imp["method"] == method]
        means = [sub[sub["model"] == m]["mean_improvement"].values[0]
                 if m in sub["model"].values else np.nan for m in models]
        stds  = [sub[sub["model"] == m]["std_improvement"].values[0]
                 if m in sub["model"].values else np.nan for m in models]
        bars = ax.bar(
            x + k * width - 0.4 + width / 2, means, width,
            yerr=stds, label=method,
            color=METHOD_COLORS[method], alpha=0.85, capsize=4,
        )
        # Colour negative bars differently
        for bar, val in zip(bars, means, strict=False):
            if val is not None and not np.isnan(val) and val < 0:
                bar.set_alpha(0.4)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("Relative improvement over Standard (%)")
    ax.set_title("Mean Relative Improvement of QFT Methods vs Standard\n"
                 "(positive = QFT better, aggregated over all ansatz/optimizer/size)",
                 fontweight="bold")
    ax.legend()

    plt.tight_layout()
    _save(fig, output_dir, "06_relative_improvement")
    return fig


# ---------------------------------------------------------------------------
# Plot 7 — Seed variance: std of rel error per method
# ---------------------------------------------------------------------------

def plot_seed_variance(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    methods = ordered_methods(df["method"].unique())
    models = sorted(df["model"].unique())

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    width = 0.8 / len(methods)

    for k, method in enumerate(methods):
        sub = df[df["method"] == method]
        means = [sub[sub["model"] == m]["std_rel_error"].mean() for m in models]
        ax.bar(
            x + k * width - 0.4 + width / 2, means, width,
            label=method, color=METHOD_COLORS[method], alpha=0.85,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("Mean std of rel. error across seeds (%)")
    ax.set_title("Sensitivity to Initial Parameters  (lower = more stable)",
                 fontweight="bold")
    ax.legend(fontsize=9)

    plt.tight_layout()
    _save(fig, output_dir, "07_seed_variance")
    return fig


# ---------------------------------------------------------------------------
# Plot 8 — Method × Model heatmap of mean rel error
# ---------------------------------------------------------------------------

def plot_method_model_heatmap(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    methods = ordered_methods(df["method"].unique())
    models = sorted(df["model"].unique())

    pivot = df.groupby(["method", "model"])["mean_rel_error"].mean().unstack("model")
    pivot = pivot.reindex(methods)[models]

    fig, ax = plt.subplots(figsize=(len(models) * 1.8 + 1, len(methods) * 1.2 + 1))
    sns.heatmap(
        pivot, annot=True, fmt=".2f", cmap="YlOrRd",
        cbar_kws={"label": "Mean rel. error (%)"},
        linewidths=0.5, ax=ax,
    )
    ax.set_title("Mean Relative Error: Method × Hamiltonian\n(averaged over all ansatz/optimizer/n_sites/seeds)",
                 fontweight="bold")
    ax.set_xlabel("Hamiltonian")
    ax.set_ylabel("Method")

    plt.tight_layout()
    _save(fig, output_dir, "08_method_model_heatmap")
    return fig


# ---------------------------------------------------------------------------
# Plot 9 — Convergence curves: mean ± std energy vs iteration
# ---------------------------------------------------------------------------

def plot_convergence_curves(
    df: pd.DataFrame,
    convergence_dir: Path,
    model_filter: str | None = None,
    n_sites_filter: int | None = None,
    output_dir: Path | None = None,
) -> plt.Figure:
    """
    For each (ansatz, optimizer, method) group, plot mean ± std convergence.
    Filter by model and/or n_sites to keep the figure readable.
    """
    sub = df.copy()
    if model_filter:
        sub = sub[sub["model"] == model_filter]
    if n_sites_filter is not None:
        sub = sub[sub["n_sites"] == n_sites_filter]

    methods = ordered_methods(sub["method"].unique())
    ansatze = sorted(sub["ansatz"].unique())
    optimizers = sorted(sub["optimizer"].unique())

    n_rows = len(ansatze)
    n_cols = len(optimizers)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)

    for r, ansatz in enumerate(ansatze):
        for c, opt in enumerate(optimizers):
            ax = axes[r][c]
            panel_df = sub[(sub["ansatz"] == ansatz) & (sub["optimizer"] == opt)]
            for method in methods:
                m_df = panel_df[panel_df["method"] == method]
                curves: list[list[float]] = []
                for _, row in m_df.iterrows():
                    # Iterate seeds
                    seeds = row.get("seeds") or []
                    for seed in seeds:
                        for path in _find_convergence_files(
                            convergence_dir, row["model"], row["n_sites"],
                            ansatz, opt, method, seed,
                        ):
                            curves.append(_load_curve(path)[0])

                if not curves:
                    continue
                max_len = max(len(c) for c in curves)
                # Pad shorter curves with their last value
                padded = np.array(
                    [c + [c[-1]] * (max_len - len(c)) for c in curves],
                    dtype=float,
                )
                mean_curve = padded.mean(axis=0)
                std_curve = padded.std(axis=0)
                iters = np.arange(max_len)
                ax.plot(iters, mean_curve, color=METHOD_COLORS[method],
                        label=method, linewidth=1.5)
                ax.fill_between(iters,
                                mean_curve - std_curve,
                                mean_curve + std_curve,
                                color=METHOD_COLORS[method], alpha=0.2)

            title_parts = [f"{ansatz} / {opt}"]
            if model_filter:
                title_parts.append(model_filter)
            if n_sites_filter:
                title_parts.append(f"{n_sites_filter}q")
            ax.set_title("  ".join(title_parts), fontsize=8)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Energy")
            if r == 0 and c == 0:
                ax.legend(fontsize=7)

    suffix = ""
    if model_filter:
        suffix += f"_{model_filter}"
    if n_sites_filter:
        suffix += f"_{n_sites_filter}q"
    fig.suptitle(f"Convergence Curves (mean ± std across seeds){suffix}",
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, output_dir, f"09_convergence{suffix}")
    return fig


# ---------------------------------------------------------------------------
# Plot 10 — Per-ansatz scaling comparison
# ---------------------------------------------------------------------------

def plot_ansatz_scaling(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    ansatze = sorted(df["ansatz"].unique())
    methods = ordered_methods(df["method"].unique())
    chain_sizes = sorted(df["n_sites"].unique())

    fig, axes = plt.subplots(1, len(ansatze), figsize=(5 * len(ansatze), 5), sharey=False)
    if len(ansatze) == 1:
        axes = [axes]

    for ax, ansatz in zip(axes, ansatze, strict=False):
        sub = df[df["ansatz"] == ansatz]
        for method in methods:
            m_sub = sub[sub["method"] == method]
            means = m_sub.groupby("n_sites")["mean_rel_error"].mean().reindex(chain_sizes)
            stds  = m_sub.groupby("n_sites")["std_rel_error"].mean().reindex(chain_sizes)
            ax.errorbar(
                chain_sizes, means, yerr=stds,
                marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                label=method, capsize=4, linewidth=1.8, markersize=7, alpha=0.9,
            )
        ax.set_title(ansatz, fontweight="bold")
        ax.set_xlabel("Chain size (qubits)")
        ax.set_ylabel("Mean rel. error (%)")
        ax.set_xticks(chain_sizes)
        ax.legend(fontsize=8)

    fig.suptitle("Scaling by Ansatz Type", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "10_ansatz_scaling")
    return fig


# ---------------------------------------------------------------------------
# Plot 0 — All-methods comparison: mean ± std per (ansatz, optimizer) config
# ---------------------------------------------------------------------------

def plot_comparison_overview(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    """
    Grid of subplots (rows=models, cols=n_sites).
    Each subplot shows all methods as mean points ± std error bars,
    with x-axis = (ansatz, optimizer) configuration.
    """
    models = sorted(df["model"].unique())
    chain_sizes = sorted(df["n_sites"].unique())
    ansatze = sorted(df["ansatz"].unique())
    optimizers = sorted(df["optimizer"].unique())
    methods = ordered_methods(df["method"].unique())

    configs = [(a, o) for a in ansatze for o in optimizers]
    config_labels = [f"{a}\n{o}" for a, o in configs]
    x_base = np.arange(len(configs))

    n_methods = len(methods)
    offsets = np.linspace(-0.3, 0.3, n_methods)

    n_rows = len(models)
    n_cols = len(chain_sizes)
    panel_w = max(5.0, 1.4 * len(configs))
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(panel_w * n_cols, 4.0 * n_rows),
        squeeze=False,
    )

    for r, model in enumerate(models):
        for c, n_sites in enumerate(chain_sizes):
            ax = axes[r][c]
            sub = df[(df["model"] == model) & (df["n_sites"] == n_sites)]

            for k, method in enumerate(methods):
                m_sub = sub[sub["method"] == method]
                means, stds = [], []
                for ansatz, opt in configs:
                    row = m_sub[(m_sub["ansatz"] == ansatz) & (m_sub["optimizer"] == opt)]
                    if len(row):
                        means.append(float(row["mean_rel_error"].iloc[0]))
                        stds.append(float(row["std_rel_error"].iloc[0]))
                    else:
                        means.append(np.nan)
                        stds.append(np.nan)

                add_label = (r == 0 and c == 0)
                ax.errorbar(
                    x_base + offsets[k], means, yerr=stds,
                    fmt=METHOD_MARKERS[method],
                    color=METHOD_COLORS[method],
                    label=method if add_label else None,
                    capsize=4, markersize=8,
                    elinewidth=1.6, markeredgewidth=0.0,
                    linewidth=0,
                )

            ax.set_xticks(x_base)
            ax.set_xticklabels(config_labels, fontsize=7, rotation=20, ha="right")
            ax.set_title(f"{model}  |  {n_sites}q", fontweight="bold", fontsize=9)
            ax.set_ylabel("Mean rel. error (%)")
            ax.set_xlim(-0.6, len(configs) - 0.4)
            ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=len(methods), fontsize=10,
        bbox_to_anchor=(0.5, 1.01), frameon=True, title="Method",
    )
    fig.suptitle(
        "All-Methods Comparison: Mean ± Std Relative Error\n"
        "(each point = one (ansatz, optimizer) config; error bar = std across seeds)",
        fontweight="bold", y=1.05,
    )
    plt.tight_layout()
    _save(fig, output_dir, "00_comparison_overview")
    return fig


# ---------------------------------------------------------------------------
# Plot 11 — Wall-time scaling vs n_sites per method (one panel per model)
# ---------------------------------------------------------------------------

def plot_walltime_scaling(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    models = sorted(df["model"].unique())
    methods = ordered_methods(df["method"].unique())
    chain_sizes = sorted(df["n_sites"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharey=False)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models, strict=False):
        sub = df[df["model"] == model]
        for method in methods:
            m_sub = sub[sub["method"] == method]
            means = m_sub.groupby("n_sites")["mean_wall_time_s"].mean().reindex(chain_sizes)
            ax.plot(
                chain_sizes, means,
                marker=METHOD_MARKERS[method],
                color=METHOD_COLORS[method],
                label=method, linewidth=1.8, markersize=7, alpha=0.9,
            )
        ax.set_yscale("log")
        ax.set_title(model, fontweight="bold")
        ax.set_xlabel("Chain size (qubits)")
        ax.set_ylabel("Mean wall time per run (s, log)")
        ax.legend(fontsize=8)
        ax.set_xticks(chain_sizes)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Wall-Time Scaling vs System Size (log scale)",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "11_walltime_scaling")
    return fig


# ---------------------------------------------------------------------------
# Plot 12 — Speed vs accuracy tradeoff scatter
# ---------------------------------------------------------------------------

def plot_speed_accuracy_tradeoff(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure:
    methods = ordered_methods(df["method"].unique())

    fig, ax = plt.subplots(figsize=(9, 6))
    for method in methods:
        sub = df[df["method"] == method]
        ax.scatter(
            sub["mean_wall_time_s"], sub["mean_rel_error"],
            color=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
            label=method, alpha=0.55, s=42, edgecolors="none",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Mean wall time per run (s, log)")
    ax.set_ylabel("Mean rel. error (%)")
    ax.set_title("Speed vs Accuracy Tradeoff\n(each point = one (model, n_sites, ansatz, optimizer) config)",
                 fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, output_dir, "12_speed_accuracy_tradeoff")
    return fig


# ---------------------------------------------------------------------------
# Master entry point
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Phase 4 figures: fidelity, cost-fair convergence, gate-cost Pareto, win-rate CI
# ---------------------------------------------------------------------------

def plot_fidelity_scaling(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure | None:
    """Median ground-state INFIDELITY (1 - F) vs chain size, log scale."""
    if "median_infidelity" not in df.columns:
        return None
    models = sorted(df["model"].unique())
    methods = ordered_methods(df["method"].unique())
    chain_sizes = sorted(df["n_sites"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models, strict=False):
        sub = df[df["model"] == model]
        for method in methods:
            m_sub = sub[sub["method"] == method]
            vals = m_sub.groupby("n_sites")["median_infidelity"].median().reindex(chain_sizes)
            ax.plot(chain_sizes, np.maximum(vals, 1e-16),
                    marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                    label=method, linewidth=1.8, markersize=7, alpha=0.9)
        ax.set_title(model, fontweight="bold")
        ax.set_xlabel("Chain size (qubits)")
        ax.set_ylabel("Median infidelity  1 - |<psi|gs>|^2")
        ax.set_yscale("log")
        ax.set_xticks(chain_sizes)
        ax.legend(fontsize=8)
    fig.suptitle("Ground-State Infidelity Scaling", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "13_fidelity_scaling")
    return fig


def plot_error_vs_2q_gates(
    df: pd.DataFrame,
    output_dir: Path | None = None,
) -> plt.Figure | None:
    """Cost-fairness Pareto: median error vs two-qubit gate count per method."""
    if "n_2q_gates" not in df.columns:
        return None
    center_col = "median_rel_error" if "median_rel_error" in df.columns else "mean_rel_error"
    models = sorted(df["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5))
    if len(models) == 1:
        axes = [axes]
    n_max = df["n_sites"].max()
    for ax, model in zip(axes, models, strict=False):
        sub = df[(df["model"] == model) & (df["n_sites"] == n_max)]
        for method in ordered_methods(sub["method"].unique()):
            m_sub = sub[sub["method"] == method]
            if m_sub.empty:
                continue
            ax.scatter(m_sub["n_2q_gates"], np.maximum(m_sub[center_col], 1e-16),
                       color=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
                       s=70, label=method, alpha=0.85)
        ax.set_title(f"{model}  ({n_max}q)", fontweight="bold")
        ax.set_xlabel("Two-qubit gates (decomposed circuit)")
        ax.set_ylabel(f"{center_col} (%)")
        ax.set_yscale("log")
        ax.legend(fontsize=7)
    fig.suptitle("Accuracy vs Circuit Cost (Pareto view)", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "14_error_vs_2q_gates")
    return fig


def plot_win_rate_with_ci(
    df_raw: pd.DataFrame,
    output_dir: Path | None = None,
    baseline: str = "Standard",
    metric: str = "rel_error_pct",
) -> plt.Figure | None:
    """Win rate vs baseline with Wilson 95% CIs and Holm-corrected significance.

    The statistically honest replacement for bare '53% win rate' claims (F5).
    Requires the RAW per-seed CSV.
    """
    from .analysis import method_comparison_table

    table = method_comparison_table(df_raw, baseline=baseline, metric=metric)
    if table.empty:
        return None
    table = table.sort_values("win_rate", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(table) + 2))
    y = np.arange(len(table))
    err_low = table["win_rate"] - table["win_ci_low"]
    err_high = table["win_ci_high"] - table["win_rate"]
    colors = [METHOD_COLORS[m] for m in table["method"]]
    ax.barh(y, table["win_rate"], xerr=[err_low, err_high],
            color=colors, alpha=0.85, capsize=3)
    for i, (_, row) in enumerate(table.iterrows()):
        marker = "*" if row["significant_5pct"] else ""
        ax.text(row["win_ci_high"] + 0.01, i,
                f"n={row['n_pairs']} p={row['p_holm']:.3f}{marker}",
                va="center", fontsize=7)
    ax.axvline(0.5, color="k", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(table["method"], fontsize=8)
    ax.set_xlabel(f"Win rate vs {baseline} (Wilson 95% CI; * = Holm p < 0.05)")
    ax.set_xlim(0, 1.05)
    ax.set_title(f"Paired win rates on {metric}", fontweight="bold")
    plt.tight_layout()
    _save(fig, output_dir, "15_win_rate_ci")
    return fig


def plot_cost_fair_convergence(
    df_raw: pd.DataFrame,
    convergence_dir: Path,
    model: str,
    n_sites: int,
    output_dir: Path | None = None,
) -> plt.Figure | None:
    """Best-so-far energy vs cumulative circuit evaluations (cost on the x axis).

    Iteration-count convergence plots hide that one L-BFGS iteration costs an
    eval + a gradient while one COBYLA iteration costs a single eval; plotting
    against eval_indices makes optimizer comparisons cost-fair (F4/F6).
    """
    sub = df_raw[(df_raw["model"] == model) & (df_raw["n_sites"] == n_sites)]
    if sub.empty:
        return None
    optimizers = sorted(sub["optimizer"].unique())
    fig, axes = plt.subplots(1, len(optimizers), figsize=(5.5 * len(optimizers), 4.5),
                             squeeze=False)
    for c, opt in enumerate(optimizers):
        ax = axes[0][c]
        o_sub = sub[sub["optimizer"] == opt]
        for method in ordered_methods(o_sub["method"].unique()):
            m_sub = o_sub[o_sub["method"] == method]
            curves = []
            for _, row in m_sub.iterrows():
                for path in _find_convergence_files(
                    convergence_dir, model, n_sites, row["ansatz"],
                    opt, method, row["seed"],
                ):
                    energies, evals = _load_curve(path)
                    best = np.minimum.accumulate(np.asarray(energies, dtype=float))
                    curves.append((np.asarray(evals), best))
            if not curves:
                continue
            grid = np.arange(1, int(max(e[-1] for e, _ in curves)) + 1)
            interp = np.vstack([
                np.interp(grid, e, b, left=b[0], right=b[-1]) for e, b in curves
            ])
            med = np.median(interp, axis=0)
            ax.plot(grid, med, color=METHOD_COLORS[method], label=method, linewidth=1.6)
        ax.set_title(f"{model} {n_sites}q — {opt}", fontsize=9, fontweight="bold")
        ax.set_xlabel("Cumulative circuit evaluations")
        ax.set_ylabel("Best-so-far energy")
        if c == 0:
            ax.legend(fontsize=7)
    fig.suptitle("Cost-Fair Convergence (median best-so-far)", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, f"16_cost_fair_convergence_{model}_{n_sites}q")
    return fig


def save_all_plots(
    df: pd.DataFrame,
    output_dir: Path,
    convergence_dir: Path | None = None,
    df_raw: pd.DataFrame | None = None,
) -> None:
    """Generate and save all plots. Call after loading results CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving plots to {output_dir}/")

    plot_comparison_overview(df, output_dir)
    print("  [0/10] comparison overview done")

    plot_scaling(df, output_dir)
    print("  [1/10] scaling plot done")

    plot_win_rate_heatmap(df, output_dir)
    print("  [2/10] win-rate heatmap done")

    plot_optimizer_comparison(df, output_dir)
    print("  [3/10] optimizer comparison done")

    plot_error_distribution(df, output_dir)
    print("  [4/10] error distribution done")

    plot_improvement_scatter(df, output_dir)
    print("  [5/10] improvement scatter done")

    plot_relative_improvement(df, output_dir)
    print("  [6/10] relative improvement done")

    plot_seed_variance(df, output_dir)
    print("  [7/10] seed variance done")

    plot_method_model_heatmap(df, output_dir)
    print("  [8/10] method-model heatmap done")

    if convergence_dir is not None and convergence_dir.exists():
        # One convergence plot per unique (model, n_sites) with most data
        models = df["model"].unique()
        chain_sizes = sorted(df["n_sites"].unique())
        for model in models:
            for n in chain_sizes[:2]:  # Limit to first 2 sizes to avoid huge figs
                plot_convergence_curves(df, convergence_dir,
                                        model_filter=model,
                                        n_sites_filter=n,
                                        output_dir=output_dir)
        print("  [9/10] convergence curves done")
    else:
        print("  [9/10] convergence curves skipped (no convergence_dir)")

    plot_ansatz_scaling(df, output_dir)
    print("  [10/12] ansatz scaling done")

    plot_walltime_scaling(df, output_dir)
    print("  [11/12] wall-time scaling done")

    plot_speed_accuracy_tradeoff(df, output_dir)
    print("  [12/12] speed-accuracy tradeoff done")

    # Phase 4 figures (skipped automatically when columns/raw data are absent)
    if plot_fidelity_scaling(df, output_dir) is not None:
        print("  [13] fidelity scaling done")
    if plot_error_vs_2q_gates(df, output_dir) is not None:
        print("  [14] error-vs-gates Pareto done")
    if df_raw is not None:
        if plot_win_rate_with_ci(df_raw, output_dir) is not None:
            print("  [15] win-rate with Wilson CIs done")
        if convergence_dir is not None and convergence_dir.exists():
            model = df_raw["model"].mode().iat[0]
            n = int(df_raw[df_raw["model"] == model]["n_sites"].max())
            if plot_cost_fair_convergence(
                df_raw, convergence_dir, model, n, output_dir
            ) is not None:
                print("  [16] cost-fair convergence done")

    print(f"All plots saved to {output_dir}/")
