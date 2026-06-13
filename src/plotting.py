from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

METHOD_COLORS = {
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
    # Controls — greys/browns
    "Hadamard-Before":             "#7f8c8d",
    "Hadamard-Sandwich":           "#95a5a6",
    "RandomEntangler-Before":      "#a04000",
    "RandomEntangler-Sandwich":    "#ca6f1e",
    # Fermionic FT family — blues
    "FFT-Sandwich":                "#1f618d",
    "FFT-Only-Before":             "#2980b9",
    "FFT-Only-After":              "#5499c7",
    # True fractional QFT family — pinks
    "TrueFracQFT-Sandwich-a05":    "#c0392b",
    "TrueFracQFT-Only-Before-a05": "#e6699f",
    "TrueFracQFT-Only-After-a05":  "#922b6c",
}
METHOD_MARKERS = {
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
    "Hadamard-Before":             "1",
    "Hadamard-Sandwich":           "2",
    "RandomEntangler-Before":      "3",
    "RandomEntangler-Sandwich":    "4",
    "FFT-Sandwich":                "*",
    "FFT-Only-Before":             "d",
    "FFT-Only-After":              "H",
    "TrueFracQFT-Sandwich-a05":    "8",
    "TrueFracQFT-Only-Before-a05": "x",
    "TrueFracQFT-Only-After-a05":  "+",
}
QFT_METHODS = [
    "QFT-Sandwich", "QFT-Only-Before", "QFT-Only-After",
    "AQFT2-Sandwich", "AQFT3-Sandwich", "AQFT2-Only-Before", "AQFT2-Only-After",
    "FracQFT-Sandwich-a05", "FracQFT-Only-Before-a05", "FracQFT-Only-After-a05",
    "Hadamard-Before", "Hadamard-Sandwich",
    "RandomEntangler-Before", "RandomEntangler-Sandwich",
    "FFT-Sandwich", "FFT-Only-Before", "FFT-Only-After",
    "TrueFracQFT-Sandwich-a05", "TrueFracQFT-Only-Before-a05",
    "TrueFracQFT-Only-After-a05",
]
ALL_METHODS_ORDERED = ["Standard"] + QFT_METHODS

# Plot 6: skip configs whose Standard baseline error (%) is below this floor —
# under it the baseline is numerical precision, not optimization quality.
_IMPROVEMENT_BASELINE_FLOOR = 1e-3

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


def _save(fig: plt.Figure, output_dir: Optional[Path], name: str) -> None:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / f"{name}.png", dpi=150, bbox_inches="tight")
        fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 1 — Scaling: mean ± std error vs n_sites per method (one panel/model)
# ---------------------------------------------------------------------------

def plot_scaling(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    models = sorted(df["model"].unique())
    methods = [m for m in ALL_METHODS_ORDERED
               if m in df["method"].unique()]
    chain_sizes = sorted(df["n_sites"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharey=False)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
        sub = df[df["model"] == model]
        for method in methods:
            m_sub = sub[sub["method"] == method]
            means = m_sub.groupby("n_sites")["mean_rel_error"].mean().reindex(chain_sizes)
            stds = m_sub.groupby("n_sites")["std_rel_error"].mean().reindex(chain_sizes)
            ax.errorbar(
                chain_sizes, means, yerr=stds,
                marker=METHOD_MARKERS[method],
                color=METHOD_COLORS[method],
                label=method, capsize=4, linewidth=1.8, markersize=7, alpha=0.9,
            )
        ax.set_title(model, fontweight="bold")
        ax.set_xlabel("Chain size (qubits)")
        ax.set_ylabel("Rel. error (%)")
        ax.legend(fontsize=8)
        ax.set_xticks(chain_sizes)

    fig.suptitle("Error Scaling vs System Size  (mean ± std across seeds)",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, output_dir, "01_scaling")
    return fig


# ---------------------------------------------------------------------------
# Plot 2 — Win-rate heatmaps: QFT method vs Standard (one heatmap/QFT variant)
# ---------------------------------------------------------------------------

def plot_win_rate_heatmap(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    models = sorted(df["model"].unique())
    chain_sizes = sorted(df["n_sites"].unique())

    # Only panels for methods actually in this campaign (the registry has 20).
    methods = [m for m in QFT_METHODS if m in df["method"].unique()]
    if not methods:
        return plt.figure()
    fig, axes = plt.subplots(1, len(methods), figsize=(7 * len(methods), 5))
    if len(methods) == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        win_matrix = np.full((len(models), len(chain_sizes)), np.nan)
        for i, model in enumerate(models):
            for j, n in enumerate(chain_sizes):
                cell = df[(df["model"] == model) & (df["n_sites"] == n)]
                # Matched comparison: same (ansatz, optimizer) config, QFT vs
                # Standard — what the title claims. (The previous cross
                # product compared every QFT config against every Standard
                # config, mixing ansaetze/optimizers.)
                paired = cell[cell["method"] == method][
                    ["ansatz", "optimizer", "mean_rel_error"]
                ].merge(
                    cell[cell["method"] == "Standard"][
                        ["ansatz", "optimizer", "mean_rel_error"]
                    ],
                    on=["ansatz", "optimizer"], suffixes=("_qft", "_std"),
                )
                if len(paired):
                    win_matrix[i, j] = 100 * (
                        paired["mean_rel_error_qft"] < paired["mean_rel_error_std"]
                    ).mean()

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
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    chain_sizes = sorted(df["n_sites"].unique())
    methods = [m for m in ALL_METHODS_ORDERED
               if m in df["method"].unique()]
    optimizers = sorted(df["optimizer"].unique())

    fig, axes = plt.subplots(1, len(chain_sizes), figsize=(6 * len(chain_sizes), 5), sharey=False)
    if len(chain_sizes) == 1:
        axes = [axes]

    palette = sns.color_palette("Set2", len(optimizers))
    opt_colors = dict(zip(optimizers, palette))

    for ax, n in zip(axes, chain_sizes):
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
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    df_seed = expand_to_per_seed(df)
    methods = [m for m in ALL_METHODS_ORDERED
               if m in df_seed["method"].unique()]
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
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    # Only panels for methods actually in this campaign (the registry has 20).
    methods = [m for m in QFT_METHODS if m in df["method"].unique()]
    if not methods:
        return plt.figure()
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 5))
    if len(methods) == 1:
        axes = [axes]

    std_df = df[df["method"] == "Standard"][
        ["model", "n_sites", "ansatz", "optimizer", "mean_rel_error"]
    ].rename(columns={"mean_rel_error": "std_err"})

    for ax, method in zip(axes, methods):
        qft_df = df[df["method"] == method][
            ["model", "n_sites", "ansatz", "optimizer", "mean_rel_error"]
        ].rename(columns={"mean_rel_error": "qft_err"})

        merged = std_df.merge(qft_df, on=["model", "n_sites", "ansatz", "optimizer"])
        if merged.empty:
            continue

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
    output_dir: Optional[Path] = None,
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
        # (std-qft)/std is meaningless when Standard already sits at numerical
        # precision: a 1e-14% baseline turns any finite qft_err into a ~1e13%
        # "regression" that dominates the aggregate. Exclude those configs.
        merged = merged[merged["std_err"] >= _IMPROVEMENT_BASELINE_FLOOR]
        if merged.empty:
            continue
        merged["rel_improvement"] = (
            (merged["std_err"] - merged["qft_err"]) / merged["std_err"] * 100
        )
        # Median + IQR: the ratio is bounded above by +100 but unbounded
        # below, so a mean +- std is dominated by a few large regressions.
        for model in merged["model"].unique():
            vals = merged.loc[merged["model"] == model, "rel_improvement"]
            records.append({
                "method": method,
                "model": model,
                "med": vals.median(),
                "q1": vals.quantile(0.25),
                "q3": vals.quantile(0.75),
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
        sub = df_imp[df_imp["method"] == method].set_index("model")
        med = np.array([sub.loc[m, "med"] if m in sub.index else np.nan for m in models])
        lo = np.array([sub.loc[m, "q1"] if m in sub.index else np.nan for m in models])
        hi = np.array([sub.loc[m, "q3"] if m in sub.index else np.nan for m in models])
        yerr = np.nan_to_num(np.vstack([med - lo, hi - med]), nan=0.0)
        bars = ax.bar(
            x + k * width - 0.4 + width / 2, med, width,
            yerr=yerr, label=method,
            color=METHOD_COLORS[method], alpha=0.85, capsize=4,
        )
        # Colour negative bars differently
        for bar, val in zip(bars, med):
            if not np.isnan(val) and val < 0:
                bar.set_alpha(0.4)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("Relative improvement over Standard (%)")
    ax.set_title("Median Relative Improvement of QFT Methods vs Standard\n"
                 "(positive = QFT better; bars = IQR; configs where Standard err "
                 f"< {_IMPROVEMENT_BASELINE_FLOOR:g}% excluded)",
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
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    methods = [m for m in ALL_METHODS_ORDERED
               if m in df["method"].unique()]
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
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    methods = [m for m in ALL_METHODS_ORDERED if m in df["method"].unique()]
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
    model_filter: Optional[str] = None,
    n_sites_filter: Optional[int] = None,
    output_dir: Optional[Path] = None,
    shots_tagged: bool = False,
) -> plt.Figure:
    """
    For each (ansatz, optimizer, method) group, plot mean ± std convergence.
    Filter by model and/or n_sites to keep the figure readable.

    `shots_tagged=True` reconstructs the per-run convergence key with the
    ``__shots<N>`` segment that RunSpec adds for shots-swept campaigns, so the
    JSON files are found. (Hamiltonian-swept rows never reach this plot — they
    are routed to plot_sweep — so only the shots tag is needed here.)
    """
    sub = df.copy()
    if model_filter:
        sub = sub[sub["model"] == model_filter]
    if n_sites_filter is not None:
        sub = sub[sub["n_sites"] == n_sites_filter]

    methods = [m for m in ALL_METHODS_ORDERED
               if m in sub["method"].unique()]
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
                    shots_tag = (
                        f"__shots{int(row['shots'])}"
                        if shots_tagged and pd.notna(row.get("shots"))
                        else ""
                    )
                    for seed in seeds:
                        key = (
                            f"{row['model']}{shots_tag}__{row['n_sites']}q__{ansatz}"
                            f"__{opt}__{method}__seed{seed}"
                        )
                        path = convergence_dir / f"{key}.json"
                        if path.exists():
                            with open(path) as f:
                                curves.append(json.load(f))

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
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    ansatze = sorted(df["ansatz"].unique())
    methods = [m for m in ALL_METHODS_ORDERED
               if m in df["method"].unique()]
    chain_sizes = sorted(df["n_sites"].unique())

    fig, axes = plt.subplots(1, len(ansatze), figsize=(5 * len(ansatze), 5), sharey=False)
    if len(ansatze) == 1:
        axes = [axes]

    for ax, ansatz in zip(axes, ansatze):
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
    output_dir: Optional[Path] = None,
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
    methods = [m for m in ALL_METHODS_ORDERED
               if m in df["method"].unique()]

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
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    models = sorted(df["model"].unique())
    methods = [m for m in ALL_METHODS_ORDERED
               if m in df["method"].unique()]
    chain_sizes = sorted(df["n_sites"].unique())

    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), sharey=False)
    if len(models) == 1:
        axes = [axes]

    for ax, model in zip(axes, models):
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
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    methods = [m for m in ALL_METHODS_ORDERED
               if m in df["method"].unique()]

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
# Plot 13 — Parameter sweeps: error vs swept Hamiltonian parameter
# ---------------------------------------------------------------------------

# Known phase transitions to mark: (model, sweep_param) -> (x, label).
# Values assume the canonical couplings in configs (t = 1, Jxy = 1).
SWEEP_TRANSITIONS: dict[tuple[str, str], tuple[float, str]] = {
    ("KitaevChain", "mu"): (2.0, r"$\mu_c = 2t$"),
    ("XXZModel", "Jz"):    (1.0, "Heisenberg point"),
}


def _split_sweep(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split summary rows into (fixed-parameter, swept) subsets.

    Swept rows carry a non-empty `sweep_param`. Pre-sweep CSVs lack the
    column entirely — then everything is fixed-parameter.
    """
    if "sweep_param" not in df.columns:
        return df, df.iloc[0:0]
    swept = df["sweep_param"].notna() & (df["sweep_param"].astype(str) != "")
    return df[~swept], df[swept]


def plot_sweep(
    df_sweep: pd.DataFrame,
    output_dir: Optional[Path] = None,
    transitions: Optional[dict] = None,
) -> list[plt.Figure]:
    """Mean error vs swept parameter: one figure per (model, sweep_param),
    one panel per chain size.

    Lines are methods when several are present (averaged over ansatz and
    optimizer, like plot_scaling); with a single method (the standard_only
    phase-scan case) lines are ansatze instead (averaged over optimizers).
    Known transitions from SWEEP_TRANSITIONS are marked with a dashed line —
    pass `transitions={}` to suppress, or a custom dict for non-canonical
    couplings (the marker positions assume t = 1 / Jxy = 1).
    """
    transitions = SWEEP_TRANSITIONS if transitions is None else transitions
    figs: list[plt.Figure] = []

    for (model, param), sub in df_sweep.groupby(["model", "sweep_param"]):
        chain_sizes = sorted(sub["n_sites"].unique())
        methods = [m for m in ALL_METHODS_ORDERED if m in sub["method"].unique()]
        by_method = len(methods) > 1
        if by_method:
            lines = [(m, METHOD_COLORS[m], METHOD_MARKERS[m]) for m in methods]
            hue_col = "method"
        else:
            ansatze = sorted(sub["ansatz"].unique())
            palette = sns.color_palette("Set2", len(ansatze))
            lines = [(a, palette[k], "o") for k, a in enumerate(ansatze)]
            hue_col = "ansatz"

        fig, axes = plt.subplots(
            1, len(chain_sizes), figsize=(5.5 * len(chain_sizes), 4.5), sharey=True
        )
        if len(chain_sizes) == 1:
            axes = [axes]

        for ax, n in zip(axes, chain_sizes):
            n_sub = sub[sub["n_sites"] == n]
            for label, color, marker in lines:
                l_sub = n_sub[n_sub[hue_col] == label]
                means = l_sub.groupby("sweep_value")["mean_rel_error"].mean()
                stds = l_sub.groupby("sweep_value")["std_rel_error"].mean()
                ax.errorbar(
                    means.index, means.values,
                    yerr=stds.reindex(means.index).values,
                    marker=marker, color=color, label=label,
                    capsize=3, linewidth=1.8, markersize=6, alpha=0.9,
                )
            if (model, param) in transitions:
                x_c, t_label = transitions[(model, param)]
                ax.axvline(x_c, color="black", linestyle="--",
                           linewidth=1.2, alpha=0.6)
                ax.text(x_c, ax.get_ylim()[1], f" {t_label}",
                        fontsize=8, va="top")
            ax.set_title(f"{model}  |  {n}q", fontweight="bold")
            ax.set_xlabel(param)
            ax.set_ylabel("Mean rel. error (%)")
            ax.legend(fontsize=8, title=hue_col)

        method_note = "" if by_method else f"; method: {methods[0]}" if methods else ""
        fig.suptitle(
            f"{model}: error vs {param}  (mean ± std across seeds{method_note})",
            fontweight="bold", y=1.04,
        )
        plt.tight_layout()
        _save(fig, output_dir, f"13_sweep_{model}_{param}")
        figs.append(fig)
    return figs


# ---------------------------------------------------------------------------
# Plot 14 — Shot-noise scaling: error vs shot count (the shots_sweep deliverable)
# ---------------------------------------------------------------------------

def plot_shots_scaling(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> list[plt.Figure]:
    """Mean error vs shot count: one figure per model, one panel per chain size,
    lines = methods (mean ± std across seeds, averaged over ansatz/optimizer).

    This is the headline view for a ``shots_sweep`` campaign — how VQE accuracy
    depends on the per-evaluation shot budget. Only meaningful when the summary
    spans more than one shot count; ``save_all_plots`` calls it in that case
    (and on the *full* df, before faceting the rest of the suite per shot count).
    Models that also carry a Hamiltonian sweep are averaged over the swept
    parameter here; the parameter-resolved view is plot_sweep, faceted per shot
    count.
    """
    figs: list[plt.Figure] = []
    models = sorted(df["model"].unique())
    for model in models:
        sub = df[df["model"] == model]
        chain_sizes = sorted(sub["n_sites"].unique())
        methods = [m for m in ALL_METHODS_ORDERED if m in sub["method"].unique()]

        fig, axes = plt.subplots(
            1, len(chain_sizes), figsize=(5.5 * len(chain_sizes), 4.5), sharey=True
        )
        if len(chain_sizes) == 1:
            axes = [axes]

        for ax, n in zip(axes, chain_sizes):
            n_sub = sub[sub["n_sites"] == n]
            for method in methods:
                m_sub = n_sub[n_sub["method"] == method]
                means = m_sub.groupby("shots")["mean_rel_error"].mean()
                if means.empty:
                    continue
                stds = m_sub.groupby("shots")["std_rel_error"].mean()
                ax.errorbar(
                    means.index, means.values,
                    yerr=stds.reindex(means.index).values,
                    marker=METHOD_MARKERS[method], color=METHOD_COLORS[method],
                    label=method, capsize=3, linewidth=1.8, markersize=6, alpha=0.9,
                )
            ax.set_xscale("log", base=2)
            ax.set_title(f"{model}  |  {n}q", fontweight="bold")
            ax.set_xlabel("Shots per evaluation")
            ax.set_ylabel("Mean rel. error (%)")
            ax.legend(fontsize=8, title="method")

        fig.suptitle(f"{model}: error vs shot count  (mean ± std across seeds)",
                     fontweight="bold", y=1.04)
        plt.tight_layout()
        _save(fig, output_dir, f"14_shots_{model}")
        figs.append(fig)
    return figs


# ---------------------------------------------------------------------------
# Master entry point
# ---------------------------------------------------------------------------

def save_all_plots(
    df: pd.DataFrame,
    output_dir: Path,
    convergence_dir: Optional[Path] = None,
) -> None:
    """Generate and save all plots. Call after loading results CSV.

    Shot-aware: if the summary spans more than one shot count (a ``shots_sweep``
    campaign) the per-method/per-config plots would otherwise silently average
    over shot counts. Instead we render the cross-shots ``plot_shots_scaling``
    once on the full data, then render the full suite separately for each shot
    count into a ``shots<N>/`` subdirectory. Exact and single-shot campaigns are
    unaffected (one suite, in ``output_dir`` directly — byte-identical layout to
    before).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    shot_counts = (
        sorted(int(s) for s in df["shots"].dropna().unique())
        if "shots" in df.columns else []
    )

    if len(shot_counts) > 1:
        print(f"Saving plots to {output_dir}/ (shots sweep: {shot_counts})")
        plot_shots_scaling(df, output_dir)
        print(f"  [14]   shots-scaling figures done "
              f"({df['model'].nunique()} model(s), {len(shot_counts)} shot counts)")
        for s in shot_counts:
            sub_dir = output_dir / f"shots{s}"
            print(f"  --- shots = {s} -> {sub_dir}/ ---")
            _render_plot_suite(df[df["shots"] == s], sub_dir,
                               convergence_dir, shots_tagged=True)
        print(f"All plots saved to {output_dir}/")
        return

    print(f"Saving plots to {output_dir}/")
    _render_plot_suite(df, output_dir, convergence_dir, shots_tagged=False)
    print(f"All plots saved to {output_dir}/")


def _render_plot_suite(
    df: pd.DataFrame,
    output_dir: Path,
    convergence_dir: Optional[Path] = None,
    shots_tagged: bool = False,
) -> None:
    """Render the full (non-shots-faceting) plot suite for one slice of data."""
    output_dir.mkdir(parents=True, exist_ok=True)

    df, df_sweep = _split_sweep(df)
    if not df_sweep.empty:
        plot_sweep(df_sweep, output_dir)
        print(f"  [13]   parameter sweep figures done "
              f"({df_sweep['model'].nunique()} swept model(s))")
    if df.empty:
        print("  [note] no fixed-parameter rows; standard plots skipped")
        return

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
                                        output_dir=output_dir,
                                        shots_tagged=shots_tagged)
        print("  [9/10] convergence curves done")
    else:
        print("  [9/10] convergence curves skipped (no convergence_dir)")

    plot_ansatz_scaling(df, output_dir)
    print("  [10/12] ansatz scaling done")

    plot_walltime_scaling(df, output_dir)
    print("  [11/12] wall-time scaling done")

    plot_speed_accuracy_tradeoff(df, output_dir)
    print("  [12/12] speed-accuracy tradeoff done")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.plotting",
        description="QFT-VQE Plot Generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--results", type=Path, required=True,
        help="Path to aggregated summary CSV (e.g. data/quick_test.csv)",
    )
    p.add_argument(
        "--output-dir", type=Path, default=None,
        help="Directory for plot PNG/PDF files "
             "(default: plots/<csv stem>, e.g. data/test/test.csv -> plots/test)",
    )
    p.add_argument(
        "--convergence-dir", type=Path, default=None,
        help="Directory of per-run convergence JSON files "
             "(default: <results-csv dir>/convergence, if it exists)",
    )
    p.add_argument(
        "--model", type=str, default=None,
        help="Filter convergence plots to a specific model",
    )
    p.add_argument(
        "--n-sites", type=int, default=None,
        help="Filter convergence plots to a specific chain size",
    )
    p.add_argument(
        "--no-show", action="store_true",
        help="Do not call plt.show(); useful for headless servers",
    )
    return p.parse_args()


def main() -> None:
    """Generate all result plots from an aggregated summary CSV.

    Point --results at the data file; figures land in plots/<csv stem>/ and
    the sibling convergence/ dir is picked up automatically:

        python -m src.plotting --results data/test/test.csv
        python -m src.plotting --results data/test/test.csv --model TightBinding --n-sites 4
        python -m src.plotting --results data/test/test.csv --output-dir plots/custom
    """
    args = parse_args()

    if not args.results.exists():
        print(f"[ERROR] Results file not found: {args.results}")
        sys.exit(1)

    # Data lives in data/, figures in plots/: a bare --results is enough.
    if args.output_dir is None:
        args.output_dir = Path("plots") / args.results.stem
    if args.convergence_dir is None:
        sibling = args.results.parent / "convergence"
        if sibling.exists():
            args.convergence_dir = sibling

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")

    df = load_results(args.results)
    print(f"Loaded {len(df)} rows from {args.results}")
    print(f"Methods  : {sorted(df['method'].unique())}")
    print(f"Models   : {sorted(df['model'].unique())}")
    print(f"Sizes    : {sorted(df['n_sites'].unique())}")
    print(f"Ansatze  : {sorted(df['ansatz'].unique())}")
    print(f"Max seeds: {df['n_seeds'].max()}")

    save_all_plots(df, output_dir=args.output_dir, convergence_dir=args.convergence_dir)

    # Extra convergence plot if model/n_sites specified
    if args.convergence_dir and (args.model or args.n_sites):
        shots_tagged = (
            "shots" in df.columns and df["shots"].dropna().nunique() > 1
        )
        plot_convergence_curves(
            df, args.convergence_dir,
            model_filter=args.model,
            n_sites_filter=args.n_sites,
            output_dir=args.output_dir,
            shots_tagged=shots_tagged,
        )


if __name__ == "__main__":
    main()
