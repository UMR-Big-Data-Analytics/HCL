import os
from typing import Any

import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import wilcoxon

from hcl.definitions import ROOT_DIR
from hcl.plotting.baselines import holm
from hcl.plotting.consts import (
    CLUSTERER_COLORS,
    CLUSTERER_LABELS,
    HIGHLIGHT_CLUSTERER,
    categorical_palette,
    clusterer_label_order,
    dataset_display_name,
    figure_size,
    page_aspect_limit,
    save_figure,
    setup_publication_style,
)
from hcl.plotting.latex_table import grouped_top3_latex, style_top3_latex

LANDSCAPE_ASPECT = 1 / np.sqrt(2)
METRICS = {"v_measure_nearest": "V-Measure", "ami_nearest": "AMI", "ari_nearest": "ARI"}
ORACLE_LABEL = "HCL (oracle)"
TABLE_LABELS = {"v_measure_nearest": "V", "ami_nearest": "AMI", "ari_nearest": "ARI"}

MPL_MARKERS = {
    "HCL": ("o", True),
    "Ward": ("s", True),
    "Spherical Ward": ("s", False),
    "Gaussian VII": ("D", False),
    "Single": ("X", True),
    "Average": ("^", True),
    "Complete": ("D", True),
    "K-Means": ("p", True),
    "Spherical KM": ("s", True),
    "Spectral": ("v", True),
    "moVMF": ("*", True),
    "HDBSCAN$^+$": ("P", True),
}


def _clusterer_order(df: pd.DataFrame) -> list[str]:
    present = set(df["clusterer_label"])
    return clusterer_label_order(present)


def plot_metric_table(
    df: pd.DataFrame,
    *,
    metric: str,
    metric_label: str,
    filename: str,
) -> None:
    dataset_order = sorted(df["dataset_label"].unique())
    clusterer_order = _clusterer_order(df)
    clusterer_palette = categorical_palette(clusterer_order)

    rows = len(dataset_order)
    cols = len(clusterer_order)
    aspect = min(0.55 * rows / cols, LANDSCAPE_ASPECT, page_aspect_limit(columns=2))
    fig = plt.figure(figsize=figure_size(columns=2, aspect=aspect), layout="constrained")
    axes = np.atleast_2d(fig.subplots(rows, cols, sharex=True)).reshape(rows, cols)

    metric_min = float(df[metric].min())
    lower_limit = min(0.0, metric_min)
    padding = 0.02

    for row, dataset_label in enumerate(dataset_order):
        dataset_df = df[df["dataset_label"] == dataset_label]
        for col, clusterer_label in enumerate(clusterer_order):
            ax = axes[row, col]
            panel_df = dataset_df[dataset_df["clusterer_label"] == clusterer_label]
            if panel_df.empty:
                ax.text(0.5, 0.5, "--", ha="center", va="center", transform=ax.transAxes)
            else:
                sns.violinplot(
                    data=panel_df,
                    x=metric,
                    color=clusterer_palette[clusterer_label],
                    cut=0,
                    inner="quart",
                    linewidth=0.5,
                    width=0.85,
                    ax=ax,
                )

            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_yticks([])
            ax.set_xlim(lower_limit - padding, 1.0 + padding)
            ax.grid(axis="x", alpha=0.2, linewidth=0.4)
            ax.tick_params(axis="x", labelsize=5, pad=1)
            if row == 0:
                ax.set_title(clusterer_label, fontsize=6)
            if col == 0:
                ax.set_ylabel(dataset_label, rotation=0, ha="right", va="center", fontsize=6)

    fig.supxlabel(metric_label)
    save_figure(fig, ROOT_DIR / "results" / "plots" / filename)
    plt.close(fig)


def write_metric_latex_table(
    df: pd.DataFrame,
    *,
    metric: str,
) -> None:
    dataset_order = sorted(df["dataset_label"].unique())
    clusterer_order = _clusterer_order(df)
    pivot_kwargs: dict[str, Any] = {
        "index": "dataset_label",
        "columns": "clusterer_label",
        "values": metric,
    }
    mean_table = (
        df.pivot_table(**pivot_kwargs, aggfunc="mean").reindex(index=dataset_order, columns=clusterer_order).fillna(0.0)
    )
    std_table = (
        df.pivot_table(**pivot_kwargs, aggfunc="std").reindex(index=dataset_order, columns=clusterer_order).fillna(0.0)
    )

    mean_table.loc["Mean"] = mean_table.mean(axis=0)
    std_table.loc["Mean"] = std_table.mean(axis=0)

    latex = style_top3_latex(
        mean_table,
        std_table=std_table,
        std_mode="none",
    )

    path = ROOT_DIR / "results" / "tables" / f"datasets_{metric}_mean.tex"
    with open(path, "w", encoding="utf-8") as f:
        f.write(latex)

    appendix_latex = style_top3_latex(
        mean_table,
        std_table=std_table,
        std_mode="inline",
    )

    appendix_path = ROOT_DIR / "results" / "tables" / f"datasets_{metric}_mean_std.tex"
    with open(appendix_path, "w", encoding="utf-8") as f:
        f.write(appendix_latex)


def write_combined_metric_table(df: pd.DataFrame) -> None:
    dataset_order = sorted(df["dataset_label"].unique())
    clusterer_order = _clusterer_order(df)
    tables = {
        label: df.pivot_table(index="dataset_label", columns="clusterer_label", values=metric, aggfunc="mean").reindex(
            index=dataset_order, columns=clusterer_order
        )
        for metric, label in TABLE_LABELS.items()
    }
    oracle_path = ROOT_DIR / "results" / "data" / "explore_hcl_oracle.csv"
    unranked: tuple[str, ...] = ()
    if oracle_path.exists():
        oracle = pd.read_csv(oracle_path)
        oracle["dataset_label"] = oracle["dataset_name"].map(dataset_display_name)
        oracle = oracle.set_index("dataset_label")
        for metric, label in TABLE_LABELS.items():
            tables[label][ORACLE_LABEL] = oracle[metric].reindex(dataset_order)
        unranked = (ORACLE_LABEL,)
    for table in tables.values():
        table.loc["Mean"] = table.mean(axis=0)
    path = ROOT_DIR / "results" / "tables" / "datasets_metrics_mean.tex"
    path.write_text(grouped_top3_latex(tables, unranked=unranked), encoding="utf-8")


def write_metric_heatmap(
    df: pd.DataFrame,
    *,
    metric: str,
    statistic: str,
) -> None:
    dataset_order = sorted(df["dataset_label"].unique())
    clusterer_order = _clusterer_order(df)
    matrix = df.pivot_table(
        index="dataset_label",
        columns="clusterer_label",
        values=metric,
        aggfunc=statistic,  # ty:ignore[invalid-argument-type]
    ).reindex(index=dataset_order, columns=clusterer_order)
    matrix = matrix.fillna(0.0)
    matrix.loc["Mean"] = matrix.mean(axis=0)

    fig, ax = plt.subplots(figsize=figure_size(columns=1.8, aspect=1.0))  # ty:ignore[invalid-argument-type]
    heatmap = sns.heatmap(
        matrix,
        cmap="viridis",
        ax=ax,
        square=False,
        linewidths=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 6},
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    heatmap.set_xticklabels(heatmap.get_xticklabels(), rotation=90, ha="center", fontsize=7)
    heatmap.set_yticklabels(heatmap.get_yticklabels(), rotation=0, fontsize=8)
    for tick in heatmap.get_yticklabels():
        if tick.get_text() == "Mean":
            tick.set_fontweight("bold")
    cbar = heatmap.collections[0].colorbar
    if cbar is not None:
        cbar.set_label("")
    fig.subplots_adjust(bottom=0.22, left=0.48, right=0.9, top=0.98)
    fig.savefig(
        ROOT_DIR / "results" / "plots" / f"datasets_{metric}_{statistic}_heatmap.pdf",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


def _plot_control_diagram(df: pd.DataFrame, alpha: float = 0.05) -> None:
    control = HIGHLIGHT_CLUSTERER
    oracle_path = ROOT_DIR / "results" / "data" / "explore_hcl_oracle.csv"
    oracle = None
    if oracle_path.exists():
        oracle = pd.read_csv(oracle_path)
        oracle["dataset_label"] = oracle["dataset_name"].map(dataset_display_name)
        oracle = oracle.set_index("dataset_label")
    fig, ax = plt.subplots(figsize=figure_size(columns=1, aspect=0.45), layout="constrained")
    y, yticks = 0.0, []
    for row, (metric, metric_label) in enumerate(METRICS.items()):
        scores = _metric_scores(df, metric=metric, metric_label=metric_label)
        ranks = scores.rank(axis=1, ascending=False).mean()
        others = [c for c in scores.columns if c != control]
        p = np.array([wilcoxon(scores[control], scores[c], zero_method="pratt").pvalue for c in others])
        tied = [c for c, p_adjusted in zip(others, holm(p), strict=True) if p_adjusted >= alpha]
        yticks.append(y)
        ax.axhline(y, color="0.85", linewidth=0.6, zorder=0)
        if tied:
            control_group_ranks = ranks[[control, *tied]]
            offset = y - 0.16
            ax.plot(
                [control_group_ranks.min(), control_group_ranks.max()],
                [offset, offset],
                color="black",
                linewidth=0.9,
            )
        for method in scores.columns:
            marker, filled = MPL_MARKERS[method]
            color = "#" + CLUSTERER_COLORS[method]
            ax.scatter(
                ranks[method],
                y,
                marker=marker,
                s=28,
                facecolors=color if filled else "white",
                edgecolors=color,
                linewidths=0.9,
                label=method if row == 0 else None,
                zorder=3,
            )
        if oracle is not None:
            # Rank the oracle in place of HCL, so that the ranks of all other methods stay unchanged
            field = scores.drop(columns=control).assign(oracle=oracle[metric].reindex(scores.index))
            oracle_rank = field.rank(axis=1, ascending=False)["oracle"].mean()
            ax.scatter(
                oracle_rank,
                y,
                marker="o",
                s=28,
                facecolors="white",
                edgecolors="0.45",
                linewidths=0.9,
                label=ORACLE_LABEL if row == 0 else None,
                zorder=3,
            )
        y -= 0.6 + 0.16 * bool(tied)
    ax.set_yticks(yticks, list(METRICS.values()))
    ax.set_ylim(y + 0.3, 0.3)
    ax.set_xlim(12.3, 0.7)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Mean rank")
    ax.tick_params(axis="y", which="both", length=0)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.tick_params(axis="x", which="both", top=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(loc="outside lower center", ncol=4, frameon=False, columnspacing=1.0, handletextpad=0.2)
    save_figure(fig, ROOT_DIR / "results" / "plots" / "datasets_control_cd.pdf")


def _metric_scores(
    df: pd.DataFrame,
    *,
    metric: str,
    metric_label: str,
) -> pd.DataFrame:
    scores = df.pivot_table(
        index="dataset_label",
        columns="clusterer_label",
        values=metric,
        aggfunc="mean",
    ).reindex(columns=_clusterer_order(df))
    if scores.isna().any(axis=None):
        missing = int(scores.isna().sum().sum())
        msg = f"Cannot create {metric_label} critical difference diagram: {missing} scores are missing"
        raise ValueError(msg)
    return scores


def main() -> None:
    setup_publication_style()
    os.makedirs(ROOT_DIR / "results" / "plots", exist_ok=True)
    os.makedirs(ROOT_DIR / "results" / "tables", exist_ok=True)

    df = pd.read_csv(ROOT_DIR / "results" / "data" / "explore_datasets.csv")
    df["clusterer_name"] = df["clusterer_name"].replace({"VmfHAC": "HclHAC"})
    df["dataset_label"] = df["dataset_name"].map(dataset_display_name)
    df["clusterer_label"] = df["clusterer_name"].map(CLUSTERER_LABELS).fillna(df["clusterer_name"])

    plot_metric_table(
        df,
        metric="v_measure_nearest",
        metric_label="V-Measure",
        filename="datasets_v_measure.pdf",
    )
    write_metric_heatmap(
        df,
        metric="v_measure_nearest",
        statistic="mean",
    )
    write_metric_latex_table(
        df,
        metric="v_measure_nearest",
    )
    write_combined_metric_table(df)
    write_metric_heatmap(
        df,
        metric="v_measure_nearest",
        statistic="std",
    )


if __name__ == "__main__":
    main()
