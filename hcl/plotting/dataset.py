import os
from typing import Any

import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
import seaborn as sns
from critdd import Diagram, Diagrams
from matplotlib import pyplot as plt

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import (
    CLUSTERER_LABELS,
    categorical_palette,
    clusterer_label_order,
    critdd_cycle_list,
    critdd_preamble,
    dataset_display_name,
    figure_size,
    page_aspect_limit,
    save_figure,
    setup_publication_style,
)
from hcl.plotting.latex_table import grouped_top3_latex, style_top3_latex

LANDSCAPE_ASPECT = 1 / np.sqrt(2)


def _clusterer_order(df: pd.DataFrame) -> list[str]:
    present = set(df["clusterer_label"])
    return clusterer_label_order(present)


def _plot_metric_table(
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


def _write_metric_latex_table(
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


COMBINED_METRICS = {"v_measure_effective": "V", "ami_nearest": "AMI", "ari_nearest": "ARI"}


def _write_combined_metric_table(df: pd.DataFrame) -> None:
    """Per-dataset table with V-Measure, AMI and ARI grouped per algorithm; top-3 per row and metric are marked.

    For HDBSCAN+, AMI/ARI assign noise points to the nearest cluster (identical to ami/ari for methods without noise).
    """
    dataset_order = sorted(df["dataset_label"].unique())
    clusterer_order = _clusterer_order(df)
    tables = {
        label: df.pivot_table(index="dataset_label", columns="clusterer_label", values=metric, aggfunc="mean").reindex(
            index=dataset_order, columns=clusterer_order
        )
        for metric, label in COMBINED_METRICS.items()
    }
    for table in tables.values():
        table.loc["Mean"] = table.mean(axis=0)
    path = ROOT_DIR / "results" / "tables" / "datasets_metrics_mean.tex"
    path.write_text(grouped_top3_latex(tables), encoding="utf-8")


def _write_metric_heatmap(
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


def _write_critical_difference_diagram(
    df: pd.DataFrame,
    *,
    metric: str,
    metric_label: str,
) -> None:
    scores = _metric_scores(df, metric=metric, metric_label=metric_label)
    diagram = Diagram(
        scores.to_numpy(),
        treatment_names=scores.columns,
        maximize_outcome=True,
    )
    options = {
        "alpha": 0.05,
        "adjustment": "holm",
        "reverse_x": True,
        "axis_options": {
            "every label/.style": "font=\\normalsize",
        },
        "tikzpicture_options": {"treatment label/.style": "font=\\normalsize"},
    }
    stem = f"datasets_{metric}_cd"
    diagram.to_file(ROOT_DIR / "results" / "tables" / f"{stem}.tex", **options)
    diagram.to_file(ROOT_DIR / "results" / "plots" / f"{stem}.pdf", **options)


def _write_metrics_critical_difference_diagram(df: pd.DataFrame) -> None:
    """One row per metric (V-Measure, AMI, ARI); blocks are the datasets (scores averaged over the splits)."""
    from hcl.plotting.embedding_models import _save_critdd_diagram

    clusterer_order = _clusterer_order(df)
    scores = [_metric_scores(df, metric=metric, metric_label=label).to_numpy() for metric, label in CD_METRICS.items()]
    diagram = Diagrams(
        scores, diagram_names=list(CD_METRICS.values()), treatment_names=clusterer_order, maximize_outcome=True
    )
    _save_critdd_diagram(diagram, "datasets_metrics_cd_2d.pdf", clusterer_order)
    for metric_label, single in zip(CD_METRICS.values(), diagram.diagrams, strict=True):
        print(metric_label, dict(zip(clusterer_order, np.round(single.average_ranks, 2).tolist(), strict=True)))
        print("  groups", single.get_groups(alpha=0.05, adjustment="holm"))


CD_METRICS = {"v_measure_effective": "V-Measure", "ami_nearest": "AMI", "ari_nearest": "ARI"}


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


def _write_2d_critical_difference_diagram(
    df: pd.DataFrame,
    *,
    metric: str,
    metric_label: str,
) -> None:
    dataset_order = sorted(df["dataset_label"].unique())
    clusterer_order = _clusterer_order(df)
    score_tables = []
    for dataset_label in dataset_order:
        scores = (
            df[df["dataset_label"] == dataset_label]
            .pivot(
                index="split",
                columns="clusterer_label",
                values=metric,
            )
            .reindex(columns=clusterer_order)
        )
        if scores.isna().any(axis=None):
            missing = int(scores.isna().sum().sum())
            msg = f"Cannot create {metric_label} 2D diagram for {dataset_label}: {missing} scores are missing"
            raise ValueError(msg)
        score_tables.append(scores)

    diagram = Diagrams(
        np.stack([scores.to_numpy() for scores in score_tables]),
        diagram_names=dataset_order,
        treatment_names=clusterer_order,
        maximize_outcome=True,
    )
    options = {
        "alpha": 0.05,
        "adjustment": "holm",
        "preamble": critdd_preamble(clusterer_order),
        "axis_options": {
            "cycle list": critdd_cycle_list(clusterer_order),
            "width": r"\axisdefaultwidth",
            "height": r"2.2*\axisdefaultheight",
            "legend style": "draw=none,fill=none,at={(0.25, -0.05)},anchor=north,row sep=0.4cm,/tikz/every even column/.append style={column sep=0.5cm}",
            "legend columns": "5",
        },
        "tikzpicture_options": {"treatment label/.style": "font=\\normalsize"},
    }
    stem = f"datasets_{metric}_cd_2d"
    diagram.to_file(ROOT_DIR / "results" / "tables" / f"{stem}.tex", **options)
    diagram.to_file(ROOT_DIR / "results" / "plots" / f"{stem}.pdf", **options)


def main() -> None:
    setup_publication_style()
    os.makedirs(ROOT_DIR / "results" / "plots", exist_ok=True)
    os.makedirs(ROOT_DIR / "results" / "tables", exist_ok=True)

    df = pd.read_csv(ROOT_DIR / "results" / "data" / "explore_datasets.csv")
    # Additional baselines (same splits); only the multi-e5-large runs belong to this experiment
    baselines_path = ROOT_DIR / "results" / "data" / "explore_baselines.csv"
    if baselines_path.exists():
        baselines = pd.read_csv(baselines_path)
        baselines = baselines[baselines["model_name"] == "intfloat/multilingual-e5-large"].drop(columns="model_name")
        df = pd.concat([df, baselines], ignore_index=True)
    df["clusterer_name"] = df["clusterer_name"].replace({"VmfHAC": "HclHAC"})
    df["dataset_label"] = df["dataset_name"].map(dataset_display_name)
    df["clusterer_label"] = df["clusterer_name"].map(CLUSTERER_LABELS).fillna(df["clusterer_name"])
    df["v_measure_effective"] = df["v_measure"] * (1.0 - df["noise_fraction"])

    _plot_metric_table(
        df,
        metric="v_measure_effective",
        metric_label="V-Measure",
        filename="datasets_v_measure.pdf",
    )
    _write_metric_heatmap(
        df,
        metric="v_measure_effective",
        statistic="mean",
    )
    _write_metric_latex_table(
        df,
        metric="v_measure_effective",
    )
    _write_combined_metric_table(df)
    _write_metric_heatmap(
        df,
        metric="v_measure_effective",
        statistic="std",
    )
    _write_critical_difference_diagram(
        df,
        metric="v_measure_effective",
        metric_label="V-Measure",
    )
    _write_2d_critical_difference_diagram(
        df,
        metric="v_measure_effective",
        metric_label="V-Measure",
    )
    _write_metrics_critical_difference_diagram(df)
    for metric in ("ami_nearest", "ari_nearest"):
        _write_2d_critical_difference_diagram(df, metric=metric, metric_label=CD_METRICS[metric])


if __name__ == "__main__":
    main()
