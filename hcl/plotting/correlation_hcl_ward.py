import pandas as pd
import scienceplots  # noqa
import seaborn as sns
from matplotlib import pyplot as plt

from hcl.definitions import ROOT_DIR
from hcl.entity.dataset import TextDatasets
from hcl.plotting.consts import (
    DATASET_ORDER,
    DATASET_PALETTE,
    dataset_display_name,
    figure_size,
    save_figure,
    setup_publication_style,
)


def main():
    setup_publication_style()
    # n_markers = 20
    datasets = [
        TextDatasets.BUILT_BENCH_CLUSTERING_P2P,
        TextDatasets.DBPEDIA_14,
        TextDatasets.CLUSTREC_COVID,
        TextDatasets.WIKICITIES,
    ]
    dataset_names = [dataset.value.technical_name for dataset in datasets]
    data_dir = ROOT_DIR / "results" / "data"
    if (data_dir / "explore_hcl_ward.csv").exists():
        df = pd.read_csv(data_dir / "explore_hcl_ward.csv")
    else:
        # Results produced before the method was renamed from vMF to HCL.
        df = pd.read_csv(data_dir / "explore_vmf_ward.csv")
        df = df.rename(columns=lambda column: column.replace("vmf_", "hcl_"))
    df["dataset_name"] = df["dataset_name"].astype(str)
    df = df[df["dataset_name"].isin(dataset_names)]
    df["dataset_label"] = df["dataset_name"].map(dataset_display_name)
    df_mean = df.groupby(["dataset_label", "gamma"], as_index=False).mean(numeric_only=True)
    # gammas = sorted(df_mean["gamma"].unique().tolist())
    # new_gammas = []
    # for i in range(n_markers):
    #    new_gammas.append(gammas[int(i * len(gammas) / n_markers)])
    # df_mean = df_mean[df_mean["gamma"].isin(new_gammas)]

    labels = [label for label in DATASET_ORDER if label in set(df_mean["dataset_label"].dropna().unique())]
    marker_cycle = ["o", "s", "D", "^", "v", "P", "X", "*", "<", ">", "h", "8"]
    marker_map = {lab: marker_cycle[i % len(marker_cycle)] for i, lab in enumerate(labels)}
    palette = {label: DATASET_PALETTE[label] for label in labels}

    fig, axes = plt.subplots(
        1, 2, figsize=figure_size(columns=1, aspect=0.4, scale=0.9), sharey=True, layout="constrained"
    )
    for ax, column, title in zip(
        axes, ["pearson_corr", "pearson_corr_spherical"], ["Euclidean Ward", "Spherical Ward"], strict=True
    ):
        sns.lineplot(
            data=df_mean,
            x="gamma",
            y=column,
            hue="dataset_label",
            hue_order=labels,
            style="dataset_label",
            palette=palette,
            ax=ax,
        )
        ax.set_xscale("log")
        ax.set_xlabel(r"$\gamma$")
        ax.set_title(title)
        ax.get_legend().remove()
    axes[0].set_ylabel("Correlation")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=4, frameon=False)
    save_figure(fig, ROOT_DIR / "results" / "plots" / "pearson_corr_gamma.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=figure_size(columns=1, scale=0.55), layout="constrained")
    df_skew = df.groupby(["dataset_label", "gamma"], as_index=False).mean(numeric_only=True)
    df_skew = df_skew[df_skew["gamma"] <= 0.1]

    sns.lineplot(
        data=df_skew,
        x="gamma",
        y="hcl_cluster_skew",
        hue="dataset_label",
        hue_order=labels,
        markers=marker_map,
        palette=palette,
        style="dataset_label",
        ax=ax,
    )
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel("Skewness")

    handles, legend_labels = ax.get_legend_handles_labels()
    if ax.get_legend() is not None:
        ax.get_legend().remove()  # ty:ignore[unresolved-attribute]
    fig.legend(
        handles,
        legend_labels,
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    save_figure(fig, ROOT_DIR / "results" / "plots" / "skewness_gamma.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
