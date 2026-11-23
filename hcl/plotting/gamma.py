import os

import pandas as pd
import scienceplots  # noqa
from matplotlib import pyplot as plt

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import dataset_display_name, figure_size, save_figure, setup_publication_style


def main():
    setup_publication_style()
    os.makedirs(ROOT_DIR / "results" / "plots", exist_ok=True)

    df = pd.read_csv(ROOT_DIR / "results" / "data" / "explore_gamma.csv")
    df["gamma"] = df["params"].apply(lambda p: eval(p)["gamma"])

    df["dataset_label"] = df["dataset_name"].map(dataset_display_name)
    df_mean = df[["gamma", "v_measure", "ami", "ari"]].groupby(["gamma"]).mean().sort_index()
    df_gvii = pd.read_csv(ROOT_DIR / "results" / "data" / "explore_gamma_gaussian_vii.csv")
    df_gvii["gamma"] = df_gvii["params"].apply(lambda p: eval(p)["gamma"])
    df_gvii_mean = df_gvii[["gamma", "v_measure", "ami", "ari"]].groupby(["gamma"]).mean().sort_index()
    dataset_labels = sorted(df["dataset_label"].unique().tolist())

    fig, axes = plt.subplots(
        1, 3, figsize=figure_size(columns=1, aspect=0.3), sharex=True, sharey=True, layout="constrained"
    )
    for ax, metric, ylabel in zip(axes, ["v_measure", "ami", "ari"], ["V-Measure", "AMI", "ARI"], strict=True):
        for dataset_label in dataset_labels:
            df_unique = df[df["dataset_label"] == dataset_label].sort_values("gamma")
            ax.plot(df_unique["gamma"], df_unique[metric], color="grey", alpha=0.5)
        ax.plot(df_mean.index, df_mean[metric], linestyle="--", color="blue", label="HCL")
        ax.plot(df_gvii_mean.index, df_gvii_mean[metric], linestyle=":", color="orange", label="Gaussian VII")
        ax.set_title(ylabel)
        ax.set_xlabel("$\\gamma$")
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="lower right", frameon=False)

    save_figure(fig, ROOT_DIR / "results" / "plots" / "gamma.pdf")


if __name__ == "__main__":
    main()
