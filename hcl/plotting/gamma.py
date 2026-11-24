import os

import pandas as pd
import scienceplots  # noqa
from matplotlib import pyplot as plt

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import dataset_display_name, figure_size, save_figure, setup_publication_style


def main():
    setup_publication_style()
    os.makedirs(ROOT_DIR / "results" / "plots", exist_ok=True)

    datasets = []
    for path in ["explore_gamma_holdout.csv", "explore_gamma.csv"]:
        frame = pd.read_csv(ROOT_DIR / "results" / "data" / path)
        if "gamma" not in frame:
            frame["gamma"] = frame["params"].apply(lambda p: eval(p)["gamma"])
        frame["dataset_label"] = frame["dataset_name"].map(dataset_display_name)
        frame = frame.groupby(["dataset_label", "gamma"], as_index=False)[["v_measure", "ami", "ari"]].mean()
        datasets.append(frame)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=figure_size(columns=1, aspect=0.65),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for row, (df, row_label) in enumerate(zip(datasets, ["Hold-out", "Evaluation"], strict=True)):
        df_mean = df.groupby("gamma")[["v_measure", "ami", "ari"]].mean()
        for col, (metric, ylabel) in enumerate(
            zip(["v_measure", "ami", "ari"], ["V-Measure", "AMI", "ARI"], strict=True)
        ):
            ax = axes[row, col]
            for dataset_label in sorted(df["dataset_label"].unique()):
                values = df[df["dataset_label"] == dataset_label].sort_values("gamma")
                ax.plot(values["gamma"], values[metric], color="grey", alpha=0.35)
            ax.plot(df_mean.index, df_mean[metric], linestyle="--", color="blue")
            ax.set_xlabel(r"$\gamma$")
            if row == 0:
                ax.set_title(ylabel)
            if col == 0:
                ax.set_ylabel(f"{row_label}\nScore")

    save_figure(fig, ROOT_DIR / "results" / "plots" / "gamma.pdf")


if __name__ == "__main__":
    main()
