import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import categorical_palette, figure_size, save_figure, setup_publication_style


def main():
    setup_publication_style()
    os.makedirs(ROOT_DIR / "results" / "plots", exist_ok=True)
    df = pd.read_csv(ROOT_DIR / "results" / "data" / "explore_scalability.csv")
    stats = (
        df[df["linkage"] != "HCL (priority queue)"]
        .groupby(["linkage", "n"])["runtime_s"]
        .agg(["mean", "std"])
        .reset_index()
    )
    palette = categorical_palette(sorted(stats["linkage"].unique()))

    fig, ax = plt.subplots(figsize=figure_size(columns=1, aspect=1.0, scale=0.5), layout="constrained")
    ax.set_box_aspect(0.7)
    for linkage, frame in stats.groupby("linkage"):
        slope = np.polyfit(np.log(frame["n"]), np.log(frame["mean"]), 1)[0]
        ax.errorbar(
            frame["n"],
            frame["mean"],
            yerr=frame["std"],
            marker="o",
            color=palette[linkage],
            label=f"{linkage}: {slope:.2f}",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$n$")
    ax.set_ylabel("Runtime [s]")
    ax.legend(title="Log-log slope", loc="lower right", frameon=False)
    save_figure(fig, ROOT_DIR / "results" / "plots" / "scalability.pdf")


if __name__ == "__main__":
    main()
