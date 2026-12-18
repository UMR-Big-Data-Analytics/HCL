import numpy as np
import pandas as pd
import scienceplots  # noqa
from matplotlib import pyplot as plt

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import categorical_palette, figure_size, save_figure, setup_publication_style
from hcl.plotting.latex_table import TOP3_STYLES

plt.style.use("science")

DATA_DIR = ROOT_DIR / "results" / "data"
TABLE_DIR = ROOT_DIR / "results" / "tables"
PLOT_DIR = ROOT_DIR / "results" / "plots"

AUC_METRICS = {"auc_ami": "AUC-AMI", "auc_ari": "AUC-ARI", "auc_v": "AUC-V-Measure"}
METHOD_LABELS = {
    "HclHAC": "HCL",
    "Ward": "Ward",
    "SphericalWard": "Spherical Ward",
    "GaussianVII": "Gaussian VII",
    "SingleCosine": "Single",
    "AverageCosine": "Average",
    "CompleteCosine": "Complete",
}
PLOT_METHODS = ["HCL", "Gaussian VII", "Ward", "Spherical Ward"]
# The table reports the AUC over k in [k*/4, 4k*]
TABLE_FACTOR = 4.0


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "explore_hierarchy_quality.csv")
    df["method"] = df["clusterer_name"].map(METHOD_LABELS)
    return df


def hierarchy_table(df: pd.DataFrame) -> str:
    methods = list(METHOD_LABELS.values())
    at_factor = df[np.isclose(df["factor"], TABLE_FACTOR)].groupby("method")
    means = at_factor[[*AUC_METRICS]].mean().loc[methods]
    means.columns = [*AUC_METRICS.values()]
    top3 = {col: means[col].round(3).drop_duplicates().nlargest(3).tolist() for col in means}

    lines = [
        r"\begin{tabular}{l" + "c" * len(means.columns) + "}",
        r"\toprule",
        "Method & " + " & ".join(means.columns) + r" \\",
        r"\midrule",
    ]
    for method in methods:
        cells = []
        for col in means:
            value = round(float(means.loc[method, col]), 3)  # ty: ignore[invalid-argument-type]
            ranks = [i for i, v in enumerate(top3[col]) if np.isclose(value, v)]
            cell = f"{value:.3f}"
            cells.append(TOP3_STYLES[ranks[0]].format(cell) if ranks else cell)
        lines.append(f"{method} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def width_plot(df: pd.DataFrame) -> None:
    setup_publication_style()
    palette = categorical_palette(PLOT_METHODS)
    markers = dict(zip(PLOT_METHODS, ["o", "D", "s", "^"], strict=True))
    means = df.groupby(["method", "factor"])[list(AUC_METRICS)].mean()

    fig, axes = plt.subplots(1, len(AUC_METRICS), figsize=figure_size(columns=1, aspect=0.3), layout="constrained")
    for ax, (metric, label) in zip(axes, AUC_METRICS.items(), strict=True):
        for method in PLOT_METHODS:
            ax.plot(
                means.loc[method].index,
                means.loc[method, metric],
                color=palette[method],
                marker=markers[method],
                label=method,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlim(1, df["factor"].max())
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(["1", "2", "4", "8"])
        # ax.minorticks_off()
        ax.set_xlabel("$f$")
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(PLOT_METHODS))
    save_figure(fig, PLOT_DIR / "hierarchy_auc_width.pdf")


def main():
    df = load()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "hierarchy_quality.tex").write_text(hierarchy_table(df))
    width_plot(df)


if __name__ == "__main__":
    main()
