"""Overview table and critical-difference diagrams per embedding model for V-Measure, AMI, and ARI."""

import numpy as np
import pandas as pd
from critdd import Diagrams

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import CLUSTERER_LABELS, MODEL_LABELS, clusterer_label_order
from hcl.plotting.embedding_models import _save_critdd_diagram
from hcl.plotting.latex_table import TOP3_STYLES

DATA_DIR = ROOT_DIR / "results" / "data"
TABLE_DIR = ROOT_DIR / "results" / "tables"

METRICS = {"v_measure_effective": "V-Measure", "ami": "AMI", "ari": "ARI"}
CD_METHODS = ["HCL", "Ward", "Spherical Ward", "Gaussian VII", "Uniform vMF", "Spherical KM"]


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "explore_embedding_models.csv")
    df["clusterer_name"] = df["clusterer_name"].replace({"VmfHAC": "HclHAC"})
    df["v_measure_effective"] = df["v_measure"] * (1 - df["noise_fraction"])
    # Noise points of HDBSCAN+ are assigned to the nearest cluster; equal to ami/ari for all other methods
    df["ami"] = df["ami_nearest"]
    df["ari"] = df["ari_nearest"]
    df["method"] = df["clusterer_name"].map(CLUSTERER_LABELS)
    df["model"] = df["model_name"].map(MODEL_LABELS)
    return df


def overview_table(df: pd.DataFrame) -> str:
    means = df.groupby(["model", "method"])[list(METRICS)].mean()
    models = [m for m in MODEL_LABELS.values() if m in means.index.get_level_values(0)]
    methods = clusterer_label_order(set(df["method"].dropna()))
    lines = [
        r"\begin{tabular}{l" + "|".join(["ccc"] * len(models)) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{m}}}" for m in models) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(models))),
        "Method & " + " & ".join(["V & AMI & ARI"] * len(models)) + r" \\",
        r"\midrule",
    ]
    top3 = {(m, k): means.loc[m][k].round(3).drop_duplicates().nlargest(3).tolist() for m in models for k in METRICS}
    for method in methods:
        cells = []
        for model in models:
            for metric in METRICS:
                value = float(np.asarray(means.loc[(model, method), metric]))
                cell = f"{value:.3f}"
                ranks = [i for i, v in enumerate(top3[(model, metric)]) if np.isclose(round(value, 3), v)]
                cells.append(TOP3_STYLES[ranks[0]].format(cell) if ranks else cell)
        lines.append(f"{method} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def cd_diagram(df: pd.DataFrame) -> None:
    """One row per embedding model and metric; the blocks are the datasets (scores averaged over the splits)."""
    methods = [m for m in CD_METHODS if m in set(df["method"].dropna())]
    per_dataset = df[df["method"].isin(methods)].groupby(["model", "dataset_name", "method"])[list(METRICS)].mean()
    scores, names = [], []
    for model in [m for m in MODEL_LABELS.values() if m in per_dataset.index.get_level_values(0)]:
        for metric, metric_label in METRICS.items():
            pivot = per_dataset.loc[model][metric].unstack("method").reindex(columns=methods).dropna()
            scores.append(pivot.to_numpy())
            names.append(f"{model} ({metric_label})")
    diagram = Diagrams(scores, diagram_names=names, treatment_names=methods, maximize_outcome=True)
    _save_critdd_diagram(diagram, "baselines_cd_2d.pdf", methods)


def main():
    df = load()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "baselines_overview.tex").write_text(overview_table(df))
    cd_diagram(df)


if __name__ == "__main__":
    main()
