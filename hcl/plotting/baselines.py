"""Overview table, critical-difference diagrams, and pairwise tests of HCL per embedding model."""

import numpy as np
import pandas as pd
from critdd import Diagrams
from scipy.stats import wilcoxon

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import CLUSTERER_LABELS, MODEL_LABELS, clusterer_label_order
from hcl.plotting.embedding_models import _save_critdd_diagram
from hcl.plotting.latex_table import TOP3_STYLES

DATA_DIR = ROOT_DIR / "results" / "data"
TABLE_DIR = ROOT_DIR / "results" / "tables"

METRICS = {"v_measure_nearest": "V-Measure", "ami": "AMI", "ari": "ARI"}
ORACLE_LABEL = "HCL (oracle)"
CD_METHODS = ["HCL", "Ward", "Spherical Ward", "Gaussian VII", "Spherical KM"]


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "explore_embedding_models.csv")
    df["clusterer_name"] = df["clusterer_name"].replace({"VmfHAC": "HclHAC"})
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
    oracle = load_oracle()
    if not oracle.empty:
        cells = []
        for model in models:
            for metric in METRICS:
                value = oracle.get((model, metric))
                cells.append("--" if value is None else rf"\textcolor{{gray}}{{{value:.3f}}}")
        lines += [r"\midrule", rf"\textcolor{{gray}}{{{ORACLE_LABEL}}} & " + " & ".join(cells) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def load_oracle() -> pd.Series:
    """Mean oracle score per (model, metric) over the datasets; the oracle is label-informed and never ranked."""
    frames = [pd.read_csv(path) for path in sorted(DATA_DIR.glob("explore_hcl_oracle*.csv")) if "_raw" not in path.name]
    if not frames:
        return pd.Series(dtype=float)
    oracle = pd.concat(frames).rename(columns={"ami_nearest": "ami", "ari_nearest": "ari"})
    oracle["model"] = oracle["model_name"].map(MODEL_LABELS)
    return oracle.melt(id_vars="model", value_vars=list(METRICS)).groupby(["model", "variable"])["value"].mean()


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


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def pairwise_table(df: pd.DataFrame, alpha: float = 0.05) -> str:
    """HCL vs. each competitor; Holm corrects separately for the four comparisons per model and metric."""
    competitors = [m for m in CD_METHODS if m != "HCL"]
    per_dataset = df.groupby(["model", "dataset_name", "method"])[list(METRICS)].mean()
    models = [m for m in MODEL_LABELS.values() if m in per_dataset.index.get_level_values(0)]
    rows = []
    for model in models:
        for competitor in competitors:
            for metric in METRICS:
                scores = per_dataset.loc[model][metric].unstack("method")
                diff = (scores["HCL"] - scores[competitor]).round(3)
                p = wilcoxon(diff, zero_method="pratt").pvalue
                rows.append(
                    (model, competitor, metric, diff.mean(), (diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum(), p)
                )
    table = pd.DataFrame(rows, columns=["model", "competitor", "metric", "delta", "win", "tie", "loss", "p"])
    table["significant"] = table.groupby(["model", "metric"])["p"].transform(lambda p: holm(p.to_numpy()) < alpha)

    lines = [
        r"\begin{tabular}{ll" + "c" * len(METRICS) + "}",
        r"\toprule",
        "Model & Competitor & " + " & ".join(METRICS.values()) + r" \\",
        r"\midrule",
    ]
    for i, model in enumerate(models):
        if i > 0:
            lines.append(r"\midrule")
        for j, competitor in enumerate(competitors):
            cells = []
            for metric in METRICS:
                row = table[
                    (table["model"] == model) & (table["competitor"] == competitor) & (table["metric"] == metric)
                ].iloc[0]
                delta = f"{row.delta:+.3f}"
                if row.significant:
                    delta = rf"\textbf{{{delta}}}"
                cells.append(f"{delta} ({row.win}/{row.tie}/{row.loss})")
            lines.append(f"{model if j == 0 else ''} & {competitor} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    df = load()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "baselines_overview.tex").write_text(overview_table(df))
    (TABLE_DIR / "baselines_pairwise.tex").write_text(pairwise_table(df))
    cd_diagram(df)


if __name__ == "__main__":
    main()
