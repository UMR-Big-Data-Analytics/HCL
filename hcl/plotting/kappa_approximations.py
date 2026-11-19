import pandas as pd

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import MODEL_LABELS

DATA_DIR = ROOT_DIR / "results" / "data"
TABLE_DIR = ROOT_DIR / "results" / "tables"

ROWS = {
    "HCL": r"large $\kappa$ (\linkageshort{})",
    "Ward": r"small $\kappa$ (Ward)",
    "Uniform vMF": r"uniform (vMF)",
    "Gaussian VII": r"uniform (Gaussian VII)",
    "Banerjee (delta=0.01)": r"Banerjee, $\delta=0.01$",
    "Banerjee (delta=0.02)": r"Banerjee, $\delta=0.02$",
    "Banerjee (delta=0.075)": r"Banerjee, $\delta=0.075$",
}
METRICS = ["v_measure", "ami", "ari"]


def results_table() -> str:
    df = pd.read_csv(DATA_DIR / "explore_kappa_approximations.csv")
    models = [model for model in MODEL_LABELS if model in set(df["model_name"])]
    per_dataset = df.groupby(["model_name", "clusterer_name", "dataset_name"])[METRICS].mean()
    lines = [
        r"\begin{tabular}{l" + "|".join(["cccc"] * len(models)) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{MODEL_LABELS[m]}}}" for m in models) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(models))),
        "Approximation & " + " & ".join([r"V & AMI & ARI & \linkageshort{} $\geq$"] * len(models)) + r" \\",
        r"\midrule",
    ]
    for name, label in ROWS.items():
        cells = []
        for model in models:
            scores = per_dataset.loc[model]
            means = scores.loc[name].mean()
            cells += [f"{means[metric]:.3f}" for metric in METRICS]
            ami = scores["ami"].unstack("clusterer_name")
            cells.append("--" if name == "HCL" else f"{int((ami['HCL'] >= ami[name]).sum())}/{len(ami)}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "kappa_approximations.tex").write_text(results_table())


if __name__ == "__main__":
    main()
