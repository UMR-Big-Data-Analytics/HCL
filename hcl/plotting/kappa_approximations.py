import pandas as pd

from hcl.definitions import ROOT_DIR

DATA_DIR = ROOT_DIR / "results" / "data"
TABLE_DIR = ROOT_DIR / "results" / "tables"

ROWS = {
    "HCL": r"large $\kappa$ (\linkageshort{}, $\gamma=0.075$)",
    "Ward": r"small $\kappa$ (Ward)",
    "Gaussian VII": r"uniform (Gaussian VII, $\gamma=0.075$)",
    "Banerjee (delta=0.01)": r"Banerjee, $\delta=0.01$",
    "Banerjee (delta=0.02)": r"Banerjee, $\delta=0.02$",
    "Banerjee (delta=0.075)": r"Banerjee, $\delta=0.075$",
}


def results_table() -> str:
    df = pd.read_csv(DATA_DIR / "explore_kappa_approximations.csv")
    per_dataset = df.groupby(["clusterer_name", "dataset_name"])[["v_measure", "ami", "ari"]].mean()
    means = per_dataset.groupby("clusterer_name").mean()
    rows = means.to_dict("index")
    ami = per_dataset["ami"].unstack("clusterer_name")
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Approximation & V & AMI & ARI & \makecell{\linkageshort{} $\geq$\\ (AMI)} \\",
        r"\midrule",
    ]
    for name, label in ROWS.items():
        v, a, r = (rows[name][metric] for metric in ["v_measure", "ami", "ari"])
        wins = "--" if name == "HCL" else f"{int((ami['HCL'] >= ami[name]).sum())}/{len(ami)}"
        lines.append(f"{label} & {v:.3f} & {a:.3f} & {r:.3f} & {wins} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "kappa_approximations.tex").write_text(results_table())


if __name__ == "__main__":
    main()
