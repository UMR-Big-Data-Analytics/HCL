"""Label-informed upper bound from choosing one gamma per dataset and metric."""

import argparse
import os
from typing import Any

import numpy as np
import pandas as pd

from hcl.core import HclHAC
from hcl.definitions import ROOT_DIR
from hcl.entity import DatasetManager
from hcl.entity.dataset import DatasetFactory
from hcl.experiments.explore_gamma_holdout import GAMMAS, SPLITS
from hcl.utils import evaluate, gather, get_config, task
from hcl.utils.data import prepare_data


@task
def run(x: np.ndarray, y: np.ndarray, gamma: float, dataset_name: str, split: int) -> dict[str, Any]:
    model = HclHAC(n_clusters=int(np.unique(y).shape[0]), gamma=gamma)
    return {**evaluate(model, dataset_name, x, y).to_dict(), "gamma": gamma, "split": split}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=get_config()["main_model"])
    args = parser.parse_args()

    jobs = []
    manager = DatasetManager(args.model)
    for dataset_name in get_config()["datasets"]:
        dataset = manager.get(DatasetFactory.from_string(dataset_name))
        for split in range(SPLITS):
            x, y = prepare_data(dataset.embeddings, dataset.labels, n=1000, seed=split)
            for gamma in GAMMAS:
                jobs.append(run(x, y, gamma, dataset_name, split))

    df = pd.DataFrame(gather(jobs, show_progress=True))
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    df["model_name"] = args.model
    suffix = "" if args.model == get_config()["main_model"] else "_" + args.model.split("/")[-1].lower()
    df.to_csv(ROOT_DIR / "results" / "data" / f"explore_hcl_oracle_raw{suffix}.csv", index=False)

    metrics = ["v_measure_nearest", "ami_nearest", "ari_nearest"]
    means = df.groupby(["dataset_name", "gamma"])[metrics].mean()
    rows = []
    for dataset_name, frame in means.groupby(level=0):
        best = {metric: float(frame[metric].max()) for metric in metrics}
        gammas = {metric: float(frame[metric].idxmax()[1]) for metric in metrics}
        rows.append(
            {
                "clusterer_name": "HclOracle",
                "model_name": args.model,
                "dataset_name": dataset_name,
                **best,
                **{f"gamma_{m}": g for m, g in gammas.items()},
            }
        )
    pd.DataFrame(rows).to_csv(ROOT_DIR / "results" / "data" / f"explore_hcl_oracle{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
