"""Select gamma as the value with the highest mean AMI on the hold-out datasets."""

import argparse
import os
from typing import Any

import numpy as np
import pandas as pd

from hcl.core import HclHAC
from hcl.definitions import ROOT_DIR
from hcl.entity import DatasetManager
from hcl.entity.dataset import HOLDOUT_DATASETS, HOLDOUT_MODEL
from hcl.utils import evaluate
from hcl.utils.data import prepare_data
from hcl.utils.parallel import gather, task

GAMMAS = np.linspace(0.001, 1.0, 100).tolist()
SPLITS = 25
SELECTION_METRIC = "ami"


@task
def run(x: np.ndarray, y: np.ndarray, gamma: float, dataset_name: str, split: int, linkage_fn: str) -> dict[str, Any]:
    n_clusters = int(np.unique(y).shape[0])
    result = evaluate(HclHAC(n_clusters=n_clusters, gamma=gamma, linkage_fn=linkage_fn), dataset_name, x, y)
    return {**result.to_dict(), "gamma": gamma, "split": split}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--linkage", default="hcl", choices=["hcl", "gaussian_vii"])
    args = parser.parse_args()

    jobs = []
    for dataset in HOLDOUT_DATASETS:
        data = DatasetManager(HOLDOUT_MODEL).get(dataset)
        for split in range(SPLITS):
            x, y = prepare_data(data.embeddings, data.labels, n=1000, seed=split)
            for gamma in GAMMAS:
                jobs.append(run(x, y, gamma, dataset.value.technical_name, split, args.linkage))

    df = pd.DataFrame(gather(jobs, show_progress=True))
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    suffix = "" if args.linkage == "hcl" else f"_{args.linkage}"
    df.to_csv(ROOT_DIR / "results" / "data" / f"explore_gamma_holdout{suffix}.csv", index=False)

    best = df.groupby("gamma")[SELECTION_METRIC].mean().idxmax()
    print(f"Selected gamma: {best:.4f}")


if __name__ == "__main__":
    main()
