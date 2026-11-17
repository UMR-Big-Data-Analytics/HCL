"""Select gamma as the value with the highest mean AMI on the hold-out datasets."""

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
def run(x: np.ndarray, y: np.ndarray, gamma: float, dataset_name: str, split: int) -> dict[str, Any]:
    n_clusters = int(np.unique(y).shape[0])
    result = evaluate(HclHAC(n_clusters=n_clusters, gamma=gamma, should_normalize=False), dataset_name, x, y)
    return {**result.to_dict(), "gamma": gamma, "split": split}


def main():
    jobs = []
    for dataset in HOLDOUT_DATASETS:
        data = DatasetManager(HOLDOUT_MODEL).get(dataset)
        for split in range(SPLITS):
            x, y = prepare_data(data.embeddings, data.labels, n=1000, seed=split)
            for gamma in GAMMAS:
                jobs.append(run(x, y, gamma, dataset.value.technical_name, split))

    df = pd.DataFrame(gather(jobs, show_progress=True))
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    df.to_csv(ROOT_DIR / "results" / "data" / "explore_gamma_holdout.csv", index=False)

    best = df.groupby("gamma")[SELECTION_METRIC].mean().idxmax()
    print(f"Selected gamma: {best:.4f}")


if __name__ == "__main__":
    main()
