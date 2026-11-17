"""Select gamma on hold-out datasets that are not part of the evaluation.

Runs the gamma sweep of explore_gamma.py on the hold-out datasets (multilingual-e5-large, 25 random splits of 1000
documents each) and reports the gamma with the highest mean AMI.
"""

import os
from typing import Any

import numpy as np
import pandas as pd

from hcl.core import HclHAC
from hcl.definitions import ROOT_DIR
from hcl.entity import DatasetManager
from hcl.entity.dataset import HOLDOUT_DATASETS
from hcl.utils import evaluate
from hcl.utils.data import prepare_data
from hcl.utils.parallel import gather, task

MODEL = "intfloat/multilingual-e5-large"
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
        data = DatasetManager(MODEL).get(dataset)
        for split in range(SPLITS):
            x, y = prepare_data(data.embeddings, data.labels, n=1000, seed=split)
            for gamma in GAMMAS:
                jobs.append(run(x, y, gamma, dataset.value.technical_name, split))

    df = pd.DataFrame(gather(jobs, show_progress=True))
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    df.to_csv(ROOT_DIR / "results" / "data" / "explore_gamma_holdout.csv", index=False)

    curve = df.groupby("gamma")[["v_measure", "ami", "ari"]].mean()
    best = curve[SELECTION_METRIC].idxmax()
    print(curve.loc[[g for g in curve.index if g <= 0.25]].round(4).to_string())
    print(f"Selected gamma (max mean {SELECTION_METRIC}): {best:.4f}")


if __name__ == "__main__":
    main()
