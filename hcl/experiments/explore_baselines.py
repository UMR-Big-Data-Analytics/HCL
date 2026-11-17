"""Additional baselines requested in the review.

- SphericalWard: Ward criterion around the projected centroid (limit of HCL for gamma -> infinity).
- GaussianVII: model-based HAC with spherical Gaussians and cluster-specific variance (Banfield & Raftery, 1993),
  using the same variance floor gamma as HCL.

Splits and subsampling are identical to explore_embedding_models.py, so the results can be joined with it.
"""

import os
from typing import Any

import numpy as np
import pandas as pd

from hcl.core import HclHAC
from hcl.definitions import ROOT_DIR
from hcl.entity import DatasetManager
from hcl.entity.dataset import DatasetFactory
from hcl.utils import evaluate
from hcl.utils.config import get_config
from hcl.utils.data import random_subset
from hcl.utils.parallel import gather, task

DEFAULT_GAMMA = 0.075


@task
def run(
    method_name: str, gamma: float, linkage_fn: str, dataset_name: str, model_name: str, split: int
) -> dict[str, Any]:
    dataset = DatasetManager(model_name).get(DatasetFactory.from_string(dataset_name), skip_cache=True)
    x, y = dataset.embeddings, dataset.labels
    x, y = random_subset(x, y, n=min(1000, x.shape[0]), seed=split)
    x, y = x.copy(), y.copy()
    n_clusters = int(np.unique(y).shape[0])
    clusterer = HclHAC(n_clusters=n_clusters, gamma=gamma, linkage_fn=linkage_fn)
    result = evaluate(clusterer, dataset_name, x, y, method_name)
    return {**result.to_dict(), "model_name": model_name, "split": split}


def main():
    config = get_config()
    splits = 25

    jobs = []
    for dataset_name in config["datasets"]:
        methods = [
            ("SphericalWard", DEFAULT_GAMMA, "spherical_ward"),
            ("GaussianVII", DEFAULT_GAMMA, "gaussian_vii"),
        ]
        for model_name in config["models"]:
            for split in range(splits):
                for method_name, gamma, linkage_fn in methods:
                    jobs.append(run(method_name, gamma, linkage_fn, dataset_name, model_name, split))

    results = gather(jobs, show_progress=True)
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    pd.DataFrame(results).to_csv(ROOT_DIR / "results" / "data" / "explore_baselines.csv", index=False)


if __name__ == "__main__":
    main()
