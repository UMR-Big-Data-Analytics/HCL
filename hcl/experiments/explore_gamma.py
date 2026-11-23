import argparse
import os
from typing import Any

import numpy as np
import pandas as pd

from hcl.core import HclHAC
from hcl.definitions import ROOT_DIR
from hcl.entity.dataset import DatasetFactory, DatasetManager
from hcl.utils import evaluate, gather, get_config, task
from hcl.utils.data import prepare_data


@task
def run(x: np.ndarray, y: np.ndarray, gamma: float, dataset_name: str, linkage_fn: str) -> dict[str, Any]:
    n_clusters = np.unique(y).shape[0]
    result = evaluate(HclHAC(n_clusters=n_clusters, gamma=gamma, linkage_fn=linkage_fn), dataset_name, x, y)
    return result.to_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--linkage", default="hcl", choices=["hcl", "gaussian_vii"])
    args = parser.parse_args()

    config = get_config()
    # gammas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    gammas = np.linspace(0.001, 1.0, 100).tolist()
    jobs = []
    for dataset_name in config["datasets"]:
        dataset = DatasetManager(config["main_model"]).get(DatasetFactory.from_string(dataset_name))
        x, y = prepare_data(dataset.embeddings, dataset.labels, n=1000)
        for gamma in gammas:
            jobs.append(run(x, y, gamma=gamma, dataset_name=dataset_name, linkage_fn=args.linkage))

    results = gather(jobs, show_progress=True)
    df = pd.DataFrame(results)
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    suffix = "" if args.linkage == "hcl" else f"_{args.linkage}"
    df.to_csv(ROOT_DIR / "results" / "data" / f"explore_gamma{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
