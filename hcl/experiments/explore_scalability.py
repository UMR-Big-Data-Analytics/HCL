import os
import time

import numpy as np
import pandas as pd

from hcl.core import hcl_hac
from hcl.definitions import ROOT_DIR
from hcl.entity import DatasetManager
from hcl.entity.dataset import DatasetFactory
from hcl.functions import normalize
from hcl.utils import get_config
from hcl.utils.data import random_subset


def main():
    sizes = [1000, 2000, 4000, 8000, 16000]
    repeats = 3
    linkages = {
        "HCL (generic)": ("hcl", 0.075, "generic"),
        "HCL (priority queue)": ("hcl", 0.075, "heap"),
        "Ward (generic)": ("ward", 0.0, "generic"),
        "Ward (NN-chain)": ("ward", 0.0, "nn_chain"),
    }
    max_n = {"HCL (priority queue)": 8000}
    dataset_name = "sklearn/20newsgroups"
    model = get_config()["main_model"]
    rows = []
    dataset = DatasetManager(model).get(DatasetFactory.from_string(dataset_name))
    for n in sizes:
        for repeat in range(repeats):
            x, _ = random_subset(dataset.embeddings, dataset.labels, n=n, seed=repeat)
            x = normalize(np.asarray(x, dtype=np.float64))
            for name, (linkage_fn, gamma, algorithm) in linkages.items():
                if n > max_n.get(name, n):
                    continue
                start = time.perf_counter()
                hcl_hac(x, gamma, should_normalize=False, linkage_fn=linkage_fn, algorithm=algorithm)
                runtime = time.perf_counter() - start
                rows.append({"linkage": name, "n": n, "repeat": repeat, "runtime_s": runtime, "dataset": dataset_name})
                print(f"{name:16s} n={n:6d} repeat={repeat} {dataset_name:35s} {runtime:8.2f}s", flush=True)

    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT_DIR / "results" / "data" / "explore_scalability.csv", index=False)


if __name__ == "__main__":
    main()
