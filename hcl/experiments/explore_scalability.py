"""Runtime of HCL and Ward linkage for growing n.

All linkages run in the same pure Python/NumPy framework, so the comparison is not skewed by optimized C backends
such as scipy's or fastcluster's Ward. Ward is run both with the generic algorithm used for HCL (isolates the cost
of the linkage criterion) and with the Nearest-Neighbor-Chain algorithm (its best algorithm, requires reducibility).

By default, the data are synthetic clustered unit vectors (d=1024). With --dataset, n points are subsampled from
the multi-e5-large embeddings of that dataset instead (requires the embeddings in data/).
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from hcl.core import hcl_hac
from hcl.definitions import ROOT_DIR
from hcl.functions import normalize

SIZES = [1000, 2000, 4000, 8000, 16000]
REPEATS = 3
# The priority queue holds O(n^2) Python objects (~5 GB for n=8000); larger n is skipped
MAX_N = {"HCL (heap)": 8000}
# name: (linkage_fn, gamma, algorithm)
LINKAGES = {
    "HCL": ("hcl", 0.075, "generic"),
    "HCL (heap)": ("hcl", 0.075, "heap"),
    "Ward (generic)": ("ward", 0.0, "generic"),
    "Ward (NN-chain)": ("ward", 0.0, "nn_chain"),
}


def synthetic(n: int, d: int = 1024, k: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, d))
    labels = rng.integers(0, k, size=n)
    spread = rng.uniform(0.2, 1.5, size=k)[labels][:, None]
    x = centers[labels] + spread * rng.normal(size=(n, d)) / np.sqrt(d) * 4
    return normalize(x)


def from_dataset(dataset_name: str, n: int, seed: int) -> np.ndarray:
    from hcl.entity import DatasetManager
    from hcl.entity.dataset import DatasetFactory
    from hcl.utils.data import random_subset

    dataset = DatasetManager("intfloat/multilingual-e5-large").get(DatasetFactory.from_string(dataset_name))
    x, _ = random_subset(dataset.embeddings, dataset.labels, n=n, seed=seed)
    return normalize(np.asarray(x, dtype=np.float64))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=None, help="Hugging Face id of a dataset with >= max(SIZES) documents")
    args = parser.parse_args()

    rows = []
    for n in SIZES:
        for repeat in range(REPEATS):
            x = synthetic(n, seed=repeat) if args.dataset is None else from_dataset(args.dataset, n, seed=repeat)
            for name, (linkage_fn, gamma, algorithm) in LINKAGES.items():
                if n > MAX_N.get(name, n):
                    continue
                start = time.perf_counter()
                hcl_hac(x, gamma, should_normalize=False, linkage_fn=linkage_fn, algorithm=algorithm)
                runtime = time.perf_counter() - start
                rows.append(
                    {
                        "linkage": name,
                        "n": n,
                        "repeat": repeat,
                        "runtime_s": runtime,
                        "source": args.dataset or "synthetic",
                    }
                )
                print(f"{name:16s} n={n:6d} repeat={repeat} {runtime:8.2f}s", flush=True)

    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT_DIR / "results" / "data" / "explore_scalability.csv", index=False)


if __name__ == "__main__":
    main()
