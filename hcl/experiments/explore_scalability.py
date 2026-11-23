"""Runtime of HCL and Ward for growing n.

All variants run in the same Python/NumPy implementation, so optimized C implementations of Ward (SciPy,
fastcluster) do not skew the comparison. HCL is run with the generic algorithm of Muellner (2011) and with a
priority queue over all pairs, spherical Ward with the same generic algorithm, and Euclidean Ward with the
Nearest-Neighbor-Chain algorithm, its best available algorithm, which requires a reducible linkage.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from hcl.core import hcl_hac
from hcl.definitions import ROOT_DIR
from hcl.entity import DatasetManager
from hcl.entity.dataset import DatasetFactory
from hcl.functions import normalize
from hcl.utils.data import random_subset

MODEL = "intfloat/multilingual-e5-large"
SIZES = [1000, 2000, 4000, 8000, 16000]
REPEATS = 3
LINKAGES = {
    "HCL (generic)": ("hcl", 0.075, "generic"),
    "HCL (priority queue)": ("hcl", 0.075, "heap"),
    "Spherical Ward (generic)": ("spherical_ward", 0.0, "generic"),
    "Ward (NN-chain)": ("ward", 0.0, "nn_chain"),
}
# The priority queue stores O(n^2) Python tuples (about 5 GB for n=8000)
MAX_N = {"HCL (priority queue)": 8000}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="sklearn/20newsgroups", help="needs at least max(SIZES) documents")
    args = parser.parse_args()

    dataset = DatasetManager(MODEL).get(DatasetFactory.from_string(args.dataset))
    rows = []
    for n in SIZES:
        for repeat in range(REPEATS):
            x, _ = random_subset(dataset.embeddings, dataset.labels, n=n, seed=repeat)
            x = normalize(np.asarray(x, dtype=np.float64))
            for name, (linkage_fn, gamma, algorithm) in LINKAGES.items():
                if n > MAX_N.get(name, n):
                    continue
                start = time.perf_counter()
                hcl_hac(x, gamma, should_normalize=False, linkage_fn=linkage_fn, algorithm=algorithm)
                runtime = time.perf_counter() - start
                rows.append({"linkage": name, "n": n, "repeat": repeat, "runtime_s": runtime, "dataset": args.dataset})
                print(f"{name:16s} n={n:6d} repeat={repeat} {runtime:8.2f}s", flush=True)

    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT_DIR / "results" / "data" / "explore_scalability.csv", index=False)


if __name__ == "__main__":
    main()
