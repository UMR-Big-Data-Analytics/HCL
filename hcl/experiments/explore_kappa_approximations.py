"""Compare approximations of the vMF normalization constant as linkage criteria.

- large kappa (DLMF 10.40.1): HCL
- small kappa (DLMF 10.41.1 including the first correction term): equivalent to Euclidean Ward on unit vectors
- uniform expansion (DLMF 10.41.3) with the profile likelihood; equivalent to Gaussian VII up to a lower-order term,
  which is also evaluated separately
- kappa estimate of Banerjee et al. (2005) with the uniform expansion of the Bessel function (DLMF 10.41.3);
  the mean resultant length is capped at 1 - delta because kappa is infinite for singletons

Also writes the accuracy of the kappa estimates compared to the exact maximum likelihood estimate.
"""

import os
from typing import Any

import mpmath
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from hcl.core import HclHAC
from hcl.definitions import ROOT_DIR
from hcl.entity import DatasetManager
from hcl.entity.dataset import DatasetFactory
from hcl.utils import evaluate
from hcl.utils.config import get_config
from hcl.utils.data import random_subset
from hcl.utils.parallel import gather, task

SPLITS = 25
VARIANTS = [
    ("HCL", "hcl", 0.075),
    ("Ward", "ward", 0.0),
    ("Uniform vMF", "uniform", 0.075),
    ("Gaussian VII", "gaussian_vii", 0.075),
    ("Banerjee (delta=0.01)", "banerjee", 0.01),
    ("Banerjee (delta=0.02)", "banerjee", 0.02),
    ("Banerjee (delta=0.075)", "banerjee", 0.075),
]
R_BARS = [0.3, 0.6, 0.8, 0.9, 0.95]


@task
def run(name: str, linkage_fn: str, gamma: float, model_name: str, dataset_name: str, split: int) -> dict[str, Any]:
    data = DatasetManager(model_name).get(DatasetFactory.from_string(dataset_name), skip_cache=True)
    x, y = random_subset(data.embeddings, data.labels, n=min(1000, data.labels.shape[0]), seed=split)
    model = HclHAC(n_clusters=int(np.unique(y).shape[0]), gamma=gamma, linkage_fn=linkage_fn)
    result = evaluate(model, dataset_name, np.asarray(x, dtype=np.float64), y, name)
    return {**result.to_dict(), "model_name": model_name, "split": split}


def exact_kappa(r_bar: float, d: int) -> float:
    nu = d / 2 - 1

    def mean_resultant_length(kappa: float) -> float:
        return float(mpmath.besseli(nu + 1, kappa, maxterms=10**6) / mpmath.besseli(nu, kappa, maxterms=10**6))

    return brentq(lambda kappa: mean_resultant_length(kappa) - r_bar, 1.0, 3e4)


def kappa_accuracy(d: int) -> pd.DataFrame:
    rows = []
    for r_bar in R_BARS:
        rows.append(
            {
                "r_bar": r_bar,
                "exact": exact_kappa(r_bar, d),
                "banerjee": r_bar * (d - r_bar**2) / (1 - r_bar**2),
                "uniform": r_bar * (d - 2) / (1 - r_bar**2),
                "hcl": (d - 1) / (2 * (1 - r_bar)),
                "small_kappa": d * r_bar,
            }
        )
    return pd.DataFrame(rows)


def main():
    config = get_config()
    jobs = [
        run(name, linkage_fn, gamma, model_name, dataset_name, split)
        for model_name in config["models"]
        for dataset_name in config["datasets"]
        for split in range(SPLITS)
        for name, linkage_fn, gamma in VARIANTS
    ]
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    pd.DataFrame(gather(jobs, show_progress=True)).to_csv(
        ROOT_DIR / "results" / "data" / "explore_kappa_approximations.csv", index=False
    )
    kappa_accuracy(1024).to_csv(ROOT_DIR / "results" / "data" / "kappa_accuracy.csv", index=False)


if __name__ == "__main__":
    main()
