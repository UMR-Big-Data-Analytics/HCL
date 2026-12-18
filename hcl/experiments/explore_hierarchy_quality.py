import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, auc, v_measure_score

from hcl.core import HclHAC
from hcl.definitions import ROOT_DIR
from hcl.entity import DatasetManager
from hcl.entity.dataset import DatasetFactory
from hcl.functions import normalize
from hcl.utils import gather, get_config, task
from hcl.utils.data import prepare_data

SPLITS = 25
# The cuts are N_K log-spaced values of k in [k*/MAX_FACTOR, k* MAX_FACTOR]; N_K is odd so that k* is one of them
MAX_FACTOR = 8.0
N_K = 25
HALF = (N_K - 1) // 2
# The AUC is computed for the ranges [k*/f, k* f] that are spanned by the first 2 * step + 1 cuts around k*
FACTORS = MAX_FACTOR ** (np.arange(HALF + 1) / HALF)

AUC_METRICS = {"ami": adjusted_mutual_info_score, "ari": adjusted_rand_score, "v": v_measure_score}

HCL_LINKAGES = {
    "HclHAC": ("hcl", 0.075),
    "SphericalWard": ("spherical_ward", 1000.0),
    "GaussianVII": ("gaussian_vii", 0.5),
}
EUCLIDEAN_LINKAGES = {
    "Ward": ("ward", "euclidean"),
    "SingleCosine": ("single", "cosine"),
    "AverageCosine": ("average", "cosine"),
    "CompleteCosine": ("complete", "cosine"),
}
LINKAGES = [*HCL_LINKAGES, *EUCLIDEAN_LINKAGES]


def k_grid(k_true: int, n: int) -> np.ndarray:
    # $k_i = k^* f^{(i - m) / m}$ for $i = 0, \dots, 2m$ with $m = (N_K - 1) / 2$ and $f$ = MAX_FACTOR,
    # i.e., N_K values equally spaced on a log scale in $[k^* / f, k^* f]$, which are rounded and clipped to [2, n - 1]
    return np.clip(np.round(np.geomspace(k_true / MAX_FACTOR, k_true * MAX_FACTOR, N_K)).astype(int), 2, n - 1)


def auc_log_k(ks, scores):
    log_k = np.log(ks)
    width = log_k[-1] - log_k[0]
    return float(auc(log_k, scores) / width) if width > 0 else float(scores[0])


def fit_tree(linkage_name: str, x: np.ndarray, k_true: int):
    if linkage_name in HCL_LINKAGES:
        linkage_fn, gamma = HCL_LINKAGES[linkage_name]
        model = HclHAC(n_clusters=k_true, gamma=gamma, linkage_fn=linkage_fn).fit(x)
        return model.linkage_matrix_, model.predict_cluster
    method, metric = EUCLIDEAN_LINKAGES[linkage_name]
    z = linkage(x, method=method, metric=metric)
    return z, lambda k: fcluster(z, t=k, criterion="maxclust")


@task
def run(x: np.ndarray, y: np.ndarray, linkage_name: str, dataset_name: str, split: int) -> list[dict[str, Any]]:
    k_true = int(np.unique(y).shape[0])
    x = normalize(x.astype(np.float64))
    z, predict = fit_tree(linkage_name, x, k_true)

    ks = k_grid(k_true, x.shape[0])
    scores = {name: {} for name in AUC_METRICS}
    for k in np.unique(ks):
        labels = predict(int(k))
        for name, metric in AUC_METRICS.items():
            scores[name][int(k)] = float(metric(y, labels))
    curves = {name: np.array([scores[name][int(k)] for k in ks]) for name in AUC_METRICS}

    inversion_share = float(np.sum(np.diff(z[:, 2]) < 0) / (z.shape[0] - 1))
    rows = []
    for step, factor in enumerate(FACTORS):
        around_k_true = slice(HALF - step, HALF + step + 1)
        rows.append(
            {
                "clusterer_name": linkage_name,
                "dataset_name": dataset_name,
                "split": split,
                "k_true": k_true,
                "inversion_share": inversion_share,
                "factor": factor,
                **{f"auc_{name}": auc_log_k(ks[around_k_true], curves[name][around_k_true]) for name in AUC_METRICS},
            }
        )
    return rows


def main() -> None:
    model = get_config()["main_model"]

    jobs = []
    manager = DatasetManager(model)
    for dataset_name in get_config()["datasets"]:
        dataset = manager.get(DatasetFactory.from_string(dataset_name))
        for split in range(SPLITS):
            x, y = prepare_data(dataset.embeddings, dataset.labels, n=1000, seed=split)
            for linkage_name in LINKAGES:
                jobs.append(run(x, y, linkage_name, dataset_name, split))

    df = pd.DataFrame([row for rows in gather(jobs, show_progress=True) for row in rows])
    df["model_name"] = model
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    suffix = "" if model == get_config()["main_model"] else "_" + model.split("/")[-1].lower()
    df.to_csv(ROOT_DIR / "results" / "data" / f"explore_hierarchy_quality{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
