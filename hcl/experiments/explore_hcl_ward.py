import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, skew, spearmanr

from hcl.core import HclHAC
from hcl.definitions import ROOT_DIR
from hcl.entity.dataset import DatasetFactory, DatasetManager
from hcl.functions import normalize
from hcl.utils import gather, get_config, task
from hcl.utils.data import prepare_data


@task
def run(
    n_clusters: int,
    gamma: float,
    x: np.ndarray,
    dataset_name: str,
    ward_cop,
    spherical_cop,
    ward_skew: float,
    split: int,
) -> dict[str, Any]:
    model = HclHAC(n_clusters=n_clusters, gamma=gamma).fit(x)
    z_hcl = model.linkage_matrix_
    hcl_labels = model.predict(x)

    hcl_cop = cophenet(z_hcl)
    pearson_corr = pearsonr(ward_cop, hcl_cop)[0]
    spearman_corr = spearmanr(ward_cop, hcl_cop)[0]
    pearson_corr_spherical = pearsonr(spherical_cop, hcl_cop)[0]
    spearman_corr_spherical = spearmanr(spherical_cop, hcl_cop)[0]

    hcl_cluster_sizes = np.unique_counts(hcl_labels).counts
    hcl_skew = skew(hcl_cluster_sizes)

    return {
        "gamma": gamma,
        "pearson_corr": pearson_corr,
        "spearman_corr": spearman_corr,
        "pearson_corr_spherical": pearson_corr_spherical,
        "spearman_corr_spherical": spearman_corr_spherical,
        "ward_cluster_skew": ward_skew,
        "hcl_cluster_skew": hcl_skew,
        "dataset_name": dataset_name,
        "split": split,
    }


def main():
    config = get_config()
    # Uniform on a log scale for the correlation; HCL converges to spherical Ward only for gamma well above 1
    log_gammas = np.logspace(-3, 3, 25).tolist()
    # Linear grid for the skewness of small gammas
    linear_gammas = [g for g in np.linspace(0.001, 1.0, 100).tolist() if g <= 0.1]
    gammas = sorted(set(log_gammas + linear_gammas))
    n_splits = 5
    results = []
    for dataset_name in config["datasets"]:
        jobs = []
        dataset = DatasetManager(config["main_model"]).get(DatasetFactory.from_string(dataset_name))
        for split in range(n_splits):
            x, y = prepare_data(dataset.embeddings, dataset.labels, n=1000, seed=split)
            n_clusters = np.unique(y).shape[0]

            # The embeddings are float16; normalize in float64 so that all linkages see exact unit vectors
            x_unit = normalize(x.astype(np.float64))
            z_ward = linkage(pdist(x_unit, metric="euclidean"), method="ward")
            z_spherical = HclHAC(n_clusters=n_clusters, gamma=0.0, linkage_fn="spherical_ward").fit(x).linkage_matrix_

            cop_ward = cophenet(z_ward)
            cop_spherical = cophenet(z_spherical)
            ward_labels = fcluster(z_ward, t=n_clusters, criterion="maxclust")
            ward_cluster_sizes = np.unique_counts(ward_labels).counts
            ward_cluster_skew = skew(ward_cluster_sizes)

            for gamma in gammas:
                jobs.append(
                    run(
                        n_clusters=n_clusters,
                        gamma=gamma,
                        x=x,
                        dataset_name=dataset_name,
                        ward_cop=cop_ward,
                        spherical_cop=cop_spherical,
                        ward_skew=ward_cluster_skew,
                        split=split,
                    )
                )

        # Gather per dataset, because joblib stores the data of all pending tasks in a temporary folder
        results.extend(gather(jobs, show_progress=True))

    df = pd.DataFrame(results)
    os.makedirs(ROOT_DIR / "results" / "data", exist_ok=True)
    df.to_csv(ROOT_DIR / "results" / "data" / "explore_hcl_ward.csv", index=False)


if __name__ == "__main__":
    main()
