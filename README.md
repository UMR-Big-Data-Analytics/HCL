# HCL

Hyperspherical
Concentration-Aware Linkage for Hierarchical Clustering for text embeddings derived from a von-Mises Fisher distribution.
## Installation

The project requires Python 3.14 or newer. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Usage

```python
import numpy as np

from hcl.core import HclHAC

# X is an array of shape (n_samples, n_features).
X = np.asarray(...)

clusterer = HclHAC(
    n_clusters=10,
    gamma=0.075,
)
labels = clusterer.fit_predict(X)
```

Input vectors are normalized by default. To vary `gamma` throughout the
hierarchy, pass `progressive=True` with a `(start, end)` tuple:

```python
clusterer = HclHAC(
    n_clusters=10,
    gamma=(0.01, 0.075),
    progressive=True,
)
```

## Experiments

Datasets and embedding models used by the experiments are configured in
`config.json`. Generate embeddings for all configured pairs:

```bash
uv run generate-embeddings
```

Or select one model and dataset:

```bash
uv run generate-embeddings \
  --model intfloat/multilingual-e5-large \
  --dataset mteb/arxiv-clustering-p2p
```

Then generate the best hyperparameters for HDBSCAN:

```bash
uv run find-hdbscan-parameters
```

Run all experiments (will take a long time) or plotting suites:

```bash
uv run run-all-experiments
uv run run-all-plots
```

Results are written under `results/`.

### Remaining experiments for the revision

Run on a machine with the embeddings of all configured models in `data/`. Results are written to `results/data/`.

```bash
# 1. Hold-out datasets for selecting gamma (multilingual-e5-large only, 5000 documents each)
for d in mteb/medrxiv-clustering-p2p PL-MTEB/8tags-clustering mteb/SwednClusteringP2P; do
  uv run generate-embeddings --model intfloat/multilingual-e5-large --dataset "$d"
done
uv run python -m hcl.experiments.explore_gamma_holdout     # -> explore_gamma_holdout.csv, prints selected gamma

# 2. Additional baselines (Spherical Ward, Gaussian VII) for all embedding models
uv run python -m hcl.experiments.explore_baselines         # -> explore_baselines.csv

# 3. Additional baselines in the dimensionality experiment (only the new methods)
uv run python -m hcl.experiments.explore_dimensions \
  --methods SphericalWard GaussianVII --output explore_dimensions_baselines.csv

# 4. Scalability (HCL generic/heap, Ward generic/NN-chain); run without other load on the machine
uv run python -m hcl.experiments.explore_scalability --dataset sklearn/20newsgroups

# Tables and figures
for m in dataset embedding_models dimensions baselines scalability gamma; do
  uv run python -m hcl.plotting.$m
done
```

If the selected gamma differs from the default of 0.075 in `hcl/experiments/methods.py`, update it there and rerun
the HCL parts of the experiments.
