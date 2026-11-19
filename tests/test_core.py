import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster
from sklearn.metrics import adjusted_rand_score

from hcl.core import HclHAC, hcl_hac


def _clustered_sphere(n: int, d: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, d))
    labels = rng.integers(0, k, size=n)
    spread = rng.uniform(0.2, 1.5, size=k)[labels][:, None]
    x = centers[labels] + spread * rng.normal(size=(n, d)) / np.sqrt(d) * 4
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _assert_same_linkage(heap: np.ndarray, dense: np.ndarray) -> None:
    np.testing.assert_array_equal(heap[:, [0, 1, 3]], dense[:, [0, 1, 3]])
    np.testing.assert_allclose(heap[:, 2], dense[:, 2], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("linkage_fn", ["hcl", "spherical_ward", "gaussian_vii"])
@pytest.mark.parametrize("gamma", [0.001, 0.01, 0.075, 1.0])
@pytest.mark.parametrize("seed", range(3))
def test_generic_identical_to_dense(linkage_fn: str, gamma: float, seed: int):
    x = _clustered_sphere(n=300, d=64, k=8, seed=seed)
    generic = hcl_hac(x, gamma, linkage_fn=linkage_fn, algorithm="generic")
    dense = hcl_hac(x, gamma, linkage_fn=linkage_fn, algorithm="dense")
    np.testing.assert_array_equal(generic, dense)


@pytest.mark.parametrize("gamma", [0.001, 0.075])
def test_generic_identical_to_dense_with_duplicates(gamma: float):
    x = _clustered_sphere(n=600, d=64, k=8, seed=3)
    x = np.vstack([x, x[np.random.default_rng(0).integers(0, 600, 150)]])
    np.testing.assert_array_equal(hcl_hac(x, gamma, algorithm="generic"), hcl_hac(x, gamma, algorithm="dense"))


@pytest.mark.parametrize("seed", range(2))
def test_generic_identical_to_dense_high_dimensional(seed: int):
    x = _clustered_sphere(n=1000, d=1024, k=20, seed=seed)
    np.testing.assert_array_equal(hcl_hac(x, 0.075, algorithm="generic"), hcl_hac(x, 0.075, algorithm="dense"))


@pytest.mark.parametrize("linkage_fn", ["hcl", "spherical_ward", "gaussian_vii"])
@pytest.mark.parametrize("gamma", [0.001, 0.01, 0.075, 1.0])
@pytest.mark.parametrize("seed", range(3))
def test_heap_matches_dense(linkage_fn: str, gamma: float, seed: int):
    x = _clustered_sphere(n=300, d=64, k=8, seed=seed)
    heap = hcl_hac(x, gamma, linkage_fn=linkage_fn, algorithm="heap")
    dense = hcl_hac(x, gamma, linkage_fn=linkage_fn, algorithm="dense")
    _assert_same_linkage(heap, dense)


@pytest.mark.parametrize("seed", range(2))
def test_heap_matches_dense_high_dimensional(seed: int):
    x = _clustered_sphere(n=1000, d=1024, k=20, seed=seed)
    heap = hcl_hac(x, 0.075, algorithm="heap")
    dense = hcl_hac(x, 0.075, algorithm="dense")
    _assert_same_linkage(heap, dense)


def test_heap_matches_dense_labels():
    x = _clustered_sphere(n=500, d=128, k=10, seed=7)
    for k in (2, 10, 50):
        dense = HclHAC(n_clusters=k, gamma=0.075, algorithm="dense").fit_predict(x)
        for algorithm in ("heap", "generic"):
            labels = HclHAC(n_clusters=k, gamma=0.075, algorithm=algorithm).fit_predict(x)
            np.testing.assert_array_equal(labels, dense)


def test_progressive_uses_dense():
    x = _clustered_sphere(n=200, d=32, k=5, seed=0)
    dense = hcl_hac(x, (0.01, 0.075), progressive=True, algorithm="dense")
    for algorithm in ("heap", "generic"):
        np.testing.assert_array_equal(hcl_hac(x, (0.01, 0.075), progressive=True, algorithm=algorithm), dense)


def test_merge_order_extraction_unchanged():
    x = _clustered_sphere(n=200, d=32, k=5, seed=1)
    z = hcl_hac(x, 0.075)
    order = z.copy()
    order[:, 2] = np.arange(order.shape[0])
    labels = fcluster(order, t=5, criterion="maxclust")
    assert np.unique(labels).size == 5


def test_python_ward_matches_scipy_ward():
    from scipy.cluster.hierarchy import linkage

    x = _clustered_sphere(n=300, d=64, k=8, seed=0)
    ours = hcl_hac(x, 0.0, linkage_fn="ward")
    reference = linkage(x, method="ward")
    np.testing.assert_array_equal(np.sort(ours[:, :2], axis=1), np.sort(reference[:, :2], axis=1))
    # scipy reports sqrt(2 * increase in sum of squares) as height
    np.testing.assert_allclose(np.sqrt(2 * (ours[:, 2])), reference[:, 2], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("seed", range(3))
def test_ward_nn_chain_matches_scipy_and_generic(seed: int):
    from scipy.cluster.hierarchy import linkage

    x = _clustered_sphere(n=400, d=64, k=8, seed=seed)
    chain = hcl_hac(x, 0.0, linkage_fn="ward", algorithm="nn_chain")
    generic = hcl_hac(x, 0.0, linkage_fn="ward", algorithm="generic")
    reference = linkage(x, method="ward")
    np.testing.assert_array_equal(chain[:, [0, 1, 3]], generic[:, [0, 1, 3]])
    np.testing.assert_allclose(chain[:, 2], generic[:, 2], rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(np.sort(chain[:, :2], axis=1), np.sort(reference[:, :2], axis=1))
    for k in (2, 8, 40):
        np.testing.assert_array_equal(
            fcluster(chain, t=k, criterion="maxclust"), fcluster(reference, t=k, criterion="maxclust")
        )


def test_nn_chain_rejects_hcl():
    with pytest.raises(ValueError):
        hcl_hac(_clustered_sphere(n=20, d=8, k=2, seed=0), 0.075, algorithm="nn_chain")


def test_banerjee_linkage_runs():
    x = _clustered_sphere(n=200, d=64, k=5, seed=0)
    z = hcl_hac(x, 0.02, linkage_fn="banerjee")
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(z, hcl_hac(x, 0.02, linkage_fn="banerjee", algorithm="dense"))


def test_uniform_linkage_close_to_gaussian_vii():
    x = _clustered_sphere(n=300, d=512, k=6, seed=1)
    uniform = hcl_hac(x, 0.075, linkage_fn="uniform")
    np.testing.assert_array_equal(uniform, hcl_hac(x, 0.075, linkage_fn="uniform", algorithm="dense"))
    labels = fcluster(uniform, t=6, criterion="maxclust")
    reference = fcluster(hcl_hac(x, 0.075, linkage_fn="gaussian_vii"), t=6, criterion="maxclust")
    # for large d, the lower-order term is negligible and both criteria produce practically the same tree
    assert adjusted_rand_score(labels, reference) > 0.95
