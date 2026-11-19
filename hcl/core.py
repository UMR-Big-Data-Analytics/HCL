import heapq
from functools import partial

import numpy as np
from scipy.cluster.hierarchy import fcluster
from sklearn.base import BaseEstimator, ClusterMixin

from hcl.functions import normalize


class HclHAC(BaseEstimator, ClusterMixin):
    def __init__(
        self,
        n_clusters: int,
        gamma: float | tuple[float, float],
        progressive: bool = False,
        should_normalize=True,
        linkage_fn: str = "hcl",
        algorithm: str = "generic",
    ):
        self.labels_ = None
        self.linkage_matrix_ = None
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.progressive = progressive
        if self.progressive and not isinstance(self.gamma, tuple):
            raise ValueError("When progressive is True, gamma must be a tuple of (start, end) values.")
        self.should_normalize = should_normalize
        if linkage_fn not in SCORE_FUNCTIONS:
            raise ValueError(f"Unknown linkage_fn {linkage_fn!r}, expected one of {list(SCORE_FUNCTIONS)}.")
        self.linkage_fn = linkage_fn
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algorithm!r}, expected one of {ALGORITHMS}.")
        self.algorithm = algorithm

    def fit(self, X: np.ndarray, y=None):
        if y is not None:
            raise ValueError("HlcHAC is an unsupervised clustering algorithm and does not support fitting with labels.")
        # float16 can result in numerical overflows when using numpy.linalg.norm with high dimensional data
        if X.dtype != np.float64:
            X = X.astype(np.float64)
        self.linkage_matrix_ = hcl_hac(
            X, self.gamma, self.progressive, self.should_normalize, self.linkage_fn, self.algorithm
        )
        return self

    def fit_predict(self, X: np.ndarray, y=None, **kwargs) -> np.ndarray:
        if self.linkage_matrix_ is None:
            self.fit(X, y)
        return self.predict(X)

    def predict(self, _: np.ndarray) -> np.ndarray:
        self.labels_ = self.predict_cluster(self.n_clusters)
        return self.labels_

    def predict_cluster(self, n_clusters: int) -> np.ndarray:
        # HLC produces inversions, especially in progressive mode -> need to extract clusters by merge order instead of height
        assert self.linkage_matrix_ is not None
        merge_order = self.linkage_matrix_.copy()
        merge_order[:, 2] = np.arange(merge_order.shape[0], dtype=np.float64)
        return fcluster(merge_order, t=max(n_clusters, 1), criterion="maxclust")


def _vmf_scores(N: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    return N * np.log(1.0 - np.minimum(R / N, 1.0) + gamma)


# For unit vectors, the within-cluster sum of squares is 2(N - R) around the projected centroid and N - R^2 / N
# around the arithmetic mean. Terms that are linear in N cancel out in a merge.
def _spherical_ward_scores(N: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    return -R


def _gaussian_vii_scores(N: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    return N * np.log(1.0 - np.minimum(R / N, 1.0) ** 2 + gamma)


def _ward_scores(N: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    return -(R**2) / N


def _uniform_scores(N: np.ndarray, R: np.ndarray, gamma: float, d: int) -> np.ndarray:
    # vMF profile likelihood with the uniform large-order expansion of the Bessel function. Compared to the Gaussian
    # VII criterion, it contains the lower-order term -ln(1 + r_bar^2) / (d - 1).
    r_bar = np.minimum(R / N, 1.0)
    return N * np.log(1.0 - r_bar**2 + gamma) - N * np.log(1.0 + r_bar**2) / (d - 1)


def _log_bessel_uniform(nu: float, kappa: np.ndarray) -> np.ndarray:
    # Leading term of the uniform large-order expansion of ln I_nu(kappa) (DLMF 10.41.3)
    z = kappa / nu
    s = np.sqrt(1 + z**2)
    return -0.5 * np.log(2 * np.pi * nu) + nu * (s + np.log(z / (1 + s))) - 0.5 * np.log(s)


def _banerjee_scores(N: np.ndarray, R: np.ndarray, gamma: float, d: int) -> np.ndarray:
    # Negative vMF log-likelihood with the kappa estimate of Banerjee et al. (2005). gamma caps the mean resultant
    # length below 1, otherwise kappa is infinite for singletons.
    nu = d / 2 - 1
    r_bar = np.minimum(R / N, 1.0 - gamma)
    kappa = r_bar * (d - r_bar**2) / (1 - r_bar**2)
    log_c = nu * np.log(kappa) - _log_bessel_uniform(nu, kappa)
    return -N * (log_c + kappa * r_bar)


SCORE_FUNCTIONS = {
    "hcl": _vmf_scores,
    "spherical_ward": _spherical_ward_scores,
    "gaussian_vii": _gaussian_vii_scores,
    "ward": _ward_scores,
    "banerjee": _banerjee_scores,
    "uniform": _uniform_scores,
}
# These score functions additionally depend on the dimension d
SCORE_FUNCTIONS_WITH_DIMENSION = {"banerjee": _banerjee_scores, "uniform": _uniform_scores}
ALGORITHMS = ("generic", "heap", "dense", "nn_chain")


def _score_function(linkage_fn: str, d: int):
    if linkage_fn in SCORE_FUNCTIONS_WITH_DIMENSION:
        return partial(SCORE_FUNCTIONS_WITH_DIMENSION[linkage_fn], d=d)
    return SCORE_FUNCTIONS[linkage_fn]


def _pair_costs(
    rows: np.ndarray,
    cols: np.ndarray,
    N: np.ndarray,
    G: np.ndarray,
    gamma: float,
    score_fn=_vmf_scores,
) -> np.ndarray:
    # squared resultant lengths ||S_a||^2 of every slot (clip rounding noise below zero)
    sq_r = np.maximum(np.diag(G), 0.0)
    # R_A as a column and R_B as a row vector, so broadcasting yields a (rows x cols) grid
    R_rows = np.sqrt(sq_r[rows])[:, None]
    R_cols = np.sqrt(sq_r[cols])[None, :]
    # R_AB = ||S_a + S_b|| for every pair, computed from the Gram matrix without touching X
    R_ab = np.sqrt(np.maximum(sq_r[rows][:, None] + sq_r[cols][None, :] + 2.0 * G[np.ix_(rows, cols)], 0.0))

    N_rows = N[rows][:, None]
    N_cols = N[cols][None, :]
    # score(A u B) - score(A) - score(B), for all pairs at once
    return score_fn(N_rows + N_cols, R_ab, gamma) - score_fn(N_rows, R_rows, gamma) - score_fn(N_cols, R_cols, gamma)


def hcl_hac(
    X: np.ndarray,
    gamma: float | tuple[float, float],
    progressive: bool = False,
    should_normalize=True,
    linkage_fn: str = "hcl",
    algorithm: str = "generic",
):
    """Compute the linkage matrix in SciPy format.

    All algorithms produce the same tree. "generic" (Muellner, 2011) is the fastest in practice, "heap" guarantees
    O(n^2 log n) but is slower due to its O(n^2) queue entries, "nn_chain" only supports the reducible Ward linkage,
    and "dense" is the only algorithm that supports a progressive gamma.
    """
    if algorithm == "nn_chain":
        if linkage_fn != "ward":
            raise ValueError("The Nearest-Neighbor-Chain algorithm requires a reducible linkage such as 'ward'.")
        return _ward_nn_chain(X, should_normalize)
    if progressive or algorithm == "dense":
        return _hcl_hac_dense(X, gamma, progressive, should_normalize, linkage_fn)
    if isinstance(gamma, tuple):
        raise ValueError("gamma must be a scalar when progressive is False.")
    if algorithm == "heap":
        return _hcl_hac_heap(X, gamma, should_normalize, linkage_fn)
    return _hcl_hac_generic(X, gamma, should_normalize, linkage_fn)


def _shift_negative_heights(linkage: np.ndarray) -> np.ndarray:
    # Rounding can yield tiny negative merge costs
    min_value = np.min(linkage[:, 2])
    if min_value < 0:
        linkage[:, 2] -= min_value
    return linkage


def _hcl_hac_heap(X: np.ndarray, gamma: float, should_normalize: bool, linkage_fn: str) -> np.ndarray:
    score_fn = _score_function(linkage_fn, X.shape[1])
    n, _ = X.shape
    if should_normalize:
        X = normalize(X)

    G = X @ X.T
    N = np.ones(n, dtype=np.float64)
    slot_ids = np.arange(n)
    active = np.ones(n, dtype=bool)
    # Heap entries become stale when the version of one of their slots changes
    version = np.zeros(n, dtype=np.int64)

    all_slots = np.arange(n)
    costs = _pair_costs(all_slots, all_slots, N, G, gamma, score_fn)
    # Both orientations can differ in the last bit; the dense search effectively uses the smaller one
    costs = np.minimum(costs, costs.T)
    rows, cols = np.triu_indices(n, k=1)
    heap = list(
        zip(costs[rows, cols].tolist(), rows.tolist(), cols.tolist(), [0] * rows.size, [0] * rows.size, strict=True)
    )
    del costs, rows, cols
    heapq.heapify(heap)

    linkage = np.zeros((n - 1, 4))
    for merge_step in range(n - 1):
        while True:
            cost, a, b, version_a, version_b = heapq.heappop(heap)
            if active[a] and active[b] and version[a] == version_a and version[b] == version_b:
                break

        id_a, id_b = slot_ids[a], slot_ids[b]
        N_ab = N[a] + N[b]
        linkage[merge_step] = [min(id_a, id_b), max(id_a, id_b), cost, N_ab]

        G[a, :] += G[b, :]
        G[:, a] += G[:, b]
        N[a] = N_ab
        slot_ids[a] = n + merge_step
        active[b] = False
        version[a] += 1

        others = np.flatnonzero(active & (all_slots != a))
        if others.size:
            new_costs = _pair_costs(np.array([a]), others, N, G, gamma, score_fn)[0]
            for other, new_cost in zip(others.tolist(), new_costs.tolist(), strict=True):
                if other < a:
                    heapq.heappush(heap, (new_cost, other, a, int(version[other]), int(version[a])))
                else:
                    heapq.heappush(heap, (new_cost, a, other, int(version[a]), int(version[other])))

    return _shift_negative_heights(linkage)


def _hcl_hac_generic(X: np.ndarray, gamma: float, should_normalize: bool, linkage_fn: str) -> np.ndarray:
    """Generic HAC with cached nearest neighbors (Muellner, 2011).

    Ties are broken as in the dense search, so both produce identical linkage matrices.
    """
    score_fn = _score_function(linkage_fn, X.shape[1])
    n, _ = X.shape
    if should_normalize:
        X = normalize(X)

    G = X @ X.T
    N = np.ones(n, dtype=np.float64)
    slot_ids = np.arange(n)
    active = np.ones(n, dtype=bool)

    all_slots = np.arange(n)
    cost_matrix = _pair_costs(all_slots, all_slots, N, G, gamma, score_fn)
    np.fill_diagonal(cost_matrix, np.inf)
    nn_idx = np.argmin(cost_matrix, axis=1)
    nn_cost = cost_matrix[all_slots, nn_idx]

    linkage = np.zeros((n - 1, 4))
    for merge_step in range(n - 1):
        a = int(np.argmin(nn_cost))
        b = int(nn_idx[a])
        cost = nn_cost[a]

        id_a, id_b = slot_ids[a], slot_ids[b]
        N_ab = N[a] + N[b]
        linkage[merge_step] = [min(id_a, id_b), max(id_a, id_b), cost, N_ab]

        G[a, :] += G[b, :]
        G[:, a] += G[:, b]
        N[a] = N_ab
        slot_ids[a] = n + merge_step
        active[b] = False
        cost_matrix[b, :] = np.inf
        cost_matrix[:, b] = np.inf
        nn_cost[b] = np.inf

        others = np.flatnonzero(active & (all_slots != a))
        if not others.size:
            continue
        c = _pair_costs(np.array([a]), others, N, G, gamma, score_fn)[0]
        cost_matrix[a, others] = c
        cost_matrix[others, a] = c

        # Rows whose nearest neighbor was merged need a full rescan, all others only compare against a
        stale = others[(nn_idx[others] == a) | (nn_idx[others] == b)]
        rescan = np.append(stale, a)
        nn_idx[rescan] = np.argmin(cost_matrix[rescan], axis=1)
        nn_cost[rescan] = cost_matrix[rescan, nn_idx[rescan]]

        fresh = others[(nn_idx[others] != a) & (nn_idx[others] != b)]
        new = cost_matrix[fresh, a]
        better = (new < nn_cost[fresh]) | ((new == nn_cost[fresh]) & (a < nn_idx[fresh]))
        nn_idx[fresh[better]] = a
        nn_cost[fresh[better]] = new[better]

    return _shift_negative_heights(linkage)


def _ward_nn_chain(X: np.ndarray, should_normalize: bool) -> np.ndarray:
    """Euclidean Ward with the Nearest-Neighbor-Chain algorithm (Murtagh, 1983) in O(n^2) time."""
    n, _ = X.shape
    if should_normalize:
        X = normalize(X)

    G = X @ X.T
    N = np.ones(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    merges: list[tuple[int, int, float]] = []

    chain: list[int] = []
    while len(merges) < n - 1:
        if not chain:
            chain.append(int(np.flatnonzero(active)[0]))
        a = chain[-1]
        others = np.flatnonzero(active & (np.arange(n) != a))
        costs = _pair_costs(np.array([a]), others, N, G, 0.0, _ward_scores)[0]
        best = int(np.argmin(costs))
        b = int(others[best])
        # Prefer the predecessor on ties, otherwise the chain can cycle
        if len(chain) > 1:
            previous = chain[-2]
            previous_cost = costs[np.searchsorted(others, previous)]
            if previous_cost <= costs[best]:
                b = previous
        if len(chain) > 1 and b == chain[-2]:
            chain.pop()
            chain.pop()
            cost = float(costs[np.searchsorted(others, b)])
            merges.append((min(a, b), max(a, b), cost))
            keep, drop = min(a, b), max(a, b)
            G[keep, :] += G[drop, :]
            G[:, keep] += G[:, drop]
            N[keep] += N[drop]
            active[drop] = False
        else:
            chain.append(b)

    # Merges are found out of order; Ward is monotone, so sorting them by height gives the merge sequence
    order = sorted(range(n - 1), key=lambda i: merges[i][2])
    parent = list(range(n))
    cluster_id = list(range(n))
    size = [1] * n

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    linkage = np.zeros((n - 1, 4))
    for step, index in enumerate(order):
        a, b, cost = merges[index]
        root_a, root_b = find(a), find(b)
        id_a, id_b = cluster_id[root_a], cluster_id[root_b]
        parent[root_b] = root_a
        size[root_a] += size[root_b]
        cluster_id[root_a] = n + step
        linkage[step] = [min(id_a, id_b), max(id_a, id_b), cost, size[root_a]]
    return linkage


def _hcl_hac_dense(
    X: np.ndarray,
    gamma: float | tuple[float, float],
    progressive: bool = False,
    should_normalize=True,
    linkage_fn: str = "hcl",
):
    score_fn = _score_function(linkage_fn, X.shape[1])
    n, _ = X.shape
    if should_normalize:
        X = normalize(X)

    # gammas[t] is the gamma used to score the candidates for merge step t
    if progressive:
        if not isinstance(gamma, tuple) or len(gamma) != 2:
            raise ValueError("When progressive is True, gamma must be a tuple of (start, end) values.")
        # gamma is increased linearly from gamma[0] (first merge) to gamma[1] (last merge)
        gammas = np.linspace(gamma[0], gamma[1], max(n - 1, 1))
    else:
        if isinstance(gamma, tuple):
            raise ValueError("gamma must be a scalar when progressive is False.")
        gammas = np.full(max(n - 1, 1), float(gamma))
    recompute = progressive

    # State is stored per "slot" (row index 0..n-1).
    # G[a, b] = S_a . S_b where S_a is the sum of the (unit) vectors in slot a. For singletons
    # this is just the cosine similarity matrix.
    G = X @ X.T
    # N[a] = number of points in the cluster held by slot a
    N = np.ones(n, dtype=np.float64)
    # slot_ids[a] = scipy cluster id of the cluster currently held by slot a
    slot_ids = np.arange(n)
    # active[a] = whether slot a still holds a cluster that can be merged
    active = np.ones(n, dtype=bool)

    all_slots = np.arange(n)
    # cost_matrix[a, b] = linkage cost of merging slots a and b (inf = never merge)
    cost_matrix = _pair_costs(all_slots, all_slots, N, G, gammas[0], score_fn)
    np.fill_diagonal(cost_matrix, np.inf)

    linkage = np.zeros((n - 1, 4))
    for merge_step in range(n - 1):
        active_slots = np.flatnonzero(active)
        if recompute and merge_step > 0:
            # Gamma changed since the last step, so every cached cost is stale.
            sub = _pair_costs(active_slots, active_slots, N, G, gammas[merge_step], score_fn)
            np.fill_diagonal(sub, np.inf)
            cost_matrix[np.ix_(active_slots, active_slots)] = sub
        else:
            # cached costs are still valid, only the merged row was updated below.
            sub = cost_matrix[np.ix_(active_slots, active_slots)]

        # cheapest pair among active clusters; indices are local to sub, map them back to slots
        a_idx, b_idx = np.unravel_index(np.argmin(sub), sub.shape)
        a, b = active_slots[a_idx], active_slots[b_idx]
        cost = sub[a_idx, b_idx]

        # record the merge in scipy format: [child id, child id, height, size of new cluster]
        id_a, id_b = slot_ids[a], slot_ids[b]
        N_ab = N[a] + N[b]
        linkage[merge_step] = [min(id_a, id_b), max(id_a, id_b), cost, N_ab]

        # Merge b into slot a
        G[a, :] += G[b, :]
        G[:, a] += G[:, b]
        N[a] = N_ab
        # compute new cluster id
        slot_ids[a] = n + merge_step
        # retire slot b so it is never picked again
        active[b] = False
        cost_matrix[b, :] = np.inf
        cost_matrix[:, b] = np.inf

        others = np.flatnonzero(active & (all_slots != a))
        if not recompute and others.size:
            # Fixed gamma: only costs involving the new cluster changed, so rescore just row/column a
            # against all other active slots
            gamma_next = gammas[min(merge_step + 1, n - 2)]
            c = _pair_costs(np.array([a]), others, N, G, gamma_next, score_fn)[0]
            cost_matrix[a, others] = c
            cost_matrix[others, a] = c

    return _shift_negative_heights(linkage)
