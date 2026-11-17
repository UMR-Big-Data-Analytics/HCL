import heapq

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
        if algorithm not in ("heap", "generic", "dense", "nn_chain"):
            raise ValueError(f"Unknown algorithm {algorithm!r}, expected 'heap', 'generic', 'dense' or 'nn_chain'.")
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


def _spherical_ward_scores(N: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    # Within-cluster sum of squares around the projected centroid is 2(N - R); the N terms cancel in a merge
    return -R


def _gaussian_vii_scores(N: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    # Spherical Gaussian with cluster-specific variance (model-based HAC, "VII"). For unit vectors the
    # within-cluster sum of squares around the arithmetic mean is W = N - R^2 / N, i.e. W / N = 1 - (R / N)^2.
    # gamma acts as the same variance floor as in HCL.
    return N * np.log(1.0 - np.minimum(R / N, 1.0) ** 2 + gamma)


def _ward_scores(N: np.ndarray, R: np.ndarray, gamma: float) -> np.ndarray:
    # Euclidean Ward: within-cluster sum of squares around the arithmetic mean is N - R^2 / N for unit vectors;
    # the N terms cancel in a merge. Same algorithm as HCL, so runtimes are directly comparable (no C backend).
    return -(R**2) / N


SCORE_FUNCTIONS = {
    "hcl": _vmf_scores,
    "spherical_ward": _spherical_ward_scores,
    "gaussian_vii": _gaussian_vii_scores,
    "ward": _ward_scores,
}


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
    """Build the linkage matrix (scipy format).

    - "generic" (default): cached nearest neighbors (Muellner, 2011); identical results to "dense", O(n^3) in the
      worst case but close to O(n^2) in practice.
    - "heap": priority queue over all candidate pairs with lazy deletion; guaranteed O(n^2 log n) time, but
      O(n^2) Python objects make it slower than "generic" in practice.
    - "dense": full cost-matrix search in every step, O(n^3); always used for progressive gamma.
    "generic" and "heap" require a fixed gamma.
    """
    if algorithm == "heap" and not progressive:
        if isinstance(gamma, tuple):
            raise ValueError("gamma must be a scalar when progressive is False.")
        return _hcl_hac_heap(X, float(gamma), should_normalize, linkage_fn)
    if algorithm == "nn_chain":
        if linkage_fn != "ward":
            raise ValueError(
                "The Nearest-Neighbor-Chain algorithm requires a reducible linkage; only 'ward' is supported."
            )
        return _ward_nn_chain(X, should_normalize)
    if algorithm == "generic" and not progressive:
        if isinstance(gamma, tuple):
            raise ValueError("gamma must be a scalar when progressive is False.")
        return _hcl_hac_generic(X, float(gamma), should_normalize, linkage_fn)
    return _hcl_hac_dense(X, gamma, progressive, should_normalize, linkage_fn)


def _hcl_hac_heap(X: np.ndarray, gamma: float, should_normalize: bool, linkage_fn: str) -> np.ndarray:
    score_fn = SCORE_FUNCTIONS[linkage_fn]
    n, _ = X.shape
    if should_normalize:
        X = normalize(X)

    G = X @ X.T
    N = np.ones(n, dtype=np.float64)
    slot_ids = np.arange(n)
    active = np.ones(n, dtype=bool)
    # version[a] is increased whenever slot a changes; heap entries with an outdated version are stale
    version = np.zeros(n, dtype=np.int64)

    all_slots = np.arange(n)
    costs = _pair_costs(all_slots, all_slots, N, G, gamma, score_fn)
    # The dense search takes the minimum over both orientations; rounding can make them differ in the last bit
    costs = np.minimum(costs, costs.T)
    rows, cols = np.triu_indices(n, k=1)
    # Entries: (cost, slot a, slot b, version of a, version of b) with a < b; ties are broken by slot order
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

        # Merge b into slot a (a < b)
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

    min_value = np.min(linkage[:, 2])
    if min_value < 0:
        linkage[:, 2] = linkage[:, 2] - min_value

    return linkage


def _hcl_hac_generic(X: np.ndarray, gamma: float, should_normalize: bool, linkage_fn: str) -> np.ndarray:
    """Generic HAC with cached nearest neighbors (Muellner, 2011).

    Every active slot caches its cheapest partner. After a merge, only the row of the merged cluster and the rows
    whose cached partner took part in the merge are rescanned; all other rows only compare against the new cluster.
    The merge decisions (including tie-breaking and which slot survives) are identical to the dense search.
    """
    score_fn = SCORE_FUNCTIONS[linkage_fn]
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
    # nn_idx[i] = first (smallest) slot j minimizing cost_matrix[i, j]; nn_cost[i] = that cost
    nn_idx = np.argmin(cost_matrix, axis=1)
    nn_cost = cost_matrix[all_slots, nn_idx]

    linkage = np.zeros((n - 1, 4))
    for merge_step in range(n - 1):
        # Same pair as np.argmin over the dense matrix: first row with minimal cost, first column within that row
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

        # Rows whose cached partner was a or b: the cached value is outdated, rescan the full row
        stale = others[(nn_idx[others] == a) | (nn_idx[others] == b)]
        rescan = np.append(stale, a)
        nn_idx[rescan] = np.argmin(cost_matrix[rescan], axis=1)
        nn_cost[rescan] = cost_matrix[rescan, nn_idx[rescan]]

        # All other rows: the only changed entry is column a; keep the first minimum on ties like np.argmin
        fresh = others[(nn_idx[others] != a) & (nn_idx[others] != b)]
        new = cost_matrix[fresh, a]
        better = (new < nn_cost[fresh]) | ((new == nn_cost[fresh]) & (a < nn_idx[fresh]))
        nn_idx[fresh[better]] = a
        nn_cost[fresh[better]] = new[better]

    min_value = np.min(linkage[:, 2])
    if min_value < 0:
        linkage[:, 2] = linkage[:, 2] - min_value

    return linkage


def _ward_nn_chain(X: np.ndarray, should_normalize: bool) -> np.ndarray:
    """Euclidean Ward with the Nearest-Neighbor-Chain algorithm (Murtagh, 1983), O(n^2) time.

    Uses the same Gram-matrix representation and cost function as the other algorithms. Requires a reducible
    linkage, which holds for Ward but not for HCL. Merges are found out of order and sorted by height afterwards.
    """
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
        # Prefer the predecessor on ties, otherwise the chain may cycle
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

    # Ward is monotone, so sorting by height yields a valid merge order; relabel with union-find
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
    score_fn = SCORE_FUNCTIONS[linkage_fn]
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

    # Sometimes likelihood ratios yield tiny negative numbers
    min_value = np.min(linkage[:, 2])
    if min_value < 0:
        linkage[:, 2] = linkage[:, 2] - min_value

    return linkage
