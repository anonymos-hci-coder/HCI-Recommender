import numpy as np
import math
import random
import logging
from typing import Sequence, Optional, Callable, Any, Tuple, Dict, List
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")


def _as_array(x: Sequence[float]) -> np.ndarray:
    a = np.array(x, dtype=float)
    if a.ndim != 1:
        raise ValueError("Input must be a 1-D sequence.")
    return a


def hellinger_from_prob(p: Sequence[float], q: Sequence[float]) -> float:
    P = _as_array(p)
    Q = _as_array(q)
    if P.shape != Q.shape:
        raise ValueError("Probability vectors must match in length.")
    if np.any(P < 0) or np.any(Q < 0):
        raise ValueError("Probabilities must be nonnegative.")
    Ps = P.sum()
    Qs = Q.sum()
    if Ps > 0:
        P = P / Ps
    if Qs > 0:
        Q = Q / Qs
    # Bhattacharyya coefficient for probabilities
    bc = float(np.sum(np.sqrt(P * Q)))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def wasserstein_gaussian_approx_dirichlet(alpha1: Sequence[float],
                                          alpha2: Sequence[float]) -> float:
    a1 = _as_array(alpha1)
    a2 = _as_array(alpha2)
    if a1.shape != a2.shape:
        raise ValueError("alpha vectors must match in length.")
    if np.any(a1 <= 0) or np.any(a2 <= 0):
        raise ValueError("Dirichlet parameters must be strictly positive.")
    s1, s2 = a1.sum(), a2.sum()
    m1, m2 = a1 / s1, a2 / s2
    # Dirichlet mean-covariance (scaled multinomial form)
    C1 = (np.diag(m1) - np.outer(m1, m1)) * (s1 / (s1 + 1.0))
    C2 = (np.diag(m2) - np.outer(m2, m2)) * (s2 / (s2 + 1.0))

    def sym_sqrt(M: np.ndarray) -> np.ndarray:
        vals, vecs = np.linalg.eigh(M)
        vals_clipped = np.clip(vals, 0.0, None)
        return (vecs * np.sqrt(vals_clipped)) @ vecs.T

    C1h = sym_sqrt(C1)
    middle_h = sym_sqrt(C1h @ C2 @ C1h)
    term = np.trace(C1 + C2 - 2.0 * middle_h)
    mean_term = float(np.sum((m1 - m2) ** 2))
    d2 = mean_term + float(term)
    return float(np.sqrt(np.maximum(0.0, d2)))


def multivariate_beta(v: Sequence[float]) -> float:
    v = _as_array(v)
    if np.any(v <= 0):
        raise ValueError("Dirichlet parameters must be strictly positive.")
    return float(np.exp(np.sum([math.lgamma(x) for x in v]) - math.lgamma(v.sum())))


def hellinger_dirichlet(alpha: Sequence[float], beta: Sequence[float]) -> float:
    a = _as_array(alpha)
    b = _as_array(beta)
    if a.shape != b.shape:
        raise ValueError("alpha and beta must match in length.")
    num = multivariate_beta((a + b) / 2.0)
    den = math.sqrt(multivariate_beta(a) * multivariate_beta(b))
    BC = num / den
    return float(np.sqrt(max(0.0, 1.0 - BC)))


@dataclass
class WilcoxonResult:
    n_eff: int
    W: float
    W_plus: float
    W_minus: float
    z: float
    p_value: float
    r_rb: float
    median_diff: float
    ci_median: Tuple[float, float]


def wilcoxon_signed_rank(x: Sequence[float],
                         y: Sequence[float],
                         continuity: bool = True,
                         n_boot: int = 2000,
                         rng: Optional[random.Random] = None) -> WilcoxonResult:
    if rng is None:
        rng = random.Random(1337)

    X = _as_array(x)
    Y = _as_array(y)
    if X.shape != Y.shape:
        raise ValueError("x and y must have the same length.")
    D = X - Y
    nonzero_idx = np.where(D != 0.0)[0]
    D = D[nonzero_idx]
    n = len(D)
    if n == 0:
        raise ValueError("All differences are zero. Wilcoxon is undefined.")

    absD = np.abs(D)
    order = np.argsort(absD, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)

    signs = np.sign(D)
    signed_ranks = signs * ranks
    W = float(np.sum(signed_ranks))
    W_plus = float(np.sum(ranks[signs > 0]))
    W_minus = float(np.sum(ranks[signs < 0]))

    varW = n * (n + 1) * (2 * n + 1) / 6.0
    if continuity:
        z = (abs(W) - 0.5) / math.sqrt(varW)
    else:
        z = W / math.sqrt(varW)
    # Two-sided normal approximation p-value
    p = 2.0 * (0.5 * (1.0 - math.erf(abs(z) / math.sqrt(2.0))))

    denom = (W_plus + W_minus)
    r_rb = (W_plus - W_minus) / denom if denom > 0 else 0.0

    med = float(np.median(D))

    # --- Bootstrap CI for the median (keep exact RNG behavior) ---
    # Use numpy arrays but draw indices via the provided Python RNG
    idx = np.arange(n)
    meds = np.empty(n_boot, dtype=float)
    choice = rng.choice  # local binding for speed
    for b in range(n_boot):
        sample_idx = [choice(idx.tolist()) for _ in idx]
        meds[b] = float(np.median(D[sample_idx]))

    a = float(np.quantile(meds, 0.025))
    b = float(np.quantile(meds, 0.975))

    return WilcoxonResult(
        n_eff=n, W=W, W_plus=W_plus, W_minus=W_minus, z=float(z), p_value=float(p),
        r_rb=float(r_rb), median_diff=med, ci_median=(a, b)
    )


def benjamini_hochberg(pvals: Dict[Any, float]) -> Dict[Any, float]:
    items = list(pvals.items())
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj_sorted = [0.0] * m
    running_min = 1.0
    for j in range(m, 0, -1):
        _, p = items[j - 1]
        val = min(1.0, (m / j) * p)
        running_min = min(running_min, val)
        adj_sorted[j - 1] = running_min
    out = {items[i][0]: adj_sorted[i] for i in range(m)}
    return out


@dataclass
class PermanovaRMResult:
    F_obs: float
    R2_obs: float
    p_perm: float
    F_perm: List[float]
    R2_boot: Optional[Tuple[float, float]]
    SS_tot: float
    SS_within: float
    SS_between: float
    N: int
    K: int
    n_subjects: int


def _pairwise_distance_matrix(objs: List[Any], metric: str) -> np.ndarray:
    """
    Computes a symmetric distance matrix. We retain the pairwise loop because
    each distance is delegated to metric-specific functions, but we minimize
    overhead via local bindings and by writing only the upper triangle.
    """
    n = len(objs)
    D = np.zeros((n, n), dtype=float)
    # Localize function pointer to cut attr lookups in the inner loop
    if metric == "hellinger_prob":
        dist_fn: Callable[[Any, Any], float] = hellinger_from_prob
    elif metric == "hellinger_dirichlet":
        dist_fn = hellinger_dirichlet
    elif metric == "wasserstein_dirichlet":
        dist_fn = wasserstein_gaussian_approx_dirichlet
    else:
        raise ValueError("Unknown metric.")

    for i in range(n - 1):
        oi = objs[i]
        for j in range(i + 1, n):
            d = dist_fn(oi, objs[j])
            D[i, j] = d
    # Reflect to the lower triangle in one shot
    D = D + D.T
    return D


def permanova_rm(subject_ids: Sequence[Any],
                 group_labels: Sequence[Any],
                 vectors: List[Sequence[float]],
                 metric: str = "hellinger_dirichlet",
                 n_perm: int = 2000,
                 n_boot: int = 1000,
                 seed: int = 1337) -> PermanovaRMResult:
    import numpy as np
    rng = np.random.default_rng(seed)
    subject_ids = list(subject_ids)
    group_labels = list(group_labels)
    vectors = [np.array(v, dtype=float) for v in vectors]
    if not (len(subject_ids) == len(group_labels) == len(vectors)):
        raise ValueError("Inputs must have the same length.")

    subjects = sorted(set(subject_ids))
    groups = sorted(set(group_labels))
    K = len(groups)

    # Map (subject, group) -> original index
    index_by_subject_group: Dict[Any, Dict[Any, int]] = {s: {} for s in subjects}
    for i, (s, g) in enumerate(zip(subject_ids, group_labels)):
        if g in index_by_subject_group[s]:
            raise ValueError(f"Subject {s} has multiple observations in group {g}.")
        index_by_subject_group[s][g] = i
    for s in subjects:
        if set(index_by_subject_group[s].keys()) != set(groups):
            raise ValueError(f"Subject {s} is missing some groups.")

    # Stacked order is (subject1 all groups), (subject2 all groups), ...
    stacked_indices: List[int] = []
    for s in subjects:
        for g in groups:
            stacked_indices.append(index_by_subject_group[s][g])

    stacked_vectors = [vectors[i] for i in stacked_indices]
    N = len(stacked_vectors)

    # Precompute full distance matrix once in stacked order
    D = _pairwise_distance_matrix(stacked_vectors, metric)
    D2 = D ** 2
    SS_T = float(D2.sum() / N)

    # Observed labels in stacked order and group index lists
    labels_obs = [group_labels[i] for i in stacked_indices]
    group_to_idx = {g: np.array([i for i, gg in enumerate(labels_obs) if gg == g], dtype=int)
                    for g in groups}

    # Fast within-group sum of squares using block extraction instead of masks
    def ss_within_from_indices(D2_mat: np.ndarray, group_indices_map: Dict[Any, np.ndarray]) -> float:
        SS_W = 0.0
        for g in groups:
            idx_g = group_indices_map[g]
            nk = idx_g.size
            if nk == 0:
                continue
            block = D2_mat[np.ix_(idx_g, idx_g)]
            SS_W += float(block.sum() / nk)
        return SS_W

    SS_W = ss_within_from_indices(D2, group_to_idx)
    SS_B = SS_T - SS_W
    F_obs = (SS_B / (K - 1.0)) / (SS_W / (N - K))

    # --- Permutations (within-subject shuffles only) ---
    # Prepare slice boundaries for each subject block of length K
    block_starts = np.arange(len(subjects)) * K
    F_perm_arr = np.empty(n_perm, dtype=float)

    # Preallocate working label array and a reusable mapping from labels to indices
    labels_perm = np.array(labels_obs, dtype=object)

    for it in range(n_perm):
        # Shuffle labels within each subject block
        for start in block_starts:
            end = start + K
            labels_perm[start:end] = rng.permutation(labels_perm[start:end])

        # Build per-group indices efficiently
        group_to_idx_perm = {g: np.where(labels_perm == g)[0] for g in groups}

        SS_Wp = ss_within_from_indices(D2, group_to_idx_perm)
        SS_Bp = SS_T - SS_Wp
        F_perm_arr[it] = (SS_Bp / (K - 1.0)) / (SS_Wp / (N - K))

    ge = int(np.count_nonzero(F_perm_arr >= F_obs))
    p_perm = (1 + ge) / (1 + n_perm)
    R2_obs = SS_B / SS_T if SS_T > 0 else 0.0

    # --- Bootstrap CI for R^2 ---
    # Build a map from original observation index -> position in stacked order
    # so we can reuse the precomputed D2 by taking submatrices, avoiding recomputation.
    pos_in_stacked = {orig_idx: pos for pos, orig_idx in enumerate(stacked_indices)}

    R2_boot_samples = np.empty(n_boot, dtype=float)
    n_subj = len(subjects)

    for b in range(n_boot):
        # Sample subjects with replacement, then collect their stacked positions
        chosen = rng.integers(low=0, high=n_subj, size=n_subj)
        # For each chosen subject, append all K positions (their K group entries)
        boot_positions = []
        for ci in chosen:
            s = subjects[ci]
            for g in groups:
                boot_positions.append(pos_in_stacked[index_by_subject_group[s][g]])
        boot_positions = np.array(boot_positions, dtype=int)

        # Submatrix view into precomputed D2
        D2b = D2[np.ix_(boot_positions, boot_positions)]
        Nb = D2b.shape[0]
        SS_Tb = float(D2b.sum() / Nb)

        # Build labels in the same order as boot_positions
        gl_boot = np.array([labels_obs[pos] for pos in boot_positions], dtype=object)
        group_to_idx_boot = {g: np.where(gl_boot == g)[0] for g in groups}

        SS_Wb = ss_within_from_indices(D2b, group_to_idx_boot)
        SS_Bb = SS_Tb - SS_Wb
        R2_boot_samples[b] = SS_Bb / SS_Tb if SS_Tb > 0 else 0.0

    R2_ci = (float(np.quantile(R2_boot_samples, 0.025)),
             float(np.quantile(R2_boot_samples, 0.975)))

    return PermanovaRMResult(
        F_obs=float(F_obs),
        R2_obs=float(R2_obs),
        p_perm=float(p_perm),
        F_perm=F_perm_arr.tolist(),
        R2_boot=R2_ci,
        SS_tot=float(SS_T),
        SS_within=float(SS_W),
        SS_between=float(SS_B),
        N=N, K=K, n_subjects=len(subjects)
    )
