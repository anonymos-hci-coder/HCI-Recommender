from typing import Dict, List, Tuple, Sequence, Any, Optional
import itertools
import numpy as np
import pandas as pd
import logging

from experiments_stats import (
    hellinger_dirichlet,
    hellinger_from_prob,
    wasserstein_gaussian_approx_dirichlet,
    wilcoxon_signed_rank,
    benjamini_hochberg,
    permanova_rm,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")


# ------------------------------
# Extractors from alphas_results
# ------------------------------

def _get_paths_and_Tmax(alphas_results: Dict[str, Any]) -> Tuple[List[str], int]:
    paths = sorted(alphas_results.keys())
    if not paths:
        raise ValueError("alphas_results is empty.")
    tmaxs = {p: int(alphas_results[p]["num_pages"]) for p in paths}
    # For safety, require same T_max across paths (usual in experiments).
    T_max = min(tmaxs.values())
    return paths, T_max


def _get_alpha_and_p(alphas_results: Dict[str, Any], path: str, T: int) -> Tuple[Sequence[float], Sequence[float]]:
    ent = alphas_results[path]["alphas_by_T"][T]
    return ent["alpha"], ent["p"]


# ------------------------------
# Distances to reference (T=0)
# ------------------------------

def distances_to_reference_per_user(
        alphas_results: Dict[str, Any],
        T: int,
        metric: str = "hellinger_dirichlet"
) -> Dict[str, float]:
    """
    Compute d( path.T , reference T=0 ) for each path in this user's results.
    metric in {"hellinger_dirichlet","wasserstein_dirichlet","hellinger_prob"}.
    """
    paths, T_max = _get_paths_and_Tmax(alphas_results)
    if T < 0 or T > T_max:
        raise ValueError(f"T out of range [0,{T_max}].")
    # reference from any path at T=0 (same across paths in your pipeline)
    alpha_ref, p_ref = _get_alpha_and_p(alphas_results, paths[0], 0)

    dists: Dict[str, float] = {}
    for path in paths:
        alpha_T, p_T = _get_alpha_and_p(alphas_results, path, T)
        if metric == "hellinger_dirichlet":
            d = hellinger_dirichlet(alpha_T, alpha_ref)
        elif metric == "wasserstein_dirichlet":
            d = wasserstein_gaussian_approx_dirichlet(alpha_T, alpha_ref)
        elif metric == "hellinger_prob":
            d = hellinger_from_prob(p_T, p_ref)
        else:
            raise ValueError("Unknown metric.")
        dists[path] = float(d)
    return dists


# ------------------------------
# Wilcoxon across users for a fixed T
# ------------------------------

def pairwise_wilcoxon_from_users(
        user_distance_dicts: List[Dict[str, float]]
) -> pd.DataFrame:
    """
    Input: list over users of {path -> distance} at fixed T.
    Output: DataFrame with pairwise Wilcoxon stats and BH-adjusted p-values.
    """
    if not user_distance_dicts:
        raise ValueError("user_distance_dicts is empty.")
    # Get sorted paths (conditions)
    paths = sorted(set().union(*[set(d.keys()) for d in user_distance_dicts]))
    # Build matrix U x K
    U = len(user_distance_dicts)
    K = len(paths)
    M = np.full((U, K), np.nan, float)
    for u, d in enumerate(user_distance_dicts):
        for k, path in enumerate(paths):
            if path in d:
                M[u, k] = d[path]
    # Drop users with any NaN (ensure paired comparisons)
    mask_complete = np.all(~np.isnan(M), axis=1)
    M = M[mask_complete, :]
    paths = list(paths)  # order preserved
    U_eff = M.shape[0]
    logging.info(f"Wilcoxon: users complete={U_eff}, K={len(paths)}")
    # Pairwise
    records = []
    pvals = {}
    for i, j in itertools.combinations(range(len(paths)), 2):
        x = M[:, i]
        y = M[:, j]
        res = wilcoxon_signed_rank(x, y, continuity=True, n_boot=5000)
        label = f"{paths[i]} vs {paths[j]}"
        records.append({
            "pair": label,
            "path1": paths[i],
            "path2": paths[j],
            "n_eff": res.n_eff,
            "W": res.W,
            "z": res.z,
            "p": res.p_value,
            "r_rb": res.r_rb,
            "median_diff": res.median_diff,
            "median_CI_low": res.ci_median[0],
            "median_CI_high": res.ci_median[1],
        })
        pvals[label] = res.p_value
    df = pd.DataFrame(records).sort_values("p").reset_index(drop=True)
    if len(df) == 0:
        return df
    adj = benjamini_hochberg(pvals)
    df["p_BH"] = df["pair"].map(adj)
    return df


# ------------------------------
# Repeated-measures PERMANOVA at fixed T
# ------------------------------

def permanova_from_users(
        users_alphas_results: List[Dict[str, Any]],
        T: int,
        metric: str = "hellinger_dirichlet",
        n_perm: int = 5000,
        n_boot: int = 2000,
        seed: int = 1337
) -> Any:
    """
    Build subject_ids, group_labels, and vectors from many users' alphas_results at a fixed T.
    Vectors depend on metric:
      - *_dirichlet: use Dirichlet alpha at T
      - hellinger_prob: use p at T
    Requires each user to have all paths present; rows with missing paths are dropped.
    """
    # Determine common set of paths across users
    path_sets = [set(d.keys()) for d in (ar for ar in users_alphas_results)]
    # Build mapping path -> present in all users
    common_paths = None
    for ar in users_alphas_results:
        paths, T_max = _get_paths_and_Tmax(ar)
        if T < 0 or T > T_max:
            raise ValueError(f"T out of range for one user: [0,{T_max}] requested {T}")
        if common_paths is None:
            common_paths = set(paths)
        else:
            common_paths &= set(paths)
    if not common_paths:
        raise ValueError("No common paths across users.")
    paths_sorted = sorted(common_paths)
    # Build stacked design
    subject_ids: List[int] = []
    group_labels: List[str] = []
    vectors: List[Sequence[float]] = []
    for u, ar in enumerate(users_alphas_results):
        ok = True
        vecs_per_user = []
        for path in paths_sorted:
            # require this user's path
            a, p = _get_alpha_and_p(ar, path, T)
            vec = a if metric.endswith("_dirichlet") else p
            vecs_per_user.append((path, vec))
        if ok and len(vecs_per_user) == len(paths_sorted):
            for path, vec in vecs_per_user:
                subject_ids.append(u)
                group_labels.append(path)
                vectors.append(vec)
    res = permanova_rm(subject_ids, group_labels, vectors,
                       metric=("hellinger_dirichlet" if metric == "hellinger_dirichlet"
                               else "wasserstein_dirichlet" if metric == "wasserstein_dirichlet"
                       else "hellinger_prob"),
                       n_perm=n_perm, n_boot=n_boot, seed=seed)
    return res


# ------------------------------
# Convenience end-to-end helper
# ------------------------------

def analyze_at_time_T(
        users_alphas_results: List[Dict[str, Any]],
        T: int,
        metric: str = "hellinger_dirichlet",
        n_perm: int = 5000,
        n_boot: int = 2000,
        seed: int = 1337
) -> Tuple[pd.DataFrame, Any]:
    """
    1) Compute per-user distances to reference (T=0) for all paths.
    2) Run pairwise Wilcoxon on those distances (with BH).
    3) Run repeated-measures PERMANOVA on the vectors themselves at T.
    Returns (df_wilcoxon, permanova_result).
    """
    per_user_dist = []
    for ar in users_alphas_results:
        per_user_dist.append(distances_to_reference_per_user(ar, T=T, metric=metric))
    df_w = pairwise_wilcoxon_from_users(per_user_dist)
    perma = permanova_from_users(users_alphas_results, T=T, metric=metric,
                                 n_perm=n_perm, n_boot=n_boot, seed=seed)
    return df_w, perma
