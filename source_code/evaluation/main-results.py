# =====================
# Configuration
# =====================
from pathlib import Path
import sys
import matplotlib.pyplot as plt

DATA_ROOT = Path("./final_results/final_results").resolve()  # root containing per-user folders
OUT_DIR = Path("./analysis_outputs").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Analysis knobs
# Run once for each metric
METRIC = "hellinger_dirichlet"  # "hellinger_dirichlet" | "wasserstein_dirichlet"
T = 4  # time index to analyze (must be <= each user's T_max)
N_PERM = 10000  # number of permutations for PERMANOVA
N_BOOT = 1000  # number of bootstrap samples for PERMANOVA R^2 and Wilcoxon CI
SEED = 1337

print("DATA_ROOT:", DATA_ROOT)
print("OUT_DIR:", OUT_DIR)
print("METRIC:", METRIC, "T:", T, "N_PERM:", N_PERM, "N_BOOT:", N_BOOT, "SEED:", SEED)

# =====================
# Imports
# =====================
import logging, json
import numpy as np
import pandas as pd
from pathlib import Path

# Ensure these are importable:
try:
    import experiments_stats as es
    import experiment_wrappers as wr

    print("✅ Imported experiments_stats and experiment_wrappers")
except Exception as e:
    raise RuntimeError(
        "Cannot import experiments_stats/experiment_wrappers. "
        "Place them on sys.path or in the same folder as this notebook."
    ) from e

from pathlib import Path
import json

CANDIDATE_FILES = [
    "alphas_results.json",
    "results_alphas.json",
]


def load_alphas_results_from_folder(user_dir: Path):
    """Try to load a JSON file that contains the dict `alphas_results`.
    Expected structure:
      {
        "path_1": {
          "alphas_by_T": {
             0: {"alpha":[...], "p":[...], "alpha0": <float>, ...},
             1: {...}, ...
          },
          "num_pages": <int>,
          ...
        },
        "path_2": {...},
        ...
      }
    Or wrapped inside {"alphas_results": {...}}.
    """
    for fname in CANDIDATE_FILES:
        f = user_dir / fname
        if f.exists():
            with f.open("r", encoding="utf-8") as fp:
                data = json.load(fp)
            if isinstance(data, dict) and "alphas_results" in data and isinstance(data["alphas_results"], dict):
                return data["alphas_results"]
            return data
    return None


def discover_user_folders(root: Path):
    # Any directory that contains one of the candidate files will be treated as a user folder.
    folders = []
    for p in root.iterdir():
        if p.is_dir():
            for fname in CANDIDATE_FILES:
                if (p / fname).exists():
                    folders.append(p)
                    break
    return sorted(folders)


user_folders = discover_user_folders(DATA_ROOT)
print(f"Found {len(user_folders)} user folder(s).")
if user_folders[:5]:
    print("Sample:", [p.name for p in user_folders[:5]])

users_alphas_results = []
bad = []
for uf in user_folders:
    ar = load_alphas_results_from_folder(uf)
    if ar is None:
        bad.append(uf.name)
    else:
        users_alphas_results.append(ar)

print(f"Loaded {len(users_alphas_results)} user result(s). Skipped: {len(bad)}")
if bad:
    print("Skipped (no JSON found):", bad[:10])
if len(users_alphas_results) == 0:
    raise RuntimeError("No users loaded. Please ensure each user folder contains an 'alphas_results.json'.")

# --- Compatibility shim: coerce alphas_by_T keys from strings to integers for all users ---
for ar in users_alphas_results:
    for path, info in ar.items():
        abt = info.get("alphas_by_T", {})
        # If keys are strings like "0","1",... convert them to ints
        if abt and all(isinstance(k, str) for k in abt.keys()):
            info["alphas_by_T"] = {int(k): v for k, v in abt.items()}

## Run analysis at the chosen time \(T\)
# - Distances to fixed reference (T=0) per user and path
# - Pairwise Wilcoxon with BH correction
# - Repeated-measures PERMANOVA on the vectors themselves (metric-space ANOVA)
import pandas as pd

# 1) Per-user distances dicts (to T=0 reference)
per_user_dist = [wr.distances_to_reference_per_user(ar, T=T, metric=METRIC) for ar in users_alphas_results]

# 2) Wilcoxon across users
df_w = wr.pairwise_wilcoxon_from_users(per_user_dist)

# Save
wilcoxon_csv = OUT_DIR / f"wilcoxon_T{T}_{METRIC}.csv"
df_w.to_csv(wilcoxon_csv, index=False)
print("Saved:", wilcoxon_csv)

# 3) PERMANOVA-RM
for t in range(1, 1 + T):
    perma = wr.permanova_from_users(users_alphas_results, T=t, metric=METRIC,
                                    n_perm=N_PERM, n_boot=N_BOOT, seed=SEED)
    print(f"page{t}: PERMANOVA — F_obs, p_perm, R2_obs, R2_CI:")
    print("    ", perma.F_obs, perma.p_perm, perma.R2_obs, perma.R2_boot)

    with (OUT_DIR / f"permanova_T{t}_{METRIC}.txt").open("w", encoding="utf-8") as f:
        f.write(f"F_obs={perma.F_obs}\\n")
        f.write(f"p_perm={perma.p_perm}\\n")
        f.write(f"R2_obs={perma.R2_obs}\\n")
        f.write(f"R2_CI={perma.R2_boot}\\n")

    print("Saved:", OUT_DIR / f"permanova_T{t}_{METRIC}.txt")
