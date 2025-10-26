# =====================
# Config
# =====================
from pathlib import Path

# Root folder containing one subfolder per user (each user_* folder has page/test files)
USER_DIR = Path("./final_results/final_results").resolve()

# Hyperparameters
delta = 0.707
beta = 5
c_page = 1.41
c_test = 0.5
lam_min = 0.2
lam_max = 4.0

# =====================
# Fixed GLOBAL genre list (order is authoritative)
# =====================
import re, json, statistics
from typing import Dict, List, Any

GLOBAL_GENRES_SOURCE = {
    "genres": [
        {"id": 28, "name": "Action", "freq": 0.05373286},
        {"id": 12, "name": "Adventure", "freq": 0.03001734},
        {"id": 16, "name": "Animation", "freq": 0.02565133},
        {"id": 35, "name": "Comedy", "freq": 0.12842846},
        {"id": 80, "name": "Crime", "freq": 0.03875625},
        {"id": 99, "name": "Documentary", "freq": 0.05201225},
        {"id": 18, "name": "Drama", "freq": 0.18989135},
        {"id": 10751, "name": "Family", "freq": 0.03934491},
        {"id": 14, "name": "Fantasy", "freq": 0.02139565},
        {"id": 36, "name": "History", "freq": 0.02511174},
        {"id": 27, "name": "Horror", "freq": 0.04806548},
        {"id": 10402, "name": "Music", "freq": 0.00588363},
        {"id": 9648, "name": "Mystery", "freq": 0.02230676},
        {"id": 10749, "name": "Romance", "freq": 0.05761078},
        {"id": 878, "name": "Science Fiction", "freq": 0.02726238},
        {"id": 10770, "name": "TV Movie", "freq": 0.00108326},
        {"id": 53, "name": "Thriller", "freq": 0.06567441},
        {"id": 10752, "name": "War", "freq": 0.01291267},
        {"id": 37, "name": "Western", "freq": 0.00942338}
    ]
}

# Authoritative, lowercased global names in fixed order
GLOBAL_GENRES = [g["name"].strip().lower() for g in GLOBAL_GENRES_SOURCE["genres"]]
GI_GLOBAL = {g: i for i, g in enumerate(GLOBAL_GENRES)}
# TMDB id -> canonical name for tmdb_genres that are numeric
ID2NAME = {g["id"]: g["name"].strip().lower() for g in GLOBAL_GENRES_SOURCE["genres"]}

# --- Normalized prior vector m ---
genre_freqs = [g["freq"] for g in GLOBAL_GENRES_SOURCE["genres"]]
total_freq = sum(genre_freqs)
GLOBAL_GENRE_PRIOR_M = [f / total_freq for f in genre_freqs]


# =====================
# Canonicalization (tmdb_genres-only)
# =====================
def canonicalize_genre_to_global(name: str) -> str:
    if not name:
        return ""
    g = name.strip().lower()
    g = re.sub(r'[^a-z0-9 ]+', ' ', g)
    g = re.sub(r'\s+', ' ', g).strip()

    synonyms = {
        "sci fi": "science fiction",
        "scifi": "science fiction",
        "sciencefiction": "science fiction",
        "sci": "science fiction",
        "children": "family",
        "kids": "family",
        "musical": "music",
        "historical": "history",
        "thrillers": "thriller",
        "dramas": "drama",
        "adventures": "adventure",
        "tv": "tv movie",
        "television movie": "tv movie",
    }
    if g in synonyms:
        g = synonyms[g]

    if g in GI_GLOBAL:
        return g

    # plural → singular fallback
    if g.endswith("s"):
        cand = g[:-1]
        if cand in GI_GLOBAL:
            return cand
    return ""


def extract_genres_from_item(it: Dict[str, Any]) -> List[str]:
    """
    Use ONLY tmdb_genres. Accepts:
      - list of names: ["Action","Comedy",...]
      - list of ids:   [28, 35, ...]
      - pipe string:   "Action|Comedy"
      - stringified list: "['Action','Comedy']"
    Returns canonicalized names restricted to GLOBAL_GENRES, de-duped in order.
    """
    val = it.get("tmdb_genres", None)
    if not val:
        return []

    # Parse into tokens
    if isinstance(val, list):
        tokens = val
    elif isinstance(val, str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            s = s.strip("[]").replace("'", "").replace('"', "")
            tokens = [x.strip() for x in s.split(",") if x.strip()]
        elif "|" in s:
            tokens = [x.strip() for x in s.split("|") if x.strip()]
        else:
            tokens = [s]
    else:
        tokens = []

    norm_names: List[str] = []
    for t in tokens:
        if isinstance(t, (int, float)) or (isinstance(t, str) and t.isdigit()):
            try:
                tid = int(t)
            except Exception:
                tid = None
            name = ID2NAME.get(tid, "") if tid is not None else ""
        else:
            name = str(t).strip().lower()

        mapped = canonicalize_genre_to_global(name)
        if mapped:
            norm_names.append(mapped)

    # de-dupe, preserve order
    seen, out = set(), []
    for g in norm_names:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return out


# =====================
# Loaders
# =====================
def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _find_first(globs, base: Path):
    for pat in globs:
        for p in sorted(base.glob(pat)):
            return p
    return None


def canonicalize_path_key(stem: str) -> str:
    """Return 'path_N' from filenames like 'path_N_parsed_with_genres'."""
    if not isinstance(stem, str):
        return stem
    m = re.search(r'(path_\d+)', stem)
    return m.group(1) if m else stem


def extract_rating_from_item(item: Dict[str, Any]):
    for k in ["user_rating", "rating", "score", "userScore", "final_rating", "simulated_rating"]:
        v = item.get(k, None)
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            try:
                return float(v)
            except Exception:
                pass
    return None


def load_initial_batch(user_dir: Path):
    p = _find_first(["_initial_persona_movies.json", "initial_persona*.json", "*initial_persona*.json"], user_dir)
    if p is None:
        return []
    blob = _read_json(p)
    if isinstance(blob, list):
        return blob
    if isinstance(blob, dict):
        for k in ["movies", "items", "data", "list"]:
            if k in blob and isinstance(blob[k], list):
                return blob[k]
    return []


def load_path_pages(user_dir: Path):
    """
    Returns: { 'path_N': [ [items page1], [items page2], ... ], ... }
    If items only have 'genres', we mirror it to 'tmdb_genres' so the extractor works.
    """
    out = {}
    for p in sorted(user_dir.glob("path*parsed*with*genres*.json")):
        blob = _read_json(p)
        pages = []
        if isinstance(blob, list) and all(isinstance(x, dict) for x in blob):
            for page_entry in blob:
                if "simulated_ratings" in page_entry and isinstance(page_entry["simulated_ratings"], list):
                    for it in page_entry["simulated_ratings"]:
                        if "tmdb_genres" not in it and "genres" in it and isinstance(it["genres"], list):
                            it["tmdb_genres"] = it["genres"]
                    pages.append(page_entry["simulated_ratings"])
        elif isinstance(blob, dict):
            for k in ["pages", "steps", "batches", "rounds"]:
                if k in blob and isinstance(blob[k], list):
                    for pg in blob[k]:
                        if isinstance(pg, dict) and "simulated_ratings" in pg:
                            for it in pg["simulated_ratings"]:
                                if "tmdb_genres" not in it and "genres" in it and isinstance(it["genres"], list):
                                    it["tmdb_genres"] = it["genres"]
                            pages.append(pg["simulated_ratings"])
                        elif isinstance(pg, list):
                            for it in pg:
                                if "tmdb_genres" not in it and "genres" in it and isinstance(it["genres"], list):
                                    it["tmdb_genres"] = it["genres"]
                            pages.append(pg)
        if pages:
            out[canonicalize_path_key(p.stem)] = pages
    return out


def load_test_ratings_with_genres(user_dir: Path):
    """
    Merge final test summary with test movie metadata.
    Writes canonicalized genres back into 'tmdb_genres'.
    Returns { 'path_N': { 1: [items...], 2: [...], ... }, ... }
    """
    base = Path(user_dir)
    final_path = _find_first(["final_test_summary*.json", "*final*test*summary*.json", "_final_test_summary.json"],
                             base)
    out = {}
    if final_path is None:
        return out
    blob = _read_json(final_path)

    test_movies_path = _find_first(["_test_movies.json", "test_movies*.json"], base)
    title2genres = {}
    if test_movies_path and test_movies_path.exists():
        for m in _read_json(test_movies_path):
            title = (m.get("title") or "").strip()
            if not title:
                continue
            g = extract_genres_from_item(m)  # tmdb_genres-only
            title2genres[title] = g

    if isinstance(blob, dict):
        tmp = {}
        for path_key, value in blob.items():
            canon = canonicalize_path_key(path_key)
            per_T = {}
            if isinstance(value, list):
                for t_idx, inner in enumerate(value, start=1):
                    items = []
                    if isinstance(inner, list):
                        for item in inner:
                            title = (item.get("title") or "").strip()
                            g = title2genres.get(title, [])
                            new_item = dict(item)
                            new_item["tmdb_genres"] = g
                            items.append(new_item)
                    per_T[t_idx] = items
            tmp[canon] = per_T
        return tmp
    return out


def collect_all_ratings(init_batch, path_pages, test_by_path_T):
    vals = []
    for it in init_batch:
        r = extract_rating_from_item(it)
        if r is not None: vals.append(r)
    for pages in path_pages.values():
        for page in pages:
            for it in page:
                r = extract_rating_from_item(it)
                if r is not None: vals.append(r)
    for perT in test_by_path_T.values():
        if isinstance(perT, dict):
            for items in perT.values():
                for it in items:
                    r = extract_rating_from_item(it)
                    if r is not None: vals.append(r)
        elif isinstance(perT, list):
            for it in perT:
                r = extract_rating_from_item(it)
                if r is not None: vals.append(r)
    return vals


# =====================
# Math for S_m, κ, s(page/test), α(T)
# =====================
def user_median_rating(ratings: List[float]) -> float:
    return float(statistics.median(ratings)) if ratings else 2.5


def kappa(r: float, med: float, eps: float = 1e-6) -> float:
    denom = med if med and med > 0 else eps
    return abs(r - med) / denom


def S_m_vector(genres_g: List[str], rating: float, med_u: float, gi: Dict[str, int]) -> List[float]:
    G = len(gi)
    vec = [0.0] * G
    if rating is None:
        return vec

    denom = med_u if (med_u and med_u > 0) else 1e-6
    d_m = abs(rating - med_u) / denom

    idx_g = [gi[g] for g in (genres_g or []) if g in gi]
    if not idx_g:
        return vec

    if rating > med_u:
        w = d_m / len(idx_g)
        for j in idx_g:
            vec[j] += w
    elif rating < med_u:
        comp_idx = [j for j in range(G) if j not in idx_g]
        if comp_idx:
            w = d_m / len(comp_idx)
            for j in comp_idx:
                vec[j] += w
    return vec


def compute_page_s(B_page: List[Dict[str, Any]], med_u: float, gi: Dict[str, int], lambda_t: float):
    accum = [0.0] * len(gi)
    K_t = 0.0
    for it in B_page:
        r = extract_rating_from_item(it)
        g = extract_genres_from_item(it)
        vec = S_m_vector(g, r, med_u, gi)
        for i in range(len(accum)):
            accum[i] += vec[i]
        if r is not None:
            # With S_m_vector defined above, sum(|vec|) equals kappa(r, med_u)
            K_t += kappa(r, med_u)
    s_t = [lambda_t * x for x in accum]
    return s_t, K_t, sum(s_t)


def choose_lambda_match_discount(delta: float, alpha0_prev: float, K_t: float,
                                 c: float, lam_min: float, lam_max: float) -> float:
    if K_t <= 0.0:
        return lam_min
    lam = c * (1.0 - delta) * alpha0_prev / K_t
    return max(lam_min, min(lam, lam_max))


# =====================
# Compute alphas for one user folder
# =====================
def compute_alphas_for_user(user_path: Path) -> Dict[str, Any]:
    gi = GI_GLOBAL
    G = len(GLOBAL_GENRES)
    m = GLOBAL_GENRE_PRIOR_M

    init_batch = load_initial_batch(user_path)
    path_pages = load_path_pages(user_path)
    test_by_path_T = load_test_ratings_with_genres(user_path)

    # user-level median for κ
    med_u = user_median_rating(collect_all_ratings(init_batch, path_pages, test_by_path_T))

    # s^(0) from initial persona
    K0 = 0.0
    accum0 = [0.0] * G
    for it in init_batch:
        r = extract_rating_from_item(it)
        if r is not None:
            K0 += kappa(r, med_u)
        g = extract_genres_from_item(it)
        vec = S_m_vector(g, r, med_u, gi)
        for i in range(G):
            accum0[i] += vec[i]
    lam0 = 1.0
    s0_vec = [lam0 * x for x in accum0]

    alpha0_vec = [(beta * m[i]) + s0_vec[i] for i in range(G)]
    alpha0_after_init = sum(alpha0_vec)

    alphas_results = {}
    for path_key, pages in path_pages.items():
        T_max = len(pages)
        s_t_list, K_t_list, lam_t_list = [], [], []

        alpha0_seq = [alpha0_after_init]
        alpha0_prev = alpha0_after_init

        # page-level signals
        for page in pages:
            K_t = sum(
                kappa(extract_rating_from_item(it), med_u)
                for it in page
                if extract_rating_from_item(it) is not None
            )
            lam_t = choose_lambda_match_discount(delta=delta, alpha0_prev=alpha0_prev, K_t=K_t,
                                                 c=c_page, lam_min=lam_min, lam_max=lam_max)
            s_t, _, page_mass = compute_page_s(page, med_u, gi, lam_t)
            s_t_list.append(s_t);
            K_t_list.append(K_t);
            lam_t_list.append(lam_t)

            alpha0_prev = delta * alpha0_prev + page_mass
            alpha0_seq.append(alpha0_prev)

        # test signals
        perT = test_by_path_T.get(path_key, {})
        s_test_by_T = {}
        for T in range(0, T_max + 1):
            test_items = perT.get(T, [])
            if test_items:
                alpha0_prev_for_T = beta if T == 0 else alpha0_seq[T]
                K_test_T = sum(
                    kappa(extract_rating_from_item(it), med_u)
                    for it in test_items
                    if extract_rating_from_item(it) is not None
                )
                lam_test_T = 1.0
                s_test_T, _, _ = compute_page_s(test_items, med_u, gi, lam_test_T)
            else:
                lam_test_T, s_test_T = 0.0, [0.0] * G
            s_test_by_T[T] = {
                "s": s_test_T,
                "lambda_test": lam_test_T,
                "test_mass": sum(s_test_T)
            }

        # α^(T), p^(T)
        alphas_by_T = {}
        for T in range(0, T_max + 1):
            # This implements δ^T * (β*m + s^(0))
            first = [alpha0_vec[i] * (delta ** T) for i in range(G)]

            # accumulate page signals
            accum = [0.0] * G
            for t in range(1, T + 1):
                wt = delta ** (T - t)
                st = s_t_list[t - 1]
                for i in range(G):
                    accum[i] += wt * st[i]
            # add test signal
            s_test_T = s_test_by_T[T]["s"]
            a = [first[i] + accum[i] + s_test_T[i] for i in range(G)]
            a0 = sum(a)
            p = [x / a0 for x in a] if a0 > 0 else [0.0] * G

            alphas_by_T[T] = {
                "alpha": a,
                "alpha0": a0,
                "p": p,
                "lambda_test": s_test_by_T[T]["lambda_test"],
                "test_mass": s_test_by_T[T]["test_mass"]
            }

        alphas_results[path_key] = {
            "alphas_by_T": alphas_by_T,
            "num_pages": T_max,
            "lam_t_list": lam_t_list,
            "K_t_list": K_t_list
        }

    return alphas_results


# =====================
# Batch over all users: write alphas_results.json
# =====================
all_users = [p for p in USER_DIR.iterdir() if p.is_dir()]
for up in sorted(all_users):
    ar = compute_alphas_for_user(up)
    with (up / "alphas_results.json").open("w", encoding="utf-8") as f:
        json.dump({"alphas_results": ar}, f, ensure_ascii=False, indent=2)

print("Done. Wrote alphas_results.json for", len(all_users), "user(s).")
