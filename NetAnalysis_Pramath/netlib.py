"""Shared helpers for the Swiss immigrant-settlement network project.

Every script imports this module. It holds the data loading, the validated-link
rule (the "over-represented" test), the graph construction and a few small utilities,
so that all scripts use exactly the same definitions.
"""
import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

# ----------------------------------------------------------------- the link rule
ALPHA = 1e-3          # significance level of the hypergeometric test
MIN_RATIO = 1.5       # actual residents must be at least 1.5x the expected number
MIN_COUNT = 5         # and at least 5 residents
MIN_RESIDENTS = 500   # countries need >= 500 residents in Switzerland to enter the network
SEED_LAYOUT = 7       # fixed seeds so figures and communities are reproducible
SEED_COMMUNITY = 3

LANG_COLS = {"German": "official_lang_german",
             "French": "official_lang_french",
             "Italian": "official_lang_italian"}
# CEPII has no language data for these two countries; filled in by hand (documented in the report)
MANUAL_LANG = {"Liechtenstein": "official_lang_german", "Monaco": "official_lang_french"}
LANG_COLOURS = {"German": "#e5c100", "French": "#fc8d62", "Italian": "#66c2a5", "Romansh": "#999999"}
COMM_COLOURS = ["#66c2a5", "#fc8d62", "#8da0cb", "#e5c100", "#a6761d", "#999999"]


# ----------------------------------------------------------------- paths / arguments
def parse_args(description):
    """--data: folder holding bfs_district_years/ and district_factors/ ; --out: results folder."""
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", default=str(here.parents[1]),
                   help="project data folder (default: two levels above this script)")
    p.add_argument("--out", default=str(here.parent / "results"),
                   help="where figures and tables are written (default: ../results)")
    return p.parse_args()


def prepare(args):
    data, out = Path(args.data), Path(args.out)
    needed = [data / "bfs_district_years" / "2025.csv",
              data / "district_factors" / "country_attributes.csv",
              data / "district_factors" / "district_static.csv"]
    missing = [str(f) for f in needed if not f.exists()]
    if missing:
        raise SystemExit("Data not found. Use --data to point at the project data folder.\nMissing: "
                         + "\n  ".join(missing))
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    return data, out


# ----------------------------------------------------------------- data
def load_factors(data):
    ca = pd.read_csv(data / "district_factors" / "country_attributes.csv").set_index("citizenship")
    ds = pd.read_csv(data / "district_factors" / "district_static.csv").set_index("district")
    for country, col in MANUAL_LANG.items():
        if country in ca.index:
            ca.loc[country, col] = 1
    return ca, ds


def load_matrix(data, year, ca, ds, min_residents=MIN_RESIDENTS):
    """Countries x districts table of residents. Foreign citizenships only, 143 districts in a fixed order."""
    foreign = set(ca.index[ca.is_foreign_country == True])          # noqa: E712
    d = pd.read_csv(data / "bfs_district_years" / f"{year}.csv")
    d = d[d.citizenship.isin(foreign)]
    M = d.pivot_table(index="citizenship", columns="place", values="residents",
                      aggfunc="sum", fill_value=0)
    M = M.reindex(columns=ds.index).fillna(0)
    M = M.loc[M.sum(1) >= min_residents]
    return M.astype(int)


# ----------------------------------------------------------------- the validated network
def expected_counts(M):
    """Expected residents if each group were spread in proportion to district size."""
    N = M.values.sum()
    K = M.sum(1).values[:, None]      # residents of each country
    n = M.sum(0).values[None, :]      # foreign residents of each district
    return N, K, n, K * n / N


def validated_links(M, alpha=ALPHA, min_ratio=MIN_RATIO, min_count=MIN_COUNT):
    """Boolean country x district table: True where the country is over-represented.

    A link needs (1) hypergeometric p < alpha, (2) actual >= min_ratio * expected,
    (3) actual >= min_count residents.  Also returns the p-values and the ratios."""
    N, K, n, E = expected_counts(M)
    x = M.values
    p = hypergeom.sf(x - 1, N, K, n)
    ratio = x / E
    A = (p < alpha) & (ratio >= min_ratio) & (x >= min_count)
    wrap = lambda arr: pd.DataFrame(arr, index=M.index, columns=M.columns)
    return wrap(A), wrap(p), wrap(ratio)


def to_graph(A):
    G = nx.Graph()
    for c in A.index:
        G.add_node(("c", c))
    for k in A.columns:
        G.add_node(("d", k))
    ci, dj = np.nonzero(A.values)
    for i, j in zip(ci, dj):
        G.add_edge(("c", A.index[i]), ("d", A.columns[j]))
    G.remove_nodes_from([v for v in list(G) if G.degree(v) == 0])
    return G


def communities(G, seed=SEED_COMMUNITY):
    """Louvain communities, largest first. Returns {node: community index}."""
    cs = sorted(nx.community.louvain_communities(G, seed=seed), key=lambda s: -len(s))
    return {v: i for i, s in enumerate(cs) for v in s}, cs


# ----------------------------------------------------------------- language helpers
def country_flags(index, ca):
    """Boolean arrays: does each country have German / French / Italian as an official language?"""
    return {lang: (ca.loc[index, col].fillna(0).values == 1) for lang, col in LANG_COLS.items()}


def match_matrix(index, ca, district_language):
    """True where a country's official language equals the district's language."""
    f = country_flags(index, ca)
    dl = np.asarray(district_language)
    m = np.zeros((len(index), len(dl)), bool)
    for lang, flag in f.items():
        m |= flag[:, None] & (dl == lang)[None, :]
    return m


def rate_ratio(links, match):
    return links[match].mean() / links[~match].mean()


# ----------------------------------------------------------------- small utilities
def short(name):
    for prefix in ("Bezirk ", "District de la ", "District de l'", "District du ", "District des ",
                   "District de ", "District d'", "Distretto di ", "Verwaltungskreis ",
                   "Wahlkreis ", "Kanton ", "Canton de ", "Region "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def nodf(B):
    """Nestedness (NODF, 0-100) of a binary matrix."""
    B = B.astype(int)

    def part(X):
        r = X.sum(1)
        inter = X @ X.T
        bigger = r[:, None] > r[None, :]
        mask = bigger & (r[None, :] > 0)
        s = (inter / np.maximum(r[None, :], 1))[mask].sum()
        cnt = len(X) * (len(X) - 1) - (bigger & (r[None, :] == 0)).sum()
        return s, cnt

    s1, c1 = part(B)
    s2, c2 = part(B.T)
    return 100 * (s1 + s2) / (c1 + c2)


def degree_preserving_swap(B, rng, iters=20000):
    """Randomise a binary matrix keeping every row and column total (checkerboard swaps)."""
    B = B.copy()
    r, c = np.nonzero(B)
    for _ in range(iters):
        i, j = rng.integers(0, len(r), 2)
        if r[i] == r[j] or c[i] == c[j]:
            continue
        if B[r[i], c[j]] or B[r[j], c[i]]:
            continue
        B[r[i], c[i]] = 0
        B[r[j], c[j]] = 0
        B[r[i], c[j]] = 1
        B[r[j], c[i]] = 1
        c[i], c[j] = c[j], c[i]
    return B


def adjusted_rand(a, b):
    """Adjusted Rand index between two labelings (1 = identical, 0 = no better than chance)."""
    ct = pd.crosstab(pd.Series(a), pd.Series(b)).values.astype(float)
    n = ct.sum()
    c2 = lambda x: x * (x - 1) / 2
    s, sa, sb = c2(ct).sum(), c2(ct.sum(1)).sum(), c2(ct.sum(0)).sum()
    e = sa * sb / c2(n)
    return (s - e) / (0.5 * (sa + sb) - e)
