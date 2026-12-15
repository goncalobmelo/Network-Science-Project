"""Step 6 - Worked examples used in the slides.

(a) the over-representation test for a few country/district pairs (2025 and 2010)
(b) the "projection" idea: which countries share the most districts with a given country

Outputs: tables/worked_examples.csv, tables/similar_countries_2025.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from netlib import *

args = parse_args(__doc__)
data, out = prepare(args)
ca, ds = load_factors(data)

pairs = [("Germany", "Bezirk Zürich"), ("Germany", "District de Lausanne"),
         ("Portugal", "Bezirk Zürich"), ("Portugal", "District de Lausanne")]
rows = []
for year in (2025, 2010):
    M = load_matrix(data, year, ca, ds, min_residents=0)
    N = M.values.sum()
    for c, k in pairs:
        K, n, x = M.loc[c].sum(), M[k].sum(), M.loc[c, k]
        e = K * n / N
        rows.append((year, c, k, int(N), int(K), int(n), round(K / N, 4), round(e), int(x), round(x / e, 2), hypergeom.sf(x - 1, N, K, n)))
W = pd.DataFrame(rows, columns=["year", "country", "district", "foreign_residents_total", "country_total", "district_foreign_total",
                                "country_share", "expected", "actual", "ratio", "p_value"])
W.to_csv(out / "tables" / "worked_examples.csv", index=False)
print(W.to_string(index=False))

M = load_matrix(data, 2025, ca, ds)
A, _, _ = validated_links(M)
a = A.values.astype(int)
shared = a @ a.T
deg = a.sum(1)
J = shared / (deg[:, None] + deg[None, :] - shared)
rows = []
for c in ("Portugal", "Germany", "Italy", "Kosovo", "India"):
    i = list(A.index).index(c)
    for j in np.argsort(-J[i]):
        if j != i and len(rows) < 100 and sum(r[0] == c for r in rows) < 4:
            rows.append((c, int(deg[i]), A.index[j], int(shared[i, j]), round(float(J[i, j]), 2)))
S = pd.DataFrame(rows, columns=["country", "its_districts", "similar_country", "districts_shared", "similarity"])
S.to_csv(out / "tables" / "similar_countries_2025.csv", index=False)
print(S.to_string(index=False))
print("step 6 done")
