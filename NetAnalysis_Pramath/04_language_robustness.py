"""Step 4 - Robustness: does the language effect survive if "district language" is defined
by the canton's legally fixed official language instead of the 2000 census?

This answers the worry "is district language just a consequence of who lives there?".
Outputs: tables/language_robustness_2025.csv
"""
import numpy as np
import pandas as pd

from netlib import *

args = parse_args(__doc__)
data, out = prepare(args)
ca, ds = load_factors(data)
rng = np.random.default_rng(0)

M = load_matrix(data, 2025, ca, ds)
A, _, _ = validated_links(M)
a = A.values
flags = country_flags(A.index, ca)

OFFICIAL = {"German": ["ZH", "LU", "UR", "SZ", "OW", "NW", "GL", "ZG", "SO", "BS", "BL", "SH", "AR", "AI", "SG", "AG", "TG"],
            "French": ["GE", "VD", "NE", "JU"], "Italian": ["TI"]}
BILINGUAL = {"BE": ["German", "French"], "FR": ["French", "German"], "VS": ["French", "German"], "GR": ["German", "Italian"]}
canton = ds.loc[A.columns, "canton_abbr"].values


def langs(c):
    for lang, cs in OFFICIAL.items():
        if c in cs:
            return {lang}
    return set(BILINGUAL[c])


L = [langs(c) for c in canton]


def match_from(Lsubset):
    m = np.zeros((A.shape[0], len(Lsubset)), bool)
    for j, ls in enumerate(Lsubset):
        for lang in ls:
            m[:, j] |= flags[lang]
    return m


single = np.array([len(ls) == 1 for ls in L])
rows = []
# (a) original census definition
Mt = match_matrix(A.index, ca, ds.loc[A.columns, "dominant_language_2000"].values)
rows.append(("Census main language (2000)", int(len(single)), a[Mt].mean(), a[~Mt].mean()))
# (b) canton official language, single-language cantons only
m_b = match_from([L[j] for j in np.where(single)[0]])
a_b = a[:, single]
rows.append(("Canton official language, single-language cantons only", int(single.sum()), a_b[m_b].mean(), a_b[~m_b].mean()))
# (c) canton official language, bilingual cantons count as a match for either language
m_c = match_from(L)
rows.append(("Canton official language, bilingual cantons match either", len(L), a[m_c].mean(), a[~m_c].mean()))
R = pd.DataFrame(rows, columns=["definition_of_district_language", "districts_used", "link_rate_match", "link_rate_no_match"])
R["ratio"] = R.link_rate_match / R.link_rate_no_match

# permutation test for (b): shuffle the cantons' languages among the districts
idx = np.where(single)[0]
obs = a_b[m_b].mean() / a_b[~m_b].mean()
null = []
for _ in range(1000):
    perm = rng.permutation(len(idx))
    mm = match_from([L[idx[p]] for p in perm])
    null.append(a_b[mm].mean() / a_b[~mm].mean())
null = np.array(null)
R["permutation_null_mean"] = [np.nan, null.mean(), np.nan]
R["permutation_p"] = [np.nan, (null >= obs).mean(), np.nan]

# within-country check on (b)
has = flags["German"] | flags["French"] | flags["Italian"]
better = total = 0
for i in range(A.shape[0]):
    if has[i] and m_b[i].any() and (~m_b[i]).any():
        total += 1
        better += a_b[i][m_b[i]].mean() > a_b[i][~m_b[i]].mean()
R["within_country_more_links_where_language_matches"] = ["", f"{better} of {total}", ""]
R.round(3).to_csv(out / "tables" / "language_robustness_2025.csv", index=False)
print(R.round(3).to_string(index=False))

# how foreign is each language region? (2010 shares) - why district language is not driven by migrants
d10 = pd.read_csv(data / "bfs_district_years" / "2010.csv")
t = d10[d10.citizenship == "Citizenship - total"].set_index("place").residents
s = d10[d10.citizenship == "Switzerland"].set_index("place").residents
foreign_share = (1 - s / t).reindex(ds.index)
print("foreign share of residents (2010) by district language:",
      ds.assign(f=foreign_share).groupby("dominant_language_2000").f.mean().round(2).to_dict())
print("step 4 done")
