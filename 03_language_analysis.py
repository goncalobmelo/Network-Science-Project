"""Step 3 - Factor 1: language.

Question: is a country-district link more likely when the country's official language is the
district's main language (2000 census)?

Outputs: tables/language_*.csv/json, figures/language_test_2025.png,
         figures/language_regions_heatmap_2025.png, figures/language_network_2025.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from netlib import *

args = parse_args(__doc__)
data, out = prepare(args)
ca, ds = load_factors(data)
rng = np.random.default_rng(0)

# ------------------------------------------------ 2025: the main test
M = load_matrix(data, 2025, ca, ds)
A, _, _ = validated_links(M)
a = A.values
dl = ds.loc[A.columns, "dominant_language_2000"].values
Mt = match_matrix(A.index, ca, dl)

p_match, p_other = a[Mt].mean(), a[~Mt].mean()
ratio = p_match / p_other
null = np.array([rate_ratio(a, match_matrix(A.index, ca, rng.permutation(dl))) for _ in range(2000)])
summary = {
    "pairs_match": int(Mt.sum()), "pairs_no_match": int((~Mt).sum()),
    "links_match": int(a[Mt].sum()), "links_no_match": int(a[~Mt].sum()),
    "link_rate_match": round(p_match, 3), "link_rate_no_match": round(p_other, 3),
    "rate_ratio": round(ratio, 2),
    "permutation_null_mean": round(null.mean(), 2), "permutation_null_95th": round(float(np.percentile(null, 95)), 2),
    "permutation_p": float((null >= ratio).mean()),
    "share_of_links_that_match": round(a[Mt].sum() / a.sum(), 3),
    "share_of_pairs_that_match": round(Mt.mean(), 3),
}

# within-country comparison (only countries with a Swiss official language)
flags = country_flags(A.index, ca)
has_lang = flags["German"] | flags["French"] | flags["Italian"]
rows = []
for i, c in enumerate(A.index):
    if has_lang[i] and Mt[i].any() and (~Mt[i]).any():
        rows.append((c, a[i][Mt[i]].mean(), a[i][~Mt[i]].mean(), int(Mt[i].sum())))
W = pd.DataFrame(rows, columns=["country", "rate_in_matching_districts", "rate_in_other_districts", "n_matching_districts"]).set_index("country")
W.round(3).to_csv(out / "tables" / "language_within_country_2025.csv")
summary["countries_with_swiss_language"] = len(W)
summary["countries_with_more_links_where_language_matches"] = int((W.rate_in_matching_districts > W.rate_in_other_districts).sum())

# by year
yrs = []
for y in range(2010, 2026):
    Ay, _, _ = validated_links(load_matrix(data, y, ca, ds))
    m = match_matrix(Ay.index, ca, ds.loc[Ay.columns, "dominant_language_2000"].values)
    yrs.append((y, Ay.values[m].mean(), Ay.values[~m].mean(), rate_ratio(Ay.values, m)))
Y = pd.DataFrame(yrs, columns=["year", "rate_match", "rate_no_match", "ratio"]).round(3)
Y.to_csv(out / "tables" / "language_by_year.csv", index=False)
summary["ratio_min_over_years"], summary["ratio_max_over_years"] = float(Y.ratio.min()), float(Y.ratio.max())

# ------------------------------------------------ where each group lives, by language region
reg = pd.Series(dl, index=A.columns)
regions = ["German", "French", "Italian"]
Mr = pd.concat({r: M.loc[:, reg == r].sum(1) for r in regions}, axis=1)
share_all = Mr.sum(0) / Mr.values.sum()
LQ = Mr.div(Mr.sum(1), axis=0).div(share_all, axis=1)
LQ.round(2).to_csv(out / "tables" / "language_region_ratios_2025.csv")
summary["share_of_foreign_residents_by_region"] = share_all.round(3).to_dict()
top = M.sum(1).sort_values(ascending=False).index[:30]
H = LQ.loc[top]
H = H.assign(b=H.values.argmax(1), v=H.max(1)).sort_values(["b", "v"], ascending=[True, False]).drop(columns=["b", "v"])
fig, ax = plt.subplots(figsize=(6.2, 9.5))
im = ax.imshow(np.log2(H.values), cmap="RdBu_r", norm=TwoSlopeNorm(0, -1.6, 1.6), aspect="auto")
ticks = []
for c in H.index:
    tag = "".join(l[0] for l in regions if flags[l][list(A.index).index(c)])
    ticks.append(c + (f"  [{tag}]" if tag else ""))
ax.set_yticks(range(len(H)))
ax.set_yticklabels(ticks, fontsize=9)
ax.set_xticks(range(3))
ax.set_xticklabels(["German-\nspeaking\ndistricts", "French-\nspeaking\ndistricts", "Italian-\nspeaking\ndistricts"], fontsize=10)
ax.xaxis.tick_top()
for i in range(H.shape[0]):
    for j in range(3):
        ax.text(j, i, f"{H.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
ax.set_title("Where each group lives by language region, 2025\nnumber = times more (or less) than expected\n"
             "[G/F/I] = official language German/French/Italian", fontsize=9.5, pad=62)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="log2 of ratio (red = over-represented, blue = under)")
fig.tight_layout()
fig.savefig(out / "figures" / "language_regions_heatmap_2025.png", dpi=120)
plt.close(fig)

# ------------------------------------------------ figure: the test (three panels)
fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1, 1.35, 1]})
ax[0].bar(["Language\nmatches", "Language\ndoes not match"], [p_match, p_other], color=["#1D9E75", "#aaa"])
for i, (v, k) in enumerate(((p_match, Mt.sum()), (p_other, (~Mt).sum()))):
    ax[0].text(i, v + 0.005, f"{v:.1%}\n({k:,} pairs)", ha="center", fontsize=10)
ax[0].set_ylabel("share of country-district pairs that have a link")
ax[0].set_ylim(0, max(p_match, p_other) * 1.3)
ax[0].set_title(f"All pairs, 2025\nlink {ratio:.1f}x more likely when language matches", fontsize=11)
Ws = W.sort_values("rate_in_matching_districts")
for k, (c, r) in enumerate(Ws.iterrows()):
    ax[1].plot([r.rate_in_other_districts, r.rate_in_matching_districts], [k, k], color="#bbb", lw=1.5, zorder=1)
    ax[1].scatter(r.rate_in_other_districts, k, color="#888", s=30, zorder=2)
    ax[1].scatter(r.rate_in_matching_districts, k, color="#1D9E75", s=36, zorder=3)
ax[1].set_yticks(range(len(Ws)))
ax[1].set_yticklabels(Ws.index, fontsize=8)
ax[1].set_xlabel("share of districts with a link")
ax[1].legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor="#1D9E75", markersize=8, label="districts speaking its language"),
                      Line2D([0], [0], marker="o", color="w", markerfacecolor="#888", markersize=7, label="other districts")],
             frameon=False, fontsize=9, loc="lower right")
ax[1].set_title(f"Within each country with a Swiss official language\n({summary['countries_with_more_links_where_language_matches']} of {len(W)} "
                "have more links where their language is spoken)", fontsize=11)
ax[2].plot(Y.year, Y.ratio, marker="o", color="#1D9E75")
ax[2].axhline(1, color="k", ls="--", lw=.8)
ax[2].set_ylim(0, Y.ratio.max() * 1.25)
ax[2].set_title("Same ratio in every year, 2010-2025", fontsize=11)
ax[2].set_ylabel("link rate (match) / link rate (no match)")
fig.tight_layout()
fig.savefig(out / "figures" / "language_test_2025.png", dpi=120)
plt.close(fig)

# ------------------------------------------------ figure: network with language-matching links highlighted
G = to_graph(A)
Gm = {}
for i, c in enumerate(A.index):
    for j, k in enumerate(A.columns):
        if a[i, j]:
            Gm[(("c", c), ("d", k))] = bool(Mt[i, j])
pos = nx.spring_layout(G, k=1.5 / np.sqrt(len(G)), iterations=700, seed=SEED_LAYOUT)
tot, dt = M.sum(1), M.sum(0)
cn = [v for v in G if v[0] == "c"]
dn = [v for v in G if v[0] == "d"]
idx = {c: i for i, c in enumerate(A.index)}
fig, ax = plt.subplots(figsize=(15, 12))
for (u, v), m in Gm.items():
    if not m:
        ax.plot(*zip(pos[u], pos[v]), color="#c9ced3", lw=.35, alpha=.55, zorder=1)
for (u, v), m in Gm.items():
    if m:
        ax.plot(*zip(pos[u], pos[v]), color="#0a7a5a", lw=1.1, alpha=.9, zorder=2)
ax.scatter([pos[v][0] for v in dn], [pos[v][1] for v in dn], s=[30 + np.sqrt(dt[v[1]]) * .4 for v in dn], marker="s",
           color=[LANG_COLOURS[reg[v[1]]] for v in dn], edgecolor="#333", lw=.4, zorder=3)
ax.scatter([pos[v][0] for v in cn], [pos[v][1] for v in cn], s=[40 + np.sqrt(tot[v[1]]) for v in cn],
           color=["#0a7a5a" if has_lang[idx[v[1]]] else "white" for v in cn], edgecolor="k", lw=.7, zorder=4)
for v in sorted(cn, key=lambda v: -tot[v[1]])[:24]:
    ax.annotate(v[1], pos[v], xytext=(0, -9), textcoords="offset points", ha="center", fontsize=8, zorder=6,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.7))
ax.axis("off")
ax.set_title(f"Where language explains a link (2025): {summary['links_match']} of {int(a.sum())} links "
             f"({summary['share_of_links_that_match']:.0%}) join a country to a district that speaks its language", fontsize=13)
handles = [Line2D([0], [0], color="#0a7a5a", lw=2.5, label="link where language matches"),
           Line2D([0], [0], color="#c9ced3", lw=2, label="link where it does not"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor="#0a7a5a", markeredgecolor="k", markersize=10, label="country with a Swiss official language"),
           Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="k", markersize=10, label="country without one")]
handles += [Line2D([0], [0], marker="s", color="w", markerfacecolor=c, markeredgecolor="#333", markersize=9, label=f"{k}-speaking district")
            for k, c in LANG_COLOURS.items() if k != "Romansh"]
ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(out / "figures" / "language_network_2025.png", dpi=110)
plt.close(fig)

# ------------------------------------------------ communities versus district language
comm, cs = communities(G)
rows = []
for i, s in enumerate(cs):
    d_ = [v[1] for v in s if v[0] == "d"]
    c_ = sorted([v[1] for v in s if v[0] == "c"], key=lambda c: -tot[c])
    if d_:
        counts = reg[d_].value_counts().to_dict()
        rows.append((i + 1, len(d_), len(c_), "; ".join(f"{k} {v}" for k, v in counts.items()), ", ".join(c_[:5])))
CL = pd.DataFrame(rows, columns=["community", "districts", "countries", "district_languages", "largest_countries"])
CL.to_csv(out / "tables" / "communities_vs_language_2025.csv", index=False)
print(CL.to_string(index=False))

(out / "tables" / "language_summary_2025.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print(W.round(2).to_string())
print("step 3 done")
