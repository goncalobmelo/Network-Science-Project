"""Step 1 - Build the validated bipartite network for 2025 and describe it.

Outputs (in results/):
  tables/links_2025.csv, tables/network_properties_2025.json
  figures/bipartite_network_2025.png, figures/network_properties_2025.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from netlib import *

args = parse_args(__doc__)
data, out = prepare(args)
ca, ds = load_factors(data)

M = load_matrix(data, 2025, ca, ds)
A, P, R = validated_links(M)
N, K, n, E = expected_counts(M)

# ---------------------------------------------------------------- link table
rows = []
for i, c in enumerate(A.index):
    for j, k in enumerate(A.columns):
        if A.iat[i, j]:
            rows.append((c, k, int(M.iat[i, j]), round(float(E[i, j]), 1), round(float(R.iat[i, j]), 2), P.iat[i, j]))
links = pd.DataFrame(rows, columns=["country", "district", "residents", "expected", "ratio", "p_value"])
links.to_csv(out / "tables" / "links_2025.csv", index=False)

# ---------------------------------------------------------------- properties
nc, nd = A.shape
n_links = int(A.values.sum())
dc, dd = A.sum(1), A.sum(0)
G = to_graph(A)
comm, cs = communities(G)
modularity = nx.community.modularity(G, cs)
rng = np.random.default_rng(1)
nodf_obs = nodf(A.values)
nodf_null = [nodf(degree_preserving_swap(A.values.astype(int), rng)) for _ in range(10)]
# how stable are the communities? rerun Louvain with 20 different seeds
parts, mods, ncomm = [], [], []
for sd in range(20):
    cm, cl = communities(G, seed=sd)
    parts.append([cm[v] for v in G])
    mods.append(nx.community.modularity(G, cl))
    ncomm.append(len(cl))
aris = [adjusted_rand(parts[i], parts[j]) for i in range(20) for j in range(i + 1, 20)]
props = {
    "countries": nc, "districts": nd, "links": n_links,
    "density": round(n_links / (nc * nd), 4),
    "country_degree_mean": round(float(dc.mean()), 1), "country_degree_median": float(dc.median()),
    "country_degree_max": int(dc.max()),
    "district_degree_mean": round(float(dd.mean()), 1), "district_degree_median": float(dd.median()),
    "district_degree_max": int(dd.max()),
    "top_countries_by_degree": dc.sort_values(ascending=False).head(6).to_dict(),
    "top_districts_by_degree": dd.sort_values(ascending=False).head(6).to_dict(),
    "connected_components": nx.number_connected_components(G),
    "communities": len(cs), "modularity": round(modularity, 3),
    "nodf": round(nodf_obs, 1), "nodf_null_mean": round(float(np.mean(nodf_null)), 1),
    "nodf_null_sd": round(float(np.std(nodf_null)), 2),
    "foreign_residents": int(N),
    "louvain_seeds": 20, "modularity_min": round(min(mods), 3), "modularity_max": round(max(mods), 3),
    "communities_min": min(ncomm), "communities_max": max(ncomm),
    "community_agreement_ari_mean": round(float(np.mean(aris)), 2), "community_agreement_ari_min": round(float(np.min(aris)), 2),
}
(out / "tables" / "network_properties_2025.json").write_text(json.dumps(props, indent=2, ensure_ascii=False))
print(json.dumps(props, indent=2, ensure_ascii=False))

# ---------------------------------------------------------------- figure 1: the network
pos = nx.spring_layout(G, k=1.5 / np.sqrt(len(G)), iterations=700, seed=SEED_LAYOUT)
tot, dt = M.sum(1), M.sum(0)
cn = [v for v in G if v[0] == "c"]
dn = [v for v in G if v[0] == "d"]
fig, ax = plt.subplots(figsize=(15, 12))
nx.draw_networkx_edges(G, pos, ax=ax, width=0.35, edge_color="#9aa4ad", alpha=0.35)
ax.scatter([pos[v][0] for v in dn], [pos[v][1] for v in dn], s=[25 + np.sqrt(dt[v[1]]) * 0.35 for v in dn],
           marker="s", color=[COMM_COLOURS[comm[v] % 6] for v in dn], edgecolor="#333", lw=.4, zorder=3)
ax.scatter([pos[v][0] for v in cn], [pos[v][1] for v in cn], s=[40 + np.sqrt(tot[v[1]]) for v in cn],
           color=[COMM_COLOURS[comm[v] % 6] for v in cn], edgecolor="k", lw=.6, zorder=4)
box = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.7)
for v in sorted(cn, key=lambda v: -tot[v[1]])[:22]:
    ax.annotate(v[1], pos[v], xytext=(0, -9), textcoords="offset points", ha="center", fontsize=8, zorder=6, bbox=box)
for v in sorted(dn, key=lambda v: -G.degree(v))[:6]:
    ax.annotate(short(v[1]), pos[v], xytext=(0, 8), textcoords="offset points", ha="center",
                fontsize=8.5, fontweight="bold", zorder=6, bbox=box)
ax.axis("off")
ax.set_title(f"The validated bipartite network, 2025\nLink = the country is significantly over-represented in the district "
             f"({nc} countries, {nd} districts, {n_links:,} links)", fontsize=14)
ax.legend(handles=[
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#bbb", markeredgecolor="k", markersize=11, label="Circle = country (size = residents)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#bbb", markeredgecolor="#333", markersize=10, label="Square = district (size = foreign residents)"),
    Line2D([0], [0], color="#9aa4ad", lw=2, label="Link = over-represented"),
    Line2D([0], [0], color="w", label="Colour = community found in the network")],
    loc="lower left", frameon=False, fontsize=11)
fig.tight_layout()
fig.savefig(out / "figures" / "bipartite_network_2025.png", dpi=120)
plt.close(fig)

# ---------------------------------------------------------------- figure 2: properties
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
ax[0].hist(dc, bins=range(0, int(dc.max()) + 4, 4), color="#4c78a8")
ax[0].set(title="Countries: how many districts each is linked to", xlabel="links per country", ylabel="number of countries")
ax[1].hist(dd, bins=range(0, int(dd.max()) + 3, 2), color="#555")
ax[1].set(title="Districts: how many countries each is linked to", xlabel="links per district", ylabel="number of districts")
order_c, order_d = dc.sort_values(ascending=False).index, dd.sort_values(ascending=False).index
ax[2].imshow(A.loc[order_c, order_d].values, aspect="auto", cmap="Greys", interpolation="nearest")
ax[2].set(title="Link matrix, sorted by number of links", xlabel="districts (most linked first)", ylabel="countries (most linked first)")
fig.tight_layout()
fig.savefig(out / "figures" / "network_properties_2025.png", dpi=110)
plt.close(fig)
print("step 1 done")
