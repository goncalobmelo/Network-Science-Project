"""Step 5 - The simple "where do people live" view: a link means MORE THAN a fixed number of residents.

This is the easy-to-read companion to the validated network. It shows the same core at
three cutoffs (2,000 / 1,000 / 500 residents).  Node positions are fixed (computed once on
the 500 network) so the panels are directly comparable.

Outputs: tables/threshold_views_2025.csv, figures/threshold_network_2000_2025.png,
         figures/threshold_cutoffs_2025.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from netlib import *

args = parse_args(__doc__)
data, out = prepare(args)
ca, ds = load_factors(data)

M = load_matrix(data, 2025, ca, ds, min_residents=0)
tot, dt = M.sum(1), M.sum(0)
cutoffs = [2000, 1000, 500]


def graph_at(th):
    return to_graph(M > th)


Gs = {t: graph_at(t) for t in cutoffs}
counts = pd.DataFrame([(t, sum(v[0] == "c" for v in G), sum(v[0] == "d" for v in G), G.number_of_edges())
                       for t, G in Gs.items()], columns=["more_than_residents", "countries", "districts", "links"])
counts.to_csv(out / "tables" / "threshold_views_2025.csv", index=False)
print(counts.to_string(index=False))

comm5, cs5 = communities(Gs[500])
G5 = Gs[500]
pos = nx.spring_layout(G5, k=1.6 / np.sqrt(len(G5)), iterations=800, seed=SEED_LAYOUT)
cont = ca.continent.reindex(M.index).fillna("Europe")
CONT_COL = {"Europe": "#4c78a8", "Asia": "#e45756", "Africa": "#54a24b", "America": "#f58518"}

# ------------------------------------------------ single readable figure at 2,000
G = Gs[2000]
pos2 = nx.spring_layout(G, k=2.2 / np.sqrt(len(G)), iterations=600, seed=SEED_LAYOUT)
cn = [v for v in G if v[0] == "c"]
dn = [v for v in G if v[0] == "d"]
fig, ax = plt.subplots(figsize=(15, 12))
nx.draw_networkx_edges(G, pos2, ax=ax, width=0.6, edge_color="#9aa4ad", alpha=0.5)
ax.scatter([pos2[v][0] for v in dn], [pos2[v][1] for v in dn], s=[40 + np.sqrt(dt[v[1]]) * .5 for v in dn],
           marker="s", color="#555", zorder=3)
ax.scatter([pos2[v][0] for v in cn], [pos2[v][1] for v in cn], s=[60 + np.sqrt(tot[v[1]]) * 1.5 for v in cn],
           color=[CONT_COL[cont[v[1]]] for v in cn], edgecolor="k", lw=.6, zorder=4)
for v in cn:
    ax.annotate(v[1], pos2[v], xytext=(0, -11 - np.sqrt(tot[v[1]]) * .012), textcoords="offset points",
                ha="center", fontsize=8, zorder=5)
for v in dn:
    ax.annotate(short(v[1]), pos2[v], xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6.5, color="#333", zorder=5)
ax.axis("off")
ax.set_title("Where do immigrant groups live? Switzerland, 2025\nLink = more than 2,000 residents of that citizenship in the district", fontsize=14)
handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="k", markersize=9, label=k) for k, c in CONT_COL.items()]
handles.append(Line2D([0], [0], marker="s", color="w", markerfacecolor="#555", markersize=9, label="District"))
ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=10,
          title="Circle = country (size = residents)\nSquare = district (size = foreign residents)", title_fontsize=9)
fig.tight_layout()
fig.savefig(out / "figures" / "threshold_network_2000_2025.png", dpi=130)
plt.close(fig)

# ------------------------------------------------ three panels, fixed positions and scale
def bbox(t):
    P = np.array([pos[v] for v in Gs[t]])
    return P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()


bb = {t: bbox(t) for t in cutoffs}
pad = 0.07
widths = [bb[t][1] - bb[t][0] + 2 * pad for t in cutoffs]
H = max(bb[t][3] - bb[t][2] for t in cutoffs) + 2 * pad
figh = 10.5
scale = figh / H * 0.86
fig = plt.figure(figsize=(sum(widths) * scale + 0.6, figh))
gs = gridspec.GridSpec(1, 3, width_ratios=widths, wspace=0.02, left=0.005, right=0.995, top=0.84, bottom=0.17)
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
show_d = ["Bezirk Zürich", "Canton de Genève", "Kanton Basel-Stadt", "Verwaltungskreis Bern-Mittelland",
          "District de Lausanne", "District de Lugano"]


def place_labels(ax, items, fs):
    """Simple label de-overlapping: nudge overlapping text boxes apart."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    ts = [ax.text(x, y - dy, txt, ha="center", va="top", fontsize=fs, fontweight="bold" if bold else "normal", zorder=6,
                  bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75)) for (x, y, txt, bold, dy) in items]
    for it in range(250):
        boxes = [t.get_window_extent(r).expanded(1.05, 1.1) for t in ts]
        moved = False
        for i in range(len(ts)):
            for j in range(i + 1, len(ts)):
                if boxes[i].overlaps(boxes[j]):
                    ci = np.array([(boxes[i].x0 + boxes[i].x1) / 2, (boxes[i].y0 + boxes[i].y1) / 2])
                    cj = np.array([(boxes[j].x0 + boxes[j].x1) / 2, (boxes[j].y0 + boxes[j].y1) / 2])
                    v = ci - cj
                    v = np.array([0., 1.]) if np.linalg.norm(v) < 1e-6 else v / np.linalg.norm(v)
                    for k, sg in ((i, 1), (j, -1)):
                        ts[k].set_position(inv.transform(ax.transData.transform(ts[k].get_position()) + sg * 2.5 * v))
                    moved = True
        if not moved:
            break
        fig.canvas.draw()
    for t, (x, y, txt, bold, dy) in zip(ts, items):
        px, py = t.get_position()
        if np.hypot(px - x, py - y) > 0.06:
            ax.plot([x, px], [y, py], color="#888", lw=.5, zorder=2)


for ax, t in zip(axs, cutoffs):
    G = Gs[t]
    cn = [v for v in G if v[0] == "c"]
    dn = [v for v in G if v[0] == "d"]
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.5, edge_color="#9aa4ad", alpha=0.5)
    ax.scatter([pos[v][0] for v in dn], [pos[v][1] for v in dn], s=[30 + np.sqrt(dt[v[1]]) * .4 for v in dn], marker="s",
               color=[COMM_COLOURS[comm5[v] % 6] for v in dn], edgecolor="#333", lw=.4, zorder=3)
    ax.scatter([pos[v][0] for v in cn], [pos[v][1] for v in cn], s=[50 + np.sqrt(tot[v[1]]) * 1.3 for v in cn],
               color=[COMM_COLOURS[comm5[v] % 6] for v in cn], edgecolor="k", lw=.7, zorder=4)
    x0, x1, y0, y1 = bb[t]
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    items = [(pos[v][0], pos[v][1], v[1], False, 0.025) for v in cn]
    items += [(pos[v][0], pos[v][1], short(v[1]), True, -0.02) for v in dn if v[1] in show_d]
    place_labels(ax, items, 8)
    ax.set_title(f"More than {t:,} residents\n{len(cn)} countries, {len(dn)} districts, {G.number_of_edges()} links", fontsize=15)
fig.suptitle("Where do immigrant groups live? The same network at three cutoffs (Switzerland, 2025)", fontsize=19, y=0.985)
legend = []
for i, s in enumerate(cs5[:5]):
    c_ = sorted([v[1] for v in s if v[0] == "c"], key=lambda c: -tot[c])[:4]
    d_ = [v for v in s if v[0] == "d"]
    legend.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=COMM_COLOURS[i], markeredgecolor="k", markersize=11,
                         label=f"Cluster {i + 1}: {', '.join(c_)} ... + {len(d_)} districts"))
fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.03))
fig.text(0.5, 0.008, "Circle = country (size = residents).  Square = district (size = foreign residents).  Link = more than the cutoff residents.  "
         "Same node positions and scale in all panels.  Colours come from clustering the 500 network.", ha="center", fontsize=10.5, color="#444")
fig.savefig(out / "figures" / "threshold_cutoffs_2025.png", dpi=100)
plt.close(fig)
print("step 5 done")
