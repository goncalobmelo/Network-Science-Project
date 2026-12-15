"""Draw a map of Swiss districts coloured by their cluster.

Inputs:
    results/clusters_2025.csv                               from network.py
    data/boundaries/ggg_2021-LV95/shp/g2b21.shp             BFS generalised district boundaries

The 9 cantons without districts are named differently in the boundary file
("Zug (KT)", "Genève (CT)") and are renamed to match the BFS resident data.

Output:
    results/figures/cluster_map_2025.png
"""
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

shp = gpd.read_file("data/boundaries/ggg_2021-LV95/shp/g2b21.shp")

# rename the 9 single-district cantons to match the BFS data
def fix(name):
    if name.endswith(" (KT)"):
        return "Kanton " + name[:-5]
    if name.endswith(" (CT)"):
        return "Canton de " + name[:-5]
    return name
shp["place"] = shp["BZNAME"].apply(fix)

clusters = pd.read_csv("results/clusters_2025.csv")
clusters = clusters[clusters["type"] == "district"].rename(columns={"node": "place"})

m = shp.merge(clusters, on="place", how="left")
print("districts without cluster:", m["cluster"].isna().sum())   # should be 0

colors = {0: "#66c2a5", 1: "#8da0cb", 2: "#ffd92f", 3: "#fc8d62", 4: "#e78ac3"}
names = {0: "Italian-speaking", 1: "Asylum-origin groups", 2: "International", 3: "French-speaking", 4: "German-speaking"}

fig, ax = plt.subplots(figsize=(12, 8))
for k in names:
    m[m["cluster"] == k].plot(color=colors[k], edgecolor="white", linewidth=0.4, ax=ax)
ax.legend(handles=[Patch(color=colors[k], label=names[k]) for k in names], loc="upper right")
ax.set_axis_off()
ax.set_title("District clusters from the country-district network, 2025")
plt.savefig("results/figures/cluster_map_2025.png", dpi=200, bbox_inches="tight")