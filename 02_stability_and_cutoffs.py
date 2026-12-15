"""Step 2 - Is the network stable over time, and how strict is the significance cutoff?

Outputs: tables/network_by_year.csv, tables/cutoff_sensitivity_2025.csv, figures/stability_by_year.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from netlib import *

args = parse_args(__doc__)
data, out = prepare(args)
ca, ds = load_factors(data)

# ------------------------------------------------ one validated network per year, 2010-2025
rows, prev = [], None
for year in range(2010, 2026):
    A, _, _ = validated_links(load_matrix(data, year, ca, ds))
    ci, dj = np.nonzero(A.values)
    links = {(A.index[i], A.columns[j]) for i, j in zip(ci, dj)}
    jac = len(links & prev) / len(links | prev) if prev is not None else np.nan
    rows.append((year, A.shape[0], len(links), round(len(links) / A.size, 4), round(jac, 3)))
    prev = links
by_year = pd.DataFrame(rows, columns=["year", "countries", "links", "density", "overlap_with_previous_year"])
by_year.to_csv(out / "tables" / "network_by_year.csv", index=False)
print(by_year.to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(by_year.year, by_year.links, marker="o", color="#1D9E75")
ax[0].set(title="Number of links per year", xlabel="year", ylabel="links", ylim=(0, by_year.links.max() * 1.15))
ax[1].plot(by_year.year[1:], by_year.overlap_with_previous_year[1:], marker="o", color="#4c78a8")
ax[1].set(title="Links shared with the previous year", xlabel="year", ylabel="overlap (shared / either)", ylim=(0, 1))
fig.tight_layout()
fig.savefig(out / "figures" / "stability_by_year.png", dpi=120)
plt.close(fig)

# ------------------------------------------------ sensitivity to the p-value cutoff (2025)
M = load_matrix(data, 2025, ca, ds)
tests = M.size
cut = []
for alpha in (0.05, 0.01, 1e-3, 1e-4, 0.05 / tests):
    A, _, _ = validated_links(M, alpha=alpha)
    cut.append((f"{alpha:.1e}", int(A.values.sum()), round(alpha * tests, 1)))
cut = pd.DataFrame(cut, columns=["p_cutoff", "links_kept", "false_links_expected_by_chance"])
cut.insert(0, "tests_run", tests)
cut.to_csv(out / "tables" / "cutoff_sensitivity_2025.csv", index=False)
print(cut.to_string(index=False))
print("step 2 done")
