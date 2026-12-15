"""Download residents by place x citizenship x year from BFS STAT-TAB (px-x-0102010000_104).

Usage:
    python3 download_bfs.py district        # ~140 districts  (default)
    python3 download_bfs.py commune         # ~2,100 communes
    python3 download_bfs.py canton          # 26 cantons

Output: bfs_<level>.csv in long format: place, citizenship, year, residents
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.pxweb.bfs.admin.ch/api/v1/en/px-x-0102010000_104/px-x-0102010000_104.px"
CONFIG_URL = "https://www.pxweb.bfs.admin.ch/api/v1/en/?config"

# Place labels in this table: "- Zürich" (canton), ">> Bezirk Affoltern" (district), "......0001 Aeugst" (commune)
PREFIX = {"canton": "- ", "district": ">>", "commune": "......"}


def find_var(variables, *keywords):
    for v in variables:
        if any(k in v["text"].lower() for k in keywords):
            return v
    raise KeyError(f"No variable matching {keywords}: {[v['text'] for v in variables]}")


def post_with_retry(body, tries=6):
    for attempt in range(tries):
        try:
            r = requests.post(URL, json=body, timeout=120)
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            wait = 30 * (attempt + 1)
            print(f"    request failed ({type(e).__name__}), retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("BFS API kept failing; just rerun the script later, finished years are kept.")


def main(level="district"):
    meta = requests.get(URL, timeout=60).json()
    variables = meta["variables"]

    place = find_var(variables, "canton", "commune", "district")
    cit = find_var(variables, "citizenship")
    year = find_var(variables, "year")

    place_codes = [c for c, t in zip(place["values"], place["valueTexts"]) if t.startswith(PREFIX[level])]
    cit_codes = cit["values"]

    # Every other variable: take its first value (usually the total / permanent population). Printed so you can check.
    query, fixed = [], {}
    for v in variables:
        if v["code"] in (place["code"], cit["code"], year["code"]):
            continue
        query.append({"code": v["code"], "selection": {"filter": "item", "values": [v["values"][0]]}})
        fixed[v["text"]] = v["valueTexts"][0]
    print(f"{len(place_codes)} places, {len(cit_codes)} citizenships, {len(year['values'])} years")
    print("Fixed to:", fixed)

    # Split by year so each request stays under the API cell limit
    max_cells = requests.get(CONFIG_URL, timeout=60).json().get("maxValues", 100_000)
    per_year = len(place_codes) * len(cit_codes)
    place_chunk = len(place_codes) if per_year <= max_cells else max(1, max_cells // len(cit_codes))

    labels = {
        place["code"]: dict(zip(place["values"], place["valueTexts"])),
        cit["code"]: dict(zip(cit["values"], cit["valueTexts"])),
        year["code"]: dict(zip(year["values"], year["valueTexts"])),
    }

    cache = Path(f"bfs_{level}_years")
    cache.mkdir(exist_ok=True)

    for y in year["values"]:
        year_file = cache / f"{labels[year['code']][y]}.csv"
        if year_file.exists():
            print(f"  {labels[year['code']][y]} already downloaded, skipping")
            continue
        rows = []
        for i in range(0, len(place_codes), place_chunk):
            body = {
                "query": query + [
                    {"code": place["code"], "selection": {"filter": "item", "values": place_codes[i:i + place_chunk]}},
                    {"code": cit["code"], "selection": {"filter": "item", "values": cit_codes}},
                    {"code": year["code"], "selection": {"filter": "item", "values": [y]}},
                ],
                "response": {"format": "json"},
            }
            res = post_with_retry(body)
            codes = [c["code"] for c in res["columns"] if c["type"] != "c"]
            for d in res["data"]:
                key = dict(zip(codes, d["key"]))
                rows.append({
                    "place": labels[place["code"]][key[place["code"]]].lstrip("->. "),
                    "citizenship": labels[cit["code"]][key[cit["code"]]],
                    "year": int(labels[year["code"]][key[year["code"]]]),
                    "residents": pd.to_numeric(d["values"][0], errors="coerce"),
                })
            time.sleep(3)  # be polite to the API
        pd.DataFrame(rows).to_csv(year_file, index=False)
        print(f"  {labels[year['code']][y]} done")

    df = pd.concat(pd.read_csv(f) for f in sorted(cache.glob("*.csv")))
    out = f"bfs_{level}.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "district")