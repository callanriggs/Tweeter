"""Systematic audit: check every source recording across all 3 data pools for multi-species
contamination, using Xeno-canto's own 'also' (co-occurring species) metadata tag.

Root-cause finding this addresses: California Quail's weak recall traced to a handful of
source recordings that are genuine multi-species soundscapes (correctly labeled as containing
the target species, but not exclusively it) — energy/tonality window selection sometimes grabs
a segment where a different, real co-occurring bird is more prominent. This audit checks
whether the same issue affects other species, at what scale, before deciding on a filter.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MANIFEST_PATH, XC_SUPPLEMENT_DIR, EXPANSION_MANIFEST_PATH, RESULTS_DIR
from scripts.pull_xeno_canto import get_api_key, api_get

XC_ID_RE = re.compile(r"XC(\d+)", re.IGNORECASE)
BATCH_SIZE = 300
BATCH_DELAY_SECONDS = 1.5
CACHE_PATH = RESULTS_DIR / "xc_metadata_cache.csv"


def collect_source_files():
    """Return DataFrame: species, source_file, xc_id, data_pool — one row per unique recording."""
    sources = [
        (MANIFEST_PATH, "original"),
        (XC_SUPPLEMENT_DIR / "manifest.csv", "xc_supplement"),
        (EXPANSION_MANIFEST_PATH, "expansion"),
    ]
    rows = []
    for path, pool in sources:
        df = pd.read_csv(path)
        files = df[["species", "source_file"]].drop_duplicates()
        for _, r in files.iterrows():
            m = XC_ID_RE.search(r["source_file"])
            if m:
                rows.append({"species": r["species"], "source_file": r["source_file"],
                             "xc_id": m.group(1), "data_pool": pool})
    return pd.DataFrame(rows)


def fetch_metadata(xc_ids: list[str], api_key: str) -> dict:
    """Batch-fetch also/type/gen/sp for a list of XC IDs. Returns {xc_id: {...}}.

    The API paginates at 100 results/page regardless of how many IDs are in the query,
    so a 300-ID batch needs 3 page fetches, not 1 — missing this silently drops ~2/3 of
    results (each 'recordings' entry present, but confined to whatever page 1 happened
    to contain).
    """
    result = {}
    for i in range(0, len(xc_ids), BATCH_SIZE):
        batch = xc_ids[i:i + BATCH_SIZE]
        query = "nr:" + ",".join(batch)
        page = 1
        while True:
            url = f"https://xeno-canto.org/api/3/recordings?query={query}&page={page}&key={api_key}"
            data = api_get(url)
            for rec in data.get("recordings", []):
                result[rec["id"]] = {
                    "also": rec.get("also", []),
                    "type": rec.get("type", ""),
                    "gen": rec.get("gen", ""),
                    "sp": rec.get("sp", ""),
                }
            num_pages = int(data.get("numPages", 1))
            time.sleep(BATCH_DELAY_SECONDS)
            if page >= num_pages:
                break
            page += 1
        print(f"  fetched batch {i//BATCH_SIZE + 1}: {min(i+BATCH_SIZE, len(xc_ids))}/{len(xc_ids)} IDs requested, {len(result)} total collected so far")
    return result


def main():
    print("Collecting source recordings across all 3 data pools...")
    files_df = collect_source_files()
    print(f"Total unique recordings: {len(files_df)}")
    print(files_df.groupby("data_pool").size().to_string())

    unique_ids = sorted(files_df["xc_id"].unique())
    print(f"\nUnique XC IDs to query: {len(unique_ids)}")

    api_key = get_api_key()
    metadata = fetch_metadata(unique_ids, api_key)
    print(f"\nGot metadata for {len(metadata)}/{len(unique_ids)} IDs")

    missing = set(unique_ids) - set(metadata.keys())
    if missing:
        print(f"WARNING: {len(missing)} IDs not found in XC API response (removed/private?): {list(missing)[:10]}")

    files_df["also"] = files_df["xc_id"].map(lambda i: metadata.get(i, {}).get("also", []))
    files_df["type"] = files_df["xc_id"].map(lambda i: metadata.get(i, {}).get("type", ""))
    files_df["also_count"] = files_df["also"].apply(len)
    files_df["contaminated"] = files_df["also_count"] > 0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files_df.to_csv(CACHE_PATH, index=False)
    print(f"\nSaved full audit to {CACHE_PATH}")

    print("\n=== Contamination rate by species ===")
    stats = files_df.groupby("species").agg(
        total=("xc_id", "count"), contaminated=("contaminated", "sum"),
    )
    stats["pct_contaminated"] = (100 * stats["contaminated"] / stats["total"]).round(1)
    stats = stats.sort_values("pct_contaminated", ascending=False)
    print(stats.to_string())

    print(f"\n=== Overall ===")
    print(f"Total recordings: {len(files_df)}")
    print(f"Contaminated (also non-empty): {files_df['contaminated'].sum()} "
          f"({100*files_df['contaminated'].mean():.1f}%)")


if __name__ == "__main__":
    main()
