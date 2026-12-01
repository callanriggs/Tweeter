"""Pull supplementary Xeno-canto recordings for the 17 SF species, layered on top of (not
replacing) the existing data/raw_audio/ set.

For each species: query the XC v3 API by scientific name for quality-A and quality-B
recordings separately (merged + deduped), exclude any XC ID already present locally,
tier the remaining candidates by location (Bay Area bounding box > rest of US > elsewhere)
since exact Bay Area recordings are scarce for many species, and download up to
XC_MAX_NEW_PER_SPECIES per species, preferring higher tiers and quality A over B.

Requires an XC_API_KEY env var or a .xc_api_key file (gitignored) in the project root.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    RAW_AUDIO_DIR, XC_RAW_DIR, XC_MANIFEST_PATH, XC_API_KEY_FILE,
    XC_MAX_NEW_PER_SPECIES, BAY_AREA_BBOX, SPECIES, ROOT,
)
from src.xc_species_map import SPECIES_SCIENTIFIC, EXPANSION_SPECIES

API_BASE = "https://xeno-canto.org/api/3/recordings"
REQUEST_DELAY_SECONDS = 1.2
USER_AGENT = "Mozilla/5.0 (personal-research-project; SF-bird-classifier)"
XC_ID_RE = re.compile(r"XC(\d+)", re.IGNORECASE)


def get_api_key() -> str:
    key = os.environ.get("XC_API_KEY")
    if key:
        return key.strip()
    if XC_API_KEY_FILE.exists():
        return XC_API_KEY_FILE.read_text().strip()
    raise RuntimeError(
        f"No Xeno-canto API key found. Set the XC_API_KEY environment variable, or write "
        f"the key (and only the key) to {XC_API_KEY_FILE}."
    )


def existing_xc_ids(species: str) -> set[int]:
    species_dir = RAW_AUDIO_DIR / species
    ids = set()
    if species_dir.exists():
        for f in species_dir.glob("*.wav"):
            m = XC_ID_RE.search(f.stem)
            if m:
                ids.add(int(m.group(1)))
    return ids


def api_get(url: str, retries: int = 3):
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                wait = 5 * (attempt + 1)
                print(f"    rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            raise
        except urllib.error.URLError:
            if attempt < retries - 1:
                time.sleep(3)
                continue
            raise


def fetch_recordings(genus: str, species: str, quality: str, api_key: str) -> list[dict]:
    query = f'gen:{genus} sp:{species} q:{quality}'
    all_recordings = []
    page = 1
    while True:
        url = f"{API_BASE}?query={urllib.parse.quote(query)}&page={page}&key={api_key}"
        data = api_get(url)
        recs = data.get("recordings", [])
        all_recordings.extend(recs)
        num_pages = int(data.get("numPages", 1))
        time.sleep(REQUEST_DELAY_SECONDS)
        if page >= num_pages:
            break
        page += 1
    return all_recordings


def classify_tier(rec: dict) -> int:
    """1 = Bay Area bbox, 2 = rest of US, 3 = elsewhere/unknown."""
    country = (rec.get("cnt") or "").strip().lower()
    try:
        lat = float(rec.get("lat"))
        lng = float(rec.get("lon"))
    except (TypeError, ValueError):
        lat = lng = None

    if lat is not None and lng is not None:
        lat_min, lat_max, lng_min, lng_max = BAY_AREA_BBOX
        if lat_min <= lat <= lat_max and lng_min <= lng <= lng_max:
            return 1
    if country == "united states":
        return 2
    return 3


def download_file(url: str, dest: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
            out.write(resp.read())
        return True
    except Exception as e:
        print(f"    download failed for {url}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", type=str, nargs="+", default=None,
                         help="species names to pull (default: the original 17-species supplement)")
    parser.add_argument("--species-group", type=str, default=None, choices=["expansion"],
                         help="named species list, avoids shell-quoting names with apostrophes")
    parser.add_argument("--output-dir", type=str, default=None, help="default: data/xc_supplement/raw")
    parser.add_argument("--manifest-path", type=str, default=None, help="default: data/xc_supplement/xc_manifest.csv")
    parser.add_argument("--max-per-species", type=int, default=XC_MAX_NEW_PER_SPECIES)
    args = parser.parse_args()

    if args.species_group == "expansion":
        species_list = EXPANSION_SPECIES
    elif args.species:
        species_list = args.species
    else:
        species_list = SPECIES
    raw_dir = Path(args.output_dir).resolve() if args.output_dir else XC_RAW_DIR
    manifest_path = Path(args.manifest_path).resolve() if args.manifest_path else XC_MANIFEST_PATH
    max_per_species = args.max_per_species

    api_key = get_api_key()
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    if manifest_path.exists():
        with open(manifest_path, newline="", encoding="utf-8") as f:
            manifest_rows = list(csv.DictReader(f))
    already_downloaded = {(r["species"], r["xc_id"]) for r in manifest_rows}

    for sp_name in species_list:
        genus, species = SPECIES_SCIENTIFIC[sp_name]
        print(f"\n=== {sp_name} ({genus} {species}) ===")

        owned_ids = existing_xc_ids(sp_name)
        print(f"  Already own {len(owned_ids)} recordings locally")

        candidates = {}
        for quality in ("A", "B"):
            print(f"  Querying quality {quality}...")
            try:
                recs = fetch_recordings(genus, species, quality, api_key)
            except Exception as e:
                print(f"  ERROR querying quality {quality}: {e}")
                continue
            print(f"    {len(recs)} recordings found")
            for rec in recs:
                xc_id = int(rec["id"])
                if xc_id in owned_ids:
                    continue
                if xc_id not in candidates:
                    rec["_quality"] = quality
                    candidates[xc_id] = rec

        scored = []
        for xc_id, rec in candidates.items():
            tier = classify_tier(rec)
            quality_rank = 0 if rec["_quality"] == "A" else 1
            scored.append((tier, quality_rank, xc_id, rec))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))

        selected = scored[:max_per_species]
        tier_counts = {1: 0, 2: 0, 3: 0}
        for tier, _, _, _ in selected:
            tier_counts[tier] += 1
        print(f"  Selected {len(selected)} new recordings "
              f"(tier1/BayArea={tier_counts[1]}, tier2/US={tier_counts[2]}, tier3/other={tier_counts[3]})")

        species_dir = raw_dir / sp_name
        species_dir.mkdir(parents=True, exist_ok=True)

        for tier, quality_rank, xc_id, rec in selected:
            if (sp_name, str(xc_id)) in already_downloaded:
                continue
            file_url = rec.get("file")
            if not file_url:
                continue
            ext = Path(rec.get("file-name", "")).suffix or ".mp3"
            dest = species_dir / f"XC{xc_id}{ext}"
            ok = download_file(file_url, dest)
            time.sleep(REQUEST_DELAY_SECONDS)
            if not ok:
                continue

            manifest_rows.append({
                "species": sp_name,
                "xc_id": str(xc_id),
                "quality": rec["_quality"],
                "tier": str(tier),
                "country": rec.get("cnt", ""),
                "locality": rec.get("loc", ""),
                "lat": rec.get("lat", ""),
                "lng": rec.get("lon", ""),
                "license": rec.get("lic", ""),
                "length": rec.get("length", ""),
                "recordist": rec.get("rec", ""),
                "download_path": str(dest.relative_to(ROOT)),
            })
            with open(manifest_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
                writer.writeheader()
                writer.writerows(manifest_rows)

    print(f"\nDone. Manifest at {manifest_path} ({len(manifest_rows)} total recordings)")


if __name__ == "__main__":
    main()
