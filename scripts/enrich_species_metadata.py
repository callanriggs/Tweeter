"""Fetch a short bio + photo for every species from Wikipedia's public REST API, merge with
a manually-curated rarity tier per species, and write server/species_metadata.json for the
app's Gallery/Result screens.

Rarity is real-world SF/Bay Area sighting frequency (how likely you are to actually
encounter this species day-to-day), not training-data volume -- that's what makes finding
a rare bird feel meaningful. It's plain data here, not code, so adjusting a tier later is a
one-line JSON edit, and this is the same file future species get added to after a retrain.
"""
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ALL_SPECIES, ROOT
from src.xc_species_map import SPECIES_SCIENTIFIC

USER_AGENT = "SF-Bird-Classifier-Personal-Project/1.0 (personal use; contact: n/a)"
API_BASE = "https://en.wikipedia.org/api/rest_v1/page/summary/"
REQUEST_DELAY_SECONDS = 0.5
BIO_MAX_SENTENCES = 2
BIO_MAX_CHARS = 320
OUTPUT_PATH = ROOT / "server" / "species_metadata.json"

# Wikipedia article title corrections where our species name doesn't match theirs exactly
TITLE_OVERRIDES = {
    "Stellar's Jay": "Steller's Jay",  # our folder name is a misspelling of the real species
}

RARITY_TIERS = {
    "Common": [
        "American Crow", "American Robin", "House Finch", "Mourning Dove", "Rock Pigeon",
        "Dark-eyed Junco", "White-crowned Sparrow", "Song Sparrow", "European Starling",
        "Bushtit", "Anna's Hummingbird", "California Towhee", "Yellow-rumped Warbler",
    ],
    "Uncommon": [
        "Bewick's Wren", "Golden-crowned Sparrow", "Stellar's Jay", "Northern Mockingbird",
        "Spotted Towhee", "Lesser Goldfinch", "Black Phoebe", "California Quail",
        "Common Raven", "Chestnut-backed Chickadee", "Brewer's Blackbird", "Canada Goose",
        "Mallard", "Western Gull",
    ],
    "Rare": [
        "Red-tailed Hawk", "Red-shouldered Hawk", "Cooper's Hawk", "American Kestrel",
        "Wrentit", "Great Blue Heron", "Snowy Egret", "Pied-billed Grebe",
    ],
    "Epic": ["Great Horned Owl", "Osprey"],
    "Legendary": ["Cherry-headed Conure"],
}
SPECIES_TO_RARITY = {sp: tier for tier, species_list in RARITY_TIERS.items() for sp in species_list}


def trim_bio(extract: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", extract.strip())
    bio = " ".join(sentences[:BIO_MAX_SENTENCES])
    if len(bio) > BIO_MAX_CHARS:
        bio = bio[:BIO_MAX_CHARS].rsplit(" ", 1)[0] + "..."
    return bio


def fetch_summary(title: str) -> dict | None:
    url = API_BASE + urllib.parse.quote(title.replace(" ", "_"))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def main():
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {}

    missing_rarity = [sp for sp in ALL_SPECIES if sp not in SPECIES_TO_RARITY]
    if missing_rarity:
        print(f"WARNING: no rarity tier assigned for: {missing_rarity} (defaulting to 'Uncommon')")

    for sp in ALL_SPECIES:
        if sp in metadata and metadata[sp].get("bio"):
            print(f"skip (cached): {sp}")
            continue

        lookup_title = TITLE_OVERRIDES.get(sp, sp)
        data = fetch_summary(lookup_title)
        if data is None:
            genus, species = SPECIES_SCIENTIFIC[sp]
            print(f"  '{lookup_title}' not found, trying scientific name '{genus} {species}'...")
            data = fetch_summary(f"{genus} {species}")
        time.sleep(REQUEST_DELAY_SECONDS)

        if data is None:
            print(f"  WARNING: no Wikipedia page found for {sp}, leaving bio/image blank")
            bio, image_url, attribution = "", "", ""
        else:
            bio = trim_bio(data.get("extract", ""))
            image = data.get("thumbnail") or data.get("originalimage") or {}
            image_url = image.get("source", "")
            attribution = f"Wikipedia: {data.get('content_urls', {}).get('desktop', {}).get('page', '')}"

        genus, species = SPECIES_SCIENTIFIC[sp]
        metadata[sp] = {
            "scientific_name": f"{genus} {species}",
            "bio": bio,
            "image_url": image_url,
            "image_attribution": attribution,
            "rarity": SPECIES_TO_RARITY.get(sp, "Uncommon"),
        }
        print(f"  {sp}: bio={'OK' if bio else 'MISSING'}, image={'OK' if image_url else 'MISSING'}, rarity={metadata[sp]['rarity']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    missing_bio = [sp for sp in ALL_SPECIES if not metadata.get(sp, {}).get("bio")]
    missing_image = [sp for sp in ALL_SPECIES if not metadata.get(sp, {}).get("image_url")]
    print(f"\nWrote {len(metadata)} species to {OUTPUT_PATH}")
    if missing_bio:
        print(f"Missing bio: {missing_bio}")
    if missing_image:
        print(f"Missing image: {missing_image}")


if __name__ == "__main__":
    main()
