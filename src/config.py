"""Shared constants for the SF bird call classifier pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_AUDIO_DIR = ROOT / "data" / "raw_audio"
PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_DIR = PROCESSED_DIR / "chunks"
MANIFEST_PATH = PROCESSED_DIR / "manifest.csv"
SPLITS_PATH = PROCESSED_DIR / "splits.csv"

PRETRAINED_DIR = ROOT / "models" / "pretrained"
CNN10_CHECKPOINT = PRETRAINED_DIR / "Cnn10_mAP=0.380.pth"
CNN10_URL = "https://zenodo.org/record/3987831/files/Cnn10_mAP%3D0.380.pth?download=1"

CHECKPOINTS_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# Audio params — must match the PANNs Cnn10 pretrained checkpoint's expected frontend.
SAMPLE_RATE = 32000
WINDOW_SIZE = 1024
HOP_SIZE = 320
MEL_BINS = 64
FMIN = 50
FMAX = 14000

# Chunking
CHUNK_SECONDS = 5.0
CHUNK_SAMPLES = int(CHUNK_SECONDS * SAMPLE_RATE)  # 160000
MAX_CHUNKS_PER_FILE = 6          # cap how many windows we pull from one long recording
MIN_CHUNKS_PER_FILE = 1
ENERGY_WINDOW_HOP_SECONDS = 2.5  # stride when scanning for candidate windows

SPECIES = sorted(p.name for p in RAW_AUDIO_DIR.iterdir() if p.is_dir()) if RAW_AUDIO_DIR.exists() else []
NUM_CLASSES = len(SPECIES)

# Xeno-canto supplementary pull (layered on top of the original 17 species)
XC_SUPPLEMENT_DIR = ROOT / "data" / "xc_supplement"
XC_RAW_DIR = XC_SUPPLEMENT_DIR / "raw"
XC_MANIFEST_PATH = XC_SUPPLEMENT_DIR / "xc_manifest.csv"
XC_API_KEY_FILE = ROOT / ".xc_api_key"
XC_MAX_NEW_PER_SPECIES = 100
# Rough SF Bay Area bounding box (lat_min, lat_max, lng_min, lng_max)
BAY_AREA_BBOX = (36.8, 38.5, -123.3, -121.4)

RANDOM_SEED = 42

# Split fractions, by SOURCE FILE, stratified by species
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# 21-species expansion — these have no curated raw_audio/ baseline, XC-only, with their own
# proper train/val/test split (see src/expansion_split.py) since they need real validation
# signal during the 38-class retrain, not just a train/heldout carve-out.
EXPANSION_DIR = ROOT / "data" / "raw_audio_expansion"
EXPANSION_RAW_DIR = EXPANSION_DIR / "raw"
EXPANSION_CHUNKS_DIR = EXPANSION_DIR / "chunks"
EXPANSION_MANIFEST_PATH = EXPANSION_DIR / "manifest.csv"
EXPANSION_SPLITS_PATH = EXPANSION_DIR / "splits.csv"

from src.xc_species_map import EXPANSION_SPECIES  # noqa: E402

ALL_SPECIES = sorted(SPECIES + EXPANSION_SPECIES)
NUM_CLASSES_ALL = len(ALL_SPECIES)
