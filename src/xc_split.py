"""Split the XC-supplement source recordings into train/heldout, stratified by species,
grouped by source file (same methodology as src/split.py for the original set).

The heldout portion becomes a second, noisier evaluation set — a proxy for messier
real-world/phone-mic conditions — kept separate from the original clean test set so we can
compare Model A (original-only) vs Model B (combined) on both.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RANDOM_SEED, XC_SUPPLEMENT_DIR

XC_MANIFEST = XC_SUPPLEMENT_DIR / "manifest.csv"
XC_SPLITS_PATH = XC_SUPPLEMENT_DIR / "splits.csv"
TRAIN_FRAC = 0.8


def make_splits():
    manifest = pd.read_csv(XC_MANIFEST)
    files = manifest[["species", "source_file"]].drop_duplicates().reset_index(drop=True)

    train_files, heldout_files = train_test_split(
        files, test_size=(1 - TRAIN_FRAC), stratify=files["species"], random_state=RANDOM_SEED,
    )
    train_files = train_files.assign(split="train")
    heldout_files = heldout_files.assign(split="heldout")

    splits = pd.concat([train_files, heldout_files], ignore_index=True)
    splits.to_csv(XC_SPLITS_PATH, index=False)

    print(f"Wrote {len(splits)} XC-supplement source-file split assignments to {XC_SPLITS_PATH}")
    counts = splits.groupby(["species", "split"]).size().unstack(fill_value=0)
    print(counts.to_string())

    merged = manifest.merge(splits, on=["species", "source_file"], validate="many_to_one")
    print("\nChunk counts per split:")
    print(merged.groupby("split").size().to_string())
    return splits


if __name__ == "__main__":
    make_splits()
