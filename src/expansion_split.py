"""Train/val/test split for the 21 expansion species, same methodology as src/split.py
(stratified by species, grouped by source file, seed-reproducible).

Unlike the original-17 XC supplement (which only needed a train/heldout split since it's
layered on top of an existing val/test), these species have no other data source, so they
need a real val set too — otherwise the 38-class retrain would have no validation signal
for 21 of its 38 classes.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RANDOM_SEED, TRAIN_FRAC, VAL_FRAC, TEST_FRAC, EXPANSION_MANIFEST_PATH, EXPANSION_SPLITS_PATH


def make_splits():
    manifest = pd.read_csv(EXPANSION_MANIFEST_PATH)
    files = manifest[["species", "source_file"]].drop_duplicates().reset_index(drop=True)

    train_files, holdout_files = train_test_split(
        files, test_size=(VAL_FRAC + TEST_FRAC), stratify=files["species"], random_state=RANDOM_SEED,
    )
    val_frac_of_holdout = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
    val_files, test_files = train_test_split(
        holdout_files, test_size=(1 - val_frac_of_holdout), stratify=holdout_files["species"], random_state=RANDOM_SEED,
    )

    train_files = train_files.assign(split="train")
    val_files = val_files.assign(split="val")
    test_files = test_files.assign(split="test")

    splits = pd.concat([train_files, val_files, test_files], ignore_index=True)
    splits.to_csv(EXPANSION_SPLITS_PATH, index=False)

    print(f"Wrote {len(splits)} expansion source-file split assignments to {EXPANSION_SPLITS_PATH}")
    counts = splits.groupby(["species", "split"]).size().unstack(fill_value=0)
    counts = counts[["train", "val", "test"]]
    print(counts.to_string())

    merged = manifest.merge(splits, on=["species", "source_file"], validate="many_to_one")
    print("\nChunk counts per split:")
    print(merged.groupby("split").size().to_string())
    return splits


if __name__ == "__main__":
    make_splits()
