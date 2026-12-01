"""Reproducible train/val/test split, grouped by SOURCE recording (not by chunk).

Splitting at the chunk level would leak near-duplicate audio (multiple 5s windows cut from
the same recording) across train/val/test, inflating validation/test accuracy. We split
whole source files instead, stratified by species, so every chunk from a given recording
stays in exactly one split.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MANIFEST_PATH, SPLITS_PATH, RANDOM_SEED, TRAIN_FRAC, VAL_FRAC, TEST_FRAC

assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9


def make_splits():
    manifest = pd.read_csv(MANIFEST_PATH)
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
    splits.to_csv(SPLITS_PATH, index=False)

    print(f"Wrote {len(splits)} source-file split assignments to {SPLITS_PATH}")
    counts = splits.groupby(["species", "split"]).size().unstack(fill_value=0)
    counts = counts[["train", "val", "test"]]
    print(counts.to_string())

    # Sanity: report chunk-level counts per split too, since that's what training actually sees.
    merged = manifest.merge(splits, on=["species", "source_file"], validate="many_to_one")
    print("\nChunk counts per split:")
    print(merged.groupby("split").size().to_string())
    return splits


if __name__ == "__main__":
    make_splits()
