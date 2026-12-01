"""PyTorch Dataset over preprocessed chunk tensors, joined with the reproducible split."""
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    MANIFEST_PATH, SPLITS_PATH, XC_SUPPLEMENT_DIR, ROOT, SPECIES, ALL_SPECIES,
    EXPANSION_MANIFEST_PATH, EXPANSION_SPLITS_PATH,
)
from src.augment import Augmenter

XC_MANIFEST_PATH = XC_SUPPLEMENT_DIR / "manifest.csv"
XC_SPLITS_PATH = XC_SUPPLEMENT_DIR / "splits.csv"


def _merge_split(manifest_path: Path, splits_path: Path, split: str) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    splits = pd.read_csv(splits_path)
    merged = manifest.merge(splits, on=["species", "source_file"], validate="many_to_one")
    return merged[merged["split"] == split].reset_index(drop=True)


def load_split_manifest(split: str) -> pd.DataFrame:
    """Original dataset (data/raw_audio), split in {train, val, test}."""
    return _merge_split(MANIFEST_PATH, SPLITS_PATH, split)


def load_xc_split(split: str) -> pd.DataFrame:
    """XC-supplement dataset (data/xc_supplement), split in {train, heldout}. Original 17 species only."""
    return _merge_split(XC_MANIFEST_PATH, XC_SPLITS_PATH, split)


def load_expansion_split(split: str) -> pd.DataFrame:
    """21-species expansion dataset (data/raw_audio_expansion), split in {train, val, test}."""
    return _merge_split(EXPANSION_MANIFEST_PATH, EXPANSION_SPLITS_PATH, split)


def load_combined_train() -> pd.DataFrame:
    """Original train chunks + XC-supplement train chunks, for the 17-class 'combined' run.

    Original val/test and the XC heldout set are NOT touched here, so both stay available
    as clean, untouched evaluation sets for comparing original-only vs combined models.
    """
    original_train = load_split_manifest("train")
    xc_train = load_xc_split("train")
    return pd.concat([original_train, xc_train], ignore_index=True)


def load_full_split(split: str) -> pd.DataFrame:
    """38-class combined dataset: original-17 + XC-supplement (train only) + 21-species expansion.

    split='train': original train + xc_supplement train + expansion train.
    split='val'/'test': original val/test + expansion val/test (xc_supplement has no val/test
    of its own — it only ever supplements the original 17's training data).
    """
    if split == "train":
        parts = [load_split_manifest("train"), load_xc_split("train"), load_expansion_split("train")]
    else:
        parts = [load_split_manifest(split), load_expansion_split(split)]
    return pd.concat(parts, ignore_index=True)


class BirdChunkDataset(Dataset):
    def __init__(self, split: str = None, augment: bool = False, df: pd.DataFrame = None,
                 source: str = "original", species_list=None):
        """Either pass `split` (uses `source` to pick original/xc_supplement/combined/expansion/full),
        or pass a prebuilt `df` directly (e.g. from load_combined_train())."""
        if df is not None:
            self.df = df.reset_index(drop=True)
        elif source == "xc_supplement":
            self.df = load_xc_split(split)
        elif source == "combined" and split == "train":
            self.df = load_combined_train()
        elif source == "expansion":
            self.df = load_expansion_split(split)
        elif source == "full":
            self.df = load_full_split(split)
        else:
            self.df = load_split_manifest(split)
        self.split = split
        self.species_list = species_list if species_list is not None else (ALL_SPECIES if source == "full" else SPECIES)
        self.species_to_idx = {s: i for i, s in enumerate(self.species_list)}
        self.augmenter = Augmenter(other_chunk_fn=self._random_other_chunk) if augment else None

    def __len__(self):
        return len(self.df)

    def _load_chunk(self, idx: int) -> torch.Tensor:
        rel_path = self.df.iloc[idx]["chunk_path"]
        return torch.load(ROOT / rel_path, weights_only=True)

    def _random_other_chunk(self) -> torch.Tensor:
        idx = random.randrange(len(self.df))
        return self._load_chunk(idx)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wav = self._load_chunk(idx)
        if self.augmenter is not None:
            wav = self.augmenter(wav)
        label = self.species_to_idx[row["species"]]
        return wav, label

    def class_counts(self):
        return self.df["species"].value_counts().reindex(self.species_list, fill_value=0)


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        ds = BirdChunkDataset(split, augment=(split == "train"))
        wav, label = ds[0]
        print(f"original/{split}: {len(ds)} chunks, sample wav shape={tuple(wav.shape)}, label={label} ({ds.species_list[label]})")

    for split in ("train", "heldout"):
        ds = BirdChunkDataset(split, augment=(split == "train"), source="xc_supplement")
        wav, label = ds[0]
        print(f"xc_supplement/{split}: {len(ds)} chunks, sample wav shape={tuple(wav.shape)}, label={label} ({ds.species_list[label]})")

    combined_ds = BirdChunkDataset("train", augment=True, source="combined")
    wav, label = combined_ds[0]
    print(f"combined/train: {len(combined_ds)} chunks, sample wav shape={tuple(wav.shape)}, label={label} ({combined_ds.species_list[label]})")
