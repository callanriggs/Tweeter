"""Dataset-wide version of the diagnostic that found California Quail's 7 problem recordings:
extract frozen-backbone embeddings for every training chunk, find per-class outliers by
distance from the class centroid, then aggregate to the SOURCE RECORDING level — a recording
where most/all of its chunks are outliers is much stronger evidence of a genuinely
off-target recording than a single stray chunk (which could just be a hard example).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CHECKPOINTS_DIR, RESULTS_DIR, ROOT
from src.dataset import load_full_split
from src.model import build_model

CHECKPOINT_NAME = "expanded38_fixed"
BATCH_SIZE = 32
# a recording is flagged if at least this fraction of its chunks are outliers
RECORDING_FLAG_THRESHOLD = 0.5
MIN_CHUNKS_TO_JUDGE = 2  # recordings with only 1 chunk can't show a "most chunks" pattern


@torch.no_grad()
def extract_embeddings(model, df, device, species):
    species_to_idx = {s: i for i, s in enumerate(species)}
    true_idx = df["species"].map(species_to_idx).values
    embeddings = np.zeros((len(df), 512), dtype=np.float32)
    true_class_prob = np.zeros(len(df), dtype=np.float32)
    pred_idx = np.zeros(len(df), dtype=np.int64)
    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="embedding"):
        batch_rows = df.iloc[start:start + BATCH_SIZE]
        wavs = torch.stack([torch.load(ROOT / p, weights_only=True) for p in batch_rows["chunk_path"]]).to(device)
        out = model.backbone(wavs)
        emb = out["embedding"]
        logits = model.classifier(emb)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        embeddings[start:start + len(batch_rows)] = emb.cpu().numpy()
        batch_true_idx = true_idx[start:start + len(batch_rows)]
        true_class_prob[start:start + len(batch_rows)] = probs[np.arange(len(batch_rows)), batch_true_idx]
        pred_idx[start:start + len(batch_rows)] = probs.argmax(axis=1)
    return embeddings, true_class_prob, pred_idx


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CHECKPOINTS_DIR / f"best_model_{CHECKPOINT_NAME}.pt", map_location=device, weights_only=False)
    species = ckpt["species"]
    model = build_model(len(species), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    df = pd.concat([load_full_split("train"), load_full_split("val"), load_full_split("test")], ignore_index=True)
    print(f"Extracting embeddings for {len(df)} chunks (train+val+test) across {df['species'].nunique()} species...")
    embeddings, true_class_prob, pred_idx = extract_embeddings(model, df, device, species)

    df = df.copy()
    df["true_class_prob"] = true_class_prob
    df["outlier"] = False
    df["dist_to_centroid"] = 0.0

    TRUSTED_PROB_THRESHOLD = 0.7
    for sp in species:
        mask = (df["species"] == sp).values
        emb = embeddings[mask]
        prob = true_class_prob[mask]
        trusted = prob > TRUSTED_PROB_THRESHOLD
        if trusted.sum() < 5:  # too few trusted examples to form a reliable centroid; fall back to all
            trusted = np.ones(len(emb), dtype=bool)
        centroid = emb[trusted].mean(axis=0)
        dist = np.linalg.norm(emb - centroid, axis=1)
        df.loc[mask, "dist_to_centroid"] = dist
        # outlier threshold: > mean + 1.5*std of distance AMONG THE TRUSTED chunks only, so
        # contaminated chunks can't inflate the "normal" variance estimate they're being judged against
        trusted_dist = dist[trusted]
        threshold = trusted_dist.mean() + 1.5 * trusted_dist.std()
        df.loc[mask, "outlier"] = dist > threshold

    # aggregate to source-recording level
    rec_stats = df.groupby(["species", "source_file"]).agg(
        n_chunks=("outlier", "size"), n_outliers=("outlier", "sum"),
    ).reset_index()
    rec_stats["outlier_frac"] = rec_stats["n_outliers"] / rec_stats["n_chunks"]
    rec_stats["flagged"] = (rec_stats["outlier_frac"] >= RECORDING_FLAG_THRESHOLD) & (rec_stats["n_chunks"] >= MIN_CHUNKS_TO_JUDGE)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "outlier_recordings.csv"
    rec_stats.to_csv(out_path, index=False)
    print(f"\nSaved per-recording outlier stats to {out_path}")

    print("\n=== Flagged recordings by species ===")
    summary = rec_stats.groupby("species").agg(
        total_recordings=("source_file", "count"), flagged=("flagged", "sum"),
    )
    summary["pct_flagged"] = (100 * summary["flagged"] / summary["total_recordings"]).round(1)
    summary = summary.sort_values("pct_flagged", ascending=False)
    print(summary.to_string())

    print(f"\n=== Overall ===")
    print(f"Total recordings: {len(rec_stats)}")
    print(f"Flagged: {rec_stats['flagged'].sum()} ({100*rec_stats['flagged'].mean():.1f}%)")

    print("\n=== Flagged recording details ===")
    flagged = rec_stats[rec_stats["flagged"]].sort_values(["species", "outlier_frac"], ascending=[True, False])
    print(flagged.to_string())


if __name__ == "__main__":
    main()
