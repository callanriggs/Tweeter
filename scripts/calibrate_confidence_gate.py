"""Calibrate an out-of-distribution rejection gate for the API: the model is a closed-set
38-way classifier, so it's mathematically forced to output *some* species for any input,
including human speech, silence, or wind -- softmax always sums to 1 regardless of whether
the input resembles anything it was trained on. This script builds the two signals used to
catch that: (1) per-species embedding centroids, so we can check whether a new recording's
embedding actually falls near *any* known species, and (2) data-driven thresholds for
confidence/margin/centroid-distance, calibrated against real correct predictions on the test
set so we reject as few genuine bird calls as possible while still catching clearly
off-distribution input.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CHECKPOINTS_DIR, RESULTS_DIR, ROOT, SAMPLE_RATE
from src.dataset import load_full_split
from src.model import build_model
from src.preprocess import load_mono_waveform
from src.infer import make_windows, predict_windows

CHECKPOINT_NAME = "expanded38_cleaned"
TRUSTED_PROB_THRESHOLD = 0.7
BATCH_SIZE = 32
OUTPUT_PATH = ROOT / "server" / "confidence_gate.json"


@torch.no_grad()
def extract_chunk_embeddings(model, df, device):
    embeddings = np.zeros((len(df), 512), dtype=np.float32)
    true_class_prob = np.zeros(len(df), dtype=np.float32)
    species_to_idx = {s: i for i, s in enumerate(model.species)}
    true_idx = df["species"].map(species_to_idx).values
    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="chunk embeddings"):
        rows = df.iloc[start:start + BATCH_SIZE]
        wavs = torch.stack([torch.load(ROOT / p, weights_only=True) for p in rows["chunk_path"]]).to(device)
        out = model.backbone(wavs)
        emb = out["embedding"]
        probs = torch.softmax(model.classifier(emb), dim=1).cpu().numpy()
        embeddings[start:start + len(rows)] = emb.cpu().numpy()
        batch_true = true_idx[start:start + len(rows)]
        true_class_prob[start:start + len(rows)] = probs[np.arange(len(rows)), batch_true]
    return embeddings, true_class_prob


def compute_centroids(model, device, species):
    df = pd.concat([load_full_split("train"), load_full_split("val")], ignore_index=True)
    print(f"Computing centroids from {len(df)} chunks across {df['species'].nunique()} species...")
    embeddings, true_class_prob = extract_chunk_embeddings(model, df, device)

    centroids = np.zeros((len(species), 512), dtype=np.float32)
    spreads = np.zeros(len(species), dtype=np.float32)
    for i, sp in enumerate(species):
        mask = (df["species"] == sp).values
        emb = embeddings[mask]
        prob = true_class_prob[mask]
        trusted = prob > TRUSTED_PROB_THRESHOLD
        if trusted.sum() < 5:
            trusted = np.ones(len(emb), dtype=bool)
        centroid = emb[trusted].mean(axis=0)
        dist = np.linalg.norm(emb[trusted] - centroid, axis=1)
        centroids[i] = centroid
        spreads[i] = float(dist.std())
    return centroids, spreads


def min_centroid_distance(embedding: np.ndarray, centroids: np.ndarray, spreads: np.ndarray) -> float:
    """Distance to the nearest class centroid, normalized by that class's typical spread
    (a z-score-like measure -- 'how many typical within-class radii away is this?')."""
    dists = np.linalg.norm(centroids - embedding, axis=1) / np.maximum(spreads, 1e-6)
    return float(dists.min())


def calibrate_on_test_set(model, device, species, centroids, spreads):
    """Run the REAL sliding-window inference pipeline (matching /predict exactly) on whole
    test recordings, so thresholds are calibrated on the same signal shape the API produces,
    not on isolated training chunks."""
    manifests = [
        (ROOT / "data" / "processed" / "manifest.csv", ROOT / "data" / "processed" / "splits.csv"),
        (ROOT / "data" / "xc_supplement" / "manifest.csv", None),  # heldout only, no 'test' split
        (ROOT / "data" / "raw_audio_expansion" / "manifest.csv", ROOT / "data" / "raw_audio_expansion" / "splits.csv"),
    ]
    test_files = []
    for manifest_path, splits_path in manifests:
        manifest = pd.read_csv(manifest_path)
        if splits_path is None:
            continue
        splits = pd.read_csv(splits_path)
        merged = manifest.merge(splits, on=["species", "source_file"], validate="many_to_one")
        test_files.append(merged[merged["split"] == "test"][["species", "source_file"]].drop_duplicates())
    files_df = pd.concat(test_files, ignore_index=True)
    print(f"\nCalibrating on {len(files_df)} full test recordings (real sliding-window pipeline)...")

    records = []
    for _, row in tqdm(files_df.iterrows(), total=len(files_df), desc="test recordings"):
        audio_path = ROOT / row["source_file"]
        try:
            audio = load_mono_waveform(audio_path)
        except Exception:
            continue
        windows = make_windows(audio)
        per_window, aggregate, _probs = predict_windows(model, windows, species, device, top_k=2)

        top_species, top_conf = aggregate[0]
        second_conf = aggregate[1][1] if len(aggregate) > 1 else 0.0
        margin = top_conf - second_conf
        correct = top_species == row["species"]

        # Mean-pooled embedding across ALL windows of the clip, for centroid distance --
        # matching server/inference.py exactly. Deliberately NOT the single window the
        # model was most confident about for top_species: that window is selected because
        # it already looks like top_species, so it would always land near that centroid
        # regardless of how the rest of the recording actually sounds, making this check
        # unable to ever reject a real off-distribution clip.
        with torch.no_grad():
            all_wavs = torch.stack([torch.from_numpy(w.astype(np.float32)) for _, w in windows]).to(device)
            emb = model.backbone(all_wavs)["embedding"].cpu().numpy().mean(axis=0)
        centroid_dist = min_centroid_distance(emb, centroids, spreads)

        agreement = np.mean([p[0][0] == top_species for _, p in per_window])

        records.append({
            "species": row["species"], "correct": correct, "confidence": top_conf,
            "margin": margin, "centroid_dist": centroid_dist, "window_agreement": agreement,
        })

    return pd.DataFrame(records)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CHECKPOINTS_DIR / f"best_model_{CHECKPOINT_NAME}.pt", map_location=device, weights_only=False)
    species = ckpt["species"]
    model = build_model(len(species), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.species = species
    model.eval()

    centroids, spreads = compute_centroids(model, device, species)

    results = calibrate_on_test_set(model, device, species, centroids, spreads)
    results.to_csv(RESULTS_DIR / "confidence_gate_calibration.csv", index=False)

    correct = results[results["correct"]]
    incorrect = results[~results["correct"]]
    print(f"\n{len(correct)} correct, {len(incorrect)} incorrect test predictions")
    print("\n=== Signal distributions: CORRECT predictions ===")
    print(correct[["confidence", "margin", "centroid_dist", "window_agreement"]].describe())
    print("\n=== Signal distributions: INCORRECT predictions ===")
    print(incorrect[["confidence", "margin", "centroid_dist", "window_agreement"]].describe())

    # Thresholds: keep ~97% of CORRECT predictions passing (3rd percentile as the floor for
    # confidence/margin/agreement, 97th percentile as the ceiling for centroid_dist), so we
    # reject only the least-confident tail of genuine calls while catching input that looks
    # nothing like any known species.
    thresholds = {
        "min_confidence": float(np.percentile(correct["confidence"], 3)),
        "min_margin": float(np.percentile(correct["margin"], 3)),
        "max_centroid_dist": float(np.percentile(correct["centroid_dist"], 97)),
        "min_window_agreement": float(np.percentile(correct["window_agreement"], 3)),
    }
    print("\n=== Calibrated thresholds (97% of correct test predictions still pass) ===")
    print(thresholds)

    incorrect_pass_rate = (
        (incorrect["confidence"] >= thresholds["min_confidence"])
        & (incorrect["margin"] >= thresholds["min_margin"])
        & (incorrect["centroid_dist"] <= thresholds["max_centroid_dist"])
        & (incorrect["window_agreement"] >= thresholds["min_window_agreement"])
    ).mean() if len(incorrect) else float("nan")
    print(f"\nOf INCORRECT test predictions, {incorrect_pass_rate*100:.1f}% would still pass the gate "
          f"(these are misclassifications among known species, not true out-of-distribution input -- "
          f"the gate targets 'not a bird at all', not 'wrong species', so some pass-through here is expected)")

    output = {
        "species": species,
        "centroids": centroids.tolist(),
        "spreads": spreads.tolist(),
        "thresholds": thresholds,
        "checkpoint": CHECKPOINT_NAME,
    }
    with open(OUTPUT_PATH, "w") as f:
        import json
        json.dump(output, f)
    print(f"\nSaved centroids + thresholds to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
