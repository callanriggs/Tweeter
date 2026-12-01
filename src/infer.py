"""Run inference on an arbitrary audio file: slide 5s windows across the whole clip (not
just peak-energy windows, since for a real unknown recording we want to see how the model
behaves everywhere, including on traffic-noise-dominated stretches) and report both
per-window and clip-level aggregated predictions.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CHECKPOINTS_DIR, SAMPLE_RATE, CHUNK_SAMPLES, SPECIES, ALL_SPECIES
from src.preprocess import load_mono_waveform, peak_normalize
from src.model import build_model

WINDOW_HOP_SECONDS = 2.5
HOP_SAMPLES = int(WINDOW_HOP_SECONDS * SAMPLE_RATE)


def make_windows(audio: np.ndarray) -> list[tuple[float, np.ndarray]]:
    n = len(audio)
    if n <= CHUNK_SAMPLES:
        chunk = np.pad(audio, (0, CHUNK_SAMPLES - n))
        return [(0.0, peak_normalize(chunk))]

    windows = []
    starts = list(range(0, n - CHUNK_SAMPLES + 1, HOP_SAMPLES))
    if starts[-1] != n - CHUNK_SAMPLES:
        starts.append(n - CHUNK_SAMPLES)
    for s in starts:
        chunk = audio[s:s + CHUNK_SAMPLES]
        windows.append((s / SAMPLE_RATE, peak_normalize(chunk)))
    return windows


def load_checkpoint(run_name: str, device):
    ckpt_path = CHECKPOINTS_DIR / f"best_model_{run_name}.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    species = ckpt["species"]
    assert species in (SPECIES, ALL_SPECIES), \
        "Checkpoint species list doesn't match either the 17-class or 38-class config lists"
    model = build_model(len(species), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt, species


@torch.no_grad()
def predict_windows(model, windows, species, device, top_k=3):
    """Returns (per_window top-k, aggregate top-k, full probs array [n_windows, n_species]).

    The full probs array lets a caller find which window the model was most confident
    about for a *specific* species (e.g. the winning aggregate prediction), even if that
    species wasn't in that window's own top-k — used by server/call_analysis.py to pick
    the window to analyze/visualize.
    """
    wavs = torch.stack([torch.from_numpy(w.astype(np.float32)) for _, w in windows]).to(device)
    logits = model(wavs)
    probs = torch.softmax(logits, dim=1).cpu().numpy()

    per_window = []
    for (t, _), p in zip(windows, probs):
        top_idx = np.argsort(-p)[:top_k]
        per_window.append((t, [(species[i], float(p[i])) for i in top_idx]))

    mean_probs = probs.mean(axis=0)
    top_idx = np.argsort(-mean_probs)[:top_k]
    aggregate = [(species[i], float(mean_probs[i])) for i in top_idx]
    return per_window, aggregate, probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_path", type=str)
    parser.add_argument("--run-names", type=str, nargs="+", default=["unfreeze3", "combined"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audio_path = Path(args.audio_path)

    audio = load_mono_waveform(audio_path)
    duration = len(audio) / SAMPLE_RATE
    windows = make_windows(audio)
    print(f"Loaded {audio_path.name}: {duration:.1f}s -> {len(windows)} sliding 5s windows ({WINDOW_HOP_SECONDS}s hop)\n")

    for run_name in args.run_names:
        model, ckpt, species = load_checkpoint(run_name, device)
        print(f"=== Model: {run_name} (epoch {ckpt['epoch']}, val_acc {ckpt['val_acc']:.3f}, {len(species)} classes) ===")

        per_window, aggregate, _probs = predict_windows(model, windows, species, device)

        print("Per-window top prediction:")
        for t, preds in per_window:
            top_sp, top_p = preds[0]
            others = ", ".join(f"{sp} {p:.2f}" for sp, p in preds[1:])
            print(f"  t={t:5.1f}s  {top_sp:24s} {top_p:.3f}   (also: {others})")

        print("\nClip-level aggregate (mean softmax across all windows):")
        for sp, p in aggregate:
            print(f"  {sp:26s} {p:.3f}")
        print()


if __name__ == "__main__":
    main()
