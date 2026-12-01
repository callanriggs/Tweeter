"""Reusable prediction engine for the API server: loads a checkpoint once, converts
arbitrary uploaded audio (m4a from iPhone, wav, mp3, ...) to the pipeline's expected
32kHz mono format via ffmpeg, and runs the same sliding-window inference as src/infer.py.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import SAMPLE_RATE
from src.preprocess import load_mono_waveform
from src.infer import make_windows, load_checkpoint, predict_windows
from server.call_analysis import analyze_call
from server import confidence_gate

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


def convert_to_wav(input_path: Path, output_path: Path) -> None:
    """Convert any ffmpeg-readable audio (m4a, mp3, wav, ...) to 32kHz mono PCM WAV."""
    result = subprocess.run(
        [FFMPEG_EXE, "-y", "-i", str(input_path), "-ac", "1", "-ar", str(SAMPLE_RATE), str(output_path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr[-2000:]}")


class PredictionEngine:
    """Loads one checkpoint once and serves predictions against it for the process lifetime.

    To deploy a newly retrained model: update server/deployed_model.json's run_name and
    restart the server process — nothing else changes, since the species list is always
    served dynamically (see /species) rather than hardcoded in any client.
    """

    def __init__(self, run_name: str):
        self.run_name = run_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.checkpoint, self.species = load_checkpoint(run_name, self.device)
        if confidence_gate.GATE_SPECIES != self.species:
            print("WARNING: confidence_gate.json's species list doesn't match the loaded model's — "
                  "re-run scripts/calibrate_confidence_gate.py against this checkpoint. "
                  "OOD rejection will be unreliable until then.")

    @property
    def info(self) -> dict:
        return {
            "run_name": self.run_name,
            "epoch": self.checkpoint["epoch"],
            "val_acc": round(float(self.checkpoint["val_acc"]), 4),
            "species_count": len(self.species),
            "species": self.species,
        }

    def predict_file(self, input_path: Path, top_k: int = 5) -> dict:
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "converted.wav"
            convert_to_wav(input_path, wav_path)
            audio = load_mono_waveform(wav_path)

        duration_sec = len(audio) / SAMPLE_RATE
        windows = make_windows(audio)
        per_window, aggregate, probs = predict_windows(self.model, windows, self.species, self.device, top_k=top_k)

        top_species = aggregate[0][0]
        top_confidence = aggregate[0][1]
        margin = top_confidence - (aggregate[1][1] if len(aggregate) > 1 else 0.0)
        window_agreement = float(np.mean([preds[0][0] == top_species for _, preds in per_window]))

        call_analysis_dict, _ = analyze_call(windows, probs, self.species, top_species)
        with torch.no_grad():
            # Use the whole clip's mean-pooled embedding for the OOD check, not the single
            # window analyze_call() cherry-picked as the model's best case for top_species --
            # that window is selected *because* it already looks like top_species, so it
            # would always pass the centroid-distance check regardless of how the rest of
            # the recording actually sounds (e.g. one guitar pluck that briefly resembles a
            # call, surrounded by audio that doesn't).
            all_wavs = torch.stack([torch.from_numpy(w.astype(np.float32)) for _, w in windows]).to(self.device)
            embedding = self.model.backbone(all_wavs)["embedding"].cpu().numpy().mean(axis=0)
        gate_result = confidence_gate.evaluate(embedding, top_confidence, margin, window_agreement)

        return {
            "model_version": self.run_name,
            "duration_sec": round(duration_sec, 2),
            "num_windows": len(windows),
            "confident": gate_result["confident"],
            "rejection_reasons": gate_result["failed_checks"],
            "top_prediction": {"species": top_species, "confidence": round(top_confidence, 4)},
            "alternatives": [{"species": sp, "confidence": round(p, 4)} for sp, p in aggregate[1:]],
            "call_analysis": call_analysis_dict,
            "windows": [
                {
                    "start_sec": round(t, 2),
                    "predictions": [{"species": sp, "confidence": round(p, 4)} for sp, p in preds],
                }
                for t, preds in per_window
            ],
        }
