"""Per-recording call analysis: pick the window the model was most confident about for the
winning species, then describe *that specific audio* (not a generic species blurb) — duration,
dominant pitch, a simple call-pattern label, and a mel-spectrogram image for the UI.
"""
import base64
import io
import sys
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import SAMPLE_RATE

ONSET_FRAME_LENGTH = 2048
ONSET_HOP_LENGTH = 512


def pattern_label(audio: np.ndarray) -> str:
    onset_frames = librosa.onset.onset_detect(
        y=audio, sr=SAMPLE_RATE, hop_length=ONSET_HOP_LENGTH, backtrack=False,
    )
    n_onsets = len(onset_frames)
    if n_onsets <= 1:
        return "Single note call"
    elif n_onsets <= 4:
        return "Short phrase"
    elif n_onsets <= 9:
        return "Repeated call"
    else:
        return "Rapid trill"


def dominant_frequency_hz(audio: np.ndarray) -> float:
    centroid = librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE)
    return float(np.mean(centroid))


def spectrogram_base64_png(audio: np.ndarray) -> str:
    S = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_fft=1024, hop_length=320, n_mels=64, fmin=50, fmax=14000)
    S_db = librosa.power_to_db(S, ref=np.max)

    fig, ax = plt.subplots(figsize=(4, 2.2), dpi=130)
    ax.imshow(S_db, aspect="auto", origin="lower", cmap="magma")
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def analyze_call(windows: list, probs: np.ndarray, species: list, top_species: str) -> tuple[dict, np.ndarray]:
    """windows: [(start_sec, audio_array), ...] from src.infer.make_windows
    probs: [n_windows, n_species] from src.infer.predict_windows
    top_species: the winning aggregate prediction -- we analyze whichever window the
    model was individually most confident about for THIS species.

    Returns (call_analysis_dict, analyzed_audio) -- the caller (server/inference.py) reuses
    analyzed_audio to compute the embedding for the confidence gate, so both features are
    guaranteed to describe the exact same window."""
    species_idx = species.index(top_species)
    best_window_idx = int(np.argmax(probs[:, species_idx]))
    start_sec, audio = windows[best_window_idx]

    result = {
        "analyzed_window_start_sec": round(start_sec, 2),
        "duration_sec": round(len(audio) / SAMPLE_RATE, 2),
        "dominant_frequency_hz": round(dominant_frequency_hz(audio), 0),
        "pattern": pattern_label(audio),
        "spectrogram_png_base64": spectrogram_base64_png(audio),
    }
    return result, audio
