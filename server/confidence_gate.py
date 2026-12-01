"""Out-of-distribution rejection: the classifier is a closed-set 38-way model, so it's
mathematically forced to output *some* species for any input -- softmax always sums to 1
regardless of whether the audio resembles anything it was trained on. This module decides
whether a prediction should actually be trusted, using thresholds calibrated offline (see
scripts/calibrate_confidence_gate.py) against real correct predictions on the test set:

  - confidence / margin: how sure the model is, and by how much it beat the runner-up
  - centroid_dist: whether the audio's embedding actually falls near *any* known species'
    typical embedding neighborhood (not just which one scored highest)
  - window_agreement: whether the sliding windows agree with each other, or are scattered
    (scattered predictions are a symptom of noise/non-call content, not a real bird call)
"""
import json
from pathlib import Path

import numpy as np

_GATE_PATH = Path(__file__).resolve().parent / "confidence_gate.json"

with open(_GATE_PATH) as f:
    _gate = json.load(f)

GATE_SPECIES = _gate["species"]
_CENTROIDS = np.array(_gate["centroids"], dtype=np.float32)
_SPREADS = np.array(_gate["spreads"], dtype=np.float32)
THRESHOLDS = _gate["thresholds"]


def _min_centroid_distance(embedding: np.ndarray) -> float:
    dists = np.linalg.norm(_CENTROIDS - embedding, axis=1) / np.maximum(_SPREADS, 1e-6)
    return float(dists.min())


def evaluate(embedding: np.ndarray, confidence: float, margin: float, window_agreement: float) -> dict:
    centroid_dist = _min_centroid_distance(embedding)

    failed_checks = []
    if confidence < THRESHOLDS["min_confidence"]:
        failed_checks.append("low_confidence")
    if margin < THRESHOLDS["min_margin"]:
        failed_checks.append("low_margin")
    if centroid_dist > THRESHOLDS["max_centroid_dist"]:
        failed_checks.append("far_from_known_species")
    if window_agreement < THRESHOLDS["min_window_agreement"]:
        failed_checks.append("inconsistent_across_recording")

    return {
        "confident": len(failed_checks) == 0,
        "failed_checks": failed_checks,
        "centroid_dist": round(centroid_dist, 3),
        "window_agreement": round(window_agreement, 3),
    }
