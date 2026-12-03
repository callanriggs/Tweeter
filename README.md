# Tweeter 🐦

A Shazam-style bird call identifier: record a bird call on your phone, and get back a
species match with a confidence score, alternative guesses, call analysis, and a
rarity-tiered collection that fills in as you find more species.

Built end-to-end: audio data collection → model training → a FastAPI inference server →
a native iOS app (Expo / React Native).

## Demo

<table align="center">
  <tr>
    <td align="center" valign="top" width="50%">
      <img src="docs/tweeter-1-identify.gif" width="300" alt="Recording a bird call in the app and getting a species match with a confidence score"><br>
      <sub><b>Identify.</b> Tap Listen, record the call, and get a species match with a confidence score, alternative guesses and a breakdown of the call.</sub>
    </td>
    <td align="center" valign="top" width="50%">
      <img src="docs/tweeter-2-gallery.gif" width="300" alt="The species gallery: found birds shown with photos, the rest as question marks, grouped by rarity"><br>
      <sub><b>Collect.</b> Every species you identify fills in a rarity-tiered gallery: 38 to find, from common to rare.</sub>
    </td>
  </tr>
</table>

## Highlights

- **38-species classifier** (17 curated SF Bay Area species + 21 added via Xeno-canto),
  built by transfer learning on top of [PANNs Cnn10](https://github.com/qiuqiangkong/audioset_tagging_cnn)
  (AudioSet-pretrained audio tagging CNN).
- **89.8% test accuracy** on the full 38-class held-out test set (per-class precision/recall/F1
  in [`results/`](results/)), with out-of-distribution rejection so non-bird audio (speech,
  silence, noise) is flagged as "no confident match" instead of forced into a wrong class.
- **Full pipeline, not just a notebook**: data collection (Xeno-canto API pull + local
  recordings), preprocessing/chunking, train/val/test splitting stratified by species,
  training with a frozen-then-unfrozen backbone schedule, evaluation, and a deployable
  inference server — all scripted and reproducible.
- **A real mobile app**, not a demo script: Expo/React Native, on-device SQLite for a
  persistent "collection," waveform recording UI, rarity-based celebration effects, and a
  species gallery — all running through Expo Go with no Mac/Xcode required.

## Architecture

```
┌─────────────────┐       audio file        ┌──────────────────────┐
│   iOS App        │ ───────────────────────▶ │  FastAPI server       │
│  (Expo / RN)     │ ◀─────────────────────── │  server/main.py       │
│  src/app, src/lib│   prediction + metadata   │  server/inference.py │
└─────────────────┘                           └──────────┬────────────┘
       │ SQLite (sightings, species)                      │ loads
       ▼                                                   ▼
  local "collection"                           ┌──────────────────────┐
                                                │  PANNs Cnn10 backbone │
                                                │  (checkpoints/*.pt)   │
                                                └──────────────────────┘
```

- **`src/`** — training pipeline: `model.py` (PANNs Cnn10 adapted for N-class transfer
  learning), `train.py`, `dataset.py`, `preprocess.py`, `augment.py`, `evaluate.py`,
  `split.py` / `expansion_split.py` / `xc_split.py`.
- **`scripts/`** — data collection and maintenance: `pull_xeno_canto.py`, `audit_recordings.py`,
  `find_outlier_recordings.py`, `calibrate_confidence_gate.py`, `enrich_species_metadata.py`,
  `download_pretrained.py`.
- **`server/`** — FastAPI inference API (`/health`, `/species`, `/species/metadata`,
  `/predict`) that loads a trained checkpoint and serves predictions with call analysis and
  confidence gating. See [`server/README.md`](server/README.md) for endpoint details and
  the retrain-and-redeploy flow.
- **`app/`** — the iOS client (Expo Router, SQLite, `expo-audio`). See
  [`app/README.md`](app/README.md) for setup and design notes.
- **`results/`** — training logs, confusion matrices, and per-class metrics for every
  model iteration (baseline → combined → expanded38 → expanded38 cleaned).

## Results

The deployed model (`expanded38_cleaned`, see [`server/deployed_model.json`](server/deployed_model.json))
reaches **89.8% accuracy** across 38 species on the held-out test set. Per-class
precision/recall/F1 and confusion matrices for every training run are in
[`results/`](results/) — see `per_class_metrics_expanded38_cleaned_full_test.csv` and
`confusion_matrix_expanded38_cleaned_full_test.png`.

## Running it locally

**1. Install dependencies** (Python 3.11+, from the project root):
```bash
pip install -r requirements.txt
```

**2. Start the backend**:
```bash
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

**3. Start the app** — see [`app/README.md`](app/README.md) for the full walkthrough
(Expo Go on iPhone, no Mac/Xcode required):
```bash
cd app
npx expo start
```

Model checkpoints and training data aren't included in this repo (see below) — the
pipeline scripts in `src/` and `scripts/` reproduce them from scratch via Xeno-canto and/or
your own recordings.

## What's not in this repo

Large/generated artifacts are intentionally excluded via `.gitignore`:
- `checkpoints/` — trained model weights (`.pt` files)
- `models/pretrained/` — the downloaded PANNs Cnn10 base checkpoint
- `data/raw_audio*`, `data/processed/`, `data/xc_supplement/` — audio datasets
- `venv/`, `app/node_modules/` — dependencies (reinstall via `requirements.txt` / `npm install`)

## Tech stack

**ML**: PyTorch, torchaudio, torchlibrosa, scikit-learn, librosa
**Backend**: FastAPI, uvicorn
**App**: Expo / React Native, expo-router, expo-sqlite, expo-audio, Reanimated

## License

The code is released under the [MIT License](LICENSE). Bird recordings from Xeno-canto keep the Creative Commons license each recordist chose; they are not covered by this license.
