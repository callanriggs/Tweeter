# SF Bird Call Classifier — local API server

Serves the trained model over HTTP for the Expo app to call. Runs locally on this
machine; the phone reaches it over the same WiFi network.

## Running it

```
cd C:\Users\calri\Tweeter
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` is required (not `127.0.0.1`) so devices other than this machine —
i.e. your phone — can reach it. Leave this running while you use the app.

**Find this machine's LAN IP** (needed by the app to know where to connect):

```
ipconfig
```

Look for the `IPv4 Address` under your active network adapter (currently `192.168.1.39`
on this network — it can change if your router reassigns it, e.g. after a reboot). The
app will need to hit `http://<that-ip>:8000`.

**Windows Firewall**: the first time you run this, Windows may prompt to allow Python
through the firewall for private networks — accept that, or the phone won't be able to
connect even though `curl` from this machine works fine.

**Phone and PC must be on the same WiFi network.** This won't work over cellular data
or a different network — that's the tradeoff of the local-hosting option (vs. cloud
deployment, which would work from anywhere).

## API contract

### `GET /health`
Liveness check + which model is currently loaded.
```json
{"status": "ok", "model_version": "expanded38_cleaned", "species_count": 38}
```

### `GET /species`
The full current species list. **The app should call this at startup and whenever it
wants to show what's supported — never hardcode species names.** This is what lets the
model keep growing without needing an app update.
```json
{"model_version": "expanded38_cleaned", "species_count": 38, "species": ["American Crow", "..."]}
```

### `GET /species/metadata`
Bio, photo, scientific name, and rarity tier for every species. Fetch once (e.g. app
launch) and cache client-side — this is what powers the Gallery's "show all species,
lock the ones you haven't found" view without a network call every time it opens.
```json
{
  "model_version": "expanded38_cleaned",
  "species_count": 38,
  "species": {
    "House Finch": {
      "scientific_name": "Haemorhous mexicanus",
      "bio": "The house finch is a North American bird in the finch family...",
      "image_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/...",
      "image_attribution": "Wikipedia: https://en.wikipedia.org/wiki/House_finch",
      "rarity": "Common"
    }
  }
}
```
Rarity tiers (Common → Uncommon → Rare → Epic → Legendary) reflect real SF/Bay Area
sighting frequency, curated in `scripts/enrich_species_metadata.py`'s `RARITY_TIERS` —
it's plain data, not model output.

### `POST /predict`
Multipart file upload, field name `file`. Accepts any ffmpeg-readable audio format
(m4a straight from iPhone recording, wav, mp3, ...).

```
curl -X POST http://192.168.1.39:8000/predict -F "file=@recording.m4a"
```

Response:
```json
{
  "model_version": "expanded38_cleaned",
  "duration_sec": 40.55,
  "num_windows": 16,
  "confident": true,
  "rejection_reasons": [],
  "top_prediction": {"species": "House Finch", "confidence": 0.1465},
  "alternatives": [
    {"species": "Lesser Goldfinch", "confidence": 0.1166},
    {"species": "European Starling", "confidence": 0.0939}
  ],
  "call_analysis": {
    "analyzed_window_start_sec": 15.0,
    "duration_sec": 5.0,
    "dominant_frequency_hz": 2657.0,
    "pattern": "Rapid trill",
    "spectrogram_png_base64": "iVBORw0KG..."
  },
  "windows": [
    {"start_sec": 0.0, "predictions": [{"species": "House Finch", "confidence": 0.1482}, ...]},
    {"start_sec": 2.5, "predictions": [...]}
  ]
}
```
`top_prediction`/`alternatives` are the clip-level aggregate (mean softmax across all
5-second sliding windows) — use this for the main UI. `call_analysis` describes the
*specific window the model was most confident about* for the winning species (not a
generic species-level description) — duration, dominant pitch, a call-pattern label
from onset counting, and a ready-to-display spectrogram image (base64 PNG, transparent
background, no axes — sized for a small in-app card). `windows` is the full per-window
breakdown if you want to show confidence over time or debug a weird prediction.

**`confident` / `rejection_reasons`** — the classifier is closed-set (38 species, always
outputs *some* species regardless of input), so it will confidently misclassify human
speech, silence, wind, etc. as a bird unless something else catches it. `confident: false`
means the out-of-distribution gate (`confidence_gate.py`, thresholds calibrated by
`scripts/calibrate_confidence_gate.py` against real correct predictions on the test set)
decided this recording doesn't actually look like a known species — `top_prediction` is
still populated but should be treated as unreliable/ignored by the client in that case.
`rejection_reasons` lists which specific checks failed: `low_confidence`, `low_margin`,
`far_from_known_species` (the recording's embedding doesn't sit near any known species'
typical neighborhood), `inconsistent_across_recording` (the sliding windows disagree with
each other, a symptom of noise rather than a real sustained call).

Errors return HTTP 422 with a `detail` message (e.g. corrupt/unreadable audio) or 413
if the upload exceeds 25MB.

Note on confidence scale: with 38 classes, a correct top prediction often sits around
0.15-0.4 confidence rather than the 0.8+ you might expect from a binary classifier —
softmax mass is spread across more competing classes. Look at the *margin* over the
next alternative as much as the raw number (this is exactly why `confident` is a separate
computed field rather than just a raw-confidence cutoff in the client).

## Redeploying after retraining

This is the part that matters for "keep expanding the model": when you retrain and get
a new checkpoint at `checkpoints/best_model_<run-name>.pt`,

1. If the retrain added new species: open `scripts/enrich_species_metadata.py`, add the
   new species to the appropriate tier in `RARITY_TIERS`, then run it — it only fetches
   metadata for species missing from `species_metadata.json`, so this is fast even on a
   large species list.
2. Re-run `scripts/calibrate_confidence_gate.py` (update `CHECKPOINT_NAME` at the top of
   the script to the new run's name first). This is required, not optional — the
   confidence gate's centroids and thresholds are specific to one checkpoint's embedding
   space, and a mismatch makes OOD rejection unreliable (the server prints a warning on
   startup if it detects one). This step takes a while (~30-60 min): it computes
   embeddings across the full training set plus a full sliding-window inference pass over
   every test recording to calibrate thresholds against real predictions.
3. Edit `server/deployed_model.json`, set `"run_name"` to the new run's name.
4. Restart the server process (Ctrl+C, then re-run the command above).

Nothing else changes — no app update needed, no code changes, since the app always asks
`/species` and `/species/metadata` for the current list rather than assuming a fixed one.
New species just start appearing once those two steps are done.

## Files

- `main.py` — FastAPI app, the endpoints above
- `inference.py` — model loading, audio conversion (ffmpeg), sliding-window prediction;
  reuses the same logic as `src/infer.py` (the CLI tool used during development)
- `call_analysis.py` — per-recording duration/pitch/pattern + spectrogram image, computed
  from whichever window the model was most confident about for the winning species
- `confidence_gate.py` — out-of-distribution rejection (see `confident`/`rejection_reasons`
  above); loads `confidence_gate.json`, built by `scripts/calibrate_confidence_gate.py`
- `deployed_model.json` — which checkpoint is live; the redeploy pointer described above
- `species_metadata.json` — bio/photo/rarity per species, built by
  `scripts/enrich_species_metadata.py`
