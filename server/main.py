"""Local FastAPI backend serving the SF bird call classifier.

Run with:  python -m uvicorn server.main:app --host 0.0.0.0 --port 8000
(from the project root, with the venv active)

Endpoints:
  GET  /health           - liveness + which model is currently loaded
  GET  /species          - the full current species list (fetch this dynamically in the app;
                            never hardcode species names client-side, since the list grows over time)
  GET  /species/metadata - bio/photo/rarity for every species (fetch once, cache client-side;
                            this is what powers the Gallery's "show all, lock undiscovered" view)
  POST /predict          - upload an audio file (any ffmpeg-readable format: m4a, wav, mp3, ...),
                            get back a top prediction + alternatives + call analysis + per-window breakdown

To deploy a newly retrained model without touching the app: edit server/deployed_model.json's
run_name to the new checkpoint's --run-name, then restart this process. If the retrain added
new species, also re-run scripts/enrich_species_metadata.py first (add a rarity tier for any
new species in that script's RARITY_TIERS before running it) so /species/metadata stays complete.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.inference import PredictionEngine

DEPLOYED_MODEL_CONFIG = Path(__file__).resolve().parent / "deployed_model.json"
SPECIES_METADATA_PATH = Path(__file__).resolve().parent / "species_metadata.json"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25MB, generous for a few minutes of compressed audio

app = FastAPI(title="SF Bird Call Classifier API")

# Permissive CORS: this server is local-network-only for now (not exposed to the internet),
# so the usual cross-origin risk doesn't apply. Tighten this if it's ever deployed publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

with open(DEPLOYED_MODEL_CONFIG) as f:
    _config = json.load(f)
engine = PredictionEngine(run_name=_config["run_name"])
print(f"Loaded model '{_config['run_name']}': {engine.info['species_count']} species, "
      f"val_acc={engine.info['val_acc']}")

with open(SPECIES_METADATA_PATH, encoding="utf-8") as f:
    species_metadata = json.load(f)
missing_metadata = [sp for sp in engine.species if sp not in species_metadata]
if missing_metadata:
    print(f"WARNING: {len(missing_metadata)} species have no metadata entry (run "
          f"scripts/enrich_species_metadata.py): {missing_metadata}")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": engine.run_name,
        "species_count": engine.info["species_count"],
    }


@app.get("/species")
def species():
    return {
        "model_version": engine.run_name,
        "species_count": engine.info["species_count"],
        "species": engine.species,
    }


@app.get("/species/metadata")
def species_metadata_endpoint():
    return {
        "model_version": engine.run_name,
        "species_count": engine.info["species_count"],
        "species": species_metadata,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    suffix = Path(file.filename or "upload").suffix or ".m4a"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        size = 0
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                tmp_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large (max 25MB)")
            tmp.write(chunk)

    try:
        result = engine.predict_file(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not process audio: {e}")
    finally:
        tmp_path.unlink(missing_ok=True)

    return JSONResponse(result)
