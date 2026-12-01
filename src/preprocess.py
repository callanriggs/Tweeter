"""Chunk raw Xeno-canto recordings (0.8s-21min, all 32kHz mono 16-bit) into fixed-length
5s windows suitable for the Cnn10 backbone.

Long recordings are not simply trimmed: silence/ambient stretches dominate many of these
files (max recorded length is 21 minutes), so naive "take the first 5s" would often miss
the actual call. Instead we scan each recording with a sliding window and score windows by
a combination of RMS energy AND spectral flatness (tonality). Energy alone is a poor proxy
for "the bird is vocalizing here" — it happily picks the loudest wind gust, traffic noise,
or an overlapping different species just as readily as a real call. Spectral flatness
(low = tonal/harmonic like a bird call, high = noise-like broadband) penalizes noisy
candidates so energy-loud-but-noise-like windows lose out to genuinely call-like ones even
if slightly quieter. Short recordings are centered and zero-padded rather than looped, to
avoid introducing artificial loop-boundary clicks.
"""
import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    RAW_AUDIO_DIR, CHUNKS_DIR, MANIFEST_PATH, SAMPLE_RATE, CHUNK_SAMPLES, CHUNK_SECONDS,
    MAX_CHUNKS_PER_FILE, ENERGY_WINDOW_HOP_SECONDS, SPECIES, ROOT,
)

AUDIO_EXTENSIONS = ("*.wav", "*.mp3", "*.WAV", "*.MP3")

ENERGY_HOP_SAMPLES = int(ENERGY_WINDOW_HOP_SECONDS * SAMPLE_RATE)
MIN_SEPARATION_SAMPLES = int(CHUNK_SECONDS * 0.5 * SAMPLE_RATE)  # non-max suppression radius
RMS_FRAME = 2048
RMS_HOP = 512


def load_mono_waveform(path: Path) -> np.ndarray:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        # Defensive fallback only — the dataset was confirmed 100% consistent at 32kHz mono.
        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    return audio


def rms_envelope(audio: np.ndarray, frame=RMS_FRAME, hop=RMS_HOP) -> np.ndarray:
    if len(audio) < frame:
        return np.array([np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12)])
    n_frames = 1 + (len(audio) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = audio[idx]
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)


def flatness_envelope(audio: np.ndarray, frame=RMS_FRAME, hop=RMS_HOP) -> np.ndarray:
    """Spectral flatness per frame: ~0 = tonal/harmonic (call-like), ~1 = noise-like broadband."""
    if len(audio) < frame:
        return np.array([0.5])
    return librosa.feature.spectral_flatness(y=audio, n_fft=frame, hop_length=hop)[0]


def select_energy_windows(audio: np.ndarray, max_windows: int) -> list[int]:
    """Return start sample indices of up to `max_windows` non-overlapping windows, ranked by
    energy discounted by noisiness (spectral flatness) so loud noise loses to quieter calls."""
    n = len(audio)
    if n <= CHUNK_SAMPLES:
        return [0]

    starts = list(range(0, n - CHUNK_SAMPLES + 1, ENERGY_HOP_SAMPLES))
    if starts[-1] != n - CHUNK_SAMPLES:
        starts.append(n - CHUNK_SAMPLES)

    envelope = rms_envelope(audio)
    flatness = flatness_envelope(audio)
    frames_per_sample = RMS_HOP
    scored = []
    for s in starts:
        f0 = s // frames_per_sample
        f1 = min(len(envelope), (s + CHUNK_SAMPLES) // frames_per_sample + 1)
        energy_score = envelope[f0:f1].mean() if f1 > f0 else 0.0
        flat_f1 = min(len(flatness), f1)
        tonality = 1.0 - flatness[f0:flat_f1].mean() if flat_f1 > f0 else 0.5
        # discount noisy windows by up to 60%; never fully zero them out, since some
        # legitimately harsh bird calls also have broadband/noise-like spectral content
        score = energy_score * (1.0 - 0.6 * (1.0 - tonality))
        scored.append((score, s))
    scored.sort(key=lambda x: -x[0])

    selected = []
    for score, s in scored:
        if all(abs(s - prev) >= MIN_SEPARATION_SAMPLES for prev in selected):
            selected.append(s)
        if len(selected) >= max_windows:
            break
    return sorted(selected)


def extract_chunk(audio: np.ndarray, start: int) -> np.ndarray:
    n = len(audio)
    if n >= CHUNK_SAMPLES:
        chunk = audio[start:start + CHUNK_SAMPLES]
        if len(chunk) < CHUNK_SAMPLES:  # last window at the tail
            chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
    else:
        pad_total = CHUNK_SAMPLES - n
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        chunk = np.pad(audio, (pad_left, pad_right))
    return chunk


def peak_normalize(chunk: np.ndarray, target_peak=0.9) -> np.ndarray:
    peak = np.max(np.abs(chunk))
    if peak < 1e-6:  # near-silent chunk, leave as-is
        return chunk
    return chunk * (target_peak / peak)


def process_all(source_dir: Path = RAW_AUDIO_DIR, chunks_dir: Path = CHUNKS_DIR,
                 manifest_path: Path = MANIFEST_PATH, species_list=SPECIES):
    chunks_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = []

    for species in tqdm(species_list, desc="species"):
        species_dir = source_dir / species
        if not species_dir.exists():
            continue
        out_dir = chunks_dir / species
        out_dir.mkdir(parents=True, exist_ok=True)

        audio_files = sorted({f for pattern in AUDIO_EXTENSIONS for f in species_dir.glob(pattern)})
        for audio_path in tqdm(audio_files, desc=species, leave=False):
            try:
                audio = load_mono_waveform(audio_path)
            except Exception as e:
                skipped.append((str(audio_path), str(e)))
                continue
            source_duration = len(audio) / SAMPLE_RATE

            n_windows = 1 if source_duration <= CHUNK_SECONDS else MAX_CHUNKS_PER_FILE
            starts = select_energy_windows(audio, n_windows)

            for i, start in enumerate(starts):
                chunk = extract_chunk(audio, start)
                chunk = peak_normalize(chunk)
                chunk_tensor = torch.from_numpy(chunk.astype(np.float32))

                chunk_name = f"{audio_path.stem}_chunk{i:02d}.pt"
                chunk_path = out_dir / chunk_name
                torch.save(chunk_tensor, chunk_path)

                rows.append({
                    "species": species,
                    "source_file": str(audio_path.relative_to(ROOT)),
                    "source_duration_sec": round(source_duration, 2),
                    "chunk_index": i,
                    "chunk_path": str(chunk_path.relative_to(ROOT)),
                    "chunk_start_sec": round(start / SAMPLE_RATE, 2),
                })

    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    print(f"\nWrote {len(manifest)} chunks from {manifest['source_file'].nunique()} source files "
          f"across {manifest['species'].nunique()} species to {manifest_path}")
    print(manifest.groupby("species").size().to_string())
    if skipped:
        print(f"\n{len(skipped)} files failed to load and were skipped:")
        for path, err in skipped[:20]:
            print(f"  {path}: {err}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=str, default=None)
    parser.add_argument("--chunks-dir", type=str, default=None)
    parser.add_argument("--manifest-path", type=str, default=None)
    args = parser.parse_args()

    kwargs = {}
    if args.source_dir:
        source_dir = Path(args.source_dir).resolve()
        kwargs["source_dir"] = source_dir
        kwargs["species_list"] = sorted(p.name for p in source_dir.iterdir() if p.is_dir())
    if args.chunks_dir:
        kwargs["chunks_dir"] = Path(args.chunks_dir).resolve()
    if args.manifest_path:
        kwargs["manifest_path"] = Path(args.manifest_path).resolve()
    process_all(**kwargs)
