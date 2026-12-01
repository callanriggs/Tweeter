"""Waveform-domain augmentation for bird call chunks.

Applied stochastically, per-sample, only on the training split. Time/frequency masking
(SpecAugment) is deliberately NOT implemented here — it's already built into the Cnn10
backbone (self.spec_augmenter, active whenever the model is in .train() mode) and operates
directly on the log-mel spectrogram the model computes internally, which is the more
standard place for it to happen.

Note on "background noise mixing": there's no environmental noise corpus (traffic, wind,
etc.) in this repo, so background mixing here uses OTHER randomly-sampled training chunks
(any species) layered in at low relative amplitude — this both simulates the
multi-species-audible-in-one-recording reality of field audio and acts as a mild mixup-style
regularizer. A real ambient-noise corpus (e.g. ESC-50/MUSAN) would be a reasonable upgrade
later, but isn't available offline right now.
"""
import random

import numpy as np
import torch
import librosa

from src.config import SAMPLE_RATE, CHUNK_SAMPLES


def add_white_noise(wav: torch.Tensor, snr_db_range=(8, 30)) -> torch.Tensor:
    snr_db = random.uniform(*snr_db_range)
    signal_power = wav.pow(2).mean().clamp_min(1e-12)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = torch.randn_like(wav) * noise_power.sqrt()
    return wav + noise


def pitch_shift(wav: torch.Tensor, semitone_range=(-2.0, 2.0)) -> torch.Tensor:
    n_steps = random.uniform(*semitone_range)
    shifted = librosa.effects.pitch_shift(wav.numpy(), sr=SAMPLE_RATE, n_steps=n_steps)
    shifted = np.resize(shifted, CHUNK_SAMPLES)  # pitch_shift preserves length; resize just guards edge cases
    return torch.from_numpy(shifted.astype(np.float32))


def gain_jitter(wav: torch.Tensor, db_range=(-6.0, 6.0)) -> torch.Tensor:
    db = random.uniform(*db_range)
    factor = 10 ** (db / 20)
    return wav * factor


def time_shift(wav: torch.Tensor, max_frac=0.3) -> torch.Tensor:
    max_shift = int(CHUNK_SAMPLES * max_frac)
    shift = random.randint(-max_shift, max_shift)
    return torch.roll(wav, shifts=shift)


def mix_background(wav: torch.Tensor, other: torch.Tensor, snr_db_range=(3, 15)) -> torch.Tensor:
    snr_db = random.uniform(*snr_db_range)
    signal_power = wav.pow(2).mean().clamp_min(1e-12)
    other_power = other.pow(2).mean().clamp_min(1e-12)
    target_other_power = signal_power / (10 ** (snr_db / 10))
    scale = (target_other_power / other_power).sqrt()
    return wav + other * scale


class Augmenter:
    """Applies a random subset of augmentations to a waveform chunk.

    `other_chunk_fn`, if given, is called to lazily fetch a random other training chunk
    for background mixing (kept lazy so we don't load audio we won't use).
    """

    def __init__(
        self,
        p_noise=0.5,
        p_pitch=0.3,
        p_gain=0.5,
        p_time_shift=0.5,
        p_background=0.4,
        other_chunk_fn=None,
    ):
        self.p_noise = p_noise
        self.p_pitch = p_pitch
        self.p_gain = p_gain
        self.p_time_shift = p_time_shift
        self.p_background = p_background
        self.other_chunk_fn = other_chunk_fn

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p_pitch:
            wav = pitch_shift(wav)
        if random.random() < self.p_time_shift:
            wav = time_shift(wav)
        if self.other_chunk_fn is not None and random.random() < self.p_background:
            wav = mix_background(wav, self.other_chunk_fn())
        if random.random() < self.p_noise:
            wav = add_white_noise(wav)
        if random.random() < self.p_gain:
            wav = gain_jitter(wav)
        peak = wav.abs().max()
        if peak > 1.0:
            wav = wav / peak  # keep post-augmentation amplitude in a sane range
        return wav
