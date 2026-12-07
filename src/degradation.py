"""Wireless speech degradation simulator (noise, band-limiting, low-bitrate)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from src.dsp import SAMPLE_RATE


def add_noise_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix noise into clean speech at the target SNR (dB)."""
    clean = np.asarray(clean, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)

    if len(noise) < len(clean):
        reps = int(np.ceil(len(clean) / max(len(noise), 1)))
        noise = np.tile(noise, reps)
    noise = noise[: len(clean)]

    clean_rms = float(np.sqrt(np.mean(clean**2)) + 1e-8)
    noise_rms = float(np.sqrt(np.mean(noise**2)) + 1e-8)
    target_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (target_noise_rms / noise_rms)
    mixed = clean + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def generate_realistic_noise(
    length: int,
    kind: str = "factory",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize realistic colored/modulated noise profiles for training & testing."""
    if rng is None:
        rng = np.random.default_rng()

    white = rng.standard_normal(length).astype(np.float32)
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE

    if kind == "white":
        noise = white
    elif kind == "road":
        # Pink/brownian low-frequency rumble + tire hiss
        sos = butter(4, 900.0, btype="low", fs=SAMPLE_RATE, output="sos")
        rumble = sosfilt(sos, white).astype(np.float32)
        noise = 0.85 * rumble + 0.15 * white
    elif kind == "factory":
        # Hum harmonics (50/100/150 Hz) + broadband machinery noise
        hum = (
            0.3 * np.sin(2 * np.pi * 50.0 * t)
            + 0.2 * np.sin(2 * np.pi * 100.0 * t)
            + 0.1 * np.sin(2 * np.pi * 150.0 * t)
        ).astype(np.float32)
        sos = butter(3, [200.0, 3500.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        machinery = sosfilt(sos, white).astype(np.float32)
        noise = hum + 0.7 * machinery
    elif kind == "wind":
        # Slow amplitude-modulated low-frequency gusts
        sos_gust = butter(3, 4.0, btype="low", fs=SAMPLE_RATE, output="sos")
        env = np.abs(sosfilt(sos_gust, rng.standard_normal(length))) + 0.2
        sos_lp = butter(4, 500.0, btype="low", fs=SAMPLE_RATE, output="sos")
        noise = (sosfilt(sos_lp, white) * env).astype(np.float32)
    else:
        noise = white

    noise = noise / (float(np.max(np.abs(noise))) + 1e-8)
    return noise.astype(np.float32)


def add_room_reverb(
    clean: np.ndarray,
    rt60_s: float = 0.35,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Convolve clean speech with a synthetic room impulse response (early reflections + tail)."""
    if rng is None:
        rng = np.random.default_rng()
    if rt60_s <= 0.02:
        return np.asarray(clean, dtype=np.float32)

    rir_len = max(int(rt60_s * SAMPLE_RATE), 64)
    t = np.arange(rir_len, dtype=np.float32) / SAMPLE_RATE
    # Decay rate so energy drops 60 dB at rt60_s
    tau = rt60_s / 6.907755
    tail = rng.standard_normal(rir_len).astype(np.float32) * np.exp(-t / tau)
    # Direct path at index 0 + sparse early reflections
    rir = np.zeros(rir_len, dtype=np.float32)
    rir[0] = 1.0
    for _ in range(int(rng.integers(4, 10))):
        delay = int(rng.integers(int(0.005 * SAMPLE_RATE), min(int(0.06 * SAMPLE_RATE), rir_len)))
        rir[delay] += float(rng.uniform(0.15, 0.45)) * (1.0 if rng.random() > 0.5 else -1.0)
    rir += tail * float(rng.uniform(0.12, 0.32))
    rir /= float(np.sqrt(np.sum(rir * rir)) + 1e-8)

    reverb = fftconvolve(clean, rir, mode="full")[: len(clean)].astype(np.float32)
    peak = float(np.max(np.abs(reverb)))
    if peak > 0.99:
        reverb = reverb * (0.99 / peak)
    return reverb


def simulate_wireless_degradation(
    clean: np.ndarray,
    snr_db: float = 5.0,
    noise_kind: str = "factory",
    bandlimit_hz: float | None = 3800.0,
    quant_bits: int | None = None,
    reverb_rt60: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply optional room reverb + noise + wireless band-limiting + quantization."""
    src = add_room_reverb(clean, rt60_s=reverb_rt60, rng=rng) if reverb_rt60 else clean
    noise = generate_realistic_noise(len(src), kind=noise_kind, rng=rng)
    degraded = add_noise_at_snr(src, noise, snr_db=snr_db)

    if bandlimit_hz is not None and bandlimit_hz < SAMPLE_RATE / 2:
        sos = butter(4, bandlimit_hz, btype="low", fs=SAMPLE_RATE, output="sos")
        degraded = sosfilt(sos, degraded).astype(np.float32)

    if quant_bits is not None and 2 <= quant_bits <= 12:
        levels = float(2 ** (quant_bits - 1) - 1)
        degraded = np.round(np.clip(degraded, -1.0, 1.0) * levels) / levels

    return np.clip(degraded, -1.0, 1.0).astype(np.float32)
