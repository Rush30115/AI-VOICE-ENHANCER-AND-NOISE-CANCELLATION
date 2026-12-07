"""Evaluate speech enhancement quality (SNR, STOI, PESQ) and save plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pesq import pesq
from pystoi import stoi

from src.degradation import simulate_wireless_degradation
from src.dsp import CHUNK_SAMPLES, HOP_LENGTH, SAMPLE_RATE, WIN_LENGTH, StreamingEnhancer
from src.server import load_model
from src.train import synthesize_formant_speech


def compute_snr(ref: np.ndarray, est: np.ndarray) -> float:
    """Compute Signal-to-Noise Ratio (dB) between reference and estimate."""
    noise = ref - est
    return float(10.0 * np.log10((np.sum(ref**2) + 1e-8) / (np.sum(noise**2) + 1e-8)))


def evaluate_audio(
    clean: np.ndarray,
    noisy: np.ndarray,
    enhanced: np.ndarray,
    out_dir: Path | None = None,
) -> dict[str, float]:
    """Compute SNR, STOI, and WB-PESQ before/after and optionally save plots + WAVs."""
    n = min(len(clean), len(noisy), len(enhanced))
    clean, noisy, enhanced = clean[:n], noisy[:n], enhanced[:n]

    metrics = {
        "snr_noisy_db": compute_snr(clean, noisy),
        "snr_enh_db": compute_snr(clean, enhanced),
        "stoi_noisy": float(stoi(clean, noisy, SAMPLE_RATE, extended=False)),
        "stoi_enh": float(stoi(clean, enhanced, SAMPLE_RATE, extended=False)),
        "pesq_noisy": float(pesq(SAMPLE_RATE, clean, noisy, "wb")),
        "pesq_enh": float(pesq(SAMPLE_RATE, clean, enhanced, "wb")),
    }
    metrics["snr_gain_db"] = metrics["snr_enh_db"] - metrics["snr_noisy_db"]

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_dir / "clean.wav"), clean, SAMPLE_RATE)
        sf.write(str(out_dir / "noisy.wav"), noisy, SAMPLE_RATE)
        sf.write(str(out_dir / "enhanced.wav"), enhanced, SAMPLE_RATE)

        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        for ax, sig, title in zip(
            axes,
            [clean, noisy, enhanced],
            ["Clean Reference", "Noisy Wireless Input", "AI Enhanced Output"],
        ):
            ax.specgram(sig, NFFT=512, Fs=SAMPLE_RATE, noverlap=384, cmap="magma")
            ax.set_title(title)
            ax.set_ylabel("Hz")
        axes[-1].set_xlabel("Time (s)")
        fig.tight_layout()
        fig.savefig(str(out_dir / "spectrogram_comparison.png"), dpi=150)
        plt.close(fig)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SpeechUNet")
    parser.add_argument("--checkpoint", default="checkpoints/speech_unet.pt")
    parser.add_argument("--clean-wav", default=None)
    parser.add_argument("--out-dir", default="outputs/eval")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    enhancer = StreamingEnhancer(model=model, device=device)

    if args.clean_wav and Path(args.clean_wav).is_file():
        clean, sr = sf.read(args.clean_wav, dtype="float32")
        if clean.ndim > 1:
            clean = clean.mean(axis=1)
        if sr != SAMPLE_RATE:
            idx = np.linspace(0, len(clean) - 1, int(len(clean) * SAMPLE_RATE / sr))
            clean = np.interp(idx, np.arange(len(clean)), clean).astype(np.float32)
    else:
        clean = synthesize_formant_speech(SAMPLE_RATE * 3, np.random.default_rng(7))

    # Pad to multiple of CHUNK_SAMPLES
    rem = len(clean) % CHUNK_SAMPLES
    if rem:
        clean = np.pad(clean, (0, CHUNK_SAMPLES - rem))

    noisy = simulate_wireless_degradation(
        clean, snr_db=5.0, noise_kind="factory", bandlimit_hz=None, rng=np.random.default_rng(9)
    )

    enhanced_chunks = [
        enhancer.process_chunk(noisy[i : i + CHUNK_SAMPLES])
        for i in range(0, len(noisy), CHUNK_SAMPLES)
    ]
    enhanced = np.concatenate(enhanced_chunks)
    delay = WIN_LENGTH - HOP_LENGTH

    metrics = evaluate_audio(
        clean[:-delay], noisy[:-delay], enhanced[delay:], out_dir=Path(args.out_dir)
    )
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
