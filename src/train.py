"""Training script for SpeechUNet on clean/noisy speech pairs."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.degradation import simulate_wireless_degradation
from src.dsp import HOP_LENGTH, N_FFT, SAMPLE_RATE, WIN_LENGTH, compute_stft_mag_phase, reconstruct_istft
from src.model import SpeechUNet


def synthesize_formant_speech(length: int, rng: np.random.Generator) -> np.ndarray:
    """Generate varied speech-like harmonic + fricative utterances as fallback data."""
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    out = np.zeros(length, dtype=np.float32)

    # Sequence of voiced syllables + unvoiced consonant bursts + short pauses
    pos = 0
    while pos < length:
        dur = int(rng.integers(int(0.08 * SAMPLE_RATE), int(0.32 * SAMPLE_RATE)))
        end = min(pos + dur, length)
        seg_t = t[: end - pos]
        mode = rng.random()
        if mode < 0.18:
            # Pause
            pass
        elif mode < 0.35:
            # Unvoiced fricative / consonant burst (2.5-6 kHz)
            burst = rng.standard_normal(end - pos).astype(np.float32) * 0.18
            env = np.hanning(end - pos).astype(np.float32)
            out[pos:end] += burst * env
        else:
            # Voiced vowel with pitch glide + harmonics (F0 95-240 Hz)
            f0_start = float(rng.uniform(95.0, 230.0))
            f0_end = f0_start * float(rng.uniform(0.85, 1.18))
            f0 = np.linspace(f0_start, f0_end, end - pos, dtype=np.float32)
            phase = 2.0 * np.pi * np.cumsum(f0) / SAMPLE_RATE
            sig = np.zeros(end - pos, dtype=np.float32)
            for k in range(1, 10):
                amp = (1.0 / (k**1.15)) * float(rng.uniform(0.5, 1.3))
                sig += amp * np.sin(k * phase)
            env = np.hanning(end - pos).astype(np.float32)
            out[pos:end] += 0.45 * sig * env
        pos = end

    peak = float(np.max(np.abs(out))) + 1e-8
    return (out / peak * 0.85).astype(np.float32)


class SpeechEnhancementDataset(Dataset):
    """Pairs clean 2-second speech segments with wirelessly degraded noisy versions."""

    def __init__(
        self,
        clean_files: list[Path],
        n_samples: int = 400,
        segment_sec: float = 2.0,
        seed: int = 42,
    ) -> None:
        self.clean_files = clean_files
        self.n_samples = n_samples
        self.seg_len = int(segment_sec * SAMPLE_RATE)
        self.rng = np.random.default_rng(seed)
        self.clips: list[np.ndarray] = []

        for path in clean_files:
            audio, sr = sf.read(str(path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SAMPLE_RATE:
                # Linear resample for arbitrary WAV sample rates
                old_idx = np.linspace(0, len(audio) - 1, int(len(audio) * SAMPLE_RATE / sr))
                audio = np.interp(old_idx, np.arange(len(audio)), audio).astype(np.float32)
            if len(audio) >= self.seg_len:
                self.clips.append(audio)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(10000 + idx)
        if self.clips:
            clip = self.clips[idx % len(self.clips)]
            start = int(rng.integers(0, len(clip) - self.seg_len + 1))
            clean = clip[start : start + self.seg_len].copy()
        else:
            clean = synthesize_formant_speech(self.seg_len, rng)

        peak = float(np.max(np.abs(clean)))
        if peak > 1e-4:
            clean = clean / peak * float(rng.uniform(0.5, 0.9))

        kind = str(rng.choice(["factory", "road", "wind", "white"]))
        if rng.random() < 0.12:
            # Near-clean speech so the model preserves natural voice clarity
            snr_db = float(rng.uniform(20.0, 30.0))
            reverb_rt60 = None
            bandlimit = None
        else:
            snr_db = float(rng.uniform(-2.0, 16.0))
            reverb_rt60 = float(rng.uniform(0.15, 0.55)) if rng.random() < 0.70 else None
            bandlimit = float(rng.choice([5500.0, 7900.0])) if rng.random() < 0.4 else None
        noisy = simulate_wireless_degradation(
            clean,
            snr_db=snr_db,
            noise_kind=kind,
            bandlimit_hz=bandlimit if (bandlimit is not None and bandlimit < 7500.0) else None,
            reverb_rt60=reverb_rt60,
            rng=rng,
        )
        return torch.from_numpy(noisy), torch.from_numpy(clean)


def train(
    clean_dir: str = "data/clean",
    checkpoint_out: str = "checkpoints/speech_unet.pt",
    epochs: int = 12,
    batch_size: int = 16,
    n_samples: int = 512,
    lr: float = 1e-3,
) -> Path:
    """Train SpeechUNet and save the best checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clean_paths = sorted(
        [Path(p) for ext in ("wav", "flac") for p in glob.glob(f"{clean_dir}/**/*.{ext}", recursive=True)]
    )
    print(f"[train] device={device}, real_clean_files={len(clean_paths)}, samples/epoch={n_samples}")

    dataset = SpeechEnhancementDataset(clean_paths, n_samples=n_samples)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = SpeechUNet(base_channels=24).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out_path = Path(checkpoint_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for noisy, clean in loader:
            noisy = noisy.to(device)
            clean = clean.to(device)

            noisy_mag, noisy_phase = compute_stft_mag_phase(noisy, N_FFT, HOP_LENGTH, WIN_LENGTH)
            clean_mag, _ = compute_stft_mag_phase(clean, N_FFT, HOP_LENGTH, WIN_LENGTH)

            mask = model(torch.log1p(noisy_mag).unsqueeze(1)).squeeze(1)
            enh_mag = noisy_mag * mask
            enh_wav = reconstruct_istft(enh_mag, noisy_phase, clean.shape[-1], N_FFT, HOP_LENGTH, WIN_LENGTH)

            mag_loss = F.l1_loss(torch.log1p(enh_mag), torch.log1p(clean_mag))
            wav_loss = F.l1_loss(enh_wav, clean)
            loss = mag_loss + 0.5 * wav_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        avg_loss = total_loss / max(len(loader), 1)
        print(f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), out_path)

    print(f"[train] Saved best checkpoint ({best_loss:.4f}) -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpeechUNet")
    parser.add_argument("--clean-dir", default="data/clean")
    parser.add_argument("--out", default="checkpoints/speech_unet.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--samples", type=int, default=512)
    args = parser.parse_args()
    train(
        clean_dir=args.clean_dir,
        checkpoint_out=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_samples=args.samples,
    )


if __name__ == "__main__":
    main()
