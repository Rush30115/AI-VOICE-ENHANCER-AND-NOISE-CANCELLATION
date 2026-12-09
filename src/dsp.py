"""Streaming STFT + Overlap-Add (OLA) DSP utilities for 16 kHz speech enhancement."""

from __future__ import annotations

import numpy as np
import torch
from scipy.signal import butter, sosfilt, sosfilt_zi

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 128
WIN_LENGTH = 512
CHUNK_SAMPLES = 256  # 16 ms @ 16 kHz


def _periodic_hann(length: int) -> np.ndarray:
    """Periodic Hann window matching torch.hann_window(..., periodic=True)."""
    return np.hanning(length + 1)[:-1].astype(np.float32)


def compute_stft_mag_phase(
    audio: torch.Tensor,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute STFT magnitude and unit-phase complex tensor for batched 1D audio."""
    window = torch.hann_window(win_length, periodic=True, device=audio.device)
    spec = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
        center=True,
    )
    mag = spec.abs()
    phase = spec / mag.clamp(min=1e-8)
    return mag, phase


def reconstruct_istft(
    mag: torch.Tensor,
    phase: torch.Tensor,
    length: int,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
) -> torch.Tensor:
    """Invert masked STFT magnitude + phase back to time-domain audio."""
    window = torch.hann_window(win_length, periodic=True, device=mag.device)
    complex_spec = mag * phase
    return torch.istft(
        complex_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        length=length,
        center=True,
    )


class StreamingEnhancer:
    """Stateful STFT Overlap-Add processor that eliminates chunk-boundary clicks.

    Maintains an input hop buffer and an output OLA accumulator across sequential
    audio chunks so every emitted sample has full COLA (Constant Overlap-Add)
    window coverage.
    """

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        device: str | torch.device = "cpu",
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        win_length: int = WIN_LENGTH,
        mask_floor: float = 0.18,
        mask_smooth: float = 0.5,
        dry_wet_mix: float = 0.85,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.n_fft = n_fft
        self.hop = hop_length
        self.win_len = win_length
        self.mask_floor = float(mask_floor)
        self.mask_smooth = float(mask_smooth)
        self.dry_wet_mix = float(dry_wet_mix)

        self.window = _periodic_hann(win_length)
        self.win_sq = self.window * self.window

        # Persistent buffers across chunks
        self.context_frames = 32
        self.n_freq = n_fft // 2 + 1
        self.in_buf = np.zeros(win_length - hop_length, dtype=np.float32)
        self.ola_buf = np.zeros(win_length - hop_length, dtype=np.float32)
        self.norm_buf = np.zeros(win_length - hop_length, dtype=np.float32)
        self.mag_hist = np.zeros((self.n_freq, self.context_frames), dtype=np.float32)
        self.prev_mask: np.ndarray | None = None
        self._hp_sos = butter(2, 85.0, btype="high", fs=SAMPLE_RATE, output="sos")
        self._hp_zi = sosfilt_zi(self._hp_sos).astype(np.float32) * 0.0

    def reset(self) -> None:
        self.in_buf.fill(0.0)
        self.ola_buf.fill(0.0)
        self.norm_buf.fill(0.0)
        self.mag_hist.fill(0.0)
        self.prev_mask = None
        self._hp_zi.fill(0.0)

    def process_chunk(self, chunk: np.ndarray, bypass: bool = False) -> np.ndarray:
        """Process a 1D float32 chunk (multiple of hop_length) and return equal-length output."""
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n_samples = len(chunk)
        if n_samples == 0:
            return chunk
        if n_samples % self.hop != 0:
            raise ValueError(f"Chunk length {n_samples} must be a multiple of hop {self.hop}")

        if bypass:
            # Keep OLA state aligned even when bypassing to avoid glitches on toggle.
            self.reset()
            return chunk.copy()

        # Strip DC offset, 50/60 Hz hum, and low-frequency handling rumble when enhancing.
        if self.model is not None:
            chunk_hp, self._hp_zi = sosfilt(self._hp_sos, chunk, zi=self._hp_zi)
            chunk = chunk_hp.astype(np.float32)

        # Prepend tail of previous chunk so frames straddle boundaries seamlessly.
        stream = np.concatenate([self.in_buf, chunk])
        n_frames = n_samples // self.hop

        # Extract overlapping frames: shape (n_frames, win_len)
        frames = np.lib.stride_tricks.sliding_window_view(stream, self.win_len)[:: self.hop][
            :n_frames
        ].copy()
        self.in_buf = stream[-(self.win_len - self.hop) :].copy()

        win_frames = frames * self.window[None, :]
        spec = np.fft.rfft(win_frames, n=self.n_fft, axis=-1)  # (T, F)
        mag = np.abs(spec).T  # (F, T)
        phase = spec.T / np.maximum(mag, 1e-8)

        if self.model is not None:
            ctx_mag = np.concatenate([self.mag_hist, mag], axis=1)
            self.mag_hist = ctx_mag[:, -self.context_frames :].copy()
            with torch.no_grad():
                mag_t = torch.from_numpy(ctx_mag).to(self.device).unsqueeze(0).unsqueeze(0)
                feat = torch.log1p(mag_t)
                mask = self.model(feat).squeeze(0).squeeze(0)[:, -n_frames:].cpu().numpy()

            # Floor and temporally smooth the mask to avoid hollow/phasey artifacts on noisy phase.
            mask = np.clip(mask, self.mask_floor, 1.0).astype(np.float32)
            smoothed_mask = np.empty_like(mask)
            prev = mask[:, 0] if self.prev_mask is None else self.prev_mask
            alpha = self.mask_smooth
            one_minus_alpha = 1.0 - alpha
            for t in range(n_frames):
                prev = alpha * prev + one_minus_alpha * mask[:, t]
                smoothed_mask[:, t] = prev
            self.prev_mask = prev.copy()
            mag = mag * smoothed_mask

        enh_spec = (mag * phase).T  # (T, F)
        enh_frames = np.fft.irfft(enh_spec, n=self.n_fft, axis=-1)[:, : self.win_len]
        enh_frames *= self.window[None, :]

        # Overlap-Add into an accumulator covering n_samples + (win_len - hop)
        total_out = n_samples + (self.win_len - self.hop)
        out_acc = np.zeros(total_out, dtype=np.float32)
        norm_acc = np.zeros(total_out, dtype=np.float32)

        tail_len = self.win_len - self.hop
        out_acc[:tail_len] += self.ola_buf
        norm_acc[:tail_len] += self.norm_buf

        for i in range(n_frames):
            start = i * self.hop
            out_acc[start : start + self.win_len] += enh_frames[i]
            norm_acc[start : start + self.win_len] += self.win_sq

        self.ola_buf = out_acc[n_samples:].copy()
        self.norm_buf = norm_acc[n_samples:].copy()

        emitted = out_acc[:n_samples] / np.maximum(norm_acc[:n_samples], 1e-6)
        if self.model is not None:
            # stream[:n_samples] is aligned to the OLA group delay (win_len - hop).
            emitted = self.dry_wet_mix * emitted + (1.0 - self.dry_wet_mix) * stream[:n_samples]
        return np.clip(emitted, -1.0, 1.0).astype(np.float32)
