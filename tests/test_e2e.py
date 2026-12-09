"""Comprehensive unit, streaming OLA, and live TCP server stress tests."""

from __future__ import annotations

import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from src.degradation import simulate_wireless_degradation
from src.dsp import CHUNK_SAMPLES, HOP_LENGTH, SAMPLE_RATE, WIN_LENGTH, StreamingEnhancer
from src.evaluate import compute_snr
from src.model import SpeechUNet
from src.server import FLAG_BYPASS, HEADER_FMT, HEADER_SIZE, PACKET_MAGIC, _LiveAudioOutput, _playback_candidates
from src.train import synthesize_formant_speech

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise EOFError("Unexpected EOF from server")
        buf.extend(part)
    return bytes(buf)


def test_unet_arbitrary_shapes() -> None:
    """SpeechUNet handles odd frequency bins (257) and arbitrary time lengths."""
    model = SpeechUNet(base_channels=24)
    model.eval()
    with torch.no_grad():
        for t_frames in [1, 7, 16, 17, 64, 129]:
            x = torch.rand(2, 1, 257, t_frames)
            y = model(x)
            assert y.shape == (2, 1, 257, t_frames)
            assert float(y.min()) >= 0.0
            assert float(y.max()) <= 1.0


def test_streaming_ola_zero_boundary_clicks() -> None:
    """Identity pass through StreamingEnhancer reconstructs continuous sine without clicks."""
    enhancer = StreamingEnhancer(model=None)
    n_chunks = 10
    total = n_chunks * CHUNK_SAMPLES
    t = np.arange(total, dtype=np.float32) / SAMPLE_RATE
    sine = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    out_chunks = [
        enhancer.process_chunk(sine[i : i + CHUNK_SAMPLES])
        for i in range(0, total, CHUNK_SAMPLES)
    ]
    out = np.concatenate(out_chunks)

    # Align by causal OLA group delay (WIN_LENGTH - HOP_LENGTH = 384 samples) and verify zero clicks.
    delay = WIN_LENGTH - HOP_LENGTH
    err = np.abs(out[delay + 512 :] - sine[512:-delay])
    assert float(np.max(err)) < 1e-4, f"OLA boundary error too high: {np.max(err)}"


def test_live_tcp_server_streaming_and_bypass_stress() -> None:
    """Spin up server.py in a real subprocess and stress-test TCP streaming, OLA, and Raw toggle."""
    port = _free_port()
    ckpt = ROOT / "checkpoints" / "speech_unet.pt"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "src.server",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--checkpoint",
            str(ckpt),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        # Wait for server port to accept connections
        deadline = time.time() + 15.0
        connected = False
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    connected = True
                    break
            except OSError:
                time.sleep(0.2)
        assert connected, "Server failed to bind within 15s"

        rng = np.random.default_rng(123)
        clean = synthesize_formant_speech(CHUNK_SAMPLES * 12, rng)
        noisy = simulate_wireless_degradation(
            clean, snr_db=3.0, noise_kind="factory", bandlimit_hz=None, rng=rng
        )
        pcm_int16 = np.clip(noisy * 32767.0, -32768, 32767).astype(np.int16)

        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            latencies_ms: list[float] = []
            enhanced_parts: list[np.ndarray] = []

            for idx in range(12):
                chunk_i16 = pcm_int16[idx * CHUNK_SAMPLES : (idx + 1) * CHUNK_SAMPLES]
                payload = chunk_i16.tobytes()
                # Toggle Raw mode on chunk 5 & 6 to test live mode switching
                flags = FLAG_BYPASS if idx in (5, 6) else 0
                pkt = struct.pack(HEADER_FMT, PACKET_MAGIC, flags, 0, len(payload))

                t0 = time.perf_counter()
                # Deliberately send in two fragments to test partial TCP recv handling
                sock.sendall(pkt[:5])
                sock.sendall(pkt[5:] + payload)

                resp_hdr = _recv_exact(sock, HEADER_SIZE)
                r_magic, r_flags, _, r_len = struct.unpack(HEADER_FMT, resp_hdr)
                assert r_magic == PACKET_MAGIC
                assert r_flags == flags
                assert r_len == len(payload)

                resp_body = _recv_exact(sock, r_len)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                out_i16 = np.frombuffer(resp_body, dtype=np.int16)
                if flags == FLAG_BYPASS:
                    assert np.array_equal(out_i16, chunk_i16), "Bypass mode altered audio"
                enhanced_parts.append(out_i16.astype(np.float32) / 32768.0)

            assert max(latencies_ms) < 128.0, f"Latency exceeded 128ms budget: {max(latencies_ms):.2f}ms"
            enhanced = np.concatenate(enhanced_parts)
            assert len(enhanced) == len(clean)

            if ckpt.is_file():
                delay = WIN_LENGTH - HOP_LENGTH
                # Compare enhanced segments (chunks 0..4 and 7..11, excluding raw bypass chunks 5..6)
                snr_in = compute_snr(clean[: CHUNK_SAMPLES * 4], noisy[: CHUNK_SAMPLES * 4])
                snr_out = compute_snr(
                    clean[: CHUNK_SAMPLES * 4 - delay],
                    enhanced[delay : CHUNK_SAMPLES * 4],
                )
                assert snr_out > snr_in, f"Expected SNR gain, got {snr_in:.2f} -> {snr_out:.2f} dB"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_macos_playback_backend_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify macOS selects CoreAudio-compatible CLI players and degrades cleanly if missing."""
    import builtins
    import src.server as server_mod

    monkeypatch.setattr(server_mod.sys, "platform", "darwin")
    candidates = [name for name, _ in _playback_candidates()]
    assert candidates[0] == "play"
    assert "ffplay" in candidates

    # Block sounddevice import and hide all CLI binaries -> server playback disables without crashing.
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "sounddevice":
            raise ImportError("no sounddevice")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(server_mod.shutil, "which", lambda _cmd: None)

    out = _LiveAudioOutput(play_audio=True, record_dir=None)
    assert out._sd_stream is None
    assert out._player is None
    out.write(b"\x00" * 64, b"\x00" * 64)
    out.close()


def test_server_resilience_bad_magic_and_reconnect() -> None:
    """Server rejects malformed packets cleanly and continues serving subsequent clients."""
    port = _free_port()
    ckpt = ROOT / "checkpoints" / "speech_unet.pt"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "src.server",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--checkpoint",
            str(ckpt),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.2)

        # 1. Send malformed magic header; server should close connection without crashing.
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as bad_sock:
            bad_sock.sendall(struct.pack(HEADER_FMT, 0xDEAD, 0, 0, 4096))
            assert bad_sock.recv(16) == b""

        # 2. Immediately reconnect a healthy client and stream 20 chunks (2.56 s).
        chunk_bytes = np.zeros(CHUNK_SAMPLES, dtype=np.int16).tobytes()
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as good_sock:
            good_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for _ in range(20):
                pkt = struct.pack(HEADER_FMT, PACKET_MAGIC, 0, 0, len(chunk_bytes)) + chunk_bytes
                good_sock.sendall(pkt)
                hdr = _recv_exact(good_sock, HEADER_SIZE)
                magic, _, _, rlen = struct.unpack(HEADER_FMT, hdr)
                assert magic == PACKET_MAGIC and rlen == len(chunk_bytes)
                body = _recv_exact(good_sock, rlen)
                assert len(body) == len(chunk_bytes)
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_macos_playback_backend_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify macOS selects CoreAudio-compatible CLI players and degrades cleanly if missing."""
    import builtins
    import src.server as server_mod

    monkeypatch.setattr(server_mod.sys, "platform", "darwin")
    candidates = [name for name, _ in _playback_candidates()]
    assert candidates[0] == "play"
    assert "ffplay" in candidates

    # Block sounddevice import and hide all CLI binaries -> server playback disables without crashing.
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "sounddevice":
            raise ImportError("no sounddevice")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(server_mod.shutil, "which", lambda _cmd: None)

    out = _LiveAudioOutput(play_audio=True, record_dir=None)
    assert out._sd_stream is None
    assert out._player is None
    out.write(b"\x00" * 64, b"\x00" * 64)
    out.close()
