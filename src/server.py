"""Real-time TCP streaming server for ESP32 I2S <-> Laptop PyTorch U-Net."""

from __future__ import annotations

import argparse
import logging
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np
import torch

from src.dsp import CHUNK_SAMPLES, HOP_LENGTH, N_FFT, SAMPLE_RATE, StreamingEnhancer
from src.model import SpeechUNet

PACKET_MAGIC = 0xA15E
HEADER_FMT = "<HBBI"  # magic (u16), flags (u8), reserved (u8), payload_len (u32)
HEADER_SIZE = struct.calcsize(HEADER_FMT)
FLAG_BYPASS = 0x01
FLAG_NO_ECHO = 0x02
FLAG_RTT_PING = 0x04
MAX_PAYLOAD_BYTES = 65536
TCP_CLIENT_TIMEOUT_S = 5.0
UDP_IDLE_TIMEOUT_S = 10.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("speech_server")


def _recv_exact(conn: socket.socket, n_bytes: int) -> bytes | None:
    """Read exactly n_bytes from a TCP socket, returning None on clean EOF."""
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = conn.recv(n_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def load_model(checkpoint_path: str | Path | None, device: torch.device) -> SpeechUNet:
    """Load trained SpeechUNet weights if available, else initialize fresh model."""
    model = SpeechUNet(base_channels=24).to(device)
    if checkpoint_path and Path(checkpoint_path).is_file():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        logger.info("Loaded checkpoint: %s", checkpoint_path)
    else:
        logger.warning("No checkpoint found at %s; running untrained weights", checkpoint_path)
    model.eval()
    return model


def _playback_candidates() -> list[tuple[str, list[str]]]:
    """Return ordered (backend_name, argv) candidates for raw s16le mono playback."""
    rate = str(SAMPLE_RATE)
    sox_play = (
        "play",
        ["play", "-q", "-t", "raw", "-r", rate, "-e", "signed-integer", "-b", "16", "-c", "1", "-"],
    )
    ffplay = (
        "ffplay",
        [
            "ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-f",
            "s16le",
            "-ar",
            rate,
            "-ac",
            "1",
            "-i",
            "pipe:0",
        ],
    )
    paplay = (
        "paplay",
        [
            "paplay",
            "--raw",
            f"--rate={SAMPLE_RATE}",
            "--channels=1",
            "--format=s16le",
            "--latency-msec=250",
        ],
    )
    aplay = (
        "aplay",
        ["aplay", "-q", "-f", "S16_LE", "-r", rate, "-c", "1", "-t", "raw", "-"],
    )
    if sys.platform == "darwin":
        return [sox_play, ffplay, paplay]
    return [paplay, aplay, sox_play, ffplay]


class _LiveAudioOutput:
    """Optional cross-platform live speaker playback and WAV recording per client."""

    def __init__(self, play_audio: bool, record_dir: Path | None) -> None:
        self._sd_stream = None
        self._player: subprocess.Popen[bytes] | None = None
        self._raw_wav: wave.Wave_write | None = None
        self._enh_wav: wave.Wave_write | None = None
        self._play_queue: deque[bytes] = deque(maxlen=2)
        self._queue_cond = threading.Condition()
        self._play_closed = False
        self._play_thread: threading.Thread | None = None

        if play_audio:
            self._init_playback()
            if self._sd_stream is not None or self._player is not None:
                self._play_thread = threading.Thread(
                    target=self._playback_worker,
                    name="live-audio-playback",
                    daemon=True,
                )
                self._play_thread.start()

        if record_dir is not None:
            record_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            raw_path = record_dir / f"raw_{stamp}.wav"
            enh_path = record_dir / f"enhanced_{stamp}.wav"
            self._raw_wav = self._open_wav(raw_path)
            self._enh_wav = self._open_wav(enh_path)
            logger.info("Recording stream to %s and %s", raw_path, enh_path)

    def _init_playback(self) -> None:
        try:
            import sounddevice as sd

            stream = sd.RawOutputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=CHUNK_SAMPLES,
                latency="low",
            )
            stream.start()
            self._sd_stream = stream
            logger.info("Live speaker playback enabled via sounddevice")
            return
        except Exception as exc:
            logger.debug("sounddevice unavailable (%s); trying CLI audio players", exc)

        for name, cmd in _playback_candidates():
            if not shutil.which(name):
                continue
            try:
                self._player = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                logger.info("Live speaker playback enabled via %s", name)
                return
            except OSError as exc:
                logger.warning("Could not start %s for live playback: %s", name, exc)

        hint = (
            "install 'sounddevice' or 'brew install sox'"
            if sys.platform == "darwin"
            else "install 'sounddevice', 'paplay', or 'sox'"
        )
        logger.warning("No audio playback backend found (%s); live speaker playback disabled", hint)

    @staticmethod
    def _open_wav(path: Path) -> wave.Wave_write:
        wf = wave.open(str(path), "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        return wf

    def _playback_worker(self) -> None:
        """Drain bounded playback queue on a dedicated thread so CoreAudio never stalls TCP."""
        while True:
            with self._queue_cond:
                while not self._play_queue and not self._play_closed:
                    self._queue_cond.wait()
                if self._play_closed:
                    break
                block = self._play_queue.popleft()

            if self._sd_stream is not None:
                try:
                    self._sd_stream.write(block)
                except Exception as exc:
                    if not self._play_closed:
                        logger.warning("sounddevice playback stopped: %s", exc)
                    self._sd_stream = None
                    break
            elif self._player is not None and self._player.stdin is not None:
                try:
                    self._player.stdin.write(block)
                    self._player.stdin.flush()
                except (BrokenPipeError, OSError):
                    self._player = None
                    break
            else:
                break

    def write(self, raw_bytes: bytes, out_bytes: bytes) -> None:
        if self._raw_wav is not None:
            self._raw_wav.writeframes(raw_bytes)
        if self._enh_wav is not None:
            self._enh_wav.writeframes(out_bytes)
        if self._sd_stream is not None or self._player is not None:
            with self._queue_cond:
                if not self._play_closed:
                    # deque(maxlen=3) drops the oldest block if playback falls behind.
                    self._play_queue.append(out_bytes)
                    self._queue_cond.notify()

    def close(self) -> None:
        with self._queue_cond:
            self._play_closed = True
            self._play_queue.clear()
            self._queue_cond.notify_all()
        if self._play_thread is not None:
            self._play_thread.join(timeout=0.5)
        for wf in (self._raw_wav, self._enh_wav):
            if wf is not None:
                try:
                    wf.close()
                except OSError:
                    pass
        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None
        if self._player is not None:
            try:
                if self._player.stdin is not None:
                    self._player.stdin.close()
                self._player.terminate()
            except OSError:
                pass
            self._player = None
        if self._play_thread is not None and self._play_thread.is_alive():
            self._play_thread.join(timeout=0.5)
        self._play_thread = None


def handle_client(
    conn: socket.socket,
    addr: tuple[str, int],
    model: SpeechUNet,
    device: torch.device,
    play_audio: bool = True,
    record_dir: Path | None = None,
) -> None:
    """Handle one ESP32/client TCP stream with stateful OLA per connection."""
    logger.info("Client connected: %s:%d", addr[0], addr[1])
    enhancer = StreamingEnhancer(model=model, device=device)
    audio_out = _LiveAudioOutput(play_audio=play_audio, record_dir=record_dir)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    conn.settimeout(TCP_CLIENT_TIMEOUT_S)

    chunks_processed = 0
    try:
        while True:
            hdr = _recv_exact(conn, HEADER_SIZE)
            if hdr is None:
                break
            magic, flags, reserved, payload_len = struct.unpack(HEADER_FMT, hdr)
            if magic != PACKET_MAGIC:
                logger.error("Bad packet magic 0x%04X from %s:%d", magic, addr[0], addr[1])
                break
            if payload_len == 0 or payload_len > MAX_PAYLOAD_BYTES or payload_len % 2 != 0:
                logger.error("Invalid payload_len=%d from %s:%d", payload_len, addr[0], addr[1])
                break

            payload = _recv_exact(conn, payload_len)
            if payload is None:
                break

            t0 = time.perf_counter()
            bypass = bool(flags & FLAG_BYPASS)
            pcm_in = np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768.0
            in_rms = float(np.sqrt(np.mean(pcm_in * pcm_in)))
            if bypass:
                enhancer.reset()
                out_bytes = payload
            else:
                pcm_out = enhancer.process_chunk(pcm_in, bypass=False)
                out_bytes = np.clip(pcm_out * 32767.0, -32768, 32767).astype(np.int16).tobytes()

            audio_out.write(payload, out_bytes)
            if not (flags & FLAG_NO_ECHO):
                resp_hdr = struct.pack(HEADER_FMT, PACKET_MAGIC, flags, reserved, len(out_bytes))
                conn.sendall(resp_hdr + out_bytes)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            chunks_processed += 1
            if chunks_processed % 16 == 1:
                budget_ms = ((len(payload) // 2) / SAMPLE_RATE) * 1000.0
                logger.info(
                    "Client %s:%d | chunk=%d | mode=%s | in_rms=%.4f | proc=%.2f ms (budget %.1f ms)",
                    addr[0],
                    addr[1],
                    chunks_processed,
                    "RAW" if bypass else "ENHANCED",
                    in_rms,
                    elapsed_ms,
                    budget_ms,
                )
    except (TimeoutError, OSError) as exc:
        logger.warning("Socket error for %s:%d: %s", addr[0], addr[1], exc)
    finally:
        audio_out.close()
        conn.close()
        logger.info("Client disconnected: %s:%d (chunks=%d)", addr[0], addr[1], chunks_processed)


class _UdpPeerState:
    """Per-client stateful OLA, playback output, and Wi-Fi jitter telemetry for UDP streams."""

    def __init__(
        self,
        addr: tuple[str, int],
        model: SpeechUNet,
        device: torch.device,
        play_audio: bool,
        record_dir: Path | None,
    ) -> None:
        self.addr = addr
        self.enhancer = StreamingEnhancer(model=model, device=device)
        self.audio_out = _LiveAudioOutput(play_audio=play_audio, record_dir=record_dir)
        self.chunks = 0
        self.lost = 0
        self.last_seq: int | None = None
        self.last_rx_t = time.perf_counter()
        self.dt_sum_ms = 0.0
        self.dt_max_ms = 0.0
        self.dt_count = 0

    def close(self) -> None:
        self.audio_out.close()


def _run_udp_server(
    host: str,
    port: int,
    model: SpeechUNet,
    device: torch.device,
    play_audio: bool,
    record_dir: Path | None,
    stop_event: threading.Event,
) -> None:
    """Receive low-latency single-datagram audio chunks over UDP on the same port."""
    peers: dict[tuple[str, int], _UdpPeerState] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_sock:
        udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            # Mark UDP traffic as DSCP EF (0xB8 -> WMM Voice AC_VO) for minimum AP queuing delay.
            udp_sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0xB8)
        except OSError:
            pass
        udp_sock.bind((host, port))
        udp_sock.settimeout(1.0)
        logger.info("Listening for low-latency UDP audio clients on %s:%d ...", host, port)

        try:
            while not stop_event.is_set():
                try:
                    data, addr = udp_sock.recvfrom(HEADER_SIZE + MAX_PAYLOAD_BYTES)
                except TimeoutError:
                    now = time.perf_counter()
                    stale = [a for a, p in peers.items() if now - p.last_rx_t > UDP_IDLE_TIMEOUT_S]
                    for a in stale:
                        p = peers.pop(a)
                        logger.info("UDP client idle timeout: %s:%d (chunks=%d, lost=%d)", a[0], a[1], p.chunks, p.lost)
                        p.close()
                    continue
                except OSError:
                    break

                if len(data) < HEADER_SIZE:
                    continue
                hdr = data[:HEADER_SIZE]
                magic, flags, seq, payload_len = struct.unpack(HEADER_FMT, hdr)
                if magic != PACKET_MAGIC or payload_len == 0 or payload_len > MAX_PAYLOAD_BYTES or payload_len % 2 != 0:
                    continue
                payload = data[HEADER_SIZE:]
                if len(payload) != payload_len:
                    continue

                if flags & FLAG_RTT_PING:
                    # Echo the 8-byte header immediately so the ESP measures pure Wi-Fi RTT.
                    try:
                        udp_sock.sendto(hdr, addr)
                    except OSError:
                        pass

                now = time.perf_counter()
                peer = peers.get(addr)
                if peer is None:
                    # Close any older UDP session from the same IP (e.g., ESP rebooted on new port).
                    for old_addr in [a for a in peers if a[0] == addr[0]]:
                        old_peer = peers.pop(old_addr)
                        old_peer.close()
                    peer = _UdpPeerState(addr, model, device, play_audio, record_dir)
                    peers[addr] = peer
                    logger.info("UDP client connected: %s:%d", addr[0], addr[1])
                else:
                    dt_ms = (now - peer.last_rx_t) * 1000.0
                    peer.dt_sum_ms += dt_ms
                    if dt_ms > peer.dt_max_ms:
                        peer.dt_max_ms = dt_ms
                    peer.dt_count += 1
                    if peer.last_seq is not None:
                        delta = (seq - peer.last_seq) & 0xFF
                        if 1 < delta < 128:
                            peer.lost += delta - 1
                peer.last_rx_t = now
                peer.last_seq = seq

                t0 = time.perf_counter()
                bypass = bool(flags & FLAG_BYPASS)
                pcm_in = np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768.0
                in_rms = float(np.sqrt(np.mean(pcm_in * pcm_in)))
                if bypass:
                    peer.enhancer.reset()
                    out_bytes = payload
                else:
                    pcm_out = peer.enhancer.process_chunk(pcm_in, bypass=False)
                    out_bytes = np.clip(pcm_out * 32767.0, -32768, 32767).astype(np.int16).tobytes()

                peer.audio_out.write(payload, out_bytes)
                if not (flags & FLAG_NO_ECHO) and not (flags & FLAG_RTT_PING):
                    resp_hdr = struct.pack(HEADER_FMT, PACKET_MAGIC, flags, seq, len(out_bytes))
                    try:
                        udp_sock.sendto(resp_hdr + out_bytes, addr)
                    except OSError:
                        pass

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                peer.chunks += 1
                if peer.chunks % 64 == 1:
                    dt_avg = peer.dt_sum_ms / peer.dt_count if peer.dt_count else 0.0
                    budget_ms = ((len(payload) // 2) / SAMPLE_RATE) * 1000.0
                    logger.info(
                        "UDP %s:%d | chunk=%d | lost=%d | dt_avg=%.1fms dt_max=%.1fms | mode=%s | in_rms=%.4f | proc=%.2f ms (budget %.1f ms)",
                        addr[0],
                        addr[1],
                        peer.chunks,
                        peer.lost,
                        dt_avg,
                        peer.dt_max_ms,
                        "RAW" if bypass else "ENHANCED",
                        in_rms,
                        elapsed_ms,
                        budget_ms,
                    )
                    peer.dt_sum_ms = 0.0
                    peer.dt_max_ms = 0.0
                    peer.dt_count = 0
        finally:
            for p in peers.values():
                p.close()


def run_server(
    host: str = "0.0.0.0",
    port: int = 5005,
    checkpoint: str | None = "checkpoints/speech_unet.pt",
    device_str: str | None = None,
    play_audio: bool = True,
    record_dir: str | Path | None = "outputs/live",
) -> None:
    """Start the multi-threaded TCP + UDP speech enhancement server."""
    if device_str is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    rec_path = Path(record_dir) if record_dir else None
    logger.info("Starting Speech Enhancement Server on %s:%d (device=%s)", host, port, device)

    model = load_model(checkpoint, device)
    # Warm up CUDA/CPU kernels with the exact context+chunk shape (257 x 34) so chunk 0 has no JIT spike.
    dummy = torch.zeros(1, 1, N_FFT // 2 + 1, 32 + CHUNK_SAMPLES // HOP_LENGTH, device=device)
    with torch.no_grad():
        _ = model(dummy)

    stop_event = threading.Event()
    udp_thread = threading.Thread(
        target=_run_udp_server,
        args=(host, port, model, device, play_audio, rec_path, stop_event),
        name="udp-audio-server",
        daemon=True,
    )
    udp_thread.start()

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, port))
            srv.listen(8)
            logger.info("Listening for TCP audio clients on %s:%d ...", host, port)
            while True:
                conn, addr = srv.accept()
                t = threading.Thread(
                    target=handle_client,
                    args=(conn, addr, model, device, play_audio, rec_path),
                    daemon=True,
                )
                t.start()
    finally:
        stop_event.set()
        udp_thread.join(timeout=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time AI Speech Enhancement TCP Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--checkpoint", default="checkpoints/speech_unet.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-play", action="store_true", help="Disable live speaker playback")
    parser.add_argument("--record-dir", default="outputs/live", help="Directory for raw/enhanced WAVs (empty to disable)")
    args = parser.parse_args()
    run_server(
        host=args.host,
        port=args.port,
        checkpoint=args.checkpoint,
        device_str=args.device,
        play_audio=not args.no_play,
        record_dir=args.record_dir or None,
    )


if __name__ == "__main__":
    main()
