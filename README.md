# AI Voice Enhancer and Noise Cancellation

Real-time AI speech enhancement and noise/echo suppression system streaming 16 kHz audio over Wi-Fi TCP from an **ESP8266 NodeMCU V3** (or **ESP32**) with an **INMP441 I2S MEMS microphone** to a **PyTorch U-Net** inference server on a laptop/GPU.

## Features
- **Real-time STFT + Overlap-Add (OLA) denoising & dereverberation** using `SpeechUNet` (`src/model.py`, `src/dsp.py`) trained on `CMU Arctic` male & female studio speech with synthetic room impulse responses (RIR) and wireless/environmental noise (`src/degradation.py`, `src/train.py`).
- **Low-latency Wi-Fi TCP streaming** (`128 ms` chunks, `2048` samples @ `16 kHz`, 16-bit PCM) with live `ENHANCED` vs `RAW` bypass toggle via the onboard `FLASH` (`D3` / `GPIO0`) button.
- **Live laptop playback & WAV recording** (`src/server.py`) via `paplay` and automatic `outputs/live/raw_*.wav` + `enhanced_*.wav` capture.
- **Dual firmware support:**
  - **ESP8266 NodeMCU V3** (`firmware_esp8266/ai_speech_enhancement_esp8266/ai_speech_enhancement_esp8266.ino`) — Arduino Core `esp8266:esp8266:nodemcuv2`
  - **ESP32** (`firmware/`) — ESP-IDF v5.4

## Hardware Wiring (ESP8266 NodeMCU V3 + INMP441)
See [outputs/wiring_pinout_guide_esp8266.png](outputs/wiring_pinout_guide_esp8266.png) and [ARCHITECTURE.md](ARCHITECTURE.md) for full diagrams.

| INMP441 Pin | NodeMCU V3 Pin | Notes |
| :--- | :--- | :--- |
| `VDD` | `3V3` | 3.3 V only |
| `GND` | `GND` | Common ground |
| `L/R` | `GND` | Left channel |
| `SD` | `D6` (`GPIO12`) | `I2SI_DATA` |
| `WS` | `D5` (`GPIO14`) | `I2SI_WS` (16 kHz) |
| `SCK` | `D7` (`GPIO13`) | `I2SI_BCK` |

## Quick Start

### 1. Start the Python Speech Enhancement Server
```bash
.venv/bin/python -m src.server --port 5005
```
Options:
- `--no-play` — disable live laptop speaker playback
- `--record-dir ""` — disable WAV recording to `outputs/live/`

### 2. Flash the ESP8266 Firmware
1. Open `firmware_esp8266/ai_speech_enhancement_esp8266/ai_speech_enhancement_esp8266.ino` in VS Code Arduino / Arduino IDE.
2. Set `WIFI_SSID`, `WIFI_PASSWORD`, and `SERVER_IP` (your laptop's local IP).
3. Select board **NodeMCU 1.0 (ESP-12E Module)** (`esp8266:esp8266:nodemcuv2`) and upload at `115200` baud.
4. Open Serial Monitor at `115200` baud to view connection and mic RMS logs.

### 3. Train & Evaluate
```bash
# Train SpeechUNet (uses .wav/.flac files in data/)
.venv/bin/python -m src.train --clean-dir data --epochs 20 --batch-size 32 --samples 2048

# Evaluate SNR / STOI / WB-PESQ and generate spectrogram plot
.venv/bin/python -m src.evaluate

# Run tests
.venv/bin/pytest -q
```

## Project Structure
- `src/model.py` — `SpeechUNet` time-frequency magnitude-mask U-Net
- `src/dsp.py` — Stateful `StreamingEnhancer` (85 Hz high-pass + STFT + OLA)
- `src/server.py` — Multi-threaded TCP server with live `paplay` output & WAV recording
- `src/degradation.py` — Room reverb (RIR), noise profiles, and band-limiting simulator
- `src/train.py` — GPU/CPU training pipeline
- `src/evaluate.py` — SNR, STOI, and WB-PESQ evaluation + spectrogram generation
- `firmware_esp8266/` — ESP8266 NodeMCU V3 Arduino sketch
- `firmware/` — ESP32 ESP-IDF firmware
- `tests/` — End-to-end & DSP unit tests
