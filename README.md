# AI Voice Enhancer and Noise Cancellation

Real-time AI speech enhancement and noise/echo suppression system streaming 16 kHz audio over Wi-Fi TCP from an **ESP8266 NodeMCU V3** (or **ESP32**) with an **INMP441 I2S MEMS microphone** to a **PyTorch U-Net** inference server on macOS or Linux.

## Features

- **Real-time STFT + Overlap-Add (OLA) denoising & dereverberation** using `SpeechUNet` (`src/model.py`, `src/dsp.py`) trained on `CMU Arctic` male & female studio speech with synthetic room impulse responses (RIR) and wireless/environmental noise (`src/degradation.py`, `src/train.py`), with 85 Hz high-pass filtering, 0.18 mask floor, causal EMA mask smoothing, and 85/15 wet/dry blend to suppress hollow/phasey artifacts.
- **Low-latency Wi-Fi UDP + TCP streaming** (`16 ms` chunks, `256` samples @ `16 kHz`, 16-bit PCM on ESP8266 over single-datagram UDP with WMM Voice `AC_VO` QoS `TOS=0xB8`; plus TCP support for ESP32) with live `ENHANCED` vs `RAW` bypass toggle via the onboard `FLASH` (`D3` / `GPIO0`) button and a **0.96" I2C SSD1306 OLED** status display (mode, Wi-Fi IP, UDP status + live RTT, mic RMS level bar).
- **Non-blocking live speaker playback & WAV recording** (`src/server.py`) via `sounddevice` (`latency="low"`, bounded `deque(maxlen=2)` playback thread so CoreAudio never stalls packet ingestion) with CLI fallbacks (`play`/SoX and `ffplay` on macOS; `paplay` and `aplay` on Linux), plus automatic `outputs/live/raw_*.wav` + `enhanced_*.wav` capture.
- **Dual firmware support:**
  - **ESP8266 NodeMCU V3** (`firmware_esp8266/ai_speech_enhancement_esp8266/ai_speech_enhancement_esp8266.ino`) — Arduino Core `esp8266:esp8266:nodemcuv2`
  - **ESP32** (`firmware/`) — ESP-IDF v5.4+

## Hardware Wiring (ESP8266 NodeMCU V3 + INMP441 + 0.96" I2C OLED)

See [outputs/wiring_pinout_guide_esp8266.png](outputs/wiring_pinout_guide_esp8266.png) and [ARCHITECTURE.md](ARCHITECTURE.md) for full wiring diagrams (including ESP32 + MAX98357A speaker output).

### INMP441 I2S Microphone (Fixed Hardware I2S RX Pins)

| INMP441 Pin | NodeMCU V3 Pin | Notes |
| :--- | :--- | :--- |
| `VDD` | `3V3` | 3.3 V only |
| `GND` | `GND` | Common ground |
| `L/R` | `GND` | Left channel |
| `SD` | `D6` (`GPIO12`) | `I2SI_DATA` |
| `WS` | `D5` (`GPIO14`) | `I2SI_WS` (16 kHz) |
| `SCK` | `D7` (`GPIO13`) | `I2SI_BCK` |

### 0.96" I2C SSD1306 OLED Display (128×64, Addr `0x3C`)

Uses NodeMCU V3's default I2C bus (`400 kHz`, zero conflict with I2S RX `D5`/`D6`/`D7`, `FLASH` button `D3`/`GPIO0`, or status LED `D4`/`GPIO2`). Redraws are throttled to `500 ms` (or immediate on mode/network state change) and flushed incrementally in 32-byte tiles (`< 3 ms`/chunk) so I2S audio capture and Wi-Fi pacing never stall; if no OLED is connected, the firmware continues headless.

| SSD1306 OLED Pin | NodeMCU V3 Pin | Notes |
| :--- | :--- | :--- |
| `VCC` | `3V3` | 3.3 V power |
| `GND` | `GND` | Common ground |
| `SCL` | `D1` (`GPIO5`) | I2C clock (`400 kHz`) |
| `SDA` | `D2` (`GPIO4`) | I2C data |

## Run on macOS (Full Setup)

> **Prerequisites:** Python `>=3.10` and Xcode Command Line Tools (`xcode-select --install`, needed if `pesq` compiles from source on Apple Silicon).

### 1. Clone, Create `.venv`, and Install Dependencies

```bash
git clone https://github.com/Rush30115/AI-VOICE-ENHANCER-AND-NOISE-CANCELLATION.git
cd AI-VOICE-ENHANCER-AND-NOISE-CANCELLATION

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Optional CLI audio fallback on macOS (only needed if `sounddevice` isn't used):

```bash
brew install sox
```

### 2. Find Your Mac's Local IP & Start the Server

```bash
# Find your Mac's Wi-Fi IPv4 address (use this for SERVER_IP on the ESP)
ipconfig getifaddr en0

# Start the real-time AI enhancement server
.venv/bin/python -m src.server --port 5005
```

If macOS prompts to allow incoming network connections for Python, click **Allow**.

Server options:
- `--no-play` — disable live speaker playback
- `--record-dir ""` — disable WAV recording to `outputs/live/`
- `--device cpu` — explicitly select inference device (`cpu`, `mps`, or `cuda`)

### 3. Flash Firmware from macOS

Check the USB-serial port name on macOS (usually `/dev/cu.usbserial-*` or `/dev/cu.wchusbserial*`):

```bash
ls /dev/cu.*
```

- **ESP8266 (Arduino IDE / VS Code Arduino / `arduino-cli`):**
  1. Install required Arduino libraries: `Adafruit SSD1306`, `Adafruit GFX Library`, and `Adafruit BusIO`.
  2. Open `firmware_esp8266/ai_speech_enhancement_esp8266/ai_speech_enhancement_esp8266.ino`.
  3. Set `WIFI_SSID`, `WIFI_PASSWORD`, and `SERVER_IP` (output of `ipconfig getifaddr en0`).
  4. Select board **NodeMCU 1.0 (ESP-12E Module)** (`esp8266:esp8266:nodemcuv2`), select your `/dev/cu.*` port, and upload at `115200` baud.
  5. Open Serial Monitor at `115200` baud to verify Wi-Fi, OLED, and TCP streaming logs.
- **ESP32 (ESP-IDF v5.4+):**
  ```bash
  cd firmware
  idf.py fullclean
  idf.py set-target esp32
  idf.py menuconfig   # Set Wi-Fi SSID, password, and Mac SERVER_IP
  idf.py -p /dev/cu.usbserial-0001 build flash monitor
  ```

### 4. Verify, Evaluate & Train on macOS

```bash
# Run unit & end-to-end TCP streaming tests
.venv/bin/pytest -v

# Evaluate SNR / STOI / WB-PESQ and save spectrogram comparison
.venv/bin/python -m src.evaluate

# Train SpeechUNet (uses .wav/.flac files in data/, or synthetic speech fallback)
.venv/bin/python -m src.train --clean-dir data --epochs 20 --batch-size 32 --samples 2048
```

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start server (uses sounddevice, paplay, or aplay for live playback)
.venv/bin/python -m src.server --port 5005
```

## Project Structure

- `src/model.py` — `SpeechUNet` time-frequency magnitude-mask U-Net
- `src/dsp.py` — Stateful `StreamingEnhancer` (85 Hz high-pass, STFT + OLA, 0.18 mask floor, causal EMA mask smoothing, and 85/15 wet/dry blend; `256`-sample / `16 ms` chunks)
- `src/server.py` — Multi-threaded UDP + TCP server (`IP_TOS=0xB8`, `TCP_NODELAY`, non-blocking bounded `deque(maxlen=2)` playback queue with `sounddevice` `latency="low"` + CLI fallbacks, & WAV recording)
- `src/degradation.py` — Room reverb (RIR), noise profiles, and band-limiting simulator
- `src/train.py` — GPU/CPU training pipeline
- `src/evaluate.py` — SNR, STOI, and WB-PESQ evaluation + spectrogram generation
- `firmware_esp8266/` — ESP8266 NodeMCU V3 Arduino sketch
- `firmware/` — ESP32 ESP-IDF firmware
- `tests/` — End-to-end & DSP unit tests
- `requirements.txt` — Python runtime & test dependencies
