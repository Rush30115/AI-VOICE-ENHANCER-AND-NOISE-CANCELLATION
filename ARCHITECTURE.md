# AI in Speech Enhancement — Hardware & Software Architecture

## 1. System Overview

```text
[Noisy Speech + Environment]
          │
          ▼
 ┌──────────────────┐   I2S0 (RX, 32-bit, 16 kHz)   ┌─────────────────────────┐
 │ INMP441 MEMS Mic │ ────────────────────────────► │   ESP32 NodeMCU (30p)   │
 └──────────────────┘                               │  - Dual-Core FreeRTOS   │
                                                    │  - GPIO0 BOOT: Raw/AI   │
 ┌──────────────────┐   I2S1 (TX, 16-bit, 16 kHz)   │  - GPIO2 LED: AI Active │
 │ MAX98357A 3W Amp │ ◄──────────────────────────── │  - Local Bypass Fallback│
 └────────┬─────────┘                               └───────────┬─────────────┘
          │                                                     │
          ▼                                           Wi-Fi TCP (Port 5005)
   [3W 4Ω/8Ω Speaker]                                 8B Header + 4096B PCM
                                                                │
                                                                ▼
                                                    ┌─────────────────────────┐
                                                    │  Laptop (src/server.py) │
                                                    │  - Stateful STFT + OLA  │
                                                    │  - SpeechUNet (PyTorch) │
                                                    │  - RTX 3050 / CPU <10ms │
                                                    └─────────────────────────┘
```

## 2. Hardware Components & Wiring

### Bill of Materials
1. **ESP32 NodeMCU (30-pin)** — Audio capture, Wi-Fi TCP streaming, and I2S playback.
2. **INMP441 I2S MEMS Microphone** — Digital noisy speech input.
3. **MAX98357A I2S 3W Class-D Amplifier** — Drives speaker from enhanced digital I2S audio.
4. **3W 4Ω or 8Ω Speaker** — Tabletop demo output (or 3.5 mm earphones to prevent feedback).
5. **Breadboard (830-pin or 400-pin)** & **M-M / M-F Jumper Wires**.
6. **Micro-USB / USB-C Data Cable** — Flashing and 5 V power (must be a data cable).
7. *Optional:* **0.96" I2C OLED** (`SDA=GPIO21`, `SCL=GPIO22`) or **2× Status LEDs + 220 Ω resistors**.

### Exact Pinout Table (Matches `firmware/main/main.c`)

| Module | Module Pin | ESP32 GPIO | Notes |
| :--- | :--- | :--- | :--- |
| **INMP441 Mic** | `VDD` | `3V3` | 3.3 V only (do **not** connect to 5 V) |
| **INMP441 Mic** | `GND` | `GND` | Common ground |
| **INMP441 Mic** | `L/R` | `GND` | Selects Left channel (`I2S_STD_SLOT_LEFT`) |
| **INMP441 Mic** | `SCK` (BCLK) | `GPIO26` | I2S0 bit clock |
| **INMP441 Mic** | `WS` (LRCLK) | `GPIO25` | I2S0 word select (16 kHz) |
| **INMP441 Mic** | `SD` (DOUT) | `GPIO33` | I2S0 data in to ESP32 |
| **MAX98357A Amp** | `VIN` | `VIN (5V)` | 5 V recommended for full 3 W output |
| **MAX98357A Amp** | `GND` | `GND` | Common ground |
| **MAX98357A Amp** | `BCLK` | `GPIO14` | I2S1 bit clock |
| **MAX98357A Amp** | `LRC` | `GPIO27` | I2S1 word select (16 kHz) |
| **MAX98357A Amp** | `DIN` | `GPIO12` | I2S1 data out from ESP32 |
| **MAX98357A Amp** | `GAIN` / `SD` | *Float* | Default 9 dB gain; `SD` pulled high internally |
| **Speaker** | `+` / `-` | Amp `+` / `-` | 3W 4Ω or 8Ω speaker |
| **Mode Toggle** | `BOOT` Button | `GPIO0` | Built-in; toggles **AI Enhanced** vs **Raw** |
| **Status LED** | Built-in LED | `GPIO2` | **ON** = AI Enhanced, **OFF** = Raw Bypass |

### Hardware Stability & Feedback Tips
- **Prevent Acoustic Howling:** Keep the 3 W speaker at least 1–1.5 m away from the `INMP441` mic and pointed away, or play pre-recorded noisy speech from a phone into the mic while monitoring the amp output on earphones.
- **Clean Power:** Add a `100 µF` electrolytic + `0.1 µF` ceramic capacitor across `VIN`–`GND` on the breadboard if Wi-Fi TX bursts cause brownouts or speaker hum.
- **GPIO12 Strap Pin:** `GPIO12` (`MTDI`) must not be pulled HIGH at boot; the `MAX98357A` `DIN` input is high-impedance and safe, or you can swap `PIN_AMP_DIN` to `GPIO13` in `firmware/main/main.c` if your board has external pull-ups.

## 3. Binary TCP Framing Protocol

Every audio block (`2048` samples = `128 ms` @ `16 kHz`, `4096` bytes `int16_t` LE) is prefixed by an 8-byte header (`<HBBI`):
- `magic` (`uint16`): `0xA15E`
- `flags` (`uint8`): `0x00` = AI Enhanced, `0x01` = Raw Bypass
- `reserved` (`uint8`): `0x00`
- `payload_len` (`uint32`): `4096`

# 4. Quick Commands

```bash
# 1. Train model (GPU)
.venv/bin/python -m src.train --epochs 12

# 2. Evaluate metrics + spectrogram
.venv/bin/python -m src.evaluate

# 3. Start real-time server
.venv/bin/python -m src.server --port 5005

# 4. Build & flash ESP32 firmware (ESP-IDF v5.4.4)
cd firmware
idf.py set-target esp32
idf.py menuconfig   # Set Wi-Fi SSID, password, and laptop IP
idf.py build flash monitor
```

## 5. ESP8266 NodeMCU V3 Variant (Mic-to-Server)

If using an **ESP8266 NodeMCU V3 (`ESP-12E`)** instead of ESP32, use the Arduino sketch at `firmware_esp8266/ai_speech_enhancement_esp8266/ai_speech_enhancement_esp8266.ino` and the wire-color diagram at `outputs/wiring_pinout_guide_esp8266.png`:
- **INMP441 `VDD` → `3V3`** (Green)
- **INMP441 `GND` → `GND`** (Purple)
- **INMP441 `L/R` → `GND`** (Blue, Left channel)
- **INMP441 `SD` → `D6 (GPIO12)`** (Grey — fixed `I2SI_DATA`)
- **INMP441 `WS` → `D5 (GPIO14)`** (White — fixed `I2SI_WS`)
- **INMP441 `SCK` → `D7 (GPIO13)`** (Black — fixed `I2SI_BCK`, moved from `D3`)
- **Controls:** `FLASH (D3/GPIO0)` toggles AI Enhanced vs. Raw Bypass; `LED_BUILTIN (D4/GPIO2)` indicates active mode.

