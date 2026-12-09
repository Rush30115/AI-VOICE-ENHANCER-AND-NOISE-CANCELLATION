/*
 * AI in Speech Enhancement — ESP8266 NodeMCU V3 (ESP-12E / ESP8266MOD)
 *
 * Arduino Core for ESP8266 (ESP8266WiFi + WiFiUdp + hardware I2S RX)
 *   INMP441 I2S Mic (I2SI RX) -> Low-Latency Wi-Fi UDP -> Laptop PyTorch U-Net (src/server.py)
 *
 * IMPORTANT — ESP8266 Hardware I2S RX pins are FIXED in silicon:
 *   INMP441 VDD -> 3V3          (Green)
 *   INMP441 GND -> GND          (Purple)
 *   INMP441 L/R -> GND          (Blue  — Left channel)
 *   INMP441 SD  -> D6 (GPIO12)  (Grey  — I2SI_DATA)
 *   INMP441 WS  -> D5 (GPIO14)  (White — I2SI_WS)
 *   INMP441 SCK -> D7 (GPIO13)  (Black — I2SI_BCK)
 *
 * 0.96" I2C SSD1306 OLED (128x64, I2C addr 0x3C) — ESP8266 NodeMCU V3 default I2C:
 *   OLED VCC -> 3V3
 *   OLED GND -> GND
 *   OLED SCL -> D1 (GPIO5)
 *   OLED SDA -> D2 (GPIO4)
 *   (Zero conflict with I2S RX D5/D6/D7, FLASH button D3/GPIO0, LED D4/GPIO2)
 *
 * Required Arduino Libraries:
 *   - Adafruit SSD1306 (tested with 2.5.18)
 *   - Adafruit GFX Library (tested with 2.0.0)
 *   - Adafruit BusIO (dependency)
 *
 * Onboard FLASH button (D3 / GPIO0) toggles Enhanced vs Raw Bypass mode live.
 * Onboard LED (D4 / GPIO2, active LOW) ON = AI Enhanced, OFF = Raw Bypass.
 */

#include <ESP8266WiFi.h>
#include <I2S.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
extern "C" {
#include "user_interface.h"
#include "lwip/udp.h"
#include "lwip/pbuf.h"
#include "lwip/ip_addr.h"
}

/* Wi-Fi & Laptop Server Configuration (match src/server.py) */
static const char *WIFI_SSID     = "YOUR_WIFI_SSID";
static const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
static const char *SERVER_IP     = "192.168.1.100";
static const uint16_t SERVER_PORT = 5005;

/* Audio & Framing Constants (must match src/dsp.py and src/server.py) */
#define SAMPLE_RATE_HZ   16000
#define CHUNK_SAMPLES    256   /* 16 ms @ 16 kHz */
#define CHUNK_BYTES_I16  (CHUNK_SAMPLES * sizeof(int16_t))
#define PACKET_MAGIC     0xA15E
#define FLAG_BYPASS      0x01
#define FLAG_NO_ECHO     0x02
#define FLAG_RTT_PING    0x04

/* Fixed ESP8266 Hardware I2S RX Pins (for reference) */
#define PIN_MIC_SD_GPIO   12  /* D6 = I2SI_DATA */
#define PIN_MIC_WS_GPIO   14  /* D5 = I2SI_WS   */
#define PIN_MIC_SCK_GPIO  13  /* D7 = I2SI_BCK  */

/* 0.96" I2C SSD1306 OLED (NodeMCU V3 default I2C pins) */
#define PIN_OLED_SDA      4   /* D2 = GPIO4 */
#define PIN_OLED_SCL      5   /* D1 = GPIO5 */
#define OLED_WIDTH        128
#define OLED_HEIGHT       64
#define OLED_I2C_ADDR     0x3C
#define OLED_REFRESH_MS   500

#define PIN_FLASH_BTN     0   /* D3 = GPIO0 (active LOW) */
#define PIN_STATUS_LED    LED_BUILTIN /* GPIO2 (active LOW on NodeMCU) */

typedef struct __attribute__((packed)) {
  uint16_t magic;
  uint8_t  flags;
  uint8_t  seq;
  uint32_t payload_len;
} speech_pkt_hdr_t;

static struct udp_pcb *s_udp_pcb = nullptr;
static ip_addr_t s_srv_ip;
static bool s_bypass_mode = false;
static uint8_t s_tx_seq = 0;

/* Live Wi-Fi RTT probe state */
static volatile uint8_t s_ping_seq = 0;
static volatile unsigned long s_ping_sent_us = 0;
static volatile unsigned long s_last_pong_ms = 0;
static volatile float s_last_rtt_ms = -1.0f;
static volatile float s_rtt_max_ms = 0.0f;
static volatile float s_rtt_sum_ms = 0.0f;
static volatile uint16_t s_rtt_cnt = 0;
static volatile bool s_pong_seen = false;
static volatile bool s_ping_waiting = false;

/* OLED state */
static Adafruit_SSD1306 s_display(OLED_WIDTH, OLED_HEIGHT, &Wire, -1, 400000UL, 400000UL);
static bool s_oled_ready = false;
static unsigned long s_last_oled_ms = 0;
static bool s_oled_last_wifi = false;
static bool s_oled_last_srv = false;
static bool s_oled_last_bypass = false;
static int8_t s_oled_step = 32; /* -1 = render buffer, 0..31 = flush 32B tile, 32 = idle */

/* Button debounce state */
static int s_last_btn_state = HIGH;
static unsigned long s_last_toggle_ms = 0;

/* Single contiguous UDP packet buffer (8-byte header + 512-byte PCM = 520 bytes) */
static uint8_t s_udp_pkt[sizeof(speech_pkt_hdr_t) + CHUNK_BYTES_I16];
static int16_t *const s_rx_pcm_buf = (int16_t *)(s_udp_pkt + sizeof(speech_pkt_hdr_t));

static void render_oled_buffer(bool wifi_ok, bool srv_ok, uint32_t rms) {
  s_display.clearDisplay();

  /* Top header banner: mode + audio rate/chunk */
  s_display.fillRect(0, 0, OLED_WIDTH, 13, SSD1306_WHITE);
  s_display.setTextSize(1);
  s_display.setTextColor(SSD1306_BLACK);
  s_display.setCursor(2, 3);
  s_display.print(s_bypass_mode ? "RAW BYPASS   16k/16ms" : "AI ENHANCED  16k/16ms");

  s_display.setTextColor(SSD1306_WHITE);

  /* Wi-Fi state / IP */
  s_display.setCursor(0, 17);
  if (wifi_ok) {
    s_display.print("WIFI: ");
    s_display.print(WiFi.localIP().toString());
  } else {
    s_display.print("WIFI: CONNECTING...");
  }

  /* UDP server & RTT status */
  s_display.setCursor(0, 28);
  s_display.print("UDP : ");
  if (srv_ok) {
    s_display.print("OK ");
    if (s_last_rtt_ms >= 0.0f) {
      s_display.print("RTT ");
      s_display.print((int)(s_last_rtt_ms + 0.5f));
      s_display.print("ms");
    }
  } else {
    s_display.print("WAIT PORT ");
    s_display.print(SERVER_PORT);
  }

  /* Mic RMS readout + compact level bar */
  s_display.setCursor(0, 40);
  s_display.print("MIC RMS: ");
  s_display.print((unsigned long)rms);

  s_display.drawRect(0, 52, OLED_WIDTH, 10, SSD1306_WHITE);
  uint32_t clamped = rms > 3000 ? 3000 : rms;
  int bar_w = (int)((clamped * (OLED_WIDTH - 4)) / 3000UL);
  if (bar_w > 0) {
    s_display.fillRect(2, 54, bar_w, 6, SSD1306_WHITE);
  }
}

/*
 * Step -1 renders the RAM framebuffer; steps 0..31 flush one 32-byte tile
 * (~1 ms) per audio chunk so I2C never stalls I2S capture or Wi-Fi pacing.
 */
static void flush_oled_page_step(bool wifi_ok, bool srv_ok, uint32_t rms) {
  if (!s_oled_ready || s_oled_step >= 32) return;

  if (s_oled_step < 0) {
    render_oled_buffer(wifi_ok, srv_ok, rms);
    s_oled_step = 0;
    return;
  }

  uint8_t step = (uint8_t)s_oled_step++;
  uint8_t page = step >> 2;
  uint8_t col = (step & 3) * 32;
  const uint8_t *buf = s_display.getBuffer() + ((size_t)page * OLED_WIDTH) + col;

  Wire.beginTransmission(OLED_I2C_ADDR);
  Wire.write((uint8_t)0x00);
  Wire.write((uint8_t)0x22); /* SSD1306_PAGEADDR */
  Wire.write(page);
  Wire.write(page);
  Wire.write((uint8_t)0x21); /* SSD1306_COLUMNADDR */
  Wire.write(col);
  Wire.write((uint8_t)(col + 31));
  Wire.endTransmission();

  for (size_t offset = 0; offset < 32; offset += 16) {
    Wire.beginTransmission(OLED_I2C_ADDR);
    Wire.write((uint8_t)0x40);
    Wire.write(buf + offset, 16);
    Wire.endTransmission();
  }
}

static void maybe_schedule_oled(bool wifi_ok, bool srv_ok, uint32_t rms, bool immediate_blocking = false) {
  if (!s_oled_ready) return;
  unsigned long now = millis();
  bool state_changed = (wifi_ok != s_oled_last_wifi) ||
                       (srv_ok != s_oled_last_srv) ||
                       (s_bypass_mode != s_oled_last_bypass);

  if (immediate_blocking || (s_oled_step >= 32 && (state_changed || (now - s_last_oled_ms >= OLED_REFRESH_MS)))) {
    s_last_oled_ms = now;
    s_oled_last_wifi = wifi_ok;
    s_oled_last_srv = srv_ok;
    s_oled_last_bypass = s_bypass_mode;
    if (immediate_blocking) {
      render_oled_buffer(wifi_ok, srv_ok, rms);
      s_display.display();
      s_oled_step = 32;
    } else {
      s_oled_step = -1;
    }
  }
}

static void update_status_led() {
  /* Active LOW: LOW = ON (AI Enhanced), HIGH = OFF (Raw Bypass) */
  digitalWrite(PIN_STATUS_LED, s_bypass_mode ? HIGH : LOW);
}

static void poll_flash_button() {
  int state = digitalRead(PIN_FLASH_BTN);
  unsigned long now = millis();
  if (s_last_btn_state == HIGH && state == LOW && (now - s_last_toggle_ms) > 250) {
    s_bypass_mode = !s_bypass_mode;
    update_status_led();
    Serial.printf("[MODE] Switched -> %s\n", s_bypass_mode ? "RAW BYPASS" : "AI ENHANCED");
    s_last_toggle_ms = now;
  }
  s_last_btn_state = state;
}

static void on_udp_pong(void *arg, struct udp_pcb *pcb, struct pbuf *p,
                        const ip_addr_t *addr, u16_t port) {
  (void)arg;
  (void)pcb;
  (void)addr;
  (void)port;
  if (!p) return;
  if (p->tot_len >= sizeof(speech_pkt_hdr_t)) {
    speech_pkt_hdr_t pong;
    pbuf_copy_partial(p, &pong, sizeof(pong), 0);
    if (pong.magic == PACKET_MAGIC && pong.seq == s_ping_seq && s_ping_waiting) {
      unsigned long rtt_us = micros() - s_ping_sent_us;
      float rtt_ms = rtt_us / 1000.0f;
      s_last_rtt_ms = rtt_ms;
      s_rtt_sum_ms = s_rtt_sum_ms + rtt_ms;
      if (rtt_ms > s_rtt_max_ms) s_rtt_max_ms = rtt_ms;
      s_rtt_cnt = s_rtt_cnt + 1;
      s_last_pong_ms = millis();
      s_pong_seen = true;
      s_ping_waiting = false;
    }
  }
  pbuf_free(p);
}

static bool init_lwip_udp_voice() {
  if (!ipaddr_aton(SERVER_IP, &s_srv_ip)) {
    Serial.printf("[UDP] Invalid SERVER_IP: %s\n", SERVER_IP);
    return false;
  }
  s_udp_pcb = udp_new();
  if (!s_udp_pcb) {
    Serial.println("[UDP] Failed to allocate udp_pcb");
    return false;
  }
  /* DSCP EF (0xB8) -> WMM Voice (AC_VO) to bypass AP Best-Effort buffering */
  s_udp_pcb->tos = 0xB8;
  if (udp_bind(s_udp_pcb, IP_ADDR_ANY, 0) != ERR_OK) {
    Serial.println("[UDP] udp_bind failed");
    return false;
  }
  udp_recv(s_udp_pcb, on_udp_pong, nullptr);
  return true;
}

static inline void send_udp_voice_packet(const uint8_t *buf, size_t len) {
  if (!s_udp_pcb) return;
  struct pbuf *p = pbuf_alloc(PBUF_TRANSPORT, (u16_t)len, PBUF_RAM);
  if (!p) return;
  memcpy(p->payload, buf, len);
  udp_sendto(s_udp_pcb, p, &s_srv_ip, SERVER_PORT);
  pbuf_free(p);
}

void setup() {
  system_update_cpu_freq(160);
  Serial.begin(115200);
  delay(100);
  Serial.println("\nAI Speech Enhancement — ESP8266 NodeMCU V3 (160 MHz + Low-Latency UDP)");

  pinMode(PIN_STATUS_LED, OUTPUT);
  pinMode(PIN_FLASH_BTN, INPUT_PULLUP);
  update_status_led();

  /* Initialize 0.96" I2C SSD1306 OLED (D2/GPIO4=SDA, D1/GPIO5=SCL, 400 kHz I2C) */
  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL);
  Wire.setClock(400000);
  Wire.beginTransmission(OLED_I2C_ADDR);
  if (Wire.endTransmission() == 0 &&
      s_display.begin(SSD1306_SWITCHCAPVCC, OLED_I2C_ADDR)) {
    Wire.setClock(400000);
    s_oled_ready = true;
    s_display.setTextWrap(false);
    maybe_schedule_oled(false, false, 0, true);
    Serial.println("[OLED] SSD1306 128x64 ready at 0x3C (SDA=D2/GPIO4, SCL=D1/GPIO5, 400 kHz)");
  } else {
    Serial.println("[OLED] SSD1306 not detected at 0x3C (continuing headless)");
  }

  /* Connect to Wi-Fi with zero power-save sleep & 802.11g robust modulation */
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleepMode(WIFI_NONE_SLEEP);
  WiFi.setPhyMode(WIFI_PHY_MODE_11G);
  WiFi.setOutputPower(17.5f);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("[WIFI] Connecting to %s", WIFI_SSID);
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print(".");
    poll_flash_button();
    maybe_schedule_oled(false, false, 0, true);
  }
  Serial.printf("\n[WIFI] Connected! IP: %s RSSI: %d dBm\n",
                WiFi.localIP().toString().c_str(), WiFi.RSSI());
  maybe_schedule_oled(true, false, 0, true);

  init_lwip_udp_voice();
  Serial.printf("[UDP] Ready (WMM AC_VO TOS=0xB8) -> %s:%u (chunk=%d / 16 ms, pkt=%u bytes)\n",
                SERVER_IP, SERVER_PORT, CHUNK_SAMPLES, (unsigned)sizeof(s_udp_pkt));

  /*
   * Start hardware I2S RX only (enableRx=true, enableTx=false).
   * Fixed pins: D6 (GPIO12) = SD, D5 (GPIO14) = WS, D7 (GPIO13) = SCK.
   */
  i2s_rxtx_begin(true, false);
  i2s_set_rate(SAMPLE_RATE_HZ);
  Serial.printf("[I2S] RX started at %d Hz (SD=D6/GPIO12, WS=D5/GPIO14, SCK=D7/GPIO13)\n",
                SAMPLE_RATE_HZ);
}

static uint32_t s_chunk_count = 0;
static uint32_t s_max_i2s_us = 0;
static uint32_t s_max_udp_us = 0;
static uint32_t s_max_oled_us = 0;

void loop() {
  poll_flash_button();

  unsigned long t_i2s0 = micros();
  /* Capture CHUNK_SAMPLES from INMP441 (Left channel, L/R tied to GND) */
  uint64_t sum_sq = 0;
  int16_t peak = 0;
  for (size_t i = 0; i < CHUNK_SAMPLES; i++) {
    int16_t left = 0;
    int16_t right = 0;
    i2s_read_sample(&left, &right, true);
    s_rx_pcm_buf[i] = left;
    int32_t abs_v = left < 0 ? -(int32_t)left : (int32_t)left;
    if (abs_v > peak) peak = (int16_t)abs_v;
    sum_sq += (uint64_t)((int64_t)left * (int64_t)left);
    if (s_ping_waiting && (i & 0x1F) == 0) {
      yield();
    }
  }
  uint32_t i2s_us = (uint32_t)(micros() - t_i2s0);
  if (i2s_us > s_max_i2s_us) s_max_i2s_us = i2s_us;
  uint32_t rms = (uint32_t)sqrt((double)(sum_sq / CHUNK_SAMPLES));

  bool wifi_ok = (WiFi.status() == WL_CONNECTED);
  bool send_ping = ((s_chunk_count & 0x0F) == 0);
  uint8_t seq = s_tx_seq++;

  unsigned long t_udp0 = micros();
  if (wifi_ok) {
    speech_pkt_hdr_t *hdr = (speech_pkt_hdr_t *)s_udp_pkt;
    hdr->magic = PACKET_MAGIC;
    hdr->flags = (uint8_t)((s_bypass_mode ? FLAG_BYPASS : 0) |
                           FLAG_NO_ECHO |
                           (send_ping ? FLAG_RTT_PING : 0));
    hdr->seq = seq;
    hdr->payload_len = CHUNK_BYTES_I16;

    if (send_ping) {
      s_ping_seq = seq;
      s_ping_sent_us = micros();
      s_ping_waiting = true;
    }

    send_udp_voice_packet(s_udp_pkt, sizeof(s_udp_pkt));
    yield();
  }
  uint32_t udp_us = (uint32_t)(micros() - t_udp0);
  if (udp_us > s_max_udp_us) s_max_udp_us = udp_us;

  unsigned long t_oled0 = micros();
  bool srv_ok = wifi_ok && s_pong_seen && ((millis() - s_last_pong_ms) < 2500);
  maybe_schedule_oled(wifi_ok, srv_ok, rms, false);
  flush_oled_page_step(wifi_ok, srv_ok, rms);
  uint32_t oled_us = (uint32_t)(micros() - t_oled0);
  if (oled_us > s_max_oled_us) s_max_oled_us = oled_us;

  s_chunk_count++;
  if ((s_chunk_count % 64) == 1) {
    float rtt_avg = s_rtt_cnt > 0 ? (s_rtt_sum_ms / s_rtt_cnt) : -1.0f;
    Serial.printf("[AUDIO] chunk=%lu mode=%s rms=%lu rssi=%d udp=%s rtt_avg=%.1fms rtt_max=%.1fms | max_us i2s=%lu udp=%lu oled=%lu\n",
                  (unsigned long)s_chunk_count,
                  s_bypass_mode ? "RAW" : "ENH",
                  (unsigned long)rms,
                  wifi_ok ? WiFi.RSSI() : 0,
                  srv_ok ? "OK" : "WAIT",
                  rtt_avg,
                  s_rtt_max_ms,
                  (unsigned long)s_max_i2s_us,
                  (unsigned long)s_max_udp_us,
                  (unsigned long)s_max_oled_us);
    s_max_i2s_us = 0;
    s_max_udp_us = 0;
    s_max_oled_us = 0;
    s_rtt_sum_ms = 0.0f;
    s_rtt_max_ms = 0.0f;
    s_rtt_cnt = 0;
  }
}
