/*
 * AI in Speech Enhancement — ESP8266 NodeMCU V3 (ESP-12E / ESP8266MOD)
 *
 * Arduino Core for ESP8266 (ESP8266WiFi + hardware I2S RX)
 *   INMP441 I2S Mic (I2SI RX) -> Wi-Fi TCP -> Laptop PyTorch U-Net (src/server.py)
 *
 * IMPORTANT — ESP8266 Hardware I2S RX pins are FIXED in silicon:
 *   INMP441 VDD -> 3V3          (Green)
 *   INMP441 GND -> GND          (Purple)
 *   INMP441 L/R -> GND          (Blue  — Left channel)
 *   INMP441 SD  -> D6 (GPIO12)  (Grey  — I2SI_DATA)
 *   INMP441 WS  -> D5 (GPIO14)  (White — I2SI_WS)
 *   INMP441 SCK -> D7 (GPIO13)  (Black — I2SI_BCK)
 *
 * Onboard FLASH button (D3 / GPIO0) toggles Enhanced vs Raw Bypass mode live.
 * Onboard LED (D4 / GPIO2, active LOW) ON = AI Enhanced, OFF = Raw Bypass.
 */

#include <ESP8266WiFi.h>
#include <I2S.h>

/* Wi-Fi & Laptop Server Configuration (match src/server.py) */
static const char *WIFI_SSID     = "YOUR_WIFI_SSID";
static const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
static const char *SERVER_IP     = "192.168.1.100";
static const uint16_t SERVER_PORT = 5005;

/* Audio & Framing Constants (must match src/dsp.py and src/server.py) */
#define SAMPLE_RATE_HZ   16000
#define CHUNK_SAMPLES    2048
#define CHUNK_BYTES_I16  (CHUNK_SAMPLES * sizeof(int16_t))
#define PACKET_MAGIC     0xA15E
#define FLAG_BYPASS      0x01
#define FLAG_NO_ECHO     0x02

/* Fixed ESP8266 Hardware I2S RX Pins (for reference) */
#define PIN_MIC_SD_GPIO   12  /* D6 = I2SI_DATA */
#define PIN_MIC_WS_GPIO   14  /* D5 = I2SI_WS   */
#define PIN_MIC_SCK_GPIO  13  /* D7 = I2SI_BCK  */

#define PIN_FLASH_BTN     0   /* D3 = GPIO0 (active LOW) */
#define PIN_STATUS_LED    LED_BUILTIN /* GPIO2 (active LOW on NodeMCU) */

typedef struct __attribute__((packed)) {
  uint16_t magic;
  uint8_t  flags;
  uint8_t  reserved;
  uint32_t payload_len;
} speech_pkt_hdr_t;

static WiFiClient s_client;
static bool s_bypass_mode = false;
static unsigned long s_last_reconnect_ms = 0;

/* Button debounce state */
static int s_last_btn_state = HIGH;
static unsigned long s_last_toggle_ms = 0;

static int16_t s_rx_pcm_buf[CHUNK_SAMPLES];
static int16_t s_tx_pcm_buf[CHUNK_SAMPLES];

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

static bool tcp_write_all(WiFiClient &client, const uint8_t *buf, size_t len) {
  size_t sent = 0;
  unsigned long start = millis();
  while (sent < len) {
    if (!client.connected()) return false;
    size_t n = client.write(buf + sent, len - sent);
    if (n > 0) {
      sent += n;
    } else {
      if (millis() - start > 2000) return false;
      yield();
    }
  }
  return true;
}

static bool tcp_read_all(WiFiClient &client, uint8_t *buf, size_t len) {
  size_t got = 0;
  unsigned long start = millis();
  while (got < len) {
    int avail = client.available();
    if (avail > 0) {
      int n = client.read(buf + got, len - got);
      if (n <= 0) return false;
      got += (size_t)n;
      start = millis();
    } else {
      if (!client.connected() || (millis() - start > 2000)) return false;
      yield();
    }
  }
  return true;
}

static void ensure_server_connected() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (s_client.connected()) return;

  unsigned long now = millis();
  if (now - s_last_reconnect_ms < 2000) return;
  s_last_reconnect_ms = now;

  Serial.printf("[TCP] Connecting to %s:%u...\n", SERVER_IP, SERVER_PORT);
  if (s_client.connect(SERVER_IP, SERVER_PORT)) {
    s_client.setNoDelay(true);
    Serial.println("[TCP] Connected to speech server");
  } else {
    Serial.println("[TCP] Connection failed, will retry");
  }
}

void setup() {
  Serial.begin(115200);
  delay(100);
  Serial.println("\nAI Speech Enhancement — ESP8266 NodeMCU V3");

  pinMode(PIN_STATUS_LED, OUTPUT);
  pinMode(PIN_FLASH_BTN, INPUT_PULLUP);
  update_status_led();

  /* Connect to Wi-Fi */
  WiFi.mode(WIFI_STA);
  WiFi.setSleepMode(WIFI_NONE_SLEEP);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("[WIFI] Connecting to %s", WIFI_SSID);
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print(".");
    poll_flash_button();
  }
  Serial.printf("\n[WIFI] Connected! IP: %s\n", WiFi.localIP().toString().c_str());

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

void loop() {
  poll_flash_button();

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
    if ((i & 0xFF) == 0) {
      yield();
    }
  }
  uint32_t rms = (uint32_t)sqrt((double)(sum_sq / CHUNK_SAMPLES));

  ensure_server_connected();

  bool tcp_ok = false;
  if (s_client.connected()) {
    speech_pkt_hdr_t hdr = {
      .magic       = PACKET_MAGIC,
      .flags       = (uint8_t)((s_bypass_mode ? FLAG_BYPASS : 0) | FLAG_NO_ECHO),
      .reserved    = 0,
      .payload_len = CHUNK_BYTES_I16
    };

    if (tcp_write_all(s_client, (const uint8_t *)&hdr, sizeof(hdr)) &&
        tcp_write_all(s_client, (const uint8_t *)s_rx_pcm_buf, CHUNK_BYTES_I16)) {
      tcp_ok = true;
    } else {
      Serial.println("[TCP] Stream lost, reconnecting...");
      s_client.stop();
    }
  }

  s_chunk_count++;
  if ((s_chunk_count % 8) == 1) {
    Serial.printf("[AUDIO] chunk=%lu mode=%s mic_rms=%lu mic_peak=%d tcp=%s\n",
                  (unsigned long)s_chunk_count,
                  s_bypass_mode ? "RAW" : "ENHANCED",
                  (unsigned long)rms,
                  (int)peak,
                  tcp_ok ? "OK" : "WAIT");
  }
}
