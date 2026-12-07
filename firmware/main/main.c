/*
 * AI in Speech Enhancement — ESP32 Firmware (ESP-IDF v5.4+)
 *
 * Full-duplex I2S bridge:
 *   INMP441 I2S Mic (I2S_NUM_0 RX) -> Wi-Fi TCP -> Laptop PyTorch U-Net
 *   MAX98357A I2S Amp (I2S_NUM_1 TX) <- Wi-Fi TCP <- Enhanced PCM
 *
 * BOOT button (GPIO0) toggles Enhanced vs Raw Bypass mode live.
 */

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>

#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "nvs_flash.h"

static const char *TAG = "speech_esp32";

/* Audio & Framing Constants (must match src/dsp.py and src/server.py) */
#define SAMPLE_RATE_HZ     16000
#define CHUNK_SAMPLES      2048
#define CHUNK_BYTES_I16    (CHUNK_SAMPLES * sizeof(int16_t))
#define PACKET_MAGIC       0xA15E
#define FLAG_BYPASS        0x01

/* Hardware Pin Mapping (ESP32 NodeMCU 30-pin) */
#define PIN_MIC_SCK        GPIO_NUM_26
#define PIN_MIC_WS         GPIO_NUM_25
#define PIN_MIC_SD         GPIO_NUM_33

#define PIN_AMP_BCLK       GPIO_NUM_14
#define PIN_AMP_LRC        GPIO_NUM_27
#define PIN_AMP_DIN        GPIO_NUM_12

#define PIN_BOOT_BTN       GPIO_NUM_0
#define PIN_STATUS_LED     GPIO_NUM_2

#define WIFI_CONNECTED_BIT BIT0

typedef struct __attribute__((packed)) {
    uint16_t magic;
    uint8_t flags;
    uint8_t reserved;
    uint32_t payload_len;
} speech_pkt_hdr_t;

static EventGroupHandle_t s_wifi_events;
static i2s_chan_handle_t s_rx_chan = NULL;
static i2s_chan_handle_t s_tx_chan = NULL;
static volatile bool s_bypass_mode = false;

static int32_t s_rx_raw_buf[CHUNK_SAMPLES];
static int16_t s_tx_pcm_buf[CHUNK_SAMPLES];
static int16_t s_rx_pcm_buf[CHUNK_SAMPLES];

static inline int16_t clamp_i16(int32_t v)
{
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    (void)data;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_events, WIFI_CONNECTED_BIT);
        ESP_LOGW(TAG, "Wi-Fi disconnected, reconnecting...");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)data;
        ESP_LOGI(TAG, "Got IP: " IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(s_wifi_events, WIFI_CONNECTED_BIT);
    }
}

static void init_wifi(void)
{
    s_wifi_events = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    wifi_config_t wifi_cfg = {0};
    strncpy((char *)wifi_cfg.sta.ssid, CONFIG_SPEECH_WIFI_SSID, sizeof(wifi_cfg.sta.ssid) - 1);
    strncpy((char *)wifi_cfg.sta.password, CONFIG_SPEECH_WIFI_PASSWORD, sizeof(wifi_cfg.sta.password) - 1);
    wifi_cfg.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
}

static void init_i2s(void)
{
    /* I2S_NUM_0: INMP441 MEMS Microphone (32-bit Philips I2S, Left channel) */
    i2s_chan_config_t rx_chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    rx_chan_cfg.dma_desc_num = 8;
    rx_chan_cfg.dma_frame_num = 256;
    ESP_ERROR_CHECK(i2s_new_channel(&rx_chan_cfg, NULL, &s_rx_chan));

    i2s_std_config_t rx_std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = PIN_MIC_SCK,
            .ws = PIN_MIC_WS,
            .dout = I2S_GPIO_UNUSED,
            .din = PIN_MIC_SD,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    rx_std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(s_rx_chan, &rx_std_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(s_rx_chan));

    /* I2S_NUM_1: MAX98357A 3W Amplifier (16-bit Philips I2S, Mono) */
    i2s_chan_config_t tx_chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_1, I2S_ROLE_MASTER);
    tx_chan_cfg.dma_desc_num = 8;
    tx_chan_cfg.dma_frame_num = 256;
    ESP_ERROR_CHECK(i2s_new_channel(&tx_chan_cfg, &s_tx_chan, NULL));

    i2s_std_config_t tx_std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE_HZ),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = PIN_AMP_BCLK,
            .ws = PIN_AMP_LRC,
            .dout = PIN_AMP_DIN,
            .din = I2S_GPIO_UNUSED,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(s_tx_chan, &tx_std_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(s_tx_chan));
}

static void init_gpio(void)
{
    gpio_config_t led_cfg = {
        .pin_bit_mask = 1ULL << PIN_STATUS_LED,
        .mode = GPIO_MODE_OUTPUT,
    };
    ESP_ERROR_CHECK(gpio_config(&led_cfg));
    gpio_set_level(PIN_STATUS_LED, 1); /* ON = Enhanced mode */

    gpio_config_t btn_cfg = {
        .pin_bit_mask = 1ULL << PIN_BOOT_BTN,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&btn_cfg));
}

static bool tcp_send_all(int sock, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(sock, p + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool tcp_recv_all(int sock, void *buf, size_t len)
{
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(sock, p + got, len - got, 0);
        if (n <= 0) return false;
        got += (size_t)n;
    }
    return true;
}

static int connect_to_server(void)
{
    int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (sock < 0) return -1;

    int nodelay = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    struct timeval tv = { .tv_sec = 2, .tv_usec = 0 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_in dest = {0};
    dest.sin_family = AF_INET;
    dest.sin_port = htons(CONFIG_SPEECH_SERVER_PORT);
    if (inet_pton(AF_INET, CONFIG_SPEECH_SERVER_IP, &dest.sin_addr) <= 0) {
        close(sock);
        return -1;
    }

    if (connect(sock, (struct sockaddr *)&dest, sizeof(dest)) != 0) {
        close(sock);
        return -1;
    }
    ESP_LOGI(TAG, "Connected to speech server %s:%d", CONFIG_SPEECH_SERVER_IP, CONFIG_SPEECH_SERVER_PORT);
    return sock;
}

static void button_poll_task(void *arg)
{
    (void)arg;
    int last_level = 1;
    int64_t last_toggle_us = 0;
    while (1) {
        int level = gpio_get_level(PIN_BOOT_BTN);
        int64_t now = esp_timer_get_time();
        if (last_level == 1 && level == 0 && (now - last_toggle_us) > 250000) {
            s_bypass_mode = !s_bypass_mode;
            gpio_set_level(PIN_STATUS_LED, s_bypass_mode ? 0 : 1);
            ESP_LOGI(TAG, "Mode switched -> %s", s_bypass_mode ? "RAW BYPASS" : "AI ENHANCED");
            last_toggle_us = now;
        }
        last_level = level;
        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

static void audio_stream_task(void *arg)
{
    (void)arg;
    int sock = -1;
    int64_t last_reconnect_us = 0;

    while (1) {
        size_t bytes_read = 0;
        esp_err_t err = i2s_channel_read(s_rx_chan, s_rx_raw_buf, sizeof(s_rx_raw_buf), &bytes_read, portMAX_DELAY);
        if (err != ESP_OK || bytes_read == 0) {
            continue;
        }

        size_t n_samples = bytes_read / sizeof(int32_t);
        for (size_t i = 0; i < n_samples; i++) {
            /* INMP441 outputs 24-bit MSB-aligned in 32-bit slot; shift by 14 for clean 16-bit gain */
            s_rx_pcm_buf[i] = clamp_i16(s_rx_raw_buf[i] >> 14);
        }

        bool wifi_up = (xEventGroupGetBits(s_wifi_events) & WIFI_CONNECTED_BIT) != 0;
        if (sock < 0 && wifi_up) {
            int64_t now = esp_timer_get_time();
            if ((now - last_reconnect_us) > 2000000) {
                sock = connect_to_server();
                last_reconnect_us = now;
            }
        }

        bool streamed = false;
        if (sock >= 0 && n_samples == CHUNK_SAMPLES) {
            speech_pkt_hdr_t hdr = {
                .magic = PACKET_MAGIC,
                .flags = s_bypass_mode ? FLAG_BYPASS : 0,
                .reserved = 0,
                .payload_len = (uint32_t)(n_samples * sizeof(int16_t)),
            };
            speech_pkt_hdr_t resp_hdr = {0};
            if (tcp_send_all(sock, &hdr, sizeof(hdr)) &&
                tcp_send_all(sock, s_rx_pcm_buf, hdr.payload_len) &&
                tcp_recv_all(sock, &resp_hdr, sizeof(resp_hdr)) &&
                resp_hdr.magic == PACKET_MAGIC &&
                resp_hdr.payload_len == hdr.payload_len &&
                tcp_recv_all(sock, s_tx_pcm_buf, resp_hdr.payload_len)) {
                streamed = true;
            } else {
                ESP_LOGW(TAG, "Server stream lost (%d); falling back to local bypass", errno);
                close(sock);
                sock = -1;
            }
        }

        const int16_t *play_buf = streamed ? s_tx_pcm_buf : s_rx_pcm_buf;
        size_t bytes_written = 0;
        i2s_channel_write(s_tx_chan, play_buf, n_samples * sizeof(int16_t), &bytes_written, portMAX_DELAY);
    }
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    init_gpio();
    init_i2s();
    init_wifi();

    xTaskCreatePinnedToCore(button_poll_task, "btn_poll", 2048, NULL, 4, NULL, 0);
    xTaskCreatePinnedToCore(audio_stream_task, "audio_stream", 8192, NULL, 6, NULL, 1);
    ESP_LOGI(TAG, "AI Speech Enhancement ESP32 Node ready");
}
