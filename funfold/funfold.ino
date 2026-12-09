/*
 * funfold — Standalone SSD1306 OLED display sketch for ESP8266 NodeMCU V3
 *
 * Wiring (0.96" I2C SSD1306 128x64, addr 0x3C):
 *   OLED VCC -> 3V3
 *   OLED GND -> GND
 *   OLED SCL -> D1 (GPIO5)
 *   OLED SDA -> D2 (GPIO4)
 */

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "bitmap.h"

#define PIN_OLED_SDA   4   /* D2 = GPIO4 */
#define PIN_OLED_SCL   5   /* D1 = GPIO5 */
#define OLED_WIDTH     128
#define OLED_HEIGHT    64
#define OLED_I2C_ADDR  0x3C

static Adafruit_SSD1306 s_display(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);

void setup() {
  Serial.begin(115200);
  delay(100);

  Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL);
  Wire.setClock(400000);

  if (!s_display.begin(SSD1306_SWITCHCAPVCC, OLED_I2C_ADDR)) {
    Serial.println("[OLED] SSD1306 not found at 0x3C");
    return;
  }

  s_display.clearDisplay();
  s_display.drawBitmap(0, 0, FUNFOLD_BITMAP, FUNFOLD_BMP_W, FUNFOLD_BMP_H, SSD1306_WHITE);
  s_display.display();
  Serial.println("[OLED] Bitmap rendered");
}

void loop() {
  delay(100);
}
