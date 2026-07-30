/*********************************************************************************
 * ESP32 Weather Station with SD Card Backup & Supabase Sync (v4)
 *
 * * v4 Changes:
 * - DECOUPLED the SD card from boot. A failed/corrupted SD card NO LONGER
 *   reboots the device. The station now runs in a "degraded" mode: it keeps
 *   reading sensors and sending live data to Supabase, just without local
 *   backup. This prevents the infinite "SD init failed -> reboot" loop that
 *   took the whole remote station offline.
 * - All SD operations (saveDataToSD / processBacklog) are now guarded by an
 *   `sdAvailable` flag.
 * - The device periodically re-attempts to mount the SD card in the main loop
 *   (every SD_RETRY_INTERVAL), so a transient glitch self-heals with no reboot.
 * - If an SD operation fails mid-run, `sdAvailable` is cleared so the recovery
 *   path takes over automatically.
 *
 * * v3.1 Changes:
 * - Added automatic reboot on BME280 / SDS011 initialization failure
 *   (SD card is now exempt from this — see v4 changes above)
 *
 * * v3 Changes:
 * - Fixed time sync loop issues - now properly retries WiFi connection
 * - Added retry counter with automatic reboot after max retries
 * - Improved syncTime() to wait for confirmation and return success status
 *
 * * v2 Changes:
 * - Added LED status indicators for system state and errors.
 * - Implemented precise logging to trigger exactly on 5-minute intervals.
 * - Added a check to ensure time is properly synced before logging data.
 *
 * * Features:
 * - Reads Temperature, Humidity, Pressure (BME280)
 * - Reads PM2.5 and PM10 (SDS011) in power-saving query mode
 * - Counts rainfall tips (A3114 Hall Effect Sensor) using interrupts
 * - Logs data every 5 minutes
 * - Synchronizes time with NTP server for Indian Standard Time (IST)
 * - Sends data to a Supabase Edge Function
 * - If offline AND an SD card is present, saves data to an SD card JSON backlog
 * - In the background, uploads backlog data without delaying current sensor reads
 *
 * * Libraries to Install:
 * - Adafruit BME280 Library
 * - Adafruit Unified Sensor
 * - SDS dust sensors library by Radoslaw Pepplinkhausen (lewapek)
 * - ArduinoJson by Benoit Blanchon
 *********************************************************************************/

// --- Standard Libraries ---
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include "time.h"

// --- Sensor Libraries ---
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BME280.h>
#include <SdsDustSensor.h>
#include <SPI.h>
#include <SD.h>

// --- WiFi & Supabase Configuration ---
// Defines WIFI_SSID, WIFI_PASSWORD, SUPABASE_URL and SUPABASE_TOKEN.
// secrets.h is gitignored: copy secrets.h.example to secrets.h and fill it in
// before flashing. The Arduino IDE requires it to sit in this sketch folder.
#include "secrets.h"

// --- NTP Configuration for Indian Standard Time (IST) ---
const char* NTP_SERVER = "pool.ntp.org";
const long  GMT_OFFSET_SEC = 5 * 3600 + 30 * 60; // UTC +5:30
const int   DAYLIGHT_OFFSET_SEC = 0;

// --- Pin Definitions ---
#define LED_PIN  2 // Onboard LED
// SD Card
#define SD_CS    5
#define SD_MOSI 23
#define SD_MISO 19
#define SD_CLK  18
// SDS011 (connected to Hardware Serial Port 2)
#define SDS_RX_PIN 16
#define SDS_TX_PIN 17
// Hall Effect Sensor
#define HALL_SENSOR_PIN 14

// --- Timing Control (all in milliseconds) ---
const unsigned long WIFI_TIMEOUT = 20 * 1000;          // 20 seconds
const unsigned long BACKLOG_SYNC_INTERVAL = 15 * 1000; // Try to sync backlog every 15s
const unsigned long SD_RETRY_INTERVAL = 60 * 1000;     // Re-attempt SD mount every 60s when unavailable
volatile unsigned long lastTipTime = 0;
unsigned long lastBacklogSyncTime = 0;
unsigned long lastSdRetryTime = 0;

// --- Time Sync Retry Management ---
int timeRetryCount = 0;
const int MAX_TIME_RETRIES = 20; // 20 retries = ~100 seconds before reboot

// --- Global Sensor Objects ---
Adafruit_BME280 bme;
HardwareSerial SerialSDS(2);
SdsDustSensor sds(SerialSDS);

// --- Rain Gauge Counter ---
volatile int rainTipCounter = 0;
portMUX_TYPE rainMux = portMUX_INITIALIZER_UNLOCKED;

// --- State Management ---
bool sdsIsWarmingUp = false;
bool sdAvailable = false;   // v4: SD is optional; station runs without it.

// --- Data Structure ---
struct WeatherData {
  String timestamp;
  float temperature = NAN;
  float humidity = NAN;
  float pressure = NAN;
  float pm25 = NAN;
  float pm10 = NAN;
  int rain_tips = 0;
};

// --- Function Prototypes ---
void setupWifi();
bool syncTime();
void blinkLed(int count, int duration);
void rebootSystem(const char* reason);
void IRAM_ATTR handleRainTip();
bool initSD();
WeatherData collectSensorData(const struct tm* timeinfo);
bool sendDataToSupabase(String jsonPayload);
void saveDataToSD(const WeatherData& data);
void processBacklog();

//================================================================================
// SETUP
//================================================================================
void setup() {
  Serial.begin(115200);
  delay(1000); // Give serial monitor time to connect
  pinMode(LED_PIN, OUTPUT);
  Serial.println("\n\n========================================");
  Serial.println("ESP32 Weather Station Booting Up (v4)");
  Serial.println("========================================\n");

  // --- Initialize BME280 ---
  Serial.print("Initializing BME280 sensor...");
  if (!bme.begin(0x76)) {
    Serial.println(" FAILED!");
    Serial.println("Could not find a valid BME280 sensor, check wiring!");
    rebootSystem("BME280 initialization failed");
  }
  Serial.println(" OK");

  // --- Initialize SDS011 ---
  Serial.print("Initializing SDS011 sensor...");
  SerialSDS.begin(9600, SERIAL_8N1, SDS_RX_PIN, SDS_TX_PIN);
  sds.begin();

  Serial.println(sds.setQueryReportingMode().toString());
  sds.sleep();
  Serial.println(" OK (sleep mode)");

  // --- Initialize SD Card (NON-FATAL in v4) ---
  // The SD card is only a backup/backlog buffer. If it fails to mount we do
  // NOT reboot — the station keeps running on the live Supabase path and
  // re-attempts the mount periodically in the main loop.
  Serial.print("Initializing SD card...");
  sdAvailable = initSD();
  if (sdAvailable) {
    Serial.println(" OK");
  } else {
    Serial.println(" FAILED!");
    Serial.println("SD Card unavailable. Continuing WITHOUT local backup.");
    Serial.println("Will keep sending live data and retry the card periodically.");
  }

  // --- Initialize Rain Gauge Interrupt ---
  Serial.print("Initializing Rain Gauge interrupt...");
  pinMode(HALL_SENSOR_PIN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(HALL_SENSOR_PIN), handleRainTip, FALLING);
  Serial.println(" OK");

  // --- Connect to WiFi & Sync Time ---
  Serial.println("\nConnecting to network...");
  setupWifi();

  Serial.println("Synchronizing time...");
  if (!syncTime()) {
    Serial.println("WARNING: Initial time sync failed. Will retry in main loop.");
  }

  Serial.println("\n========================================");
  Serial.println("Setup Complete - Entering Main Loop");
  Serial.println("========================================\n");
  blinkLed(3, 200); // Signal successful boot
}

//================================================================================
// MAIN LOOP
//================================================================================
void loop() {
  struct tm timeinfo;
  bool timeValid = getLocalTime(&timeinfo);

  // Check if time is valid and properly synced
  if (!timeValid || timeinfo.tm_year < (2024 - 1900)) {
    timeRetryCount++;
    Serial.printf("Time sync issue (attempt %d/%d). ", timeRetryCount, MAX_TIME_RETRIES);

    if (!timeValid) {
      Serial.println("Failed to get local time.");
    } else {
      Serial.printf("Time not synchronized (year=%d).\n", timeinfo.tm_year + 1900);
    }

    Serial.println("Checking WiFi and retrying sync...");
    setupWifi(); // Ensure WiFi is connected
    syncTime();  // Retry time sync
    blinkLed(10, 50); // Fast blink to indicate error

    // Safety mechanism: reboot if stuck
    if (timeRetryCount >= MAX_TIME_RETRIES) {
      Serial.println("Time sync failed after max retries.");
      rebootSystem("Time sync failure - max retries exceeded");
    }

    delay(5000); // Wait before retry
    return;
  }

  // Time is valid - reset retry counter
  timeRetryCount = 0;

  // --- Precise Timing Logic ---
  int secondsUntilNextLog = (5 - (timeinfo.tm_min % 5)) * 60 - timeinfo.tm_sec;

  // Trigger SDS011 wakeup 31 seconds before the 5-minute mark.
  if (secondsUntilNextLog == 31 && !sdsIsWarmingUp) {
    Serial.printf(">>> %d seconds to next log. Waking up SDS011.\n", secondsUntilNextLog);
    sds.wakeup();
    sdsIsWarmingUp = true;
  }

  // Trigger data collection exactly on the 5-minute mark.
  if (timeinfo.tm_min % 5 == 0 && timeinfo.tm_sec == 0 && sdsIsWarmingUp) {
    digitalWrite(LED_PIN, HIGH); // LED ON during collection

    Serial.println("\n========================================");
    Serial.println("5-Minute Mark: Starting Data Collection");
    Serial.println("========================================");
    WeatherData currentData = collectSensorData(&timeinfo);

    // Attempt to send current data if online, otherwise save to SD
    if (WiFi.status() == WL_CONNECTED) {
      JsonDocument doc;
      doc["time"] = currentData.timestamp;
      doc["temperature"] = currentData.temperature;
      doc["humidity"] = currentData.humidity;
      doc["pressure"] = currentData.pressure;
      doc["rain_tips"] = currentData.rain_tips;
      doc["pm_25"] = currentData.pm25;
      doc["pm_10"] = currentData.pm10;

      String jsonPayload;
      serializeJson(doc, jsonPayload);

      Serial.println("Attempting to send current data to Supabase...");
      if (!sendDataToSupabase(jsonPayload)) {
        Serial.println("Failed to send current data. Saving to SD card backlog.");
        saveDataToSD(currentData);
      } else {
        Serial.println("✓ Current data sent successfully.");
      }
    } else {
      Serial.println("WiFi is disconnected. Saving current data to SD card backlog.");
      setupWifi(); // Attempt to reconnect
      saveDataToSD(currentData);
    }

    digitalWrite(LED_PIN, LOW); // LED OFF after processing
    blinkLed(1, 100); // One blink for success
    sdsIsWarmingUp = false; // Reset the flag for the next cycle
    delay(1000); // Crucial delay to prevent re-triggering within the same second
  }

  // --- Task: Recover the SD card if it is currently unavailable ---
  // Single, non-blocking mount attempt (no internal retry/delay) so it does
  // not disturb the precise 5-minute timing above.
  if (!sdAvailable && millis() - lastSdRetryTime >= SD_RETRY_INTERVAL) {
    lastSdRetryTime = millis();
    if (SD.begin(SD_CS, SPI)) {
      sdAvailable = true;
      Serial.println("✓ SD card recovered and remounted. Local backup re-enabled.");
    }
  }

  // --- Task: Process one backlog item from SD card (non-blocking) ---
  if (sdAvailable && millis() - lastBacklogSyncTime >= BACKLOG_SYNC_INTERVAL) {
    lastBacklogSyncTime = millis();
    if (WiFi.status() == WL_CONNECTED) {
      processBacklog();
    }
  }
}

//================================================================================
// HELPER FUNCTIONS
//================================================================================

/**
 * @brief Blinks the onboard LED for status indication.
 * @param count Number of blinks.
 * @param duration Milliseconds for each on/off cycle.
 */
void blinkLed(int count, int duration) {
  for (int i = 0; i < count; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(duration / 2);
    digitalWrite(LED_PIN, LOW);
    delay(duration / 2);
  }
}

/**
 * @brief Reboots the system after displaying an error message and LED pattern.
 * @param reason The reason for the reboot (displayed in serial output).
 */
void rebootSystem(const char* reason) {
  Serial.println("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
  Serial.println("SYSTEM REBOOT REQUIRED");
  Serial.print("Reason: ");
  Serial.println(reason);
  Serial.println("Rebooting in 5 seconds...");
  Serial.println("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");

  // Distinctive LED pattern: 5 long blinks
  for (int i = 0; i < 5; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(500);
    digitalWrite(LED_PIN, LOW);
    delay(500);
  }

  delay(4000); // Additional delay (total 5 seconds)
  ESP.restart();
}

/**
 * @brief Attempts to initialize the SD card. Non-fatal: returns success/failure
 *        instead of rebooting, so the caller can decide to run degraded.
 * @return True if the card mounted successfully, false otherwise.
 */
bool initSD() {
  SPI.begin(SD_CLK, SD_MISO, SD_MOSI, SD_CS);
  for (int i = 1; i <= 3; i++) {
    if (SD.begin(SD_CS, SPI)) return true;
    Serial.printf(" retry %d/3...", i);
    delay(1000);
  }
  return false;
}

/**
 * @brief Connects to WiFi with a timeout.
 */
void setupWifi() {
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("✓ WiFi already connected.");
    return;
  }

  Serial.print("Connecting to WiFi");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  unsigned long startAttemptTime = millis();

  while (WiFi.status() != WL_CONNECTED && millis() - startAttemptTime < WIFI_TIMEOUT) {
    Serial.print(".");
    delay(500);
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println(" FAILED (timeout)");
    Serial.println("Will retry later...");
  } else {
    Serial.println(" OK");
    Serial.print("IP Address: ");
    Serial.println(WiFi.localIP());
  }
}

/**
 * @brief Synchronizes the device's internal clock with an NTP server.
 * @return True if time sync was successful, false otherwise.
 */
bool syncTime() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Cannot sync time - WiFi not connected.");
    return false;
  }

  Serial.print("Synchronizing time with NTP server");
  configTime(GMT_OFFSET_SEC, DAYLIGHT_OFFSET_SEC, NTP_SERVER);

  // Wait up to 10 seconds for time sync to complete
  int retry = 0;
  struct tm timeinfo;
  while (!getLocalTime(&timeinfo) && retry < 10) {
    Serial.print(".");
    delay(1000);
    retry++;
  }

  if (retry >= 10) {
    Serial.println(" FAILED (timeout)");
    return false;
  }

  // Verify time is reasonable (year >= 2024)
  if (timeinfo.tm_year < (2024 - 1900)) {
    Serial.printf(" FAILED (invalid year: %d)\n", timeinfo.tm_year + 1900);
    return false;
  }

  Serial.println(" OK");
  Serial.print("Current time: ");
  Serial.println(&timeinfo, "%A, %B %d %Y %H:%M:%S");
  return true;
}

/**
 * @brief Interrupt Service Routine for the rain gauge. Increments a counter.
 */
void IRAM_ATTR handleRainTip() {
  unsigned long currentTime = millis();
  if (currentTime - lastTipTime > 200) { // 200ms debounce
    portENTER_CRITICAL_ISR(&rainMux);
    rainTipCounter++;
    lastTipTime = currentTime;
    portEXIT_CRITICAL_ISR(&rainMux);
  }
}

/**
 * @brief Takes readings from all sensors and returns a populated data struct.
 * @param timeinfo A pointer to the current time structure to create the timestamp.
 */
WeatherData collectSensorData(const struct tm* timeinfo) {
  WeatherData data;

  // --- Create Timestamp ---
  char timeString[25];
  strftime(timeString, sizeof(timeString), "%Y-%m-%dT%H:%M:%SZ", timeinfo);
  data.timestamp = String(timeString);
  Serial.print("Timestamp: "); Serial.println(data.timestamp);

  // --- Read SDS011 (already warmed up) ---
  PmResult pm = sds.queryPm();
  if (pm.isOk()) {
    data.pm25 = pm.pm25;
    data.pm10 = pm.pm10;
    Serial.printf("SDS011: PM2.5=%.2f µg/m³, PM10=%.2f µg/m³\n", data.pm25, data.pm10);
  } else {
    Serial.print("Could not read from SDS011, error: ");
    Serial.println(pm.statusToString());
  }
  Serial.println("Putting SDS011 back to sleep.");
  sds.sleep();

  // --- Read BME280 ---
  data.temperature = bme.readTemperature();
  data.humidity = bme.readHumidity();
  data.pressure = bme.readPressure() / 100.0F; // Convert Pa to hPa
  Serial.printf("BME280: Temp=%.2f°C, Humidity=%.2f%%, Pressure=%.2f hPa\n",
                data.temperature, data.humidity, data.pressure);

  // --- Read Rain Gauge ---
  portENTER_CRITICAL(&rainMux);
  data.rain_tips = rainTipCounter;
  rainTipCounter = 0;
  portEXIT_CRITICAL(&rainMux);
  Serial.printf("Rain Gauge: %d tips since last log\n", data.rain_tips);

  return data;
}

/**
 * @brief Sends a JSON payload to the Supabase function.
 * @param jsonPayload The JSON string to send.
 * @return True on success (HTTP 2xx), false otherwise.
 */
bool sendDataToSupabase(String jsonPayload) {
  if (WiFi.status() != WL_CONNECTED) return false;
  HTTPClient http;
  http.begin(SUPABASE_URL);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("Authorization", SUPABASE_TOKEN);
  http.setTimeout(15000); // 15 second timeout
  int httpResponseCode = http.POST(jsonPayload);
  Serial.print("Supabase HTTP Response code: ");
  Serial.println(httpResponseCode);
  http.end();
  return (httpResponseCode >= 200 && httpResponseCode < 300);
}

/**
 * @brief Saves a WeatherData struct to the SD card backlog file.
 *        No-op if the SD card is currently unavailable (data for this
 *        interval is lost, but the station keeps running).
 * @param data The data to save.
 */
void saveDataToSD(const WeatherData& data) {
  if (!sdAvailable) {
    Serial.println("SD card unavailable - cannot back up. Data for this interval is lost.");
    return;
  }

  File file = SD.open("/backlog.json", FILE_APPEND);
  if (!file) {
    Serial.println("Failed to open backlog.json for writing. Marking SD as unavailable.");
    sdAvailable = false; // Trigger periodic remount/recovery in the main loop.
    return;
  }
  JsonDocument doc;
  doc["time"] = data.timestamp;
  doc["temperature"] = data.temperature;
  doc["humidity"] = data.humidity;
  doc["pressure"] = data.pressure;
  doc["rain_tips"] = data.rain_tips;
  doc["pm_25"] = data.pm25;
  doc["pm_10"] = data.pm10;
  if (serializeJson(doc, file) == 0) {
    Serial.println("Failed to write to backlog file.");
  } else {
    Serial.println("✓ Data record appended to backlog.json");
  }
  file.println(); // Add a newline to separate JSON objects
  file.close();
}

/**
 * @brief Reads ONE line from the backlog, tries to send it, and removes it on success.
 */
void processBacklog() {
  if (!sdAvailable) return;
  if (!SD.exists("/backlog.json")) return;
  File backlogFile = SD.open("/backlog.json", FILE_READ);
  if (!backlogFile) {
    Serial.println("Could not open backlog.json. Marking SD as unavailable.");
    sdAvailable = false;
    return;
  }
  if (backlogFile.size() == 0) {
    backlogFile.close();
    SD.remove("/backlog.json");
    return;
  }
  String firstLine = backlogFile.readStringUntil('\n');
  firstLine.trim();
  if (firstLine.length() > 0) {
    Serial.println("Found backlog data. Attempting to sync oldest record...");
    if (sendDataToSupabase(firstLine)) {
      Serial.println("✓ Backlog record sent successfully. Removing from file.");
      File tempFile = SD.open("/temp_backlog.json", FILE_WRITE);
      if (!tempFile) {
          Serial.println("Could not create temp file. Aborting backlog sync.");
          backlogFile.close();
          return;
      }
      while (backlogFile.available()) {
        tempFile.write(backlogFile.read());
      }
      backlogFile.close();
      tempFile.close();
      SD.remove("/backlog.json");
      SD.rename("/temp_backlog.json", "/backlog.json");
      Serial.println("Backlog file updated.");
    } else {
      Serial.println("Failed to send backlog record. Will retry later.");
      backlogFile.close();
    }
  } else {
      backlogFile.close();
      SD.remove("/backlog.json");
  }
}
