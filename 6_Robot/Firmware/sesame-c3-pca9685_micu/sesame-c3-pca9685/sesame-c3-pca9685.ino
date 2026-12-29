#include <WiFi.h>
#include <esp_mac.h>
#include <WebServer.h>
#include <DNSServer.h>
#include <ESPmDNS.h>
#include <Wire.h>
#include "servo-hardware.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "face-bitmaps.h"
#include "movement-sequences.h"
#include "captive-portal.h"

// --- Access Point Configuration ---
// This is the network the Robot will create
char AP_SSID[12] = "Sesame-0000";
// Use the permanent station MAC suffix; stable across restarts/reflashing.
void initializeApName() {
  uint8_t mac[6];
  ESP_ERROR_CHECK(esp_read_mac(mac, ESP_MAC_WIFI_STA));
  snprintf(AP_SSID, sizeof(AP_SSID), "Sesame-%02X%02X", mac[4], mac[5]);
}

// --- Station Mode Configuration (Optional) ---
// Set these to connect to your home/office WiFi network
// Leave NETWORK_SSID empty to disable station mode
#define NETWORK_SSID ""  // Your WiFi network name
#define NETWORK_PASS ""  // Your WiFi password
#define ENABLE_NETWORK_MODE false  // Set to true to enable network connection attempts

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1
#define OLED_I2C_ADDR 0x3C

#define I2C_SDA 4
#define I2C_SCL 5

// DNS Server for Captive Portal
DNSServer dnsServer;
const byte DNS_PORT = 53;

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);
bool oledReady = false;
uint32_t bootId = 0;
int resetCode = 0;
WebServer server(80);

// Global state for animations
String currentCommand = "";
// Non-null only while a queued movement owns the OLED expression.
const char* activeMotionFace = nullptr;

// 꽥꽥이: 걷기 감시(워치독). /cmd?go=forward&ttl=800 처럼 ttl(ms)을 붙여 걷게 하면,
// 그 시간 안에 같은 요청이 다시 오지 않을 때 스스로 서기 자세로 멈춘다(PC·WiFi 가 끊겨도 계속 걸어가지 않게).
// 같은 방향을 ttl 과 함께 다시 받으면 걸음을 끊지 않고 시한만 늘린다. ttl 없이 보낸 걷기는 예전처럼 감시하지 않는다.
bool goWatch = false;
unsigned long goWatchStart = 0;
unsigned long goWatchTtl = 0;
unsigned long goWatchTrips = 0;   // 감시가 로봇을 세운 횟수(/api/status)
void checkGoWatch();
String currentFaceName = "default";
const unsigned char* const* currentFaceFrames = nullptr;
uint8_t currentFaceFrameCount = 0;
uint8_t currentFaceFrameIndex = 0;
unsigned long lastFaceFrameMs = 0;
int faceFps = 8;
FaceAnimMode currentFaceMode = FACE_ANIM_LOOP;
int8_t faceFrameDirection = 1;
bool faceAnimFinished = false;
int currentFaceFps = 0;
bool idleActive = false;
bool idleBlinkActive = false;
unsigned long nextIdleBlinkMs = 0;
uint8_t idleBlinkRepeatsLeft = 0;

// WiFi Info Scrolling
unsigned long lastInputTime = 0;
bool firstInputReceived = false;
bool showingWifiInfo = false;
int wifiScrollPos = 0;
unsigned long lastWifiScrollMs = 0;
String wifiInfoText = "";

// Network Mode
bool networkConnected = false;
IPAddress networkIP;
String deviceHostname = "sesame-robot";
bool mdnsOk = false;

// Runtime WiFi provisioning (web UI) — the connect attempt runs as a state
// machine driven from loop() so HTTP handlers never block the captive portal.
enum WifiSetupState { WIFI_SETUP_IDLE, WIFI_SETUP_QUEUED, WIFI_SETUP_CONNECTING };
WifiSetupState wifiSetupState = WIFI_SETUP_IDLE;
String wifiSetupSsid = "";
String wifiSetupPass = "";
String wifiSetupError = "";          // result of the last finished attempt ("" = none/success)
unsigned long wifiSetupQueuedMs = 0;
unsigned long wifiSetupStartMs = 0;
bool wifiRestoreApOnly = false;      // drop the station iface again after an AP-only scan
const uint32_t WIFI_CONNECT_TIMEOUT_MS = 15000;
const uint32_t WIFI_SETUP_START_DELAY_MS = 300;  // let the HTTP response flush before the AP channel may hop

// Hotspot configuration; provisioning and reconnection run while idle.
void startObserverWifi();
#include "hotspot-autojoin.h"

// Physical channel order: R1 R2 L1 L2 R3 R4 L3 L4
// Subtrim values for each servo (offset in degrees)
int8_t servoSubtrim[8] = {0, 0, 0, 0, 0, 0, 0, 0};


// Animation constants
int frameDelay = 100;
int walkCycles = 10;
int motorCurrentDelay = 20; // ms delay between motor movements to prevent over-current

// 꽥꽥이: 걸음 튜닝(보폭/발 들기/회전 비율), 속도 설정과 함께 NVS 저장
#include "gait-tuning.h"

struct FaceEntry {
  const char* name;
  const unsigned char* const* frames;
  uint8_t maxFrames;
};

static const uint8_t MAX_FACE_FRAMES = 6;

#define MAKE_FACE_FRAMES(name) \
  const unsigned char* const face_##name##_frames[] = { \
    epd_bitmap_##name, epd_bitmap_##name##_1, epd_bitmap_##name##_2, \
    epd_bitmap_##name##_3, epd_bitmap_##name##_4, epd_bitmap_##name##_5 \
  };

#define X(name) MAKE_FACE_FRAMES(name)
FACE_LIST
#undef X
#undef MAKE_FACE_FRAMES

const FaceEntry faceEntries[] = {
#define X(name) { #name, face_##name##_frames, MAX_FACE_FRAMES },
  FACE_LIST
#undef X
  { "default", face_defualt_frames, MAX_FACE_FRAMES }
};

struct FaceFpsEntry {
  const char* name;
  uint8_t fps;
};

const FaceFpsEntry faceFpsEntries[] = {
  { "walk", 1 },
  { "rest", 1 },
  { "swim", 1 },
  { "dance", 1 },
  { "wave", 1 },
  { "point", 5 },
  { "stand", 1 },
  { "cute", 1 },
  { "pushup", 1 },
  { "freaky", 1 },
  { "bow", 1 },
  { "worm", 1 },
  { "shake", 1 },
  { "shrug", 1 },
  { "dead", 2 },
  { "crab", 1 },
  { "idle", 1 },
  { "idle_blink", 7 },
  { "default", 1 },
  // Conversational faces (manually controlled by Python - no auto-animation)
  { "happy", 1 },
  { "talk_happy", 1 },
  { "sad", 1 },
  { "talk_sad", 1 },
  { "angry", 1 },
  { "talk_angry", 1 },
  { "surprised", 1 },
  { "talk_surprised", 1 },
  { "sleepy", 1 },
  { "talk_sleepy", 1 },
  { "love", 1 },
  { "talk_love", 1 },
  { "excited", 1 },
  { "talk_excited", 1 },
  { "confused", 1 },
  { "talk_confused", 1 },
  { "thinking", 1 },
  { "talk_thinking", 1 },
};


// Prototypes
void setServoAngle(uint8_t channel, int angle);
void processSerial();
void stopMotion();
void queueMotion(const String& cmd);
void updateFaceBitmap(const unsigned char* bitmap);
void setFace(const String& faceName);
void setFaceMode(FaceAnimMode mode);
void setFaceWithMode(const String& faceName, FaceAnimMode mode);
void updateAnimatedFace();
void delayWithFace(unsigned long ms);
void enterIdle();
void exitIdle();
void updateIdleBlink();
int getFaceFpsForName(const String& faceName);
bool pressingCheck(String cmd, int ms);
void handleGetSettings();
void handleSetSettings();
void handleGetStatus();
void handleApiCommand();
void updateWifiInfoScroll();
void recordInput();
bool connectToWifi(const String& ssid, const String& pass, uint32_t timeoutMs = 10000);
void handleWifiScan();
void handleWifiConnect();
void handleWifiStatus();
void handleNotFound();
String jsonEscape(const String& s);
bool startMdns();
void announceNetwork(const String& ssid);
void setApOnlyInfoText();
void showWifiInfoNow();
void updateWifiSetup();
void finishWifiSetup(const String& err);

// 꽥꽥이: 펌웨어 버전 + WiFi 펌웨어 업데이트(/api/ota)
#include "ota-update.h"
#include "observer-usb.h"
#include "observer-wifi.h"

void handleRoot() {
  server.send(200, "text/html", index_html);
}

void handleCommandWeb() {
  if (otaActive && !server.hasArg("stop")) { server.send(409,"text/plain","OTA active"); return; }
  if (observerGuard.active() && !server.hasArg("stop")) {
    server.send(409, "text/plain", "Observer direct control is active"); return;
  }
  if (observerMotionActive() && server.hasArg("stop")) {
    observerHalt("MANUAL_STOP");
    server.send(200, "text/plain", "OK"); return;
  }
  if (observerHold.active() && !server.hasArg("stop") && !(server.hasArg("pose") && server.arg("pose")=="stand" && !server.hasArg("go") && !server.hasArg("motor"))) {
    server.send(409,"text/plain","Recovery hold: only stand or stop allowed");return;
  }
  // We send 200 OK immediately so the web browser doesn't hang waiting for animation to finish
  if (server.hasArg("pose")) {
    runtimeSpeedPct = 100;
    queueMotion(server.arg("pose"));
    recordInput();
    exitIdle();
    server.send(200, "text/plain", "OK"); 
  } 
  else if (server.hasArg("go")) {
    String dir = server.arg("go");
    long ttl = server.hasArg("ttl") ? server.arg("ttl").toInt() : 0;
    runtimeSpeedPct = server.hasArg("speed") ? constrain(server.arg("speed").toInt(), 10, 100) : 100;
    if (ttl > 0 && goWatch && dir == currentCommand) {
      // 같은 방향을 다시 받음: 걸음을 처음부터 다시 시작하지 않고 시한만 늘린다
      goWatchStart = millis();
      goWatchTtl = (unsigned long)constrain(ttl, 200L, 10000L);
    } else {
      queueMotion(dir);               // 감시를 끈다
      if (ttl > 0 && currentCommand == dir) {
        goWatch = true;
        goWatchStart = millis();
        goWatchTtl = (unsigned long)constrain(ttl, 200L, 10000L);
      }
    }
    recordInput();
    exitIdle();
    server.send(200, "text/plain", "OK");
  } 
  else if (server.hasArg("stop")) {
    runtimeSpeedPct = 100;
    observerHalt("MANUAL_STOP");
    recordInput();
    server.send(200, "text/plain", "OK");
  }
  else if (server.hasArg("motor") && server.hasArg("value")) {
    if (motionRunning || !pcaReady) { server.send(409, "text/plain", "Stop motion first; PCA must be ready"); return; }
    motionStopped = false;
    int motorNum = server.arg("motor").toInt();
    int servoIdx = servoNameToIndex(server.arg("motor"));
    int angle = server.arg("value").toInt();
    if (motorNum >= 1 && motorNum <= 8 && angle >= 0 && angle <= 180) {
      setServoAngle(motorNum - 1, angle); // Convert 1-based to 0-based index
      recordInput();
      server.send(200, "text/plain", "OK");
    } else if (servoIdx != -1 && angle >= 0 && angle <= 180) {
      setServoAngle(servoIdx, angle);
      recordInput();
      server.send(200, "text/plain", "OK");
    } else {
      server.send(400, "text/plain", "Invalid motor or angle");
    }
  }
  else {
    server.send(400, "text/plain", "Bad Args");
  }
}

void handleGetSettings() {
  String json = "{";
  json += "\"frameDelay\":" + String(frameDelay) + ",";
  json += "\"walkCycles\":" + String(walkCycles) + ",";
  json += "\"motorCurrentDelay\":" + String(motorCurrentDelay) + ",";
  json += "\"faceFps\":" + String(faceFps) + ",";
  json += "\"strideScale\":" + String(strideScale) + ",";
  json += "\"liftScale\":" + String(liftScale) + ",";
  json += "\"turnScale\":" + String(turnScale);
  json += ",\"runtimeSpeedPct\":" + String(runtimeSpeedPct);
  json += "}";
  server.send(200, "application/json", json);
}

void handleSetSettings() {
  if (observerMotionActive()) { server.send(409, "text/plain", "Observer direct control or recovery hold is active"); return; }
  if (server.hasArg("frameDelay")) frameDelay = server.arg("frameDelay").toInt();
  if (server.hasArg("walkCycles")) walkCycles = server.arg("walkCycles").toInt();
  if (server.hasArg("motorCurrentDelay")) motorCurrentDelay = server.arg("motorCurrentDelay").toInt();
  if (server.hasArg("faceFps")) faceFps = (int)max(1L, server.arg("faceFps").toInt());
  if (server.hasArg("strideScale")) strideScale = server.arg("strideScale").toInt();
  if (server.hasArg("liftScale")) liftScale = server.arg("liftScale").toInt();
  if (server.hasArg("turnScale")) turnScale = server.arg("turnScale").toInt();
  gaitClamp();
  faceFps = constrain(faceFps, 1, 60);
  gaitSave();  // 걸음/속도 설정은 재부팅 후에도 유지
  gaitPrint();
  server.send(200, "text/plain", "OK");
}

// API endpoint for network clients to get robot status
void handleGetStatus() {
  String json = "{";
  json += "\"pcaReady\":" + String(pcaReady ? "true" : "false") + ",";
  json += "\"motionStopped\":" + String(motionStopped ? "true" : "false") + ",";
  json += "\"currentCommand\":\"" + currentCommand + "\",";
  json += "\"currentFace\":\"" + currentFaceName + "\",";
  json += "\"networkConnected\":" + String(networkConnected ? "true" : "false") + ",";
  json += "\"apIP\":\"" + WiFi.softAPIP().toString() + "\",";
  json += "\"fw\":\"" KKWAK_FW_VERSION "\",";
  json += "\"id\":\"" + robotId() + "\",";
  const esp_partition_t* next=esp_ota_get_next_update_partition(nullptr);
  json += "\"ota\":" + String(next?"true":"false");
  json += ",\"otaAuth\":1,\"otaNonce\":\"" + String(otaNonce) + "\"";
  json += ",\"otaSlotSize\":" + String(next?next->size:0);
  json += ",\"otaActive\":" + String(otaActive?"true":"false");
  json += ",\"observerWifi\":" + String(observerUdpReady ? "true" : "false");
  json += ",\"observerPort\":" + String(OBS_WIFI_PORT);
  // Read-only calibration metadata, not measured joint feedback (V6).
  json += ",\"servoMode\":" + String(servoProfile->mode);
  json += ",\"pcaPrescale\":" + String(PCA_PRESCALE);
  json += ",\"observerActive\":" + String(observerGuard.active() ? "true" : "false");
  json += ",\"observerHolding\":" + String(observerHold.active()?"true":"false");
  json += ",\"observerWatchdogMs\":220";
  json += ",\"observerHoldMs\":" + String(observer_usb::HOLD_MS);
  json += ",\"observerHoldCount\":" + String(observerHoldCount);
  json += ",\"observerHoldTimeouts\":" + String(observerHoldTimeouts);
  json += ",\"motionRunning\":" + String(motionRunning ? "true" : "false");
  json += ",\"servoSubtrim\":[";
  for (int i=0;i<8;++i) { if(i) json+=","; json+=String((int)servoSubtrim[i]); }
  json += "],\"servoTrimUs\":[";
  for (int i=0;i<8;++i) { if(i) json+=","; json+=String(trimUs[i]); }
  json += "],\"servoReversed\":[";
  for (int i=0;i<8;++i) { if(i) json+=","; json+=(reversed[i]?"true":"false"); }
  json += "],\"lastCommandedUs\":[";
  for (int i=0;i<8;++i) { if(i) json+=","; json+=String(lastServoUs[i]); }
  json += "]";

  json += ",\"observerPair\":\"" OBS_WIFI_IMAGE_MARKER "\"";
  if (networkConnected) {
    json += ",\"networkIP\":\"" + networkIP.toString() + "\"";
    json += ",\"networkSSID\":\"" + jsonEscape(WiFi.SSID()) + "\"";
  }
  json += ",\"goWatch\":" + String(goWatch ? "true" : "false");       // 이 값이 있으면 /cmd?go=…&ttl= 을 지원하는 펌웨어
  json += ",\"goWatchTrips\":" + String(goWatchTrips);
  json += ",\"runtimeSpeedPct\":" + String(runtimeSpeedPct);
  json += ",\"bootId\":" + String(bootId);
  json += ",\"uptimeMs\":" + String(millis());
  json += ",\"resetCode\":" + String(resetCode);
  json += ",\"resetReason\":\"" + hsResetReason + "\"";
  json += ",\"wifiDisconnects\":" + String((uint32_t)hsDisconnectCount);
  json += ",\"wifiLastReason\":" + String((int)hsRecordedReason);
  json += ",\"wifiRssi\":" + String(WiFi.status()==WL_CONNECTED ? WiFi.RSSI() : 0);
  json += ",\"observerWatchdogTrips\":" + String(observerWatchdogTrips);
  json += ",\"observerHaltCount\":" + String(observerHaltCount);
  json += ",\"observerLastHalt\":\"" + String(observerLastHalt) + "\"";
  json += ",\"udpDuplicateRetries\":" + String(observerUdpRetries);
  json += ",\"udpBadAuth\":" + String(observerUdpBadAuth);
  json += ",\"i2cHz\":" + String(pcaBusHz);
  json += ",\"i2cBatchCount\":" + String(pcaBatchCount);
  json += ",\"i2cBatchFaults\":" + String(pcaBatchFaults);
  json += ",\"i2cLastUs\":" + String(pcaBatchLastUs);
  json += ",\"i2cMaxUs\":" + String(pcaBatchMaxUs);
  json += ",\"oledReady\":" + String(oledReady?"true":"false");
  json += ",\"hotspotState\":\"" + String(hsStateName()) + "\"";
  json += ",\"hotspotPreferred\":\"" + jsonEscape(hs.preferred) + "\"";
  json += "}";
  server.send(200, "application/json", json);
}

// API endpoint for network clients to send commands (JSON-based)
void handleApiCommand() {
  if (otaActive) { server.send(409,"application/json","{\"error\":\"OTA active\"}"); return; }
  if (observerGuard.active()) { server.send(409, "application/json", "{\"error\":\"Observer direct control is active\"}"); return; }
  if (server.method() != HTTP_POST) {
    server.send(405, "application/json", "{\"error\":\"Method not allowed\"}");
    return;
  }
  
  String body = server.arg("plain");
  
  Serial.println("API Command received:");
  Serial.println(body);
  
  // Check for face-only command (no movement)
  int faceOnlyStart = body.indexOf("\"face\":\"");
  if (faceOnlyStart == -1) {
    faceOnlyStart = body.indexOf("\"face\": \"");
  }
  
  // If we have a face but no command field, it's face-only
  bool faceOnly = (faceOnlyStart > 0 && body.indexOf("\"command\":") == -1 && body.indexOf("\"command\": ") == -1);
  
  String command = "";
  String face = "";
  
  // Parse face
  if (faceOnlyStart > 0) {
    faceOnlyStart = body.indexOf("\"", faceOnlyStart + 6) + 1;
    int faceEnd = body.indexOf("\"", faceOnlyStart);
    if (faceEnd > faceOnlyStart) {
      face = body.substring(faceOnlyStart, faceEnd);
      Serial.print("Parsed face: ");
      Serial.println(face);
    }
  }
  
  // Parse command (if not face-only)
  if (!faceOnly) {
    int cmdStart = body.indexOf("\"command\":\"");
    if (cmdStart == -1) {
      cmdStart = body.indexOf("\"command\": \"");
    }
    
    if (cmdStart == -1) {
      Serial.println("Error: command field not found");
      server.send(400, "application/json", "{\"error\":\"Missing command field\"}");
      return;
    }
    
    cmdStart = body.indexOf("\"", cmdStart + 10) + 1;
    int cmdEnd = body.indexOf("\"", cmdStart);
    
    if (cmdEnd <= cmdStart) {
      Serial.println("Error: invalid command format");
      server.send(400, "application/json", "{\"error\":\"Invalid command format\"}");
      return;
    }
    
    command = body.substring(cmdStart, cmdEnd);
    Serial.print("Parsed command: ");
    Serial.println(command);
  }
  
  if (observerHold.active() && command!="stand" && command!="stop") {
    server.send(409,"application/json","{\"error\":\"Recovery hold: only stand or stop allowed\"}");return;
  }
  // Set face if provided
  if (face.length() > 0) {
    setFace(face);
  }
  
  // If face-only, just acknowledge
  if (faceOnly) {
    recordInput();
    server.send(200, "application/json", "{\"status\":\"ok\",\"message\":\"Face updated\"}");
    return;
  }
  
  // Execute command
  if (command == "stop") {
    observerHalt("MANUAL_STOP");
    recordInput();
    server.send(200, "application/json", "{\"status\":\"ok\",\"message\":\"Command stopped\"}");
  } else {
    queueMotion(command);
    recordInput();
    exitIdle();
    server.send(200, "application/json", "{\"status\":\"ok\",\"message\":\"Command executed\"}");
  }
}

// Escape a string for embedding in a JSON string literal. Handles backslash,
// double-quote, and control characters (SSIDs are arbitrary octets — a nearby
// network with a newline in its name must not break the whole response).
String jsonEscape(const String& s) {
  String out;
  out.reserve(s.length() + 8);
  for (unsigned int i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if ((uint8_t)c < 0x20) {
      char buf[8];
      snprintf(buf, sizeof(buf), "\\u%04x", (uint8_t)c);
      out += buf;
    } else out += c;
  }
  return out;
}

// Start (or restart, after MDNS.end()) the mDNS responder. Tracks the result
// in mdnsOk so the API can avoid advertising a .local name that won't resolve.
bool startMdns() {
  mdnsOk = MDNS.begin(deviceHostname.c_str());
  if (mdnsOk) {
    MDNS.addService("http", "tcp", 80);
    Serial.println("mDNS responder started: http://" + deviceHostname + ".local");
  } else {
    Serial.println("Error setting up mDNS responder!");
  }
  return mdnsOk;
}

// Post-join side effects shared by the boot path and the web provisioning
// path: re-announce mDNS on the new station interface and rebuild the OLED
// scroll text for the joined network.
void announceNetwork(const String& ssid) {
  MDNS.end();
  startMdns();
  wifiInfoText = "AP: " + String(AP_SSID) + " (" + WiFi.softAPIP().toString() +
                 ")  |  Network: " + ssid + " (" + networkIP.toString() + ") or " +
                 deviceHostname + ".local  |  ";
}

// OLED scroll text for AP-only operation (no station connection).
void setApOnlyInfoText() {
  wifiInfoText = "Connect to WiFi: " + String(AP_SSID) + "  |  Open WiFi (no password)" +
                 "  |  IP: " + WiFi.softAPIP().toString() + "  |  Captive Portal will auto-open!  |  ";
}

// Force the WiFi info scroll back on, even if the user has already driven the
// robot (recordInput() normally suppresses it permanently). Used after web
// provisioning so the new address is actually visible on the OLED.
void showWifiInfoNow() {
  firstInputReceived = false;
  lastInputTime = millis() - 30000;  // make the idle check pass immediately
  showingWifiInfo = false;           // let updateWifiInfoScroll re-init scroll state
}

// Blocking connect for the BOOT path only (the web server isn't running yet,
// so waiting here is harmless). Keeps the SoftAP alive via WIFI_AP_STA.
// Fast-fails on terminal states (wrong password / SSID not found) and stops
// background retries on failure. The web path uses updateWifiSetup() instead.
bool connectToWifi(const String& ssid, const String& pass, uint32_t timeoutMs) {
  if (ssid.length() == 0) return false;

  Serial.println("Connecting to WiFi network: " + ssid);
  WiFi.mode(WIFI_AP_STA);                 // keep AP up alongside station
  WiFi.setHostname(deviceHostname.c_str());
  WiFi.begin(ssid.c_str(), pass.c_str());

  unsigned long start = millis();
  while ((millis() - start) < timeoutMs) {
    wl_status_t st = WiFi.status();
    if (st == WL_CONNECTED) break;
    // Terminal states — waiting longer won't help.
    if ((millis() - start) > 1000 && (st == WL_CONNECT_FAILED || st == WL_NO_SSID_AVAIL)) break;
    delay(250);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi connect failed.");
    WiFi.disconnect();  // stop the driver retrying bad credentials in the background
    return false;
  }

  networkConnected = true;
  networkIP = WiFi.localIP();
  Serial.print("Connected! IP: ");
  Serial.println(networkIP);
  return true;
}

// Finish a web-initiated connect attempt (success or failure).
void finishWifiSetup(const String& err) {
  wifiSetupError = err;
  wifiSetupPass = "";  // don't keep the password in RAM longer than needed
  wifiSetupState = WIFI_SETUP_IDLE;
}

// Drives the non-blocking web connect from loop(). Also acts as a watchdog
// that keeps the cached networkConnected/networkIP honest if the router
// drops (or restores) the station link later.
void updateWifiSetup() {
  if (wifiSetupState == WIFI_SETUP_IDLE) {
    static unsigned long lastCheckMs = 0;
    if (millis() - lastCheckMs >= 5000) {
      lastCheckMs = millis();
      bool live = (WiFi.status() == WL_CONNECTED);
      if (live != networkConnected) {
        networkConnected = live;
        if (live) {
          networkIP = WiFi.localIP();
          announceNetwork(WiFi.SSID());
        } else {
          Serial.println("Station link lost.");
        }
      }
    }
    return;
  }

  if (wifiSetupState == WIFI_SETUP_QUEUED) {
    // Wait for the HTTP response to reach the client: joining a router on
    // another channel drags the SoftAP with it and deauths AP clients.
    if (millis() - wifiSetupQueuedMs < WIFI_SETUP_START_DELAY_MS) return;
    Serial.println("Connecting to WiFi network: " + wifiSetupSsid);
    WiFi.mode(WIFI_AP_STA);
    WiFi.setHostname(deviceHostname.c_str());
    WiFi.begin(wifiSetupSsid.c_str(), wifiSetupPass.c_str());
    wifiSetupStartMs = millis();
    wifiSetupState = WIFI_SETUP_CONNECTING;
    return;
  }

  // WIFI_SETUP_CONNECTING
  wl_status_t st = WiFi.status();
  if (st == WL_CONNECTED) {
    networkConnected = true;
    networkIP = WiFi.localIP();
    Serial.println("Connected! IP: " + networkIP.toString());
    announceNetwork(wifiSetupSsid);
    showWifiInfoNow();
    finishWifiSetup("");
    return;
  }
  // Grace period before trusting terminal states: right after WiFi.begin()
  // the status can still reflect the previous attempt.
  bool terminal = (millis() - wifiSetupStartMs > 1000) &&
                  (st == WL_CONNECT_FAILED || st == WL_NO_SSID_AVAIL);
  if (terminal || (millis() - wifiSetupStartMs) >= WIFI_CONNECT_TIMEOUT_MS) {
    String err = (st == WL_NO_SSID_AVAIL)  ? "Network not found"
               : (st == WL_CONNECT_FAILED) ? "Wrong password or connection rejected"
                                           : "Connection timed out";
    Serial.println("WiFi connect failed: " + err);
    WiFi.disconnect();        // cancel the attempt; stop background retries
    networkConnected = false; // WiFi.begin() already tore down any previous link
    setApOnlyInfoText();      // OLED must not keep advertising a dead network IP
    finishWifiSetup(err);
  }
}

// GET /api/wifi/scan -> {"scanning":true} while the async scan runs, then a
// JSON array of nearby networks (raw; the UI dedups/sorts). Async keeps the
// captive portal responsive — the blocking scan stalls loop() for 2-4s.
void handleWifiScan() {
  if (observerMotionActive()) { server.send(409,"text/plain","Stop before changing Wi-Fi");return; }
  int n = WiFi.scanComplete();
  if (n == WIFI_SCAN_RUNNING) {
    server.send(200, "application/json", "{\"scanning\":true}");
    return;
  }
  if (n < 0) {  // no scan results yet -> start one (unless a connect is mid-flight)
    if (wifiSetupState != WIFI_SETUP_IDLE) {
      server.send(200, "application/json", "{\"scanning\":true}");
      return;
    }
    if (WiFi.getMode() == WIFI_AP) {
      WiFi.mode(WIFI_AP_STA);   // station iface must be up to scan
      wifiRestoreApOnly = true; // drop it again once the scan is done
    }
    WiFi.scanNetworks(true /*async*/);
    server.send(200, "application/json", "{\"scanning\":true}");
    return;
  }

  String json = "[";
  json.reserve(n * 64 + 2);
  for (int i = 0; i < n; i++) {
    if (i > 0) json += ",";
    json += "{\"ssid\":\"" + jsonEscape(WiFi.SSID(i)) + "\",";
    json += "\"rssi\":" + String(WiFi.RSSI(i)) + ",";
    json += "\"secure\":" + String(WiFi.encryptionType(i) == WIFI_AUTH_OPEN ? "false" : "true") + "}";
  }
  json += "]";
  WiFi.scanDelete();
  // Restore the deliberate AP-only fallback if the scan was the only reason
  // the station interface came up.
  if (wifiRestoreApOnly && wifiSetupState == WIFI_SETUP_IDLE && WiFi.status() != WL_CONNECTED) {
    WiFi.mode(WIFI_AP);
  }
  wifiRestoreApOnly = false;
  server.send(200, "application/json", json);
}

// POST /api/wifi/connect (form: ssid, password) -> {"success":true,"pending":true}.
// The attempt itself runs from loop() (updateWifiSetup) so this handler never
// blocks; the UI polls /api/wifi/status for the outcome.
void handleWifiConnect() {
  if (observerMotionActive()) { server.send(409,"text/plain","Stop before changing Wi-Fi");return; }
  if (server.method() != HTTP_POST) {
    server.send(405, "application/json", "{\"success\":false,\"error\":\"Method not allowed\"}");
    return;
  }
  String ssid = server.arg("ssid");
  if (ssid.length() == 0) {
    server.send(400, "application/json", "{\"success\":false,\"error\":\"SSID required\"}");
    return;
  }
  if (wifiSetupState != WIFI_SETUP_IDLE) {
    server.send(409, "application/json", "{\"success\":false,\"error\":\"Connection attempt already in progress\"}");
    return;
  }

  wifiSetupSsid = ssid;
  wifiSetupPass = server.arg("password");
  wifiSetupError = "";
  wifiSetupQueuedMs = millis();
  wifiSetupState = WIFI_SETUP_QUEUED;
  wifiRestoreApOnly = false;  // an explicit connect supersedes scan cleanup
  server.send(200, "application/json", "{\"success\":true,\"pending\":true}");
}

// GET /api/wifi/status -> station state for the Settings panel, including
// in-progress attempts and the last error so the UI can poll for the result.
void handleWifiStatus() {
  bool connected = (WiFi.status() == WL_CONNECTED);
  String json = "{\"connected\":" + String(connected ? "true" : "false");
  json += ",\"connecting\":" + String(wifiSetupState != WIFI_SETUP_IDLE ? "true" : "false");
  if (wifiSetupError.length() > 0) {
    json += ",\"lastError\":\"" + jsonEscape(wifiSetupError) + "\"";
  }
  if (connected) {
    json += ",\"ssid\":\"" + jsonEscape(WiFi.SSID()) + "\"";
    json += ",\"ip\":\"" + WiFi.localIP().toString() + "\"";
    json += ",\"host\":\"" + deviceHostname + ".local\"";
    json += ",\"mdns\":" + String(mdnsOk ? "true" : "false");
    json += ",\"rssi\":" + String(WiFi.RSSI());
  }
  json += "}";
  server.send(200, "application/json", json);
}

// Unmatched routes: JSON 404 for API paths (a typo'd /api/* URL must not get
// 200 + portal HTML), captive-portal redirect for everything else.
void handleNotFound() {
  if (server.uri().startsWith("/api/")) {
    server.send(404, "application/json", "{\"error\":\"Not found\"}");
    return;
  }
  handleRoot();
}

void setup() {
  Serial.begin(115200);
#if ARDUINO_USB_MODE && ARDUINO_USB_CDC_ON_BOOT
  // Native HW CDC default can block for 100 ms. Keep a positive, short limit.
  Serial.setTxTimeoutMs(10);
#endif
  initializeApName();
  deviceHostname = "sesame-" + String(AP_SSID).substring(7); deviceHostname.toLowerCase();
  // 재시작 원인 (BROWNOUT이면 전원 부족, PANIC/WDT면 펌웨어 문제)
  const char* resetNames[] = {"UNKNOWN", "POWERON", "EXT", "SW", "PANIC", "INT_WDT", "TASK_WDT", "WDT", "DEEPSLEEP", "BROWNOUT", "SDIO"};
  esp_reset_reason_t rr = esp_reset_reason();
  resetCode = int(rr); bootId = esp_random(); otaNewNonce();
  hsResetReason = rr < (int)(sizeof(resetNames) / sizeof(resetNames[0])) ? resetNames[rr] : "OTHER";
  Serial.printf("KKWAK FW=%s ID=%s\n", KKWAK_FW_VERSION, robotId().c_str());
  Serial.printf("RESET REASON=%s\n", hsResetReason.c_str());
  Serial.printf("SERVO MODE=%d center_us=%d\n", servoProfile->mode, servoProfile->centerUs);
  randomSeed(micros());
  
  // I2C Init for ESP32
  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(100000);
  Wire.setTimeOut(20);
  digitalWrite(8, LOW); pinMode(8, OUTPUT);
  bool ready=beginServos();
  // Probe the fast bus only with PWM disabled; fall back if mode read fails.
  if (ready) {
    pcaSetBus(400000);
    for(int i=0;i<8;++i) if(pcaRead(0xFE)!=PCA_PRESCALE || (pcaRead(0)&0x30)!=0x20) { pcaSetBus(100000); break; }
  }
  Serial.println(ready ? "PCA READY; outputs OFF" : "PCA ERROR; motion disabled");

  // OLED Init
  Wire.beginTransmission(OLED_I2C_ADDR);
  oledReady = Wire.endTransmission()==0 && display.begin(SSD1306_SWITCHCAPVCC, OLED_I2C_ADDR, true, false);
  if (!oledReady) Serial.println(F("OLED unavailable; continuing headless."));
  if (oledReady) {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0,0);
  display.println(F("Setting up WiFi..."));
  display.display();
  }
  Wire.setClock(pcaBusHz);

  // --- WIFI CONFIGURATION ---
  // Don't write credentials to NVS flash: runtime WiFi setup is session-only
  // (see firmware/README.md), and passwords shouldn't persist silently.
  WiFi.persistent(false);

  // 저장된 걸음 튜닝/속도 설정
  gaitLoad();
  gaitPrint();

  // 핫스팟 자동 접속 설정을 NVS에서 읽음 (켜져 있으면 AP+STA로 두고 loop()에서 non-blocking 접속)
  hsBegin();

  // Try to connect to network first if configured
  if (ENABLE_NETWORK_MODE && String(NETWORK_SSID).length() > 0) {
    if (!connectToWifi(NETWORK_SSID, NETWORK_PASS)) {
      Serial.println("Failed to connect to network. Running in AP-only mode.");
      WiFi.mode(hs.enabled ? WIFI_AP_STA : WIFI_AP); // Fall back (hotspot auto-join keeps STA up)
    }
  } else {
    WiFi.mode(hs.enabled ? WIFI_AP_STA : WIFI_AP);
    Serial.println(hs.enabled ? "Hotspot auto-join enabled. AP stays up." : "Network mode disabled. Running in AP-only mode.");
  }
  
  // --- ACCESS POINT CONFIGURATION ---
  WiFi.setSleep(false); // local real-time control: avoid station modem sleep
  WiFi.softAP(AP_SSID); // Open AP: no password
  hsConfigureRadio();   // 송신 출력(C3 SuperMini 대응)과 재접속 정책
  Serial.printf("AP SSID: %s (open, no password)\n", AP_SSID);
  IPAddress myIP = WiFi.softAPIP();
  
  Serial.print("AP Created. IP: ");
  Serial.println(myIP);

  // Build WiFi info text for scrolling + start mDNS responder
  if (networkConnected) {
    announceNetwork(NETWORK_SSID);
  } else {
    setApOnlyInfoText();
    startMdns();
  }

  // Initialize input tracking
  lastInputTime = millis();
  firstInputReceived = false;
  showingWifiInfo = false;

  // Start DNS Server for Captive Portal
  // This redirects ALL domain requests to the ESP32's IP
  dnsServer.start(DNS_PORT, "*", myIP);

  // Web Server Routes
  server.enableCORS(true);  // 다른 출처의 웹 대시보드도 응답을 읽을 수 있게
  server.on("/", handleRoot);
  server.on("/cmd", handleCommandWeb);
  server.on("/getSettings", handleGetSettings);
  server.on("/setSettings", handleSetSettings);
  
  // API endpoints for network communication
  server.on("/api/status", handleGetStatus);
  server.on("/api/command", handleApiCommand);

  // WiFi provisioning endpoints (runtime network setup from the web UI)
  server.on("/api/wifi/scan", handleWifiScan);
  server.on("/api/wifi/connect", handleWifiConnect);
  server.on("/api/wifi/status", handleWifiStatus);
  server.on("/api/hotspot", [](){ if (observerMotionActive() && server.method()==HTTP_POST) { server.send(409,"text/plain","Stop before changing Wi-Fi");return; } handleHotspot(); });  // 핫스팟 자동 접속 설정 (GET 상태 / POST 저장)
  server.on("/api/ota", HTTP_POST, handleOtaDone, handleOtaUpload);  // WiFi 펌웨어 업데이트
  const char* otaHeaders[] = {"X-Robot-Id","X-Image-SHA256","X-Image-Size","X-OTA-Auth"};
  server.collectHeaders(otaHeaders, 4);

  // Catch-all route for captive portal
  // This ensures any URL redirects to the controller page
  // (except /api/* paths, which get a JSON 404 — see handleNotFound)
  server.onNotFound(handleNotFound);
  
  server.begin();
  startObserverWifi();

  // PCA initialized before OLED/network; boot never moves servos.
  // Show rest face on startup without moving motors
  setFace("rest");
  
  Serial.println(F("HTTP server & Captive Portal started."));
}

void showMotionFace(const char* faceName) {
  activeMotionFace = faceName;
  setFace(faceName);
}

void loop() {
  checkObserverWatchdog();
  // Service USB first; still process authenticated network ESTOP every loop.
  processSerial();
  checkObserverWatchdog();
  readObserverWifi();
  if (observerGuard.active()) {
    // Keep direct control independent of blocking HTTP or OLED operations.
    processSerial();
    // Let the station recover so signed HALT and ESTOP are reachable again.
    // Reconnecting never changes the last servo target or control token.
    if (observerNetworkOwned && hs.enabled &&
        (WiFi.status() != WL_CONNECTED || hsState == HS_CONNECTING)) updateHotspot();
    delay(1);
    return;
  }
  if (observerHold.active()) {
    processSerial(); checkObserverWatchdog(); delay(1); return;
  }
  // Process DNS requests for captive portal
  dnsServer.processNextRequest();
  
  server.handleClient();
  checkObserverWatchdog();
  if (observerHold.active()) { // avoid radio reconfiguration and display work while holding
    processSerial(); checkObserverWatchdog(); delay(1); return;
  }
  if (!motionRunning && currentCommand.length()==0 && !otaActive) {
    updateWifiSetup(); updateHotspot();
    static uint32_t lastUdpCheck=0;
    if (!observerUdpReady && uint32_t(millis()-lastUdpCheck)>=1000) { lastUdpCheck=millis(); startObserverWifi(); }
  }
  updateAnimatedFace();
  updateIdleBlink();
  updateWifiInfoScroll();
  checkGoWatch();

  if (currentCommand != "" && pcaReady) {
    motionStopped = false;
    motionRunning = true;
    String cmd = currentCommand;
    if (cmd == "forward") {
      showMotionFace("walk");
      runWalkPose();
    }
    else if (cmd == "backward") {
      showMotionFace("walk");
      runWalkBackward();
    }
    else if (cmd == "left") {
      showMotionFace("walk");
      runTurnLeft();
    }
    else if (cmd == "right") {
      showMotionFace("walk");
      runTurnRight();
    }
    else if (cmd == "rest") {
      showMotionFace("rest");
      runRestPose(); if (currentCommand == "rest") currentCommand = "";
    }
    else if (cmd == "stand") {
      showMotionFace("stand");
      runStandPose(1); if (currentCommand == "stand") currentCommand = "";
    }
    else if (cmd == "wave") {
      showMotionFace("wave");
      runWavePose();
    }
    else if (cmd == "dance") {
      showMotionFace("dance");
      runDancePose();
    }
    else if (cmd == "swim") {
      showMotionFace("swim");
      runSwimPose();
    }
    else if (cmd == "point") {
      showMotionFace("point");
      runPointPose();
    }
    else if (cmd == "pushup") {
      showMotionFace("pushup");
      runPushupPose();
    }
    else if (cmd == "bow") {
      showMotionFace("bow");
      runBowPose();
    }
    else if (cmd == "cute") {
      showMotionFace("cute");
      runCutePose();
    }
    else if (cmd == "freaky") {
      showMotionFace("freaky");
      runFreakyPose();
    }
    else if (cmd == "worm") {
      showMotionFace("worm");
      runWormPose();
    }
    else if (cmd == "shake") {
      showMotionFace("shake");
      runShakePose();
    }
    else if (cmd == "shrug") {
      showMotionFace("shrug");
      runShrugPose();
    }
    else if (cmd == "dead") {
      showMotionFace("dead");
      runDeadPose();
    }
    else if (cmd == "crab") {
      showMotionFace("crab");
      runCrabPose();
    }
    const bool hadMotionFace = activeMotionFace != nullptr;
    activeMotionFace = nullptr;
    motionRunning = false;
    if (hadMotionFace && currentCommand.length() == 0 && !otaActive &&
        !observerGuard.active() && !observerHold.active()) {
      setFace("rest");
    }
  }
  
  processSerial();
}

bool prepareManualServo(int angle) {
  if (angle < 0 || angle > 180) {
    Serial.println("ERROR: logical angle must be 0..180"); return false;
  }
  if (motionRunning) {
    Serial.println("ERROR: motion running; send stop first"); return false;
  }
  if (!pcaReady) {
    Serial.println("PCA recovering; previous outputs will be disabled");
    stopMotion();
    Wire.end(); Wire.begin(I2C_SDA, I2C_SCL); pcaSetBus(100000); Wire.setTimeOut(20);
    if (!beginServos()) {
      Serial.println("ERROR: PCA initialization failed; command not applied"); return false;
    }
  }
  currentCommand = "";
  exitIdle();
  motionStopped = false;
  return true;
}

void processSerial() {
  static bool servicing = false;
  if (servicing) return;
  servicing = true;
  for (int bytes = 0; bytes < 128 && Serial.available(); ++bytes) {
    static char command_buffer[224];
    static bool overflow = false;
    static uint16_t buffer_pos = 0;
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (overflow) { buffer_pos = 0; overflow = false; }
      if (buffer_pos > 0) {
        command_buffer[buffer_pos] = '\0';
        int motorNum, angle;
        recordInput();
        if (strcmp(command_buffer, "stop") == 0) { observerHalt("MANUAL_STOP"); }
        else if (otaActive) { Serial.println("ERR OTA BUSY"); }
        else if (handleObserverSerial(command_buffer)) { }
        else if (observerMotionActive()) { Serial.println("OBS1 ERR BUSY"); }
        else if (handleHotspotSerial(command_buffer)) { }
        else if (handleGaitSerial(command_buffer)) { }
        else if (strcmp(command_buffer, "scan") == 0) {
          for (uint8_t addr=1; addr<127; ++addr) {
            Wire.beginTransmission(addr);
            if (Wire.endTransmission() == 0) Serial.printf("I2C 0x%02X\n", addr);
          }
          Serial.println("SCAN END");
        }
        else if (strcmp(command_buffer, "reinit") == 0) {
          stopMotion();
          Wire.end(); Wire.begin(I2C_SDA, I2C_SCL); pcaSetBus(100000); Wire.setTimeOut(20);
          Serial.println(beginServos() ? "PCA READY; outputs OFF" : "PCA ERROR; check wiring/power");
        }
        else if (strcmp(command_buffer, "servo-mode") == 0) {
          Serial.printf("SERVO MODE=%d center_us=%d boot_mode=%d\n", servoProfile->mode, servoProfile->centerUs, SESAME_SERVO_MODE);
        }
        else if (strncmp(command_buffer, "servo-mode ", 11) == 0) {
          const char* value = command_buffer + 11;
          if (strcmp(value, "180") != 0 && strcmp(value, "270") != 0) {
            Serial.println("ERROR: use servo-mode 180 or servo-mode 270");
          } else if (motionRunning) {
            Serial.println("ERROR: motion running; send stop first");
          } else {
            currentCommand = ""; exitIdle();
            if (!disableServos()) {
              Serial.println("ERROR: cannot disable outputs; mode unchanged");
            } else {
              servoProfile = strcmp(value, "180") == 0 ? &SERVO_180 : &SERVO_270;
              for (int i=0; i<8; ++i) { trimUs[i]=0; servoSubtrim[i]=0; reversed[i]=false; lastServoUs[i]=0; }
              Serial.printf("OK SERVO MODE=%d center_us=%d outputs OFF; calibration reset; not saved across reboot\n", servoProfile->mode, servoProfile->centerUs);
            }
          }
        }
        else if (strcmp(command_buffer, "mapping") == 0) {
          Serial.printf("SERVO MODE=%d\n", servoProfile->mode);
          for (int ch=0; ch<8; ++ch) {
            Serial.printf("MAP CH%d %s", ch, ServoNames[ch].c_str());
            for (int a=0; a<=180; a+=45) Serial.printf(" %d:%d", a, logicalAngleToUs(ch,a));
            Serial.println();
          }
        }
        else if (strcmp(command_buffer, "version") == 0) {
          Serial.printf("FW=%s ID=%s\n", KKWAK_FW_VERSION, robotId().c_str());
          Serial.printf("BOOT=%lu UPTIME_MS=%lu RESET=%s WIFI_DISCONNECTS=%lu WIFI_REASON=%d WATCHDOG=%lu HALT=%s I2C_HZ=%lu\n",(unsigned long)bootId,(unsigned long)millis(),hsResetReason.c_str(),(unsigned long)hsDisconnectCount,(int)hsRecordedReason,(unsigned long)observerWatchdogTrips,observerLastHalt,(unsigned long)pcaBusHz);
          hsPrint();
        }
        else if (strcmp(command_buffer, "status") == 0) {
          Serial.printf("FW=%s ID=%s\n", KKWAK_FW_VERSION, robotId().c_str());
          Serial.printf("BOOT=%lu UPTIME_MS=%lu RESET=%s WIFI_DISCONNECTS=%lu WIFI_REASON=%d WATCHDOG=%lu HALT=%s I2C_HZ=%lu\n",(unsigned long)bootId,(unsigned long)millis(),hsResetReason.c_str(),(unsigned long)hsDisconnectCount,(int)hsRecordedReason,(unsigned long)observerWatchdogTrips,observerLastHalt,(unsigned long)pcaBusHz);
          hsPrint();
          Serial.printf("AP_SSID=%s auth=open\n", AP_SSID);
          Serial.printf("SERVO MODE=%d center_us=%d boot_mode=%d\n", servoProfile->mode, servoProfile->centerUs, SESAME_SERVO_MODE);
          Serial.printf("PCA MODE1=%d PRE_SCALE=%d\n", pcaRead(0), pcaRead(0xFE));
          Serial.printf("PCA=%d stopped=%d running=%d OLED=0x%02X AP=%s\n", pcaReady, motionStopped, motionRunning, OLED_I2C_ADDR, WiFi.softAPIP().toString().c_str());
          for (int i=0; i<8; ++i) {
            int reg = pcaRead(9+4*i);
            Serial.printf("CH%d %s last_us=%d off=%d\n", i, ServoNames[i].c_str(), lastServoUs[i], reg < 0 ? -1 : ((reg & 16) != 0));
          }
        }
        else if (strcmp(command_buffer, "help") == 0) {
          Serial.println("stop | status | run stand | run rest | run walk | rn wb/tl/tr/wv/dn/sw/pt/pu/bw/ct/fk/wm/sk/sg/dd/cb");
          Serial.println("face <name> | <physical channel 0..7> <logical angle 0..180> | all <angle> | subtrim [channel offset]");
          Serial.println("assemble (all joints at untrimmed center, hold) | servo-mode [180|270] | mapping | scan | reinit");
          Serial.println("hs | hs pref <ssid|none> | hs pw <password> | hs on | hs off | hs retry | hs reset  (hotspot auto-join)");
          Serial.println("gait | gait <stride%> <lift%> [turn%] | gait reset  (short-step walking)");
        }
        else if(strcmp(command_buffer, "run walk") == 0 || strcmp(command_buffer, "rn wf") == 0) { queueMotion("forward"); }
        else if(strcmp(command_buffer, "rn wb") == 0) { queueMotion("backward"); }
        else if(strcmp(command_buffer, "rn tl") == 0) { queueMotion("left"); }
        else if(strcmp(command_buffer, "rn tr") == 0) { queueMotion("right"); }
        else if(strcmp(command_buffer, "run rest") == 0 || strcmp(command_buffer, "rn rs") == 0) queueMotion("rest");
        else if(strcmp(command_buffer, "run stand") == 0 || strcmp(command_buffer, "rn st") == 0) queueMotion("stand");
        else if(strcmp(command_buffer, "rn wv") == 0) { queueMotion("wave"); }
        else if(strcmp(command_buffer, "rn dn") == 0) { queueMotion("dance"); }
        else if(strcmp(command_buffer, "rn sw") == 0) { queueMotion("swim"); }
        else if(strcmp(command_buffer, "rn pt") == 0) { queueMotion("point"); }
        else if(strcmp(command_buffer, "rn pu") == 0) { queueMotion("pushup"); }
        else if(strcmp(command_buffer, "rn bw") == 0) { queueMotion("bow"); }
        else if(strcmp(command_buffer, "rn ct") == 0) { queueMotion("cute"); }
        else if(strcmp(command_buffer, "rn fk") == 0) { queueMotion("freaky"); }
        else if(strcmp(command_buffer, "rn wm") == 0) { queueMotion("worm"); }
        else if(strcmp(command_buffer, "rn sk") == 0) { queueMotion("shake"); }
        else if(strcmp(command_buffer, "rn sg") == 0) { queueMotion("shrug"); }
        else if(strcmp(command_buffer, "rn dd") == 0) { queueMotion("dead"); }
        else if(strcmp(command_buffer, "rn cb") == 0) { queueMotion("crab"); }
        else if (strncmp(command_buffer, "face ", 5) == 0 || strncmp(command_buffer, "fc ", 3) == 0) {
          const char* faceName = (command_buffer[1] == 'c') ? command_buffer + 3 : command_buffer + 5;
          if (strlen(faceName) > 0) {
            currentCommand = "";
            activeMotionFace = nullptr;
            setFace(String(faceName));
            Serial.print("Face set to ");
            Serial.println(faceName);
          } else {
            Serial.println("Usage: face <name>");
          }
        }
        else if (strcmp(command_buffer, "subtrim") == 0 || strcmp(command_buffer, "st") == 0) {
          Serial.println("Subtrim values:");
          for (int i = 0; i < 8; i++) {
            Serial.print("Motor "); Serial.print(i); Serial.print(": ");
            if (servoSubtrim[i] >= 0) Serial.print("+");
            Serial.println(servoSubtrim[i]);
          }
        }
        else if (strcmp(command_buffer, "subtrim save") == 0 || strcmp(command_buffer, "st save") == 0) {
          Serial.println("Copy and paste this into your code:");
          Serial.print("int8_t servoSubtrim[8] = {");
          for (int i = 0; i < 8; i++) {
            Serial.print(servoSubtrim[i]);
            if (i < 7) Serial.print(", ");
          }
          Serial.println("};");
        }
        else if (strncmp(command_buffer, "subtrim reset", 13) == 0 || strncmp(command_buffer, "st reset", 8) == 0) {
          for (int i = 0; i < 8; i++) servoSubtrim[i] = 0;
          Serial.println("All subtrim values reset to 0");
        }
        else if (strncmp(command_buffer, "subtrim ", 8) == 0 || strncmp(command_buffer, "st ", 3) == 0) {
          const char* params = (command_buffer[1] == 't') ? command_buffer + 3 : command_buffer + 8;
          int trimMotor, trimValue;
          if (sscanf(params, "%d %d", &trimMotor, &trimValue) == 2) {
            if (trimMotor >= 0 && trimMotor < 8) {
              if (trimValue >= -90 && trimValue <= 90) {
                servoSubtrim[trimMotor] = trimValue;
                Serial.print("Motor "); Serial.print(trimMotor); Serial.print(" subtrim set to ");
                if (trimValue >= 0) Serial.print("+");
                Serial.println(trimValue);
              } else {
                Serial.println("Subtrim value must be between -90 and +90");
              }
            } else {
              Serial.println("Invalid motor number (0-7)");
            }
          }
        }
        else if (strcmp(command_buffer, "assemble") == 0) {
          if (prepareManualServo(90)) {
            // Assembly references the untrimmed center. Keep saved calibration intact.
            bool ok = true;
            for (int i = 0; i < 8; ++i) {
              if (!writeServoPulse(i, servoProfile->centerUs)) { ok = false; break; }
              delay(20);
            }
            if (ok) Serial.printf("OK ASSEMBLE mode=%d channels=0..7 pulse_us=%d HOLD; stop to release\n",
                                  servoProfile->mode, servoProfile->centerUs);
            else Serial.println("ERROR: assembly pose incomplete; check PCA status");
          }
        }
        else if (strncmp(command_buffer, "all ", 4) == 0) {
             if (sscanf(command_buffer + 4, "%d", &angle) == 1) {
                 if (prepareManualServo(angle)) {
                   for (int i = 0; i < 8 && pcaReady && !motionStopped; i++) setServoAngle(i, angle);
                   if (pcaReady && !motionStopped) { Serial.print("OK all servos set to "); Serial.println(angle); }
                   else Serial.println("ERROR: all-servo command incomplete");
                 }
             }
        }
        else if (sscanf(command_buffer, "%d %d", &motorNum, &angle) == 2) {
             if (motorNum >= 0 && motorNum < 8) {
                 if (prepareManualServo(angle)) {
                   setServoAngle(motorNum, angle);
                   if (pcaReady && !motionStopped)
                     Serial.printf("OK CH%d angle=%d pulse_us=%d\n", motorNum, angle, lastServoUs[motorNum]);
                   else Serial.println("ERROR: servo command failed or interrupted");
                 }
             } else {
                 Serial.println("Invalid motor number (0-7)");
             }
        }
        buffer_pos = 0;
      }
    } else if (buffer_pos < sizeof(command_buffer) - 1) {
      command_buffer[buffer_pos++] = c;
    } else { overflow = true; }
  }
  servicing = false;
}

// Function to update the robot's face
void updateFaceBitmap(const unsigned char* bitmap) {
  if(!oledReady) return;
  display.clearDisplay();
  display.drawBitmap(0, 0, bitmap, 128, 64, SSD1306_WHITE);
  display.display();
}

uint8_t countFrames(const unsigned char* const* frames, uint8_t maxFrames) {
  if (frames == nullptr || frames[0] == nullptr) return 0;
  uint8_t count = 0;
  for (uint8_t i = 0; i < maxFrames; i++) {
    if (frames[i] == nullptr) break;
    count++;
  }
  return count;
}

void setFace(const String& faceName) {
  if (activeMotionFace != nullptr && !faceName.equalsIgnoreCase(activeMotionFace)) return;
  if (faceName == currentFaceName && currentFaceFrames != nullptr) return;

  currentFaceName = faceName;
  currentFaceFrameIndex = 0;
  lastFaceFrameMs = 0;
  faceFrameDirection = 1;
  faceAnimFinished = false;
  currentFaceFps = getFaceFpsForName(faceName);

  currentFaceFrames = face_defualt_frames;
  currentFaceFrameCount = countFrames(face_defualt_frames, MAX_FACE_FRAMES);

  for (size_t i = 0; i < (sizeof(faceEntries) / sizeof(faceEntries[0])); i++) {
    if (faceName.equalsIgnoreCase(faceEntries[i].name)) {
      currentFaceFrames = faceEntries[i].frames;
      currentFaceFrameCount = countFrames(faceEntries[i].frames, faceEntries[i].maxFrames);
      break;
    }
  }

  if (currentFaceFrameCount == 0) {
    currentFaceFrames = face_defualt_frames;
    currentFaceFrameCount = countFrames(face_defualt_frames, MAX_FACE_FRAMES);
    currentFaceName = "default";
    currentFaceFps = getFaceFpsForName(currentFaceName);
  }

  if (currentFaceFrameCount > 0 && currentFaceFrames[0] != nullptr) {
    updateFaceBitmap(currentFaceFrames[0]);
  }
}

void setFaceMode(FaceAnimMode mode) {
  currentFaceMode = mode;
  faceFrameDirection = 1;
  faceAnimFinished = false;
}

void setFaceWithMode(const String& faceName, FaceAnimMode mode) {
  setFaceMode(mode);
  setFace(faceName);
}

int getFaceFpsForName(const String& faceName) {
  for (size_t i = 0; i < (sizeof(faceFpsEntries) / sizeof(faceFpsEntries[0])); i++) {
    if (faceName.equalsIgnoreCase(faceFpsEntries[i].name)) {
      return faceFpsEntries[i].fps;
    }
  }
  return faceFps;
}

void updateAnimatedFace() {
  if (currentFaceFrames == nullptr || currentFaceFrameCount <= 1) return;
  if (currentFaceMode == FACE_ANIM_ONCE && faceAnimFinished) return;

  unsigned long now = millis();
  int fps = max(1, (currentFaceFps > 0 ? currentFaceFps : faceFps));
  unsigned long interval = 1000UL / fps;
  if (now - lastFaceFrameMs >= interval) {
    lastFaceFrameMs = now;
    if (currentFaceMode == FACE_ANIM_LOOP) {
      currentFaceFrameIndex = (currentFaceFrameIndex + 1) % currentFaceFrameCount;
    } else if (currentFaceMode == FACE_ANIM_ONCE) {
      if (currentFaceFrameIndex + 1 >= currentFaceFrameCount) {
        currentFaceFrameIndex = currentFaceFrameCount - 1;
        faceAnimFinished = true;
      } else {
        currentFaceFrameIndex++;
      }
    } else {
      if (faceFrameDirection > 0) {
        if (currentFaceFrameIndex + 1 >= currentFaceFrameCount) {
          faceFrameDirection = -1;
          if (currentFaceFrameIndex > 0) currentFaceFrameIndex--;
        } else {
          currentFaceFrameIndex++;
        }
      } else {
        if (currentFaceFrameIndex == 0) {
          faceFrameDirection = 1;
          if (currentFaceFrameCount > 1) currentFaceFrameIndex++;
        } else {
          currentFaceFrameIndex--;
        }
      }
    }
    updateFaceBitmap(currentFaceFrames[currentFaceFrameIndex]);
  }
}

void checkGoWatch() {
  if (!goWatch || millis() - goWatchStart < goWatchTtl) return;
  goWatchTrips++;
  Serial.println("WATCHDOG: go not renewed -> stand");
  queueMotion("stand");   // 감시를 끄고, 걷던 동작을 끊고, 다음 loop 에서 서기
}

void stopMotion() {
  observerHold.clear();
  observerGuard.clear();
  observerNetworkOwned = false;
  goWatch = false;
  currentCommand = "";
  exitIdle();
  Serial.println(disableServos() ? "PWM OFF" : "PWM OFF failed: I2C unavailable; disconnect servo power if needed");
}

void queueMotion(const String& cmd) {
  goWatch = false;   // 새 동작은 감시 없이 시작한다. ttl 을 붙인 걷기만 handleCommandWeb 이 다시 켠다
  if (!pcaReady) { Serial.println("Motion rejected: PCA not ready"); return; }
  checkObserverWatchdog();
  if (observerHold.active()) {
    if (cmd!="stand") return; // only the existing explicit Stand may take over
    observerHold.clear();
  }
  motionStopped = true; // cancel outstanding sequence before next loop dispatch
  currentCommand = cmd;
  exitIdle();
}

void delayWithFace(unsigned long ms) {
  unsigned long start = millis();
  while (millis() - start < ms) {
    processSerial();
    readObserverWifi();
    if (motionStopped) return;
    updateAnimatedFace();
    server.handleClient();
    dnsServer.processNextRequest();
    delay(5);
  }
}

void scheduleNextIdleBlink(unsigned long minMs, unsigned long maxMs) {
  unsigned long now = millis();
  unsigned long interval = (unsigned long)random(minMs, maxMs);
  nextIdleBlinkMs = now + interval;
}

void enterIdle() {
  idleActive = true;
  idleBlinkActive = false;
  idleBlinkRepeatsLeft = 0;
  setFaceWithMode("idle", FACE_ANIM_BOOMERANG);
  scheduleNextIdleBlink(3000, 7000);
}

void exitIdle() {
  idleActive = false;
  idleBlinkActive = false;
}

void updateIdleBlink() {
  if (!idleActive) return;

  if (!idleBlinkActive) {
    if (millis() >= nextIdleBlinkMs) {
      idleBlinkActive = true;
      if (idleBlinkRepeatsLeft == 0 && random(0, 100) < 30) {
        idleBlinkRepeatsLeft = 1; // double blink
      }
      setFaceWithMode("idle_blink", FACE_ANIM_ONCE);
    }
    return;
  }

  if (currentFaceMode == FACE_ANIM_ONCE && faceAnimFinished) {
    idleBlinkActive = false;
    setFaceWithMode("idle", FACE_ANIM_BOOMERANG);
    if (idleBlinkRepeatsLeft > 0) {
      idleBlinkRepeatsLeft--;
      scheduleNextIdleBlink(120, 220);
    } else {
      scheduleNextIdleBlink(3000, 7000);
    }
  }
}

// ====== HELPERS ======
void setServoAngle(uint8_t channel, int angle) { 
  if (channel < 8) {
    // gaitAdjust: 걷기/회전 중에만 보폭·발 들기 비율 적용 (그 외에는 그대로)
    int adjustedAngle = constrain(gaitAdjust(channel, angle) + servoSubtrim[channel], 0, 180);
    if (!writeServoPulse(channel, logicalAngleToUs(channel, adjustedAngle))) return;
    delayWithFace(motorCurrentDelay);
  }
}

bool pressingCheck(String cmd, int ms) {
  unsigned long start = millis();
  while (millis() - start < ms) {
    processSerial();
    if (motionStopped) return false;
    server.handleClient();
    dnsServer.processNextRequest();
    updateAnimatedFace();
    checkGoWatch();   // 걷기 명령이 끊겼으면 여기서 서기로 바뀐다
    if (currentCommand != cmd) {
      if (!motionStopped) runStandPose(1);
      return false;
    }
    yield();
  }
  return true;
}

void recordInput() {
  lastInputTime = millis();
  if (!firstInputReceived) {
    firstInputReceived = true;
    showingWifiInfo = false;
  }
}

void updateWifiInfoScroll() {
  if(!oledReady) return;
  // Don't show WiFi info if first input has been received
  if (firstInputReceived) {
    if (showingWifiInfo) {
      showingWifiInfo = false;
      // Restore the current face
      if (currentFaceFrames != nullptr && currentFaceFrameCount > 0) {
        updateFaceBitmap(currentFaceFrames[currentFaceFrameIndex]);
      }
    }
    return;
  }
  
  unsigned long now = millis();
  
  // Check if 30 seconds have passed without input
  if (!showingWifiInfo && (now - lastInputTime >= 30000)) {
    showingWifiInfo = true;
    wifiScrollPos = 0;
    lastWifiScrollMs = now;
  }
  
  if (!showingWifiInfo) return;
  
  // Update scroll every 150ms
  if (now - lastWifiScrollMs >= 150) {
    lastWifiScrollMs = now;
    
    // Clear and redraw with current face in background
    display.clearDisplay();
    
    // Draw the face bitmap in the background
    if (currentFaceFrames != nullptr && currentFaceFrameCount > 0) {
      display.drawBitmap(0, 0, currentFaceFrames[currentFaceFrameIndex], 128, 64, SSD1306_WHITE);
    }
    
    // Draw black bar for text background on top row
    display.fillRect(0, 0, 128, 10, SSD1306_BLACK);
    
    // Draw scrolling text
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setTextWrap(false);
    display.setCursor(-wifiScrollPos, 1);
    display.print(wifiInfoText);
    display.setTextWrap(true);
    
    display.display();
    
    // Advance scroll position
    wifiScrollPos += 2;
    if (wifiScrollPos >= (int)(wifiInfoText.length() * 6)) {
      wifiScrollPos = 0;
    }
  }
}
