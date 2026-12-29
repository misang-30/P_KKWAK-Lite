#pragma once
// 꽥꽥이: PC 모바일 핫스팟(edufit-5001~5004) 자동 접속.
//
// - 부팅하면 주변을 스캔해서 목록에 있는 핫스팟을 찾고, 우선 핫스팟 → 신호 센 순서로 접속을 시도합니다.
// - 연결이 끊기면 다시 스캔해서 다른 핫스팟으로 붙습니다. 로봇 자체 AP(Sesame-XXXX)는 계속 켜 둡니다.
// - 설정(목록/비밀번호/우선 핫스팟/사용 여부)은 NVS(Preferences "hotspot")에 저장되어 재부팅 후에도 유지됩니다.
// - 모든 단계가 non-blocking이라 loop()의 모션/웹 처리를 막지 않습니다.
//
// 이 파일은 sesame-c3-pca9685.ino의 네트워크 전역 변수 선언 바로 뒤에서 include됩니다.
#include <Preferences.h>
#include "hotspot-config.h"

void announceNetwork(const String& ssid);
void setApOnlyInfoText();
void showWifiInfoNow();
String jsonEscape(const String& s);

struct HotspotSettings {
  bool enabled = true;
  String ssids[HOTSPOT_MAX_SSIDS];
  uint8_t count = 0;
  String pass;
  String preferred;
};
HotspotSettings hs;

enum HsState { HS_DISABLED, HS_WAIT, HS_SCANNING, HS_CONNECTING, HS_CONNECTED };
HsState hsState = HS_WAIT;
unsigned long hsNextMs = 0;      // HS_WAIT: 다음 스캔 시각
unsigned long hsStartMs = 0;     // 스캔/접속 시작 시각
String hsCandidates[HOTSPOT_MAX_SSIDS];
uint8_t hsCandCount = 0, hsCandIdx = 0;
String hsTrying = "";
String hsLastError = "";
uint16_t hsFailRounds = 0;
const uint32_t HS_CONNECT_TIMEOUT_MS = 12000;
const uint32_t HS_SCAN_TIMEOUT_MS = 15000;

// 진단: 드라이버가 알려 주는 접속 단계와 끊김 사유 (이벤트 태스크에서 기록, loop()에서 출력)
volatile uint32_t hsDisconnectCount = 0;
volatile int hsRecordedReason = 0;
volatile int hsLastReason = 0;          // 마지막 STA 끊김 사유 코드 (wifi_err_reason_t)
volatile bool hsAssociated = false;     // 이번 시도에서 AP와 연결(인증)까지는 됐는지
volatile bool hsEventPending = false;
String hsResetReason = "UNKNOWN";

// DHCP 실패 시 고정 IP 대체 (hotspot-config.h HOTSPOT_STATIC_*)
bool hsRestartPending = false;
bool hsStaticMode = false;      // 이번 시도를 고정 IP로 하는 중
bool hsStaticPreferred = false; // 이번 부팅에서 고정 IP가 성공했으면 다음부터 DHCP 대기 없이 바로 고정 IP
IPAddress hsStaticIp;

void hsComputeStaticIp() {
  uint8_t mac[6];
  esp_read_mac(mac, ESP_MAC_WIFI_STA);
  // MAC 마지막 2바이트(= 로봇 ID 4자리)로 100~249 중 하나. 마지막 1바이트만 쓰면 3EF0·2DF0 처럼 끝이 같은 로봇이 겹침.
  hsStaticIp = IPAddress(HOTSPOT_STATIC_NET, 100 + (((uint16_t)mac[4] << 8 | mac[5]) % 150));
}

void hsApplyIpMode(bool useStatic) {
  hsStaticMode = useStatic;
  if (useStatic) {
    IPAddress gw(HOTSPOT_STATIC_NET, 1), mask(255, 255, 255, 0);
    WiFi.config(hsStaticIp, gw, mask, gw);
  } else {
    WiFi.config(IPAddress((uint32_t)0), IPAddress((uint32_t)0), IPAddress((uint32_t)0));  // DHCP 사용
  }
}

void hsOnWifiEvent(arduino_event_id_t event, arduino_event_info_t info) {
  if (event == ARDUINO_EVENT_WIFI_STA_CONNECTED) { hsAssociated = true; hsEventPending = true; }
  else if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) { hsLastReason = info.wifi_sta_disconnected.reason; hsRecordedReason = hsLastReason; ++hsDisconnectCount; hsEventPending = true; }
}

void hsPrintEvents() {
  if (!hsEventPending) return;
  hsEventPending = false;
  if (hsLastReason) {
    Serial.printf("Hotspot: driver disconnect reason=%d %s%s\n", hsLastReason,
                  WiFi.disconnectReasonName((wifi_err_reason_t)hsLastReason),
                  hsAssociated ? " (was associated)" : "");
  } else if (hsAssociated) {
    Serial.println("Hotspot: associated, waiting for DHCP IP");
  }
}


const char* hsStateName() {
  switch (hsState) {
    case HS_DISABLED: return "disabled";
    case HS_WAIT: return "waiting";
    case HS_SCANNING: return "scanning";
    case HS_CONNECTING: return "connecting";
    case HS_CONNECTED: return "connected";
  }
  return "unknown";
}

void hsSetSsidsCsv(const String& csv) {
  hs.count = 0;
  int start = 0;
  while (start <= (int)csv.length() && hs.count < HOTSPOT_MAX_SSIDS) {
    int comma = csv.indexOf(',', start);
    if (comma < 0) comma = csv.length();
    String s = csv.substring(start, comma);
    s.trim();
    if (s.length() > 0 && s.length() <= 32) hs.ssids[hs.count++] = s;
    start = comma + 1;
  }
}

String hsSsidsCsv() {
  String out;
  for (uint8_t i = 0; i < hs.count; i++) {
    if (i) out += ",";
    out += hs.ssids[i];
  }
  return out;
}

bool hsKnown(const String& ssid) {
  for (uint8_t i = 0; i < hs.count; i++) if (hs.ssids[i] == ssid) return true;
  return false;
}

void hsLoad() {
  Preferences p;
  bool ok = p.begin("hotspot", true);  // 아직 저장한 적이 없으면 실패하고 기본값을 돌려줌
  hs.enabled = ok ? p.getBool("enabled", true) : true;
  String csv = ok ? p.getString("ssids", HOTSPOT_DEFAULT_SSIDS) : String(HOTSPOT_DEFAULT_SSIDS);
  hs.pass = ok ? p.getString("pass", HOTSPOT_DEFAULT_PASS) : String(HOTSPOT_DEFAULT_PASS);
  hs.preferred = ok ? p.getString("pref", HOTSPOT_DEFAULT_PREFERRED) : String(HOTSPOT_DEFAULT_PREFERRED);
  if (ok) p.end();
  hsSetSsidsCsv(csv);
}

bool hsSave() {
  Preferences p;
  if (!p.begin("hotspot", false)) return false;
  bool ok = p.putBool("enabled", hs.enabled) > 0;
  ok = p.putString("ssids", hsSsidsCsv()) > 0 && ok;
  ok = p.putString("pass", hs.pass) > 0 && ok;
  p.putString("pref", hs.preferred);  // 빈 문자열은 0바이트 저장이므로 결과를 따지지 않음
  p.end();
  return ok;
}

void hsResetToDefaults() {
  Preferences p;
  if (p.begin("hotspot", false)) { p.clear(); p.end(); }
  hsLoad();
}

// 다음 loop()에서 (끊고) 다시 스캔하도록 예약. delayMs는 HTTP 응답이 먼저 나가도록 주는 여유.
void hsRestart(uint32_t delayMs) {
  if (!hs.enabled) return;
  hsRestartPending = true;
  hsNextMs = millis() + delayMs;
}

void hsBeginCandidate() {
  hsLastReason = 0;
  hsAssociated = false;
  hsTrying = hsCandidates[hsCandIdx];
  Serial.printf("Hotspot: joining %s (%d/%d)%s\n", hsTrying.c_str(), hsCandIdx + 1, hsCandCount,
                hsStaticPreferred ? " static" : "");
  WiFi.setHostname(deviceHostname.c_str());
  hsApplyIpMode(HOTSPOT_STATIC_FALLBACK && hsStaticPreferred);
  WiFi.begin(hsTrying.c_str(), hs.pass.c_str());
  hsStartMs = millis();
  hsState = HS_CONNECTING;
}

void hsRoundFailed(unsigned long now) {
  hsFailRounds++;
  hsState = HS_WAIT;
  // 처음엔 자주, 계속 없으면 덜 자주 스캔 (스캔 중에는 로봇 AP 접속이 잠깐 흔들릴 수 있음)
  hsNextMs = now + (hsFailRounds < 6 ? 5000 : 15000);
}

void updateHotspot() {
  hsPrintEvents();
  if (wifiSetupState != WIFI_SETUP_IDLE) return;  // 웹에서 수동 연결을 진행 중이면 양보
  unsigned long now = millis();
  if (hsRestartPending) {
    if ((int32_t)(now-hsNextMs)<0) return;
    hsRestartPending=false;
    if (hsState==HS_SCANNING) WiFi.scanDelete();
    WiFi.disconnect(false); networkConnected=false;
    hsState=HS_WAIT; hsFailRounds=0; hsNextMs=now+300;
    return;
  }
  bool live = (WiFi.status() == WL_CONNECTED);

  switch (hsState) {
    case HS_DISABLED:
      if (hs.enabled) { hsState = HS_WAIT; hsNextMs = now; }
      return;

    case HS_CONNECTED:
      if (!hs.enabled) { hsState = HS_DISABLED; return; }
      if (!live) {
        Serial.println("Hotspot: link lost, rescanning");
        networkConnected = false;
        setApOnlyInfoText();
        // Try the last working SSID once without scanning. On failure the
        // normal bounded scan/backoff state machine resumes.
        hsCandCount = 0; hsCandIdx = 0;
        if (hsKnown(hsTrying)) { hsCandidates[0] = hsTrying; hsCandCount=1; hsBeginCandidate(); }
        else { hsState = HS_WAIT; hsNextMs=now+1000; }
        hsFailRounds = 0;  // 같은 핫스팟이 곧 돌아오면 드라이버 재접속에 잠깐 맡김
      }
      return;

    case HS_WAIT: {
      if (!hs.enabled) { hsState = HS_DISABLED; return; }
      if (live) {  // 웹 수동 연결 등으로 이미 붙어 있음
        hsState = HS_CONNECTED;
        hsTrying = WiFi.SSID();
        return;
      }
      if ((long)(now - hsNextMs) < 0) return;
      if (hs.count == 0 || hs.pass.length() < 8) {
        hsLastError = "SSID list empty or password shorter than 8";
        hsNextMs = now + 30000;
        return;
      }
      if (WiFi.scanComplete() == WIFI_SCAN_RUNNING) { hsNextMs = now + 1000; return; }  // 웹 스캔 중
      WiFi.disconnect(false);  // 접속 시도를 멈춰야 스캔이 됨
      if (WiFi.getMode() != WIFI_AP_STA) WiFi.mode(WIFI_AP_STA);
      WiFi.scanDelete();
      if (WiFi.scanNetworks(true) == WIFI_SCAN_FAILED) {
        hsLastError = "scan start failed";
        if (hsFailRounds % 6 == 0) Serial.println("Hotspot: scan start failed, retrying");
        hsRoundFailed(now);
        return;
      }
      hsState = HS_SCANNING;
      hsStartMs = now;
      return;
    }

    case HS_SCANNING: {
      int n = WiFi.scanComplete();
      // Arduino-ESP32 2.0.x는 6초가 지나면 스캔이 아직 진행 중이어도 WIFI_SCAN_FAILED를 돌려줌.
      // AP를 켠 채 스캔하면 6초를 넘기기 쉬우므로, 드라이버가 끝낼 때까지(우리 제한 시간까지) 계속 기다림.
      if (n == WIFI_SCAN_RUNNING || (n == WIFI_SCAN_FAILED && now - hsStartMs < HS_SCAN_TIMEOUT_MS)) {
        return;
      }
      if (n < 0) {
        hsLastError = "scan timeout";
        Serial.println("Hotspot: scan timeout");
        WiFi.scanDelete();
        hsRoundFailed(now);
        return;
      }

      int32_t rssi[HOTSPOT_MAX_SSIDS];
      hsCandCount = 0;
      for (int i = 0; i < n; i++) {
        String ssid = WiFi.SSID(i);
        if (!hsKnown(ssid)) continue;
        int found = -1;
        for (uint8_t j = 0; j < hsCandCount; j++) if (hsCandidates[j] == ssid) found = j;
        if (found >= 0) { if (WiFi.RSSI(i) > rssi[found]) rssi[found] = WiFi.RSSI(i); continue; }
        if (hsCandCount >= HOTSPOT_MAX_SSIDS) continue;
        hsCandidates[hsCandCount] = ssid;
        rssi[hsCandCount] = WiFi.RSSI(i);
        hsCandCount++;
      }
      WiFi.scanDelete();
      // 정렬: 우선 핫스팟이 맨 앞, 나머지는 신호 센 순서
      for (uint8_t a = 0; a < hsCandCount; a++) {
        for (uint8_t b = a + 1; b < hsCandCount; b++) {
          bool aPref = hsCandidates[a] == hs.preferred, bPref = hsCandidates[b] == hs.preferred;
          if ((bPref && !aPref) || (aPref == bPref && rssi[b] > rssi[a])) {
            String ts = hsCandidates[a]; hsCandidates[a] = hsCandidates[b]; hsCandidates[b] = ts;
            int32_t tr = rssi[a]; rssi[a] = rssi[b]; rssi[b] = tr;
          }
        }
      }
      if (hsCandCount == 0) {
        hsLastError = "no hotspot in list found";
        if (hsFailRounds % 6 == 0)
          Serial.printf("Hotspot: scan %d networks in %lums, none of [%s]\n", n, now - hsStartMs, hsSsidsCsv().c_str());
        hsRoundFailed(now);
        return;
      }
      Serial.printf("Hotspot: scan %d networks in %lums, found:", n, now - hsStartMs);
      for (uint8_t i = 0; i < hsCandCount; i++) Serial.printf(" %s(%ld)", hsCandidates[i].c_str(), (long)rssi[i]);
      Serial.println();
      hsCandIdx = 0;
      hsBeginCandidate();
      return;
    }

    case HS_CONNECTING: {
      if (live) {
        hsState = HS_CONNECTED;
        hsFailRounds = 0;
        hsLastError = "";
        networkConnected = true;
        networkIP = WiFi.localIP();
        if (hsStaticMode) hsStaticPreferred = true;
        // 대시보드가 이 줄("Connected! IP: ")로 로봇 IP를 알아냄
        Serial.printf("Connected! IP: %s (hotspot %s, %d dBm, %s)\n", networkIP.toString().c_str(), hsTrying.c_str(),
                      WiFi.RSSI(), hsStaticMode ? "static IP" : "DHCP");
        announceNetwork(hsTrying);
        startObserverWifi();
        showWifiInfoNow();
        return;
      }
      wl_status_t st = WiFi.status();
      // 핫스팟과 연결은 됐는데 DHCP가 IP를 안 주면(Windows ICS 고장) 고정 IP로 같은 핫스팟에 다시 접속
      if (HOTSPOT_STATIC_FALLBACK && hsAssociated && !hsStaticMode && now - hsStartMs > HOTSPOT_DHCP_WAIT_MS) {
        Serial.printf("Hotspot: no DHCP from %s, retrying with static IP %s\n", hsTrying.c_str(), hsStaticIp.toString().c_str());
        WiFi.disconnect(false);
        hsApplyIpMode(true);
        hsLastReason = 0;
        hsAssociated = false;
        WiFi.begin(hsTrying.c_str(), hs.pass.c_str());
        hsStartMs = now;
        return;
      }
      bool terminal = (now - hsStartMs > 1500) && (st == WL_CONNECT_FAILED || st == WL_NO_SSID_AVAIL);
      if (terminal || now - hsStartMs > HS_CONNECT_TIMEOUT_MS) {
        String why = hsLastReason ? String(WiFi.disconnectReasonName((wifi_err_reason_t)hsLastReason))
                   : hsAssociated ? String("no DHCP IP from hotspot")
                   : st == WL_NO_SSID_AVAIL ? String("not found") : String("no response");
        hsLastError = hsTrying + ": " + why + (hsLastReason ? " (" + String((int)hsLastReason) + ")" : "");
        Serial.println("Hotspot: " + hsLastError);
        WiFi.disconnect(false);
        if (++hsCandIdx < hsCandCount) hsBeginCandidate();
        else hsRoundFailed(now);
      }
      return;
    }
  }
}

// WiFi.mode()로 STA를 켠 뒤에 호출: 송신 출력과 재접속 정책을 이 모듈에 맞게 설정
void hsConfigureRadio() {
  WiFi.setAutoReconnect(false);  // 재접속은 updateHotspot()이 직접 함 (드라이버 재접속이 스캔을 방해함)
  WiFi.setTxPower(HOTSPOT_TX_POWER);
  WiFi.onEvent(hsOnWifiEvent);
}

void hsBegin() {
  hsLoad();
  hsComputeStaticIp();
  Serial.printf("Hotspot auto-join %s: [%s] preferred=%s\n", hs.enabled ? "ON" : "OFF",
                hsSsidsCsv().c_str(), hs.preferred.length() ? hs.preferred.c_str() : "(strongest)");
  hsState = hs.enabled ? HS_WAIT : HS_DISABLED;
  hsNextMs = millis() + 300;
}

String hsJson() {
  bool live = (WiFi.status() == WL_CONNECTED);
  String j = "{\"enabled\":" + String(hs.enabled ? "true" : "false");
  j += ",\"ssids\":[";
  for (uint8_t i = 0; i < hs.count; i++) { if (i) j += ","; j += "\"" + jsonEscape(hs.ssids[i]) + "\""; }
  j += "],\"preferred\":\"" + jsonEscape(hs.preferred) + "\"";
  j += ",\"passwordLength\":" + String(hs.pass.length());
  j += ",\"state\":\"" + String(hsStateName()) + "\"";
  if (hsState == HS_CONNECTING) j += ",\"trying\":\"" + jsonEscape(hsTrying) + "\"";
  if (live) {
    j += ",\"ssid\":\"" + jsonEscape(WiFi.SSID()) + "\"";
    j += ",\"ip\":\"" + WiFi.localIP().toString() + "\"";
    j += ",\"rssi\":" + String(WiFi.RSSI());
    j += ",\"staticIp\":" + String(hsStaticMode ? "true" : "false");
  }
  j += ",\"fallbackIp\":\"" + hsStaticIp.toString() + "\"";
  if (hsLastError.length()) j += ",\"lastError\":\"" + jsonEscape(hsLastError) + "\"";
  j += "}";
  return j;
}

// GET /api/hotspot -> 설정과 상태 (비밀번호 자체는 내보내지 않음)
// POST /api/hotspot (form) -> preferred, password, ssids, enabled, reconnect 중 보낸 항목만 바꾸고 NVS에 저장
void handleHotspot() {
  if (server.method() == HTTP_POST) {
    if (motionRunning || currentCommand.length()) { server.send(409,"application/json","{\"error\":\"stop before configuring Wi-Fi\"}");return; }
    bool changed = false, reconnect = server.arg("reconnect") == "1";
    if (server.hasArg("password") && server.arg("password").length() > 0) {
      String pw = server.arg("password");
      if (pw.length() < 8 || pw.length() > 63) {
        server.send(400, "application/json", "{\"error\":\"password must be 8-63 characters\"}");
        return;
      }
      if (pw != hs.pass) { hs.pass = pw; changed = true; reconnect = reconnect || WiFi.status() != WL_CONNECTED; }
    }
    if (server.hasArg("ssids")) {
      String before = hsSsidsCsv();
      hsSetSsidsCsv(server.arg("ssids"));
      if (hs.count == 0) { hsSetSsidsCsv(before); server.send(400, "application/json", "{\"error\":\"ssids empty\"}"); return; }
      if (hsSsidsCsv() != before) changed = true;
    }
    if (server.hasArg("preferred")) {
      String pref = server.arg("preferred");
      pref.trim();
      if (pref != hs.preferred) {
        hs.preferred = pref;
        changed = true;
        // 지금 다른 핫스팟에 붙어 있으면 우선 핫스팟으로 갈아타기
        if (pref.length() && WiFi.status() == WL_CONNECTED && WiFi.SSID() != pref) reconnect = true;
      }
    }
    if (server.hasArg("enabled")) {
      bool en = server.arg("enabled") == "1";
      if (en != hs.enabled) {
        hs.enabled = en;
        changed = true;
        if (!en && hsState != HS_CONNECTED) { WiFi.disconnect(false); hsState = HS_DISABLED; }
        if (en) reconnect = true;
      }
    }
    if (changed && !hsSave()) {
      server.send(500, "application/json", "{\"error\":\"NVS save failed\"}");
      return;
    }
    if (changed) Serial.printf("Hotspot settings saved: [%s] preferred=%s enabled=%d\n",
                               hsSsidsCsv().c_str(), hs.preferred.c_str(), hs.enabled);
    if (reconnect && hs.enabled) hsRestart(800);  // 응답이 먼저 나가도록 0.8초 뒤
    server.send(200, "application/json", hsJson());
    return;
  }
  server.send(200, "application/json", hsJson());
}

void hsPrint() {
  Serial.printf("HOTSPOT enabled=%d state=%s list=[%s] preferred=%s pass_len=%d uptime=%lus reset=%s\n", hs.enabled, hsStateName(),
                hsSsidsCsv().c_str(), hs.preferred.length() ? hs.preferred.c_str() : "(strongest)", hs.pass.length(), millis() / 1000,
                hsResetReason.c_str());
  if (WiFi.status() == WL_CONNECTED)
    Serial.printf("HOTSPOT ssid=%s ip=%s rssi=%d %s\n", WiFi.SSID().c_str(), WiFi.localIP().toString().c_str(), WiFi.RSSI(),
                  hsStaticMode ? "static" : "dhcp");
  else
    Serial.printf("HOTSPOT fallback_static_ip=%s\n", hsStaticIp.toString().c_str());
  if (hsLastError.length()) Serial.println("HOTSPOT lastError=" + hsLastError);
}

// 시리얼 명령 (버퍼 31자):
//   hs | hs pref edufit-5002 | hs pref none | hs pw <8~25자> | hs on | hs off | hs retry | hs reset
bool handleHotspotSerial(const char* cmd) {
  if (strcmp(cmd, "hs") == 0) { hsPrint(); return true; }
  if (strncmp(cmd, "hs ", 3) != 0) return false;
  const char* arg = cmd + 3;
  if (strncmp(arg, "sethex ", 7) == 0) {
    // Hex avoids ambiguity for spaces and UTF-8 SSIDs. Save together (NVS keys).
    if(motionRunning || currentCommand.length()){Serial.println("ERROR stop before configuring Wi-Fi");return true;}
    String line=String(arg+7); int sep=line.indexOf(' ');
    if (sep<=0) { Serial.println("ERROR hotspot format"); return true; }
    auto decode=[](const String& hex, String& value)->bool {
      if (hex.length()%2) return false;
      value="";
      for (unsigned i=0;i<hex.length();i+=2) {
        int v=0;
        for(int j=0;j<2;++j) { char c=hex[i+j]; int n=c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:-1; if(n<0)return false; v=16*v+n; }
        if (!v || v=='\r' || v=='\n') return false; value+=char(v);
      } return true;
    };
    String ssid,pw;
    if(!decode(line.substring(0,sep),ssid)||!decode(line.substring(sep+1),pw)||ssid.length()<1||ssid.length()>32||ssid.indexOf(',')>=0||pw.length()<8||pw.length()>63) {
      Serial.println("ERROR hotspot values"); return true;
    }
    HotspotSettings old=hs;
    hsSetSsidsCsv(ssid); hs.preferred=ssid; hs.pass=pw; hs.enabled=true;
    if(!hsSave()){ hs=old; Serial.println("ERROR NVS save failed"); return true; }
    hsRestart(300); Serial.println("OK HOTSPOT SAVED"); return true;
  } else if (strncmp(arg, "pref ", 5) == 0) {
    String pref = String(arg + 5);
    pref.trim();
    if (pref == "none" || pref == "-") pref = "";
    hs.preferred = pref;
    Serial.println(hsSave() ? "OK hotspot preferred saved" : "ERROR NVS save failed");
    if (pref.length() && WiFi.status() == WL_CONNECTED && WiFi.SSID() != pref) hsRestart(200);
  } else if (strncmp(arg, "pw ", 3) == 0) {
    String pw = String(arg + 3);
    if (pw.length() < 8) { Serial.println("ERROR password must be 8+ characters"); return true; }
    hs.pass = pw;
    Serial.println(hsSave() ? "OK hotspot password saved" : "ERROR NVS save failed");
    if (WiFi.status() != WL_CONNECTED) hsRestart(200);
  } else if (strcmp(arg, "on") == 0 || strcmp(arg, "off") == 0) {
    hs.enabled = strcmp(arg, "on") == 0;
    Serial.println(hsSave() ? "OK hotspot auto-join saved" : "ERROR NVS save failed");
    if (hs.enabled) hsRestart(200);
    else if (hsState != HS_CONNECTED) { WiFi.disconnect(false); hsState = HS_DISABLED; }
  } else if (strcmp(arg, "retry") == 0) {
    hsRestart(200);
    Serial.println("OK hotspot rescan");
  } else if (strcmp(arg, "reset") == 0) {
    hsResetToDefaults();
    hsRestart(200);
    Serial.println("OK hotspot settings reset to defaults");
  } else {
    Serial.println("hs | hs pref <ssid|none> | hs pw <password> | hs on | hs off | hs retry | hs reset");
    return true;
  }
  hsPrint();
  return true;
}
