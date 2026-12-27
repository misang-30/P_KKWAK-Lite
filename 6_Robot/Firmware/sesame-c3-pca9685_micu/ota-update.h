#pragma once
// 꽥꽥이: WiFi 펌웨어 업데이트(OTA)
//
// POST /api/ota  (multipart/form-data, 파일 필드 이름은 자유)  헤더 X-Robot-Id: <로봇 ID 4자리>
//   - 다른 로봇을 잘못 업데이트하지 않도록 로봇 ID(AP 이름 Sesame-XXXX 의 XXXX)가 맞아야만 씁니다.
//   - 받는 동안 모든 모터 출력을 끄고, 끝나면 응답을 보낸 뒤 재부팅합니다.
//   - 기본 파티션(default.csv)의 app0/app1 두 칸을 번갈아 쓰므로, 실패하면 이전 펌웨어가 그대로 남습니다.
//   - 저장된 설정(NVS: 핫스팟·걸음)은 지워지지 않습니다.
// 이 파일은 sesame-c3-pca9685.ino 의 함수 선언 뒤에서 include됩니다.
#include <Update.h>
#include <esp_ota_ops.h>
#include <esp_system.h>
#include <mbedtls/md.h>
#include <mbedtls/sha256.h>
#if __has_include("observer-wifi-key.local.h")
#include "observer-wifi-key.local.h"
#endif
#include "firmware-version.h"

String otaError = "";
bool otaActive = false;
size_t otaBytes = 0, otaExpectedSize = 0;
char otaNonce[33] = {};
char otaExpectedHash[65] = {};
mbedtls_sha256_context otaHashCtx;
bool otaHashLive = false;
void otaHex(const uint8_t* b, size_t n, char* out) {
  const char* h="0123456789abcdef";
  for(size_t i=0;i<n;++i){out[2*i]=h[b[i]>>4];out[2*i+1]=h[b[i]&15];}out[2*n]=0;
}
void otaNewNonce() { uint32_t r[4]={esp_random(),esp_random(),esp_random(),esp_random()};otaHex(reinterpret_cast<uint8_t*>(r),16,otaNonce); }
void otaHashFree(){if(otaHashLive){mbedtls_sha256_free(&otaHashCtx);otaHashLive=false;}}
void otaFail(const String& why){if(otaActive)Update.abort();otaActive=false;otaHashFree();otaError=why;}


String robotId() { return String(AP_SSID).substring(7); }  // "Sesame-3EF0" -> "3EF0"

bool observerMotionActive();
bool otaAuthorize() {
#if __has_include("observer-wifi-key.local.h")
  const String sha=server.header("X-Image-SHA256"), size=server.header("X-Image-Size"), auth=server.header("X-OTA-Auth");
  if(sha.length()!=64 || auth.length()!=64 || !size.length() || size.length()>8 || !otaNonce[0]) return false;
  for(unsigned i=0;i<sha.length();++i) if(!strchr("0123456789abcdef",sha[i]))return false;
  for(unsigned i=0;i<size.length();++i) if(size[i]<'0'||size[i]>'9')return false;
  const esp_partition_t* next=esp_ota_get_next_update_partition(nullptr);
  otaExpectedSize=size.toInt();
  if(!next || otaExpectedSize<1024 || otaExpectedSize>next->size)return false;
  String message=String("KKWAK_OTA_V1/")+robotId()+"/"+otaNonce+"/"+size+"/"+sha;
  uint8_t mac[32]; char expected[65];
  auto* md=mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
  if(!md || mbedtls_md_hmac(md,OBS_WIFI_KEY,sizeof(OBS_WIFI_KEY),reinterpret_cast<const uint8_t*>(message.c_str()),message.length(),mac)!=0)return false;
  otaHex(mac,32,expected); unsigned diff=0;for(int i=0;i<64;++i)diff|=unsigned(expected[i]^auth[i]);
  if(diff)return false;
  memcpy(otaExpectedHash,sha.c_str(),65); otaNewNonce(); return true;
#else
  return false; // USB recovery if unpaired.
#endif
}


void handleOtaUpload() {
  HTTPUpload& up = server.upload();
  if (up.status == UPLOAD_FILE_START) {
    otaError = "";
    otaBytes = 0;
    if (otaActive) Update.abort();
    otaActive = false; otaHashFree();
    if (observerMotionActive() || motionRunning || currentCommand.length()) { otaError = "Motion is active; stop first"; return; }
    if (!server.header("X-Robot-Id").equalsIgnoreCase(robotId())) {
      otaError = "robot id mismatch (expected " + robotId() + ")";
      return;
    }
    if (!otaAuthorize()) { otaError="OTA authentication or size failed; use matching PC key"; return; }
    currentCommand = "";
    motionStopped = true;
    if (!disableServos()) { otaError="PWM OFF not verified; disconnect servo power and use USB"; return; } // keep servo power physically OFF
    Serial.printf("OTA start: %s (current %s)\n", up.filename.c_str(), KKWAK_FW_VERSION);
    if (!Update.begin(otaExpectedSize, U_FLASH)) { otaError = Update.errorString(); return; }
    otaActive = true;
    mbedtls_sha256_init(&otaHashCtx); otaHashLive=true;
    if(mbedtls_sha256_starts(&otaHashCtx,0)!=0){otaFail("SHA256 init failed");return;}
  } else if (up.status == UPLOAD_FILE_WRITE) {
    if (!otaActive || otaError.length()) return;
    if (up.currentSize>otaExpectedSize-otaBytes || mbedtls_sha256_update(&otaHashCtx,up.buf,up.currentSize)!=0) { otaFail("OTA size/hash error"); return; }
    if (Update.write(up.buf, up.currentSize) != up.currentSize) { otaFail(Update.errorString()); return; }
    otaBytes += up.currentSize;
  } else if (up.status == UPLOAD_FILE_END) {
    if (!otaActive || otaError.length()) return;
    uint8_t digest[32]; char actual[65];
    if(otaBytes!=otaExpectedSize || mbedtls_sha256_finish(&otaHashCtx,digest)!=0){otaFail("OTA incomplete");return;}
    otaHex(digest,32,actual);
    if(strcmp(actual,otaExpectedHash)!=0){otaFail("OTA SHA256 mismatch");return;}
    otaHashFree();
    if (!Update.end(false)) otaError = Update.errorString();
    otaActive = false;
  } else if (up.status == UPLOAD_FILE_ABORTED) {
    otaFail("upload aborted");
  }
}

void handleOtaDone() {
  if (otaError.length() || !Update.isFinished()) {
    String err = otaError.length() ? otaError : String("no firmware received");
    Serial.println("OTA failed: " + err);
    server.send(500, "application/json", "{\"ok\":false,\"error\":\"" + jsonEscape(err) + "\"}");
    return;
  }
  Serial.printf("OTA done: %u bytes, rebooting\n", (unsigned)otaBytes);
  server.send(200, "application/json", "{\"ok\":true,\"bytes\":" + String((unsigned)otaBytes) + ",\"rebooting\":true}");
  delay(600);  // 응답이 나가도록
  ESP.restart();
}
