#pragma once
constexpr uint16_t OBS_WIFI_PORT = 42120;
bool observerUdpReady = false;

#if __has_include("observer-wifi-key.local.h")
#include <WiFiUdp.h>
#include <esp_system.h>
#if __has_include(<esp_random.h>)
#include <esp_random.h>
#endif
#include <mbedtls/md.h>
#include "observer-wifi-key.local.h"

constexpr size_t OBS_WIFI_MAX_PACKET = 176;
WiFiUDP observerUdp;
IPAddress observerPeer;
uint16_t observerPeerPort = 0;
char observerChallenge[33] = {};
uint32_t observerChallengeTime = 0;
uint32_t observerWifiToken = 0;
uint32_t observerUdpRetries = 0, observerUdpBadAuth = 0;
mbedtls_md_context_t observerMacCtx;
bool observerMacReady = false;

void startObserverWifi() {
  if (!observerMacReady) {
    mbedtls_md_init(&observerMacCtx);
    const auto* md = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
    observerMacReady = md && mbedtls_md_setup(&observerMacCtx, md, 1) == 0;
    if (observerMacReady && mbedtls_md_hmac_starts(&observerMacCtx, OBS_WIFI_KEY, sizeof(OBS_WIFI_KEY)) != 0) {
      mbedtls_md_free(&observerMacCtx); observerMacReady = false;
    }
  }
  observerUdp.stop();
  observerUdpReady = observerMacReady && observerUdp.begin(OBS_WIFI_PORT) == 1;
}

int observerNibble(char c) {
  if (c >= '0' && c <= '9') return c-'0';
  if (c >= 'a' && c <= 'f') return c-'a'+10;
  return -1;
}

void observerHex(const uint8_t* bytes, size_t count, char* output) {
  static constexpr char digits[] = "0123456789abcdef";
  for (size_t i=0; i<count; ++i) {
    output[2*i] = digits[bytes[i] >> 4];
    output[2*i+1] = digits[bytes[i] & 15];
  }
  output[2*count] = 0;
}

bool observerMac(bool response, const char* payload, uint8_t (&output)[32]) {
  char bound[OBS_WIFI_MAX_PACKET+24];
  int len = snprintf(bound, sizeof(bound), "OBS1WIFI_V1/%s/%s", response ? "resp" : "req", payload);
  if (len <= 0 || len >= static_cast<int>(sizeof(bound))) return false;
  return observerMacReady && mbedtls_md_hmac_reset(&observerMacCtx)==0 &&
      mbedtls_md_hmac_update(&observerMacCtx,reinterpret_cast<const uint8_t*>(bound),len)==0 &&
      mbedtls_md_hmac_finish(&observerMacCtx,output)==0;
}

bool observerAuthentic(const char* packet, size_t len) {
  if (len < 66 || packet[64] != ' ' || strlen(packet) != len) return false;
  uint8_t calculated[32];
  if (!observerMac(false, packet+65, calculated)) return false;
  unsigned mismatch = 0;
  for (int i=0; i<32; ++i) {
    int hi = observerNibble(packet[i*2]), lo = observerNibble(packet[i*2+1]);
    mismatch |= (hi < 0 || lo < 0) ? 1U : unsigned((hi*16+lo) ^ calculated[i]);
  }
  return mismatch == 0;
}

void observerReply(const IPAddress& ip, uint16_t port, const char* payload) {
  uint8_t mac[32];
  if (!observerMac(true, payload, mac)) return;
  char signedReply[OBS_WIFI_MAX_PACKET+1];
  observerHex(mac, 32, signedReply);
  const int count = snprintf(signedReply+64, sizeof(signedReply)-64, " %s", payload);
  if (count <= 0 || count >= static_cast<int>(sizeof(signedReply)-64)) return;
  if (observerUdp.beginPacket(ip, port)) {
    observerUdp.write(reinterpret_cast<const uint8_t*>(signedReply), count+64);
    observerUdp.endPacket();
  }
}

void observerNewChallenge() {
  uint32_t nonce[4] = {esp_random(), esp_random(), esp_random(), esp_random()};
  observerHex(reinterpret_cast<const uint8_t*>(nonce), sizeof(nonce), observerChallenge);
  observerChallengeTime = millis();
}

void readObserverWifiPacket(int len) {
  if (len > static_cast<int>(OBS_WIFI_MAX_PACKET)) {
    observerUdp.flush();
    return;
  }
  const auto peer = observerUdp.remoteIP();
  const uint16_t port = observerUdp.remotePort();
  char packet[OBS_WIFI_MAX_PACKET+1];
  if (observerUdp.read(reinterpret_cast<unsigned char*>(packet), len) != len) return;
  packet[len] = 0;
  if (!observerAuthentic(packet, len)) { ++observerUdpBadAuth; return; }
  checkObserverWatchdog(); // authenticate, then recheck before dispatch
  const char* cmd = packet+65;
  char answer[112];
  if (strncmp(cmd,"ESTOP ",6)==0) {
    const char* ident=cmd+6;
    if(strlen(ident)!=37 || strncmp(ident,robotId().c_str(),4) || ident[4]!=' ')return;
    const char* cookie=ident+5;
    if(strlen(cookie)!=32)return;
    for(const char* p=cookie;*p;++p)if(observerNibble(*p)<0)return;
    observerHalt("WIFI_ESTOP");
    observerChallenge[0]=0; observerWifiToken=0;
    snprintf(answer,sizeof(answer),"ESTOPPED %s %d",cookie,pcaReady?1:0);
    observerReply(peer,port,answer); return;
  }
  if (strncmp(cmd,"DIAG ",5)==0) {
    const char* ident=cmd+5;
    if(strlen(ident)!=21 || strncmp(ident,robotId().c_str(),4) || ident[4]!=' ')return;
    const char* cookie=ident+5;
    if(strlen(cookie)!=16)return;
    for(const char* p=cookie;*p;++p)if(observerNibble(*p)<0)return;
    snprintf(answer,sizeof(answer),"DIAG %s %08lx %08lx %08lx %08lx %08lx %08lx %08lx %08lx",cookie,
      (unsigned long)bootId,(unsigned long)millis(),(unsigned long)resetCode,(unsigned long)hsDisconnectCount,
      (unsigned long)hsRecordedReason,(unsigned long)observerWatchdogTrips,(unsigned long)pcaBatchCount,(unsigned long)pcaBatchFaults);
    observerReply(peer,port,answer); return;
  }
  if (strncmp(cmd, "INFO ", 5) == 0) {
    const char* cookie = cmd+5;
    if (strlen(cookie) != 32) return;
    for (const char* p=cookie; *p; ++p) if (observerNibble(*p) < 0) return;
    if (observerGuard.active() || otaActive) {
      observerReply(peer, port, "ERR BUSY");
      return;
    }
    if(hsState==HS_SCANNING || hsState==HS_CONNECTING || hsRestartPending || wifiSetupState!=WIFI_SETUP_IDLE) {
      observerReply(peer,port,"ERR RADIO_BUSY");return;
    }
    observerPeer = peer;
    observerPeerPort = port;
    observerWifiToken = 0;
    observerNewChallenge();
    snprintf(answer, sizeof(answer), "READY %s %s %d %d DUP1DIRECT", cookie, observerChallenge,
             pcaReady ? 1 : 0, observerStandReady() ? 1 : 0);
    observerReply(peer, port, answer);
    return;
  }

  if (!(peer == observerPeer) || port != observerPeerPort) return;
  const char* space = strchr(cmd, ' ');
  if (!space || strlen(space+1)<33 || !observerChallenge[0] ||
      strncmp(space+1, observerChallenge, 32) || space[33]!=' ') return;
  const char* input = space+33;
  if (strncmp(cmd, "ARM ", 4) == 0) {
    uint32_t token;
    if (!observer_usb::readNumber(input, token) || *input || !token || observerWifiToken ||
        observerGuard.active() || !observerStandReady() || otaActive ||
        hsState==HS_SCANNING || hsState==HS_CONNECTING || hsRestartPending || wifiSetupState!=WIFI_SETUP_IDLE ||
        uint32_t(millis()-observerChallengeTime) > 3000) {
      observerReply(peer, port, "ERR ARM");
      return;
    }
    observerWifiToken = token;
    observerNetworkOwned = true;
    refreshObserverPulseLut();
    observerGuard.arm(token, millis());
    snprintf(answer, sizeof(answer), "ARMED %s %lu", observerChallenge, (unsigned long)token);
    observerReply(peer, port, answer);
    return;
  }
  if (!observerWifiToken) return;
  if (strncmp(cmd, "PAUSE ", 6) == 0) {
    uint32_t token;
    if (!observer_usb::readNumber(input, token) || *input || token != observerWifiToken) return;
    if (observerNetworkOwned && observerGuard.token == token) {
      if (!observerPause("WIFI_PAUSE")) { observerHalt("WIFI_HALT"); observerReply(peer,port,"ERR PAUSE_UNAVAILABLE"); return; }
    }
    // A duplicate may confirm the already-started hold but cannot extend it.
    if (observerHold.active() && pcaReady && motionStopped)
      snprintf(answer,sizeof(answer),"PAUSED %s %lu",observerChallenge,(unsigned long)token);
    else snprintf(answer,sizeof(answer),"ERR PAUSE_UNAVAILABLE");
    observerReply(peer,port,answer);return;
  }
  if (strncmp(cmd, "HALT ", 5) == 0) {
    uint32_t token;
    if (!observer_usb::readNumber(input, token) || *input || token != observerWifiToken) return;
    if ((observerNetworkOwned && observerGuard.token == token) || observerHold.active())
      observerHalt("WIFI_HALT");
    if (motionStopped && pcaReady)
      snprintf(answer, sizeof(answer), "HALTED %s %lu", observerChallenge, (unsigned long)token);
    else
      snprintf(answer, sizeof(answer), "ERR HALT_UNCONFIRMED");
    observerReply(peer, port, answer);
    return;
  }
  if (strncmp(cmd, "SET ", 4) != 0 || !observerNetworkOwned ||
      observerGuard.token != observerWifiToken) return;
  observer_usb::Command target;
  if (!observer_usb::parseSet(input, target) || !target.sequence ||
      target.token != observerGuard.token ||
      !pcaReady || motionStopped || motionRunning) {
    observerHalt("WIFI_REJECTED");
    observerReply(peer, port, "ERR REJECTED");
    return;
  }
  if (target.sequence < observerGuard.sequence) return;
  if (target.sequence == observerGuard.sequence) {
    ++observerUdpRetries;
    // An exact retry repeats its ACK without writing the target again.
    if (memcmp(target.angles, observerGuard.previous, sizeof(target.angles))) {
      observerHalt("WIFI_REJECTED");
      observerReply(peer, port, "ERR REJECTED");
      return;
    }
  } else {
    if (!observerGuard.accepts(target, millis())) {
      observerHalt("WIFI_REJECTED");
      observerReply(peer, port, "ERR REJECTED");
      return;
    }
    if (!observerApply(target)) {
      observerHalt("WIFI_DRIVER_FAULT");
      observerReply(peer, port, "ERR DRIVER_FAULT");
      return;
    }
  }
  snprintf(answer, sizeof(answer), "ACK %s %lu %lu", observerChallenge,
           (unsigned long)target.token, (unsigned long)target.sequence);
  observerReply(peer, port, answer);
}
// Service a short burst, including duplicates and stop packets; recheck watchdog for each.
void readObserverWifi() {
  checkObserverWatchdog();
  if (!observerUdpReady) return;
  const uint32_t start=micros();
  for (unsigned i=0; i<4; ++i) {
    checkObserverWatchdog();
    if (i && uint32_t(micros()-start)>=4000) break;
    const int len=observerUdp.parsePacket();
    if (len<=0) break;
    readObserverWifiPacket(len);
  }
}
#else
#define OBS_WIFI_IMAGE_MARKER ""
uint32_t observerUdpRetries=0, observerUdpBadAuth=0;
void startObserverWifi() {}
void readObserverWifi() {}
#endif
