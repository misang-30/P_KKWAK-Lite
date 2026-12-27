#pragma once
#include "observer-guard.h"

observer_usb::Guard observerGuard;
observer_usb::HoldWindow observerHold;
uint32_t observerHoldCount=0, observerHoldTimeouts=0;
bool observerNetworkOwned = false;
uint32_t observerWatchdogTrips = 0, observerHaltCount = 0;
uint32_t usbAckQueries=0, usbAckMisses=0, usbAckShort=0, usbAckLastUs=0, usbAckMaxUs=0;

void observerUsbAck(uint32_t token, uint32_t seq) {
  char line[64];
  const int len=snprintf(line,sizeof(line),"OBS1 ACK %lu %lu\n",(unsigned long)token,(unsigned long)seq);
  const uint32_t start=micros();
  // Avoid blocking the motion loop if host-side USB buffers are congested.
  if (len<=0 || len>=int(sizeof(line)) || Serial.availableForWrite()<len ||
      Serial.write(reinterpret_cast<const uint8_t*>(line),size_t(len))!=size_t(len)) ++usbAckShort;
  usbAckLastUs=uint32_t(micros()-start);
  if (usbAckLastUs>usbAckMaxUs) usbAckMaxUs=usbAckLastUs;
}
char observerLastHalt[32] = "BOOT";
int observerPulseLut[8][161];
void refreshObserverPulseLut();

int observerPulse(int i, int angle) {
  return logicalAngleToUs(i, constrain(angle + servoSubtrim[i], 0, 180));
}

void refreshObserverPulseLut() {
  for (int i=0;i<8;++i) for (int a=10;a<=170;++a)
    observerPulseLut[i][a-10]=observerPulse(i,a);
}

bool observerStandReady() {
  if (observerHold.active() || !pcaReady || motionStopped || motionRunning || currentCommand.length()) return false;
  for (int i=0; i<8; ++i)
    if (lastServoUs[i] != observerPulse(i, observer_usb::STAND[i])) return false;
  return true;
}

void observerHalt(const char* reason) {
  ++observerHaltCount; snprintf(observerLastHalt,sizeof(observerLastHalt),"%s",reason);
  observerGuard.clear();
  stopMotion();
  Serial.printf("OBS1 %s %d\n", reason, pcaReady ? 1 : 0);
}

// Only a previously verified network target may be retained. No fresh SET,
// replay, new token or repeat PAUSE can renew this window.
bool observerPause(const char* reason) {
  if (!observerGuard.active() || !observerNetworkOwned || !observerGuard.sequence ||
      !pcaReady || motionStopped || motionRunning || otaActive || !observerHold.start(millis())) return false;
  ++observerHaltCount; ++observerHoldCount;
  snprintf(observerLastHalt,sizeof(observerLastHalt),"%s",reason);
  observerGuard.clear(); observerNetworkOwned=false;
  goWatch=false; currentCommand=""; motionStopped=true; exitIdle();
  Serial.printf("OBS1 %s HOLD %lu ms\n",reason,(unsigned long)observer_usb::HOLD_MS);
  return true;
}

void checkObserverWatchdog() {
  const uint32_t now=millis();
  if (observerHold.active() && (!pcaReady || otaActive)) { observerHalt("HOLD_DRIVER_FAULT"); return; }
  if (observerHold.expired(now)) {
    ++observerHoldTimeouts; stopMotion(); // preserve original recovery reason
    Serial.println("OBS1 HOLD_TIMEOUT PWM OFF");
  }
  if (observerGuard.expired(now)) {
    ++observerWatchdogTrips;
    if (!observerPause("WATCHDOG")) observerHalt("WATCHDOG");
  }
}

bool observerApply(const observer_usb::Command& target) {
  int pulses[8];
  for (int i=0;i<8;++i) {
    if (target.angles[i]<10 || target.angles[i]>170) return false;
    pulses[i]=observerPulseLut[i][target.angles[i]-10];
  }
  if (!writeServoBank(pulses)) return false;
  observerGuard.applied(target, millis());
  return true;
}

bool handleObserverSerial(const char* line) {
  if (strncmp(line, "OBS1 ", 5) != 0) return false;
  const char* command = line + 5;
  checkObserverWatchdog();
  if (strcmp(command, "INFO") == 0) {
    Serial.printf("OBS1 READY %d %d %d DUP1DIRECTUSB\n", pcaReady ? 1 : 0, observerStandReady() ? 1 : 0,
                  observerGuard.active() ? 1 : 0);
  } else if (strcmp(command, "USBSTAT") == 0) {
    // Read-only counters; no watchdog refresh or change in motor state.
    Serial.printf("OBS1 USBSTAT %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu %lu\n",
      (unsigned long)bootId,(unsigned long)pcaBusHz,(unsigned long)pcaBatchCount,
      (unsigned long)pcaBatchFaults,(unsigned long)pcaBatchLastUs,(unsigned long)pcaBatchMaxUs,
      (unsigned long)usbAckQueries,(unsigned long)usbAckMisses,(unsigned long)usbAckShort,
      (unsigned long)usbAckLastUs,(unsigned long)usbAckMaxUs,(unsigned long)observerWatchdogTrips);
  } else if (strncmp(command, "ACKQ ", 5) == 0) {
    uint32_t token,seq;
    const char* p=command+4;
    ++usbAckQueries;
    if (!observer_usb::readNumber(p,token) || !observer_usb::readNumber(p,seq) || *p ||
        observerNetworkOwned || !pcaReady || motionStopped || motionRunning ||
        !observerGuard.confirms(token,seq,millis())) {
      ++usbAckMisses;
      Serial.println("OBS1 ERR ACKQ");
    } else observerUsbAck(token,seq); // no writeServoBank, no watchdog refresh
  } else if (strcmp(command, "HALT") == 0) {
    observerHalt("HALTED");
  } else if (strncmp(command, "ARM ", 4) == 0) {
    uint32_t token;
    const char* p = command + 3;
    if (!observer_usb::readNumber(p, token) || *p || !token || observerGuard.active() ||
        !observerStandReady() || otaActive) {
      Serial.println("OBS1 ERR ARM");
      return true;
    }
    refreshObserverPulseLut();
    observerGuard.arm(token, millis());
    Serial.printf("OBS1 ARMED %lu\n", (unsigned long)token);
  } else if (strncmp(command, "SET ", 4) == 0) {
    if (observerNetworkOwned) {
      Serial.println("OBS1 ERR BUSY");
      return true;
    }
    observer_usb::Command target;
    if (!observer_usb::parseSet(command+3, target) ||
        !observerGuard.accepts(target, millis()) || !pcaReady || motionStopped || motionRunning) {
      observerHalt("REJECTED");
      return true;
    }
    if (!observerApply(target)) {
      observerHalt("DRIVER_FAULT");
      return true;
    }
    observerUsbAck(target.token,target.sequence);
  } else {
    Serial.println("OBS1 ERR COMMAND");
  }
  return true;
}

bool observerMotionActive() { return observerGuard.active() || observerHold.active(); }
