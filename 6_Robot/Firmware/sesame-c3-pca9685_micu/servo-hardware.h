#pragma once
#include <Arduino.h>
#include <Wire.h>
#include "servo-profile.h"

// Physical channels: R1 R2 L1 L2 R3 R4 L3 L4. No OE connection.
constexpr uint8_t PCA_ADDRESS = 0x40;
constexpr uint8_t PCA_PRESCALE = 121;
bool pcaReady = false;
uint32_t pcaBusHz = 100000;
uint32_t pcaBatchCount = 0, pcaBatchFaults = 0, pcaBatchLastUs = 0, pcaBatchMaxUs = 0;
// Probe while stopped. No live clock switching on an ambiguous motor write.
void pcaSetBus(uint32_t hz) { Wire.setClock(hz); pcaBusHz = hz; }
bool motionStopped = true;
bool motionRunning = false;
int lastServoUs[8] = {0}; // Commanded pulses, not measured joint positions.
// Per-physical-channel calibration: update after measuring each servo.
const ServoProfile* servoProfile = SESAME_SERVO_MODE == 180 ? &SERVO_180 : &SERVO_270;
int trimUs[8] = {0};
bool reversed[8] = {false};

int logicalAngleToUs(int channel, int angle) {
  return limitedAngleToUs(*servoProfile, angle, trimUs[channel], reversed[channel]);
}

bool pcaWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(PCA_ADDRESS); Wire.write(reg); Wire.write(value);
  return Wire.endTransmission() == 0;
}

int pcaRead(uint8_t reg) {
  Wire.beginTransmission(PCA_ADDRESS); Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom(PCA_ADDRESS, uint8_t(1)) != 1) return -1;
  return Wire.read();
}

bool disableServos() {
  motionStopped = true;
  bool ok = pcaWrite(0xFD, 0x10);
  if (!ok) pcaReady = false;
  return ok;
}

bool beginServos() {
  bool ok = disableServos();
  ok = ok && pcaWrite(0x00, 0x30) && pcaWrite(0xFE, PCA_PRESCALE) && pcaWrite(0x01, 4);
  ok = ok && pcaWrite(0xFA, 0) && pcaWrite(0xFB, 0);
  for (int ch=0; ch<16 && ok; ++ch) {
    ok = pcaWrite(6+4*ch, 0) && pcaWrite(7+4*ch, 0) &&
         pcaWrite(8+4*ch, 0) && pcaWrite(9+4*ch, 0x10);
  }
  ok = ok && pcaWrite(0, 0x20);
  delay(1);
  // RESTART can remain set after MCU-only resets; check AI/SLEEP, not all bits.
  int mode = pcaRead(0);
  int prescale = pcaRead(0xFE);
  Serial.printf("PCA INIT writes=%d mode=%d prescale=%d\n", ok, mode, prescale);
  pcaReady = ok && prescale == PCA_PRESCALE && mode >= 0 && (mode & 0x30) == 0x20;
  return pcaReady;
}

bool writeServoPulse(uint8_t channel, int us) {
  if (!pcaReady || motionStopped || channel >= 8) return false;
  uint16_t ticks = (us * 25UL + 61) / 122;
  Wire.beginTransmission(PCA_ADDRESS); Wire.write(uint8_t(6+4*channel));
  Wire.write(uint8_t(0)); Wire.write(uint8_t(0));
  Wire.write(uint8_t(ticks)); Wire.write(uint8_t(ticks >> 8));
  int writeResult = Wire.endTransmission();
  int low = pcaRead(8+4*channel);
  int high = pcaRead(9+4*channel);
  bool ok = writeResult == 0 && low == (ticks & 255) && high == (ticks >> 8);
  if (!ok) {
    bool disabled = disableServos(); pcaReady = false;
    Serial.printf("PCA ERROR CH%d: write=%d expected=%u read=%d,%d outputs_off_write=%d\n",
                  channel, writeResult, ticks, low, high, disabled);
    Serial.println("Command failed; next explicit servo command will retry initialization.");
    return false;
  }
  lastServoUs[channel] = us;
  return true;
}

// One STOP updates the contiguous 8-channel register bank. Full readback before ACK.
bool writeServoBank(const int (&us)[8]) {
  if (!pcaReady || motionStopped) return false;
  uint32_t start = micros();
  uint8_t bytes[32] = {};
  for (int i=0; i<8; ++i) {
    const uint16_t ticks = (us[i] * 25UL + 61) / 122;
    bytes[4*i+2] = uint8_t(ticks); bytes[4*i+3] = uint8_t(ticks >> 8);
  }
  // SSD1306 can restore Wire to 100kHz after its own transfer.
  Wire.setClock(pcaBusHz);
  Wire.beginTransmission(PCA_ADDRESS);
  size_t n = Wire.write(uint8_t(6)); n += Wire.write(bytes, sizeof(bytes));
  int rc = Wire.endTransmission();
  bool ok = n == 33 && rc == 0;
  if (ok) {
    Wire.beginTransmission(PCA_ADDRESS); Wire.write(uint8_t(6));
    ok = Wire.endTransmission(false) == 0;
    if (ok) {
      size_t got = Wire.requestFrom(PCA_ADDRESS, uint8_t(sizeof(bytes)));
      ok = got == sizeof(bytes);
      for (size_t i=0; i<got; ++i) {
        int v = Wire.read();
        if (i >= sizeof(bytes) || v != bytes[i]) ok = false;
      }
    }
  }
  pcaBatchLastUs = uint32_t(micros()-start);
  if (pcaBatchLastUs > pcaBatchMaxUs) pcaBatchMaxUs = pcaBatchLastUs;
  if (!ok) {
    ++pcaBatchFaults;
    // An uncertain/partial write is NOT retried in motion.
    disableServos(); pcaReady = false;
    return false;
  }
  memcpy(lastServoUs, us, sizeof(lastServoUs)); ++pcaBatchCount;
  return true;
}
