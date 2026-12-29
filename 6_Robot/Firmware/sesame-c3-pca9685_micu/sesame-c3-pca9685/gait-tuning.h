#pragma once
// 꽥꽥이: 걸음 튜닝 (공 몰기용 종종걸음)
//
// 원본 걷기/회전 시퀀스(movement-sequences.h)는 그대로 두고, 걷기·회전 중에 setServoAngle()로 들어오는 각도를
// 서기 자세 각도 쪽으로 비율만큼 당깁니다.
//   보폭(stride)  : 엉덩이 R1 R2 L1 L2 의 흔드는 폭 (전진/후진)
//   회전(turn)    : 엉덩이 흔드는 폭 (좌/우 회전)
//   발 들기(lift) : 발 R3 R4 L3 L4 를 드는 높이 (모든 걸음)
// 100% = 원본 그대로. 값과 속도 설정(frameDelay/walkCycles/motorCurrentDelay)은 NVS "gait"에 저장되어 재부팅 후 유지.
//
// 이 파일은 sesame-c3-pca9685.ino 의 frameDelay/walkCycles/motorCurrentDelay 선언 뒤에서 include됩니다.
#include <Preferences.h>

int strideScale = 100;  // %
int liftScale = 100;    // %
int turnScale = 100;    // %
int runtimeSpeedPct = 100;  // /cmd speed, RAM only (persistent gait settings are untouched)
const int GAIT_SCALE_MIN = 20, GAIT_SCALE_MAX = 100;

// 서기 자세(runStandPose)의 각도. 발은 출력 제한(10~170도)을 반영한 실제 위치를 기준으로 삼음.
// 물리 채널 순서: R1 R2 L1 L2 R3 R4 L3 L4
const int GAIT_NEUTRAL[8] = {135, 45, 45, 135, 170, 10, 10, 170};

// 걷기/회전 중이면 비율을 적용한 각도, 아니면 그대로
int gaitAdjust(uint8_t ch, int angle) {
  bool walk = (currentCommand == "forward" || currentCommand == "backward");
  bool turn = (currentCommand == "left" || currentCommand == "right");
  if ((!walk && !turn) || ch >= 8) return angle;
  int basePct = (ch < 4) ? (walk ? strideScale : turnScale) : liftScale;
  // Keep at least 60% foot lift to prevent slow steps from dragging; speed mainly
  // changes hip excursion and therefore distance travelled per cycle.
  int runtimePct = (ch < 4) ? runtimeSpeedPct : max(runtimeSpeedPct, 60);
  int pct = basePct * runtimePct / 100;
  if (pct >= 100) return angle;
  int clamped = constrain(angle, 10, 170);  // 원본도 출력 단계에서 10~170으로 제한되므로 같은 기준에서 축소
  return GAIT_NEUTRAL[ch] + (clamped - GAIT_NEUTRAL[ch]) * pct / 100;
}

void gaitClamp() {
  strideScale = constrain(strideScale, GAIT_SCALE_MIN, GAIT_SCALE_MAX);
  liftScale = constrain(liftScale, GAIT_SCALE_MIN, GAIT_SCALE_MAX);
  turnScale = constrain(turnScale, GAIT_SCALE_MIN, GAIT_SCALE_MAX);
  runtimeSpeedPct = constrain(runtimeSpeedPct, 10, 100);
  frameDelay = constrain(frameDelay, 10, 5000);
  walkCycles = constrain(walkCycles, 1, 100);
  motorCurrentDelay = constrain(motorCurrentDelay, 0, 500);
}

void gaitLoad() {
  Preferences p;
  if (!p.begin("gait", true)) return;  // 저장한 적 없으면 펌웨어 기본값 유지
  strideScale = p.getInt("stride", strideScale);
  liftScale = p.getInt("lift", liftScale);
  turnScale = p.getInt("turn", turnScale);
  frameDelay = p.getInt("frame", frameDelay);
  walkCycles = p.getInt("cycles", walkCycles);
  motorCurrentDelay = p.getInt("mcd", motorCurrentDelay);
  p.end();
  gaitClamp();
}

bool gaitSave() {
  Preferences p;
  if (!p.begin("gait", false)) return false;
  p.putInt("stride", strideScale);
  p.putInt("lift", liftScale);
  p.putInt("turn", turnScale);
  p.putInt("frame", frameDelay);
  p.putInt("cycles", walkCycles);
  p.putInt("mcd", motorCurrentDelay);
  p.end();
  return true;
}

void gaitResetDefaults() {
  Preferences p;
  if (p.begin("gait", false)) { p.clear(); p.end(); }
  strideScale = liftScale = turnScale = 100;
  frameDelay = 100; walkCycles = 10; motorCurrentDelay = 20;
}

void gaitPrint() {
  Serial.printf("GAIT stride=%d%% lift=%d%% turn=%d%% runtime=%d%% frameDelay=%d walkCycles=%d motorCurrentDelay=%d cycle_ms=%d\n",
                strideScale, liftScale, turnScale, runtimeSpeedPct, frameDelay, walkCycles, motorCurrentDelay,
                6 * frameDelay + 16 * motorCurrentDelay);
}

// 시리얼: gait | gait <stride> <lift> [turn] | gait reset
bool handleGaitSerial(const char* cmd) {
  if (strcmp(cmd, "gait") == 0) { gaitPrint(); return true; }
  if (strcmp(cmd, "gait reset") == 0) { gaitResetDefaults(); Serial.println("OK gait reset"); gaitPrint(); return true; }
  if (strncmp(cmd, "gait ", 5) != 0) return false;
  int s, l, t = -1;
  int n = sscanf(cmd + 5, "%d %d %d", &s, &l, &t);
  if (n < 2) { Serial.println("gait | gait <stride%> <lift%> [turn%] | gait reset"); return true; }
  strideScale = s; liftScale = l;
  if (n == 3) turnScale = t;
  gaitClamp();
  Serial.println(gaitSave() ? "OK gait saved" : "ERROR NVS save failed");
  gaitPrint();
  return true;
}
