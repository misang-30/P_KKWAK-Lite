#pragma once

// Change this to 270 to select that mode at boot, or pass -DSESAME_SERVO_MODE=270.
#ifndef SESAME_SERVO_MODE
#define SESAME_SERVO_MODE 180
#endif
static_assert(SESAME_SERVO_MODE == 180 || SESAME_SERVO_MODE == 270,
              "SESAME_SERVO_MODE must be 180 or 270");

// 180-degree values are initial calibration defaults, not measured endpoints.
struct ServoProfile {
  int mode;
  int centerUs;
  float lowerUsPerDegree;
  float upperUsPerDegree;
  int minUs;
  int maxUs;
};
constexpr ServoProfile SERVO_180 = {180, 1500, 1000.0f / 90, 1000.0f / 90, 500, 2500};
// Preserve the measured 270-degree servo's central 180-degree working span.
constexpr ServoProfile SERVO_270 = {270, 1695, 1245.0f / 135, 1255.0f / 135, 865, 2532};

constexpr int profileAngleToUs(const ServoProfile& profile, int angle, int trim = 0, bool reverse = false) {
  if (angle < 0) angle = 0;
  if (angle > 180) angle = 180;
  if (reverse) angle = 180 - angle;
  float us = profile.centerUs + trim + (angle - 90) *
             (angle <= 90 ? profile.lowerUsPerDegree : profile.upperUsPerDegree);
  int result = int(us + 0.5f);
  if (result < profile.minUs) result = profile.minUs;
  if (result > profile.maxUs) result = profile.maxUs;
  return result;
}

// Applied to every channel in both modes, after logical subtrim and pulse trim.
constexpr int SERVO_MIN_ANGLE = 10;
constexpr int SERVO_MAX_ANGLE = 170;
constexpr int limitedAngleToUs(const ServoProfile& profile, int angle, int trim = 0, bool reverse = false) {
  if (angle < SERVO_MIN_ANGLE) angle = SERVO_MIN_ANGLE;
  if (angle > SERVO_MAX_ANGLE) angle = SERVO_MAX_ANGLE;
  int us = profileAngleToUs(profile, angle, trim, reverse);
  const int minUs = profileAngleToUs(profile, SERVO_MIN_ANGLE);
  const int maxUs = profileAngleToUs(profile, SERVO_MAX_ANGLE);
  if (us < minUs) us = minUs;
  if (us > maxUs) us = maxUs;
  return us;
}
