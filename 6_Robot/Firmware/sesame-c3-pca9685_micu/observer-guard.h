#pragma once
#include <stdint.h>
#include <string.h>

namespace observer_usb {
constexpr int STAND[8] = {135,45,45,135,180,0,0,180};
constexpr int NEUTRAL[8] = {135,45,45,135,170,10,10,170};
constexpr uint32_t TTL_MS = 220;
// Bounded recovery grace, not a renewable motor authorization.
constexpr uint32_t HOLD_MS = 1000;
struct HoldWindow {
    bool holding = false;
    uint32_t since = 0;
    bool active() const { return holding; }
    bool expired(uint32_t now) const { return holding && uint32_t(now-since)>=HOLD_MS; }
    bool start(uint32_t now) { if (holding) return false; holding=true; since=now; return true; }
    void clear() { holding=false; }
};

inline bool readNumber(const char*& p, uint32_t& value) {
    if (*p != ' ') return false;
    ++p;
    if (*p < '0' || *p > '9') return false;
    value = 0;
    while (*p >= '0' && *p <= '9') {
        uint32_t digit = *p++ - '0';
        if (value > (UINT32_MAX - digit) / 10) return false;
        value = 10 * value + digit;
    }
    return *p == ' ' || *p == '\0';
}

struct Command {
    uint32_t token = 0;
    uint32_t sequence = 0;
    int angles[8] = {};
};

inline bool parseSet(const char* p, Command& out) {
    uint32_t angle;
    if (!readNumber(p, out.token) || !readNumber(p, out.sequence)) return false;
    for (int i=0; i<8; ++i) {
        if (!readNumber(p, angle) || angle < 10 || angle > 170) return false;
        out.angles[i] = int(angle);
    }
    return *p == '\0';
}

struct Guard {
    uint32_t token = 0, sequence = 0, last_ms = 0;
    int previous[8] = {};
    bool active() const { return token != 0; }
    bool expired(uint32_t now) const { return active() && uint32_t(now - last_ms) >= TTL_MS; }
    void clear() { token = 0; }
    void arm(uint32_t id, uint32_t now) { token = id; sequence = 0; last_ms = now; }
    bool accepts(const Command& c, uint32_t now) const {
        if (!active() || expired(now) || c.token != token || c.sequence != sequence+1 || !c.sequence) return false;
        for (int i=0; i<8; ++i) {
            if (c.angles[i] < 10 || c.angles[i] > 170) return false;
            if (!sequence && c.angles[i] != NEUTRAL[i]) return false;
        }
        return true;
    }
    bool confirms(uint32_t id, uint32_t seq, uint32_t now) const {
        return active() && !expired(now) && id == token && seq != 0 && seq == sequence;
    }
    void applied(const Command& c, uint32_t now) {
        sequence = c.sequence;
        last_ms = now;
        memcpy(previous, c.angles, sizeof(previous));
    }
};
}
