// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/pad_features.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace mariachii::kernel::pad;
void Check(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "pad: %s\n", why);
        std::exit(1);
    }
}
template <typename T = uint32_t> T Read(const uint8_t* mem, size_t off) {
    T v;
    std::memcpy(&v, mem + off, sizeof(v));
    return v;
}
int main() {
    Pads p;
    Sample s{};
    s.connected = 1;
    s.quaternion[3] = 1;
    s.acceleration[1] = 1;
    s.angular_velocity[0] = 6.283185f;
    auto m = p.motion[0].Update(s, p.settings, 10000000, 1, true);
    Check(m.acceleration[2] == -1 && m.direction[8] == 1 && std::abs(m.velocity[0] - 1) < .0001f,
          "stationary gravity and gyro units");
    s.angular_velocity[2] = std::numeric_limits<float>::infinity();
    m = p.motion[0].Update(s, p.settings, 30000000, 2, true);
    Check(m.delta_ns == 20000000 && m.velocity[1] == 0 && m.turns[0] > .036f, "sensor integration");
    s.quaternion[2] = s.quaternion[3] = .70710678f;
    Check(std::abs(Motion::Tilt(s, p.settings.neutral)) > 89, "tilt");
    Check(Motion::ReadOrientation(s, p.settings.neutral) && std::abs(Motion::Tilt(s, p.settings.neutral)) < .1f,
          "neutral");
    p.settings.gyro = 0;
    p.settings.shake = 1;
    s.buttons = 2;
    m = p.motion[0].Update(s, p.settings, 50000000, 3, true);
    Check(m.acceleration[0] > 2 && m.velocity[0] == 0, "shake");
    m = p.motion[0].Update(s, p.settings, 250000000, 4, true);
    Check(m.acceleration[0] == 0 && p.motion[0].AtRest(), "shake is a pulse");
    uint32_t out[4]{}, a[8]{2, 3};
    p.motors[0].Connect(7);
    Vibration v{1, 110, .5f, 330};
    std::memcpy(a + 2, &v, sizeof(v));
    p.Command(213, a, 50, out);
    p.motors[0].Tick(51, 60);
    Check(p.motors[0].Output() == Levels{153, 77}, "motor scaling");
    p.Vibrate(0x10003, &v, 90);
    p.motors[0].Tick(551, 100);
    Check(p.motors[0].Output().large == 255, "separate actuator lifetimes");
    p.motors[0].Tick(591, 100);
    Check(p.motors[0].Output() == Levels{}, "watchdog");
    v.low = std::numeric_limits<float>::quiet_NaN();
    Check(!p.motors[0].Write(0, v, 777), "bad command");
    Check(p.motors[0].Test(900, 50), "vibration test");
    p.Quiet();
    Check(p.motors[0].Output() == Levels{} && Pads::Index(0xff0003) < 0, "mute and reject invalid device");
    alignas(8) static uint8_t hid[0x40000]{}, native[Pointer::kTransferSize + 16]{};
    s.touch_count = 1;
    s.touches[0] = {1919, 1079, 8, {}};
    p.pointer.Update(s, Touch::Screen, 100, hid, true, native, 0);
    auto finger = 0x400 + 0x20 + 0x298 + 8 + 16;
    Check(Read(hid, finger + 8) == 1 && Read(hid, finger + 16) == 1279 && Read(hid, finger + 20) == 719,
          "touch bounds and down");
    s.touch_count = 0;
    p.pointer.Update(s, Touch::Screen, 200, hid, true, native, 0);
    Check(Read(hid, finger + 0x298 + 8) == 2, "touch up");
    p.pointer.Register(1, 1600, 900);
    s.touch_count = 1;
    s.touches[0] = {200, 201, 3, {}};
    s.buttons = mariachii::ui::PadMap::touch;
    p.pointer.Update(s, Touch::Mouse, 300, hid, true, native, 0);
    s.touches[0].x = 220;
    p.pointer.Update(s, Touch::Mouse, 400, hid, true, native, 0);
    auto mouse = 0x3400 + 32 + 4 * 48 + 8;
    auto ptr = 0x220 + 32 + 2 * 120 + 8;
    Check(Read(hid, mouse + 16) == 20 && Read(hid, mouse + 32) == 1 && (Read(hid, mouse + 36) & 2), "mouse");
    Check(native[8] == 1 && Read(native, 0x8c40) == 4 && Read(native, ptr + 16) == 820 &&
              Read(native, ptr + 52) == 20 && Read(native, ptr + 40) == 1 && Read(native, ptr + 24) == 1600,
          "native transfer pointer");
    for (int i = 0; i < 40; ++i) p.pointer.Update(s, Touch::Mouse, 500 + i, hid, true, native, 0);
    Check(Read(native, 0x220 + 16) == 42 % 17 && Read(native, 0x220 + 24) == 16, "ring wrap");
    p.pointer.Update(s, Touch::Off, 1000, hid, false, native, 0);
    Check(!native[8] && !Read(hid, 0x3418) && !Read(native, Pointer::kTransferSize), "mode off");
    std::puts("Motion, haptics and touch checks passed");
}
