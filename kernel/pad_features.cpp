// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/pad_features.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace mariachii::kernel::pad {
namespace {
constexpr float tau = 6.28318530718f;
float Finite(float v, float limit) { return std::isfinite(v) ? std::clamp(v, -limit, limit) : 0.f; }
Quat Relative(const Quat& q, const Quat& a) {
    const auto [x, y, z, w] = q;
    const auto [i, j, k, r] = a;
    return {r * x - i * w - j * z + k * y, r * y - j * w - k * x + i * z, r * z - k * w - i * y + j * x,
            r * w + i * x + j * y + k * z};
}
Vec3 Rotate(const Quat& q, Vec3 v) {
    const auto [x, y, z, w] = q;
    const auto [a, b, c] = v;
    const float i = 2 * (y * c - z * b), j = 2 * (z * a - x * c), k = 2 * (x * b - y * a);
    return {a + w * i + y * k - z * j, b + w * j + z * i - x * k, c + w * k + x * j - y * i};
}
uint64_t Duration(uint64_t now, uint64_t last) {
    return now > last && last ? std::min<uint64_t>(now - last, 100000000) : last ? 0 : 16666667;
}
template <typename T> void Put(uint8_t* dst, T value) { std::memcpy(dst, &value, sizeof(value)); }

// The guest compares the sampling number before and after reading each entry.
template <typename T> void Push(uint8_t* base, uint64_t timestamp, uint64_t number, const T& value) {
    constexpr uint64_t capacity = 17;
    uint64_t head = number % capacity;
    uint8_t* dst = base + 0x20 + head * (sizeof(T) + 8);
    auto* guard = reinterpret_cast<uint64_t*>(dst);
    __atomic_store_n(guard, (number << 1) | 1, __ATOMIC_RELAXED);
    std::atomic_thread_fence(std::memory_order_release);
    Put(dst + 8, value);
    __atomic_store_n(guard, number << 1, __ATOMIC_RELEASE);
    Put(base, timestamp);
    Put(base + 8, capacity);
    Put(base + 16, head);
    Put(base + 24, std::min(number, capacity - 1));
}
} // namespace

bool Motion::ReadOrientation(const Sample& s, Quat& q) {
    float norm = 0;
    for (float f : s.quaternion) norm += f * f;
    if (!std::isfinite(norm) || norm < .25f || norm > 2.25f) return false;
    // Change of basis from right/up/towards player to right/forward/up.
    float inv = 1.f / std::sqrt(norm);
    q = {s.quaternion[0] * inv, -s.quaternion[2] * inv, s.quaternion[1] * inv, s.quaternion[3] * inv};
    return true;
}
float Motion::Tilt(const Sample& pad, const Quat& neutral) {
    Quat q{};
    if (!ReadOrientation(pad, q)) return 0;
    auto v = Rotate(Relative(q, neutral), {1, 0, 0});
    return std::atan2(-v[2], std::hypot(v[0], v[1])) * (360.f / tau);
}
MotionState Motion::Update(const Sample& pad, const Preferences& s, uint64_t now, uint64_t number, bool shake) {
    MotionState out;
    out.delta_ns = Duration(now, last_ns_);
    last_ns_ = now;
    out.number = number;
    Quat q{};
    if (s.gyro && ReadOrientation(pad, q)) {
        const auto orientation = Relative(q, s.neutral);
        const auto& a = pad.acceleration;
        const auto& v = pad.angular_velocity;
        const float gain = float(s.gyro) / 100.f / tau;
        out.acceleration = {-Finite(a[0], 16), Finite(a[2], 16), -Finite(a[1], 16)};
        out.velocity = {Finite(v[0], 40) * gain, -Finite(v[2], 40) * gain, Finite(v[1], 40) * gain};
        for (int i = 0; i < 3; ++i) {
            Vec3 axis{};
            axis[i] = 1;
            const auto dir = Rotate(orientation, axis);
            std::copy(dir.begin(), dir.end(), out.direction.begin() + 3 * i);
        }
    }
    constexpr uint32_t keys[]{0, 2, 4, 0x1000};
    bool held = shake && (pad.buttons & keys[s.shake]) != 0;
    if (held && !shaking_) shake_at_ = now;
    shaking_ = held;
    if (shake_at_ && now >= shake_at_ && now - shake_at_ < 135000000) {
        const float wave = float(now - shake_at_) / 135000000;
        out.acceleration[0] += wave < .25f ? 2.3f : wave < .75f ? -2.3f : 2.3f;
        out.velocity[1] += wave < .5f ? .9f : -.9f;
    }
    resting_ = true;
    for (int i = 0; i < 3; ++i) {
        turns_[i] += out.velocity[i] * (out.delta_ns * 1.e-9f);
        resting_ &= std::abs(out.velocity[i]) < .008f;
    }
    out.turns = turns_;
    return out;
}

void Motor::Connect(int handle) {
    if (handle_ >= 0) Detach();
    handle_ = handle;
    ready_ = handle >= 0;
#ifndef MARIACHII_HOST_BUILD
    if (ready_) ready_ = scePadSetVibrationMode(handle, 2) == 0;
#endif
}

bool Motor::Send(Levels levels) {
    if (!ready_) return false;
    if (levels == last_) return true;
#ifndef MARIACHII_HOST_BUILD
    if (scePadSetVibration(handle_, &levels) != 0) return false;
#endif
    last_ = levels;
    return true;
}

bool Motor::Write(unsigned side, Vibration v, uint64_t now) {
    if (side >= 2 || !std::isfinite(v.low) || !std::isfinite(v.high) || !std::isfinite(v.low_hz) ||
        !std::isfinite(v.high_hz) || !ready_)
        return false;
    v.low = std::clamp(v.low, 0.f, 1.f);
    v.high = std::clamp(v.high, 0.f, 1.f);
    v.low_hz = std::clamp(v.low_hz, 0.f, 1250.f);
    v.high_hz = std::clamp(v.high_hz, 0.f, 1250.f);
    channels_[side] = v;
    expires_[side] = now + 500;
    return true;
}

void Motor::Tick(uint64_t now, int strength) {
    float low = 0, high = 0;
    auto channel = [&](float amplitude, float hz) {
        float mix = std::clamp((hz - 140.f) / 180.f, 0.f, 1.f);
        low = std::max(low, amplitude * (1 - mix));
        high = std::max(high, amplitude * mix);
    };
    for (int i = 0; i < 2; ++i) {
        if (now >= expires_[i]) channels_[i] = {};
        const auto& v = channels_[i];
        channel(v.low, v.low_hz);
        channel(v.high, v.high_hz);
    }
    float scale = std::clamp(strength, 0, 100) * 2.55f;
    Send({uint8_t(low * scale + .5f), uint8_t(high * scale + .5f)});
}
bool Motor::Test(uint64_t now, int strength) {
    Stop();
    if (!strength || !Write(0, {.9f, 120, .72f, 320}, now)) return false;
    expires_[0] = now + 245;
    Tick(now, strength);
    return last_ != Levels{};
}
void Motor::Stop() {
    for (auto& v : channels_) v = {};
    expires_[0] = expires_[1] = 0;
    Send({});
}
void Motor::Detach() {
    Stop();
#ifndef MARIACHII_HOST_BUILD
    if (ready_) scePadSetVibrationMode(handle_, 1);
#endif
    ready_ = false;
    handle_ = -1;
    last_ = {};
}

int Pads::Index(uint32_t handle) {
    unsigned style = handle & 255, id = (handle >> 8) & 255, index = (handle >> 16) & 255;
    if (style < 3 || style > 7 || (handle >> 24) != 0 || index > 1) return -1;
    return id < 8 ? int(id) : id == 0x20 || id == 0x10 ? 0 : -1;
}
void Pads::Track(const platform::MultiPadSet& pads, uint64_t ms) {
    for (unsigned i = 0; i < platform::kMaxControllers; ++i) {
        const auto& slot = pads.Slot(i);
        if (attached_[i] && (!slot.connected || handles_[i] != slot.handle)) {
            motors[i].Detach();
            attached_[i] = false;
            sensor[i] = false;
            motion[i] = {};
            disabled[i] = 0;
        }
        if (slot.connected && !attached_[i]) {
            attached_[i] = true;
            handles_[i] = slot.handle;
            motors[i].Connect(slot.handle);
#ifndef MARIACHII_HOST_BUILD
            sensor[i] = scePadSetMotionSensorState(slot.handle, true) == 0;
            if (sensor[i]) scePadSetTiltCorrectionState(slot.handle, true);
#else
            sensor[i] = true;
#endif
        }
        if (attached_[i]) motors[i].Tick(ms, settings.rumble);
    }
}
static bool SameController(const platform::PadSlot& a, const platform::PadSlot& b) {
    return a.user_id == b.user_id && a.port_type == b.port_type && a.index == b.index && a.handle == b.handle;
}

bool Pads::ShortcutOwnerChanged(const platform::MultiPadSet& pads) {
    // The selected controller can change without an all-disconnected sample.
    for (unsigned i = 0; i < platform::kMaxControllers; ++i) {
        const auto& slot = pads.Slot(i);
        if (!slot.connected) continue;
        const bool changed = shortcut_owner_.connected && !SameController(slot, shortcut_owner_);
        shortcut_owner_ = slot;
        return changed;
    }
    shortcut_owner_ = {};
    return false;
}

unsigned Pads::MenuController(const platform::MultiPadSet& pads) {
    for (unsigned i = 0; i < platform::kMaxControllers; ++i) {
        const auto& slot = pads.Slot(i);
        if (!slot.connected) continue;
        if (!menu_owner_.connected) menu_owner_ = slot;
        if (SameController(slot, menu_owner_)) return i;
    }
    // Report at least one disconnect before another user can take over.
    // Menu::Tick then cancels holds and requires a fresh neutral sample.
    menu_owner_ = {};
    return platform::kMaxControllers;
}

void Pads::EndMenu() {
    if (menu_owner_.connected) release_owner_ = menu_owner_;
    menu_owner_ = {};
}

void Pads::MaskHeldMenuInput(const platform::MultiPadSet& pads, platform::PadSample* samples) {
    // The controller that closed the menu may no longer be the first one
    // connected. Keep its selecting buttons local until a neutral sample.
    if (!release_owner_.connected) return;
    for (unsigned i = 0; i < platform::kMaxControllers; ++i) {
        const auto& slot = pads.Slot(i);
        if (!slot.connected || !SameController(slot, release_owner_)) continue;
        auto& s = samples[i];
        if (s.buttons || s.l2 > 45 || s.r2 > 45 || s.touch_count) {
            s = platform::NeutralPadSample();
            return;
        }
        break;
    }
    release_owner_ = {};
}

void Pads::Quiet() {
    for (auto& m : motors) m.Stop();
    for (auto& m : motion) m.ResetTime();
    pointer.ResetContacts();
}
void Pads::Close() {
    for (unsigned i = 0; i < platform::kMaxControllers; ++i) {
        motors[i].Detach();
#ifndef MARIACHII_HOST_BUILD
        if (sensor[i]) scePadSetMotionSensorState(handles_[i], false);
#endif
    }
    *this = {};
}

namespace {
struct FingerState {
    uint64_t delta;
    uint32_t flags, id, x, y, width, height, rotation, reserved;
};
struct PanelState {
    uint64_t number;
    uint32_t count, reserved;
    FingerState touches[16];
};
struct MouseState {
    uint64_t number;
    int32_t x, y, dx, dy, horizontal, vertical;
    uint32_t buttons, flags;
};
struct NativeState {
    uint64_t delta, number;
    int32_t x, y, width, height, wheel;
    uint32_t reserved, buttons, flags, pad;
    int32_t dx, dy;
    uint8_t tail[52];
};
static_assert(sizeof(PanelState) == 0x290 && sizeof(MouseState) == 0x28 && sizeof(NativeState) == 0x70);
uint32_t Groups(const uint8_t* config, uint32_t buttons, unsigned n) {
    uint32_t result = 0;
    for (unsigned i = 0; i < n; ++i)
        if ((buttons & (1u << i)) && config[i] >= 1 && config[i] <= 5) result |= 1u << (config[i] - 1);
    return result;
}
} // namespace

void Pointer::SetSize(int w, int h) {
    width_ = std::clamp(w, 1, 65536);
    height_ = std::clamp(h, 1, 65536);
    SetArea(0, 0, width_ - 1, height_ - 1);
}
void Pointer::Register(uint32_t handle, int w, int h) {
    transfer_ = handle;
    SetSize(w, h);
    for (auto& d : devices_) d = {width_ / 2, height_ / 2, true, 0};
}
void Pointer::SetArea(int x, int y, int right, int bottom) {
    x0_ = std::clamp(x, 0, width_ - 1);
    y0_ = std::clamp(y, 0, height_ - 1);
    x1_ = std::clamp(right, x0_, width_ - 1);
    y1_ = std::clamp(bottom, y0_, height_ - 1);
    for (auto& d : devices_) {
        d.x = std::clamp(d.x, x0_, x1_);
        d.y = std::clamp(d.y, y0_, y1_);
    }
}
void Pointer::SetPosition(uint64_t handle, int x, int y) {
    for (int i = 0; i < 3; ++i)
        if (kHandles[i] == handle) {
            devices_[i].x = std::clamp(x, x0_, x1_);
            devices_[i].y = std::clamp(y, y0_, y1_);
        }
}
void Pointer::Enable(uint64_t handle, bool enable) {
    for (int i = 0; i < 3; ++i)
        if (kHandles[i] == handle) devices_[i].enabled = enable;
}
void Pointer::SetButtons(bool standard, const uint8_t* config) {
    if (standard)
        std::memcpy(standard_, config, sizeof(standard_));
    else
        std::memcpy(right_, config, sizeof(right_));
}
void Pointer::ResetContacts() {
    count_ = 0;
    mode_ = Touch::Off;
    last_ns_ = 0;
}

void Pointer::Publish(uint8_t* memory, uint64_t now, uint64_t dt, int dx, int dy, bool moving, bool active,
                      uint32_t buttons, uint64_t guest) {
    // Revision 1: one handle, history ring and descriptor per pointer.
    constexpr uint32_t types[]{4, 8, 1};
    constexpr uint8_t masks[]{7, 9, 0, 1, 2, 3, 5, 10};
    uint32_t raw = 0;
    for (int i = 0; i < 8; ++i)
        if (guest & (1ull << masks[i])) raw |= 1u << i;
    auto right = Groups(right_, raw, 8) | buttons;
    auto mouse = Groups(standard_, buttons, 5);
    const uint32_t values[]{right, mouse, ((sources_ & 4) ? right : 0) | ((sources_ & 8) ? mouse : 0)};
    for (unsigned i = 0; i < 3; ++i) {
        auto& dev = devices_[i];
        auto* handle = memory + i * 16;
        auto* info = memory + 0x8c40 + i * 28;
        const bool present = active && (i != 2 || (sources_ & 12));
        if (!present) {
            __atomic_store_n(handle + 8, 0, __ATOMIC_RELEASE);
            dev.number = 0;
            continue;
        }
        const int mx = dev.enabled ? dx : 0, my = dev.enabled ? dy : 0;
        dev.x = std::clamp(dev.x + mx, x0_, x1_);
        dev.y = std::clamp(dev.y + my, y0_, y1_);
        NativeState state{};
        state.delta = dt;
        state.number = ++dev.number;
        state.x = dev.x;
        state.y = dev.y;
        state.width = width_;
        state.height = height_;
        state.dx = mx;
        state.dy = my;
        state.buttons = values[i];
        state.flags = (dev.enabled ? 1u : 0u) | (moving && dev.enabled ? 2u : 0u);
        Push(memory + 0x220 + i * 0x818, now, dev.number, state);
        Put(info, types[i]);
        info[4] = 1;
        Put(info + 8, uint32_t(0));
        info[12] = i == 0;
        info[16] = dev.enabled;
        Put(handle, kHandles[i]);
        __atomic_store_n(handle + 8, 1, __ATOMIC_RELEASE);
    }
}

void Pointer::Update(const Sample& s, Touch mode, uint64_t now, uint8_t* hid, bool legacy_mouse, uint8_t* transfer,
                     uint64_t guest) {
    const auto dt = Duration(now, last_ns_);
    last_ns_ = now;
    ++samples_;
    if (!s.connected) mode = Touch::Off;
    const int n = mode == Touch::Off ? 0 : std::min(2, int(s.touch_count));
    Finger fi[2]{};
    int dx = 0, dy = 0;
    PanelState panel{};
    panel.number = samples_;
    auto emit = [&](const Finger& f, uint32_t flags) {
        auto& point = panel.touches[panel.count++];
        point = {dt, flags, f.id, f.x * 1279 / 1919, f.y * 719 / 1079, 12, 12, 0, 0};
    };
    for (int i = 0; i < n; ++i) {
        const auto& t = s.touches[i];
        fi[i] = {t.id, std::min(1919u, unsigned(t.x)), std::min(1079u, unsigned(t.y))};
        bool previous = false;
        for (int j = 0; j < count_ && mode == mode_; ++j) {
            if (contacts_[j].id != t.id) continue;
            previous = true;
            if (i == 0 && mode == Touch::Mouse) {
                dx = int(fi[i].x) - int(contacts_[j].x);
                dy = int(fi[i].y) - int(contacts_[j].y);
            }
        }
        if (mode == Touch::Screen) emit(fi[i], previous ? 0u : 1u);
    }
    if (mode_ == Touch::Screen)
        for (int j = 0; j < count_; ++j) {
            bool found = false;
            for (int i = 0; i < n && mode == Touch::Screen; ++i) found |= fi[i].id == contacts_[j].id;
            if (!found) emit(contacts_[j], 2);
        }
    count_ = n;
    mode_ = mode;
    std::copy_n(fi, 2, contacts_);
    const bool mouse = mode == Touch::Mouse;
    const uint32_t buttons = mouse && (s.buttons & ui::PadMap::touch) ? (n > 1 ? 2u : 1u) : 0;
    mouse_x_ = std::clamp(mouse_x_ + dx, 0, 1279);
    mouse_y_ = std::clamp(mouse_y_ + dy, 0, 719);
    if (hid) {
        Push(hid + 0x400, now, samples_, panel);
        MouseState ms{samples_, mouse_x_, mouse_y_, dx, dy, 0, 0, buttons, mouse ? 3u : 0u};
        Push(hid + 0x3400, now, samples_, ms);
        if (!legacy_mouse && !mouse) Put(hid + 0x3418, uint64_t(0));
    }
    if (transfer_ && transfer) Publish(transfer, now, dt, dx, dy, n > 0, mouse, buttons, guest);
}

void Pads::Vibrate(uint32_t h, const void* bytes, uint64_t ms) {
    auto i = Index(h);
    if (!permitted || i < 0 || !bytes) return;
    Vibration v{};
    std::memcpy(static_cast<void*>(&v), bytes, sizeof(v));
    motors[i].Write((h >> 16) & 255, v, ms);
}

unsigned Pads::Command(uint32_t cmd, const uint32_t* a, uint64_t ms, uint32_t* out) {
    // The resource user ID precedes the 64-bit pointer handle.
    auto handle = [&] { return uint64_t(a[4]) | (uint64_t(a[5]) << 32); };
    switch (cmd) {
    case 66:
    case 67: {
        int i = Index(a[0] & 0xffff);
        unsigned side = (a[0] >> 16) & 255;
        if (i >= 0 && side <= 2) {
            const unsigned mask = side == 2 ? 3 : 1u << side;
            if (cmd == 67)
                disabled[i] |= mask;
            else
                disabled[i] &= ~mask;
        }
        break;
    }
    case 68:
        out[0] = fusion;
        return 1;
    case 69:
        fusion = (a[0] & 1) != 0;
        break;
    case 70: { // SetSixAxisSensorFusionParameters(handle, param1, param2, aruid)
        const int i = Index(a[0] & 0xffffu);
        if (i >= 0 && i < int(platform::kMaxControllers)) {
            float p1 = 0.03f, p2 = 0.4f;
            std::memcpy(&p1, &a[1], 4);
            std::memcpy(&p2, &a[2], 4);
            fusion_param1[i] = std::isfinite(p1) ? p1 : 0.03f;
            fusion_param2[i] = std::isfinite(p2) ? p2 : 0.4f;
        }
        break;
    }
    case 71: { // GetSixAxisSensorFusionParameters(handle, aruid) -> (param1, param2)
        const int i = Index(a[0] & 0xffffu);
        const float p1 = (i >= 0 && i < int(platform::kMaxControllers)) ? fusion_param1[i] : 0.03f;
        const float p2 = (i >= 0 && i < int(platform::kMaxControllers)) ? fusion_param2[i] : 0.4f;
        std::memcpy(&out[0], &p1, 4);
        std::memcpy(&out[1], &p2, 4);
        return 2;
    }
    case 72: { // ResetSixAxisSensorFusionParameters(handle, aruid)
        const int i = Index(a[0] & 0xffffu);
        if (i >= 0 && i < int(platform::kMaxControllers)) {
            fusion_param1[i] = 0.03f;
            fusion_param2[i] = 0.4f;
        }
        fusion = true;
        break;
    }
    case 79: { // SetGyroscopeZeroDriftMode(handle, mode, aruid)
        const int i = Index(a[0] & 0xffffu);
        if (i >= 0 && i < int(platform::kMaxControllers)) {
            drift_mode[i] = (a[1] <= 2u) ? a[1] : 1u;
        }
        break;
    }
    case 80: { // GetGyroscopeZeroDriftMode(handle, aruid) -> mode
        const int i = Index(a[0] & 0xffffu);
        out[0] = (i >= 0 && i < int(platform::kMaxControllers)) ? drift_mode[i] : 1u;
        return 1;
    }
    case 81: { // ResetGyroscopeZeroDriftMode(handle, aruid)
        const int i = Index(a[0] & 0xffffu);
        if (i >= 0 && i < int(platform::kMaxControllers)) {
            drift_mode[i] = 1u;
        }
        break;
    }
    case 82: {
        int i = Index(a[0] & 0xffff);
        out[0] = i < 0 || motion[i].AtRest();
        return 1;
    }
    case 200:
        out[0] = 1;
        out[1] = ((a[0] >> 16) & 255) == 1 ? 2 : 1;
        return 2;
    case 201:
        Vibrate(a[0], a + 1, ms);
        break;
    case 202: {
        const auto i = Index(a[0]);
        const auto v = i >= 0 ? motors[i].Read((a[0] >> 16) & 255) : Vibration{};
        std::memcpy(out, &v, sizeof(v));
        return 4;
    }
    case 204:
        permitted = (a[0] & 1) != 0;
        if (!permitted)
            for (auto& m : motors) m.Stop();
        break;
    case 205:
        out[0] = permitted && settings.rumble > 0;
        return 1;
    case 211:
    case 220: {
        auto i = Index(a[0]);
        out[0] = i >= 0 && motors[i].Available();
        return 1;
    }
    case 213:
        Vibrate(Index(a[1]) >= 0 ? a[1] : a[0], a + 2, ms);
        break;
    case 3131:
        pointer = Pointer{};
        break;
    case 3132:
        pointer.SetSize(a[0], a[1]);
        break;
    case 3133:
        out[0] = pointer.Width();
        out[1] = pointer.Height();
        return 2;
    case 3134:
        pointer.SetArea(a[0], a[1], a[2], a[3]);
        break;
    case 3137:
    case 3143:
        pointer.SetButtons(cmd == 3143, reinterpret_cast<const uint8_t*>(a));
        break;
    case 3138:
        pointer.SetSources(a[0]);
        break;
    case 3140:
        pointer.SetPosition(handle(), a[0], a[1]);
        break;
    case 3141:
        pointer.Enable(handle(), a[0] & 1);
        break;
    case 3142: {
        float f[4]{};
        std::memcpy(f, a, sizeof(f));
        for (auto& v : f) v = Finite(v, 1.f);
        pointer.SetArea(int(f[0] * pointer.Width()), int(f[1] * pointer.Height()), int(f[2] * pointer.Width()),
                        int(f[3] * pointer.Height()));
        break;
    }
    }
    return 0;
}
} // namespace mariachii::kernel::pad
