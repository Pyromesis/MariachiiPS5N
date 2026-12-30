// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "platform/ps5/pad_state.h"
#include "ui/quick_menu.h"

namespace mariachii::kernel::pad {
using Sample = platform::PadSample;
using Preferences = ui::sol::Preferences;
using Touch = ui::sol::Touch;
using Vec3 = std::array<float, 3>;
using Quat = std::array<float, 4>;

// Wire payload follows the sampling guard in a six-axis ring.
struct MotionState {
    uint64_t delta_ns = 16666667, number = 0;
    Vec3 acceleration{0, 0, -1}, velocity{}, turns{};
    std::array<float, 9> direction{1, 0, 0, 0, 1, 0, 0, 0, 1};
    uint32_t attributes = 1, reserved = 0;
};
static_assert(sizeof(MotionState) == 0x60);

class Motion {
public:
    static bool ReadOrientation(const Sample& pad, Quat& out);
    static float Tilt(const Sample& pad, const Quat& neutral);
    MotionState Update(const Sample& pad, const Preferences& settings, uint64_t now_ns, uint64_t number,
                       bool allow_shake);
    void ResetTime() { last_ns_ = shake_at_ = 0; }
    bool AtRest() const { return resting_; }

private:
    Vec3 turns_{};
    bool shaking_ = false, resting_ = true;
    uint64_t last_ns_ = 0, shake_at_ = 0;
};

struct Vibration {
    float low = 0, low_hz = 160, high = 0, high_hz = 320;
};
static_assert(sizeof(Vibration) == 16);
struct Levels {
    uint8_t large = 0, small = 0;
    bool operator==(const Levels&) const = default;
};
static_assert(sizeof(Levels) == 2);

class Motor {
public:
    bool Write(unsigned side, Vibration value, uint64_t now_ms);
    Vibration Read(unsigned side) const { return side < 2 ? channels_[side] : Vibration{}; }
    void Tick(uint64_t now_ms, int strength);
    bool Test(uint64_t now_ms, int strength);
    void Stop();
    void Connect(int handle);
    void Detach();
    bool Available() const { return ready_; }
    Levels Output() const { return last_; }

private:
    bool Send(Levels value);
    int handle_ = -1;
    bool ready_ = false;
    Vibration channels_[2]{};
    uint64_t expires_[2]{};
    Levels last_{};
};

// Relative touch movement feeds both the shared desktop mouse ring and
// the native pointer rings owned by the application's transfer memory.
class Pointer {
public:
    static constexpr uint32_t kTransferSize = 0xc000;
    void Update(const Sample&, Touch mode, uint64_t now_ns, uint8_t* hid, bool legacy_mouse, uint8_t* transfer,
                uint64_t guest_buttons);
    void Register(uint32_t handle, int width, int height);
    uint32_t Handle() const { return transfer_; }
    int Width() const { return width_; }
    int Height() const { return height_; }
    void SetSize(int w, int h);
    void SetArea(int x, int y, int right, int bottom);
    void SetPosition(uint64_t handle, int x, int y);
    void Enable(uint64_t handle, bool enabled);
    void SetSources(uint32_t types) { sources_ = types; }
    void SetButtons(bool standard, const uint8_t* config);
    void ResetContacts();
    static constexpr uint64_t kHandles[]{0x10001, 0x10002, 0x10003};

private:
    struct Finger {
        uint32_t id = 0, x = 0, y = 0;
    };
    struct Device {
        int x = 0, y = 0;
        bool enabled = true;
        uint64_t number = 0;
    };
    void Publish(uint8_t* transfer, uint64_t now_ns, uint64_t dt, int dx, int dy, bool tracking, bool active,
                 uint32_t buttons, uint64_t guest);
    uint32_t transfer_ = 0, sources_ = 14;
    int width_ = 1920, height_ = 1080, x0_ = 0, y0_ = 0, x1_ = 1919, y1_ = 1079;
    Device devices_[3]{};
    uint8_t standard_[5]{1, 2, 3, 4, 5}, right_[8]{1, 1, 2, 3, 4, 5, 0, 0};
    uint64_t last_ns_ = 0, samples_ = 0;
    int mouse_x_ = 640, mouse_y_ = 360;
    Finger contacts_[2]{};
    int count_ = 0;
    Touch mode_{};
};

// Standard Horizon IHidServer::GetSixAxisSensorIcInformation (cmd 88) 0xC8-byte IMU spec.
struct SixAxisSensorIcInformation {
    float angular_rate = 2000.0f;
    float gyro_bias_range[6]{-10.0f, -10.0f, -10.0f, 10.0f, 10.0f, 10.0f};
    float gyro_sensitivity_min[9]{
        0.95f, -0.003f, -0.003f,
        -0.003f, 0.95f, -0.003f,
        -0.003f, -0.003f, 0.95f,
    };
    float gyro_sensitivity_max[9]{
        1.05f, 0.003f, 0.003f,
        0.003f, 1.05f, 0.003f,
        0.003f, 0.003f, 1.05f,
    };
    float acceleration_range = 8.0f;
    float accel_bias_range[6]{-0.0612f, -0.0612f, -0.0612f, 0.0612f, 0.0612f, 0.0612f};
    float accel_sensitivity_min[9]{
        0.95f, -0.003f, -0.003f,
        -0.003f, 0.95f, -0.003f,
        -0.003f, -0.003f, 0.95f,
    };
    float accel_sensitivity_max[9]{
        1.05f, 0.003f, 0.003f,
        0.003f, 1.05f, 0.003f,
        0.003f, 0.003f, 1.05f,
    };
};
static_assert(sizeof(SixAxisSensorIcInformation) == 0xC8);

class Pads {
public:
    void Track(const platform::MultiPadSet& set, uint64_t ms);
    bool ShortcutOwnerChanged(const platform::MultiPadSet& set);
    unsigned MenuController(const platform::MultiPadSet& set);
    void EndMenu();
    void MaskHeldMenuInput(const platform::MultiPadSet& set, platform::PadSample* samples);
    unsigned Command(uint32_t id, const uint32_t* args, uint64_t now_ms, uint32_t* out);
    void Vibrate(uint32_t handle, const void* value, uint64_t now_ms);
    void Quiet();
    void Close();
    static int Index(uint32_t handle);
    Motor motors[platform::kMaxControllers]{};
    Motion motion[platform::kMaxControllers]{};
    Pointer pointer{};
    Preferences settings{};
    bool permitted = true;
    bool fusion = true;
    uint8_t disabled[platform::kMaxControllers]{};
    bool sensor[platform::kMaxControllers]{};
    uint32_t drift_mode[platform::kMaxControllers]{1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
    float fusion_param1[platform::kMaxControllers]{0.03f, 0.03f, 0.03f, 0.03f};
    float fusion_param2[platform::kMaxControllers]{0.4f, 0.4f, 0.4f, 0.4f};

private:
    platform::PadSlot shortcut_owner_{};
    platform::PadSlot menu_owner_{};
    platform::PadSlot release_owner_{};
    int handles_[platform::kMaxControllers]{};
    bool attached_[platform::kMaxControllers]{};
};
} // namespace mariachii::kernel::pad
