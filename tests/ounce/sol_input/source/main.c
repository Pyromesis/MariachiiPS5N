// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT

#include <switch.h>
#include <switch2/services/nmouse.h>
#include <stdio.h>
#include <string.h>

// Validate the public client through its normal HID, transfer memory and domain calls.
static unsigned char memory[HID_NMOUSE_TRANSFER_MEMORY_SIZE] __attribute__((aligned(0x1000)));
static int fail(int line, Result rc) {
    char msg[100];
    snprintf(msg, sizeof(msg), "sol input FAIL line=%d rc=%x", line, rc);
    svcOutputDebugString(msg, strlen(msg));
    return 1;
}
#define CHECK(call) do { Result rc = (call); if (R_FAILED(rc)) return fail(__LINE__, rc); } while (0)
#define REQUIRE(test) do { if (!(test)) return fail(__LINE__, 0); } while (0)

int main(void) {
    const HidNpadIdType id = HidNpadIdType_No1;
    const HidNpadStyleTag style = HidNpadStyleTag_NpadFullKey;
    hidInitializeNpad();
    CHECK(hidSetSupportedNpadStyleSet(style));
    CHECK(hidSetSupportedNpadIdType(&id, 1));
    HidSixAxisSensorHandle sensor;
    CHECK(hidGetSixAxisSensorHandles(&sensor, 1, id, style));
    CHECK(hidStartSixAxisSensor(sensor));
    svcSleepThread(25000000);
    HidSixAxisSensorState imu;
    REQUIRE(hidGetSixAxisSensorStates(sensor, &imu, 1) == 1);
    REQUIRE(imu.sampling_number > 0 && imu.delta_time && (imu.attributes & 1));
    REQUIRE(imu.angular_velocity.x > .49f && imu.angular_velocity.x < .51f);
    REQUIRE(imu.acceleration.z < -.99f && imu.acceleration.z > -1.01f);
    CHECK(hidStopSixAxisSensor(sensor));

    HidVibrationDeviceHandle motors[2];
    CHECK(hidInitializeVibrationDevices(motors, 2, id, style));
    const HidVibrationValue test[2] = {{.125f, 160, .25f, 320}, {.375f, 120, .5f, 360}};
    HidVibrationValue actual;
    CHECK(hidSendVibrationValue(motors[0], &test[0]));
    CHECK(hidGetActualVibrationValue(motors[0], &actual));
    REQUIRE(actual.amp_low == test[0].amp_low && actual.freq_high == test[0].freq_high);
    CHECK(hidSendVibrationValues(motors, test, 2));
    CHECK(hidGetActualVibrationValue(motors[1], &actual));
    REQUIRE(actual.amp_high == test[1].amp_high && actual.freq_low == test[1].freq_low);
    const HidVibrationValue quiet[2] = {{0,160,0,320},{0,160,0,320}};
    CHECK(hidSendVibrationValues(motors, quiet, 2));

    CHECK(hidInitializeNmouse(memory, sizeof(memory), 1280, 720, HidNmousePointerType_Default));
    svcSleepThread(25000000);
    HidNmouseHandle merged, mouse;
    CHECK(hidGetMergedNmouseHandle(&merged));
    CHECK(hidGetStandardMouseNmouseHandle(&mouse));
    REQUIRE(merged.handle && mouse.handle && merged.handle != mouse.handle);
    u32 types;
    CHECK(hidGetNmouseTypeSet(mouse, &types));
    REQUIRE(types & HidNmouseType_StandardMouse);
    CHECK(hidSetNmousePointerRanges(960, 540));
    s32 w, h;
    CHECK(hidGetNmousePointerRanges(&w,&h));
    REQUIRE(w == 960 && h == 540);
    CHECK(hidEnableNmousePointer(merged, false));
    svcSleepThread(10000000);
    bool enabled = true;
    CHECK(hidIsNmousePointerEnabled(merged, &enabled));
    REQUIRE(!enabled);
    CHECK(hidEnableNmousePointer(merged, true));
    CHECK(hidSetNmousePointerPosition(merged, 320, 240));
    svcSleepThread(25000000);
    HidNmouseState state;
    size_t count;
    CHECK(hidGetNmouseStates(merged, &state, 1, &count));
    REQUIRE(count == 1 && state.sampling_number && state.width == w && state.height == h);
    REQUIRE(state.x == 320 && state.y == 240);
    CHECK(hidFinalizeNmouse());
    const char msg[] = "sol input PASS libounce";
    svcOutputDebugString(msg, sizeof(msg) - 1);
    return 0;
}
