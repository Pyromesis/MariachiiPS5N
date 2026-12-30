// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "video/host1x_nvdec.h"

struct SwsContext;

namespace mariachii::video {

namespace VicMethodIndex {
inline constexpr unsigned kExecute = 0x300 / 4, kConfigStructOffset = 0x708 / 4;
inline constexpr unsigned kOutputLumaOffset = 0x720 / 4, kOutputChromaUOffset = 0x724 / 4;
inline constexpr unsigned kSurfacesBase = 0x400 / 4, kSurfacesBase41 = 0x1200 / 4;
}

enum class VicPixelFormat : uint32_t {
    A8B8G8R8 = 31, A8R8G8B8 = 32, B8G8R8A8 = 33, R8G8B8A8 = 34,
    X8B8G8R8 = 35, X8R8G8B8 = 36,
    Y8__U8V8_N420 = 67, Y8__V8U8_N420 = 68,
};
enum class VicBlkKind : uint32_t { Pitch = 0, Generic_16Bx2 = 1 };

// Define offsets and masks explicitly. Do not depend on compiler-specific
// bitfield packing or map an untrusted config over a platform header.
struct VicOutputSurfaceConfig {
    uint32_t format, extent, luma, chroma;
    static constexpr VicOutputSurfaceConfig Pack(VicPixelFormat f, VicBlkKind kind, uint32_t log,
                                                uint32_t width, uint32_t height, uint32_t pitch,
                                                uint32_t rows, uint32_t cw = 1, uint32_t ch = 1) {
        auto dimensions = [](uint32_t w, uint32_t h) { return (w-1) | ((h-1) << 14); };
        return {uint32_t(f) | (uint32_t(kind) << 11) | (log << 15),
                dimensions(width, height), dimensions(pitch, rows), dimensions(cw, ch)};
    }
};

struct VicConfigStruct {
    uint64_t pipe[4];
    VicOutputSurfaceConfig output_surface_config;
    uint64_t color[12];
    struct Slot {
        struct { uint64_t q0; } config;
        uint64_t other[21];
    } slot_structs[8];
};
static_assert(offsetof(VicConfigStruct, output_surface_config) == 0x20);
static_assert(offsetof(VicConfigStruct, slot_structs) == 0x90 && sizeof(VicConfigStruct::Slot) == 0xb0);

struct Host1xCallbacks {
    void* user{};
    void (*on_inc_syncpt)(uint32_t, uint32_t, void*){};
    void (*on_guest_write)(uint64_t, size_t, void*){};
};

class VicUnit {
public:
    ~VicUnit();
    enum class Action { Register, Composed, Rejected };
    Action Write(uint32_t method, uint32_t value, const Host1xIovaTable::Access& memory,
                 VideoSurfaces& frames, const Host1xCallbacks& callbacks);
private:
    bool Compose(const Host1xIovaTable::Access&, VideoSurfaces&, const Host1xCallbacks&);
    ::SwsContext* scaler_{};
    uint32_t config_{}, output_[2]{}, sources_[16]{};
    std::array<std::vector<uint8_t>, 2> planes_;
    std::vector<uint8_t> scratch_;
};

} // namespace mariachii::video
