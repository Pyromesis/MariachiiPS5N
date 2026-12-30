// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "video/host1x_vic.h"

#include <array>

namespace mariachii::video {

enum class Host1xChannelKind { NvDec, Vic };

class Host1xEngine {
public:
    Host1xEngine();
    ~Host1xEngine();
    void Init(uint8_t* fastmem, const Host1xCallbacks& callbacks);
    void Shutdown();
    uint32_t OpenChannel(Host1xChannelKind kind, uint32_t syncpoint);
    void CloseChannel(uint32_t id);
    bool Submit(uint32_t id, const uint32_t* stream, size_t count);
    void FlushChannel(uint32_t id);
    using Syncpoints = std::array<uint32_t, 1024>;
    bool CaptureIdle(Syncpoints* out = nullptr) const;
    bool RestoreIdle(const Syncpoints& values);
    uint32_t MapBuffer(uint32_t handle, uint64_t cpu, uint64_t size);
    void UnmapBuffer(uint32_t handle);
    void FreeNvMapHandle(uint32_t handle);
    uint64_t VicFramesWritten() const;
    uint64_t FailedCommands() const;
    VideoSurfaces& FrameQueue();
private:
    struct Device;
    std::unique_ptr<Device> device_;
};

} // namespace mariachii::video
