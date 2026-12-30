// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "video/host1x_cdma.h"

#include <array>
#include <deque>
#include <memory>

namespace mariachii::video {

struct Host1xFrame {
    uint32_t width{}, height{};
    bool full_range{};
    int colorspace{};
    std::array<std::vector<uint8_t>, 3> owned_planes;
    static std::shared_ptr<Host1xFrame> CreateSoftwareYuv420p(uint32_t w, uint32_t h,
                                                              bool full_range, int colorspace);
};

// Decoding may reorder frames. Associate the target with the decoder's
// original input ticket, then retain the planes through the compositor job.
class VideoSurfaces {
public:
    void PushPresentOrder(uint32_t owner, uint64_t luma, std::shared_ptr<Host1xFrame> frame,
                          uint64_t allocation = 0);
    std::shared_ptr<const Host1xFrame> Lookup(uint32_t luma, uint64_t allocation);
    void Release(uint32_t owner);
    void Clear();

private:
    struct Surface {
        uint32_t owner;
        uint64_t luma, allocation;
        std::shared_ptr<Host1xFrame> frame;
    };
    VideoMutex mutex_;
    std::deque<Surface> pending_;
    size_t bytes_ = 0;
};

class VpxBitStreamWriter {
public:
    void WriteBit(bool bit);
    void WriteU(uint64_t bits, unsigned length);
    void Flush() { cursor_ = 0; }
    const std::vector<uint8_t>& Bytes() const { return data_; }
    void Append(std::span<const uint8_t> bytes);

private:
    unsigned cursor_ = 0;
    std::vector<uint8_t> data_;
};

class H264BitWriter : public VpxBitStreamWriter {
public:
    void WriteUe(uint32_t value);
    void WriteSe(int32_t value);
    void End() { WriteBit(true); Flush(); }
private:
    void Prefix(uint64_t value);
};

class VpxRangeEncoder {
public:
    void Write(bool bit, int probability);
    void Write(int bits, int length);
    void End();
    const std::vector<uint8_t>& Bytes() const { return out_; }
private:
    uint32_t low_ = 0;
    uint32_t range_ = 255;
    unsigned fill_ = 0;
    std::vector<uint8_t> out_;
};

class NvdecUnit {
public:
    NvdecUnit();
    ~NvdecUnit();
    bool Write(uint32_t index, uint32_t data, const Host1xIovaTable::Access& access,
               uint32_t owner, VideoSurfaces& surfaces);
private:
    struct Context;
    std::unique_ptr<Context> ctx_;
    std::array<uint32_t, 0x200> registers_{};
};

} // namespace mariachii::video
