// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "video/host1x_vic.h"
#include "gpu/tegra_swizzle.h"

#include <algorithm>
#include <cstring>

extern "C" {
#include <libswscale/swscale.h>
}

namespace mariachii::video {
namespace {

constexpr uint32_t X(uint32_t field) { return (field & 16383u) + 1; }
constexpr uint32_t Y(uint32_t field) { return ((field >> 14) & 16383u) + 1; }
constexpr uint32_t Half(uint32_t n) { return (n+1)/2; }

bool Dimensions(uint32_t w, uint32_t h) {
    return w && h && w <= 8192 && h <= 8192 && w*h <= (1u << 24);
}

size_t Cost(const Host1xFrame& f) {
    return f.owned_planes[0].size() + f.owned_planes[1].size() + f.owned_planes[2].size();
}

bool Valid(const Host1xFrame& f) {
    const size_t chroma = size_t(Half(f.width)) * Half(f.height);
    return Dimensions(f.width, f.height) && f.owned_planes[0].size() >= size_t(f.width)*f.height &&
           f.owned_planes[1].size() >= chroma && f.owned_planes[2].size() >= chroma;
}

struct Layout {
    uint32_t pitch, rows, bpp;
    unsigned log;
    bool tiled;
    size_t Linear() const { return size_t(pitch) * rows * bpp; }
    size_t Size() const {
        return tiled ? gpu::BlockLinearSize(pitch, rows, bpp, 1u << log) : Linear();
    }
};

AVPixelFormat Packing(VicPixelFormat format) {
    switch (format) {
    case VicPixelFormat::A8B8G8R8:
    case VicPixelFormat::X8B8G8R8: return AV_PIX_FMT_RGBA;
    case VicPixelFormat::A8R8G8B8:
    case VicPixelFormat::X8R8G8B8: return AV_PIX_FMT_BGRA;
    case VicPixelFormat::B8G8R8A8: return AV_PIX_FMT_ARGB;
    case VicPixelFormat::R8G8B8A8: return AV_PIX_FMT_ABGR;
    case VicPixelFormat::Y8__V8U8_N420: return AV_PIX_FMT_NV12;
    case VicPixelFormat::Y8__U8V8_N420: return AV_PIX_FMT_NV21;
    }
    return AV_PIX_FMT_NONE;
}

} // namespace

std::shared_ptr<Host1xFrame> Host1xFrame::CreateSoftwareYuv420p(
        uint32_t w, uint32_t h, bool full, int cs) {
    if (!Dimensions(w, h)) return {};
    auto frame = std::make_shared<Host1xFrame>();
    frame->width = w;
    frame->height = h;
    frame->full_range = full;
    frame->colorspace = cs;
    for (unsigned i = 0; i < 3; ++i) {
        const size_t size = i ? Half(w)*Half(h) : w*h;
        frame->owned_planes[i].resize(size + 64);
    }
    return frame;
}

void VideoSurfaces::PushPresentOrder(uint32_t owner, uint64_t luma, std::shared_ptr<Host1xFrame> frame,
                                     uint64_t allocation) {
    if (!frame || !luma || !Valid(*frame)) return;
    VideoLock lk(mutex_);
    // A surface retains its latest contents until replacement or channel close.
    for (auto it = pending_.begin(); it != pending_.end(); ++it) {
        if (it->luma == luma && it->allocation == allocation) {
            bytes_ -= Cost(*it->frame);
            pending_.erase(it);
            break;
        }
    }
    const size_t n = Cost(*frame);
    while (!pending_.empty() && (pending_.size() >= 32 || bytes_ + n > 96u*1024u*1024u)) {
        bytes_ -= Cost(*pending_.front().frame);
        pending_.pop_front();
    }
    pending_.push_back({owner, luma, allocation, std::move(frame)});
    bytes_ += n;
}

std::shared_ptr<const Host1xFrame> VideoSurfaces::Lookup(uint32_t luma, uint64_t allocation) {
    VideoLock lk(mutex_);
    for (auto it = pending_.rbegin(); it != pending_.rend(); ++it)
        if (it->luma == luma && (!it->allocation || it->allocation == allocation)) return it->frame;
    return {};
}

void VideoSurfaces::Release(uint32_t owner) {
    VideoLock lk(mutex_);
    for (auto it = pending_.begin(); it != pending_.end();) {
        if (it->owner != owner) { ++it; continue; }
        bytes_ -= Cost(*it->frame);
        it = pending_.erase(it);
    }
}

void VideoSurfaces::Clear() {
    VideoLock lk(mutex_);
    pending_.clear();
    bytes_ = 0;
}

VicUnit::~VicUnit() {
    if (scaler_) sws_freeContext(scaler_);
}

VicUnit::Action VicUnit::Write(uint32_t method, uint32_t value, const Host1xIovaTable::Access& access,
                               VideoSurfaces& frames, const Host1xCallbacks& cb) {
    using namespace VicMethodIndex;
    if (method == kExecute) return Compose(access, frames, cb) ? Action::Composed : Action::Rejected;
    const uint32_t addr = value <= 0xffffff ? value << 8 : 0;
    if (method == kConfigStructOffset) config_ = addr;
    else if (method == kOutputLumaOffset) output_[0] = addr;
    else if (method == kOutputChromaUOffset) output_[1] = addr;
    else {
        // Slot zero starts at method 0x100 on VIC 4.0 and 0x480 on 4.1.
        const unsigned base = method >= kSurfacesBase41 ? kSurfacesBase41 : kSurfacesBase;
        const unsigned index = method - base;
        if (index / 24 < (base == kSurfacesBase ? 8u : 16u) && index % 24 == 0)
            sources_[index / 24] = addr;
    }
    return Action::Register;
}

bool VicUnit::Compose(const Host1xIovaTable::Access& access, VideoSurfaces& frames,
                      const Host1xCallbacks& cb) {
    if (!config_ || !output_[0]) return false;
    VicOutputSurfaceConfig out{};
    if (!access.Read(config_ + 0x20, &out, sizeof(out))) return false;
    const auto format = Packing(VicPixelFormat(out.format & 127));
    const uint32_t kind = (out.format >> 11) & 15;
    const unsigned log = (out.format >> 15) & 15;
    if (kind > 1 || log > 5 || format == AV_PIX_FMT_NONE) return false;
    const uint32_t w = X(out.extent), h = Y(out.extent);
    const bool planar = format == AV_PIX_FMT_NV12 || format == AV_PIX_FMT_NV21;
    const unsigned count = planar ? 2u : 1u;
    const Layout layout[2]{{X(out.luma), Y(out.luma), planar ? 1u : 4u, log, kind != 0},
                           {X(out.chroma), Y(out.chroma), 2, log, kind != 0}};
    for (unsigned i = 0; i < count; ++i) {
        const Layout& l = layout[i];
        if (!Dimensions(l.pitch, l.rows) || l.pitch < (i ? Half(w) : w) ||
            l.rows < (i ? Half(h) : h) || !access.Readable(output_[i], l.Size())) return false;
    }

    // Only consume frames whose IOVA belongs to the original NVDEC mapping.
    std::shared_ptr<const Host1xFrame> picture;
    std::array<uint32_t,16> rect{};
    for (uint32_t i = 0; i < 16; ++i) {
        if (!sources_[i]) continue;
        const uint64_t addr = uint64_t(config_) + 0x90 + 0xb0*i;
        std::array<uint32_t,16> slot{};
        if (addr > UINT32_MAX || !access.Read(uint32_t(addr), slot.data(), sizeof(slot))) return false;
        if ((slot[0] & 1) == 0) continue;
        rect = slot;
        if (picture) return false;
        picture = frames.Lookup(sources_[i], access.Identity(sources_[i]));
        if (!picture) return false;
    }
    if (!picture) return false;
    const Host1xFrame& in = *picture;
    uint32_t sx = 0, sy = 0, sw = in.width, sh = in.height;
    uint32_t dx = 0, dy = 0, dw = w, dh = h;
    if (rect[8] || rect[9] || rect[10] || rect[11]) {
        sx = (rect[8] >> 16) & 16383;
        sy = (rect[10] >> 16) & 16383;
        sw = ((rect[9] >> 16) & 16383) + 1 - sx;
        sh = ((rect[11] >> 16) & 16383) + 1 - sy;
        if (!Dimensions(sw, sh) || sx+sw > in.width || sy+sh > in.height) return false;
    }
    if (rect[12] || rect[13]) {
        dx = rect[12] & 16383;
        dy = rect[13] & 16383;
        dw = ((rect[12] >> 16) & 16383) + 1 - dx;
        dh = ((rect[13] >> 16) & 16383) + 1 - dy;
        if (!Dimensions(dw, dh) || dx+dw > w || dy+dh > h) return false;
    }

    for (unsigned i = 0; i < count; ++i)
        planes_[i].assign(layout[i].Linear()+64, i ? 128 : 0);
    const int pitch = static_cast<int>(in.width);
    const int stride[4]{pitch, (pitch+1)/2, (pitch+1)/2, 0};
    const size_t uv = sy/2*Half(in.width) + sx/2;
    const uint8_t* source[4]{in.owned_planes[0].data()+sy*in.width+sx, in.owned_planes[1].data()+uv,
                             in.owned_planes[2].data()+uv, nullptr};
    const int dst_stride[4]{int(layout[0].pitch*layout[0].bpp), int(layout[1].pitch*2), 0, 0};
    uint8_t* dest[4]{planes_[0].data()+dy*dst_stride[0]+dx*layout[0].bpp,
                     planar ? planes_[1].data()+dy/2*dst_stride[1]+dx/2*2 : nullptr, nullptr, nullptr};
    if (planar && dw == sw && dh == sh) {
        for (unsigned y = 0; y < sh; ++y)
            std::memcpy(dest[0]+y*dst_stride[0], source[0]+y*stride[0], sw);
        const unsigned red = format == AV_PIX_FMT_NV21;
        for (unsigned y = 0; y < Half(sh); ++y) {
            auto* row = dest[1]+y*dst_stride[1];
            for (unsigned x = 0; x < Half(sw); ++x) {
                row[x*2+red] = source[1][y*stride[1]+x];
                row[x*2+1-red] = source[2][y*stride[2]+x];
            }
        }
    } else {
        scaler_ = sws_getCachedContext(scaler_, int(sw), int(sh), AV_PIX_FMT_YUV420P, int(dw), int(dh),
                                       format, SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!scaler_) return false;
        const int space = in.colorspace == 1 ? SWS_CS_ITU709 :
                          in.colorspace == 9 ? SWS_CS_BT2020 : SWS_CS_ITU601;
        const auto* m = sws_getCoefficients(space);
        if (sws_setColorspaceDetails(scaler_, m, in.full_range, m, planar ? in.full_range : 1,
                                     0, 65536, 65536) < 0 ||
            sws_scale(scaler_, source, stride, 0, int(sh), dest, dst_stride) != int(dh)) return false;
    }
    Host1xIovaTable::Plane writes[2];
    uint64_t addresses[2]{};
    for (unsigned i = 0; i < count; ++i) {
        auto& p = planes_[i];
        const Layout& l = layout[i];
        if (l.tiled) {
            scratch_.assign(l.Size(), 0);
            gpu::SwizzleBlockLinear(scratch_.data(), p.data(), l.pitch, l.rows, l.bpp, 1u << log, true);
            p.swap(scratch_);
        }
        writes[i] = {output_[i], {p.data(), l.Size()}};
    }
    if (!access.Write({writes, count}, addresses)) return false;
    if (cb.on_guest_write) {
        for (unsigned i = 0; i < count; ++i)
            cb.on_guest_write(addresses[i], writes[i].bytes.size(), cb.user);
    }
    return true;
}

} // namespace mariachii::video
