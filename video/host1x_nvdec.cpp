// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "video/host1x_nvdec.h"
#include "video/vp9_defaults.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
}

namespace mariachii::video {

void VpxBitStreamWriter::WriteBit(bool bit) {
    if (!cursor_) data_.push_back(0);
    data_.back() |= static_cast<uint8_t>(unsigned(bit) << (7 - cursor_));
    cursor_ = (cursor_ + 1) & 7;
}

void VpxBitStreamWriter::WriteU(uint64_t bits, unsigned length) {
    for (unsigned i = length; i; --i) WriteBit(i <= 64 && ((bits >> (i-1)) & 1));
}

void VpxBitStreamWriter::Append(std::span<const uint8_t> bytes) {
    Flush();
    data_.insert(data_.end(), bytes.begin(), bytes.end());
}

void H264BitWriter::Prefix(uint64_t code) {
    const auto digits = static_cast<unsigned>(std::bit_width(code+1));
    WriteU(0, digits-1);
    WriteU(code+1, digits);
}
void H264BitWriter::WriteUe(uint32_t value) { Prefix(value); }
void H264BitWriter::WriteSe(int32_t value) {
    const int64_t twice = 2*int64_t(value);
    Prefix(static_cast<uint64_t>(value > 0 ? twice-1 : -twice));
}

void VpxRangeEncoder::Write(bool bit, int p) {
    p = std::clamp(p, 1, 255);
    const uint32_t below = 1 + (((range_-1)*p) >> 8);
    if (bit) {
        low_ += below;
        range_ -= below;
    } else {
        range_ = below;
    }
    while (range_ < 128) {
        range_ *= 2;
        low_ *= 2;
        if (++fill_ != 8) continue;
        // Carry can propagate through more than one previously emitted byte.
        if (low_ >> 16) {
            for (size_t i = out_.size(); i; --i)
                if (++out_[i-1]) break;
        }
        out_.push_back(uint8_t(low_ >> 8));
        low_ &= 255;
        fill_ = 0;
    }
}
void VpxRangeEncoder::Write(int bits, int length) {
    for (int i = length; i > 0; --i) Write(i <= 32 && ((uint32_t(bits) >> (i-1)) & 1u), 128);
}
void VpxRangeEncoder::End() {
    Write(0, 32);
    if ((out_.back() & 0xe0) == 0xc0) out_.push_back(0);
}

namespace {

using Bytes = std::vector<uint8_t>;
using Slice = std::span<const uint8_t>;
struct Picture {
    std::array<uint8_t, 1024> data{};
    uint16_t Half(unsigned i) const {
        return uint16_t(data[i]) | uint16_t(data[i+1] << 8);
    }
    uint32_t Word(unsigned i) const {
        return uint32_t(Half(i)) | (uint32_t(Half(i+2)) << 16);
    }
    int SignedByte(unsigned i) const { return static_cast<int8_t>(data[i]); }
};

constexpr uint32_t Address(uint32_t units) { return units <= 0xffffffu ? units << 8 : 0; }
constexpr int Signed(uint32_t bits, int width) {
    const int sign = 1 << (width-1);
    return int((bits & (sign*2u-1)) ^ sign) - sign;
}

// Locate NAL headers in either three- or four-byte start code streams.
size_t NextNal(Slice src, size_t pos) {
    for (size_t i = pos+2; i+1 < src.size(); ++i)
        if (src[i] == 1 && !src[i-1] && !src[i-2]) return i+1;
    return src.size();
}

bool SlicePps(Slice nal, uint32_t& pps) {
    uint64_t bits = 0;
    unsigned total = 0, zero = 0;
    for (auto b : nal) {
        if (zero >= 2 && b == 3) { zero = 0; continue; }
        bits |= uint64_t(b) << (56-total);
        zero = b ? 0 : zero+1;
        total += 8;
        if (total == 64) break;
    }
    for (int i = 0; i < 3; ++i) {
        const unsigned prefix = unsigned(std::countl_zero(bits));
        const unsigned n = prefix*2 + 1;
        if (n > total || n > 31) return false;
        pps = uint32_t(bits >> (64-n)) - 1;
        bits <<= n;
        total -= n;
    }
    return pps <= 255;
}

void Nal(Bytes& packet, uint8_t type, H264BitWriter& body) {
    body.End();
    packet.insert(packet.end(), {0,0,0,1,type});
    unsigned zeros = 0;
    for (uint8_t b : body.Bytes()) {
        if (zeros == 2 && b < 4) {
            packet.push_back(3);
            zeros = 0;
        }
        packet.push_back(b);
        zeros = b ? 0 : zeros+1;
    }
}

void ScalingList(H264BitWriter& pps, const uint8_t* values, int side) {
    const bool active = std::all_of(values, values + side*side, [](uint8_t v) { return v != 0; });
    pps.WriteBit(active);
    if (!active) return;
    int last = 8;
    for (int d = 0; d <= 2*(side-1); ++d) {
        const int hi = std::min(side-1, d);
        const int lo = d-hi;
        for (int i = lo; i <= hi; ++i) {
            const int col = (d & 1) ? d-i : i;
            const int scale = values[(d-col)*side + col];
            pps.WriteSe(((scale-last+128) & 255)-128);
            last = scale;
        }
    }
}

// Recreate parameter sets only when the producer supplies slices without
// parameter NALs. The public NVDEC picture object carries raster-order scales.
bool AvcHeaders(const Picture& pic, uint32_t index, Bytes& out) {
    const uint32_t a = pic.Word(0xb0), b = pic.Word(0xb4);
    const unsigned mbw = pic.Word(0x64), mbh = pic.Word(0x68);
    const unsigned chroma = (a >> 12) & 3, order = (a >> 14) & 3;
    const bool frames = pic.Word(0x60) != 0;
    if (!mbw || !mbh || mbw > 512 || mbh > 512 || (!frames && (mbh & 1)) ||
        order == 3 || ((a >> 8) & 15) > 12 || (order == 0 && pic.Word(0x58) > 12) ||
        pic.Word(0x78) > 31 || pic.Word(0x7c) > 31) return false;
    H264BitWriter s;
    s.WriteU(chroma == 3 ? 244 : chroma == 2 ? 122 : 100, 8);
    s.WriteU(0, 8); s.WriteU(52, 8); s.WriteUe(0);
    s.WriteUe(chroma);
    if (chroma == 3) s.WriteBit(false);
    s.WriteUe(0); s.WriteUe(0);
    s.WriteBit((pic.Word(0x2d0) & 2) != 0);
    s.WriteBit(false);
    s.WriteUe((a >> 8) & 15);
    s.WriteUe(order);
    if (order == 0) s.WriteUe(pic.Word(0x58));
    if (order == 1) {
        s.WriteBit(pic.Word(0x5c) != 0);
        s.WriteSe(0); s.WriteSe(0); s.WriteUe(0);
    }
    s.WriteUe(16); s.WriteBit(true);
    s.WriteUe(mbw-1); s.WriteUe((frames ? mbh : mbh/2)-1);
    s.WriteBit(frames);
    if (!frames) s.WriteBit(a & 1);
    s.WriteBit((a & 2) != 0);
    s.WriteBit(false);
    s.WriteBit(false);
    Nal(out, 0x67, s);

    H264BitWriter p;
    p.WriteUe(index); p.WriteUe(0);
    p.WriteBit(pic.Word(0x70) != 0);
    p.WriteBit(pic.Word(0x74) != 0);
    p.WriteUe(0);
    p.WriteUe(pic.Word(0x78)); p.WriteUe(pic.Word(0x7c));
    p.WriteBit((a & 4) != 0); p.WriteU(b & 3, 2);
    p.WriteSe(Signed(a >> 16, 6)); p.WriteSe(0);
    p.WriteSe(Signed(a >> 22, 5));
    p.WriteBit(pic.Word(0x80) != 0);
    p.WriteBit((a & 8) != 0);
    p.WriteBit(pic.Word(0x84) != 0);
    const bool eight = pic.Word(0x88) != 0;
    const bool scaled = pic.data[0x1c0] || (eight && pic.data[0x220]);
    p.WriteBit(eight);
    p.WriteBit(scaled);
    if (scaled) {
        for (unsigned i = 0; i < 6; ++i) ScalingList(p, &pic.data[0x1c0+i*16], 4);
        if (eight) {
            for (unsigned i = 0; i < 2; ++i) ScalingList(p, &pic.data[0x220+i*64], 8);
            if (chroma == 3) p.WriteU(0, 4);
        }
    }
    p.WriteSe(Signed(a >> 27, 5));
    Nal(out, 0x68, p);
    return true;
}

bool AssembleAvc(const Picture& pic, Slice src, Bytes& out) {
    size_t at = NextNal(src, 0);
    const bool raw = at == src.size();
    bool sps = false, pps = false;
    uint32_t index = 0;
    for (size_t i = raw ? 0 : at; i < src.size(); i = NextNal(src, i+1)) {
        const uint8_t type = src[i] & 31;
        if (type == 7) sps = true;
        if (type == 8) pps = true;
        if (type == 1 || type == 5) {
            if ((!sps || !pps) && (!SlicePps(src.subspan(i+1), index) || !AvcHeaders(pic, index, out)))
                return false;
            break;
        }
    }
    if (raw) out.insert(out.end(), {0,0,0,1});
    out.insert(out.end(), src.begin(), src.end());
    return true;
}

// WebM VP9 §§6.2–6.3. NVDEC receives the entropy tables after updates.
// Rebuild each frame relative to a fixed, unrefreshed decoder context.
struct Vp9Updates {
    VpxRangeEncoder writer;
    Slice probs;

    void Delta(int center, int next) {
        const bool change = next && next != center;
        writer.Write(change, 252);
        if (!change) return;
        // Invert the recentering and the 20 interleaved high-priority entries.
        int m = center-1, x = next-1;
        if (m >= 128) { m = 254-m; x = 254-x; }
        const int distance = x > 2*m ? x : x >= m ? 2*(x-m) : 2*(m-x)-1;
        const int code = distance%13 == 7 ? (distance-7)/13 : 19+distance-(distance+6)/13;
        if (code < 16) writer.Write(code, 5);
        else if (code < 32) writer.Write(32+code-16, 6);
        else if (code < 64) writer.Write(192+code-32, 8);
        else {
            writer.Write(7, 3);
            if (code < 129) writer.Write(code-64, 7);
            else writer.Write(code+1, 8);
        }
    }

    void Group(Slice defaults, unsigned base, unsigned n = 0) {
        for (unsigned i = 0; i < defaults.size(); ++i)
            Delta(defaults[i], probs[base+i+(n ? i/n : 0)]);
    }

    void Coefficients(unsigned tx) {
        static_assert(sizeof(vp9::coefficients) == 4*396);
        // Six contexts per band in memory, only three live in band zero.
        const uint8_t* defaults = vp9::coefficients + tx*396;
        const uint8_t* table = &probs[0x5a0+tx*576];
        auto visit = [&](bool encode) {
            unsigned n = 0;
            for (unsigned block = 0; block < 144; ++block) {
                if (block%36 >= 3 && block%36 < 6) continue;
                for (unsigned i = 0; i < 3; ++i, ++n) {
                    const auto target = table[4*block+i];
                    if (encode) Delta(defaults[n], target);
                    else if (target && defaults[n] != target) return true;
                }
            }
            return false;
        };
        const bool update = visit(false);
        writer.Write(update, 128);
        if (update) visit(true);
    }

    void Motion(bool fine) {
        auto mv = [&](Slice initial, unsigned address, unsigned axis = 0, unsigned len = 0) {
            if (!len) len = unsigned(initial.size());
            for (unsigned i = axis*len; i < (axis+1)*len; ++i) {
                const int p = probs[address+i];
                const bool update = p && p != initial[i];
                writer.Write(update, 252);
                if (update) writer.Write(p >> 1, 7);
            }
        };
        mv(vp9::joint, 0x53b);
        for (unsigned i = 0; i < 2; ++i) {
            mv(vp9::sign, 0x53e, i, 1); mv(vp9::classes, 0x54c, i, 10);
            mv(vp9::zero, 0x540, i, 1); mv(vp9::bits, 0x56c, i, 10);
        }
        for (unsigned i = 0; i < 2; ++i) {
            mv(vp9::zeroFrac, 0x560, i, 6); mv(vp9::frac, 0x542, i, 3);
        }
        if (fine) for (unsigned i = 0; i < 2; ++i) {
            mv(vp9::zeroHigh, 0x548, i, 1); mv(vp9::high, 0x54a, i, 1);
        }
    }

    bool Encode(const Picture& pic, bool intra, bool lossless) {
        const auto& p = pic.data;
        writer.Write(false, 128);
        const unsigned tx = lossless ? 0 : p[0x77];
        if (tx > 4) return false;
        if (!lossless) {
            writer.Write(int(std::min(3u, tx)), 2);
            if (tx >= 3) writer.Write(tx == 4, 128);
            if (tx == 4) Group(vp9::tx, 0x470);
        }
        for (unsigned i = 0; i <= std::min(3u, tx); ++i) Coefficients(i);
        Group(vp9::skip, 0x537);
        if (!intra) {
            Group(vp9::interMode, 0x400, 3);
            if (p[0x79] == 4) Group(vp9::filters, 0x52a);
            Group(vp9::inter, 0x41c);
            const bool compound = p[0x6d] != p[0x6e] || p[0x6d] != p[0x6f];
            const int mode = compound ? p[0x7a] : 0;
            if (mode > 2) return false;
            if (compound) {
                writer.Write(mode != 0, 128);
                if (mode) writer.Write(mode == 2, 128);
            }
            if (mode == 2) Group(vp9::compound, 0x532);
            if (mode != 1) Group(vp9::singleRef, 0x580);
            if (mode != 0) Group(vp9::compoundRef, 0x58a);
            for (unsigned i = 0; i < 4; ++i) {
                Group(Slice(vp9::luma).subspan(i*9, 8), 0x480+i*8);
                Delta(vp9::luma[i*9+8], probs[0x47c+i]);
            }
            Group(vp9::partition, 0x4e0, 3);
            Motion(p[0x78] != 0);
        }
        writer.End();
        return writer.Bytes().size() <= 65535;
    }
};

bool Vp9Options(VpxBitStreamWriter& w, const Picture& pic, Slice prob) {
    const auto& p = pic.data;
    auto signedField = [&](int v, int width) {
        w.WriteU(unsigned(std::abs(v)), width);
        w.WriteBit(v < 0);
        return std::abs(v) < (1 << width);
    };
    if (p[0x70] > 63 || p[0x71] > 7) return false;
    w.WriteU(p[0x70], 6); w.WriteU(p[0x71], 3);
    w.WriteBit(p[0xe4] != 0);
    if (p[0xe4]) {
        w.WriteBit(true);
        for (unsigned i = 0; i < 6; ++i) {
            w.WriteBit(true);
            if (!signedField(pic.SignedByte(0xe5+i), 6)) return false;
        }
    }
    w.WriteU(p[0x72], 8);
    for (unsigned i : {0x73, 0x75, 0x74}) {
        w.WriteBit(p[i] != 0);
        if (p[i] && !signedField(pic.SignedByte(i), 4)) return false;
    }
    w.WriteBit(p[0x80]);
    if (p[0x80]) {
        w.WriteBit(p[0x81]);
        if (p[0x81]) {
            auto prob8 = [&](unsigned a) {
                const uint8_t value = prob[a];
                w.WriteBit(value != 255);
                if (value != 255) w.WriteU(value, 8);
            };
            for (unsigned i = 0; i < 7; ++i) prob8(0x387+i);
            w.WriteBit(p[0x82]);
            if (p[0x82]) for (unsigned i = 0; i < 3; ++i) prob8(0x38e + i);
        }
        w.WriteBit(true);
        w.WriteBit(p[0x83]);
        for (unsigned i = 0; i < 32; ++i) {
            w.WriteBit(p[0x84+i]);
            if (!p[0x84+i]) continue;
            const int v = int16_t(pic.Half(0xa4+i*2));
            if ((i%4) < 2 && !signedField(v, (i%4) ? 6 : 8)) return false;
            if ((i%4) == 2) {
                if (v < 0 || v > 3) return false;
                w.WriteU(v, 2);
            }
        }
    }
    const int sb = (pic.Half(0x60)+63)/64;
    int min = 0, max = 0;
    while ((64 << min) < sb) ++min;
    while ((sb >> (max+1)) >= 4) ++max;
    const int columns = p[0x7e], rows = p[0x7f];
    if (columns < min || columns > max || rows > 2) return false;
    for (int i = min; i < max && i <= columns; ++i) w.WriteBit(i < columns);
    w.WriteBit(rows != 0);
    if (rows) w.WriteBit(rows == 2);
    return true;
}


// The hardware names its three prediction surfaces directly. Maintain the
// decoder's eight reference slots by address and allocation lifetime.
struct Target {
    uint32_t luma{};
    uint64_t id{};
    bool operator==(const Target&) const = default;
};

struct Vp9State {
    std::array<Target,8> slots{};
    unsigned next{};

    bool Assemble(const Picture& pic, Slice coded, Slice probs, std::array<Target,3> refs,
                  Target output, Bytes& packet) {
        const auto& p = pic.data;
        const int width = pic.Half(0x60), height = pic.Half(0x62);
        const unsigned depth = (pic.Word(0xf0) >> 1) & 15;
        if (!width || !height || width > 8192 || height > 8192 ||
            (depth && depth != 8 && depth != 10 && depth != 12)) return false;
        const bool key = p[0x68] & 1, resilient = p[0x68] & 8;
        const bool hidden = !key && (p[0x68] & 32);
        const bool intra = key || hidden;
        const bool lossless = pic.Word(0x72) == 0;
        const bool high = depth > 8;
        VpxBitStreamWriter w;
        w.WriteU(2, 2);
        w.WriteBit(false); w.WriteBit(high);
        w.WriteBit(false);
        w.WriteBit(!key); w.WriteBit(!hidden); w.WriteBit(resilient);
        if (!key) {
            if (hidden) w.WriteBit(true);
            if (!resilient) w.WriteU(0, 2);
        }
        if (intra) {
            w.WriteU(0x498342, 24);
            if (key || high) {
                if (high) w.WriteBit(depth == 12);
                w.WriteU(1, 3); w.WriteBit(false);
            }
        }
        unsigned slot = next;
        if (!key) {
            std::array<unsigned,3> indices{};
            if (!hidden) {
                for (size_t i = 0; i < 3; ++i) {
                    if (!refs[i].luma) continue;
                    auto it = std::find(slots.begin(), slots.end(), refs[i]);
                    if (it == slots.end() || !refs[i].id) return false;
                    indices[i] = unsigned(it - slots.begin());
                }
            }
            const auto match = std::find(slots.begin(), slots.end(), output);
            if (match != slots.end()) slot = unsigned(match - slots.begin());
            else {
                for (unsigned i = 0; i < 8; ++i) {
                    const unsigned candidate = (next+i) & 7;
                    if (std::find(indices.begin(), indices.end(), candidate) == indices.end()) {
                        slot = candidate;
                        break;
                    }
                }
            }
            w.WriteU(1u << slot, 8);
            if (!hidden) {
                for (unsigned i = 0; i < 3; ++i) {
                    w.WriteU(indices[i], 3); w.WriteBit(p[0x6d+i] != 0);
                }
                w.WriteU(0, 3); // Explicit dimensions, independent of reference sizes.
            }
        }
        w.WriteU(width-1, 16); w.WriteU(height-1, 16);
        w.WriteBit(false);
        if (!intra) {
            w.WriteBit(p[0x78] != 0);
            constexpr unsigned literal[]{1,0,2,3};
            if (p[0x79] > 4) return false;
            w.WriteBit(p[0x79] == 4);
            if (p[0x79] != 4) w.WriteU(literal[p[0x79]], 2);
        }
        if (!resilient) w.WriteU(1, 2);
        w.WriteU(0, 2);
        if (!Vp9Options(w, pic, probs)) return false;
        Vp9Updates updates{{}, probs};
        if (!updates.Encode(pic, intra, lossless)) return false;
        const auto& ranges = updates.writer.Bytes();
        w.WriteU(ranges.size(), 16);
        w.Flush();
        packet.reserve(w.Bytes().size()+ranges.size()+coded.size());
        packet = w.Bytes();
        packet.insert(packet.end(), ranges.begin(), ranges.end());
        packet.insert(packet.end(), coded.begin(), coded.end());
        if (key) slots.fill(output);
        else slots[slot] = output;
        next = key ? 0 : (slot+1)&7;
        return true;
    }
};

std::shared_ptr<Host1xFrame> ImportFrame(const AVFrame& src) {
    const int w = src.width, h = src.height;
    auto out = Host1xFrame::CreateSoftwareYuv420p(w, h, src.color_range == AVCOL_RANGE_JPEG,
                                                   int(src.colorspace));
    if (!out) return {};
    uint8_t* lines[4]{out->owned_planes[0].data(), out->owned_planes[1].data(),
                      out->owned_planes[2].data(), nullptr};
    int stride[4]{w, (w+1)/2, (w+1)/2, 0};
    if (src.format == AV_PIX_FMT_YUV420P) {
        for (unsigned i = 0; i < 3; ++i) {
            if (!src.data[i]) return {};
            const int rows = i ? (h+1)/2 : h;
            for (int j = 0; j < rows; ++j)
                std::memcpy(lines[i]+ptrdiff_t(j)*stride[i],
                            src.data[i]+ptrdiff_t(j)*src.linesize[i], stride[i]);
        }
    } else {
        auto* scaler = sws_getContext(w, h, AVPixelFormat(src.format), w, h, AV_PIX_FMT_YUV420P,
                                      SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!scaler) return {};
        const int rows = sws_scale(scaler, src.data, src.linesize, 0, h, lines, stride);
        sws_freeContext(scaler);
        if (rows != h) return {};
    }
    return out;
}
} // namespace

struct NvdecUnit::Context {
    AVCodecContext* codec{};
    AVFrame* frame = av_frame_alloc();
    AVPacket* packet = av_packet_alloc();
    Vp9State vp;
    int64_t ticket = 0;
    struct Record { int64_t ticket; Target target; };
    std::deque<Record> submitted;

    ~Context() {
        avcodec_free_context(&codec);
        av_frame_free(&frame);
        av_packet_free(&packet);
    }

    bool Use(AVCodecID id) {
        if (codec && codec->codec_id == id) return true;
        if (!frame || !packet) return false;
        const AVCodec* decoder = id == AV_CODEC_ID_AV1 ? avcodec_find_decoder_by_name("libdav1d") : nullptr;
        if (!decoder) decoder = avcodec_find_decoder(id);
        if (!decoder) return false;
        avcodec_free_context(&codec);
        submitted.clear();
        vp = {};
        codec = avcodec_alloc_context3(decoder);
        if (!codec) return false;
        codec->flags |= AV_CODEC_FLAG_LOW_DELAY;
        codec->thread_count = 1;
        codec->max_pixels = 8192LL*4320;
        if (avcodec_open2(codec, decoder, nullptr) == 0) return true;
        avcodec_free_context(&codec);
        return false;
    }

    bool Receive(uint32_t owner, VideoSurfaces& frames) {
        for (;;) {
            const int result = avcodec_receive_frame(codec, frame);
            if (result == AVERROR(EAGAIN)) return true;
            if (result < 0) return false;
            auto it = std::find_if(submitted.begin(), submitted.end(), [&](const Record& rec) {
                return rec.ticket == frame->pts;
            });
            auto image = (frame->flags & AV_FRAME_FLAG_CORRUPT) || frame->decode_error_flags ?
                         nullptr : ImportFrame(*frame);
            av_frame_unref(frame);
            if (it == submitted.end() || !image) return false;
            frames.PushPresentOrder(owner, it->target.luma, std::move(image), it->target.id);
            submitted.erase(it);
        }
    }

    bool Decode(Slice bytes, Target dst, uint32_t owner, VideoSurfaces& frames) {
        if (av_new_packet(packet, int(bytes.size())) < 0) return false;
        std::memcpy(packet->data, bytes.data(), bytes.size());
        packet->pts = ++ticket;
        const int sent = avcodec_send_packet(codec, packet);
        av_packet_unref(packet);
        if (sent < 0) return false;
        if (submitted.size() == 64) submitted.pop_front();
        submitted.push_back({ticket,dst});
        return Receive(owner, frames);
    }
};

NvdecUnit::NvdecUnit() = default;
NvdecUnit::~NvdecUnit() = default;

bool NvdecUnit::Write(uint32_t index, uint32_t value, const Host1xIovaTable::Access& mem,
                      uint32_t owner, VideoSurfaces& surfaces) {
    if (index >= registers_.size()) return false;
    auto& r = registers_;
    r[index] = value;
    if (index != 0xc0) return true;
    if (r[0x100] & (1u<<27)) return false;
    const unsigned app = r[0x80];
    const unsigned format = r[0x100] & 15;
    const unsigned type = format ? format : app == 8 ? 3 : app == 17 ? 9 : app == 18 ? 10 : app;
    AVCodecID id{};
    unsigned descBytes, lengthWord;
    switch (type) {
    case 3: id = AV_CODEC_ID_H264; descBytes = 0x2d4; lengthWord = 0x48; break;
    case 7: id = AV_CODEC_ID_HEVC; descBytes = 0x38; lengthWord = 0x30; break;
    case 9: id = AV_CODEC_ID_VP9; descBytes = 0xf4; lengthWord = 0x30; break;
    case 10: id = AV_CODEC_ID_AV1; descBytes = 0x54; lengthWord = 0x50; break;
    default: return false;
    }
    Picture pic{};
    if (!mem.Read(Address(r[0x101]), pic.data.data(), descBytes)) return false;
    if (lengthWord == 0x30 ? pic.Word(0x34) != 0 : (pic.Word(0x30) & 1) != 0) return false;
    const uint32_t len = pic.Word(lengthWord), src = Address(r[0x102]);
    if (len == 0 || len > 32*1024*1024 || !mem.Readable(src,len)) return false;
    auto target = [&](unsigned slot) {
        const auto addr = Address(r[0x10c+slot]);
        return Target{addr, mem.Identity(addr)};
    };
    const unsigned slot = type == 3 ? (pic.Word(0xb4)>>2)&127 : type == 9 && r[0x10f] ? 3 : 0;
    if (slot > 16) return false;
    const Target dst = target(slot);
    if (!dst.id) return false;
    Bytes raw(len), assembled;
    if (!mem.Read(src, raw.data(), len)) return false;
    if (!ctx_) ctx_ = std::make_unique<Context>();
    if (!ctx_->Use(id)) return false;
    Vp9State vp = ctx_->vp;
    if (type == 3) {
        if (!AssembleAvc(pic, raw, assembled)) return false;
    } else if (type == 9 && r[0x170] && app != 17) {
        std::array<uint8_t,0xea0> probs{};
        if (!mem.Read(Address(r[0x170]), probs.data(), probs.size())) return false;
        if (!vp.Assemble(pic, raw, probs, {target(0),target(1),target(2)}, dst, assembled)) return false;
    } else {
        assembled.swap(raw);
    }
    if (!ctx_->Decode(assembled,dst,owner,surfaces)) {
        ctx_.reset();
        return false;
    }
    ctx_->vp = vp;
    return true;
}

} // namespace mariachii::video
