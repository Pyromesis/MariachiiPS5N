// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/mboot.h"

#ifndef MARIACHII_PUBLIC_BUILD

#include "kernel/ipc_hle.h"

#include <zstd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace mariachii::kernel {

namespace {

constexpr uint32_t kZstdFrameMagic = 0xFD2FB528u;
constexpr size_t kMaxDecompressedMbootBytes = 64u << 20;

void WriteU8(std::vector<uint8_t>& dst, uint8_t v) { dst.push_back(v); }

void WriteU16(std::vector<uint8_t>& dst, uint16_t v) {
    const size_t off = dst.size();
    dst.resize(off + 2u);
    std::memcpy(dst.data() + off, &v, 2u);
}

void WriteU32(std::vector<uint8_t>& dst, uint32_t v) {
    const size_t off = dst.size();
    dst.resize(off + 4u);
    std::memcpy(dst.data() + off, &v, 4u);
}

void WriteU64(std::vector<uint8_t>& dst, uint64_t v) {
    const size_t off = dst.size();
    dst.resize(off + 8u);
    std::memcpy(dst.data() + off, &v, 8u);
}

void WriteBytes(std::vector<uint8_t>& dst, const void* src, size_t n) {
    if (n == 0u) return;
    const size_t off = dst.size();
    dst.resize(off + n);
    std::memcpy(dst.data() + off, src, n);
}

struct Reader {
    const uint8_t* ptr = nullptr;
    size_t len = 0u;
    size_t pos = 0u;

    bool Has(size_t n) const { return n <= len && pos <= len - n; }

    bool ReadU8(uint8_t& out) {
        if (!Has(1u)) return false;
        out = ptr[pos++];
        return true;
    }

    bool ReadU16(uint16_t& out) {
        if (!Has(2u)) return false;
        std::memcpy(&out, ptr + pos, 2u);
        pos += 2u;
        return true;
    }

    bool ReadU32(uint32_t& out) {
        if (!Has(4u)) return false;
        std::memcpy(&out, ptr + pos, 4u);
        pos += 4u;
        return true;
    }

    bool ReadU64(uint64_t& out) {
        if (!Has(8u)) return false;
        std::memcpy(&out, ptr + pos, 8u);
        pos += 8u;
        return true;
    }

    bool ReadBytes(void* dst, size_t n) {
        if (!Has(n)) return false;
        if (n > 0u) std::memcpy(dst, ptr + pos, n);
        pos += n;
        return true;
    }
};

void EncodeEventPayload(const MbootEvent& ev, uint32_t version, std::vector<uint8_t>& pl) {
    pl.clear();
    switch (ev.kind) {
    case MbootEventKind::ConnectPort: {
        WriteU32(pl, ev.rec_out_handle);
        const uint16_t nlen = static_cast<uint16_t>(std::min<size_t>(ev.port_name.size(), 255u));
        WriteU16(pl, nlen);
        WriteBytes(pl, ev.port_name.data(), nlen);
        break;
    }
    case MbootEventKind::CloseHandle:
        break;
    case MbootEventKind::CpuMemoryUnmap:
        WriteU64(pl, ev.addr0);
        WriteU64(pl, ev.addr1);
        break;
    case MbootEventKind::VaProbe:
        WriteU64(pl, ev.addr0);
        WriteU64(pl, ev.addr1);
        WriteU64(pl, ev.addr2);
        break;
    case MbootEventKind::PresentMilestone:
        WriteU64(pl, ev.addr0);
        WriteU64(pl, ev.addr1);
        WriteU64(pl, ev.addr2);
        WriteU32(pl, ev.meta0);
        WriteU32(pl, ev.meta1);
        WriteU32(pl, ev.meta2);
        WriteU32(pl, ev.meta3);
        break;
    case MbootEventKind::GpfifoValidate: {
        const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(ev.gpfifo_entries.size(), 1024u));
        WriteU32(pl, cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            WriteU64(pl, ev.gpfifo_entries[i].gva);
            WriteU64(pl, ev.gpfifo_entries[i].len);
            WriteU64(pl, ev.gpfifo_entries[i].expected_cva);
        }
        break;
    }
    case MbootEventKind::SendSyncRequest: {
        WriteU32(pl, ev.expected_ipc_res);
        const uint16_t nw = static_cast<uint16_t>(std::min<size_t>(ev.tls_in.size(), 64u));
        WriteU16(pl, nw);
        if (nw > 0u) WriteBytes(pl, ev.tls_in.data(), static_cast<size_t>(nw) * 4u);

        const uint8_t nbufs = static_cast<uint8_t>(std::min<size_t>(ev.in_bufs.size(), 8u));
        WriteU8(pl, nbufs);
        for (uint8_t i = 0u; i < nbufs; ++i) {
            const auto& b = ev.in_bufs[i];
            const uint16_t blen = static_cast<uint16_t>(std::min<size_t>(b.data.size(), kMbootMaxInBufBytes));
            WriteU8(pl, b.desc_type);
            WriteU8(pl, b.desc_idx);
            WriteU16(pl, blen);
            WriteBytes(pl, b.data.data(), blen);
        }

        const uint8_t nh = static_cast<uint8_t>(std::min<size_t>(ev.rec_out_handles.size(), 16u));
        WriteU8(pl, nh);
        for (uint8_t i = 0u; i < nh; ++i) WriteU32(pl, ev.rec_out_handles[i]);

        const uint8_t nd = static_cast<uint8_t>(std::min<size_t>(ev.rec_out_domain_objs.size(), 16u));
        WriteU8(pl, nd);
        for (uint8_t i = 0u; i < nd; ++i) WriteU32(pl, ev.rec_out_domain_objs[i]);

        WriteU8(pl, static_cast<uint8_t>(ev.post.kind));
        if (ev.post.kind != MbootPostKind::None) {
            WriteU32(pl, ev.post.rec_id);
            WriteU32(pl, ev.post.aux0);
            WriteU32(pl, ev.post.aux1);
            WriteU64(pl, ev.post.gpu_va);
            WriteU64(pl, ev.post.expected_cva);
            const uint16_t olen = static_cast<uint16_t>(std::min<size_t>(ev.post.out_prefix.size(), 512u));
            const uint16_t ilen = static_cast<uint16_t>(std::min<size_t>(ev.post.inl_prefix.size(), 512u));
            WriteU16(pl, olen);
            WriteU16(pl, ilen);
            WriteBytes(pl, ev.post.out_prefix.data(), olen);
            WriteBytes(pl, ev.post.inl_prefix.data(), ilen);
        }
        if (version >= 2) {
            // Most boot calls return no data. Only store the optional checks when present.
            WriteU8(pl, ev.reply.copies);
            WriteU8(pl, ev.reply.words);
            WriteU8(pl, (ev.reply.mask ? 1u : 0u) | (ev.reply.digest ? 2u : 0u));
            if (ev.reply.mask) {
                WriteU32(pl, ev.reply.mask);
                WriteU32(pl, ev.reply.value);
            }
            if (ev.reply.digest) WriteU64(pl, ev.reply.digest);
        }
        break;
    }
    }
}

bool DecodeEventPayload(MbootEvent& ev, uint32_t version, const uint8_t* data, size_t len, std::string* err) {
    Reader r{data, len, 0u};
    switch (ev.kind) {
    case MbootEventKind::ConnectPort: {
        uint16_t nlen = 0u;
        if (!r.ReadU32(ev.rec_out_handle) || !r.ReadU16(nlen) || !r.Has(nlen)) {
            if (err) *err = "truncated ConnectPort payload";
            return false;
        }
        ev.port_name.resize(nlen);
        if (nlen > 0u) r.ReadBytes(ev.port_name.data(), nlen);
        return true;
    }
    case MbootEventKind::CloseHandle:
        return true;
    case MbootEventKind::CpuMemoryUnmap:
        if (!r.ReadU64(ev.addr0) || !r.ReadU64(ev.addr1)) {
            if (err) *err = "truncated CpuMemoryUnmap payload";
            return false;
        }
        return true;
    case MbootEventKind::VaProbe:
        if (!r.ReadU64(ev.addr0) || !r.ReadU64(ev.addr1) || !r.ReadU64(ev.addr2)) {
            if (err) *err = "truncated VaProbe payload";
            return false;
        }
        return true;
    case MbootEventKind::PresentMilestone:
        if (!r.ReadU64(ev.addr0) || !r.ReadU64(ev.addr1) || !r.ReadU64(ev.addr2) ||
            !r.ReadU32(ev.meta0) || !r.ReadU32(ev.meta1) || !r.ReadU32(ev.meta2) || !r.ReadU32(ev.meta3)) {
            if (err) *err = "truncated PresentMilestone payload";
            return false;
        }
        return true;
    case MbootEventKind::GpfifoValidate: {
        uint32_t cnt = 0u;
        if (!r.ReadU32(cnt) || cnt > 1024u) {
            if (err) *err = "invalid GpfifoValidate count";
            return false;
        }
        ev.gpfifo_entries.resize(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (!r.ReadU64(ev.gpfifo_entries[i].gva) ||
                !r.ReadU64(ev.gpfifo_entries[i].len) ||
                !r.ReadU64(ev.gpfifo_entries[i].expected_cva)) {
                if (err) *err = "truncated GpfifoValidate entry";
                return false;
            }
        }
        return true;
    }
    case MbootEventKind::SendSyncRequest: {
        uint16_t nw = 0u;
        if (!r.ReadU32(ev.expected_ipc_res) || !r.ReadU16(nw) || nw > 64u) {
            if (err) *err = "invalid SendSyncRequest TLS header";
            return false;
        }
        ev.tls_in.resize(nw);
        if (nw > 0u && !r.ReadBytes(ev.tls_in.data(), static_cast<size_t>(nw) * 4u)) {
            if (err) *err = "truncated SendSyncRequest TLS words";
            return false;
        }
        uint8_t nbufs = 0u;
        if (!r.ReadU8(nbufs) || nbufs > 8u) {
            if (err) *err = "invalid SendSyncRequest in_buf count";
            return false;
        }
        ev.in_bufs.resize(nbufs);
        for (uint8_t i = 0u; i < nbufs; ++i) {
            uint16_t blen = 0u;
            if (!r.ReadU8(ev.in_bufs[i].desc_type) || !r.ReadU8(ev.in_bufs[i].desc_idx) ||
                !r.ReadU16(blen) || blen > kMbootMaxInBufBytes) {
                if (err) *err = "invalid SendSyncRequest in_buf header";
                return false;
            }
            ev.in_bufs[i].data.resize(blen);
            if (blen > 0u && !r.ReadBytes(ev.in_bufs[i].data.data(), blen)) {
                if (err) *err = "truncated SendSyncRequest in_buf data";
                return false;
            }
        }
        uint8_t nh = 0u;
        if (!r.ReadU8(nh) || nh > 16u) {
            if (err) *err = "invalid SendSyncRequest out_handle count";
            return false;
        }
        ev.rec_out_handles.resize(nh);
        for (uint8_t i = 0u; i < nh; ++i) {
            if (!r.ReadU32(ev.rec_out_handles[i])) {
                if (err) *err = "truncated SendSyncRequest out_handle";
                return false;
            }
        }
        uint8_t nd = 0u;
        if (!r.ReadU8(nd) || nd > 16u) {
            if (err) *err = "invalid SendSyncRequest domain_obj count";
            return false;
        }
        ev.rec_out_domain_objs.resize(nd);
        for (uint8_t i = 0u; i < nd; ++i) {
            if (!r.ReadU32(ev.rec_out_domain_objs[i])) {
                if (err) *err = "truncated SendSyncRequest domain_obj";
                return false;
            }
        }
        uint8_t pk = 0u;
        if (!r.ReadU8(pk) || pk > static_cast<uint8_t>(MbootPostKind::AudOutOpen)) {
            if (err) *err = "invalid SendSyncRequest post_kind";
            return false;
        }
        ev.post.kind = static_cast<MbootPostKind>(pk);
        if (ev.post.kind != MbootPostKind::None) {
            uint16_t olen = 0u, ilen = 0u;
            if (!r.ReadU32(ev.post.rec_id) || !r.ReadU32(ev.post.aux0) || !r.ReadU32(ev.post.aux1) ||
                !r.ReadU64(ev.post.gpu_va) || !r.ReadU64(ev.post.expected_cva) ||
                !r.ReadU16(olen) || !r.ReadU16(ilen) || olen > 512u || ilen > 512u) {
                if (err) *err = "invalid SendSyncRequest post_assert header";
                return false;
            }
            ev.post.out_prefix.resize(olen);
            ev.post.inl_prefix.resize(ilen);
            if ((olen > 0u && !r.ReadBytes(ev.post.out_prefix.data(), olen)) ||
                (ilen > 0u && !r.ReadBytes(ev.post.inl_prefix.data(), ilen))) {
                if (err) *err = "truncated SendSyncRequest post_assert bytes";
                return false;
            }
        }
        if (version >= 2) {
            uint8_t fields = 0;
            auto& q = ev.reply;
            if (!r.ReadU8(q.copies) || q.copies > nh || !r.ReadU8(q.words) || q.words > 61u ||
                !r.ReadU8(fields) || fields > 3 ||
                ((fields & 1) && (!q.words || !r.ReadU32(q.mask) || !q.mask ||
                                  !r.ReadU32(q.value) || (q.value & ~q.mask))) ||
                ((fields & 2) && (!r.ReadU64(q.digest) || !q.digest))) {
                if (err) *err = "invalid SendSyncRequest reply check";
                return false;
            }
        }
        if (r.pos != len) {
            if (err) *err = "unexpected SendSyncRequest trailing data";
            return false;
        }
        return true;
    }
    }
    if (err) *err = "unknown MbootEventKind";
    return false;
}

} // namespace

const char* DecodeMbootReply(const MbootEvent& ev, const uint32_t* tls, MbootReply& reply) {
    reply = {};
    if (ev.tls_in.empty()) return "missing request header";
    const uint32_t type = ev.tls_in[0] & 0xFFFFu;
    // Both CMIF writers use type zero with no buffer descriptors.
    if (type < 15u && tls[0] != 0u) return "unexpected CMIF reply header";
    uint32_t raw = 2;
    if (tls[1] >> 31) {
        const uint32_t special = tls[raw++];
        if (special & 1u) raw += 2;
        reply.copies = (special >> 1) & 15u;
        const uint32_t moves = (special >> 5) & 15u;
        reply.handles = {tls + raw, reply.copies + moves};
        raw += reply.copies + moves;
    }
    const uint32_t words = tls[1] & 0x3FFu;
    if (!words || raw + words > 64u) return "invalid IPC reply length";
    if (type >= 15u) { // TIPC close and ordinary TIPC replies
        reply.result = tls[raw];
        reply.data = {tls + raw + 1u, words - 1u};
        return nullptr;
    }

    // The HLE CMIF writer includes four padding words in its raw length.
    const bool domain = (ev.flags & kMbootEvDomain) && (type == 4u || type == 6u);
    const uint32_t aligned = (raw + 3u) & ~3u;
    const uint32_t sf = aligned + (domain ? 4u : 0u);
    if (raw + words < sf + 8u || tls[sf] != 0x4F434653u) return "missing or truncated SFCO";
    const uint32_t end = raw + words - 4u;
    reply.result = tls[sf + 2u];
    const uint32_t objects = domain ? tls[aligned] : 0u;
    if (objects > end - (sf + 4u)) return "truncated domain objects";
    reply.data = {tls + sf + 4u, end - (sf + 4u) - objects};
    reply.objects = {tls + end - objects, objects};
    if ((type == 5u || type == 7u) && ev.aux1 == 0u && reply.result == 0u) {
        // ConvertCurrentObjectToDomain returns its root object as inline data.
        if (reply.data.empty()) return "missing root domain object";
        reply.objects = reply.data.first(1);
    }
    return nullptr;
}

MbootReplyCheck CheckMbootReply(const MbootEvent& ev, ServiceKind service, const MbootReply& reply,
                               std::span<const uint8_t> out, std::span<const uint8_t> inl) {
    MbootReplyCheck check{};
    check.copies = static_cast<uint8_t>(reply.copies);
    check.words = static_cast<uint8_t>(reply.data.size());
    if (reply.result || ev.tls_in.empty()) return check;
    const uint32_t type = ev.tls_in.front() & 0xFFFFu;
    const uint32_t cmd = ev.aux1;
    // Only deterministic fields are eligible. Handles and object IDs are
    // remapped separately. Exclude padding, timestamps and user settings.
    bool stable_array = false;
    if (type == 5 || type == 7) {
        if (cmd == 3) check.mask = 0xFFFFu; // QueryPointerBufferSize
    } else if (type == 4 || type == 6) {
        if (service == ServiceKind::Hid && cmd == 101) check.mask = UINT32_MAX;
        if (service == ServiceKind::Hid && cmd == 200) stable_array = true; // vibration device info
        if (ev.post.kind == MbootPostKind::NvIoctl) check.mask = UINT32_MAX;
    } else if (type >= 16 && service == ServiceKind::Nx2Gpu) {
        // Capabilities and virtual address partitions, never returned memory handles.
        stable_array = cmd == 11 || cmd == 33 || cmd == 41 || (cmd >= 201 && cmd <= 203);
    }
    if (stable_array) check.mask = UINT32_MAX;
    if (check.mask && !reply.data.empty()) check.value = reply.data.front() & check.mask;

    // FNV-1a over the stable tail or bounded output buffers. Include lengths so
    // a truncated buffer cannot masquerade as the start of the next one.
    uint64_t hash = 0xCBF29CE484222325ull;
    auto byte = [&](uint8_t value) { hash = (hash ^ value) * 0x100000001B3ull; };
    auto word = [&](uint32_t value) {
        for (unsigned shift = 0; shift < 32; shift += 8) byte(static_cast<uint8_t>(value >> shift));
    };
    if (stable_array && reply.data.size() > 1) {
        for (uint32_t value : reply.data.subspan(1)) word(value);
        check.digest = hash;
    } else if (ev.post.kind == MbootPostKind::NvIoctl && ev.post.aux1 == 0x4705u) {
        word(static_cast<uint32_t>(out.size()));
        for (size_t i = 0; i < out.size(); ++i) {
            if (i < 8 || i >= 16) byte(out[i]); // 8..15 mirror the caller's buffer pointer
        }
        word(static_cast<uint32_t>(inl.size()));
        for (uint8_t b : inl) byte(b);
        check.digest = hash;
    }
    return check;
}

uint64_t AnonProgramHash(uint64_t program_id) {
    // Irreversible salted FNV-1a mix so traces never contain raw commercial Program IDs.
    uint64_t h = 0xCBF29CE484222325ull ^ 0x4D424F4F54303031ull;
    for (int i = 0; i < 8; ++i) {
        h ^= (program_id >> (i * 8)) & 0xFFull;
        h *= 0x100000001B3ull;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h;
}

bool SerializeMboot(const MbootTrace& trace, std::vector<uint8_t>& out,
                    bool compress_zstd, std::string* err) {
    MbootHeader hdr = trace.header;
    std::memcpy(hdr.magic, kMbootMagic, sizeof(hdr.magic));
    if (hdr.version != 1u && hdr.version != kMbootVersion) {
        if (err) *err = "unsupported .mboot version";
        return false;
    }
    hdr.event_count = static_cast<uint32_t>(trace.events.size());

    std::vector<uint8_t> raw;
    raw.reserve(sizeof(MbootHeader) + trace.events.size() * 64u);
    WriteBytes(raw, &hdr, sizeof(hdr));

    std::vector<uint8_t> pl;
    for (const auto& ev : trace.events) {
        if (hdr.version >= 2 && (ev.reply.words > 61 || (ev.reply.mask && !ev.reply.words) ||
                                 (ev.reply.value & ~ev.reply.mask) || ev.reply.copies > ev.rec_out_handles.size())) {
            if (err) *err = "malformed recorded IPC reply";
            return false;
        }
        EncodeEventPayload(ev, hdr.version, pl);
        WriteU16(raw, static_cast<uint16_t>(ev.kind));
        WriteU16(raw, ev.flags);
        WriteU32(raw, ev.session_handle);
        WriteU32(raw, ev.aux0);
        WriteU32(raw, ev.aux1);
        WriteU64(raw, ev.expected_rc);
        WriteU32(raw, static_cast<uint32_t>(pl.size()));
        WriteU32(raw, ev.seq_index);
        WriteBytes(raw, pl.data(), pl.size());
    }

    if (!compress_zstd) {
        out = std::move(raw);
        return true;
    }

    const size_t bound = ZSTD_compressBound(raw.size());
    out.resize(bound);
    const size_t csz = ZSTD_compress(out.data(), out.size(), raw.data(), raw.size(), 3);
    if (ZSTD_isError(csz)) {
        if (err) *err = std::string("ZSTD_compress failed: ") + ZSTD_getErrorName(csz);
        out.clear();
        return false;
    }
    out.resize(csz);
    return true;
}

bool DeserializeMboot(const uint8_t* data, size_t size, MbootTrace& out, std::string* err) {
    out = {};
    if (data == nullptr || size < 4u) {
        if (err) *err = "empty or truncated .mboot buffer";
        return false;
    }

    std::vector<uint8_t> decompressed;
    const uint8_t* buf = data;
    size_t blen = size;

    uint32_t magic32 = 0u;
    std::memcpy(&magic32, data, 4u);
    if (magic32 == kZstdFrameMagic) {
        const unsigned long long fsz = ZSTD_getFrameContentSize(data, size);
        if (fsz == ZSTD_CONTENTSIZE_ERROR || fsz == ZSTD_CONTENTSIZE_UNKNOWN ||
            fsz > kMaxDecompressedMbootBytes) {
            if (err) *err = "invalid or oversized zstd .mboot frame";
            return false;
        }
        decompressed.resize(static_cast<size_t>(fsz));
        const size_t dsz = ZSTD_decompress(decompressed.data(), decompressed.size(), data, size);
        if (ZSTD_isError(dsz) || dsz != decompressed.size()) {
            if (err) *err = std::string("ZSTD_decompress failed: ") + ZSTD_getErrorName(dsz);
            return false;
        }
        buf = decompressed.data();
        blen = decompressed.size();
    }

    if (blen < sizeof(MbootHeader)) {
        if (err) *err = "truncated MbootHeader";
        return false;
    }

    Reader r{buf, blen, 0u};
    r.ReadBytes(&out.header, sizeof(MbootHeader));
    if (std::memcmp(out.header.magic, kMbootMagic, sizeof(kMbootMagic)) != 0) {
        if (err) *err = "bad MBOOT001 magic";
        return false;
    }
    if (out.header.version != 1u && out.header.version != kMbootVersion) {
        if (err) *err = "unsupported .mboot version";
        return false;
    }
    if (out.header.event_count > kMbootMaxEvents * 2u) {
        if (err) *err = "unreasonable .mboot event_count";
        return false;
    }

    out.events.reserve(out.header.event_count);
    for (uint32_t i = 0u; i < out.header.event_count; ++i) {
        MbootEvent ev{};
        uint16_t raw_kind = 0u;
        uint32_t pl_bytes = 0u;
        if (!r.ReadU16(raw_kind) || !r.ReadU16(ev.flags) ||
            !r.ReadU32(ev.session_handle) || !r.ReadU32(ev.aux0) || !r.ReadU32(ev.aux1) ||
            !r.ReadU64(ev.expected_rc) || !r.ReadU32(pl_bytes) || !r.ReadU32(ev.seq_index)) {
            if (err) *err = "truncated event header at index " + std::to_string(i);
            return false;
        }
        if (raw_kind < static_cast<uint16_t>(MbootEventKind::ConnectPort) ||
            raw_kind > static_cast<uint16_t>(MbootEventKind::VaProbe) ||
            !r.Has(pl_bytes)) {
            if (err) *err = "invalid event kind or payload size at index " + std::to_string(i);
            return false;
        }
        ev.kind = static_cast<MbootEventKind>(raw_kind);
        if (!DecodeEventPayload(ev, out.header.version, buf + r.pos, pl_bytes, err)) {
            if (err) *err = "event[" + std::to_string(i) + "]: " + *err;
            return false;
        }
        r.pos += pl_bytes;
        out.events.push_back(std::move(ev));
    }

    if (r.pos != blen) {
        if (err) *err = "trailing bytes after .mboot event stream";
        return false;
    }
    return true;
}

bool SaveMbootFile(const std::string& path, const MbootTrace& trace,
                   bool compress_zstd, std::string* err) {
    std::vector<uint8_t> bytes;
    if (!SerializeMboot(trace, bytes, compress_zstd, err)) return false;
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        if (err) *err = "failed to open for write: " + path;
        return false;
    }
    const size_t wr = bytes.empty() ? 0u : std::fwrite(bytes.data(), 1u, bytes.size(), fp);
    const bool ok = (wr == bytes.size()) && (std::fclose(fp) == 0);
    if (!ok && err) *err = "short write or close failed: " + path;
    return ok;
}

bool LoadMbootFile(const std::string& path, MbootTrace& out, std::string* err) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        if (err) *err = "failed to open: " + path;
        return false;
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        if (err) *err = "fseek failed: " + path;
        return false;
    }
    const long sz = std::ftell(fp);
    if (sz <= 0 || static_cast<size_t>(sz) > kMaxDecompressedMbootBytes) {
        std::fclose(fp);
        if (err) *err = "empty or oversized .mboot file: " + path;
        return false;
    }
    std::fseek(fp, 0, SEEK_SET);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    const size_t rd = std::fread(bytes.data(), 1u, bytes.size(), fp);
    std::fclose(fp);
    if (rd != bytes.size()) {
        if (err) *err = "short read: " + path;
        return false;
    }
    return DeserializeMboot(bytes.data(), bytes.size(), out, err);
}

MbootRecorder::MbootRecorder() {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
#ifdef PTHREAD_PRIO_INHERIT
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
#endif
    pthread_mutex_init(&mtx_, &attr);
    pthread_mutexattr_destroy(&attr);
}

MbootRecorder::~MbootRecorder() {
    pthread_mutex_destroy(&mtx_);
}

void MbootRecorder::Start(uint64_t program_id, uint32_t max_presents, const char* build_rev) {
    pthread_mutex_lock(&mtx_);
    trace_ = {};
    trace_.header.program_id_class = static_cast<uint8_t>((program_id >> 56) & 0xFFu);
    trace_.header.anon_title_hash = AnonProgramHash(program_id);
    if (build_rev && build_rev[0]) {
        std::snprintf(trace_.header.build_rev, sizeof(trace_.header.build_rev), "%.31s", build_rev);
    }
    max_presents_ = (max_presents >= 1u) ? max_presents : 180u;
    approx_payload_bytes_ = 0u;
    trace_.events.reserve(4096u);
    recording_.store(true, std::memory_order_release);
    pthread_mutex_unlock(&mtx_);
}

void MbootRecorder::Stop() {
    recording_.store(false, std::memory_order_release);
}

void MbootRecorder::Clear() {
    pthread_mutex_lock(&mtx_);
    recording_.store(false, std::memory_order_release);
    trace_ = {};
    approx_payload_bytes_ = 0u;
    pthread_mutex_unlock(&mtx_);
}

bool MbootRecorder::HasTrace() const {
    pthread_mutex_lock(&mtx_);
    const bool has = !trace_.events.empty();
    pthread_mutex_unlock(&mtx_);
    return has;
}

bool MbootRecorder::CanAppendLocked(size_t extra_bytes) {
    if (!recording_.load(std::memory_order_relaxed)) return false;
    if (trace_.events.size() >= kMbootMaxEvents ||
        approx_payload_bytes_ + extra_bytes > kMbootMaxPayloadBytes) {
        trace_.header.flags |= kMbootFlagTruncated;
        recording_.store(false, std::memory_order_release);
        return false;
    }
    approx_payload_bytes_ += extra_bytes;
    return true;
}

void MbootRecorder::RecordConnectPort(const char* name, uint64_t rc, uint32_t out_handle) {
    if (!recording_.load(std::memory_order_acquire)) return;
    pthread_mutex_lock(&mtx_);
    const size_t nlen = name ? std::strlen(name) : 0u;
    if (CanAppendLocked(48u + nlen)) {
        MbootEvent ev{};
        ev.kind = MbootEventKind::ConnectPort;
        ev.seq_index = static_cast<uint32_t>(trace_.events.size());
        ev.expected_rc = rc;
        ev.rec_out_handle = out_handle;
        if (name && nlen > 0u) ev.port_name.assign(name, std::min<size_t>(nlen, 255u));
        trace_.events.push_back(std::move(ev));
    }
    pthread_mutex_unlock(&mtx_);
}

void MbootRecorder::RecordCloseHandle(uint32_t handle, uint64_t rc) {
    if (!recording_.load(std::memory_order_acquire)) return;
    pthread_mutex_lock(&mtx_);
    if (CanAppendLocked(32u)) {
        MbootEvent ev{};
        ev.kind = MbootEventKind::CloseHandle;
        ev.seq_index = static_cast<uint32_t>(trace_.events.size());
        ev.session_handle = handle;
        ev.expected_rc = rc;
        trace_.events.push_back(std::move(ev));
    }
    pthread_mutex_unlock(&mtx_);
}

void MbootRecorder::RecordCpuMemoryUnmap(uint64_t cpu_va, uint64_t size) {
    if (!recording_.load(std::memory_order_acquire)) return;
    pthread_mutex_lock(&mtx_);
    if (CanAppendLocked(48u)) {
        MbootEvent ev{};
        ev.kind = MbootEventKind::CpuMemoryUnmap;
        ev.seq_index = static_cast<uint32_t>(trace_.events.size());
        ev.addr0 = cpu_va;
        ev.addr1 = size;
        trace_.events.push_back(std::move(ev));
    }
    pthread_mutex_unlock(&mtx_);
}

void MbootRecorder::RecordGpfifoValidate(uint32_t nv_fd, const MbootGpfifoEntry* entries, size_t count,
                                         uint32_t total_entries_checked, uint32_t unmapped_count) {
    if (!recording_.load(std::memory_order_acquire)) return;
    pthread_mutex_lock(&mtx_);
    trace_.header.flags |= kMbootFlagHasGpfifo;
    trace_.header.total_gpfifo_checks += total_entries_checked;
    trace_.header.total_unmapped_gpfifo += unmapped_count;
    const size_t take = std::min<size_t>(count, kMbootMaxGpfifoSampleEntries);
    if (take > 0u && entries != nullptr && CanAppendLocked(48u + take * 24u)) {
        MbootEvent ev{};
        ev.kind = MbootEventKind::GpfifoValidate;
        ev.seq_index = static_cast<uint32_t>(trace_.events.size());
        ev.aux0 = nv_fd;
        ev.aux1 = unmapped_count;
        ev.gpfifo_entries.assign(entries, entries + take);
        trace_.events.push_back(std::move(ev));
    }
    pthread_mutex_unlock(&mtx_);
}

void MbootRecorder::RecordPresentMilestone(uint64_t present_seq, uint64_t rt_va, uint64_t expected_rt_cva,
                                           uint32_t swap_interval, uint32_t req_hz,
                                           uint32_t shown_size, uint32_t flags) {
    if (!recording_.load(std::memory_order_acquire)) return;
    pthread_mutex_lock(&mtx_);
    trace_.header.target_presents = present_seq;
    if (CanAppendLocked(72u)) {
        MbootEvent ev{};
        ev.kind = MbootEventKind::PresentMilestone;
        ev.seq_index = static_cast<uint32_t>(trace_.events.size());
        ev.addr0 = present_seq;
        ev.addr1 = rt_va;
        ev.addr2 = expected_rt_cva;
        ev.meta0 = swap_interval;
        ev.meta1 = req_hz;
        ev.meta2 = shown_size;
        ev.meta3 = flags;
        trace_.events.push_back(std::move(ev));
    }
    if (present_seq >= max_presents_) {
        recording_.store(false, std::memory_order_release);
    }
    pthread_mutex_unlock(&mtx_);
}

void MbootRecorder::RecordSendSyncRequest(MbootEvent&& ev, ServiceKind service, const uint32_t* tls) {
    if (!recording_.load(std::memory_order_acquire)) return;
    const uint32_t type = ev.tls_in.empty() ? 0u : ev.tls_in.front() & 0xFFFFu;
    if (type != 2u && type != 15u) {
        MbootReply reply;
        if (DecodeMbootReply(ev, tls, reply)) {
            ev.reply.words = UINT8_MAX; // never publish a malformed capture as a passing reference
        } else {
            ev.reply = CheckMbootReply(ev, service, reply, ev.post.out_prefix, ev.post.inl_prefix);
            if (ev.post.kind == MbootPostKind::NvIoctl && ev.post.aux1 == 0x4705u) {
                ev.post.out_prefix.clear();
                ev.post.inl_prefix.clear();
            }
        }
    }
    size_t extra = 51u + (ev.reply.mask ? 8u : 0u) + (ev.reply.digest ? 8u : 0u) + ev.tls_in.size() * 4u +
                   ev.rec_out_handles.size() * 4u +
                   ev.rec_out_domain_objs.size() * 4u +
                   ev.post.out_prefix.size() + ev.post.inl_prefix.size();
    for (const auto& b : ev.in_bufs) extra += 4u + b.data.size();
    pthread_mutex_lock(&mtx_);
    if (CanAppendLocked(extra)) {
        ev.kind = MbootEventKind::SendSyncRequest;
        ev.seq_index = static_cast<uint32_t>(trace_.events.size());
        if (ev.expected_rc != 0ull && (ev.flags & kMbootEvAllowError) == 0u) {
            ++trace_.header.total_fatal_errors;
        }
        trace_.events.push_back(std::move(ev));
    }
    pthread_mutex_unlock(&mtx_);
}

bool MbootRecorder::ExportCompressed(std::vector<uint8_t>& out, std::string* err) {
    MbootTrace snap;
    pthread_mutex_lock(&mtx_);
    if (trace_.events.empty()) {
        pthread_mutex_unlock(&mtx_);
        if (err) *err = "no .mboot events recorded (arm mboot_arm before soft-restart or create mboot.flag)";
        return false;
    }
    snap = trace_;
    pthread_mutex_unlock(&mtx_);
    return SerializeMboot(snap, out, true, err);
}

std::string MbootRecorder::StatusJson(uint32_t armed_presents) const {
    pthread_mutex_lock(&mtx_);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"armed_presents\":%u,\"recording\":%s,\"events\":%zu,"
                  "\"presents\":%llu,\"max_presents\":%u,\"payload_bytes\":%zu,"
                  "\"gpfifo_checks\":%llu,\"unmapped_gpfifo\":%llu,\"truncated\":%s}\n",
                  armed_presents,
                  recording_.load(std::memory_order_relaxed) ? "true" : "false",
                  trace_.events.size(),
                  static_cast<unsigned long long>(trace_.header.target_presents),
                  max_presents_,
                  approx_payload_bytes_,
                  static_cast<unsigned long long>(trace_.header.total_gpfifo_checks),
                  static_cast<unsigned long long>(trace_.header.total_unmapped_gpfifo),
                  (trace_.header.flags & kMbootFlagTruncated) ? "true" : "false");
    pthread_mutex_unlock(&mtx_);
    return std::string(buf);
}

} // namespace mariachii::kernel

#endif // MARIACHII_PUBLIC_BUILD
