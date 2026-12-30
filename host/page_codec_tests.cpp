// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "memory/page_codec.h"

#include <zstd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {

using mariachii::memory::PageCodec;

int g_failures = 0;

void CheckImpl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [page_codec_tests.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) CheckImpl((expr), #expr, __LINE__)

struct Rng64 {
    uint64_t state;
    explicit Rng64(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t Next() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    uint32_t NextU32() { return static_cast<uint32_t>(Next() >> 32); }
};

uint32_t TestCrc32c(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

size_t BuildForgedPacket(uint8_t* dst, size_t dst_cap, PageCodec::Tier tier, uint8_t flags,
                         uint8_t reserved, const uint8_t* payload, uint32_t payload_size,
                         uint32_t magic = PageCodec::kMagic, uint8_t version = PageCodec::kVersion) {
    if (dst_cap < sizeof(PageCodec::Header) + payload_size) {
        return 0;
    }
    PageCodec::Header hdr{};
    hdr.magic = magic;
    hdr.version = version;
    hdr.tier = static_cast<uint8_t>(tier);
    hdr.flags = flags;
    hdr.reserved = reserved;
    hdr.payload_size = payload_size;
    hdr.crc32c = 0;
    std::memcpy(dst, &hdr, sizeof(hdr));
    if (payload_size > 0 && payload != nullptr) {
        std::memcpy(dst + sizeof(hdr), payload, payload_size);
    }
    // Compute CRC32C over Header[0..12) + payload[0..payload_size).
    uint32_t crc = 0xFFFFFFFFu;
    auto feed = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            crc ^= p[i];
            for (int b = 0; b < 8; ++b) {
                const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
                crc = (crc >> 1) ^ (0x82F63B78u & mask);
            }
        }
    };
    feed(dst, 12u);
    if (payload_size > 0 && payload != nullptr) {
        feed(dst + sizeof(hdr), payload_size);
    }
    crc ^= 0xFFFFFFFFu;
    std::memcpy(dst + 12u, &crc, sizeof(crc));
    return sizeof(hdr) + payload_size;
}

enum class PageClass : uint8_t {
    AllZero = 0,
    UniformFill = 1,
    SparseZero = 2,
    Float32VertexArray = 3,
    PointerTable64 = 4,
    MixedGameStruct = 5,
    HighEntropyRandom = 6,
};

const char* PageClassName(PageClass c) {
    switch (c) {
        case PageClass::AllZero: return "AllZero";
        case PageClass::UniformFill: return "UniformFill";
        case PageClass::SparseZero: return "SparseZero";
        case PageClass::Float32VertexArray: return "Float32VertexArray";
        case PageClass::PointerTable64: return "PointerTable64";
        case PageClass::MixedGameStruct: return "MixedGameStruct";
        case PageClass::HighEntropyRandom: return "HighEntropyRandom";
    }
    return "Unknown";
}

void FillFloat32VertexPage(uint8_t* page, Rng64& rng) {
    constexpr size_t kFloats = PageCodec::kPageSize / sizeof(float);
    for (size_t i = 0; i < kFloats; i += 4) {
        const float base = static_cast<float>((i / 4) & 63u) * 0.25f;
        const uint32_t r = rng.NextU32();
        const float v[4] = {
            base + static_cast<float>(r & 0xFFu) * 0.001f,
            -base + static_cast<float>((r >> 8) & 0xFFu) * 0.002f,
            12.5f + static_cast<float>((r >> 16) & 0xFFu) * 0.0005f,
            1.0f,
        };
        std::memcpy(page + i * sizeof(float), v, sizeof(v));
    }
}

void FillPointerTable64Page(uint8_t* page, Rng64& rng) {
    constexpr size_t kPtrs = PageCodec::kPageSize / sizeof(uint64_t);
    const uint64_t bases[4] = {
        0x0000000800000000ull,
        0x0000000810000000ull,
        0x0000001000000000ull,
        0x0000001040000000ull,
    };
    for (size_t i = 0; i < kPtrs; ++i) {
        uint64_t val = 0ull;
        if ((i & 7u) != 7u) {
            const uint64_t b = bases[(i >> 2) & 3u];
            const uint64_t off = (static_cast<uint64_t>(i * 64u) + (rng.Next() & 0x0FFFull)) & 0x0FFFFFFFull;
            val = b | off;
        }
        std::memcpy(page + i * sizeof(uint64_t), &val, sizeof(val));
    }
}

void FillMixedGameStructPage(uint8_t* page, Rng64& rng) {
    // 1024 structs of 64 bytes each: id, flags, pos[3], vel[3], table[4], pad.
    for (size_t i = 0; i < 1024u; ++i) {
        uint8_t* s = page + i * 64u;
        const uint32_t id = static_cast<uint32_t>(0x1000u + (i >> 2));
        const uint32_t flags = static_cast<uint32_t>((i & 7u) | ((i & 1u) ? 0x100u : 0x200u));
        std::memcpy(s + 0, &id, 4);
        std::memcpy(s + 4, &flags, 4);
        float pos[3] = {
            static_cast<float>(i & 31u) * 1.5f,
            2.0f + static_cast<float>((rng.NextU32() & 63u)) * 0.01f,
            -4.0f + static_cast<float>(i & 15u) * 0.5f,
        };
        std::memcpy(s + 8, pos, sizeof(pos));
        std::memset(s + 20, 0, 12);
        const uint64_t ptr = 0x0000000820000000ull + ((i * 128u) & 0xFFFFu);
        std::memcpy(s + 32, &ptr, 8);
        const uint32_t tag = static_cast<uint32_t>(rng.NextU32() & 0x0FFFu);
        std::memcpy(s + 40, &tag, 4);
        std::memset(s + 44, static_cast<int>(i & 3u), 20);
    }
}

void FillSparseZeroPage(uint8_t* page, size_t active_lines, Rng64& rng) {
    std::memset(page, 0, PageCodec::kPageSize);
    for (size_t k = 0; k < active_lines; ++k) {
        const size_t line = (k * 97u + (rng.NextU32() & 7u)) % PageCodec::kSparseNumLines;
        uint8_t* dst = page + line * PageCodec::kSparseLineBytes;
        for (size_t w = 0; w < 8; ++w) {
            const uint64_t val = (rng.Next() & 0x00FFFFFF00FFFFFFull) | 1ull;
            std::memcpy(dst + w * 8, &val, 8);
        }
    }
}

void FillHighEntropyRandomPage(uint8_t* page, Rng64& rng) {
    constexpr size_t kWords = PageCodec::kPageSize / sizeof(uint64_t);
    for (size_t i = 0; i < kWords; ++i) {
        const uint64_t w = rng.Next();
        std::memcpy(page + i * sizeof(uint64_t), &w, sizeof(w));
    }
}

void FillUniformPage(uint8_t* page, uint64_t pattern64) {
    constexpr size_t kWords = PageCodec::kPageSize / sizeof(uint64_t);
    for (size_t i = 0; i < kWords; ++i) {
        std::memcpy(page + i * sizeof(uint64_t), &pattern64, sizeof(pattern64));
    }
}

void FillPageClass(PageClass cls, uint8_t* page, Rng64& rng) {
    switch (cls) {
        case PageClass::AllZero:
            std::memset(page, 0, PageCodec::kPageSize);
            break;
        case PageClass::UniformFill: {
            const uint64_t pat = (rng.NextU32() & 1u)
                                     ? 0x1234567812345678ull
                                     : 0xDEADBEEFCAFEBABEull;
            FillUniformPage(page, pat);
            break;
        }
        case PageClass::SparseZero:
            FillSparseZeroPage(page, 48u, rng);
            break;
        case PageClass::Float32VertexArray:
            FillFloat32VertexPage(page, rng);
            break;
        case PageClass::PointerTable64:
            FillPointerTable64Page(page, rng);
            break;
        case PageClass::MixedGameStruct:
            FillMixedGameStructPage(page, rng);
            break;
        case PageClass::HighEntropyRandom:
            FillHighEntropyRandomPage(page, rng);
            break;
    }
}

struct TestScratch {
    alignas(64) uint8_t src[PageCodec::kPageSize]{};
    alignas(64) uint8_t enc[PageCodec::kPageSize + 4096u]{};
    alignas(64) uint8_t enc_scalar[PageCodec::kPageSize + 4096u]{};
    alignas(64) uint8_t dec[PageCodec::kPageSize]{};
    alignas(64) uint8_t shuf_a[PageCodec::kPageSize]{};
    alignas(64) uint8_t shuf_b[PageCodec::kPageSize]{};
    alignas(64) uint8_t unshuf_a[PageCodec::kPageSize]{};
    alignas(64) uint8_t unshuf_b[PageCodec::kPageSize]{};
    PageCodec::EncoderContext ectx;
    PageCodec::DecoderContext dctx;
};

void TestApiAndCorruption(TestScratch& ts) {
    CHECK(ts.ectx.IsInitialized());
    CHECK(ts.dctx.IsInitialized());

    // 1. Re-init & Shutdown lifecycle.
    {
        PageCodec::EncoderContext tmp_e;
        CHECK(!tmp_e.IsInitialized());
        CHECK(tmp_e.Init());
        CHECK(tmp_e.IsInitialized());
        CHECK(tmp_e.ZstdCCtxRaw() != nullptr);
        tmp_e.Shutdown();
        CHECK(!tmp_e.IsInitialized());
        CHECK(tmp_e.Init());
        CHECK(tmp_e.IsInitialized());
        tmp_e.Shutdown();

        PageCodec::DecoderContext tmp_d;
        CHECK(!tmp_d.IsInitialized());
        CHECK(tmp_d.Init());
        CHECK(tmp_d.IsInitialized());
    }

    // 2. Encode boundary & dst_cap checks.
    std::memset(ts.src, 0, PageCodec::kPageSize);
    for (size_t cap : {size_t{0}, size_t{1}, size_t{15}}) {
        auto r = PageCodec::EncodePage(ts.src, ts.enc, cap, ts.ectx, PageCodec::Mode::Balanced);
        CHECK(r.tier == PageCodec::Tier::Incompressible && r.encoded_size == 0);
    }
    {
        auto r = PageCodec::EncodePage(ts.src, ts.enc, 16u, ts.ectx, PageCodec::Mode::Balanced);
        CHECK(r.tier == PageCodec::Tier::Zero && r.encoded_size == 16u);
        CHECK(PageCodec::HasValidMagic(ts.enc, r.encoded_size));
        CHECK(PageCodec::VerifyHeaderAndPayload(ts.enc, r.encoded_size));
        // ctx == nullptr must succeed for Tier-0.
        CHECK(PageCodec::DecodePage(ts.enc, r.encoded_size, ts.dec, PageCodec::kPageSize, nullptr));
        CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);
        // max_accept_bytes < 16 must reject.
        auto r2 = PageCodec::EncodePage(ts.src, ts.enc, 64u, ts.ectx, PageCodec::Mode::Balanced, 15u);
        CHECK(r2.tier == PageCodec::Tier::Incompressible && r2.encoded_size == 0);
    }

    // Uniform32 / Uniform64 boundary caps.
    FillUniformPage(ts.src, 0xAABBCCDDAABBCCDDull);
    CHECK(PageCodec::EncodePage(ts.src, ts.enc, 19u, ts.ectx, PageCodec::Mode::Balanced).encoded_size == 0);
    {
        auto r = PageCodec::EncodePage(ts.src, ts.enc, 20u, ts.ectx, PageCodec::Mode::Balanced);
        CHECK(r.tier == PageCodec::Tier::Uniform32 && r.encoded_size == 20u);
        CHECK(PageCodec::DecodePage(ts.enc, r.encoded_size, ts.dec, PageCodec::kPageSize, nullptr));
        CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);
    }

    FillUniformPage(ts.src, 0x1122334455667788ull);
    CHECK(PageCodec::EncodePage(ts.src, ts.enc, 23u, ts.ectx, PageCodec::Mode::Balanced).encoded_size == 0);
    {
        auto r = PageCodec::EncodePage(ts.src, ts.enc, 24u, ts.ectx, PageCodec::Mode::Balanced);
        CHECK(r.tier == PageCodec::Tier::Uniform64 && r.encoded_size == 24u);
        CHECK(PageCodec::DecodePage(ts.enc, r.encoded_size, ts.dec, PageCodec::kPageSize, nullptr));
        CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);
    }

    // 3. Verify CRC32C helper matches EncodePage header CRC.
    {
        PageCodec::Header hdr{};
        CHECK(PageCodec::VerifyHeaderAndPayload(ts.enc, 24u, &hdr));
        uint8_t tmp_hdr_payload[20]{};
        std::memcpy(tmp_hdr_payload, ts.enc, 12u);
        std::memcpy(tmp_hdr_payload + 12u, ts.enc + 16u, 8u);
        CHECK(TestCrc32c(tmp_hdr_payload, sizeof(tmp_hdr_payload)) == hdr.crc32c);
    }

    // 4. Null/truncation/dst_cap failures on DecodePage & VerifyHeaderAndPayload.
    CHECK(!PageCodec::HasValidMagic(nullptr, 16u));
    CHECK(!PageCodec::HasValidMagic(ts.enc, 3u));
    CHECK(!PageCodec::VerifyHeaderAndPayload(nullptr, 24u));
    CHECK(!PageCodec::DecodePage(nullptr, 24u, ts.dec, PageCodec::kPageSize, &ts.dctx));
    CHECK(!PageCodec::DecodePage(ts.enc, 24u, nullptr, PageCodec::kPageSize, &ts.dctx));
    CHECK(!PageCodec::DecodePage(ts.enc, 24u, ts.dec, PageCodec::kPageSize - 1u, &ts.dctx));
    for (size_t trunc = 0; trunc < 24u; ++trunc) {
        CHECK(!PageCodec::VerifyHeaderAndPayload(ts.enc, trunc));
        CHECK(!PageCodec::DecodePage(ts.enc, trunc, ts.dec, PageCodec::kPageSize, &ts.dctx));
    }
    CHECK(!PageCodec::VerifyHeaderAndPayload(ts.enc, 25u));
    CHECK(!PageCodec::DecodePage(ts.enc, 25u, ts.dec, PageCodec::kPageSize, &ts.dctx));

    // 5. Single-bit flips across every byte of a compressed packet.
    {
        Rng64 rng(4242);
        FillMixedGameStructPage(ts.src, rng);
        auto r = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, PageCodec::Mode::Balanced);
        CHECK(r.encoded_size > sizeof(PageCodec::Header));
        for (size_t pos = 0; pos < r.encoded_size; ++pos) {
            if (pos >= 16u && pos + 8u < r.encoded_size && (pos & 15u) != 0u) {
                continue; // Sample payload offsets while testing 100% of header + edges.
            }
            ts.enc[pos] ^= 0x01u;
            CHECK(!PageCodec::VerifyHeaderAndPayload(ts.enc, r.encoded_size));
            CHECK(!PageCodec::DecodePage(ts.enc, r.encoded_size, ts.dec, PageCodec::kPageSize, &ts.dctx));
            ts.enc[pos] ^= 0x01u;
        }
        CHECK(PageCodec::DecodePage(ts.enc, r.encoded_size, ts.dec, PageCodec::kPageSize, &ts.dctx));
        CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);
    }

    // 6. ctx == nullptr checks for Tier::Zstd and shuffled Tier::Lz4.
    {
        Rng64 rng(777);
        FillFloat32VertexPage(ts.src, rng);
        auto r_zstd = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, PageCodec::Mode::MaxRatio);
        CHECK(r_zstd.tier == PageCodec::Tier::Zstd && r_zstd.encoded_size > 16u);
        CHECK(!PageCodec::DecodePage(ts.enc, r_zstd.encoded_size, ts.dec, PageCodec::kPageSize, nullptr));
        CHECK(PageCodec::DecodePage(ts.enc, r_zstd.encoded_size, ts.dec, PageCodec::kPageSize, &ts.dctx));
        CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);

        auto r_lz4 = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, PageCodec::Mode::FastLatency);
        CHECK(r_lz4.tier == PageCodec::Tier::Lz4 && r_lz4.encoded_size > 16u);
        if (r_lz4.flags != PageCodec::kFlagNone) {
            CHECK(!PageCodec::DecodePage(ts.enc, r_lz4.encoded_size, ts.dec, PageCodec::kPageSize, nullptr));
        }
        CHECK(PageCodec::DecodePage(ts.enc, r_lz4.encoded_size, ts.dec, PageCodec::kPageSize, &ts.dctx));
        CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);

        // Unshuffled LZ4 must decode cleanly even with ctx == nullptr.
        Rng64 rng2(888);
        FillMixedGameStructPage(ts.src, rng2);
        // Forge unshuffled valid LZ4 packet from raw compress of MixedGameStruct if FastLatency chose unshuffled.
        auto r_mix = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, PageCodec::Mode::FastLatency);
        if (r_mix.tier == PageCodec::Tier::Lz4 && r_mix.flags == PageCodec::kFlagNone) {
            CHECK(PageCodec::DecodePage(ts.enc, r_mix.encoded_size, ts.dec, PageCodec::kPageSize, nullptr));
            CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);
        }
    }

    // 7. Forged valid-CRC packets with invalid header semantics & malformed LZ4/Tier-0/Zstd payloads.
    auto check_forged_reject = [&](PageCodec::Tier tier, uint8_t flags, uint8_t reserved,
                                   const uint8_t* payload, uint32_t payload_sz,
                                   bool expect_hdr_ok,
                                   uint32_t magic = PageCodec::kMagic,
                                   uint8_t version = PageCodec::kVersion) {
        const size_t n = BuildForgedPacket(ts.enc, sizeof(ts.enc), tier, flags, reserved,
                                           payload, payload_sz, magic, version);
        CHECK(n > 0);
        CHECK(PageCodec::VerifyHeaderAndPayload(ts.enc, n) == expect_hdr_ok);
        CHECK(!PageCodec::DecodePage(ts.enc, n, ts.dec, PageCodec::kPageSize, &ts.dctx));
    };

    const uint8_t dummy16[16]{};
    // Bad magic / version / tier / reserved / flags.
    check_forged_reject(PageCodec::Tier::Zero, 0, 0, nullptr, 0, false, 0xDEADBEEFu, PageCodec::kVersion);
    check_forged_reject(PageCodec::Tier::Zero, 0, 0, nullptr, 0, false, PageCodec::kMagic, 0u);
    check_forged_reject(PageCodec::Tier::Zero, 0, 0, nullptr, 0, false, PageCodec::kMagic, 2u);
    check_forged_reject(static_cast<PageCodec::Tier>(0), 0, 0, nullptr, 0, false);
    check_forged_reject(static_cast<PageCodec::Tier>(7), 0, 0, nullptr, 0, false);
    check_forged_reject(static_cast<PageCodec::Tier>(255), 0, 0, nullptr, 0, false);
    check_forged_reject(PageCodec::Tier::Zero, 0, 1, nullptr, 0, false);
    check_forged_reject(PageCodec::Tier::Lz4,
                        static_cast<uint8_t>(PageCodec::kFlagShuffled4 | PageCodec::kFlagShuffled8),
                        0, dummy16, 4, false);
    check_forged_reject(PageCodec::Tier::Lz4, 0x04u, 0, dummy16, 4, false);
    check_forged_reject(PageCodec::Tier::Zero, PageCodec::kFlagShuffled4, 0, nullptr, 0, false);
    check_forged_reject(PageCodec::Tier::Uniform32, PageCodec::kFlagShuffled8, 0, dummy16, 4, false);
    check_forged_reject(PageCodec::Tier::Uniform64, PageCodec::kFlagShuffled4, 0, dummy16, 8, false);
    check_forged_reject(PageCodec::Tier::Sparse64B, PageCodec::kFlagShuffled4, 0, dummy16, 16, false);

    // Tier-0 payload size / popcnt mismatches (forged CRC).
    // VerifyHeaderAndPayload enforces Tier-0 payload_size bounds directly;
    // Sparse64B popcnt mismatch is caught during DecodePage.
    check_forged_reject(PageCodec::Tier::Zero, 0, 0, dummy16, 4, false);
    check_forged_reject(PageCodec::Tier::Uniform32, 0, 0, nullptr, 0, false);
    check_forged_reject(PageCodec::Tier::Uniform32, 0, 0, dummy16, 8, false);
    check_forged_reject(PageCodec::Tier::Uniform64, 0, 0, dummy16, 4, false);
    check_forged_reject(PageCodec::Tier::Uniform64, 0, 0, dummy16, 12, false);
    {
        uint8_t bad_sparse[128 + 64]{};
        // Header claims payload_size=127 (< 128).
        check_forged_reject(PageCodec::Tier::Sparse64B, 0, 0, bad_sparse, 127u, false);
        // Header claims payload_size=128, but nz_mask has 1 bit set (expects 192 bytes).
        bad_sparse[0] = 1u;
        check_forged_reject(PageCodec::Tier::Sparse64B, 0, 0, bad_sparse, 128u, true);
        // Header claims payload_size=192, but nz_mask has 0 bits set (expects 128 bytes).
        bad_sparse[0] = 0u;
        check_forged_reject(PageCodec::Tier::Sparse64B, 0, 0, bad_sparse, 192u, true);
    }

    // Forged valid CRC with malformed LZ4 block streams:
    // (a) offset == 0: 1 literal ('A'), then offset=0x0000.
    {
        const uint8_t lz4_off0[] = {0x10u, 0x41u, 0x00u, 0x00u};
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_off0, sizeof(lz4_off0), true);
    }
    // (b) offset > op - dst: 2 literals, then offset=5 (> 2).
    {
        const uint8_t lz4_off_oob[] = {0x20u, 0x41u, 0x42u, 0x05u, 0x00u};
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_off_oob, sizeof(lz4_off_oob), true);
    }
    // (c) truncated literal length varint: token=0xF0, 0xFF, EOF.
    {
        const uint8_t lz4_trunc_lit_varint[] = {0xF0u, 0xFFu};
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_trunc_lit_varint, sizeof(lz4_trunc_lit_varint), true);
    }
    // (d) truncated match length varint: 1 literal, offset=1, match_len=15+..., EOF.
    {
        const uint8_t lz4_trunc_match_varint[] = {0x1Fu, 0x41u, 0x01u, 0x00u, 0xFFu};
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_trunc_match_varint, sizeof(lz4_trunc_match_varint), true);
    }
    // (e) OOB literal length exceeding input length: token=0x50 (5 literals), only 2 bytes follow.
    {
        const uint8_t lz4_oob_lit_in[] = {0x50u, 0x41u, 0x42u};
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_oob_lit_in, sizeof(lz4_oob_lit_in), true);
    }
    // (f) OOB literal length exceeding 64 KiB output: 1 literal + 65535 RLE + trailing 2 literals.
    {
        std::array<uint8_t, 512> lz4_oob_out{};
        size_t pos = 0;
        // 1 literal, match 65534 (4 + 15 + 256*255 + 56): actually let's exceed 65536 cleanly:
        // First emit 1 literal ('A'), offset=1, match=4+15+256*255+236 = 65535 -> op == 65536.
        // Wait: 1 + (4 + 15 + 256*255 + 236) = 65536.
        // So after 1 + 65535 = 65536, any further literal or match overflows oend.
        lz4_oob_out[pos++] = 0x1Fu;
        lz4_oob_out[pos++] = 0x41u;
        lz4_oob_out[pos++] = 0x01u;
        lz4_oob_out[pos++] = 0x00u;
        for (int k = 0; k < 256; ++k) lz4_oob_out[pos++] = 255u;
        lz4_oob_out[pos++] = 236u;
        lz4_oob_out[pos++] = 0x10u;
        lz4_oob_out[pos++] = 0x42u;
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_oob_out.data(), static_cast<uint32_t>(pos), true);
    }
    // (g) OOB match length exceeding 64 KiB output.
    {
        std::array<uint8_t, 512> lz4_oob_match{};
        size_t pos = 0;
        lz4_oob_match[pos++] = 0x1Fu;
        lz4_oob_match[pos++] = 0x41u;
        lz4_oob_match[pos++] = 0x01u;
        lz4_oob_match[pos++] = 0x00u;
        for (int k = 0; k < 258; ++k) lz4_oob_match[pos++] = 255u;
        lz4_oob_match[pos++] = 0u;
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_oob_match.data(), static_cast<uint32_t>(pos), true);
    }
    // (h) Short output (valid LZ4 block producing only 5 bytes instead of 65536).
    {
        const uint8_t lz4_short[] = {0x50u, 1, 2, 3, 4, 5};
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_short, sizeof(lz4_short), true);
    }
    // (i) Truncated 2-byte offset.
    {
        const uint8_t lz4_trunc_off[] = {0x10u, 0x41u, 0x01u};
        check_forged_reject(PageCodec::Tier::Lz4, 0, 0, lz4_trunc_off, sizeof(lz4_trunc_off), true);
    }
    // (j) Corrupted Tier-2 Zstd frame with valid forged CRC.
    {
        const uint8_t bad_zstd[] = {0x28u, 0xB5u, 0x2Fu, 0xFDu, 0x00u, 0x58u, 0x01u, 0x00u, 0xAAu};
        check_forged_reject(PageCodec::Tier::Zstd, 0, 0, bad_zstd, sizeof(bad_zstd), true);
    }

    std::printf("  [PASS] API boundary & corruption/forged-CRC tests\n");
}

void TestScalarVsAvx2Parity(TestScratch& ts) {
    Rng64 rng(9001);
    const PageClass classes[] = {
        PageClass::AllZero,
        PageClass::UniformFill,
        PageClass::SparseZero,
        PageClass::Float32VertexArray,
        PageClass::PointerTable64,
        PageClass::MixedGameStruct,
        PageClass::HighEntropyRandom,
    };

    for (PageClass cls : classes) {
        FillPageClass(cls, ts.src, rng);

        // 1. Shuffle4 / Unshuffle4 parity & round-trip.
        PageCodec::Shuffle4(ts.src, ts.shuf_a, false);
        PageCodec::Shuffle4(ts.src, ts.shuf_b, true);
        CHECK(std::memcmp(ts.shuf_a, ts.shuf_b, PageCodec::kPageSize) == 0);
        PageCodec::Unshuffle4(ts.shuf_a, ts.unshuf_a, false);
        PageCodec::Unshuffle4(ts.shuf_b, ts.unshuf_b, true);
        CHECK(std::memcmp(ts.unshuf_a, ts.src, PageCodec::kPageSize) == 0);
        CHECK(std::memcmp(ts.unshuf_b, ts.src, PageCodec::kPageSize) == 0);

        // 2. Shuffle8 / Unshuffle8 parity & round-trip.
        PageCodec::Shuffle8(ts.src, ts.shuf_a, false);
        PageCodec::Shuffle8(ts.src, ts.shuf_b, true);
        CHECK(std::memcmp(ts.shuf_a, ts.shuf_b, PageCodec::kPageSize) == 0);
        PageCodec::Unshuffle8(ts.shuf_a, ts.unshuf_a, false);
        PageCodec::Unshuffle8(ts.shuf_b, ts.unshuf_b, true);
        CHECK(std::memcmp(ts.unshuf_a, ts.src, PageCodec::kPageSize) == 0);
        CHECK(std::memcmp(ts.unshuf_b, ts.src, PageCodec::kPageSize) == 0);

        // 3. Hash128 parity & Digest128Stream chunked parity.
        const auto h_avx = PageCodec::Hash128(ts.src, false);
        const auto h_scl = PageCodec::Hash128(ts.src, true);
        CHECK(h_avx.lo == h_scl.lo && h_avx.hi == h_scl.hi);

        const size_t chunk_sizes[] = {1u, 7u, 17u, 31u, 32u, 63u, 64u, 257u, 4096u, 16385u};
        for (size_t chunk : chunk_sizes) {
            PageCodec::Digest128Stream st_avx;
            PageCodec::Digest128Stream st_scl;
            st_avx.Reset();
            st_scl.Reset();
            for (size_t off = 0; off < PageCodec::kPageSize;) {
                const size_t step = std::min(chunk, PageCodec::kPageSize - off);
                st_avx.Update(ts.src + off, step, false);
                st_scl.Update(ts.src + off, step, true);
                off += step;
            }
            const auto d_avx = st_avx.Finish();
            const auto d_scl = st_scl.Finish();
            CHECK(d_avx.lo == h_avx.lo && d_avx.hi == h_avx.hi);
            CHECK(d_scl.lo == h_avx.lo && d_scl.hi == h_avx.hi);
        }

        // Mixed-chunk streaming parity.
        {
            PageCodec::Digest128Stream st_mix;
            st_mix.Reset();
            size_t off = 0;
            size_t step = 3u;
            while (off < PageCodec::kPageSize) {
                const size_t n = std::min(step, PageCodec::kPageSize - off);
                st_mix.Update(ts.src + off, n, (off & 1u) != 0u);
                off += n;
                step = (step * 5u + 7u) & 1023u;
                if (step == 0u) step = 1u;
            }
            const auto d_mix = st_mix.Finish();
            CHECK(d_mix.lo == h_avx.lo && d_mix.hi == h_avx.hi);
        }

        // 4. EstimateEntropy parity.
        const auto e_avx = PageCodec::EstimateEntropy(ts.src, false);
        const auto e_scl = PageCodec::EstimateEntropy(ts.src, true);
        CHECK(e_avx.high_entropy == e_scl.high_entropy);
        CHECK(e_avx.try_shuffle4 == e_scl.try_shuffle4);
        CHECK(e_avx.try_shuffle8 == e_scl.try_shuffle8);
        CHECK(e_avx.unique_bytes == e_scl.unique_bytes);
        CHECK(e_avx.sum_sq == e_scl.sum_sq);

        // 5. Cross-decode: Encode(AVX2) <-> Decode(Scalar) across all 3 modes.
        const PageCodec::Mode modes[] = {
            PageCodec::Mode::FastLatency,
            PageCodec::Mode::Balanced,
            PageCodec::Mode::MaxRatio,
        };
        for (PageCodec::Mode mode : modes) {
            const auto r_avx = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx,
                                                     mode, PageCodec::kMaxPayload, false);
            const auto r_scl = PageCodec::EncodePage(ts.src, ts.enc_scalar, sizeof(ts.enc_scalar), ts.ectx,
                                                     mode, PageCodec::kMaxPayload, true);
            CHECK(r_avx.tier == r_scl.tier);
            CHECK(r_avx.flags == r_scl.flags);
            CHECK(r_avx.encoded_size == r_scl.encoded_size);
            if (r_avx.tier != PageCodec::Tier::Incompressible) {
                CHECK(PageCodec::VerifyHeaderAndPayload(ts.enc, r_avx.encoded_size, nullptr, true));
                CHECK(PageCodec::VerifyHeaderAndPayload(ts.enc_scalar, r_scl.encoded_size, nullptr, false));

                std::memset(ts.dec, 0xCC, PageCodec::kPageSize);
                CHECK(PageCodec::DecodePage(ts.enc, r_avx.encoded_size, ts.dec, PageCodec::kPageSize,
                                            &ts.dctx, true));
                CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);

                std::memset(ts.dec, 0xAA, PageCodec::kPageSize);
                CHECK(PageCodec::DecodePage(ts.enc_scalar, r_scl.encoded_size, ts.dec, PageCodec::kPageSize,
                                            &ts.dctx, false));
                CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);
            }
        }
    }

    // Verify 1-bit sensitivity on Hash128.
    FillMixedGameStructPage(ts.src, rng);
    const auto h0 = PageCodec::Hash128(ts.src, false);
    ts.src[32771] ^= 0x01u;
    const auto h1 = PageCodec::Hash128(ts.src, false);
    CHECK(h0.lo != h1.lo || h0.hi != h1.hi);

    std::printf("  [PASS] Scalar vs AVX2 differential parity & cross-decode\n");
}

void TestStreamCopyCold() {
    constexpr size_t kGuard = 64u;
    constexpr size_t kMaxDstOff = 33u;
    constexpr size_t kMaxSrcOff = 31u;
    constexpr size_t kBufBytes = kGuard + kMaxDstOff + PageCodec::kPageSize + kGuard;
    struct CopyBufs {
        alignas(64) uint8_t src[kBufBytes]{};
        alignas(64) uint8_t dst_avx[kBufBytes]{};
        alignas(64) uint8_t dst_scl[kBufBytes]{};
    };
    auto bufs = std::make_unique<CopyBufs>();
    Rng64 rng(0xC01DC0942026ull);
    for (size_t i = 0; i < kBufBytes; ++i) {
        bufs->src[i] = static_cast<uint8_t>((rng.NextU32() & 0xFFu) ^ static_cast<uint32_t>(i * 13u));
    }

    // Zero-size / null-safe no-op checks.
    PageCodec::StreamCopyCold(nullptr, bufs->src, 0u, false);
    PageCodec::StreamCopyCold(bufs->dst_avx, nullptr, 0u, true);

    constexpr uint8_t kCanary = 0x5Cu;
    const size_t sizes[] = {
        0u, 1u, 31u, 32u, 64u, 511u, 512u, 513u, 1024u, 4096u, 16384u, 57344u, 65536u
    };

    auto verify_canary = [&](const uint8_t* buf, size_t dst_start, size_t sz) -> bool {
        for (size_t i = 0; i < dst_start; ++i) {
            if (buf[i] != kCanary) return false;
        }
        for (size_t i = dst_start + sz; i < kBufBytes; ++i) {
            if (buf[i] != kCanary) return false;
        }
        return true;
    };

    for (size_t sz : sizes) {
        // Test full 34x32 alignment matrix on sizes <= 1024 and representative + all-offset sweeps on larger sizes.
        const size_t src_step = (sz <= 1024u) ? 1u : 7u;
        for (size_t dst_off = 0u; dst_off <= kMaxDstOff; ++dst_off) {
            for (size_t src_off = 0u; src_off <= kMaxSrcOff; src_off += src_step) {
                const size_t d_idx = kGuard + dst_off;
                const size_t s_idx = kGuard + src_off;
                const size_t wipe_lo = (d_idx >= 64u) ? (d_idx - 64u) : 0u;
                const size_t wipe_hi = std::min(kBufBytes, d_idx + sz + 64u);
                if (dst_off == 0u && src_off == 0u) {
                    std::memset(bufs->dst_avx, kCanary, kBufBytes);
                    std::memset(bufs->dst_scl, kCanary, kBufBytes);
                } else {
                    std::memset(bufs->dst_avx + wipe_lo, kCanary, wipe_hi - wipe_lo);
                    std::memset(bufs->dst_scl + wipe_lo, kCanary, wipe_hi - wipe_lo);
                }

                PageCodec::StreamCopyCold(bufs->dst_avx + d_idx, bufs->src + s_idx, sz, false);
                PageCodec::StreamCopyCold(bufs->dst_scl + d_idx, bufs->src + s_idx, sz, true);

                if (sz > 0u) {
                    CHECK(std::memcmp(bufs->dst_avx + d_idx, bufs->src + s_idx, sz) == 0);
                    CHECK(std::memcmp(bufs->dst_avx + d_idx, bufs->dst_scl + d_idx, sz) == 0);
                }
                CHECK(verify_canary(bufs->dst_avx, d_idx, sz));
                CHECK(verify_canary(bufs->dst_scl, d_idx, sz));
            }
        }
    }

    std::printf("  [PASS] StreamCopyCold boundary/unaligned/canary parity tests\n");
}

void TestFuzz100k(TestScratch& ts, size_t total_iters) {
    struct TemplatePool {
        alignas(64) uint8_t sparse[PageCodec::kPageSize]{};
        alignas(64) uint8_t f32[PageCodec::kPageSize]{};
        alignas(64) uint8_t ptr64[PageCodec::kPageSize]{};
        alignas(64) uint8_t mixed[PageCodec::kPageSize]{};
        alignas(64) uint8_t rand_hi[PageCodec::kPageSize]{};
        alignas(64) uint8_t boundary_alt[PageCodec::kPageSize]{};
    };
    auto pool = std::make_unique<TemplatePool>();
    Rng64 seed_rng(0x5150FACE12345678ull);
    FillSparseZeroPage(pool->sparse, 64u, seed_rng);
    FillFloat32VertexPage(pool->f32, seed_rng);
    FillPointerTable64Page(pool->ptr64, seed_rng);
    FillMixedGameStructPage(pool->mixed, seed_rng);
    FillHighEntropyRandomPage(pool->rand_hi, seed_rng);
    for (size_t i = 0; i < PageCodec::kPageSize; ++i) {
        pool->boundary_alt[i] = static_cast<uint8_t>((i & 1u) ? 0x5Au : 0xA5u);
    }

    Rng64 rng(0xCAFEBABE20260001ull);
    std::array<uint64_t, 7> tier_counts{};

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t iter = 0; iter < total_iters; ++iter) {
        const uint64_t r = rng.Next();
        const uint32_t bucket = static_cast<uint32_t>(iter % 100u);

        PageCodec::Mode mode = PageCodec::Mode::Balanced;
        size_t max_accept = PageCodec::kMaxPayload;

        if (bucket < 25u) {
            // AllZero (25%).
            std::memset(ts.src, 0, PageCodec::kPageSize);
            mode = static_cast<PageCodec::Mode>(iter % 3u);
        } else if (bucket < 40u) {
            // Uniform32 / Uniform64 fills (15%).
            const uint64_t pat = (bucket & 1u)
                                     ? (static_cast<uint64_t>(static_cast<uint32_t>(r)) * 0x0000000100000001ull)
                                     : r;
            FillUniformPage(ts.src, pat);
            mode = static_cast<PageCodec::Mode>(iter % 3u);
        } else if (bucket < 70u) {
            // SparseZero (30%) across boundary counts (1, 160, 161, 640, 641, random).
            std::memset(ts.src, 0, PageCodec::kPageSize);
            const uint32_t sp_mod = static_cast<uint32_t>(iter % 25u);
            const size_t n_lines = (sp_mod == 0u) ? 1u
                                 : (sp_mod == 1u) ? 160u
                                 : (sp_mod == 2u) ? 161u
                                 : (sp_mod == 3u) ? 640u
                                 : (sp_mod == 4u) ? 641u
                                                  : (1u + (static_cast<size_t>(r) % 64u));
            for (size_t k = 0; k < n_lines; ++k) {
                const size_t line = (k * 73u + (r >> 8)) % PageCodec::kSparseNumLines;
                uint64_t v = r ^ (k * 0x9e3779b97f4a7c15ull);
                if (v == 0ull) v = 1ull;
                std::memcpy(ts.src + line * PageCodec::kSparseLineBytes + ((k * 8u) & 56u), &v, 8);
            }
            mode = (n_lines > 160u && n_lines <= 640u) ? PageCodec::Mode::FastLatency
                                                       : static_cast<PageCodec::Mode>(iter % 3u);
        } else if (bucket < 72u) {
            // Float32VertexArray (2%, perturbed across several offsets).
            std::memcpy(ts.src, pool->f32, PageCodec::kPageSize);
            for (size_t k = 0; k < 8u; ++k) {
                const size_t off = ((r >> (k * 6u)) & 0x3FFu) * 64u;
                const float delta = static_cast<float>((r >> (k * 4u)) & 0xFFu) * 0.01f;
                std::memcpy(ts.src + off, &delta, 4);
            }
            mode = (bucket == 70u) ? PageCodec::Mode::FastLatency
                                   : ((iter & 1u) ? PageCodec::Mode::Balanced : PageCodec::Mode::MaxRatio);
        } else if (bucket < 74u) {
            // PointerTable64 (2%, perturbed across several offsets).
            std::memcpy(ts.src, pool->ptr64, PageCodec::kPageSize);
            for (size_t k = 0; k < 8u; ++k) {
                const size_t off = ((r >> (k * 6u)) & 0x3FFu) * 64u;
                const uint64_t ptr = 0x0000000800000000ull | ((r ^ (k * 0x10203040ull)) & 0x0FFFFFFFull);
                std::memcpy(ts.src + off, &ptr, 8);
            }
            mode = (bucket == 72u) ? PageCodec::Mode::FastLatency
                                   : ((iter & 1u) ? PageCodec::Mode::Balanced : PageCodec::Mode::MaxRatio);
        } else if (bucket < 76u) {
            // MixedGameStruct (2%) + boundary length / max_accept_bytes sweeps.
            std::memcpy(ts.src, pool->mixed, PageCodec::kPageSize);
            for (size_t k = 0; k < 8u; ++k) {
                const size_t off = ((r >> (k * 6u)) & 0x3FFu) * 64u;
                const uint64_t v = r ^ (k * 0x1111222233334444ull);
                std::memcpy(ts.src + off + 40u, &v, 8);
            }
            if ((iter & 31u) == 0u) {
                // Boundary: force tight max_accept_bytes so rejection/fallback paths exercise cleanly.
                max_accept = 4096u + (static_cast<size_t>(r) & 4095u);
            }
            mode = (bucket == 74u) ? PageCodec::Mode::FastLatency
                                   : ((iter & 1u) ? PageCodec::Mode::Balanced : PageCodec::Mode::MaxRatio);
        } else if (bucket < 98u) {
            // HighEntropyRandom (22%, perturbed).
            std::memcpy(ts.src, pool->rand_hi, PageCodec::kPageSize);
            for (size_t k = 0; k < 4u; ++k) {
                const size_t off = ((r >> (k * 8u)) & 0x3FFu) * 64u;
                const uint64_t v = r ^ (iter + k);
                std::memcpy(ts.src + off, &v, 8);
            }
            mode = static_cast<PageCodec::Mode>(iter % 3u);
        } else {
            // Boundary patterns (2%: single non-zero byte at 0, 63, 65535; alternating pattern).
            if ((iter & 3u) == 0u) {
                std::memcpy(ts.src, pool->boundary_alt, PageCodec::kPageSize);
                ts.src[iter & 65535u] ^= static_cast<uint8_t>(r);
            } else {
                std::memset(ts.src, 0, PageCodec::kPageSize);
                const size_t pos = (iter % 3u == 1u) ? 0u : ((iter % 3u == 2u) ? 63u : 65535u);
                ts.src[pos] = static_cast<uint8_t>((r & 0xFFu) | 1u);
            }
            mode = static_cast<PageCodec::Mode>(iter % 3u);
        }

        const auto res = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, mode, max_accept, false);
        const size_t tidx = static_cast<size_t>(res.tier);
        CHECK(tidx < tier_counts.size());
        if (tidx < tier_counts.size()) {
            tier_counts[tidx]++;
        }

        if (res.tier == PageCodec::Tier::Incompressible) {
            CHECK(res.encoded_size == 0u);
        } else {
            CHECK(res.encoded_size >= sizeof(PageCodec::Header));
            CHECK(res.encoded_size <= max_accept);
            CHECK(PageCodec::DecodePage(ts.enc, res.encoded_size, ts.dec, PageCodec::kPageSize, &ts.dctx, false));
            CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    // Verify all 7 Tier variants were exercised (>= 2,000 each at 100k scale).
    for (size_t i = 0; i < tier_counts.size(); ++i) {
        CHECK(tier_counts[i] >= (total_iters >= 100000u ? 2000u : 1u));
    }

    std::printf(
        "  [PASS] Fuzz %zu pages in %.3f s "
        "(tiers: Incomp=%llu Zero=%llu U32=%llu U64=%llu Sparse=%llu Lz4=%llu Zstd=%llu)\n",
        total_iters, secs,
        static_cast<unsigned long long>(tier_counts[0]),
        static_cast<unsigned long long>(tier_counts[1]),
        static_cast<unsigned long long>(tier_counts[2]),
        static_cast<unsigned long long>(tier_counts[3]),
        static_cast<unsigned long long>(tier_counts[4]),
        static_cast<unsigned long long>(tier_counts[5]),
        static_cast<unsigned long long>(tier_counts[6]));
}

void BenchmarkAllClasses(TestScratch& ts) {
    Rng64 rng(0xB34C40002026ull);
    const PageClass classes[] = {
        PageClass::AllZero,
        PageClass::UniformFill,
        PageClass::SparseZero,
        PageClass::Float32VertexArray,
        PageClass::PointerTable64,
        PageClass::MixedGameStruct,
    };

    std::printf("\n  --- PageCodec Throughput & Ratio Benchmark vs Raw Zstd-1 (64 KiB pages) ---\n");
    std::printf("  %-18s %-11s %10s %9s %10s %9s %8s %7s %9s\n",
                "Class", "Mode", "Enc(us)", "Enc(GB/s)", "Dec(us)", "Dec(GB/s)",
                "Size(B)", "Ratio", "vsZstd1");

    constexpr size_t kBenchIters = 256u;
    const PageCodec::Mode modes[] = {
        PageCodec::Mode::FastLatency,
        PageCodec::Mode::Balanced,
        PageCodec::Mode::MaxRatio,
    };
    const char* mode_names[] = {"FastLatency", "Balanced", "MaxRatio"};

    for (PageClass cls : classes) {
        FillPageClass(cls, ts.src, rng);

        // Raw Zstd-1 baseline.
        auto* cctx = static_cast<ZSTD_CCtx*>(ts.ectx.ZstdCCtxRaw());
        size_t zstd_sz = ZSTD_compressCCtx(cctx, ts.enc, sizeof(ts.enc), ts.src, PageCodec::kPageSize, 1);
        CHECK(!ZSTD_isError(zstd_sz));
        const auto z_t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < kBenchIters; ++i) {
            const size_t n = ZSTD_compressCCtx(cctx, ts.enc, sizeof(ts.enc), ts.src, PageCodec::kPageSize, 1);
            if (ZSTD_isError(n)) std::abort();
        }
        const auto z_t1 = std::chrono::steady_clock::now();
        const auto z_d0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < kBenchIters; ++i) {
            const size_t n = ts.dctx.ZstdDecompress(ts.dec, PageCodec::kPageSize, ts.enc, zstd_sz);
            if (n != PageCodec::kPageSize) std::abort();
        }
        const auto z_d1 = std::chrono::steady_clock::now();
        const double z_enc_us = std::chrono::duration<double, std::micro>(z_t1 - z_t0).count() / kBenchIters;
        const double z_dec_us = std::chrono::duration<double, std::micro>(z_d1 - z_d0).count() / kBenchIters;
        const double z_enc_gbs = (static_cast<double>(PageCodec::kPageSize) / (z_enc_us * 1e-6)) / 1e9;
        const double z_dec_gbs = (static_cast<double>(PageCodec::kPageSize) / (z_dec_us * 1e-6)) / 1e9;

        std::printf("  %-18s %-11s %10.2f %9.2f %10.2f %9.2f %8zu %6.2fx %9s\n",
                    PageClassName(cls), "Raw-Zstd1", z_enc_us, z_enc_gbs, z_dec_us, z_dec_gbs,
                    zstd_sz, static_cast<double>(PageCodec::kPageSize) / static_cast<double>(zstd_sz), "1.00x");

        for (size_t mi = 0; mi < 3u; ++mi) {
            const PageCodec::Mode m = modes[mi];
            const auto warmup = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, m, PageCodec::kMaxPayload);
            CHECK(warmup.tier != PageCodec::Tier::Incompressible && warmup.encoded_size > 0u);
            CHECK(PageCodec::DecodePage(ts.enc, warmup.encoded_size, ts.dec, PageCodec::kPageSize, &ts.dctx));
            CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);

            const auto e0 = std::chrono::steady_clock::now();
            size_t out_sz = 0;
            for (size_t i = 0; i < kBenchIters; ++i) {
                const auto r = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, m, PageCodec::kMaxPayload);
                out_sz = r.encoded_size;
            }
            const auto e1 = std::chrono::steady_clock::now();

            const auto d0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < kBenchIters; ++i) {
                if (!PageCodec::DecodePage(ts.enc, out_sz, ts.dec, PageCodec::kPageSize, &ts.dctx)) {
                    std::abort();
                }
            }
            const auto d1 = std::chrono::steady_clock::now();

            const double enc_us = std::chrono::duration<double, std::micro>(e1 - e0).count() / kBenchIters;
            const double dec_us = std::chrono::duration<double, std::micro>(d1 - d0).count() / kBenchIters;
            const double enc_gbs = (static_cast<double>(PageCodec::kPageSize) / (enc_us * 1e-6)) / 1e9;
            const double dec_gbs = (static_cast<double>(PageCodec::kPageSize) / (dec_us * 1e-6)) / 1e9;
            const double ratio = static_cast<double>(PageCodec::kPageSize) / static_cast<double>(out_sz);
            const double vs_zstd = static_cast<double>(zstd_sz) / static_cast<double>(out_sz);

            std::printf("  %-18s %-11s %10.2f %9.2f %10.2f %9.2f %8zu %6.2fx %8.2fx\n",
                        PageClassName(cls), mode_names[mi], enc_us, enc_gbs, dec_us, dec_gbs,
                        out_sz, ratio, vs_zstd);
        }
    }

    // HighEntropyRandom rejection latency (< 0.5 us target in Release).
    FillHighEntropyRandomPage(ts.src, rng);
    const auto es = PageCodec::EstimateEntropy(ts.src);
    CHECK(es.high_entropy);
    const auto r0 = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, PageCodec::Mode::Balanced);
    CHECK(r0.tier == PageCodec::Tier::Incompressible && r0.encoded_size == 0u);

    constexpr size_t kRandIters = 4096u;
    const auto rt0 = std::chrono::steady_clock::now();
    uint32_t rej_acc = 0;
    for (size_t i = 0; i < kRandIters; ++i) {
        const auto rr = PageCodec::EncodePage(ts.src, ts.enc, sizeof(ts.enc), ts.ectx, PageCodec::Mode::Balanced);
        rej_acc += static_cast<uint32_t>(rr.tier);
    }
    const auto rt1 = std::chrono::steady_clock::now();
    CHECK(rej_acc == 0u);
    const double rej_us = std::chrono::duration<double, std::micro>(rt1 - rt0).count() / kRandIters;
    std::printf("  HighEntropyRandom rejection latency: %.3f us/page (target < 0.500 us in Release)\n",
                rej_us);

    constexpr size_t kCopyIters = 1024u;
    const auto cp_a0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < kCopyIters; ++i) {
        PageCodec::StreamCopyCold(ts.dec, ts.src, PageCodec::kPageSize, false);
    }
    const auto cp_a1 = std::chrono::steady_clock::now();
    CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);

    const auto cp_s0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < kCopyIters; ++i) {
        PageCodec::StreamCopyCold(ts.dec, ts.src, PageCodec::kPageSize, true);
    }
    const auto cp_s1 = std::chrono::steady_clock::now();
    CHECK(std::memcmp(ts.dec, ts.src, PageCodec::kPageSize) == 0);

    const double cp_avx_us = std::chrono::duration<double, std::micro>(cp_a1 - cp_a0).count() / kCopyIters;
    const double cp_scl_us = std::chrono::duration<double, std::micro>(cp_s1 - cp_s0).count() / kCopyIters;
    const double cp_avx_gbs = (static_cast<double>(PageCodec::kPageSize) / (cp_avx_us * 1e-6)) / 1e9;
    const double cp_scl_gbs = (static_cast<double>(PageCodec::kPageSize) / (cp_scl_us * 1e-6)) / 1e9;
    std::printf("  StreamCopyCold (64 KiB): AVX2=%.3f us/page (%.2f GB/s), Scalar=%.3f us/page (%.2f GB/s)\n\n",
                cp_avx_us, cp_avx_gbs, cp_scl_us, cp_scl_gbs);
}

} // namespace

int main(int argc, char** argv) {
    size_t fuzz_iters = 100000u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            fuzz_iters = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        }
    }

    auto ts = std::make_unique<TestScratch>();
    CHECK(ts->ectx.Init());
    CHECK(ts->dctx.Init());

    std::printf("Running mariachii_page_codec_tests (fuzz_iters=%zu)...\n", fuzz_iters);
    TestApiAndCorruption(*ts);
    TestScalarVsAvx2Parity(*ts);
    TestStreamCopyCold();
    TestFuzz100k(*ts, fuzz_iters);
    BenchmarkAllClasses(*ts);

    ts->ectx.Shutdown();
    if (g_failures != 0) {
        std::fprintf(stderr, "mariachii_page_codec_tests FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("mariachii_page_codec_tests PASSED\n");
    return 0;
}
