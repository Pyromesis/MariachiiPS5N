// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>

namespace mariachii::memory {

struct PageCodec {
    static constexpr size_t kPageSize = 65536u;
    static constexpr size_t kMaxPayload = 57344u; // Matches PackedSlab::kMaxPayload (56 KiB)
    static constexpr uint32_t kMagic = 0x3143504Du; // 'MPC1' LE; disjoint from Zstd 0xFD2FB528
    static constexpr uint8_t kVersion = 1u;
    static constexpr size_t kSparseLineBytes = 64u;
    static constexpr size_t kSparseNumLines = kPageSize / kSparseLineBytes; // 1024
    static constexpr size_t kSparseMaskBytes = kSparseNumLines / 8u;        // 128
    static constexpr size_t kSparseFastMaxLines = 640u;     // 16 + 128 + 640*64 = 41,104B <= kMaxPayload
    static constexpr size_t kSparseBalancedMaxLines = 160u; // 16 + 128 + 160*64 = 10,384B
    static constexpr size_t kZstdDctxWorkspaceBytes = 256u * 1024u;
    static constexpr size_t kLz4WorstBound = kPageSize + (kPageSize / 255u) + 16u;
    static constexpr size_t kEncodeScratchBytes = 70000u; // >= max(kLz4WorstBound, ZSTD_compressBound(64K)) + 16

    enum class Tier : uint8_t {
        Incompressible = 0,
        Zero           = 1,
        Uniform32      = 2,
        Uniform64      = 3,
        Sparse64B      = 4,
        Lz4            = 5,
        Zstd           = 6,
    };

    enum class Mode : uint8_t {
        FastLatency = 0, // Warm / external DM rescue: Tier-0 -> Tier-1 LZ4 (no Zstd)
        Balanced    = 1, // Default: Tier-0 -> LZ4 when fast+compact else Zstd-1
        MaxRatio    = 2, // Cold / old-scene / NVMe swap: Tier-0 -> Zstd-1 (LZ4 fallback if smaller)
    };

    enum Flag : uint8_t {
        kFlagNone      = 0u,
        kFlagShuffled4 = 1u << 0,
        kFlagShuffled8 = 1u << 1,
    };

    struct Header {
        uint32_t magic;        // kMagic
        uint8_t  version;      // kVersion
        uint8_t  tier;         // Tier (1..6)
        uint8_t  flags;        // Flag bits (kFlagShuffled4 | kFlagShuffled8 mutually exclusive; 0 for Tier-0)
        uint8_t  reserved;     // Must be 0
        uint32_t payload_size; // Byte length immediately following Header
        uint32_t crc32c;       // CRC32C over Header[0..12) + payload[0..payload_size)
    };
    static_assert(sizeof(Header) == 16);

    struct EntropySample {
        bool high_entropy = false;
        bool try_shuffle4 = false;
        bool try_shuffle8 = false;
        uint16_t unique_bytes = 0;
        uint32_t sum_sq = 0; // Sum of squared bin counts over 1024-byte sample (uniform ~= 5116)
    };

    struct EncodeResult {
        Tier tier = Tier::Incompressible;
        uint8_t flags = kFlagNone;
        uint32_t encoded_size = 0; // 0 iff Tier::Incompressible; else sizeof(Header) + payload_size
    };

    struct Digest128 {
        uint64_t lo = 0;
        uint64_t hi = 0;
    };

    // Streaming + one-shot 128-bit digest (matches Hash128 exactly when fed 64 KiB in any chunk sizes).
    struct Digest128Stream {
        uint64_t s0 = 0x9e3779b97f4a7c15ull;
        uint64_t s1 = 0xbf58476d1ce4e5b9ull;
        uint64_t s2 = 0x94d049bb133111ebull;
        uint64_t s3 = 0xd6e8feb86659fd93ull;
        uint64_t total_bytes = 0;
        uint8_t tail[32]{};
        size_t tail_len = 0;

        void Reset();
        void Update(const uint8_t* data, size_t len, bool force_scalar = false);
        Digest128 Finish() const;
    };

    class EncoderContext {
    public:
        EncoderContext() = default;
        ~EncoderContext();
        EncoderContext(const EncoderContext&) = delete;
        EncoderContext& operator=(const EncoderContext&) = delete;

        bool Init();
        void Shutdown();
        bool IsInitialized() const;
        void* ZstdCCtxRaw() const { return cctx_; } // ZSTD_CCtx*
        alignas(64) uint8_t shuffle_scratch[kPageSize]{};
        alignas(64) uint8_t work_scratch[kEncodeScratchBytes]{};
        uint16_t lz4_hash[4096]{};
    private:
        void* cctx_ = nullptr; // Pre-allocated ZSTD_CCtx* (via ZSTD_initStaticCCtx)
        void* cctx_buf_ = nullptr;
        bool initialized_ = false;
    };

    class DecoderContext {
    public:
        DecoderContext() = default;
        ~DecoderContext() = default;
        DecoderContext(const DecoderContext&) = delete;
        DecoderContext& operator=(const DecoderContext&) = delete;

        bool Init(); // Calls ZSTD_initStaticDCtx(zstd_workspace, sizeof(zstd_workspace))
        bool IsInitialized() const { return dctx_ != nullptr; }
        size_t ZstdDecompress(void* dst, size_t dst_cap, const void* src, size_t src_len);

        alignas(64) uint8_t zstd_workspace[kZstdDctxWorkspaceBytes]{};
        alignas(64) uint8_t unshuffle_scratch[kPageSize]{};
    private:
        void* dctx_ = nullptr; // ZSTD_DCtx* pointing inside zstd_workspace
    };

    static EntropySample EstimateEntropy(const uint8_t* page, bool force_scalar = false);
    static EncodeResult EncodePage(const uint8_t* src_page, uint8_t* dst, size_t dst_cap,
                                   EncoderContext& ctx, Mode mode = Mode::Balanced,
                                   size_t max_accept_bytes = kMaxPayload,
                                   bool force_scalar = false);
    static bool DecodePage(const uint8_t* src, size_t src_len,
                           uint8_t* dst_page, size_t dst_cap,
                           DecoderContext* ctx, bool force_scalar = false);

    static bool HasValidMagic(const uint8_t* src, size_t src_len);
    static bool VerifyHeaderAndPayload(const uint8_t* src, size_t src_len, Header* out_hdr = nullptr,
                                       bool force_scalar = false);
    static Digest128 Hash128(const uint8_t* page, bool force_scalar = false);
    static void StreamCopyCold(void* dst, const void* src, size_t bytes, bool force_scalar = false);

    // Exposed for unit/differential tests (byte-shuffle round-trip verification):
    static void Shuffle4(const uint8_t* src, uint8_t* dst, bool force_scalar = false);
    static void Unshuffle4(const uint8_t* src, uint8_t* dst, bool force_scalar = false);
    static void Shuffle8(const uint8_t* src, uint8_t* dst, bool force_scalar = false);
    static void Unshuffle8(const uint8_t* src, uint8_t* dst, bool force_scalar = false);
};

} // namespace mariachii::memory
