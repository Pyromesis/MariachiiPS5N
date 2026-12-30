// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/image_registry.h"

#include <cstdio>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "image_registry_test FAIL line %d: %s\n", __LINE__, #cond); \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

int main() {
    using namespace mariachii::gpu;

    // 1. Unit checks for ComputeCubeCandidateRank
    {
        SurfaceQuery q{};
        q.tex_type = 3u; // Cube
        q.layer_stride = 0x20000ull;
        q.min_mips = 4u;

        ImageRegistry::Entry exact{};
        exact.layer_stride = 0x20000ull;
        exact.mip_levels = 5u;
        CHECK(ComputeCubeCandidateRank(q, exact) == 3u);

        ImageRegistry::Entry stride_only{};
        stride_only.layer_stride = 0x20000ull;
        stride_only.mip_levels = 2u;
        CHECK(ComputeCubeCandidateRank(q, stride_only) == 2u);

        ImageRegistry::Entry mip_only{};
        mip_only.layer_stride = 0x10000ull;
        mip_only.mip_levels = 4u;
        CHECK(ComputeCubeCandidateRank(q, mip_only) == 1u);

        ImageRegistry::Entry neither{};
        neither.layer_stride = 0x10000ull;
        neither.mip_levels = 1u;
        CHECK(ComputeCubeCandidateRank(q, neither) == 0u);

        // Single-mip preference
        q.min_mips = 1u;
        CHECK(ComputeCubeCandidateRank(q, neither) == 1u);
        CHECK(ComputeCubeCandidateRank(q, exact) == 2u);

        // Non-cube queries always score 0
        q.tex_type = 5u; // 2DArray
        CHECK(ComputeCubeCandidateRank(q, exact) == 0u);
    }

    // 2. Tie-breaker priority: format > cube_rank > last_render_frame > last_used_frame
    {
        CHECK(IsBetterVolumePrimaryCandidate(false, false, 0u, 0ull, 0ull, false, 0u, 0ull, 0ull));
        CHECK(IsBetterVolumePrimaryCandidate(true, false, 3u, 99ull, 99ull, true, 0u, 1ull, 1ull));
        CHECK(!IsBetterVolumePrimaryCandidate(true, true, 0u, 1ull, 1ull, false, 3u, 99ull, 99ull));
        CHECK(IsBetterVolumePrimaryCandidate(true, true, 1u, 99ull, 99ull, true, 2u, 1ull, 1ull));
        CHECK(IsBetterVolumePrimaryCandidate(true, true, 2u, 10ull, 99ull, true, 2u, 11ull, 1ull));
        CHECK(IsBetterVolumePrimaryCandidate(true, true, 2u, 10ull, 10ull, true, 2u, 10ull, 11ull));
        CHECK(!IsBetterVolumePrimaryCandidate(true, true, 2u, 10ull, 10ull, true, 2u, 10ull, 10ull));
    }

    // 3. Exact parity between Find() and FindByCpuVa() for multi-stride/mip/age cubemaps
    {
        ImageRegistry reg;
        const uint64_t gva = 0x80000000ull;
        const uint64_t cva = 0x40000000ull;
        // Slot 1: wrong stride, newer render frame
        reg.AddVol(1u, gva, 256u, 256u, 1u, 6u, 1u, 3u, 0x10000ull, 0x10000ull,
                   VK_FORMAT_R16G16B16A16_SFLOAT, 200ull, true, false, 0u, nullptr, cva, false, 200ull);
        // Slot 2: matching stride, 1 mip, older render frame
        reg.AddVol(2u, gva, 256u, 256u, 1u, 6u, 1u, 3u, 0x20000ull, 0x20000ull,
                   VK_FORMAT_R16G16B16A16_SFLOAT, 50ull, true, false, 0u, nullptr, cva, false, 50ull);
        // Slot 3: matching stride + mips, oldest render frame (highest rank=3 must win!)
        reg.AddVol(3u, gva, 256u, 256u, 1u, 6u, 6u, 3u, 0x20000ull, 0x20000ull,
                   VK_FORMAT_R16G16B16A16_SFLOAT, 10ull, true, false, 0u, nullptr, cva, false, 10ull);
        // Slot 4: matching stride + mips, tied rank=3, newer render frame (beats slot 3)
        reg.AddVol(4u, gva, 256u, 256u, 1u, 6u, 6u, 3u, 0x20000ull, 0x20000ull,
                   VK_FORMAT_R16G16B16A16_SFLOAT, 12ull, true, false, 0u, nullptr, cva, false, 15ull);
        reg.Finalize();

        SurfaceQuery q{};
        q.gpu_va = gva;
        q.width = 256u;
        q.height = 256u;
        q.depth = 6u;
        q.tex_type = 3u;
        q.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        q.layer_stride = 0x20000ull;
        q.min_mips = 4u;

        const SurfaceMatch m_gva = reg.Find(q);
        const SurfaceMatch m_cva = reg.FindByCpuVa(cva, q);
        CHECK(m_gva.matched && m_gva.kind == SurfaceKind::Vol && m_gva.slot == 4u);
        CHECK(m_cva.matched && m_cva.kind == SurfaceKind::Vol && m_cva.slot == m_gva.slot);
        CHECK(m_cva.view == m_gva.view);

        // With min_mips=1, slot 2 (stride+single_mip => rank=3) beats slot 4 (stride only => rank=2)
        q.min_mips = 1u;
        const SurfaceMatch m_single_gva = reg.Find(q);
        const SurfaceMatch m_single_cva = reg.FindByCpuVa(cva, q);
        CHECK(m_single_gva.matched && m_single_gva.slot == 2u);
        CHECK(m_single_cva.matched && m_single_cva.slot == m_single_gva.slot);
    }

    std::puts("PASS: image_registry_test");
    return 0;
}
