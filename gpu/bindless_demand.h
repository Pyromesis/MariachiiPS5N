// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

namespace mariachii::gpu {

// One frame's conservative union of visible TIC slots. All words in every
// proven source are included, regardless of which index a GPU lane computes.
class BindlessDemand {
public:
    static constexpr unsigned kSlots = 65536;
    void Begin() {
        words_.fill(0);
        scanned_.fill({});
        words_[0] = 1; // Also covers clamped and robust out-of-bounds reads.
    }
    void Include(const uint8_t* bytes, uint32_t size) {
        for (uint32_t off = 0; off < size / 4; ++off) {
            uint32_t handle;
            std::memcpy(&handle, bytes + off * 4, sizeof(handle));
            const uint32_t tic = handle & 0xfffffu;
            if (tic < kSlots) words_[tic >> 6] |= 1ull << (tic & 63);
        }
    }
    bool Contains(uint32_t index) const {
        return index < kSlots && (words_[index >> 6] & (1ull << (index & 63))) != 0;
    }
    template<class F> void Visit(F&& visit) const {
        for (uint32_t k = 0; k < words_.size(); ++k) {
            for (uint64_t w = words_[k]; w != 0; w &= w - 1)
                visit(k * 64u + static_cast<unsigned>(std::countr_zero(w)));
        }
    }
    bool AlreadyScanned(uint64_t address, uint32_t bytes) const {
        const auto& e = scanned_[Slot(address)];
        return address && e.address == address && e.bytes >= bytes;
    }
    void MarkScanned(uint64_t address, uint32_t bytes) {
        scanned_[Slot(address)] = {address, bytes};
    }
private:
    struct Range { uint64_t address; uint32_t bytes; };
    static unsigned Slot(uint64_t addr) { return ((addr >> 8) ^ (addr >> 16)) & 63u; }
    std::array<uint64_t, kSlots / 64> words_{};
    std::array<Range, 64> scanned_{};
};

} // namespace mariachii::gpu
