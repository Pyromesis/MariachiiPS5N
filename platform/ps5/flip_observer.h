// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstdint>

namespace mariachii::platform {

// A layout-only fallback still has a real output time. It cannot confirm
// that a checkpoint or a Step produced a new guest picture.
constexpr bool HasGuestPicture(bool needs_blit, bool blitted) {
    return !needs_blit || blitted;
}

struct FlipObservation {
    struct Sample { uint64_t frame, picture; };
    std::atomic<uint64_t> marker{}, frame{}, picture{};
    void Publish(uint64_t id, uint64_t seq, bool valid) {
        marker.store(0, std::memory_order_release);
        frame.store(seq, std::memory_order_release);
        picture.store(valid ? seq : 0, std::memory_order_release);
        marker.store(id, std::memory_order_release);
    }
    Sample Read(uint64_t id) const {
        if (!id || marker.load(std::memory_order_acquire) != id) return {};
        Sample sample{frame.load(std::memory_order_acquire), picture.load(std::memory_order_acquire)};
        return marker.load(std::memory_order_acquire) == id ? sample : Sample{};
    }
};

#ifdef MARIACHII_HOST_BUILD
inline void SetFlipCadence(uint32_t, uint32_t) {}
inline void UpdateFlipDivisor(uint32_t) {}
inline void StartFlipObserver() {}
inline void StopFlipObserver() {}
inline void ExpectFlip(uint64_t, uint32_t, bool = true) {}
inline void CancelFlip(uint64_t, uint32_t) {}
inline bool GetLastHardwareVblank(uint64_t*, uint64_t*) { return false; }
inline uint64_t LastShownGuestFrame() { return 0; }
#else
void SetFlipCadence(uint32_t refresh_millihz, uint32_t divisor);
void UpdateFlipDivisor(uint32_t divisor);
void StartFlipObserver();
void StopFlipObserver();
void ExpectFlip(uint64_t seq, uint32_t image, bool picture = true);
void CancelFlip(uint64_t seq, uint32_t image);
bool GetLastHardwareVblank(uint64_t* out_vblank_ns, uint64_t* out_period_ns);
// Last guest sequence actually identified by the output marker, or zero without evidence.
uint64_t LastShownGuestFrame();
#endif

} // namespace mariachii::platform
