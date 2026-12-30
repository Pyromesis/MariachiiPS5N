// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>

namespace mariachii::loader {

inline constexpr uint32_t kZbicMagic = 0x4349425Au; // "ZBIC" little-endian

// Returns true when [src, src + src_size) begins with the 4-byte "ZBIC" frame magic.
bool IsZbicFrame(const uint8_t* src, size_t src_size);

// Decompresses a ZBIC-framed payload into [dst, dst + dst_size).
// Returns true only if `src` is a valid ZBIC stream whose output size equals `dst_size`.
bool DecompressZbicBlock(const uint8_t* src, size_t src_size,
                         uint8_t* dst, size_t dst_size);

// Returns the worst-case compressed buffer size for CompressZbicBlock().
size_t ZbicCompressBound(size_t src_size);

// Compresses [src, src + src_size) into a ZBIC-framed payload in [dst, dst + dst_cap).
bool CompressZbicBlock(const uint8_t* src, size_t src_size,
                       uint8_t* dst, size_t dst_cap, size_t* out_size,
                       int level = 3);

} // namespace mariachii::loader
