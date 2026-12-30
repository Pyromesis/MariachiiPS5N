// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

// FspSaveFs / FspSdmcFs / FspSaveFile / FspSaveDir / FspSaveDataInfoReader contract.
//
// Locking invariants (owned by IpcHle in kernel/ipc_save_fs.cpp):
// - `save_fs_mtx_` serializes filesystem I/O, cached file lengths (`save_file_sizes_` /
//   `save_file_size_valid_`), directory snapshots, and Commit/fsync durability without stalling
//   `ipc_mtx_` callers.
// - Lock order: release `ipc_mtx_` before acquiring `save_fs_mtx_` whenever doing host I/O;
//   reacquire `ipc_mtx_` only after releasing `save_fs_mtx_`.
// - All guest paths are validated through `ipc_internal::JoinSavePath` to block traversal (`..`).

#include <cstddef>
#include <cstdint>

namespace mariachii::kernel {

bool ValidateAndJoinSavePath(const char* root, const char* guest, char* out, size_t out_cap);

} // namespace mariachii::kernel
