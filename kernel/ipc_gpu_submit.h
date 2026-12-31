// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"
#include "kernel/ipc_hle.h"

// GPU semaphore/syncpoint tracking, GPFIFO submission, and asynchronous GPU
// worker thread runtime for IpcHle.

namespace mariachii::kernel {

inline bool IpcHle::MidRbOccSatisfied(uint32_t slot, bool has_dma) const {
    (void)has_dma;
    return recorder_ == nullptr || !recorder_->HasPendingOccQueries(slot) ||
           recorder_->SlotOccReadyAtMidRb(slot);
}

} // namespace mariachii::kernel
