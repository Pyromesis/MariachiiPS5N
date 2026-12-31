// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/parallel_recorder.h"

namespace mariachii::gpu {

inline void ParallelRecorder::EnsureTextureUpload(bool& cb_open) {
    if (cb_open) return;
    ctx_->BeginOneShot(upload_pool_, upload_cb_);
    cb_open = true;
}

inline void ParallelRecorder::WaitTextureUploadOverflow() {
    if (!upload_overflow_pending_) return;
    ctx_->WaitFence(fence_);
    upload_overflow_pending_ = false;
}

inline void ParallelRecorder::FlushTextureUpload(bool& cb_open, bool allow_overlap) {
    if (!cb_open) {
        if (!allow_overlap) WaitTextureUploadOverflow();
        return;
    }
    tex_cache_.FlushAstcBatch(upload_cb_);
    tex_cache_.FlushStaging();
    const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
    if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
    WaitTextureUploadOverflow();
    ctx_->ResetFence(fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &upload_cb_;
    ctx_->LockQueue();
    const VkResult up_qr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
    ctx_->UnlockQueue();
    if (up_qr != VK_SUCCESS) VkContext::StopOnGpuError("submit texture upload", up_qr);
    upload_overflow_pending_ = true;
    cb_open = false;
    // Only a full staging buffer requires a mid-frame submit. Record the next
    // batch in the other slot only if the GPU has released its resources.
    const uint32_t other = cur_slot_ ^ 1u;
    if (allow_overlap && (!IsSlotFenceSubmitted(other) ||
        WaitSlotFenceHandle(other, SlotFenceGen(other), 0) == SlotFenceWaitResult::Signaled)) {
        std::swap(upload_slots_[cur_slot_], upload_slots_[other]);
        BindUploadSlot();
    } else {
        WaitTextureUploadOverflow();
    }
    tex_cache_.ResetStagingForSlot(upload_slots_[cur_slot_]);
}

} // namespace mariachii::gpu
