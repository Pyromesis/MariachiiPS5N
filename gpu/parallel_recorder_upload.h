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

inline void ParallelRecorder::FlushTextureUpload(bool& cb_open) {
    if (!cb_open) return;
    tex_cache_.FlushAstcBatch(upload_cb_);
    tex_cache_.FlushStaging();
    const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
    if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
    ctx_->ResetFence(fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &upload_cb_;
    ctx_->LockQueue();
    const VkResult up_qr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
    ctx_->UnlockQueue();
    if (up_qr != VK_SUCCESS) VkContext::StopOnGpuError("submit texture upload", up_qr);
    ctx_->WaitFence(fence_);
    cb_open = false;
    tex_cache_.ResetStagingForSlot(cur_slot_);
}

} // namespace mariachii::gpu
