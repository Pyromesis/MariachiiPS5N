// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "kernel/ipc_hle.h"

#include <cstddef>
#include <cstdint>

namespace mariachii::kernel {

struct IpcHle::SealedFrameMetricsExtra {
    bool overlap_eligible = false;
    bool overlap_active = false;
    double overlap_ms = 0.0;
    uint32_t tex_uploads = 0;
    uint32_t tex_reuploads = 0;
    uint32_t pso_compiles = 0;
    double pso_compile_ms = 0.0;
};

struct IpcHle::SealedFrameMetricsCtx {
    uint64_t pres_num = 0;
    size_t shader_count = 0;
    uint32_t scene_res_w = 0;
    uint32_t scene_res_h = 0;
    double cur_gw_ms = 0.0;
    double cur_spw_ms = 0.0;
    bool new_pres_session = false;
};

} // namespace mariachii::kernel
