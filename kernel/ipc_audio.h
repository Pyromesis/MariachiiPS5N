// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Audio IPC service family (AudRen, AudDmg, AudSmx, AudOut, HwOpus/Hwacod).
// Member handlers are declared on IpcHle in kernel/ipc_hle.h and defined in
// kernel/ipc_audio.cpp to preserve exact lock ordering (audren_mtx_,
// audsmx_mtx_, hwopus_mtx_) and MARIACHII_PUBLIC_BUILD visibility.
