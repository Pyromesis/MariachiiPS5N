// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Display and vsync IPC services (vi:*, nx2:vi2, TickVsync, present pacing).
// Member handlers are declared on IpcHle in kernel/ipc_hle.h and defined in
// kernel/ipc_vi.cpp to preserve exact lock ordering (ipc_mtx_, gpu_mtx_).
