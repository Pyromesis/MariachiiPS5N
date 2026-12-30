// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Video decode IPC service (nx2:vdec / nx2:vdecsvc) and VdecSession setup.
// Member handlers are declared on IpcHle in kernel/ipc_hle.h and defined in
// kernel/ipc_video.cpp to preserve exact lock ordering.
