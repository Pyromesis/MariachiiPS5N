// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// GPU driver, syncpoint, GSV, and MM IPC services (nvdrv, nx2:gsv, nx2:syncpt,
// nx2:gpu, mm:u). Member handlers are declared on IpcHle in kernel/ipc_hle.h
// and defined in kernel/ipc_nvdrv.cpp to preserve exact lock ordering.
