// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

// Video decode IPC service (nx2:vdec / nx2:vdecsvc) and VdecSession setup.
// Member handlers are declared on IpcHle in kernel/ipc_hle.h and defined in
// kernel/ipc_video.cpp.

#include "kernel/ipc_hle.h"
#include "video/nx2_vdec.h"

#include <atomic>
#include <cstdint>
#include <pthread.h>

namespace mariachii::kernel {

struct IpcHleServiceState::VdecSession {
    IpcHle* owner = nullptr;
    uint32_t syncpt = kVdecSyncptBase;
    std::atomic<uint32_t> event_handle{0};
    pthread_mutex_t ready_mtx = PTHREAD_MUTEX_INITIALIZER;
    bool ready_running = false;
    struct VdecWaiter {
        bool active = false;
        uint32_t val = 0;
        uint32_t ev = 0;
    };
    VdecWaiter waiters[32]{};
    video::Nx2VideoEngine engine{};
    VdecSession() {
        pthread_mutexattr_t attr{};
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(&ready_mtx, &attr) != 0) {
            pthread_mutex_init(&ready_mtx, nullptr);
        }
        pthread_mutexattr_destroy(&attr);
    }
    ~VdecSession() {
        engine.Shutdown();
        pthread_mutex_destroy(&ready_mtx);
    }
};


} // namespace mariachii::kernel
