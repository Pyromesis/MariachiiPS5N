// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "kernel/microkernel.h"
#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"

#include <cstdint>
#include <pthread.h>

extern "C" int scePthreadSetprio(pthread_t thread, int prio);

namespace mariachii::kernel {

inline int HorizonToPs5Prio(int32_t /*hprio*/) {
    // PS5 scePthreadSetprio uses strict non-timesharing SCHED_FIFO real-time priorities (256..767).
    // Horizon 0..63 per-core priority preemption is already enforced deterministically by CoreSched
    // (LockCore / YieldPreempted). Keeping all guest threads at one uniform host priority (600, below
    // GPU/WSI 340..384 and above background packers 720..730) prevents real-time starvation of lower-
    // priority guest threads while they hold short emulator/libc locks (ArbBucket, ipc_mtx, malloc).
    return sched::kPrioGuestUniform;
}

inline uint64_t HostAffinityMaskForCoreMask(uint64_t cmask, uint32_t fallback_core) {
    return sched::GuestDispatchMask(cmask, fallback_core, HOT_PARAM(aff_guest_mask),
                                    HOT_PARAM(aff_guest_assist_cpu));
}

inline void InitPiMutex(pthread_mutex_t* mtx) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    if (pthread_mutex_init(mtx, &attr) != 0) {
        pthread_mutex_init(mtx, nullptr);
    }
    pthread_mutexattr_destroy(&attr);
}


constexpr uint64_t kResultSuccess = 0;
constexpr uint64_t kResultInvalidSize = 0xCA01;          // Kernel::ResultInvalidSize (mod=1, desc=101)
constexpr uint64_t kResultInvalidAddress = 0xCC01;       // Kernel::ResultInvalidAddress (mod=1, desc=102)
constexpr uint64_t kResultInvalidMemoryRegion = 0xD401;  // Kernel::ResultInvalidMemoryRegion (mod=1, desc=106)
constexpr uint64_t kResultInvalidHandle = 0xE401;        // Kernel::ResultInvalidHandle (mod=1, desc=114)
constexpr uint64_t kResultInvalidCombination = 0xE801;   // Kernel::ResultInvalidCombination (mod=1, desc=116)
constexpr uint64_t kResultTimedOut = 0xEA01;             // Kernel::ResultTimedOut (mod=1, desc=117)
constexpr uint64_t kResultCancelled = 0xEC01;            // Kernel::ResultCancelled (mod=1, desc=118)
constexpr uint64_t kResultOutOfRange = 0xEE01;           // Kernel::ResultOutOfRange (mod=1, desc=119)
constexpr uint64_t kResultInvalidEnumValue = 0xF001;     // Kernel::ResultInvalidEnumValue (mod=1, desc=120)
constexpr uint64_t kResultInvalidState = 0xFA01;         // Kernel::ResultInvalidState (mod=1, desc=125)


#ifndef MARIACHII_PUBLIC_BUILD
namespace detail {
void NoteCondInstanceCreated();
void NoteCondInstanceDestroyed();
} // namespace detail
#endif

} // namespace mariachii::kernel

#ifdef MARIACHII_PUBLIC_BUILD
#define MARIACHII_COND_WAIT(cv, mtx, site) pthread_cond_wait((cv), (mtx))
#define MARIACHII_COND_TIMEDWAIT(cv, mtx, ts, site) pthread_cond_timedwait((cv), (mtx), (ts))
#define MARIACHII_COND_CLEAR(cv) ((void)0)
#else
#define MARIACHII_COND_WAIT(cv, mtx, site) CondWaitChecked((cv), (mtx), (site))
#define MARIACHII_COND_TIMEDWAIT(cv, mtx, ts, site) CondTimedWaitChecked((cv), (mtx), (ts), (site))
#define MARIACHII_COND_CLEAR(cv) ClearCondMutexBinding((cv))
#endif
