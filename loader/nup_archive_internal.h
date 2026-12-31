// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only


#pragma once

#include "loader/nup_archive.h"

#include "loader/control_titles.h"
#include "loader/display_images.h"
#include "loader/npdm.h"
#include "loader/zstd_seek.h"
#include "memory/guest_memory.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <zstd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <unordered_set>

namespace mariachii::loader::nup_detail {

inline void InitPiMutex(pthread_mutex_t* mtx) {
    pthread_mutexattr_t attr{};
    pthread_mutexattr_init(&attr);
#ifdef PTHREAD_PRIO_INHERIT
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
#endif
    pthread_mutex_init(mtx, &attr);
    pthread_mutexattr_destroy(&attr);
}


} // namespace mariachii::loader::nup_detail
