// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "log.h"
#include "platform/memory_account.h"

#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/klog.h>
#endif

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" {
int sceSystemServiceHideSplashScreen(void);
int sceSystemServiceLoadExec(const char* path, const char* const* argv);
int sceKernelUsleep(uint32_t microseconds);

// Called by app_crt.cpp after main() returns; cleanly requests shell exit
// so the console does not flag a normal return as a crash.
void catchReturnFromMain(int status) {
    if (status != 0) {
        mariachii::platform::SaveCrashLog("non-zero exit");
    }
    mariachii::platform::Log("exit status %d: asking shell to close title", status);
    std::fflush(nullptr);
    sceKernelUsleep(300000); // Allow stderr->klog pipe thread to drain before LoadExec kills process
    (void)sceSystemServiceLoadExec("exit", nullptr);
    for (;;) {
        sceKernelUsleep(100000);
    }
}
} // extern "C"
#endif

namespace mariachii::platform {

namespace {
constexpr size_t kLogRingLines = 1024;
constexpr size_t kLogLineCap = 384;
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(kLogLineCap % sizeof(uint64_t) == 0);

struct LogRingEntry {
    std::atomic<uint64_t> seq{0};
    std::atomic<uint64_t> text[kLogLineCap / sizeof(uint64_t)]{};
};

pthread_mutex_t g_log_mtx = PTHREAD_MUTEX_INITIALIZER;
LogRingEntry g_log_ring[kLogRingLines]{};
std::atomic<uint64_t> g_log_seq{0};

// A signal may interrupt the writer. Never wait for an in-progress entry.
bool ReadLogLine(uint64_t seq, char (&line)[kLogLineCap], size_t& len) {
    const auto& entry = g_log_ring[seq & (kLogRingLines - 1u)];
    if (entry.seq.load(std::memory_order_acquire) != seq) return false;
    len = 0;
    for (const auto& chunk : entry.text) {
        const uint64_t word = chunk.load(std::memory_order_relaxed);
        std::memcpy(line + len, &word, sizeof(word));
        const size_t end = len + sizeof(word);
        while (len < end && line[len]) ++len;
        if (len < end) break;
    }
    // Seeing even one word from a later writer pairs its release fence with
    // this acquire fence, making the invalidated sequence visible here.
    std::atomic_thread_fence(std::memory_order_acquire);
    return len < kLogLineCap && entry.seq.load(std::memory_order_relaxed) == seq;
}
} // namespace

void Init(const char* title_name) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    if (pthread_mutex_init(&g_log_mtx, &attr) != 0) {
        pthread_mutex_init(&g_log_mtx, nullptr);
    }
    pthread_mutexattr_destroy(&attr);
#ifndef MARIACHII_HOST_BUILD
    static char prefix[64];
    std::snprintf(prefix, sizeof(prefix), "[%s] ", title_name);
    const int captured = ps5_klog_capture_stderr(prefix);
    Log("init (stderr->klog: %s)", captured == 0 ? "yes" : "no");
    Log("splash dismissed: %d", sceSystemServiceHideSplashScreen());
#else
    Log("init host (%s)", title_name ? title_name : "host");
#endif
}

void Log(const char* fmt, ...) {
    char buf[kLogLineCap]{};
    va_list args;
    va_start(args, fmt);
    va_list args_full;
    va_copy(args_full, args);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (n < 0) {
        va_end(args_full);
        return;
    }
    // Keep 383 chars in the in-memory ring, but send full lines up to 2047 chars to stderr (klog)
    // using a stack buffer. Crash handlers read the ring via CopyLogTailAsyncSafe.
    char full_buf[2048];
    const char* out_line = buf;
    if (static_cast<size_t>(n) >= sizeof(buf)) {
        std::vsnprintf(full_buf, sizeof(full_buf), fmt, args_full);
        out_line = full_buf;
    }
    va_end(args_full);

    pthread_mutex_lock(&g_log_mtx);
    const uint64_t seq = g_log_seq.load(std::memory_order_relaxed) + 1u;
    auto& e = g_log_ring[seq & (kLogRingLines - 1u)];
    e.seq.store(0u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    const size_t len = std::min(size_t(n), sizeof(buf) - 1);
    for (size_t i = 0; i <= len / sizeof(uint64_t); ++i) {
        uint64_t word;
        std::memcpy(&word, buf + i * sizeof(word), sizeof(word));
        e.text[i].store(word, std::memory_order_relaxed);
    }
    e.seq.store(seq, std::memory_order_release);
    g_log_seq.store(seq, std::memory_order_release);
    std::fputs(out_line, stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);
    pthread_mutex_unlock(&g_log_mtx);
}

uint64_t CurrentLogSeq() {
    return g_log_seq.load(std::memory_order_acquire);
}

size_t CopyLogTail(uint64_t after_seq, std::string* out, uint64_t* out_last_seq,
                   size_t max_lines, const char* substr_filter) {
    if (!out) return 0;
    out->clear();
    pthread_mutex_lock(&g_log_mtx);
    const uint64_t cur = g_log_seq.load(std::memory_order_acquire);
    if (out_last_seq) *out_last_seq = cur;
    if (cur == 0 || after_seq >= cur) {
        pthread_mutex_unlock(&g_log_mtx);
        return 0;
    }
    const uint64_t oldest = (cur > kLogRingLines) ? (cur - kLogRingLines + 1u) : 1u;
    uint64_t start = (after_seq + 1u > oldest) ? (after_seq + 1u) : oldest;
    const bool has_filter = substr_filter && substr_filter[0] != '\0';
    char line[kLogLineCap];
    size_t len = 0;
    if (after_seq == 0 && max_lines > 0 && cur >= start + max_lines && !has_filter) {
        start = cur - max_lines + 1u;
    } else if (after_seq == 0 && max_lines > 0 && has_filter) {
        size_t matched = 0;
        for (uint64_t s = cur; s >= start; --s) {
            if (ReadLogLine(s, line, len) && std::strstr(line, substr_filter) && ++matched == max_lines) {
                start = s;
                break;
            }
        }
    }
    size_t count = 0;
    for (uint64_t s = start; s <= cur; ++s) {
        if (!ReadLogLine(s, line, len)) continue;
        if (has_filter && !std::strstr(line, substr_filter)) continue;
        out->append(line, len);
        out->push_back('\n');
        ++count;
        if (max_lines > 0 && count >= max_lines) break;
    }
    pthread_mutex_unlock(&g_log_mtx);
    return count;
}

size_t CopyLogTailAsyncSafe(char* dst, size_t cap) {
    if (!dst || cap < 2u) return 0u;
    const uint64_t cur = g_log_seq.load(std::memory_order_acquire);
    if (cur == 0u) {
        dst[0] = '\0';
        return 0u;
    }
    const uint64_t oldest = (cur > kLogRingLines) ? (cur - kLogRingLines + 1u) : 1u;
    // Copy newest first into the end of the buffer. If the ring wraps during
    // the copy, retain the complete suffix without revisiting any entry.
    const size_t limit = std::min(cap - 1u, kLogRingLines * kLogLineCap);
    size_t start = limit;
    char line[kLogLineCap];
    for (uint64_t s = cur; s >= oldest; --s) {
        size_t len;
        if (!ReadLogLine(s, line, len) || len + 1u > start) break;
        dst[--start] = '\n';
        start -= len;
        std::memcpy(dst + start, line, len);
    }
    const size_t pos = limit - start;
    std::memmove(dst, dst + start, pos);
    dst[pos] = '\0';
    return pos;
}

void SaveCrashLog(const char* reason) {
    static uint32_t g_crash_saved = 0u;
    if (__atomic_exchange_n(&g_crash_saved, 1u, __ATOMIC_ACQ_REL) != 0u) return;
#ifndef MARIACHII_HOST_BUILD
    const char* dir = "/data/mariachii/log";
    (void)::mkdir("/data/mariachii", 0755);
    (void)::mkdir(dir, 0755);
    char path[160];
    time_t now = ::time(nullptr);
    struct tm tm_buf {};
    if (now > 0 && ::gmtime_r(&now, &tm_buf) != nullptr) {
        std::snprintf(path, sizeof(path),
                      "%s/crash_%04d%02d%02d_%02d%02d%02d.log",
                      dir, tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
                      tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    } else {
        std::snprintf(path, sizeof(path), "%s/crash_%llu.log",
                      dir, static_cast<unsigned long long>(NowNs()));
    }
    const int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    char header[256];
    const int hlen = std::snprintf(
        header, sizeof(header),
        "=== Mariachii Crash Log ===\nreason: %s\nmono_ns: %llu\n---\n",
        (reason && reason[0] != '\0') ? reason : "unknown",
        static_cast<unsigned long long>(NowNs()));
    if (hlen > 0) {
        const size_t n = static_cast<size_t>(hlen < static_cast<int>(sizeof(header)) ? hlen : static_cast<int>(sizeof(header)) - 1);
        (void)::write(fd, header, n);
    }
    static char g_crash_tail[65536];
    const size_t tlen = CopyLogTailAsyncSafe(g_crash_tail, sizeof(g_crash_tail));
    if (tlen > 0u) (void)::write(fd, g_crash_tail, tlen);
    (void)::close(fd);
    std::fprintf(stderr, "[Mariachii] crash log saved to %s\n", path);
    std::fflush(stderr);
#else
    (void)reason;
#endif
}

uint64_t NowNs() {
    struct timespec t {};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<uint64_t>(t.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(t.tv_nsec);
}

double NowSeconds() {
    return static_cast<double>(NowNs()) * 1e-9;
}

static uint64_t g_dm_total_bytes = 0;
static uint64_t g_dm_free_bytes = 0;
static uint64_t g_dm_largest_bytes = 0;
static uint32_t g_dm_valid = 0;

void UpdateCachedDmStats(uint64_t total_bytes, uint64_t free_bytes, uint64_t largest_bytes) {
    __atomic_store_n(&g_dm_total_bytes, total_bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&g_dm_free_bytes, free_bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&g_dm_largest_bytes, largest_bytes, __ATOMIC_RELAXED);
    __atomic_store_n(&g_dm_valid, 1u, __ATOMIC_RELEASE);
    MemoryAccount::OnDmStatsRefreshed(total_bytes, free_bytes, largest_bytes);
}

bool GetCachedDmStats(uint64_t* out_free_bytes, uint64_t* out_largest_bytes,
                      uint64_t* out_total_bytes) {
    if (__atomic_load_n(&g_dm_valid, __ATOMIC_ACQUIRE) == 0u) return false;
    if (out_free_bytes) *out_free_bytes = __atomic_load_n(&g_dm_free_bytes, __ATOMIC_RELAXED);
    if (out_largest_bytes) *out_largest_bytes = __atomic_load_n(&g_dm_largest_bytes, __ATOMIC_RELAXED);
    if (out_total_bytes) *out_total_bytes = __atomic_load_n(&g_dm_total_bytes, __ATOMIC_RELAXED);
    return true;
}

} // namespace mariachii::platform
