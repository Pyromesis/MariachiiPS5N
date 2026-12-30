// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <pthread.h>
#include <span>
#include <vector>

namespace mariachii::video {

void InitPrioInheritMutex(pthread_mutex_t* m);
struct VideoMutex {
    pthread_mutex_t value;
    VideoMutex() { InitPrioInheritMutex(&value); }
    ~VideoMutex() { pthread_mutex_destroy(&value); }
    VideoMutex(const VideoMutex&) = delete;
    VideoMutex& operator=(const VideoMutex&) = delete;
};
struct VideoLock {
    VideoMutex& mutex;
    explicit VideoLock(VideoMutex& m) : mutex(m) { pthread_mutex_lock(&mutex.value); }
    ~VideoLock() { pthread_mutex_unlock(&mutex.value); }
    VideoLock(const VideoLock&) = delete;
    VideoLock& operator=(const VideoLock&) = delete;
};

// NVMap pins use a separate 32-bit address space. The epoch on each submission
// prevents a delayed command from touching a new allocation in a recycled slot.
class Host1xIovaTable {
public:
    static constexpr uint32_t kIovaBase = 0x20000000;
    uint32_t MapBuffer(uint32_t handle, uint64_t cpu, uint64_t length);
    void UnmapBuffer(uint32_t handle);
    void FreeNvMapHandle(uint32_t handle);
    void Reset();
    size_t MappedCount() const;
    size_t DeferredCount() const;
    uint64_t Epoch() const;
    bool TranslateIova(uint32_t addr, uint64_t* cpu, uint64_t* available) const;

    struct Plane {
        uint32_t address;
        std::span<const uint8_t> bytes;
    };
    struct Access {
        const Host1xIovaTable& table;
        uint8_t* fastmem;
        uint64_t epoch;
        bool Read(uint32_t addr, void* out, size_t size) const;
        bool Readable(uint32_t addr, size_t size) const;
        // All planes are checked together before any guest data is changed.
        bool Write(std::span<const Plane> planes, uint64_t* written) const;
        uint64_t Identity(uint32_t addr) const;
    };

private:
    struct Entry {
        uint64_t cpu, length, rounded, born, released;
        uint32_t handle, pins;
    };
    using Ranges = std::map<uint32_t, Entry>;
    const Entry* Locate(uint32_t addr, uint64_t epoch, size_t bytes, uint64_t& cpu) const;
    void Erase(Ranges::iterator it);
    mutable VideoMutex mutex_;
    Ranges ranges_;
    std::map<uint32_t, uint32_t> handles_;
    uint64_t serial_ = 0;
    size_t deferred_ = 0;
};

enum class Host1xClassId : uint32_t {
    Control = 1, GraphicsVic = 0x5d, NvDec = 0xf0, NvDec1 = 0xf5
};
enum class Host1xThiMethod : uint32_t { IncSyncpt = 0, SetMethod0 = 0x10, SetMethod1 = 0x11 };
enum class Host1xControlMethod : uint32_t { Wait = 8, LoadSyncptPayload32 = 0x4e, WaitSyncpt32 = 0x50 };
enum class Host1xSubmissionMode : uint32_t {
    SetClass = 0, Incrementing, NonIncrementing, Mask, Immediate, Restart,
    Gather, Stream, Payload = 9, GatherWide = 12, Mutex = 14
};
constexpr uint32_t MakeHost1xHeader(Host1xSubmissionMode op, uint32_t method, uint32_t value) {
    return (uint32_t(op) << 28) | ((method & 4095u) << 16) | (value & 65535u);
}

class Host1xCdmaParser {
public:
    struct Sink {
        void* ctx{};
        void (*on_device_method)(uint32_t, uint32_t, void*){};
        void (*on_inc_syncpt)(uint32_t, uint32_t, void*){};
        void (*on_wait_syncpt)(uint32_t, uint32_t, void*){};
        bool (*gather)(uint32_t, void*, size_t, void*){};
        bool (*keep_running)(void*){};
    };
    explicit Host1xCdmaParser(Host1xClassId initial = Host1xClassId::Control) : device_(initial) {}
    bool ProcessWords(const uint32_t* words, size_t count, const Sink& sink);
    Host1xClassId CurrentClass() const { return device_; }

private:
    bool Execute(std::span<const uint32_t> stream, const Sink& sink, size_t& budget, unsigned depth);
    bool Method(uint32_t offset, uint32_t arg, const Sink& sink);
    Host1xClassId device_;
    uint32_t selected_ = 0, threshold_ = 0;
};

} // namespace mariachii::video
