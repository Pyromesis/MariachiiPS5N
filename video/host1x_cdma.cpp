// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "video/host1x_cdma.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace mariachii::video {

void InitPrioInheritMutex(pthread_mutex_t* m) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(m, &attr);
    pthread_mutexattr_destroy(&attr);
}

void Host1xIovaTable::Erase(Ranges::iterator it) {
    if (!it->second.pins) --deferred_;
    handles_.erase(it->second.handle);
    ranges_.erase(it);
}

uint32_t Host1xIovaTable::MapBuffer(uint32_t handle, uint64_t cpu, uint64_t length) {
    constexpr uint64_t limit = uint64_t{1} << 32;
    constexpr uint64_t va_end = uint64_t{1} << 38;
    if (!handle || !length || length > limit - kIovaBase || cpu > va_end - length) return 0;
    VideoLock lock(mutex_);
    if (auto h = handles_.find(handle); h != handles_.end()) {
        auto it = ranges_.find(h->second);
        Entry& e = it->second;
        if (e.cpu == cpu && e.length == length) {
            if (e.pins == UINT32_MAX) return 0;
            if (e.pins++ == 0) --deferred_;
            return it->first;
        }
        if (e.pins) return 0;
        Erase(it);
    }

    const uint64_t size = (length + 4095) & ~uint64_t{4095};
    for (;;) {
        uint64_t begin = kIovaBase;
        auto oldest = ranges_.end();
        for (auto it = ranges_.begin(); it != ranges_.end(); ++it) {
            if (begin + size <= it->first) break;
            const Entry& e = it->second;
            if (!e.pins && (oldest == ranges_.end() || e.released < oldest->second.released))
                oldest = it;
            begin = it->first + e.rounded;
        }
        if (begin + size <= limit) {
            const auto addr = static_cast<uint32_t>(begin);
            handles_.emplace(handle, addr);
            ranges_.emplace(addr, Entry{cpu, length, size, ++serial_, 0, handle, 1});
            return addr;
        }
        if (oldest == ranges_.end()) return 0;
        Erase(oldest);
    }
}

void Host1xIovaTable::UnmapBuffer(uint32_t handle) {
    VideoLock lock(mutex_);
    if (auto h = handles_.find(handle); h != handles_.end()) {
        auto& e = ranges_.find(h->second)->second;
        if (e.pins && --e.pins == 0) {
            e.released = ++serial_;
            ++deferred_;
        }
    }
}

void Host1xIovaTable::FreeNvMapHandle(uint32_t handle) {
    VideoLock lock(mutex_);
    if (auto h = handles_.find(handle); h != handles_.end()) Erase(ranges_.find(h->second));
}

void Host1xIovaTable::Reset() {
    VideoLock lock(mutex_);
    handles_.clear();
    ranges_.clear();
    deferred_ = 0;
    ++serial_;
}

size_t Host1xIovaTable::MappedCount() const {
    VideoLock lock(mutex_);
    return ranges_.size();
}
size_t Host1xIovaTable::DeferredCount() const {
    VideoLock lock(mutex_);
    return deferred_;
}
uint64_t Host1xIovaTable::Epoch() const {
    VideoLock lock(mutex_);
    return serial_;
}

const Host1xIovaTable::Entry* Host1xIovaTable::Locate(
        uint32_t addr, uint64_t epoch, size_t bytes, uint64_t& cpu) const {
    auto it = ranges_.upper_bound(addr);
    if (it == ranges_.begin()) return nullptr;
    --it;
    const auto& e = it->second;
    const uint64_t off = addr - it->first;
    if (e.born > epoch || off >= e.rounded) return nullptr;
    if (bytes && (off >= e.length || bytes > e.length - off)) return nullptr;
    cpu = e.cpu + off;
    return &e;
}

bool Host1xIovaTable::TranslateIova(uint32_t addr, uint64_t* cpu, uint64_t* available) const {
    VideoLock lock(mutex_);
    uint64_t translated;
    const Entry* e = Locate(addr, serial_, 0, translated);
    if (!e) return false;
    if (cpu) *cpu = translated;
    if (available) *available = e->rounded - (translated - e->cpu);
    return true;
}

bool Host1xIovaTable::Access::Read(uint32_t addr, void* out, size_t size) const {
    VideoLock lock(table.mutex_);
    uint64_t cpu;
    if (!out || !fastmem || !size || !table.Locate(addr, epoch, size, cpu)) return false;
    std::memcpy(out, fastmem + cpu, size);
    return true;
}

uint64_t Host1xIovaTable::Access::Identity(uint32_t addr) const {
    VideoLock lock(table.mutex_);
    uint64_t cpu;
    const Entry* found = table.Locate(addr, epoch, 1, cpu);
    return found ? found->born : 0;
}

bool Host1xIovaTable::Access::Readable(uint32_t addr, size_t size) const {
    VideoLock lock(table.mutex_);
    uint64_t cpu;
    return fastmem && size && table.Locate(addr, epoch, size, cpu);
}

bool Host1xIovaTable::Access::Write(std::span<const Plane> planes, uint64_t* written) const {
    if (!fastmem || !written || planes.empty()) return false;
    VideoLock lock(table.mutex_);
    for (size_t i = 0; i < planes.size(); ++i) {
        const auto& p = planes[i];
        if (p.bytes.empty() || !table.Locate(p.address, epoch, p.bytes.size(), written[i]))
            return false;
        for (size_t j = 0; j < i; ++j)
            if (written[i] < written[j] + planes[j].bytes.size() &&
                written[j] < written[i] + p.bytes.size()) return false;
    }
    for (size_t i = 0; i < planes.size(); ++i)
        std::memcpy(fastmem + written[i], planes[i].bytes.data(), planes[i].bytes.size());
    return true;
}

// Host1x 02/06 uclass registers are word indices. THI's data register targets
// the selected engine method, not the following CDMA offset.
bool Host1xCdmaParser::Method(uint32_t offset, uint32_t arg, const Sink& sink) {
    if (offset == 0) {
        if (sink.on_inc_syncpt) sink.on_inc_syncpt(arg & 255, (arg >> 8) & 255, sink.ctx);
    } else if (device_ == Host1xClassId::Control) {
        switch (static_cast<Host1xControlMethod>(offset)) {
        case Host1xControlMethod::Wait:
            if (sink.on_wait_syncpt) sink.on_wait_syncpt(arg >> 24, arg & 0xffffff, sink.ctx);
            break;
        case Host1xControlMethod::LoadSyncptPayload32:
            threshold_ = arg;
            break;
        case Host1xControlMethod::WaitSyncpt32:
            if (sink.on_wait_syncpt) sink.on_wait_syncpt(arg & 0x3ff, threshold_, sink.ctx);
            break;
        }
    } else if (offset == uint32_t(Host1xThiMethod::SetMethod0)) {
        selected_ = arg;
    } else if (offset == uint32_t(Host1xThiMethod::SetMethod1) && sink.on_device_method) {
        if (device_ == Host1xClassId::NvDec || device_ == Host1xClassId::NvDec1 ||
            device_ == Host1xClassId::GraphicsVic) sink.on_device_method(selected_, arg, sink.ctx);
    }
    return !sink.keep_running || sink.keep_running(sink.ctx);
}

bool Host1xCdmaParser::Execute(std::span<const uint32_t> words, const Sink& sink,
                              size_t& budget, unsigned depth) {
    if (words.size() > budget || depth > 8) return false;
    budget -= words.size();
    while (!words.empty()) {
        const uint32_t op = words.front();
        words = words.subspan(1);
        const uint32_t offset = (op >> 16) & 0xfff;
        const uint32_t arg = op & 0xffff;
        const auto mode = static_cast<Host1xSubmissionMode>(op >> 28);
        using Mode = Host1xSubmissionMode;
        switch (mode) {
        case Mode::SetClass:
        case Mode::Mask: {
            uint32_t mask = mode == Mode::SetClass ? (arg & 63u) : arg;
            if (size_t(std::popcount(mask)) > words.size()) return false;
            if (mode == Mode::SetClass) device_ = static_cast<Host1xClassId>(arg >> 6);
            while (mask) {
                if (!Method(offset + std::countr_zero(mask), words.front(), sink)) return false;
                mask &= mask - 1;
                words = words.subspan(1);
            }
            break;
        }
        case Mode::Immediate:
            if (!Method(offset, arg, sink)) return false;
            break;
        case Mode::Incrementing:
        case Mode::NonIncrementing:
            if (words.size() < arg) return false;
            for (uint32_t i = 0; i < arg; ++i)
                if (!Method(offset + (mode == Mode::Incrementing ? i : 0), words[i], sink)) return false;
            words = words.subspan(arg);
            break;
        case Mode::Gather:
        case Mode::GatherWide: {
            const unsigned addr_words = (mode == Mode::GatherWide ? 2 : 1);
            if (words.size() < addr_words || (addr_words == 2 && words[1])) return false;
            const uint32_t src = words[0];
            words = words.subspan(addr_words);
            const size_t n = arg & 0x3fff;
            if (n == 0) break;
            if ((src & 3) || !sink.gather || n > budget || depth == 8) return false;
            std::vector<uint32_t> gathered(n);
            if (!sink.gather(src, gathered.data(), n * sizeof(uint32_t), sink.ctx)) return false;
            if (arg & 0x8000) {
                budget -= n;
                for (uint32_t i = 0; i < n; ++i)
                    if (!Method(offset + ((arg & 0x4000) ? i : 0), gathered[i], sink)) return false;
            } else if (!Execute(gathered, sink, budget, depth + 1)) return false;
            break;
        }
        case Mode::Stream:
        case Mode::Payload:
        case Mode::Mutex:
            // Stream address spaces and register banks are isolated per channel.
            break;
        default:
            return false;
        }
    }
    return true;
}

bool Host1xCdmaParser::ProcessWords(const uint32_t* words, size_t count, const Sink& sink) {
    size_t budget = 1u << 20;
    return (!count || words) && count <= budget && Execute({words, count}, sink, budget, 0);
}

} // namespace mariachii::video
