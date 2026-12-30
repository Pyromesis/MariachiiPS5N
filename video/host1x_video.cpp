// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "video/host1x_video.h"

#include <atomic>
#include <cstring>
#include <utility>

namespace mariachii::video {

struct Host1xEngine::Device {
    struct Batch {
        std::vector<uint32_t> words;
        uint64_t ticket, epoch;
    };

    // Each channel owns its register file and command order. A compositor
    // blocked on a frame never holds the decoder or the address table lock.
    struct Channel {
        Device& bus;
        Host1xChannelKind kind;
        uint32_t id, syncpoint;
        Host1xCdmaParser parser;
        std::unique_ptr<NvdecUnit> decoder;
        std::unique_ptr<VicUnit> compositor;
        std::deque<Batch> todo;
        uint64_t emitted{}, retired{}, epoch{};
        size_t queued{};
        pthread_t thread{};
        bool running{}, stop{}, stopped_at_wait{};

        Channel(Device& b, Host1xChannelKind k, uint32_t index, uint32_t sp)
            : bus(b), kind(k), id(index), syncpoint(sp),
              parser(k == Host1xChannelKind::Vic ? Host1xClassId::GraphicsVic : Host1xClassId::NvDec) {}

        Host1xIovaTable::Access Access() const {
            return {bus.table, bus.fastmem, epoch};
        }
        void Wait(uint32_t index, uint32_t target) {
            VideoLock lk(bus.mutex);
            if (index >= bus.values.size()) {
                stopped_at_wait = true;
                return;
            }
            while (int32_t(bus.values[index] - target) < 0) {
                if (stop || !bus.online) {
                    stopped_at_wait = true;
                    return;
                }
                pthread_cond_wait(&bus.progress, &bus.mutex.value);
            }
        }
        void Signal(uint32_t index) {
            if (index >= bus.values.size()) return;
            const auto& cb = bus.callbacks;
            if (cb.on_inc_syncpt) cb.on_inc_syncpt(index, 1, cb.user);
            VideoLock lk(bus.mutex);
            ++bus.values[index];
            pthread_cond_broadcast(&bus.progress);
        }
        void Dispatch(uint32_t m, uint32_t a) {
            const bool vic = parser.CurrentClass() == Host1xClassId::GraphicsVic;
            if (vic != (kind == Host1xChannelKind::Vic)) {
                ++bus.faults;
                return;
            }
            if (vic) {
                if (!compositor) compositor = std::make_unique<VicUnit>();
                const auto action = compositor->Write(m, a, Access(), bus.frames, bus.callbacks);
                if (action == VicUnit::Action::Composed) ++bus.delivered;
                if (action == VicUnit::Action::Rejected) ++bus.faults;
            } else {
                if (!decoder) decoder = std::make_unique<NvdecUnit>();
                if (!decoder->Write(m, a, Access(), id, bus.frames)) ++bus.faults;
            }
        }

        static void* Run(void* user) {
            auto& ch = *static_cast<Channel*>(user);
            auto& d = ch.bus;
            Host1xCdmaParser::Sink sink;
            sink.ctx = &ch;
            sink.on_device_method = [](uint32_t m, uint32_t v, void* p) {
                static_cast<Channel*>(p)->Dispatch(m, v);
            };
            sink.on_inc_syncpt = [](uint32_t id, uint32_t, void* p) {
                static_cast<Channel*>(p)->Signal(id);
            };
            sink.on_wait_syncpt = [](uint32_t id, uint32_t v, void* p) {
                static_cast<Channel*>(p)->Wait(id, v);
            };
            sink.keep_running = [](void* p) { return !static_cast<Channel*>(p)->stopped_at_wait; };
            sink.gather = [](uint32_t addr, void* dst, size_t bytes, void* p) {
                return static_cast<Channel*>(p)->Access().Read(addr, dst, bytes);
            };
            for (;;) {
                Batch job;
                {
                    VideoLock lk(d.mutex);
                    while (ch.todo.empty() && !ch.stop)
                        pthread_cond_wait(&d.progress, &d.mutex.value);
                    if (ch.todo.empty() || !d.online) return nullptr;
                    job = std::move(ch.todo.front());
                    ch.queued -= job.words.size();
                    ch.todo.pop_front();
                }

                ch.epoch = job.epoch;
                ch.stopped_at_wait = false;
                if (!ch.parser.ProcessWords(job.words.data(), job.words.size(), sink)) ++d.faults;
                {
                    VideoLock lk(d.mutex);
                    ch.retired = job.ticket;
                    pthread_cond_broadcast(&d.progress);
                    if (ch.stopped_at_wait && ch.stop) return nullptr;
                }
            }
        }
    };

    VideoMutex mutex;
    pthread_cond_t progress = PTHREAD_COND_INITIALIZER;
    uint8_t* fastmem{};
    Host1xCallbacks callbacks;
    Syncpoints values{};
    std::map<uint32_t, std::shared_ptr<Channel>> channels;
    Host1xIovaTable table;
    VideoSurfaces frames;
    std::atomic<uint64_t> delivered{}, faults{};
    uint32_t next_id = 1;
    unsigned joining{};
    bool online{};
    ~Device() { pthread_cond_destroy(&progress); }
};

Host1xEngine::Host1xEngine() : device_(std::make_unique<Device>()) {}
Host1xEngine::~Host1xEngine() { Shutdown(); }

void Host1xEngine::Init(uint8_t* fastmem, const Host1xCallbacks& callbacks) {
    Shutdown();
    Device& d = *device_;
    VideoLock lk(d.mutex);
    d.callbacks = callbacks;
    d.fastmem = fastmem;
    d.delivered = 0;
    d.faults = 0;
    d.values.fill(0);
    d.online = true;
}

void Host1xEngine::Shutdown() {
    Device& d = *device_;
    decltype(d.channels) drained;
    {
        VideoLock lk(d.mutex);
        d.online = false;
        drained.swap(d.channels);
        for (auto& entry : drained) entry.second->stop = true;
        pthread_cond_broadcast(&d.progress);
        while (d.joining) pthread_cond_wait(&d.progress, &d.mutex.value);
    }
    for (auto& entry : drained) {
        if (entry.second->running) pthread_join(entry.second->thread, nullptr);
    }
    d.frames.Clear();
    d.table.Reset();
    d.callbacks = {};
    d.fastmem = nullptr;
}

uint32_t Host1xEngine::OpenChannel(Host1xChannelKind kind, uint32_t syncpoint) {
    Device& d = *device_;
    VideoLock lk(d.mutex);
    if (!d.online || d.channels.size() >= 32 || syncpoint >= d.values.size()) return 0;
    while (d.next_id == 0 || d.channels.contains(d.next_id)) ++d.next_id;
    const auto id = d.next_id++;
    d.channels.emplace(id, std::make_shared<Device::Channel>(d, kind, id, syncpoint));
    return id;
}

void Host1xEngine::CloseChannel(uint32_t id) {
    Device& d = *device_;
    std::shared_ptr<Device::Channel> hold;
    {
        VideoLock lk(d.mutex);
        auto it = d.channels.find(id);
        if (it == d.channels.end()) return;
        hold = std::move(it->second);
        d.channels.erase(it);
        ++d.joining;
        hold->stop = true;
        pthread_cond_broadcast(&d.progress);
    }
    if (hold->running) pthread_join(hold->thread, nullptr);
    d.frames.Release(id);
    VideoLock lk(d.mutex);
    --d.joining;
    pthread_cond_broadcast(&d.progress);
}

bool Host1xEngine::Submit(uint32_t id, const uint32_t* stream, size_t count) {
    if (!stream || !count || count > 262144u) return false;
    Device& d = *device_;
    Device::Batch job;
    job.words.resize(count);
    std::memcpy(job.words.data(), stream, count * sizeof(uint32_t));
    job.epoch = d.table.Epoch();
    VideoLock lk(d.mutex);
    auto it = d.channels.find(id);
    if (it == d.channels.end() || !d.online) return false;
    Device::Channel& ch = *it->second;
    if (ch.todo.size() >= 4096 || ch.queued + count > (1u << 22)) {
        ++d.faults;
        return false;
    }
    if (!ch.running) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 1024u * 1024u);
        const int rc = pthread_create(&ch.thread, &attr, Device::Channel::Run, &ch);
        pthread_attr_destroy(&attr);
        if (rc) { ++d.faults; return false; }
        ch.running = true;
    }
    job.ticket = ++ch.emitted;
    ch.queued += count;
    ch.todo.emplace_back(std::move(job));
    pthread_cond_broadcast(&d.progress);
    return true;
}

void Host1xEngine::FlushChannel(uint32_t id) {
    Device& d = *device_;
    VideoLock lk(d.mutex);
    const auto it = d.channels.find(id);
    if (it == d.channels.end()) return;
    auto hold = it->second;
    const auto through = hold->emitted;
    while (d.online && !hold->stop && hold->retired < through)
        pthread_cond_wait(&d.progress, &d.mutex.value);
}

bool Host1xEngine::CaptureIdle(Syncpoints* out) const {
    Device& d = *device_;
    VideoLock lk(d.mutex);
    if (d.joining || d.table.MappedCount()) return false;
    // Even a retired command may leave parser registers or codec references.
    // Only unused channels can be recreated by reopening their guest handles.
    for (const auto& [_, ch] : d.channels)
        if (ch->emitted) return false;
    if (out) *out = d.values;
    return true;
}

bool Host1xEngine::RestoreIdle(const Syncpoints& values) {
    Device& d = *device_;
    VideoLock lk(d.mutex);
    if (!d.channels.empty() || d.joining || d.table.MappedCount()) return false;
    d.values = values;
    return true;
}

uint32_t Host1xEngine::MapBuffer(uint32_t handle, uint64_t addr, uint64_t size) {
    return device_->table.MapBuffer(handle, addr, size);
}
void Host1xEngine::UnmapBuffer(uint32_t handle) { device_->table.UnmapBuffer(handle); }
void Host1xEngine::FreeNvMapHandle(uint32_t handle) { device_->table.FreeNvMapHandle(handle); }
uint64_t Host1xEngine::VicFramesWritten() const { return device_->delivered.load(std::memory_order_acquire); }
uint64_t Host1xEngine::FailedCommands() const { return device_->faults.load(std::memory_order_relaxed); }
VideoSurfaces& Host1xEngine::FrameQueue() { return device_->frames; }

} // namespace mariachii::video
