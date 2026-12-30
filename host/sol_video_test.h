// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Included in the live-state harness. Generate a short silent inter-frame
// stream in memory. No prerecorded media is needed or distributed.
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
}

#include <algorithm>

namespace {
constexpr unsigned kMovieW = 96, kMovieH = 64, kCut = 7, kFrames = 36;
constexpr unsigned kReorderedFrames = 22;
constexpr uint64_t kMovieTarget = 0x80020000ull;
constexpr size_t kPictureBytes = 256 * kMovieH * 3 / 2;
using Movie = std::vector<std::vector<uint8_t>>;

int MakeMovie(Movie& movie, const char* encoder, std::vector<unsigned>* order = nullptr) {
    const AVCodec* codec = avcodec_find_encoder_by_name(encoder);
    if (!codec) return 77;
    AVCodecContext* enc = avcodec_alloc_context3(codec);
    CHECK(enc);
    enc->width = kMovieW;
    enc->height = kMovieH;
    enc->pix_fmt = AV_PIX_FMT_YUV420P;
    enc->time_base = {1, 60};
    enc->gop_size = 96;
    enc->max_b_frames = order ? 2 : 0;
    enc->thread_count = 1;
    if (codec->id == AV_CODEC_ID_H264) {
        CHECK(av_opt_set(enc->priv_data, "preset", "veryfast", 0) >= 0);
        if (!order) CHECK(av_opt_set(enc->priv_data, "tune", "zerolatency", 0) >= 0);
        const auto params = order ? "scenecut=0:repeat-headers=1:bframes=2:b-adapt=0:b-pyramid=none"
                                  : "scenecut=0:repeat-headers=1";
        CHECK(av_opt_set(enc->priv_data, "x264-params", params, 0) >= 0);
    } else {
        CHECK(av_opt_set(enc->priv_data, "lag-in-frames", "0", 0) >= 0);
    }
    CHECK(avcodec_open2(enc, codec, nullptr) >= 0);
    AVFrame* frame = av_frame_alloc();
    AVPacket* packet = av_packet_alloc();
    CHECK(frame && packet);
    frame->format = enc->pix_fmt;
    frame->width = kMovieW;
    frame->height = kMovieH;
    CHECK(av_frame_get_buffer(frame, 32) == 0);
    const auto frames = order ? kReorderedFrames : kFrames;
    auto drain = [&]() -> int {
        for (;;) {
            const int result = avcodec_receive_packet(enc, packet);
            if (result == AVERROR(EAGAIN) || result == AVERROR_EOF) return 0;
            CHECK(result == 0 && packet->size > 0);
            CHECK(bool(packet->flags & AV_PKT_FLAG_KEY) == movie.empty());
            CHECK(packet->pts >= 0 && packet->pts < frames);
            if (order) order->push_back(unsigned(packet->pts));
            else CHECK(unsigned(packet->pts) == movie.size());
            movie.emplace_back(packet->data, packet->data + packet->size);
            av_packet_unref(packet);
        }
    };
    for (unsigned i = 0; i < frames; ++i) {
        CHECK(!av_frame_make_writable(frame));
        for (unsigned p = 0; p < 3; ++p) {
            for (unsigned y = 0; y < kMovieH / (p ? 2 : 1); ++y) {
                auto* row = frame->data[p] + y * frame->linesize[p];
                for (unsigned x = 0; x < kMovieW / (p ? 2 : 1); ++x)
                    row[x] = uint8_t(16 + ((x * 3 + i * 9) ^ (y * 5 + 31 * p)) % 218);
            }
        }
        frame->pts = i;
        CHECK(!avcodec_send_frame(enc, frame) && !drain());
    }
    CHECK(!avcodec_send_frame(enc, nullptr) && !drain() && movie.size() == frames);
    if (order) CHECK(!std::is_sorted(order->begin(), order->end()));
    av_frame_free(&frame);
    av_packet_free(&packet);
    avcodec_free_context(&enc);
    return 0;
}

enum class MoviePath { Continuous, Save, Restore, BufferedSave, BufferedRestore, HeldSave, HeldRestore, Boundaries };
enum class ReleaseMode { None, Active, Stopped };

int RunMovie(const std::string& root, const Movie& movie, MoviePath path, const char* mime,
             const std::vector<unsigned>* order, ReleaseMode release) {
    using Harness = kernel::DisplayHandoffTest;
    auto mem = std::make_unique<memory::GuestMemory>();
    auto jit = std::make_unique<cpu::A64Jit>();
    auto kern = std::make_unique<kernel::Microkernel>();
    auto stage = std::make_unique<gpu::Stage1FrontEnd>();
    cpu::CpuState main{};
    gpu::DeviceBumpBuffer ubo;
    fs::create_directories(root + "/save");
    CHECK(SetupInstance(*mem, *jit, *kern, *stage, ubo, main, root, 11));
    LiveStateSession live;
    CHECK(live.Init(*mem, *kern, main, nullptr, stage.get(), root, 1, 11, 11));
    const std::string slot = root + "/scene.sol";
    auto& ipc = kern->Ipc();
    const bool fenced = release != ReleaseMode::None;
    const bool stopped = release == ReleaseMode::Stopped;
    const bool restored = path == MoviePath::Restore || path == MoviePath::BufferedRestore ||
                          path == MoviePath::HeldRestore || path == MoviePath::Boundaries;
    const bool held = path == MoviePath::HeldSave || path == MoviePath::HeldRestore;
    const bool buffered = held || order || path == MoviePath::BufferedSave || path == MoviePath::BufferedRestore;
    constexpr auto decoded_limit = video::Nx2VideoEngine::kMaxDecodedAhead;
    constexpr auto queue_limit = video::Nx2VideoEngine::kMaxQueuedInputs;
    static_assert(kCut + decoded_limit + queue_limit < kFrames && kReorderedFrames <= queue_limit);
    const unsigned ahead = held ? decoded_limit + queue_limit : buffered && !order ? 5 : 0;
    std::string error;
    if (restored) {
        CHECK(kern->FreezeQuiescentAtBoot(main));
        if (!live.RestoreFromFile(slot, &error)) std::fprintf(stderr, "Restore failed: %s\n", error.c_str());
        CHECK(error.empty() && live.RestoredGameMs() == 456);
    }
    auto& engine = Harness::PictureStream(ipc, restored, kMovieTarget, kMovieW, kMovieH, mime);
    auto* pixels = mem->FastmemBase() + kMovieTarget;
    const auto output = [&](unsigned i) {
        const auto name = root + "/picture-" + std::to_string(i);
        if (path == MoviePath::Continuous && !fenced) {
            std::ofstream file(name, std::ios::binary);
            file.write(reinterpret_cast<const char*>(pixels), kPictureBytes);
            file.close();
            return file.good();
        }
        std::vector<uint8_t> reference(kPictureBytes);
        std::ifstream file(name, std::ios::binary);
        file.read(reinterpret_cast<char*>(reference.data()), kPictureBytes);
        return file.good() && !std::memcmp(pixels, reference.data(), kPictureBytes);
    };
    auto decoded = [&](unsigned count) {
        for (int j = 0; j < 2000 && engine.DecodedFrames() < count; ++j) ::usleep(1000);
        return engine.DecodedFrames() == count && engine.TestOutputCount() == 0;
    };
    if (restored) {
        CHECK(engine.CompletedSyncpt() == 20 + kCut + unsigned(stopped) &&
              engine.DecodedFrames() == kCut + (buffered ? decoded_limit : 0));
        CHECK(output(kCut - 1) && !engine.TestOutputCount());
        if (held) CHECK(Harness::HeldPicture(engine, movie[kCut + ahead], 450000 + (kCut + ahead) * 16667));
    } else if (order) {
        // Feed decode order, then verify presentation order including the delayed tail.
        for (unsigned j = 0; j < movie.size(); ++j) {
            uint64_t next = 0;
            CHECK(engine.SubmitInput(movie[j].data(), movie[j].size(), 450000 + (*order)[j] * 16667, false, &next));
            CHECK(next == j + 1);
        }
        CHECK(decoded(decoded_limit));
    }
    std::vector<uint8_t> previous;
    if (path == MoviePath::Boundaries) {
        CHECK(Harness::PictureBoundaries(*kern, movie.front()));
    }
    for (unsigned i = restored ? kCut : 0; path != MoviePath::Boundaries && i < movie.size(); ++i) {
        if (i == kCut && fenced) {
            if (!restored) Harness::QueueRelease(ipc, stopped);
            Harness::CheckRelease(ipc, stopped, 20 + i);
            if (path != MoviePath::Save) {
                const unsigned frame = stopped ? 0 : i;
                const uint64_t pts = 450000 + frame * 16667;
                Harness::ConsumeRelease(ipc, stopped, 20 + i, movie[frame], pts, i + 1, pixels, kPictureBytes);
                video::VdecOutputInfo info{};
                CHECK(engine.GetOutputInfo(&info, i + 1) && info.image == 99 && !info.end &&
                      info.pts_us == pts && info.frame_interval_us == (stopped ? 0 : 16667) &&
                      info.width == kMovieW && info.height == kMovieH);
                CHECK(!engine.TestOutputCount() && engine.DecodedFrames() == i + 1 && output(frame));
                std::vector<std::pair<uint64_t, uint64_t>> invalidations;
                engine.DrainTextureInvalidations(invalidations);
                CHECK(invalidations.size() == 1 && invalidations[0].first == kMovieTarget &&
                      invalidations[0].second == kPictureBytes);
                break;
            }
        }
        if (i == kCut && !restored && path != MoviePath::Continuous) {
            for (unsigned j = i; j < i + ahead; ++j) {
                if (held && j == i + decoded_limit) CHECK(decoded(i + decoded_limit));
                uint64_t next = 0;
                CHECK(engine.SubmitInput(movie[j].data(), movie[j].size(), 450000 + j * 16667, false, &next));
                CHECK(next == j + 1);
            }
            if (buffered) CHECK(decoded(i + decoded_limit));
            if (held) {
                const auto& retry = movie[i + ahead];
                const auto pts = 450000 + (i + ahead) * 16667;
                CHECK(!engine.SubmitInput(retry.data(), retry.size(), pts, false, nullptr));
                CHECK(Harness::HeldPicture(engine, retry, pts));
            }
            CHECK(kern->FreezeQuiescentAtBoot(main));
            for (int j = 0; !ipc.TrySetPlayback(0); ++j) {
                CHECK(j < 500);
                ::usleep(1000);
            }
            if (buffered) ::usleep(300000);
            if (!live.SaveToFile(slot, {123, 456, {}}, &error)) std::fprintf(stderr, "Save failed: %s\n", error.c_str());
            CHECK(error.empty() && fs::exists(slot));
            std::fprintf(stderr, "Checkpoint %s after %u frames, %zu bytes\n", mime, i, size_t(fs::file_size(slot)));
            if (fenced) {
                auto contents = [&] {
                    std::ifstream input(slot, std::ios::binary);
                    return std::string(std::istreambuf_iterator<char>(input), {});
                };
                const auto good = contents();
                CHECK(!good.empty() && good.size() == fs::file_size(slot));
                LiveStateSession without_gpu;
                CHECK(without_gpu.Init(*mem, *kern, main, nullptr, nullptr, root, 1, 11, 11));
                CHECK(!without_gpu.SaveToFile(slot, {9, 10, {}}, &error) && !error.empty());
                CHECK(contents() == good);
                std::fprintf(stderr, "Video without GPU refused (%s), prior slot intact\n", error.c_str());
            }
            break;
        }
        const auto fence = engine.RegisterOrReleaseBuffer(99, i != 0, i + 1);
        const uint64_t pts = 450000 + i * 16667;
        uint64_t id = 0;
        CHECK(fence == 21 + i);
        if (order) {
            if (i + 4 == movie.size()) CHECK(engine.SubmitInput(nullptr, 0, pts, true, &id));
        } else if (!restored || i >= kCut + ahead) {
            CHECK(engine.SubmitInput(movie[i].data(), movie[i].size(), pts, false, &id));
            CHECK(id == i + 1);
        }
        Harness::PictureReady(ipc, fence);
        video::VdecOutputInfo info{};
        CHECK(engine.GetOutputInfo(&info, i + 1) && info.image == 99);
        CHECK(info.end == (order && i + 1 == movie.size()));
        CHECK(info.width == kMovieW && info.height == kMovieH && info.pts_us == pts);
        CHECK(info.frame_interval_us == (i || order ? 16667 : 0));
        if (order) {
            CHECK(engine.DecodedFrames() >= i + 1 && engine.DecodedFrames() <= movie.size());
        } else if (restored && i < kCut + ahead) {
            CHECK(engine.DecodedFrames() >= i + 1 && engine.DecodedFrames() <= kCut + ahead);
        } else CHECK(engine.DecodedFrames() == i + 1);
        std::vector<std::pair<uint64_t,uint64_t>> invalidations;
        engine.DrainTextureInvalidations(invalidations);
        CHECK(invalidations.size() == 1 && invalidations[0].first == kMovieTarget &&
              invalidations[0].second == kPictureBytes);
        CHECK(pixels[0] && (previous.empty() || std::memcmp(previous.data(), pixels, kPictureBytes)));
        previous.assign(pixels, pixels + kPictureBytes);
        CHECK(output(i));
    }
    kern->Shutdown();
    jit->Shutdown();
    mem->Shutdown();
    return 0;
}

int TestSolVideo(const std::string& root) {
    int count = 0;
    av_log_set_level(AV_LOG_ERROR);
    for (const auto& [codec, mime] : {std::pair{"libx264", "video/avc"}, std::pair{"libvpx-vp9", "video/vp9"}}) {
        Movie movie;
        const int built = MakeMovie(movie, codec);
        if (built == 77) {
            std::fprintf(stderr, "Unavailable host encoder %s\n", codec);
            continue;
        }
        CHECK(!built);
        auto run = [&](MoviePath path, const std::vector<unsigned>* order = nullptr,
                       ReleaseMode release = ReleaseMode::None) -> int {
            const auto child = ::fork();
            CHECK(child >= 0);
            if (!child) ::_exit(RunMovie(root + "/" + codec + (order ? "-reordered" : ""),
                                         movie, path, mime, order, release));
            int status = 0;
            CHECK(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
            return 0;
        };
        for (auto path : {MoviePath::Continuous, MoviePath::Save, MoviePath::Restore, MoviePath::Boundaries,
                          MoviePath::BufferedSave, MoviePath::BufferedRestore, MoviePath::HeldSave, MoviePath::HeldRestore})
            CHECK(run(path) == 0);
        std::fprintf(stderr, "%s %u uninterrupted and %u restored inter frames, 24 queued + held retry, NV12 + PTS + fences exact\n",
                     mime, kFrames, kFrames - kCut);
        for (auto release : {ReleaseMode::Stopped, ReleaseMode::Active})
            for (auto path : {MoviePath::Continuous, MoviePath::Save, MoviePath::Restore})
                CHECK(run(path, nullptr, release) == 0);
        if (!std::strcmp(codec, "libx264")) {
            std::vector<unsigned> order;
            movie.clear();
            CHECK(MakeMovie(movie, codec, &order) == 0);
            for (auto path : {MoviePath::Continuous, MoviePath::Save, MoviePath::Restore})
                CHECK(run(path, &order) == 0);
            std::fprintf(stderr, "%s %u reordered frames including delayed EOS, NV12 + PTS + fences exact\n",
                         mime, kReorderedFrames);
        }
        ++count;
    }
    return count ? 0 : 77;
}
} // namespace
