// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_hid.h"

#include "kernel/ipc_hle.h"
#include "gpu/debug_server.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "kernel/microkernel.h"
#include "memory/guest_memory.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace mariachii::kernel {

using namespace ipc_internal;
using platform::PadSample;

namespace {

static constexpr uint32_t PlayerLedPatternForNpadId(uint32_t nid) {
    switch (nid) {
        case 0u: return 0x1u; // {1,0,0,0}
        case 1u: return 0x3u; // {1,1,0,0}
        case 2u: return 0x7u; // {1,1,1,0}
        case 3u: return 0xFu; // {1,1,1,1}
        case 4u: return 0x9u; // {1,0,0,1}
        case 5u: return 0x5u; // {1,0,1,0}
        case 6u: return 0xDu; // {1,0,1,1}
        case 7u: return 0x6u; // {0,1,1,0}
        default: return 0x0u;
    }
}

static bool IsHidFeatureCommand(uint32_t cmd_id) noexcept {
    return (cmd_id >= 66 && cmd_id <= 72) || (cmd_id >= 79 && cmd_id <= 82) ||
           cmd_id == 87 || cmd_id == 88 || cmd_id == 89 ||
           (cmd_id >= 200 && cmd_id <= 206 && cmd_id != 203) ||
           cmd_id == 211 || cmd_id == 213 || cmd_id == 214 || cmd_id == 220 ||
           (cmd_id >= 3110 && cmd_id <= 3114) ||
           cmd_id == 3130 || (cmd_id >= 3131 && cmd_id <= 3143);
}

} // namespace

HidCommandDisposition ClassifyHidCommand(uint32_t cmd_id, bool is_domain,
                                         uint32_t object_kind,
                                         const char* handle_name) noexcept {
    const auto dom_kind = static_cast<IpcHle::DomainObjKind>(object_kind);
    const char* name = handle_name ? handle_name : "";
    if (!is_domain) {
        if (std::strcmp(name, "hid:vib") == 0) {
            return HidCommandDisposition::CompatFallback;
        }
        if (std::strcmp(name, "hid:applet") == 0) {
            return (cmd_id == 0u) ? HidCommandDisposition::Implemented
                                  : HidCommandDisposition::CompatFallback;
        }
    }
    const bool hid_root = is_domain
        ? (dom_kind == IpcHle::DomainObjKind::Root)
        : (std::strcmp(name, "hid:applet") != 0 && std::strcmp(name, "hid:vib") != 0);
    if (hid_root && IsHidFeatureCommand(cmd_id)) {
        return HidCommandDisposition::Implemented;
    }
    if (is_domain && dom_kind == IpcHle::DomainObjKind::HidAppletResource && cmd_id == 0u) {
        return HidCommandDisposition::Implemented;
    }
    if (!hid_root) {
        return HidCommandDisposition::Unclassified;
    }
    switch (cmd_id) {
        case 0u:
        case 21u:
        case 31u:
        case 100u:
        case 101u:
        case 102u:
        case 106u:
        case 108u:
        case 120u:
        case 121u:
        case 128u:
        case 129u:
        case 203u:
        case 405u:
        case 1000u:
        case 1001u:
            return HidCommandDisposition::Implemented;
        case 1u:
            return is_domain ? HidCommandDisposition::Unclassified
                             : HidCommandDisposition::Implemented;
        default:
            return HidCommandDisposition::Unclassified;
    }
}

void IpcHle::ShutdownHid() {
    pthread_mutex_lock(&hid_mtx_);
    if (kern_) {
        kern_->ReleaseTransferMemory(pad_features_.pointer.Handle());
        if (jcms_tmem_handle_ != 0u) {
            kern_->ReleaseTransferMemory(jcms_tmem_handle_);
            jcms_tmem_handle_ = 0u;
        }
    }
    pad_features_.Close();
    pads_.Shutdown();
    pthread_mutex_unlock(&hid_mtx_);
}

void IpcHle::InitDualSense() {
    pthread_mutex_lock(&hid_mtx_);
    pads_.Init();
    PadSample samples[platform::kMaxControllers];
    bool conn[platform::kMaxControllers];
    const uint32_t conn_mask = pads_.ReadAll(samples, conn);
    pad_features_.Track(pads_, platform::NowNs() / 1000000);
    uint32_t open_cnt = 0u;
    for (uint32_t i = 0u; i < platform::kMaxControllers; ++i) {
        const auto& sl = pads_.Slot(i);
        if (sl.handle >= 0) {
            ++open_cnt;
            platform::Log("hid: DualSense P%u opened (user=%d port=%d handle=%d connected=%u)",
                          i + 1u, sl.user_id, sl.port_type, sl.handle, conn[i] ? 1u : 0u);
        }
    }
    if (open_cnt > 0u) {
        platform::Log("hid: multi-controller ready (open=%u connected_mask=0x%x max=%u)",
                      open_cnt, conn_mask, platform::kMaxControllers);
    }
    pthread_mutex_unlock(&hid_mtx_);
}

bool IpcHle::CaptureKeyboardInput(const PadSample& sample, uint32_t player, uint64_t now) {
    if (!keyboard_.HasFocus()) return false;
    // The applet can gain focus while a menu step is executing.
    if (quick_capture_ || quick_request_.load(std::memory_order_relaxed)) return true;
    auto input = sample;
#ifndef MARIACHII_PUBLIC_BUILD
    // Remote pads send guest bits. Recover the same physical input the
    // active profile would use before applying the keyboard shortcuts.
    if (dbg_state_) {
        const auto& remote = dbg_state_->remote_pads[player];
        if (now < remote.until_ns.load(std::memory_order_acquire)) {
            const auto buttons = remote.btns.load(std::memory_order_relaxed);
            for (unsigned i = 0; i < button_map_.target.size(); ++i)
                if (buttons & (1ull << ui::PadMap::guest_bits[button_map_.target[i]]))
                    input.buttons |= ui::PadMap::masks[i];
            const int32_t lx = remote.lx.load(std::memory_order_relaxed);
            const int32_t ly = remote.ly.load(std::memory_order_relaxed);
            const int32_t rx = remote.rx.load(std::memory_order_relaxed);
            if (lx) input.left_x = lx < 0 ? 0 : 255;
            if (ly) input.left_y = ly < 0 ? 255 : 0;
            if (rx) input.right_x = rx < 0 ? 0 : 255;
        }
    }
#else
    (void)player;
#endif
    return keyboard_.Capture(input, now);
}

uint32_t IpcHle::PollDualSenseButtons(bool try_only) {
    if (try_only ? pthread_mutex_trylock(&hid_mtx_) : pthread_mutex_lock(&hid_mtx_)) return 0;
    pads_.Refresh(platform::NowNs());
    PadSample samples[platform::kMaxControllers];
    bool conn[platform::kMaxControllers];
    pads_.ReadAll(samples, conn);
    pad_features_.MaskHeldMenuInput(pads_, samples);
    unsigned player = 0;
    while (player + 1 < platform::kMaxControllers && !conn[player]) ++player;
    if (!conn[player]) player = 0;
    const bool typing = keyboard_.HasFocus() &&
                        CaptureKeyboardInput(samples[player], player, platform::NowNs());
    const uint64_t now = platform::NowNs();
    pad_features_.Track(pads_, now / 1000000);
    const uint32_t btns = FilterShortcuts(samples[player], now, typing);
    auto& pointer = pad_features_.pointer;
    if (pointer.Handle() && !hid_shmem_va_.load(std::memory_order_relaxed))
        pointer.Update(samples[player], pad_features_.settings.touch, GuestNowNs(), nullptr, false,
                       PointerMemory(pointer.Handle()), button_map_.GuestButtons(btns, samples[player].l2, samples[player].r2));
    pthread_mutex_unlock(&hid_mtx_);
    return btns;
}

void IpcHle::UpdateHidSharedMemory(uint64_t guest_va, bool try_only) {
    if (!fastmem_base_ || guest_va == 0) return;
    if (try_only ? pthread_mutex_trylock(&hid_mtx_) : pthread_mutex_lock(&hid_mtx_)) return;

    const uint64_t monotonic_now_ns = platform::NowNs();
    const bool handles_changed = pads_.Refresh(monotonic_now_ns);
    PadSample pad_samples[platform::kMaxControllers];
    bool pad_connected[platform::kMaxControllers];
    uint32_t pad_conn_changed = 0u;
    const uint32_t pad_conn_mask = pads_.ReadAll(pad_samples, pad_connected, &pad_conn_changed);
    if (handles_changed || pad_conn_changed != 0u) {
        for (uint32_t i = 0u; i < platform::kMaxControllers; ++i) {
            if ((pad_conn_changed & (1u << i)) != 0u) {
                const auto& sl = pads_.Slot(i);
                platform::Log("hid: DualSense P%u %s (user=%d port=%d handle=%d conn_mask=0x%x)",
                              i + 1u, pad_connected[i] ? "connected" : "disconnected",
                              sl.user_id, sl.port_type, sl.handle, pad_conn_mask);
            }
        }
    }

    pad_features_.Track(pads_, monotonic_now_ns / 1000000);
    pad_features_.MaskHeldMenuInput(pads_, pad_samples);
    const unsigned keyboard_player = pad_conn_mask ? static_cast<unsigned>(__builtin_ctz(pad_conn_mask)) : 0;
    const bool typing = keyboard_.HasFocus() &&
                        CaptureKeyboardInput(pad_samples[keyboard_player], keyboard_player, monotonic_now_ns);
    const auto filtered = FilterShortcuts(pad_samples[keyboard_player], monotonic_now_ns, typing);
    const bool menu_input = quick_capture_ || quick_request_.load(std::memory_order_relaxed);
    if (menu_input) std::fill_n(pad_samples, platform::kMaxControllers, platform::NeutralPadSample());
    const auto& pad = pad_samples[0];
    const uint32_t b = keyboard_player == 0 ? filtered : pad.buttons;
    uint64_t nx_btn = button_map_.GuestButtons(b, pad.l2, pad.r2);

    const int32_t dz_thresh = static_cast<int32_t>((stick_deadzone_pct_ * 32767u) / 100u);
    auto map_axis = [dz_thresh](uint8_t raw, bool invert) -> int32_t {
        int32_t v = invert ? (127 - static_cast<int32_t>(raw)) : (static_cast<int32_t>(raw) - 128);
        v *= 256;
        if (v > -dz_thresh && v < dz_thresh) v = 0;
        if (v > 32767) v = 32767;
        if (v < -32767) v = -32767;
        return v;
    };
    int32_t lx = map_axis(pad.left_x, false);
    int32_t ly = map_axis(pad.left_y, true);
    int32_t rx = map_axis(pad.right_x, false);
    int32_t ry = map_axis(pad.right_y, true);

    // Optional scripted input playback (/data/mariachii/script.txt):
    // Supports two formats (can coexist; live DualSense works untouched when absent):
    //   1. Present-indexed: <start_present> <end_present> <btn_hex> <lx> <ly> [rx] [ry]
    //   2. Time-indexed key sequence: KEYS <token>...
    //      Tokens: W:<ms>, <BTN>[+<BTN2>]:<ms>, LS:<fx>,<fy>:<ms>, RS:<fx>,<fy>:<ms>,
    //              STICK:<lx>,<ly>,<rx>,<ry>:<ms>
    struct ScriptCmd {
        uint64_t f_start;
        uint64_t f_end;
        uint64_t btn;
        int32_t lx;
        int32_t ly;
        int32_t rx;
        int32_t ry;
    };
    struct KeyStep {
        uint64_t end_ms;
        uint64_t btn;
        int32_t lx;
        int32_t ly;
        int32_t rx;
        int32_t ry;
    };
    static uint32_t s_hid_session_gen = 0;
    static bool s_script_loaded = false;
    static std::vector<ScriptCmd> s_script;
    static std::vector<KeyStep> s_key_steps;
    static uint64_t s_key_t0_ns = 0;
    static size_t s_last_key_step = SIZE_MAX;
    const uint32_t cur_hid_gen = g_ipc_session_gen.load(std::memory_order_acquire);
    const bool new_hid_session = (s_hid_session_gen != cur_hid_gen);
    if (new_hid_session) {
        s_hid_session_gen = cur_hid_gen;
        s_script_loaded = false;
        s_script.clear();
        s_key_steps.clear();
        s_key_t0_ns = 0;
        s_last_key_step = SIZE_MAX;
    }
    if (!s_script_loaded) {
        s_script_loaded = true;
        if (FILE* sf = std::fopen("/data/mariachii/script.txt", "r")) {
            auto parse_btn_name = [](const std::string& nm) -> uint64_t {
                if (nm == "A") return 1ull << 0;
                if (nm == "B") return 1ull << 1;
                if (nm == "X") return 1ull << 2;
                if (nm == "Y") return 1ull << 3;
                if (nm == "L3" || nm == "SL") return 1ull << 4;
                if (nm == "R3" || nm == "SR") return 1ull << 5;
                if (nm == "L") return 1ull << 6;
                if (nm == "R") return 1ull << 7;
                if (nm == "ZL") return 1ull << 8;
                if (nm == "ZR") return 1ull << 9;
                if (nm == "PLUS") return 1ull << 10;
                if (nm == "MINUS") return 1ull << 11;
                if (nm == "LEFT") return 1ull << 12;
                if (nm == "UP") return 1ull << 13;
                if (nm == "RIGHT") return 1ull << 14;
                if (nm == "DOWN") return 1ull << 15;
                return 0ull;
            };
            auto clamp_stick = [](float f) -> int32_t {
                int32_t v = static_cast<int32_t>(f * 32767.0f);
                if (v > 32767) v = 32767;
                if (v < -32767) v = -32767;
                return v;
            };
            uint64_t accum_ms = 0;
            char line[8192];
            while (std::fgets(line, sizeof(line), sf)) {
                if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
                if (std::strncmp(line, "KEYS ", 5) == 0 || std::strncmp(line, "KEYS\t", 5) == 0) {
                    const char* p = line + 5;
                    while (*p) {
                        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
                        if (!*p) break;
                        const char* s = p;
                        while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
                        std::string tok(s, static_cast<size_t>(p - s));
                        const size_t colon = tok.rfind(':');
                        if (colon == std::string::npos) continue;
                        const long dur = std::strtol(tok.c_str() + colon + 1, nullptr, 10);
                        if (dur <= 0) continue;
                        const std::string name = tok.substr(0, colon);
                        KeyStep ks{};
                        accum_ms += static_cast<uint64_t>(dur);
                        ks.end_ms = accum_ms;
                        if (name == "W") {
                            // pure wait
                        } else if (name.rfind("LS:", 0) == 0) {
                            float fx = 0.0f, fy = 0.0f;
                            std::sscanf(name.c_str() + 3, "%f,%f", &fx, &fy);
                            ks.lx = clamp_stick(fx);
                            ks.ly = clamp_stick(fy);
                        } else if (name.rfind("RS:", 0) == 0) {
                            float fx = 0.0f, fy = 0.0f;
                            std::sscanf(name.c_str() + 3, "%f,%f", &fx, &fy);
                            ks.rx = clamp_stick(fx);
                            ks.ry = clamp_stick(fy);
                        } else if (name.rfind("STICK:", 0) == 0) {
                            float flx = 0.0f, fly = 0.0f, frx = 0.0f, fry = 0.0f;
                            std::sscanf(name.c_str() + 6, "%f,%f,%f,%f", &flx, &fly, &frx, &fry);
                            ks.lx = clamp_stick(flx);
                            ks.ly = clamp_stick(fly);
                            ks.rx = clamp_stick(frx);
                            ks.ry = clamp_stick(fry);
                        } else {
                            size_t start = 0;
                            while (start < name.size()) {
                                const size_t plus = name.find('+', start);
                                const std::string part = (plus == std::string::npos)
                                                             ? name.substr(start)
                                                             : name.substr(start, plus - start);
                                ks.btn |= parse_btn_name(part);
                                if (plus == std::string::npos) break;
                                start = plus + 1;
                            }
                        }
                        s_key_steps.push_back(ks);
                    }
                    continue;
                }
                unsigned long long a = 0, b_end = 0, bm = 0;
                int slx = 0, sly = 0, srx = 0, sry = 0;
                if (std::sscanf(line, "%llu %llu %llx %d %d %d %d",
                                &a, &b_end, &bm, &slx, &sly, &srx, &sry) >= 3) {
                    s_script.push_back({a, b_end, bm, slx, sly, srx, sry});
                }
            }
            std::fclose(sf);
            platform::Log("hid: loaded %zu present-script cmds + %zu timed KEYS steps (total %.1f s) from /data/mariachii/script.txt",
                          s_script.size(), s_key_steps.size(), static_cast<double>(accum_ms) / 1000.0);
        }
    }
    static uint64_t s_last_logged_btn = 0;
    for (const auto& sc : s_script) {
        if (present_count_ >= sc.f_start && present_count_ <= sc.f_end) {
            nx_btn |= sc.btn;
            if (sc.lx != 0) lx = sc.lx;
            if (sc.ly != 0) ly = sc.ly;
            if (sc.rx != 0) rx = sc.rx;
            if (sc.ry != 0) ry = sc.ry;
        }
    }
    if (!s_key_steps.empty()) {
        const uint64_t now_k = platform::NowNs();
        if (s_key_t0_ns == 0) s_key_t0_ns = now_k;
        const uint64_t elapsed_ms = (now_k - s_key_t0_ns) / 1'000'000ull;
        size_t active_idx = SIZE_MAX;
        for (size_t i = 0; i < s_key_steps.size(); ++i) {
            if (elapsed_ms < s_key_steps[i].end_ms) {
                active_idx = i;
                break;
            }
        }
        if (active_idx != SIZE_MAX) {
            const auto& ks = s_key_steps[active_idx];
            nx_btn |= ks.btn;
            if (ks.lx != 0) lx = ks.lx;
            if (ks.ly != 0) ly = ks.ly;
            if (ks.rx != 0) rx = ks.rx;
            if (ks.ry != 0) ry = ks.ry;
            if (active_idx != s_last_key_step) {
                s_last_key_step = active_idx;
                if (ks.btn != 0 || ks.lx != 0 || ks.ly != 0 || ks.rx != 0 || ks.ry != 0) {
                    platform::Log("hid: KEYS[%zu] t=%.1fs present=%llu btn=0x%llx ls=(%d,%d) rs=(%d,%d)",
                                  active_idx, static_cast<double>(elapsed_ms) / 1000.0,
                                  static_cast<unsigned long long>(present_count_),
                                  static_cast<unsigned long long>(ks.btn), ks.lx, ks.ly, ks.rx, ks.ry);
                }
            }
        }
    }
    uint64_t p_nx_btn[platform::kMaxControllers]{};
    int32_t p_lx[platform::kMaxControllers]{};
    int32_t p_ly[platform::kMaxControllers]{};
    int32_t p_rx[platform::kMaxControllers]{};
    int32_t p_ry[platform::kMaxControllers]{};
    bool p_remote_active[platform::kMaxControllers]{};

    p_nx_btn[0] = nx_btn;
    p_lx[0] = lx;
    p_ly[0] = ly;
    p_rx[0] = rx;
    p_ry[0] = ry;
    for (uint32_t i = 1u; i < platform::kMaxControllers; ++i) {
        if (pad_connected[i]) {
            const auto& sp = pad_samples[i];
            p_nx_btn[i] = button_map_.GuestButtons(i == keyboard_player ? filtered : sp.buttons, sp.l2, sp.r2);
            p_lx[i] = map_axis(sp.left_x, false);
            p_ly[i] = map_axis(sp.left_y, true);
            p_rx[i] = map_axis(sp.right_x, false);
            p_ry[i] = map_axis(sp.right_y, true);
        }
    }
    if (dbg_state_ != nullptr) {
        constexpr uint64_t kRemotePadMinPresents = 2ull;
        constexpr uint64_t kRemotePadMaxHoldNs = 2'500'000'000ull;
        const uint64_t cur_present = present_count_.load(std::memory_order_relaxed);
        for (uint32_t i = 0u; i < platform::kMaxControllers; ++i) {
            auto& rp = dbg_state_->remote_pads[i];
            auto& latch = remote_pad_latches_[i];
            const uint64_t until_ns = rp.until_ns.load(std::memory_order_acquire);
            if (until_ns == 0ull) {
                latch.active = false;
                latch.last_until_ns = 0ull;
            } else if (until_ns != latch.last_until_ns) {
                latch.last_until_ns = until_ns;
                latch.until_ns = until_ns;
                latch.start_present = cur_present;
                latch.max_until_ns = monotonic_now_ns + kRemotePadMaxHoldNs;
                latch.btns = rp.btns.load(std::memory_order_relaxed);
                latch.lx = rp.lx.load(std::memory_order_relaxed);
                latch.ly = rp.ly.load(std::memory_order_relaxed);
                latch.rx = rp.rx.load(std::memory_order_relaxed);
                latch.ry = rp.ry.load(std::memory_order_relaxed);
                latch.active = true;
            }
            if (latch.active) {
                const bool time_ok = (monotonic_now_ns < latch.until_ns);
                const bool presents_ok = ((cur_present - latch.start_present) < kRemotePadMinPresents);
                const bool safety_ok = (monotonic_now_ns < latch.max_until_ns);
                if (safety_ok && (time_ok || presents_ok)) {
                    p_remote_active[i] = true;
                    p_nx_btn[i] |= latch.btns;
                    if (latch.lx != 0) p_lx[i] = latch.lx;
                    if (latch.ly != 0) p_ly[i] = latch.ly;
                    if (latch.rx != 0) p_rx[i] = latch.rx;
                    if (latch.ry != 0) p_ry[i] = latch.ry;
                } else {
                    uint64_t expected_until = latch.last_until_ns;
                    (void)rp.until_ns.compare_exchange_strong(expected_until, 0ull, std::memory_order_acq_rel);
                    latch.active = false;
                }
            }
        }
    }
    if (menu_input) {
        // Step temporarily runs the guest while the menu still owns input.
        for (unsigned i = 0; i < platform::kMaxControllers; ++i) {
            p_nx_btn[i] = 0;
            p_lx[i] = p_ly[i] = p_rx[i] = p_ry[i] = 0;
        }
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
        if (quick_capture_ && !typing) {
            p_nx_btn[0] = step_input_.Mask();
            p_lx[0] = ui::sol::StepInput::Axis(step_input_.dir[1], false);
            p_ly[0] = ui::sol::StepInput::Axis(step_input_.dir[1], true);
            p_rx[0] = ui::sol::StepInput::Axis(step_input_.dir[2], false);
            p_ry[0] = ui::sol::StepInput::Axis(step_input_.dir[2], true);
        }
#endif
    } else if (typing) {
        p_nx_btn[keyboard_player] = 0;
        p_lx[keyboard_player] = p_ly[keyboard_player] = p_rx[keyboard_player] = p_ry[keyboard_player] = 0;
    }
    nx_btn = p_nx_btn[0];
    lx = p_lx[0];
    ly = p_ly[0];
    rx = p_rx[0];
    ry = p_ry[0];
    if (!s_script.empty() && nx_btn != s_last_logged_btn) {
        s_last_logged_btn = nx_btn;
        if (nx_btn != 0) {
            platform::Log("hid: script inject present=%llu btn=0x%llx lx=%d ly=%d rx=%d ry=%d",
                          static_cast<unsigned long long>(present_count_),
                          static_cast<unsigned long long>(nx_btn), lx, ly, rx, ry);
        }
    }

#ifndef MARIACHII_PUBLIC_BUILD
    // Optional DualSense input recorder (/data/mariachii/record_inputs.flag -> /data/mariachii/recorded_script.txt)
    // Writes exact script.txt spans (<start_present> <end_present> <btn_hex> <lx> <ly>) on every state change.
    static bool s_rec_checked = false;
    static FILE* s_rec_fp = nullptr;
    static uint64_t s_rec_start = 0;
    static uint64_t s_rec_btn = 0;
    static int32_t s_rec_lx = 0;
    static int32_t s_rec_ly = 0;
    static uint64_t s_rec_last_present = 0;
    if (new_hid_session) {
        if (s_rec_fp != nullptr) {
            std::fclose(s_rec_fp);
            s_rec_fp = nullptr;
        }
        s_rec_checked = false;
        s_rec_start = 0;
        s_rec_btn = 0;
        s_rec_lx = 0;
        s_rec_ly = 0;
        s_rec_last_present = 0;
    }
    if (!s_rec_checked) {
        s_rec_checked = true;
        if (FILE* rf = std::fopen("/data/mariachii/record_inputs.flag", "r")) {
            std::fclose(rf);
            s_rec_fp = std::fopen("/data/mariachii/recorded_script.txt", "w");
            if (s_rec_fp != nullptr) {
                std::fprintf(s_rec_fp, "# Recorded DualSense inputs: <start_present> <end_present> <btn_hex> <lx> <ly>\n");
                std::fflush(s_rec_fp);
                platform::Log("hid: recording DualSense inputs to /data/mariachii/recorded_script.txt");
            }
        }
    }
    if (s_rec_fp != nullptr && present_count_ != s_rec_last_present) {
        const uint64_t cur_p = present_count_;
        const int32_t dlx = lx - s_rec_lx;
        const int32_t dly = ly - s_rec_ly;
        const bool stick_changed = (dlx > 1024 || dlx < -1024 || dly > 1024 || dly < -1024 ||
                                    (lx == 0 && s_rec_lx != 0) || (ly == 0 && s_rec_ly != 0));
        if (nx_btn != s_rec_btn || stick_changed) {
            if (s_rec_btn != 0 || s_rec_lx != 0 || s_rec_ly != 0) {
                const uint64_t end_p = (cur_p > s_rec_start) ? (cur_p - 1u) : s_rec_start;
                std::fprintf(s_rec_fp, "%llu %llu %llx %d %d\n",
                             static_cast<unsigned long long>(s_rec_start),
                             static_cast<unsigned long long>(end_p),
                             static_cast<unsigned long long>(s_rec_btn),
                             s_rec_lx, s_rec_ly);
                std::fflush(s_rec_fp);
            }
            s_rec_start = cur_p;
            s_rec_btn = nx_btn;
            s_rec_lx = lx;
            s_rec_ly = ly;
        }
        s_rec_last_present = cur_p;
    }
#endif

    const int64_t now_ns = static_cast<int64_t>(GuestNowNs());

    struct NpadStyleCfg {
        uint32_t style = 0u;
        uint32_t dev_type = 0u;
        uint8_t footer = 0u;
        uint32_t attrs = 0u;
        size_t lifo_off = 0x28u;
    };
    NpadStyleCfg docked_cfg{};
    if ((hid_supported_styles_ & 0x1u) != 0u) {
        docked_cfg = {1u, 0x1u, 12u, 0x3u, 0x28u};       // FullKey (Pro Controller)
    } else if ((hid_supported_styles_ & 0x4u) != 0u) {
        docked_cfg = {4u, 0x30u, 5u, 0x15u, 0x6C8u};     // JoyDual
    } else if ((hid_supported_styles_ & 0x8u) != 0u) {
        docked_cfg = {8u, 0x10u, 6u, 0x5u, 0xA18u};      // JoyLeft (single)
    } else if ((hid_supported_styles_ & 0x10u) != 0u) {
        docked_cfg = {16u, 0x20u, 7u, 0x9u, 0xD68u};     // JoyRight (single)
    }
    const bool p1_allowed = (hid_supported_npad_ids_ & 0x1u) != 0u;
    const bool hh_allowed = (hid_supported_npad_ids_ & (1u << 8)) != 0u;
    const bool use_handheld = hh_allowed && (hid_supported_styles_ & 0x2u) != 0u &&
                              (!p1_allowed || docked_cfg.style == 0u);

    NpadStyleCfg slot_cfg[10]{};
    int32_t slot_src[10];
    for (int32_t& s : slot_src) s = -1;

    uint32_t connected_mask = 0u;
    if (use_handheld) {
        slot_cfg[8] = {2u, 0xCu, 4u, 0x3Fu, 0x378u}; // Handheld
        slot_src[8] = 0;
        connected_mask |= (1u << 8);
    } else {
        const bool both_lr = (docked_cfg.style == 8u) && ((hid_supported_styles_ & 0x10u) != 0u);
        const NpadStyleCfg joy_left_cfg{8u, 0x10u, 6u, 0x5u, 0xA18u};
        const NpadStyleCfg joy_right_cfg{16u, 0x20u, 7u, 0x9u, 0xD68u};
        const NpadStyleCfg eff = (docked_cfg.style != 0u) ? docked_cfg : NpadStyleCfg{1u, 0x1u, 12u, 0x3u, 0x28u};
        uint32_t assigned = 0u;
        for (uint32_t p = 0u; p < platform::kMaxControllers; ++p) {
            if ((hid_supported_npad_ids_ & (1u << p)) == 0u) continue;
            // Keep Player 1 always active for headless/scripted/single-player compatibility;
            // Players 2..8 activate dynamically whenever physically connected or remotely driven.
            const bool active = (p == 0u) || pad_connected[p] || p_remote_active[p];
            if (!active) continue;
            // When a title requests single Joy-Con L+R without FullKey/JoyDual, assign
            // alternating Left and Right Joy-Con styles across connected controllers.
            slot_cfg[p] = both_lr ? ((assigned & 1u) == 0u ? joy_left_cfg : joy_right_cfg) : eff;
            slot_src[p] = static_cast<int32_t>(p);
            connected_mask |= (1u << p);
            ++assigned;
        }
    }
    hid_connected_player_mask_ = connected_mask;

    if (dbg_state_ != nullptr && pthread_mutex_trylock(&dbg_state_->mtx) == 0) {
        dbg_state_->live_pad_supported_ids = hid_supported_npad_ids_;
        dbg_state_->live_pad_supported_styles = hid_supported_styles_;
        for (uint32_t p = 0u; p < platform::kMaxControllers; ++p) {
            auto& dst = dbg_state_->live_pads[p];
            const auto& sl = pads_.Slot(p);
            dst.user_id = sl.user_id;
            dst.handle = sl.handle;
            dst.port_type = sl.port_type;
            dst.connected = pad_connected[p] || p_remote_active[p];
            dst.npad_style = (p == 0u && use_handheld) ? slot_cfg[8].style : slot_cfg[p].style;
            dst.raw_buttons = pad_samples[p].buttons;
            dst.nx_buttons = p_nx_btn[p];
            dst.lx = p_lx[p];
            dst.ly = p_ly[p];
            dst.rx = p_rx[p];
            dst.ry = p_ry[p];
        }
        pthread_mutex_unlock(&dbg_state_->mtx);
    }

    auto write_lifo = [&](uint8_t* lifo, int64_t sn, uint64_t btn,
                          int32_t slx, int32_t sly, int32_t srx, int32_t sry, uint32_t attrs) {
        const int64_t total_cnt = 17;
        const int64_t tail = sn % total_cnt;
        const int64_t count = sn < (total_cnt - 1) ? sn : (total_cnt - 1);
        uint8_t* entry = lifo + 0x20 + static_cast<size_t>(tail) * 0x30;
        const uint64_t in_prog = (static_cast<uint64_t>(sn) << 1) | 1ull;
        const uint64_t atomic_sn = static_cast<uint64_t>(sn) << 1;
        const uint32_t pad0 = 0u;
        // Horizon RingLifo seqlock: mark odd (in-progress) before updating slot, then publish even.
        __atomic_store_n(reinterpret_cast<uint64_t*>(entry + 0x00), in_prog, __ATOMIC_RELAXED);
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(entry + 0x08, &sn, 8);
        std::memcpy(entry + 0x10, &btn, 8);
        std::memcpy(entry + 0x18, &slx, 4);
        std::memcpy(entry + 0x1C, &sly, 4);
        std::memcpy(entry + 0x20, &srx, 4);
        std::memcpy(entry + 0x24, &sry, 4);
        std::memcpy(entry + 0x28, &attrs, 4);
        std::memcpy(entry + 0x2C, &pad0, 4);
        __atomic_store_n(reinterpret_cast<uint64_t*>(entry + 0x00), atomic_sn, __ATOMIC_RELEASE);
        std::memcpy(lifo + 0x00, &now_ns, 8);
        std::memcpy(lifo + 0x08, &total_cnt, 8);
        __atomic_store_n(reinterpret_cast<int64_t*>(lifo + 0x10), tail, __ATOMIC_RELEASE);
        __atomic_store_n(reinterpret_cast<int64_t*>(lifo + 0x18), count, __ATOMIC_RELEASE);
    };
    auto write_empty_btn_lifo = [&](uint8_t* lifo) {
        const int64_t total_cnt = 17;
        const int64_t tail = 0;
        const int64_t count = 1;
        std::memset(lifo + 0x20, 0, 0x30);
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(lifo + 0x00, &now_ns, 8);
        std::memcpy(lifo + 0x08, &total_cnt, 8);
        std::memcpy(lifo + 0x10, &tail, 8);
        std::memcpy(lifo + 0x18, &count, 8);
    };
    pad::MotionState motion_sample{};
    auto write_sixaxis_lifo = [&](uint8_t* lifo, int64_t sn, bool connected) {
        const int64_t total_cnt = 17;
        if (!connected) {
            const int64_t tail = 0;
            const int64_t count = 1;
            std::memset(lifo + 0x20, 0, 0x68);
            std::atomic_thread_fence(std::memory_order_release);
            std::memcpy(lifo + 0x00, &now_ns, 8);
            std::memcpy(lifo + 0x08, &total_cnt, 8);
            std::memcpy(lifo + 0x10, &tail, 8);
            std::memcpy(lifo + 0x18, &count, 8);
            return;
        }
        const int64_t tail = sn % total_cnt;
        const int64_t count = sn < (total_cnt - 1) ? sn : (total_cnt - 1);
        uint8_t* entry = lifo + 0x20 + static_cast<size_t>(tail) * 0x68;
        const uint64_t in_prog = (static_cast<uint64_t>(sn) << 1) | 1ull;
        const uint64_t atomic_sn = static_cast<uint64_t>(sn) << 1;
        __atomic_store_n(reinterpret_cast<uint64_t*>(entry + 0x00), in_prog, __ATOMIC_RELAXED);
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(entry + 8, &motion_sample, sizeof(motion_sample));
        __atomic_store_n(reinterpret_cast<uint64_t*>(entry + 0x00), atomic_sn, __ATOMIC_RELEASE);
        std::memcpy(lifo + 0x00, &now_ns, 8);
        std::memcpy(lifo + 0x08, &total_cnt, 8);
        __atomic_store_n(reinterpret_cast<int64_t*>(lifo + 0x10), tail, __ATOMIC_RELEASE);
        __atomic_store_n(reinterpret_cast<int64_t*>(lifo + 0x18), count, __ATOMIC_RELEASE);
    };

    static constexpr size_t kBtnLifos[6] = {0x28u, 0x378u, 0x6C8u, 0xA18u, 0xD68u, 0x10B8u};
    static constexpr size_t kSixAxisLifos[6] = {0x1758u, 0x1E60u, 0x2568u, 0x2C70u, 0x3378u, 0x3A80u};
    static constexpr uint32_t kPlayerBodyCols[10] = {
        0xFF2D2D2Du, 0xFF3C28E6u, 0xFFE66E1Eu, 0xFF32B428u,
        0xFF1EC8E6u, 0xFFD23CB4u, 0xFF288CF0u, 0xFFB4B43Cu,
        0xFF2D2D2Du, 0xFF2D2D2Du
    };
    const uint32_t no_ctrl = 2u; // ColorAttribute::NoController
    const uint32_t ok_ctrl = 0u; // ColorAttribute::Ok
    const uint32_t btn_col = 0xFFE6E6E6u;

    uint64_t primary_va = guest_va;
    if (hid_mapping_count_ > 0u) {
        primary_va = hid_mappings_[0].va;
    }
    uint32_t changed_style_mask = 0u;
    for (size_t idx = 0u; idx < 10u; ++idx) {
        uint8_t* e = fastmem_base_ + primary_va + 0x9A00 + idx * 0x5000;
        const uint32_t st = slot_cfg[idx].style;
        if (st != hid_slot_active_style_[idx]) {
            hid_slot_active_style_[idx] = st;
            std::memset(hid_sixaxis_newly_assigned_[idx], 0, 6);
            if (st == 1u) hid_sixaxis_newly_assigned_[idx][0] = 1u;
            else if (st == 2u) hid_sixaxis_newly_assigned_[idx][1] = 1u;
            else if (st == 4u) { hid_sixaxis_newly_assigned_[idx][2] = 1u; hid_sixaxis_newly_assigned_[idx][3] = 1u; }
            else if (st == 8u) hid_sixaxis_newly_assigned_[idx][4] = 1u;
            else if (st == 16u) hid_sixaxis_newly_assigned_[idx][5] = 1u;
            changed_style_mask |= (1u << idx);
        }
        if (st == 0u || slot_src[idx] < 0) {
            const uint32_t zero32 = 0u;
            const int64_t zero64 = 0ll;
            std::memcpy(e + 0x00, &zero32, 4);
            std::memcpy(e + 0x04, &zero32, 4);
            std::memcpy(e + 0x08, &no_ctrl, 4);
            std::memcpy(e + 0x14, &no_ctrl, 4);
            for (size_t loff : kBtnLifos) write_empty_btn_lifo(e + loff);
            write_empty_btn_lifo(e + 0x1408u); // system_ext_lifo
            for (size_t soff : kSixAxisLifos) write_sixaxis_lifo(e + soff, 0, false);
            std::memcpy(e + 0x4188, &zero32, 4);
            std::memcpy(e + 0x4190, &zero64, 8);
            std::memcpy(e + 0x419C, &zero32, 4);
            std::memcpy(e + 0x41A0, &zero32, 4);
            std::memcpy(e + 0x41A4, &zero32, 4);
            e[0x41AC] = 0u;
            std::memset(e + 0x43F0, 0, 6);
            continue;
        }
        const uint32_t src_p = static_cast<uint32_t>(slot_src[idx]);
        const int64_t sn = hid_slot_sample_num_[idx]++;
        const uint32_t body_col = kPlayerBodyCols[idx];
        const uint32_t assign_mode = (st == 8u || st == 16u) ? 1u : 0u;
        std::memcpy(e + 0x00, &st, 4);
        std::memcpy(e + 0x04, &assign_mode, 4);
        if (st == 1u) {
            std::memcpy(e + 0x08, &ok_ctrl, 4);
            std::memcpy(e + 0x0C, &body_col, 4);
            std::memcpy(e + 0x10, &btn_col, 4);
            std::memcpy(e + 0x14, &no_ctrl, 4);
        } else {
            std::memcpy(e + 0x08, &ok_ctrl, 4);
            std::memcpy(e + 0x0C, &body_col, 4);
            std::memcpy(e + 0x10, &btn_col, 4);
            std::memcpy(e + 0x14, &ok_ctrl, 4);
            std::memcpy(e + 0x18, &body_col, 4);
            std::memcpy(e + 0x1C, &btn_col, 4);
            std::memcpy(e + 0x20, &body_col, 4);
            std::memcpy(e + 0x24, &btn_col, 4);
        }
        // For single JoyRight, mirror the DualSense left stick into the right stick
        // slot when the right stick is idle so player 2 can move with the primary stick.
        const int32_t out_rx = (st == 16u && p_rx[src_p] == 0 && p_ry[src_p] == 0) ? p_lx[src_p] : p_rx[src_p];
        const int32_t out_ry = (st == 16u && p_rx[src_p] == 0 && p_ry[src_p] == 0) ? p_ly[src_p] : p_ry[src_p];
        for (size_t loff : kBtnLifos) {
            if (loff == slot_cfg[idx].lifo_off) {
                write_lifo(e + loff, sn, p_nx_btn[src_p], p_lx[src_p], p_ly[src_p], out_rx, out_ry,
                           slot_cfg[idx].attrs);
            } else {
                write_empty_btn_lifo(e + loff);
            }
        }
        write_lifo(e + 0x1408u, sn, p_nx_btn[src_p], p_lx[src_p], p_ly[src_p], out_rx, out_ry,
                   slot_cfg[idx].attrs); // system_ext_lifo
        const auto& sample = pad_samples[src_p];
        motion_sample = pad_features_.motion[src_p].Update(sample, pad_features_.settings, monotonic_now_ns,
                                                            sn, (sample.buttons & 6) != 6);
        const auto stopped = pad_features_.disabled[src_p];
        write_sixaxis_lifo(e + 0x1758u, sn, st == 1u && !(stopped & 1));
        write_sixaxis_lifo(e + 0x1E60u, sn, st == 2u && !(stopped & 1));
        write_sixaxis_lifo(e + 0x2568u, sn, st == 4u && !(stopped & 1));
        write_sixaxis_lifo(e + 0x2C70u, sn, st == 4u && !(stopped & 2));
        write_sixaxis_lifo(e + 0x3378u, sn, st == 8u && !(stopped & 1));
        write_sixaxis_lifo(e + 0x3A80u, sn, st == 16u && !(stopped & 2));
        std::memcpy(e + 0x4188, &slot_cfg[idx].dev_type, 4);
        const int64_t sys_props = 0x6800ll; // is_vertical | use_plus | use_minus
        std::memcpy(e + 0x4190, &sys_props, 8);
        const uint32_t batt = 4u; // Full
        std::memcpy(e + 0x419C, &batt, 4);
        std::memcpy(e + 0x41A0, &batt, 4);
        std::memcpy(e + 0x41A4, &batt, 4);
        e[0x41AC] = slot_cfg[idx].footer;
        // Initialize gc_trigger_lifo header (+0x4228) so readers never observe total_cnt==0.
        {
            uint8_t* gcl = e + 0x4228;
            const int64_t total_cnt = 17, tail = 0, cnt = 0;
            std::memcpy(gcl + 0x00, &now_ns, 8);
            std::memcpy(gcl + 0x08, &total_cnt, 8);
            __atomic_store_n(reinterpret_cast<int64_t*>(gcl + 0x10), tail, __ATOMIC_RELEASE);
            __atomic_store_n(reinterpret_cast<int64_t*>(gcl + 0x18), cnt, __ATOMIC_RELEASE);
        }
        std::memcpy(e + 0x43F0, hid_sixaxis_newly_assigned_[idx], 6);
    }

    // Initialize empty valid LIFO headers (total_buffer_count=17, buffer_count=1/0)
    // for non-Npad HID shared memory sections (DebugPad, TouchScreen, Mouse, Keyboard, buttons, Gesture).
    auto init_empty_lifo = [&](size_t off, int64_t count = 0) {
        uint8_t* p = fastmem_base_ + primary_va + off;
        const int64_t total_cnt = 17;
        const int64_t tail = 0;
        std::memcpy(p + 0x00, &now_ns, 8);
        std::memcpy(p + 0x08, &total_cnt, 8);
        __atomic_store_n(reinterpret_cast<int64_t*>(p + 0x10), tail, __ATOMIC_RELEASE);
        __atomic_store_n(reinterpret_cast<int64_t*>(p + 0x18), count, __ATOMIC_RELEASE);
    };
    init_empty_lifo(0x000, 0);                              // DebugPad
    auto& pointer = pad_features_.pointer;
    pointer.Update(pad_samples[keyboard_player], pad_features_.settings.touch, GuestNowNs(),
                   fastmem_base_ + primary_va, hid_mouse_active_, PointerMemory(pointer.Handle()),
                   p_nx_btn[keyboard_player]);
    init_empty_lifo(0x3800, hid_keyboard_active_ ? 1 : 0);  // Keyboard
    init_empty_lifo(0x4C00, 0);                             // HomeButton
    init_empty_lifo(0x4E00, 0);                             // SleepButton
    init_empty_lifo(0x5000, 0);                             // CaptureButton
    init_empty_lifo(0x3BA00, 0);                            // Gesture
    init_empty_lifo(0x3DC00, 0);                            // DebugMouse

    // Global NpadCondition at 0x3E200: {_00, is_initialized, hold_type, is_valid}
    const uint32_t cond[4] = {0u, 1u, static_cast<uint32_t>(hid_joy_hold_type_ & 0xFFFFFFFFu), 1u};
    std::memcpy(fastmem_base_ + primary_va + 0x3E200, cond, sizeof(cond));
    // Mirror freshly written shared memory to any additional non-aliased mappings (or one aliased
    // mapping if primary_va is unaligned/private) so multiple CreateAppletResource clients stay live.
    if (hid_mapping_count_ > 1u) {
        bool aliased_written = hid_mappings_[0].aliased;
        for (uint32_t mi = 1u; mi < hid_mapping_count_; ++mi) {
            const auto& m = hid_mappings_[mi];
            if (m.va == 0ull || m.va == primary_va) continue;
            if (m.aliased) {
                if (aliased_written) continue;
                aliased_written = true;
            }
            const size_t copy_sz = std::min<size_t>(m.size, kHidShmemSize);
            if (copy_sz > 0u) {
                std::memcpy(fastmem_base_ + m.va, fastmem_base_ + primary_va, copy_sz);
            }
        }
    }
    uint32_t evs_to_signal[10]{};
    uint32_t ev_cnt = 0u;
    if (changed_style_mask != 0u) {
        for (size_t idx = 0u; idx < 10u; ++idx) {
            if ((changed_style_mask & (1u << idx)) != 0u && hid_style_update_ev_[idx] != 0u) {
                evs_to_signal[ev_cnt++] = hid_style_update_ev_[idx];
            }
        }
    }
    pthread_mutex_unlock(&hid_mtx_);
    if (ev_cnt != 0u && signal_event_fn_) {
        for (uint32_t i = 0u; i < ev_cnt; ++i) {
            signal_event_fn_(signal_event_ctx_, evs_to_signal[i]);
        }
    }
}

void IpcHle::PopulateHidSharedMemory(uint64_t guest_va, size_t size) {
        const size_t clr = size < kHidShmemSize ? size : kHidShmemSize;
        std::memset(fastmem_base_ + guest_va, 0, clr);
        pthread_mutex_lock(&hid_mtx_);
        bool exists = false;
        for (uint32_t i = 0u; i < hid_mapping_count_; ++i) {
            if (hid_mappings_[i].va == guest_va) {
                hid_mappings_[i].size = clr;
                hid_mappings_[i].aliased = false;
                exists = true;
                break;
            }
        }
        if (!exists && hid_mapping_count_ < kMaxHidMappings) {
            hid_mappings_[hid_mapping_count_++] = {guest_va, clr, false};
        }
        pthread_mutex_unlock(&hid_mtx_);
        hid_shmem_va_.store(guest_va, std::memory_order_release);
        UpdateHidSharedMemory(guest_va);
        platform::Log("hid: populated shared memory at 0x%llx (%zu bytes, mappings=%u)",
                      static_cast<unsigned long long>(guest_va), size, hid_mapping_count_);
}

uint64_t IpcHle::MapSharedMemory(uint32_t handle, uint64_t guest_va, size_t size) {
    if (handle != kHidShmemHandle || !guest_mem_ || guest_va == 0 || size == 0) {
        return kResultInvalidHandle;
    }
    const size_t units = (size + memory::kUnitSize - 1) / memory::kUnitSize;
    if (units > 8) return kResultInvalidHandle;
    for (size_t i = 0; i < units; ++i) {
        guest_mem_->PinUnit(kHidShmemFirstUnit + i);
        if (!guest_mem_->MapFastmemUnit(guest_va + i * memory::kUnitSize, kHidShmemFirstUnit + i)) {
            return kResultInvalidHandle;
        }
    }
    pthread_mutex_lock(&hid_mtx_);
    if (!hid_aliased_initialized_) {
        std::memset(fastmem_base_ + guest_va, 0, units * memory::kUnitSize);
        hid_aliased_initialized_ = true;
    }
    const size_t eff_sz = std::min<size_t>(units * memory::kUnitSize, kHidShmemSize);
    bool exists = false;
    for (uint32_t i = 0u; i < hid_mapping_count_; ++i) {
        if (hid_mappings_[i].va == guest_va) {
            hid_mappings_[i].size = eff_sz;
            hid_mappings_[i].aliased = true;
            exists = true;
            break;
        }
    }
    if (!exists && hid_mapping_count_ < kMaxHidMappings) {
        hid_mappings_[hid_mapping_count_++] = {guest_va, eff_sz, true};
    }
    pthread_mutex_unlock(&hid_mtx_);
    hid_shmem_va_.store(guest_va, std::memory_order_release);
    UpdateHidSharedMemory(guest_va);
    platform::Log("hid: mapped 256 KiB shared memory at 0x%llx (mappings=%u)",
                  static_cast<unsigned long long>(guest_va), hid_mapping_count_);
    return kResultSuccess;
}

void IpcHle::UnmapSharedMemory(uint32_t handle, uint64_t guest_va) {
    if (handle != kHidShmemHandle || guest_va == 0ull) return;
    pthread_mutex_lock(&hid_mtx_);
    uint32_t w = 0u;
    for (uint32_t i = 0u; i < hid_mapping_count_; ++i) {
        if (hid_mappings_[i].va != guest_va) {
            hid_mappings_[w++] = hid_mappings_[i];
        }
    }
    for (uint32_t i = w; i < hid_mapping_count_; ++i) hid_mappings_[i] = {};
    hid_mapping_count_ = w;
    const uint64_t remaining = (w > 0u) ? hid_mappings_[0].va : 0ull;
    pthread_mutex_unlock(&hid_mtx_);
    hid_shmem_va_.store(remaining, std::memory_order_release);
}

#ifndef MARIACHII_PUBLIC_BUILD
IpcHle::HidDefaultStats IpcHle::SnapshotHidDefaults() {
    ScopedLock lock(ipc_mtx_);
    return hid_defaults_;
}

// Called under ipc_mtx_ only for the two unclassified, four-zero-word CMIF replies.
// Keep the first request shape and count later calls without retaining arguments.
void IpcHle::RecordHidDefault(const uint32_t* tls, uint32_t command, bool domain, DomainObjKind kind) {
    ipc_call_was_stub_ = true;
    const auto object = static_cast<uint32_t>(kind);
    auto& stats = hid_defaults_;
    ++stats.calls;
    for (uint32_t i = 0; i < stats.used; ++i) {
        auto& entry = stats.entries[i];
        if (entry.command == command && entry.domain == domain && entry.object_kind == object) {
            ++entry.calls;
            return;
        }
    }
    if (stats.used == HidDefaultStats::kCapacity) {
        ++stats.overflow_calls;
        return;
    }
    auto& entry = stats.entries[stats.used++];
    entry.calls = 1;
    entry.first_call = ipc_calls_;
    entry.command = command;
    entry.object_kind = object;
    entry.domain = domain;
    entry.message_type = static_cast<uint16_t>(tls[0]);
    const uint32_t w = tls[0] >> 28;
    const uint32_t flags = (tls[1] >> 10) & 15u;
    const uint32_t c = flags == 2 ? 1 : (flags >= 3 ? flags - 2 : 0);
    entry.inputs = static_cast<uint8_t>(((tls[0] >> 16) & 15u) + ((tls[0] >> 20) & 15u) + w);
    entry.outputs = static_cast<uint8_t>(((tls[0] >> 24) & 15u) + w + c);
}
#endif

uint64_t IpcHle::HandleHidRequest(uint32_t slot, uint32_t* tls, uint32_t cmd_id,
                                  const uint32_t* args, bool is_domain,
                                  DomainObjKind dom_kind) {
        const bool hid_root = is_domain ? dom_kind == DomainObjKind::Root :
            std::strcmp(handle_name_[slot], "hid:applet") && std::strcmp(handle_name_[slot], "hid:vib");
        if (hid_root && ((cmd_id >= 66 && cmd_id <= 72) || (cmd_id >= 79 && cmd_id <= 82) ||
                         cmd_id == 87 || cmd_id == 88 || cmd_id == 89 ||
                         (cmd_id >= 200 && cmd_id <= 206 && cmd_id != 203) ||
                         cmd_id == 211 || cmd_id == 213 || cmd_id == 214 || cmd_id == 220 ||
                         (cmd_id >= 3110 && cmd_id <= 3114) ||
                         cmd_id == 3130 || (cmd_id >= 3131 && cmd_id <= 3143))) {
            ScopedLock guard(hid_mtx_);
            const uint64_t ms = platform::NowNs() / 1000000;
            uint32_t result = kResultSuccess, out[4]{}, words = 0;
            if (cmd_id == 206 || cmd_id == 214) {
                uint64_t va = 0, size = 0, data = 0, bytes = 0;
                uint32_t handles[2 * platform::kMaxControllers]{};
                pad::Vibration values[2 * platform::kMaxControllers]{};
                if (!GetCmifSendBuffer(tls, 0, &va, &size) || !GetCmifSendBuffer(tls, 1, &data, &bytes) ||
                    !size || (size & 3) || size > sizeof(handles) || bytes != size / 4 * sizeof(values[0]) ||
                    va == 0ull || va >= memory::kFastmemSize || size > memory::kFastmemSize - va ||
                    data == 0ull || data >= memory::kFastmemSize || bytes > memory::kFastmemSize - data ||
                    !kern_ || !kern_->ReadGuestBuffer(va, handles, size) ||
                    !kern_->ReadGuestBuffer(data, values, bytes)) {
                    // cmd 214 (SendVibrationValuesInMode) is best-effort on NX2 and must not
                    // fail on newer/smaller vibration payloads.
                    result = (cmd_id == 214u) ? kResultSuccess : kResultInvalidHandle;
                } else {
                    for (size_t i = 0; i < size / 4; ++i) pad_features_.Vibrate(handles[i], &values[i], ms);
                }
            } else if (cmd_id == 88) { // GetSixAxisSensorIcInformation(handle, aruid) -> 0xC8-byte C/B buffer
                uint64_t out_va = 0, out_sz = 0;
                const pad::SixAxisSensorIcInformation ic_info{};
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                    out_va != 0ull && out_va < memory::kFastmemSize &&
                    out_sz >= sizeof(ic_info) && out_sz <= memory::kFastmemSize - out_va) {
                    std::memcpy(fastmem_base_ + out_va, &ic_info, sizeof(ic_info));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, sizeof(ic_info));
                }
            } else if (cmd_id == 87) { // LoadSixAxisSensorCalibrationParameter(handle, aruid) -> 0x744-byte buffer
                uint64_t out_va = 0, out_sz = 0;
                if (GetCmifRecvBuffer(tls, 0, &out_va, &out_sz) && fastmem_base_ != nullptr &&
                    out_va != 0ull && out_va < memory::kFastmemSize &&
                    out_sz > 0ull && out_sz <= memory::kFastmemSize - out_va) {
                    const uint64_t zsz = (out_sz <= 0x1000ull) ? out_sz : 0x1000ull;
                    std::memset(fastmem_base_ + out_va, 0, static_cast<size_t>(zsz));
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), out_va, zsz);
                }
            } else if (cmd_id == 89) { // ResetIsSixAxisSensorDeviceNewlyAssigned(handle, aruid)
                const uint32_t sh = args[0];
                const uint32_t style = sh & 0xFFu;
                const uint32_t nid = (sh >> 8) & 0xFFu;
                const uint32_t didx = (sh >> 16) & 0xFFu;
                const size_t slot = (nid < 8u) ? nid : (nid == 0x20u ? 8u : (nid == 0x10u ? 9u : 10u));
                int prop_idx = -1;
                if (style == 3u) prop_idx = 0;       // FullKey
                else if (style == 4u) prop_idx = 1;  // Handheld
                else if (style == 5u) prop_idx = (didx == 1u) ? 3 : 2; // JoyDual L/R
                else if (style == 6u) prop_idx = 4;  // JoyLeft
                else if (style == 7u) prop_idx = 5;  // JoyRight
                if (slot < 10u && prop_idx >= 0) {
                    hid_sixaxis_newly_assigned_[slot][prop_idx] = 0u;
                    if (fastmem_base_) {
                        if (hid_mapping_count_ > 0u) {
                            for (uint32_t mi = 0u; mi < hid_mapping_count_; ++mi) {
                                if (hid_mappings_[mi].va != 0ull) {
                                    fastmem_base_[hid_mappings_[mi].va + 0x9A00u + slot * 0x5000u + 0x43F0u + prop_idx] = 0u;
                                }
                            }
                        } else if (const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire); hva != 0ull) {
                            fastmem_base_[hva + 0x9A00u + slot * 0x5000u + 0x43F0u + prop_idx] = 0u;
                        }
                    }
                }
            } else if (cmd_id == 3110) { // InitializeJcms(aruid, tmem_size, copy_handle tmem)
                const uint32_t handle = kern_ ? kern_->CopyTransferMemory(GetCmifCopyHandle(tls, 0), 0x4000u) : 0u;
                uint64_t va = 0, len = 0;
                if (handle != 0u && fastmem_base_ != nullptr && tmem_lookup_fn_ != nullptr &&
                    tmem_lookup_fn_(tmem_lookup_ctx_, handle, &va, &len) &&
                    va >= 0x1000ull && (va & 0xFFFull) == 0ull && len >= 0x4000ull &&
                    va <= memory::kFastmemSize - 0x4000ull) {
                    if (jcms_tmem_handle_ != 0u) kern_->ReleaseTransferMemory(jcms_tmem_handle_);
                    std::memset(fastmem_base_ + va, 0, 0x4000u);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), va, 0x4000u);
                    jcms_tmem_handle_ = handle;
                } else {
                    if (kern_ && handle != 0u) kern_->ReleaseTransferMemory(handle);
                    result = kResultInvalidHandle;
                }
            } else if (cmd_id == 3111) { // FinalizeJcms(aruid)
                if (kern_ && jcms_tmem_handle_ != 0u) {
                    kern_->ReleaseTransferMemory(jcms_tmem_handle_);
                    jcms_tmem_handle_ = 0u;
                }
            } else if (cmd_id >= 3112 && cmd_id <= 3114) {
                result = kResultSuccess;
            } else if (cmd_id == 3130 || cmd_id == 3139) {
                const auto handle = kern_ ? kern_->CopyTransferMemory(GetCmifCopyHandle(tls, 0),
                                                                      pad::Pointer::kTransferSize) : 0;
                if (auto* memory = PointerMemory(handle)) {
                    kern_->ReleaseTransferMemory(pad_features_.pointer.Handle());
                    std::memset(memory, 0, pad::Pointer::kTransferSize);
                    pad_features_.pointer.Register(handle, args[1], args[2]);
                } else result = kResultInvalidHandle;
            } else {
                if (cmd_id == 3131 && kern_) kern_->ReleaseTransferMemory(pad_features_.pointer.Handle());
                words = pad_features_.Command(cmd_id, args, ms, out);
            }
            WriteCmifResponse(tls, result, 0, out, words, is_domain);
            return kResultSuccess;
        }

    if (!is_domain) {
        if (std::strcmp(handle_name_[slot], "hid:vib") == 0) {
            // IActiveVibrationDeviceList::ActivateVibrationDevice(cmd=0) — must not fall through
            // to hid::CreateAppletResource (cmd=0), which would leak one handle per vibration call.
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
            return kResultSuccess;
        }
        if (std::strcmp(handle_name_[slot], "hid:applet") == 0) {
            if (cmd_id == 0) { // IAppletResource::GetSharedMemoryHandle -> copy handle kHidShmemHandle
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false, 0, kHidShmemHandle);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, false);
            return kResultSuccess;
        }
    }

    if (is_domain && dom_kind == DomainObjKind::HidAppletResource && cmd_id == 0) {
        // IAppletResource::GetSharedMemoryHandle
        WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, kHidShmemHandle);
        return kResultSuccess;
    }

    const bool is_root = !is_domain || (dom_kind == DomainObjKind::Root);
    if (is_root) {
        if (cmd_id == 0) {
            if (is_domain) { // CreateAppletResource
                ReplyDomainObj(tls, DomainObjKind::HidAppletResource);
                return kResultSuccess;
            }
            if (args[0] != 0 || ((tls[1] >> 31) & 1u) != 0) {
                // Real Horizon hid::CreateAppletResource(aruid) -> move handle to IAppletResource
                const uint32_t h = AllocHandle(ServiceKind::Hid);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "hid:applet", 11);
                }
                WriteCmifResponse(tls, kResultSuccess, h, nullptr, 0, false);
                return kResultSuccess;
            }
            // Synthetic Phase 2 test: Poll DualSense buttons
            const uint32_t buttons[2] = {PollDualSenseButtons(), 0};
            const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
            if (hva != 0) UpdateHidSharedMemory(hva);
            WriteCmifResponse(tls, kResultSuccess, 0, buttons, 2);
            return kResultSuccess;
        }
        if (!is_domain && cmd_id == 1) { // Synthetic Phase 2 test: GetSharedMemoryHandle -> 0x20001
            WriteCmifResponse(tls, kResultSuccess, kHidShmemHandle, nullptr, 0);
            return kResultSuccess;
        }
        if (cmd_id == 21) { // ActivateMouse
            hid_mouse_active_ = true;
            const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
            if (hva != 0) UpdateHidSharedMemory(hva);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 31) { // ActivateKeyboard
            hid_keyboard_active_ = true;
            const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
            if (hva != 0) UpdateHidSharedMemory(hva);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 100) { // SetSupportedNpadStyleSet
            {
                ScopedLock guard(hid_mtx_);
                hid_supported_styles_ = args[0];
            }
            const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
            if (hva != 0) UpdateHidSharedMemory(hva);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 101) { // GetSupportedNpadStyleSet
            const uint32_t out[2] = {hid_supported_styles_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 102) { // SetSupportedNpadIdType
            uint64_t bva = 0, bsz = 0;
            if (GetCmifSendBuffer(tls, 0, &bva, &bsz) && fastmem_base_ != nullptr && bsz >= 4u &&
                bva != 0ull && bva < memory::kFastmemSize && bsz <= memory::kFastmemSize - bva) {
                uint32_t mask = 0u;
                const size_t cnt = std::min<size_t>(static_cast<size_t>(bsz / 4u), 10u);
                for (size_t i = 0; i < cnt; ++i) {
                    uint32_t nid = 0u;
                    std::memcpy(&nid, fastmem_base_ + bva + i * 4u, 4);
                    if (nid < 8u) mask |= (1u << nid);
                    else if (nid == 0x20u) mask |= (1u << 8);
                    else if (nid == 0x10u) mask |= (1u << 9);
                }
                if (mask != 0u) {
                    ScopedLock guard(hid_mtx_);
                    hid_supported_npad_ids_ = mask;
                }
            }
            const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
            if (hva != 0) UpdateHidSharedMemory(hva);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 106) { // AcquireNpadStyleSetUpdateEventHandle -> signaled copy event handle
            const uint32_t nid = args[0];
            const size_t nidx = (nid < 8u) ? nid : (nid == 0x20u ? 8u : (nid == 0x10u ? 9u : 8u));
            if (hid_style_update_ev_[nidx] == 0u) hid_style_update_ev_[nidx] = next_event_handle_++;
            const uint32_t ev = hid_style_update_ev_[nidx];
            if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, ev);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain, 0, ev);
            return kResultSuccess;
        }
        if (cmd_id == 108) { // GetPlayerLedPattern
            const uint32_t led[2] = {PlayerLedPatternForNpadId(args[0]), 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, led, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 120) { // SetNpadJoyHoldType
            hid_joy_hold_type_ = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
            if (hva != 0) UpdateHidSharedMemory(hva);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 121) { // GetNpadJoyHoldType
            const uint32_t out[2] = {static_cast<uint32_t>(hid_joy_hold_type_ & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(hid_joy_hold_type_ >> 32)};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 128) { // SetNpadHandheldActivationMode
            hid_handheld_mode_ = static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32);
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 129) { // GetNpadHandheldActivationMode
            const uint32_t out[2] = {static_cast<uint32_t>(hid_handheld_mode_ & 0xFFFFFFFFu),
                                     static_cast<uint32_t>(hid_handheld_mode_ >> 32)};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 203) { // CreateActiveVibrationDeviceList -> move handle or domain object
            if (is_domain) {
                ReplyDomainObj(tls, DomainObjKind::Generic);
            } else {
                const uint32_t h = AllocHandle(ServiceKind::Hid);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "hid:vib", 8);
                }
                WriteCmifResponse(tls, kResultSuccess, h, nullptr, 0, false);
            }
            return kResultSuccess;
        }
        if (cmd_id == 405) { // GetNpadInterfaceType(u32 npad_id, u64 aruid) -> u8 interface_type (3=USB)
            const uint32_t out[2] = {3u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1000) { // SetNpadCommunicationMode(u64 aruid, u32 mode)
            hid_npad_comm_mode_ = args[2];
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, is_domain);
            return kResultSuccess;
        }
        if (cmd_id == 1001) { // GetNpadCommunicationMode
            const uint32_t out[2] = {hid_npad_comm_mode_, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, out, 2, is_domain);
            return kResultSuccess;
        }
    }

#ifndef MARIACHII_PUBLIC_BUILD
    RecordHidDefault(tls, cmd_id, is_domain, dom_kind);
#endif
    const uint32_t zero[4] = {0, 0, 0, 0};
    WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, is_domain);
    return kResultSuccess;
}

} // namespace mariachii::kernel
