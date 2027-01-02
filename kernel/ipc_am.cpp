// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_am.h"
#include "kernel/ipc_hle.h"
#include "memory/guest_memory.h"
#include "kernel/ipc_hle_internal.h"
#include "platform/hot_config.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace mariachii::kernel {
using namespace ipc_internal;

uint64_t IpcHle::HandleAmRequest(uint32_t in_dom_obj_id, uint32_t* tls, uint32_t sfci_pos,
                                 uint32_t cmd_id, const uint32_t* args, bool is_domain,
                                 DomainObjKind dom_kind) {
        if (!is_domain) {
            // Non-domain unit-test fast path: cmd 0 -> InFocus (1)
            const uint32_t focus[2] = {1, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, focus, 2);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::Root) {
            // IApplicationProxyService: cmd 0 / cmd 10 -> OpenApplicationProxy
            ReplyDomainObj(tls, DomainObjKind::AmProxy);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmProxy) {
            DomainObjKind sub = DomainObjKind::AmGeneric;
            if (cmd_id == 0) sub = DomainObjKind::AmCommonStateGetter;
            else if (cmd_id == 1) sub = DomainObjKind::AmSelfController;
            else if (cmd_id == 2) sub = DomainObjKind::AmWindowController;
            else if (cmd_id == 3) sub = DomainObjKind::AmAudioController;
            else if (cmd_id == 4) sub = DomainObjKind::AmDisplayController;
            else if (cmd_id == 11) sub = DomainObjKind::AmLibraryAppletCreator;
            else if (cmd_id == 20) sub = DomainObjKind::AmAppFunctions;
            else if (cmd_id == 21) sub = DomainObjKind::AmAppletCommonFunctions;
            else if (cmd_id == 60) sub = DomainObjKind::AmGraphicsScaleController;
            ReplyDomainObj(tls, sub);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmLibraryAppletCreator) {
            if (cmd_id == 0 || cmd_id == 3) { // CreateLibraryApplet / CreateLibraryAppletEx
                const uint32_t raw_id = args[0];
                const uint32_t norm_id = (raw_id > 0xFFu) ? (raw_id & 0xFFu) : raw_id;
                const uint32_t mode = args[1];
                const uint32_t acc_id = AllocDomainObj(DomainObjKind::AmLibraryAppletAccessor);
                if (acc_id < 2u || acc_id >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                LibraryAppletState st{};
                st.applet_id = norm_id;
                st.mode = mode;
                st.state_changed_ev = AllocEventHandle(); TagEventName(st.state_changed_ev, "applet:state");
                st.pop_out_ev = AllocEventHandle(); TagEventName(st.pop_out_ev, "applet:pop_out");
                st.pop_interactive_ev = AllocEventHandle(); TagEventName(st.pop_interactive_ev, "applet:pop_inter");
                st.unknown170_ev = AllocEventHandle(); TagEventName(st.unknown170_ev, "applet:u170");
                if (norm_id == 0x11u) {
                    st.keyboard = keyboard_.Create(mode, {
                        st.state_changed_ev, st.pop_out_ev, st.pop_interactive_ev,
                        signal_event_ctx_, signal_event_fn_, clear_event_fn_, &am_focus_msg_sent_}, button_map_);
                }
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.unknown170_ev);
                if (am_launchable_ev_ != 0 && signal_event_fn_) {
                    signal_event_fn_(signal_event_ctx_, am_launchable_ev_);
                }
                am_applets_[acc_id] = st;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, acc_id);
                return kResultSuccess;
            }
            if (cmd_id == 10 || cmd_id == 11 || cmd_id == 12) { // CreateStorage / CreateTransferMemoryStorage / CreateHandleStorage
                const uint64_t raw_sz = (cmd_id == 11)
                                            ? (static_cast<uint64_t>(args[2]) | (static_cast<uint64_t>(args[3]) << 32))
                                            : (static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32));
                const size_t sz = (raw_sz <= 4ull * 1024 * 1024) ? static_cast<size_t>(raw_sz) : (4ull * 1024 * 1024);
                const uint32_t st_id = AllocDomainObj(DomainObjKind::AmStorage);
                if (st_id < 2u || st_id >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                am_storages_[st_id] = std::make_shared<std::vector<uint8_t>>(sz, 0u);
                uint64_t tmem_va = 0, tmem_sz = 0;
                if (cmd_id == 11 && tmem_lookup_fn_ && fastmem_base_ && sz &&
                    tmem_lookup_fn_(tmem_lookup_ctx_, GetCmifCopyHandle(tls, 0), &tmem_va, &tmem_sz)) {
                    const size_t bytes = std::min<uint64_t>(sz, tmem_sz);
                    if (bytes && tmem_va <= memory::kFastmemSize - bytes)
                        std::memcpy(am_storages_[st_id]->data(), fastmem_base_ + tmem_va, bytes);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, st_id);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmLibraryAppletAccessor) {
            auto& st = am_applets_[in_dom_obj_id];
            if (st.keyboard && (cmd_id == 1 || cmd_id == 10 || cmd_id == 20 || cmd_id == 25 ||
                               cmd_id == 30 || (cmd_id >= 100 && cmd_id <= 104))) {
                SoftwareKeyboard::Storage input;
                if ((cmd_id == 100 || cmd_id == 103) && sfci_pos >= 4u) {
                    const auto header = tls[sfci_pos - 4u];
                    const auto pos = sfci_pos + (((header >> 16) + 3u) >> 2);
                    if ((header & 0xff00u) && pos < 64u) {
                        auto it = am_storages_.find(tls[pos]);
                        if (it != am_storages_.end()) input = it->second;
                    }
                }
                auto reply = keyboard_.Command(st.keyboard, cmd_id, input, platform::NowNs());
#ifndef MARIACHII_HOST_BUILD
                if (recorder_ && perf_overlay_ && keyboard_.Visible() && !gpu_thread_started_)
                    EnsureGpuThreadStarted();
#endif
                uint32_t obj = 0;
                if (reply.storage) {
                    obj = AllocDomainObj(DomainObjKind::AmStorage);
                    if (obj < 2u || obj >= kMaxDomainObjs) {
                        WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                        return kResultSuccess;
                    }
                    am_storages_[obj] = std::move(reply.storage);
                }
                const uint32_t value[]{reply.value, 0u};
                WriteCmifResponse(tls, reply.result, 0, cmd_id == 1 ? value : nullptr,
                                  cmd_id == 1 ? 2u : 0u, true, obj);
                return kResultSuccess;
            }
            if (cmd_id == 0) { // GetAppletStateChangedEvent
                if (st.state_changed_ev == 0) st.state_changed_ev = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, st.state_changed_ev);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // IsCompleted
                const uint32_t out[2] = {st.completed ? 1u : 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 10) { // Start -> complete immediately & signal state + pop-out + focus regained
                st.completed = true;
                am_focus_msg_sent_ = false;
                if (st.state_changed_ev != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.state_changed_ev);
                if (st.pop_out_ev != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.pop_out_ev);
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, 0x50000u);
                platform::Log("am: LibraryApplet Start(obj=%u id=0x%x) -> completed", in_dom_obj_id, st.applet_id);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 20 || cmd_id == 25 || cmd_id == 30) { // RequestExit / Terminate / GetResult
                st.completed = true;
                if (st.state_changed_ev != 0 && signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.state_changed_ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 100 || cmd_id == 102 || cmd_id == 103) { // PushInData / PushExtraStorage / PushInteractiveInData
                if (cmd_id == 100 && st.applet_id == 0x0Cu && is_domain && sfci_pos >= 4u) {
                    const uint32_t dom_hdr0 = tls[sfci_pos - 4u];
                    const uint32_t num_in_objs = (dom_hdr0 >> 8) & 0xFFu;
                    const uint32_t data_len = (dom_hdr0 >> 16) & 0xFFFFu;
                    const uint32_t obj_pos = sfci_pos + ((data_len + 3u) >> 2);
                    if (num_in_objs >= 1u && obj_pos < 64u) {
                        const uint32_t st_obj = tls[obj_pos];
                        auto sit = am_storages_.find(st_obj);
                        if (sit != am_storages_.end() && sit->second != nullptr) {
                            const auto& d = *sit->second;
                            // ControllerSupportArgOld (0x21C) / ControllerSupportArgNew (0x430+)
                            if (d.size() == 0x21Cu || d.size() >= 0x430u) {
                                st.ctrl_min_players = static_cast<int8_t>(d[0]);
                                st.ctrl_max_players = static_cast<int8_t>(d[1]);
                                st.ctrl_single_mode = (d[5] != 0u);
                                st.ctrl_has_user_arg = true;
                            }
                        }
                    }
                }
                if (cmd_id == 100 && st.applet_id == 0x12u && is_domain && sfci_pos >= 4u) {
                    const uint32_t dom_hdr0 = tls[sfci_pos - 4u];
                    const uint32_t num_in_objs = (dom_hdr0 >> 8) & 0xFFu;
                    const uint32_t data_len = (dom_hdr0 >> 16) & 0xFFFFu;
                    const uint32_t obj_pos = sfci_pos + ((data_len + 3u) >> 2);
                    if (num_in_objs >= 1u && obj_pos < 64u) {
                        auto sit = am_storages_.find(tls[obj_pos]);
                        if (sit != am_storages_.end() && sit->second != nullptr && sit->second->size() >= 0x100u) {
                            // MiiEditAppletInputCommon: { s32 version; u32 applet_mode; } (ignores 0x20B CommonArguments).
                            std::memcpy(&st.mii_applet_mode, sit->second->data() + 4u, sizeof(st.mii_applet_mode));
                        }
                    }
                }
                const bool is_web_applet =
                    (st.applet_id == 0x13u || st.applet_id == 0x14u || st.applet_id == 0x17u ||
                     st.applet_id == 0x18u || st.applet_id == 0x19u || st.applet_id == 0x32u ||
                     st.applet_id == 0x35u);
                if (cmd_id == 100 && is_web_applet && is_domain && sfci_pos >= 4u) {
                    const uint32_t dom_hdr0 = tls[sfci_pos - 4u];
                    const uint32_t num_in_objs = (dom_hdr0 >> 8) & 0xFFu;
                    const uint32_t data_len = (dom_hdr0 >> 16) & 0xFFFFu;
                    const uint32_t obj_pos = sfci_pos + ((data_len + 3u) >> 2);
                    if (num_in_objs >= 1u && obj_pos < 64u) {
                        auto sit = am_storages_.find(tls[obj_pos]);
                        if (sit != am_storages_.end() && sit->second != nullptr) {
                            const auto& d = *sit->second;
                            if (d.size() == 0x20u) {
                                // CommonArguments: { u32 arguments_version; u32 size; u32 library_version; ... }
                                std::memcpy(&st.web_lib_version, d.data() + 8u, sizeof(st.web_lib_version));
                            } else if (d.size() >= 8u) {
                                // WebArgHeader: { u16 total_tlv_entries; u16 pad; u32 shim_kind; }
                                std::memcpy(&st.web_shim_kind, d.data() + 4u, sizeof(st.web_shim_kind));
                            }
                        }
                    }
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 101) { // PopOutData -> IStorage
                if (st.out_data_popped) {
                    WriteCmifResponse(tls, 0x480ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                const uint32_t out_st = AllocDomainObj(DomainObjKind::AmStorage);
                if (out_st < 2u || out_st >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                st.out_data_popped = true;
                auto buf = std::make_shared<std::vector<uint8_t>>();
                if (st.applet_id == 0x0Cu) {
                    // Refresh live pads before computing ControllerSupportResultInfo (12B):
                    // { s8 player_count; pad[3]; u32 selected_id; u32 result; }
                    const uint64_t hva = hid_shmem_va_.load(std::memory_order_acquire);
                    if (hva != 0u) UpdateHidSharedMemory(hva);
                    pthread_mutex_lock(&hid_mtx_);
                    const uint32_t conn_mask = hid_connected_player_mask_;
                    const uint32_t phys_connected = pads_.ConnectedCount();
                    const bool is_hh = (hid_slot_active_style_[8] != 0u && hid_slot_active_style_[0] == 0u);
                    pthread_mutex_unlock(&hid_mtx_);
                    uint32_t active_players = 0u;
                    for (uint32_t p = 0u; p < platform::kMaxControllers; ++p) {
                        if ((conn_mask & (1u << p)) != 0u) ++active_players;
                    }
                    if (!st.ctrl_single_mode && phys_connected > active_players) {
                        active_players = phys_connected;
                    }
                    if (active_players == 0u) active_players = 1u;
                    uint32_t player_count = 1u;
                    uint32_t res_code = 0u; // ControllerSupportResult::Success
                    if (st.ctrl_single_mode) {
                        player_count = 1u;
                    } else {
                        const uint32_t min_p = (st.ctrl_has_user_arg && st.ctrl_min_players > 0)
                                                   ? static_cast<uint32_t>(st.ctrl_min_players)
                                                   : 1u;
                        const uint32_t max_p = (st.ctrl_has_user_arg && st.ctrl_max_players > 0)
                                                   ? static_cast<uint32_t>(st.ctrl_max_players)
                                                   : platform::kMaxControllers;
                        player_count = (active_players < max_p) ? active_players : max_p;
                        if (player_count < min_p) {
                            res_code = 2u; // ControllerSupportResult::Cancel
                        }
                    }
                    const uint32_t sel_id = is_hh ? 0x20u : 0u;
                    buf->assign(12u, 0u);
                    (*buf)[0] = static_cast<uint8_t>(player_count);
                    std::memcpy(buf->data() + 4u, &sel_id, sizeof(sel_id));
                    std::memcpy(buf->data() + 8u, &res_code, sizeof(res_code));
                    platform::Log("am: ControllerSupport result=%u player_count=%u selected_id=0x%x (req min=%d max=%d single=%u active=%u)",
                                  res_code, player_count, sel_id,
                                  static_cast<int>(st.ctrl_min_players), static_cast<int>(st.ctrl_max_players),
                                  st.ctrl_single_mode ? 1u : 0u, active_players);
                } else if (st.applet_id == 0x12u) {
                    // MiiEdit: mode 4 (CreateMii) / 5 (EditMii) return 0x80B AppletOutputForCharInfoEditing;
                    // modes 0..3 (ShowMiiEdit/AppendMii/AppendMiiImage/UpdateMiiImage) return 0x20B AppletOutput.
                    // Return MiiEditResult::Cancel (1) cleanly so callers never index an empty Mii DB.
                    const size_t out_sz = (st.mii_applet_mode == 4u || st.mii_applet_mode == 5u) ? 0x80u : 0x20u;
                    buf->assign(out_sz, 0u);
                    const uint32_t cancel_res = 1u;
                    std::memcpy(buf->data(), &cancel_res, sizeof(cancel_res));
                } else if (st.applet_id == 0x10u) {
                    // ProfileSelect UiReturnArg (24B): result=0, uuid=kUid
                    static constexpr uint32_t kUid[4] = {0x4D415249u, 0x41434849u, 1u, 0u};
                    buf->assign(24u, 0u);
                    std::memcpy(buf->data() + 8, kUid, 16);
                } else if (st.applet_id == 0x13u || st.applet_id == 0x14u || st.applet_id == 0x17u ||
                           st.applet_id == 0x18u || st.applet_id == 0x19u || st.applet_id == 0x32u ||
                           st.applet_id == 0x35u) {
                    // Web-family library applets (Web/Shop/OfflineWeb/LoginShare/WebAuth/Lhub):
                    // Return 0x2000-byte TLV payload for Share>=0x30000, Web>=0x80000, or Lhub;
                    // otherwise return 0x1010-byte WebCommonReturnValue { exit_reason=0, last_url="", size=0 }.
                    const uint32_t shim = st.web_shim_kind;
                    const bool use_tlv =
                        (shim == 4u && st.web_lib_version >= 0x30000u) ||
                        (shim == 5u && st.web_lib_version >= 0x80000u) ||
                        (shim == 8u) || (st.applet_id == 0x35u);
                    if (use_tlv) {
                        buf->assign(0x2000u, 0u);
                        const uint16_t tlv_cnt = 3u;
                        const uint32_t out_shim = (shim != 0u) ? shim : 8u;
                        std::memcpy(buf->data() + 0u, &tlv_cnt, 2u);
                        std::memcpy(buf->data() + 4u, &out_shim, 4u);
                        auto write_tlv = [&](size_t off, uint16_t type, const void* val, uint16_t len) -> size_t {
                            std::memcpy(buf->data() + off, &type, 2u);
                            std::memcpy(buf->data() + off + 2u, &len, 2u);
                            if (len > 0u) std::memcpy(buf->data() + off + 8u, val, len);
                            return (off + 8u + len + 7u) & ~static_cast<size_t>(7u);
                        };
                        const uint32_t exit_reason = 0u;
                        const uint8_t nul = 0u;
                        const uint64_t url_sz = 0ull;
                        size_t off = 8u;
                        off = write_tlv(off, 1u, &exit_reason, 4u); // ShareExitReason
                        off = write_tlv(off, 2u, &nul, 1u);         // LastURL ("")
                        off = write_tlv(off, 3u, &url_sz, 8u);      // LastURLSize (0)
                        (void)off;
                    } else {
                        buf->assign(0x1010u, 0u);
                    }
                } else {
                    buf->assign(16u, 0u);
                }
                am_storages_[out_st] = std::move(buf);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, out_st);
                return kResultSuccess;
            }
            if (cmd_id == 104) { // PopInteractiveOutData -> ResultNoDataInChannel
                WriteCmifResponse(tls, 0x480ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 105) { // GetPopOutDataEvent
                if (st.pop_out_ev == 0) st.pop_out_ev = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, st.pop_out_ev);
                return kResultSuccess;
            }
            if (cmd_id == 106) { // GetPopInteractiveOutDataEvent
                if (st.pop_interactive_ev == 0) st.pop_interactive_ev = AllocEventHandle();
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, st.pop_interactive_ev);
                return kResultSuccess;
            }
            if (cmd_id == 120) { // GetLibraryAppletInfo
                const uint32_t info[2] = {st.applet_id, st.mode};
                WriteCmifResponse(tls, kResultSuccess, 0, info, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 160) { // GetIndirectLayerConsumerHandle
                const uint32_t out[2] = {0xdeadbeefu, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 170) { // Unknown170 (FW 22.0.0+ ready/startable event)
                if (st.unknown170_ev == 0) st.unknown170_ev = AllocEventHandle();
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, st.unknown170_ev);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, st.unknown170_ev);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmGraphicsScaleController) {
            if (cmd_id == 10) { // Switch 2 GetCurrentGraphicsScale -> 10 (scale enum 0), 0, 0
                const uint32_t out[3] = {10u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 3, true);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmCommonStateGetter) {
            if (cmd_id == 0) { // GetEventHandle -> 0x50000 (initially signaled for initial focus message!)
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, 0x50000u);
                return kResultSuccess;
            }
            if (cmd_id == 90) { // GetAcquireSleepLockEvent
                if (am_sleep_lock_ev_ == 0u) am_sleep_lock_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_sleep_lock_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 1) { // ReceiveMessage -> 15 (InFocusStateChanged) once, then clear 0x50000 & return ResultNoMessages (0x680)
                if (!am_focus_msg_sent_) {
                    am_focus_msg_sent_ = true;
                    const uint32_t msg[2] = {15u, 0u};
                    WriteCmifResponse(tls, kResultSuccess, 0, msg, 2, true);
                } else {
                    if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, 0x50000u);
                    WriteCmifResponse(tls, 0x680ull, 0, nullptr, 0, true);
                }
                return kResultSuccess;
            }
            if (cmd_id == 5 || cmd_id == 6 || cmd_id == 9) { // OperationMode=1, PerformanceMode=1, FocusState=1
                const uint32_t val[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, val, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 60) { // GetDefaultDisplayResolution
                const uint32_t res[2] = {display_width_, display_height_};
                WriteCmifResponse(tls, kResultSuccess, 0, res, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 61) { // GetDefaultDisplayResolutionChangeEvent -> event copy handle (never signaled)
                if (am_disp_res_change_ev_ == 0u) am_disp_res_change_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_disp_res_change_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 62) { // GetHdcpAuthenticationState -> s32 (1=Authenticated, NOT 1920x1080)
                const uint32_t hdcp[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, hdcp, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 63) { // GetHdcpAuthenticationStateChangeEvent
                if (am_hdcp_ev_ == 0u) am_hdcp_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_hdcp_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 91) { // GetCurrentPerformanceConfiguration
                const uint32_t cfg[2] = {apm_perf_cfg_[1], 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, cfg, 2, true);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmAppletCommonFunctions) {
            if (cmd_id == 40) { // GetDisplayLogicalResolution -> 4441 on Ounce hardware (D03_APPLET)
                const uint32_t zero[2] = {0u, 0u};
                WriteCmifResponse(tls, 4441ull, 0, zero, 2, true);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0u, 0u, 0u, 0u};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmWindowController) {
            if (cmd_id == 1) { // GetAppletResourceUserId -> 1
                const uint32_t aruid[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, aruid, 2, true);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmSelfController) {
            if (cmd_id == 9) { // GetLibraryAppletLaunchableEvent -> signaled event handle
                if (am_launchable_ev_ == 0) am_launchable_ev_ = next_event_handle_++;
                if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, am_launchable_ev_);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_launchable_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 40 || cmd_id == 41) { // CreateManagedDisplayLayer -> layer_id = 1
                const uint32_t layer[2] = {1u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, layer, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 44) { // CreateManagedDisplaySeparableLayer -> {layer_id=1, recording_layer_id=0}
                const uint32_t layers[4] = {1u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, layers, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 0 || cmd_id == 91) { // Exit / GetAccumulatedSuspendedTickChangedEvent
                uint32_t ev = 0u;
                if (cmd_id == 91) {
                    if (am_susp_tick_ev_ == 0u) am_susp_tick_ev_ = next_event_handle_++;
                    ev = am_susp_tick_ev_;
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, ev);
                return kResultSuccess;
            }
            if (cmd_id == 2000) { // Switch 2 GetNx2GraphicsSystemSession -> raw copy handle (TIPC nx2:gsv)
                const uint32_t h = AllocHandle(ServiceKind::Nx2Gsv);
                if (h != 0) {
                    handle_is_domain_[h - 0x10000u] = false;
                    std::memcpy(handle_name_[h - 0x10000u], "nx2:gsv", 8);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, h);
                return kResultSuccess;
            }
            const uint32_t zero[2] = {0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 2, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmAppFunctions) {
            if (cmd_id == 1) { // PopLaunchParameter(LaunchParameterKind: 1=UserChannel, 2=AccountPreselectedUser)
                const uint32_t kind = args[0];
                if (kind != 2u || am_preselected_user_popped_) {
                    platform::Log("am: PopLaunchParameter(kind=%u) -> ResultNoDataInChannel", kind);
                    WriteCmifResponse(tls, 0x480ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                am_preselected_user_popped_ = true;
                struct PreselectedUserParam {
                    uint32_t magic;
                    uint32_t is_account_selected;
                    uint32_t uid[4];
                    uint8_t pad[0x70];
                };
                PreselectedUserParam param{};
                param.magic = 0xC79497CAu;
                param.is_account_selected = 1u;
                param.uid[0] = 0x4D415249u;
                param.uid[1] = 0x41434849u;
                param.uid[2] = 1u;
                param.uid[3] = 0u;
                const uint32_t st_id = AllocDomainObj(DomainObjKind::AmStorage);
                if (st_id < 2u || st_id >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                auto buf = std::make_shared<std::vector<uint8_t>>(sizeof(param), 0u);
                std::memcpy(buf->data(), &param, sizeof(param));
                am_storages_[st_id] = std::move(buf);
                platform::Log("am: PopLaunchParameter(kind=%u) -> PreselectedUser obj=%u", kind, st_id);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, st_id);
                return kResultSuccess;
            }
            if (cmd_id == 123) { // GetPreviousProgramIndex -> -1 (not launched from another program)
                const uint32_t neg1[2] = {0xFFFFFFFFu, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, neg1, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 21) { // GetDesiredLanguage
                const uint64_t code = ResolveDesiredLanguageCode(supported_languages_, system_language_);
                const uint32_t lang[2] = {static_cast<uint32_t>(code & 0xFFFFFFFFull),
                                          static_cast<uint32_t>(code >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, lang, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 23) { // GetDisplayVersion -> DisplayVersion (16-byte NUL-terminated string)
                uint32_t ver_words[4]{};
                const std::string& v = display_version_.empty() ? std::string("1.0.0") : display_version_;
                const size_t n = std::min<size_t>(v.size(), 15u);
                std::memcpy(ver_words, v.data(), n);
                static std::atomic<uint32_t> s_disp_ver_logs{0u};
                if (s_disp_ver_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
                    platform::Log("am: GetDisplayVersion -> \"%s\"", reinterpret_cast<const char*>(ver_words));
                }
                WriteCmifResponse(tls, kResultSuccess, 0, ver_words, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 27) { // CreateCacheStorage -> (target_media=1 NAND, required_size=0)
                const uint32_t out[4] = {1u, 0u, 0u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 28) { // GetSaveDataSizeMax -> (max_normal_size, max_journal_size)
                const uint32_t out[4] = {0x0FFFFFFFu, 0u, 0x0FFFFFFFu, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 29) { // GetCacheStorageMax -> (index_max=1, max_data_and_journal_size=64MiB)
                const uint32_t out[4] = {1u, 0u, 0x4000000u, 0u};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 4, true);
                return kResultSuccess;
            }
            if (cmd_id == 37) { // GetLimitedApplicationLicenseUpgradableEvent
                if (am_license_upgrade_ev_ == 0u) am_license_upgrade_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_license_upgrade_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 130) { // GetGpuErrorDetectedSystemEvent -> copy event handle
                if (am_gpu_err_ev_ == 0u) am_gpu_err_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_gpu_err_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 140) { // GetFriendInvitationStorageChannelEvent
                if (am_friend_invite_ev_ == 0u) am_friend_invite_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_friend_invite_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 141 || cmd_id == 151) { // TryPopFrom{FriendInvitation,Notification}StorageChannel -> ResultNoDataInChannel
                WriteCmifResponse(tls, 0x480ull, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 150) { // GetNotificationStorageChannelEvent
                if (am_notif_channel_ev_ == 0u) am_notif_channel_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_notif_channel_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 160) { // GetHealthWarningDisappearedSystemEvent (already disappeared -> signaled)
                if (am_health_warning_ev_ == 0u) {
                    am_health_warning_ev_ = next_event_handle_++;
                    if (signal_event_fn_) signal_event_fn_(signal_event_ctx_, am_health_warning_ev_);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_health_warning_ev_);
                return kResultSuccess;
            }
            if (cmd_id == 22) { // SetTerminateResult
                const uint32_t term_res = args[0];
                platform::Log("am: SetTerminateResult(0x%08x mod=%u desc=%u)",
                              term_res, term_res & 0x1ffu, term_res >> 9);
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 210) { // GetOperationModeRefreshEvent
                if (am_op_mode_refresh_ev_ == 0u) am_op_mode_refresh_ev_ = next_event_handle_++;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, 0, am_op_mode_refresh_ev_);
                return kResultSuccess;
            }
            const uint32_t zero[4] = {0, 0, 0, 0};
            WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmStorage) {
            if (cmd_id == 0 || cmd_id == 1) { // IStorage::Open / OpenTransferStorage -> IStorageAccessor
                const uint32_t acc_id = AllocDomainObj(DomainObjKind::AmStorageAccessor);
                if (acc_id < 2u || acc_id >= kMaxDomainObjs) {
                    WriteCmifResponse(tls, 0x3E8002ull, 0, nullptr, 0, true);
                    return kResultSuccess;
                }
                auto it = am_storages_.find(in_dom_obj_id);
                if (it != am_storages_.end()) am_storages_[acc_id] = it->second;
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true, acc_id);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        if (dom_kind == DomainObjKind::AmStorageAccessor) {
            auto it = am_storages_.find(in_dom_obj_id);
            const std::shared_ptr<std::vector<uint8_t>> buf =
                (it != am_storages_.end()) ? it->second : nullptr;
            if (cmd_id == 0) { // GetSize
                const uint64_t sz = buf ? static_cast<uint64_t>(buf->size()) : 0ull;
                const uint32_t out[2] = {static_cast<uint32_t>(sz & 0xFFFFFFFFu), static_cast<uint32_t>(sz >> 32)};
                WriteCmifResponse(tls, kResultSuccess, 0, out, 2, true);
                return kResultSuccess;
            }
            if (cmd_id == 10) { // Write(InBuffer<AutoSelect>, s64 offset)
                const uint64_t ofs = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t a_start = dw + num_x * 2u;
                uint64_t src_addr = 0, src_sz = 0;
                if (num_a > 0) {
                    const uint32_t w0 = tls[a_start], w1 = tls[a_start + 1], w2 = tls[a_start + 2];
                    src_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    src_addr = static_cast<uint64_t>(w1) |
                               (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((src_addr == 0 || src_sz == 0) && num_x > 0) {
                    const uint32_t w0 = tls[dw], w1 = tls[dw + 1];
                    src_sz = (w0 >> 16) & 0xFFFFu;
                    src_addr = static_cast<uint64_t>(w1) |
                               (static_cast<uint64_t>((w0 >> 12) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w0 >> 6) & 0x7u) << 36);
                }
                if (buf && src_addr != 0 && src_sz > 0 && ofs < buf->size()) {
                    const size_t avail = buf->size() - static_cast<size_t>(ofs);
                    const size_t n = src_sz < avail ? static_cast<size_t>(src_sz) : avail;
                    std::memcpy(buf->data() + ofs, fastmem_base_ + src_addr, n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            if (cmd_id == 11) { // Read(OutBuffer<AutoSelect>, s64 offset)
                const uint64_t ofs = static_cast<uint64_t>(args[0]) | (static_cast<uint64_t>(args[1]) << 32);
                const uint32_t num_x = (tls[0] >> 16) & 0xFu;
                const uint32_t num_a = (tls[0] >> 20) & 0xFu;
                const uint32_t num_b = (tls[0] >> 24) & 0xFu;
                uint32_t dw = 2;
                if ((tls[1] >> 31) & 1u) {
                    const uint32_t sh = tls[dw++];
                    if (sh & 1u) dw += 2;
                    dw += ((sh >> 1) & 0xFu) + ((sh >> 5) & 0xFu);
                }
                const uint32_t b_start = dw + num_x * 2u + num_a * 3u;
                const uint32_t num_w = (tls[0] >> 28) & 0xFu;
                const uint32_t raw_words = tls[1] & 0x3FFu;
                const uint32_t c_flags = (tls[1] >> 10) & 0xFu;
                const uint32_t num_c = (c_flags == 2u) ? 1u : ((c_flags >= 3u) ? (c_flags - 2u) : 0u);
                const uint32_t c_start = b_start + num_b * 3u + num_w * 3u + raw_words;
                uint64_t dst_addr = 0, dst_sz = 0;
                if (num_b > 0) {
                    const uint32_t w0 = tls[b_start], w1 = tls[b_start + 1], w2 = tls[b_start + 2];
                    dst_sz = static_cast<uint64_t>(w0) | (static_cast<uint64_t>((w2 >> 24) & 0xFu) << 32);
                    dst_addr = static_cast<uint64_t>(w1) |
                               (static_cast<uint64_t>((w2 >> 28) & 0xFu) << 32) |
                               (static_cast<uint64_t>((w2 >> 2) & 0x7u) << 36);
                }
                if ((dst_addr == 0 || dst_sz == 0) && num_c > 0) {
                    const uint32_t w0 = tls[c_start], w1 = tls[c_start + 1];
                    dst_addr = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1 & 0xFFFFu) << 32);
                    dst_sz = (w1 >> 16) & 0xFFFFu;
                }
                if (buf && dst_addr != 0 && dst_sz > 0 && ofs < buf->size()) {
                    const size_t avail = buf->size() - static_cast<size_t>(ofs);
                    const size_t n = dst_sz < avail ? static_cast<size_t>(dst_sz) : avail;
                    std::memcpy(fastmem_base_ + dst_addr, buf->data() + ofs, n);
                    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst_addr, n);
                }
                WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
                return kResultSuccess;
            }
            WriteCmifResponse(tls, kResultSuccess, 0, nullptr, 0, true);
            return kResultSuccess;
        }
        const uint32_t zero[4] = {0, 0, 0, 0};
        WriteCmifResponse(tls, kResultSuccess, 0, zero, 4, true);
        return kResultSuccess;
}

} // namespace mariachii::kernel
