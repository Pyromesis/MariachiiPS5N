// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/software_keyboard.h"
#include "ui/pad_map.h"

#include <cstdio>
#include <cstring>

using namespace mariachii;
using Keys = ui::JardinKeyboard;
using Action = Keys::Action;
using Applet = kernel::SoftwareKeyboard;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "keyboard:%d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    constexpr uint32_t cross = 0x4000, shift = 0x100, done = 0x200, circle = 0x2000, erase = 0x8000;
    auto pad = platform::NeutralPadSample();
    uint64_t now = 0;
    Keys k;
    auto input = [&](uint32_t buttons) {
        pad.buttons = buttons;
        return k.Update(pad, now += 16'666'667);
    };
    auto key = [&](uint32_t buttons) {
        auto action = input(buttons);
        input(0);
        return action;
    };
    k.Open(now);
    CHECK(key(circle) == Action::None && k.text.empty()); // held on open
    key(shift);
    CHECK(k.shift == Keys::Shift::Once);
    CHECK(key(circle) == Action::Changed && k.text == u"Q" && k.shift == Keys::Shift::Off);
    key(shift);
    key(shift);
    key(circle);
    key(circle);
    CHECK(k.text == u"QQQ" && k.shift == Keys::Shift::Locked);
    key(shift);
    key(circle);
    CHECK(k.text == u"QQQq" && k.shift == Keys::Shift::Off);
    k.disabled = 0x142; // user name, numbers and spaces
    CHECK(!k.Enabled(0) && !k.Enabled(29) && !k.Enabled(Keys::SpaceKey) && k.Enabled(10));
    k.disabled = 0;
    CHECK(key(4) == Action::None);
    k.allow_return = true;
    CHECK(key(4) == Action::Changed && k.text.back() == u'\n');
    k.allow_delete = false;
    CHECK(key(erase) == Action::None && k.text.back() == u'\n');
    k.allow_delete = true;
    k.minimum = 2;
    k.maximum = 3;
    k.SetText(u"A🌸B", SIZE_MAX);
    CHECK(k.text == u"A🌸" && k.cursor == 3 && ui::KeyboardUtf8(k.text) == "A🌸");
    k.SetCursor(2);
    CHECK(k.cursor == 1);
    k.SetCursor(SIZE_MAX);
    CHECK(key(circle) == Action::None && key(erase) == Action::Changed && k.text == u"A");
    CHECK(key(done) == Action::None);
    k.utf8_capacity = 4;
    k.SetText(u"éñ", SIZE_MAX);
    CHECK(k.text == u"é");
    CHECK(key(circle) == Action::Changed && key(circle) == Action::None && k.text == u"éq");
    CHECK(key(done) == Action::Submit);
    k.utf8_capacity = 0;
    k.maximum = 500;
    k.SetText(std::u16string(501, u'À'), SIZE_MAX);
    CHECK(k.text.size() == 500 && k.cursor == 500 && key(circle) == Action::None);
    k.SetText({}, 0);
    k.numeric = true;
    k.Open(now);
    input(0);
    CHECK(!k.Enabled(9) && !k.Enabled(11) && !k.Enabled(Keys::PageKey));
    key(0x10); // wrap to functions
    key(0x10); // optional symbol absent, select zero
    CHECK(k.focus == 10 && key(circle) == Action::Changed && k.text == u"0");
    k.left_symbol = u'+';
    key(0x80);
    CHECK(key(circle) == Action::Changed && k.text == u"0+");

    // A and B can be assigned independently, including to repeatable keys.
    using Map = ui::PadMap;
    using Shortcut = Keys::Shortcut;
    for (unsigned a = 0; a < 16; ++a) {
        for (unsigned b = 0; b < 16; ++b) {
            if (a == b) continue;
            Map bindings;
            bindings.Assign(a, 1);
            bindings.Assign(b, 0);
            k = {};
            k.Bind(bindings);
            k.Open(now);
            CHECK(k.Source(Shortcut::Select) == a && k.Source(Shortcut::Back) == b);
            CHECK(key(Map::masks[a]) == Action::None && k.text.empty()); // held on entry
            CHECK(input(Map::masks[a]) == Action::Changed && k.text == u"q");
            now += 500'000'000;
            CHECK(input(Map::masks[a]) == Action::None && k.text == u"q" && k.focus == 10);
            input(0);
            CHECK(key(Map::masks[b]) == Action::Cancel && k.text == u"q");
            k.allow_cancel = false;
            CHECK(key(Map::masks[b]) == Action::None && k.warning_ns && k.text == u"q");
            k.ShowPrompt(Keys::Prompt::Confirm, u"OK?");
            input(0);
            CHECK(key(Map::masks[b]) == Action::None && k.prompt == Keys::Prompt::Editing);
            k.ShowPrompt(Keys::Prompt::Confirm, u"OK?");
            input(0);
            CHECK(key(Map::masks[a]) == Action::Confirm);
            k.ShowPrompt(Keys::Prompt::Error, u"Retry");
            input(0);
            CHECK(key(Map::masks[a]) == Action::None && k.prompt == Keys::Prompt::Editing);
            // The controls shown in the shortcut strip must still work.
            CHECK(key(Map::masks[k.Source(Shortcut::Delete)]) == Action::Changed && k.text.empty());
            CHECK(key(Map::masks[k.Source(Shortcut::Space)]) == Action::Changed && k.text == u" ");
            CHECK(key(Map::masks[k.Source(Shortcut::Shift)]) == Action::None && k.shift == Keys::Shift::Once);
            CHECK(key(Map::masks[k.Source(Shortcut::Done)]) == Action::Submit);
        }
    }
    for (unsigned i : {6u, 7u, 8u, 12u, 13u, 14u, 15u}) {
        for (unsigned action : {0u, 1u}) {
            Map bindings;
            bindings.Assign(i, action);
            k = {};
            k.Bind(bindings);
            k.Open(now);
            input(0);
            const auto expected = action == 1 ? Action::Changed : Action::Cancel;
            if (i >= 12) {
                pad.left_x = 255;
                CHECK(input(0) == Action::None && k.focus == 11 && k.text.empty());
                pad.left_x = 128;
                input(0);
            } else if (i == 8) {
                CHECK(key(Map::touch) == expected);
            } else {
                auto& trigger = i == 6 ? pad.l2 : pad.r2;
                trigger = 65;
                CHECK(input(0) == expected);
                CHECK(input(Map::masks[i]) == Action::None);
                trigger = 0;
                input(0);
            }
        }
    }

    Applet applet;
    auto storage = [](size_t n) { return std::make_shared<std::vector<uint8_t>>(n); };
    auto call = [&](const Applet::Channel& session, unsigned command, Applet::Storage data = {}) {
        return applet.Command(session, command, data, ++now);
    };
    auto full = applet.Create(0, {}, {});
    auto settings = storage(0x4c8);
    (*settings)[0x3ac] = 2;
    (*settings)[0x3b4] = 1; // password field
    (*settings)[0x3c4] = 3;
    (*settings)[0x3d0] = 1;
    (*settings)[0x4b5] = 1;
    auto initial = storage(6);
    std::memcpy(initial->data(), u"A🌸", 6);
    call(full, 100, storage(0x20));
    call(full, 100, settings);
    call(full, 100, initial);
    call(full, 10);
    CHECK(applet.Snapshot(k) && k.password && k.text == u"*" && !k.allow_cancel);
    auto tap = [&](uint32_t b) {
        pad.buttons = b;
        applet.Capture(pad, ++now);
        pad.buttons = 0;
        applet.Capture(pad, ++now);
    };
    tap(0);
    tap(cross);
    CHECK(applet.Visible());
    tap(done);
    const auto pending = call(full, 104).storage;
    CHECK(pending && (*pending)[8] == 'A' && (*pending)[10] == 0);
    auto silent = storage(4);
    (*silent)[0] = 3;
    call(full, 103, silent);
    CHECK(applet.Snapshot(k) && k.text == u"*" && k.prompt == Keys::Prompt::Editing);
    auto second = applet.Create(0, {}, {});
    call(second, 10);
    auto cancelled = call(second, 101).storage;
    CHECK(cancelled && cancelled->front() == 1 && applet.Visible());
    applet.Close(full);
    CHECK(!applet.Visible() && !applet.Snapshot(k));
    tap(0);
    CHECK(!applet.HasFocus());
    auto truncated = applet.Create(0, {}, {});
    call(truncated, 100, storage(0x20));
    call(truncated, 100, storage(0x22));
    call(truncated, 10);
    auto result = call(truncated, 101).storage;
    CHECK(result && result->size() == 0x7d8 && result->front() && !call(truncated, 101).storage);

    auto make_common_args = [&](uint32_t lib_ver) {
        auto c = storage(0x20);
        std::memcpy(c->data() + 8, &lib_ver, sizeof(lib_ver));
        return c;
    };

    // Switch 2 0x160012 (SwkbdConfigNative, 0x530B) reads use_utf8 from offset 0x3AA.
    // Case A: use_utf8 = 1 -> UTF-8 output.
    {
        auto nx2_utf8 = applet.Create(0, {}, {});
        auto cfg530 = storage(0x530);
        (*cfg530)[0x3aa] = 1u;
        (*cfg530)[0x3bd] = 0u;
        (*cfg530)[0x3c0] = 3u; // nx2 initial text length = 3 UTF-16 code units
        auto init_utf16 = storage(8);
        std::memcpy(init_utf16->data(), u"Hi!", 6);
        call(nx2_utf8, 100, make_common_args(0x160012u));
        call(nx2_utf8, 100, cfg530);
        call(nx2_utf8, 100, init_utf16);
        call(nx2_utf8, 10);
        CHECK(applet.Snapshot(k) && k.text == u"Hi!");
        tap(0);
        tap(done);
        auto nx2_out = call(nx2_utf8, 101).storage;
        CHECK(nx2_out && nx2_out->size() >= 8u && (*nx2_out)[0] == 0u &&
              std::memcmp(nx2_out->data() + 4, "Hi!\0", 4) == 0);
        applet.Close(nx2_utf8);
    }

    // Case B: Switch 2 0x160012 (0x530B) with use_utf8 = 0 + use_text_check = 1 at 0x48D
    // must send UTF-16 text-check requests, decode UTF-16 error messages, and output UTF-16.
    {
        auto nx2_utf16 = applet.Create(0, {}, {});
        auto cfg530 = storage(0x530);
        (*cfg530)[0x3aa] = 0u; // UTF-16
        (*cfg530)[0x3c0] = 4u; // initial text length = 4 UTF-16 code units
        (*cfg530)[0x48d] = 1u; // use_text_check
        auto init_utf16 = storage(10);
        std::memcpy(init_utf16->data(), u"test", 8);
        call(nx2_utf16, 100, make_common_args(0x160012u));
        call(nx2_utf16, 100, cfg530);
        call(nx2_utf16, 100, init_utf16);
        call(nx2_utf16, 10);
        CHECK(applet.Snapshot(k) && k.text == u"test");
        tap(0);
        tap(done);
        auto req = call(nx2_utf16, 104).storage;
        uint64_t req_sz = 0;
        CHECK(req && req->size() >= 18u);
        std::memcpy(&req_sz, req->data(), sizeof(req_sz));
        CHECK(req_sz == 10u && std::memcmp(req->data() + 8, u"test\0", 10) == 0);
        auto err_verdict = storage(4 + 64);
        (*err_verdict)[0] = 1u; // Failure
        std::memcpy(err_verdict->data() + 4, u"Invalid name", 26);
        call(nx2_utf16, 103, err_verdict);
        CHECK(applet.Snapshot(k) && k.prompt == Keys::Prompt::Error && k.message == u"Invalid name");
        tap(0);
        tap(circle); // dismiss error
        CHECK(applet.Snapshot(k) && k.prompt == Keys::Prompt::Editing);
        tap(0);
        tap(done);
        auto req2 = call(nx2_utf16, 104).storage;
        CHECK(req2 != nullptr);
        auto ok_verdict = storage(4);
        (*ok_verdict)[0] = 0u; // Success
        call(nx2_utf16, 103, ok_verdict);
        auto out16 = call(nx2_utf16, 101).storage;
        CHECK(out16 && out16->size() >= 14u && (*out16)[0] == 0u &&
              std::memcmp(out16->data() + 4, u"test\0", 10) == 0);
        applet.Close(nx2_utf16);
    }

    // Case C: Revision 0x140010 0x530B forces UTF-8 (legacy offsets) even when d[0x3bd] == 0,
    // while 0x140010 0x4C8B sends UTF-16 text-check requests and reads UTF-8 replies.
    {
        auto rev14_530 = applet.Create(0, {}, {});
        auto cfg = storage(0x530);
        (*cfg)[0x3bd] = 0u;
        (*cfg)[0x3c4] = 3u; // legacy initial_string_length
        auto init_utf16 = storage(8);
        std::memcpy(init_utf16->data(), u"Hi!", 6);
        call(rev14_530, 100, make_common_args(0x140010u));
        call(rev14_530, 100, cfg);
        call(rev14_530, 100, init_utf16);
        call(rev14_530, 10);
        CHECK(applet.Snapshot(k) && k.text == u"Hi!");
        tap(0);
        tap(done);
        auto out = call(rev14_530, 101).storage;
        CHECK(out && out->size() >= 8u && (*out)[0] == 0u &&
              std::memcmp(out->data() + 4, "Hi!\0", 4) == 0);
        applet.Close(rev14_530);
    }
    {
        auto rev14_4c8 = applet.Create(0, {}, {});
        auto cfg = storage(0x4c8);
        (*cfg)[0x3bd] = 1u; // UTF-8 output
        (*cfg)[0x3c4] = 2u; // initial text length
        (*cfg)[0x3d0] = 1u; // use_text_check
        auto init_utf16 = storage(6);
        std::memcpy(init_utf16->data(), u"OK", 4);
        call(rev14_4c8, 100, make_common_args(0x140010u));
        call(rev14_4c8, 100, cfg);
        call(rev14_4c8, 100, init_utf16);
        call(rev14_4c8, 10);
        tap(0);
        tap(done);
        auto req = call(rev14_4c8, 104).storage;
        uint64_t req_sz = 0;
        CHECK(req && req->size() >= 14u);
        std::memcpy(&req_sz, req->data(), sizeof(req_sz));
        CHECK(req_sz == 6u && std::memcmp(req->data() + 8, u"OK\0", 6) == 0); // UTF-16 text-check request
        auto msg = storage(4 + 16);
        (*msg)[0] = 1u;
        std::memcpy(msg->data() + 4, "UTF8 msg", 9);
        call(rev14_4c8, 103, msg);
        CHECK(applet.Snapshot(k) && k.prompt == Keys::Prompt::Error && k.message == u"UTF8 msg");
        applet.Close(rev14_4c8);
    }
    std::puts("Jardin keyboard limits, controller and applet lifetime OK");
}
