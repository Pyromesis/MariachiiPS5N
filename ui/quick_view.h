// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/quick_store.h"
#include <array>
#include <vector>

namespace mariachii::ui::sol {

// Uses the launcher's vacant art slots only between paused ownership transfers.
class View {
public:
    bool Open(UiRenderer& renderer, UiBitmap clean, std::string title);
    void Frame(UiRenderer& renderer, UiBitmap clean, bool new_background = true);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    bool InstallLoop(UiRenderer& renderer, std::vector<UiBitmap> frames);
#endif
    void Thumbnail(UiRenderer& renderer, int index, const UiBitmap& image);
    void Draw(UiRenderer& renderer, const Menu& menu, const Store& store);
    void Close(UiRenderer& renderer);
    const UiBitmap& Original() const { return clean_; }
    UiBitmap PictureFor(const Menu& menu) const;
    void Flash(uint64_t time) { flash_ = time; }

private:
    void Sync(UiRenderer& renderer, const Menu& menu, const Store& store);
#if defined(MARIACHII_TESTER_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    bool loop_loaded_ = false;
    std::vector<UiBitmap> loop_frames_;
    int loop_shown_ = -1;
    int loop_slot_ = -1;
    float flicker_ = float(Menu::kFlickerFrames);
    void ClearLoop(UiRenderer& renderer);
#endif
    std::string title_;
    UiBitmap clean_, filtered_;
    Filter filter_{};
    uint64_t updated_ = 0, flash_ = 0, newest_ = 0, viewed_ = 0;
    int gallery_page_ = -1, count_ = -1;
    float yaw_ = 0, pitch_ = 0, rumble_ = 60, gyro_ = 100, zoom_ = 100;
    std::array<uint64_t, kSlots + 1> slot_revisions_{};
};

} // namespace mariachii::ui::sol
