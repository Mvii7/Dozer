// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <vector>

#include "common/common_types.h"
#include "common/nx2_slow_frame.h"
#include "common/nx2_switch.h"

namespace VideoCommon {

/// The pages whose copy back a guest CPU read had to wait for (BufferCache::WaitForCopyBack), and
/// when the GPU's work of the current frame wrote them.
/// EDEN_NX2_EARLY_COPY_BACK=1: a fence follows the dispatch that writes one for the last time in a
/// frame, so its copy back doesn't wait for the frame's remaining work.
class LatePages {
public:
    static constexpr u64 PageBytes = 4096;
    static constexpr size_t MaxPages = 32;
    /// Frames a page is followed after a read waited for it: once early, no read tells whether the
    /// game still wants it.
    static constexpr u64 KeepFrames = 600;

    struct Page {
        u64 address{};
        u64 read_frame{};
        u64 write_frame{};
        u32 writes{};      ///< In write_frame
        u32 last_writes{}; ///< In the last frame before it that wrote the page
        s64 first_write_ns{};
        s64 last_write_ns{};
        bool dispatch{}; ///< The last write was a dispatch's
    };

    [[nodiscard]] static bool EarlyCopyBack() noexcept {
        static const bool enabled = Common::Nx2SwitchMode("EDEN_NX2_EARLY_COPY_BACK", 0) != 0;
        return enabled;
    }

    [[nodiscard]] bool Empty() const noexcept {
        return pages.empty();
    }

    /// A read waits for the page.
    Page NoteRead(u64 address, u64 frame) {
        auto it = std::ranges::find(pages, address, &Page::address);
        if (it == pages.end()) {
            if (pages.size() == MaxPages) {
                pages.erase(std::ranges::min_element(pages, {}, &Page::read_frame));
            }
            it = pages.insert(pages.end(), Page{.address = address});
        }
        it->read_frame = frame;
        return *it;
    }

    /// The GPU writes [begin, end). Returns whether that is likely a page's last write in the
    /// frame: as many as the last frame had.
    bool NoteWrite(u64 begin, u64 end, u64 frame, bool dispatch) {
        std::erase_if(pages,
                      [&](const Page& page) { return frame > page.read_frame + KeepFrames; });
        bool last = false;
        for (Page& page : pages) {
            if (page.address >= end || page.address + PageBytes <= begin) {
                continue;
            }
            page.last_write_ns = Common::Nx2SlowFrame::NowNs();
            if (page.writes == 0 || page.write_frame != frame) {
                page.last_writes = page.writes;
                page.writes = 0;
                page.write_frame = frame;
                page.first_write_ns = page.last_write_ns;
            }
            ++page.writes;
            page.dispatch = dispatch;
            last |= page.writes == page.last_writes;
        }
        return last;
    }

private:
    std::vector<Page> pages;
};

} // namespace VideoCommon
