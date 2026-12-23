// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

struct LatePage {
    u64 address{};
    u64 read_frame{};
    u64 write_frame{};
    u32 writes{}; ///< In write_frame
    s64 last_write_ns{};
    bool dispatch{}; ///< The last write was a dispatch's
};

/// EDEN_NX2_SLOW_FRAME_MS: the pages whose copy back a guest CPU read had to wait for
/// (BufferCache::WaitForCopyBack), and when the GPU's work last wrote them.
class LatePages {
public:
    static constexpr u64 PageBytes = 4096;
    static constexpr size_t MaxPages = 32;

    [[nodiscard]] bool Empty() const noexcept {
        return pages.empty();
    }

    /// A read waits for the page.
    LatePage NoteRead(u64 address, u64 frame) {
        auto it = std::ranges::find(pages, address, &LatePage::address);
        if (it == pages.end()) {
            if (pages.size() == MaxPages) {
                pages.erase(std::ranges::min_element(pages, {}, &LatePage::read_frame));
            }
            it = pages.insert(pages.end(), LatePage{.address = address});
        }
        it->read_frame = frame;
        return *it;
    }

    void NoteWrite(u64 begin, u64 end, u64 frame, s64 now_ns, bool dispatch) {
        for (LatePage& page : pages) {
            if (page.address >= end || page.address + PageBytes <= begin) {
                continue;
            }
            if (page.write_frame != frame) {
                page.writes = 0;
                page.write_frame = frame;
            }
            ++page.writes;
            page.last_write_ns = now_ns;
            page.dispatch = dispatch;
        }
    }

private:
    std::vector<LatePage> pages;
};

} // namespace VideoCommon
