// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// A write of the GPU's work, as the back came to it.
struct LateWrite {
    u64 begin{};
    u64 end{};
    s64 time_ns{}; ///< 0: none
    bool dispatch{};
};

struct LatePage {
    u64 address{};
    u64 read_frame{};
    u64 write_frame{};
    u32 writes{};                      ///< In write_frame
    size_t next{};                     ///< In recent
    std::array<LateWrite, 8> recent{}; ///< The last ones, of any frame

    /// The last write to [begin, end) still known.
    [[nodiscard]] LateWrite LastWrite(u64 begin, u64 end) const noexcept {
        LateWrite last{};
        for (const LateWrite& write : recent) {
            if (write.begin < end && write.end > begin && write.time_ns > last.time_ns) {
                last = write;
            }
        }
        return last;
    }
};

/// EDEN_NX2_SLOW_FRAME_MS: the pages whose copy back a guest CPU read had to wait for
/// (BufferCache::WaitForCopyBack), and what the GPU's work last wrote in them.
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

    void NoteWrite(const LateWrite& write, u64 frame) {
        for (LatePage& page : pages) {
            if (page.address >= write.end || page.address + PageBytes <= write.begin) {
                continue;
            }
            if (page.write_frame != frame) {
                page.writes = 0;
                page.write_frame = frame;
            }
            ++page.writes;
            page.recent[page.next] = write;
            page.next = (page.next + 1) % page.recent.size();
        }
    }

private:
    std::vector<LatePage> pages;
};

} // namespace VideoCommon
