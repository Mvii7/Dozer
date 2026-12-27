// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// EDEN_NX2_SKIP_EMPTY_INDIRECT: the pages that hold indirect draw records the GPU writes, and
/// which of them have a private host copy with every GPU write so far in it. The copies never
/// reach guest memory. The owner of the buffer cache keeps it, under the cache's lock.
class Nx2IndirectRecords {
public:
    static constexpr u64 PageSize = 4096;
    static constexpr size_t MaxPages = 512;
    static constexpr u32 NumSlots = 8; ///< Host buffers of MaxPages pages each
    static constexpr u32 MaxCopiesPerFrame = 16;
    static constexpr u64 IdleFrames = 120;

    struct Page {
        u64 page{};
        u64 last_use{};
        u32 slot{};
        u32 offset{}; ///< Bytes into the slot
        bool copied{};
    };

    /// A draw reads its record at `address`. Learns the page; the page's copy, if it has one.
    [[nodiscard]] std::optional<Page> Use(u64 address, bool& known) {
        const u64 page = address & ~(PageSize - 1);
        auto it = Find(page);
        known = it != pages.end() && it->page == page;
        if (!known) {
            if (pages.size() < MaxPages) {
                pages.insert(it, Page{.page = page, .last_use = frame});
                ++stale;
            }
            return std::nullopt;
        }
        it->last_use = frame;
        return it->copied ? std::optional{*it} : std::nullopt;
    }

    /// The bytes changed: copies of them are out of date.
    void OnWrite(u64 address, u64 size) {
        if (stale == pages.size() || size == 0) {
            return;
        }
        const u64 end = address + size;
        for (auto it = Find(address & ~(PageSize - 1)); it != pages.end() && it->page < end; ++it) {
            Drop(*it);
        }
    }

    /// Something was written at an address nobody knows.
    void OnUnknownWrite() {
        for (Page& page : pages) {
            Drop(page);
        }
    }

    /// Compute work ran: what it wrote may be records.
    void OnDispatch() {
        dispatched = true;
    }

    [[nodiscard]] bool CopyDue() const {
        return dispatched && stale != 0 && copies_this_frame < MaxCopiesPerFrame;
    }

    /// No copy before the next dispatch.
    void SkipCopy() {
        dispatched = false;
    }

    /// The slot the next copy goes into.
    [[nodiscard]] u32 NextSlot() const {
        return next_slot;
    }

    /// Starts a copy into NextSlot(), whose earlier copies end. Returns the pages to copy, in
    /// order; SetCopied tells which were.
    [[nodiscard]] std::vector<u64> BeginCopy() {
        std::vector<u64> wanted;
        for (Page& page : pages) {
            if (page.slot == next_slot) {
                Drop(page);
            }
            if (!page.copied) {
                wanted.push_back(page.page);
            }
        }
        copy_slot = next_slot;
        next_slot = (next_slot + 1) % NumSlots;
        dispatched = false;
        ++copies_this_frame;
        return wanted;
    }

    void SetCopied(u64 page, u32 offset) {
        const auto it = Find(page);
        if (it == pages.end() || it->page != page || it->copied) {
            return;
        }
        it->slot = copy_slot;
        it->offset = offset;
        it->copied = true;
        --stale;
    }

    /// Forgets pages no draw read lately.
    void TickFrame() {
        ++frame;
        copies_this_frame = 0;
        if (frame % IdleFrames != 0) {
            return;
        }
        std::erase_if(pages, [this](const Page& page) {
            const bool idle = page.last_use + IdleFrames < frame;
            stale -= idle && !page.copied ? 1 : 0;
            return idle;
        });
    }

    [[nodiscard]] size_t Size() const {
        return pages.size();
    }

private:
    std::vector<Page>::iterator Find(u64 page) {
        return std::ranges::lower_bound(pages, page, {}, &Page::page);
    }

    void Drop(Page& page) {
        stale += page.copied ? 1 : 0;
        page.copied = false;
    }

    std::vector<Page> pages; ///< Sorted by page
    size_t stale{};          ///< Pages without a copy
    u64 frame{};
    u32 next_slot{};
    u32 copy_slot{};
    u32 copies_this_frame{};
    bool dispatched{};
};

} // namespace VideoCommon
