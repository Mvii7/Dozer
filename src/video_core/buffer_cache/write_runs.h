// SPDX-FileCopyrightText: Copyright 2026 Dozer Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <tuple>
#include <utility>

#include "common/common_types.h"

namespace VideoCommon {

/// EDEN_NX2_WRITE_RUNS: which pages of a region the game rewrites together. A guest write to a
/// protected page takes a fault and a protection change, and so does protecting it again for the
/// next upload; games rewrite whole runs of pages each frame. Pages opened in the same frame last
/// time are taken to be such a run. Only a real fault lets a page be opened with its neighbours,
/// and only a few times, so one the game no longer writes drops out.
template <size_t NumPages>
class WriteRuns {
public:
    static constexpr size_t MaxPages = 64;

    /// The game writes protected page `page`: the pages [first, end) to open for it.
    /// `can_open(page)`: protected, and without newer data on the GPU.
    template <typename CanOpen>
    std::pair<size_t, size_t> Open(size_t page, u64 frame, CanOpen&& can_open) {
        const u16 now = static_cast<u16>(frame % 0xffff + 1);
        const u16 last = opened[page];
        opened[page] = now;
        // Not the same for all pages of a run, so they don't all fault again in one frame.
        credits[page] = static_cast<u8>(8 + (page * 7) % 16);
        size_t first = page;
        size_t end = page + 1;
        // Opened before in this frame: its run is still in use, leave the rest protected.
        if (last == 0 || last == now) {
            return {first, end};
        }
        const auto take = [&](size_t other) { return Take(other, last, now, can_open); };
        while (end < NumPages && end - first < MaxPages && take(end)) {
            ++end;
        }
        while (first > 0 && end - first < MaxPages && take(first - 1)) {
            --first;
        }
        return {first, end};
    }

    /// EDEN_NX2_OPEN_GAPS: Open, and the runs opened in the same frame last time that lie at most
    /// `max_gap` other pages apart. `func(first, end)` for each run, the page's own first.
    template <typename CanOpen, typename Func>
    void OpenOverGaps(size_t page, u64 frame, size_t max_gap, CanOpen&& can_open, Func&& func) {
        const u16 last = opened[page];
        const auto [first, end] = Open(page, frame, can_open);
        func(first, end);
        const u16 now = opened[page];
        if (last == 0 || last == now) {
            return;
        }
        const auto take = [&](size_t other) { return Take(other, last, now, can_open); };
        const size_t upper = (std::min)(NumPages, end + MaxPages);
        for (size_t at = end, gap = 0; at < upper && gap <= max_gap;) {
            const size_t run = at;
            while (at < upper && take(at)) {
                ++at;
            }
            if (at != run) {
                func(run, at);
                gap = 0;
            } else {
                ++at;
                ++gap;
            }
        }
        const size_t lower = first > MaxPages ? first - MaxPages : 0;
        for (size_t at = first, gap = 0; at > lower && gap <= max_gap;) {
            const size_t run_end = at;
            while (at > lower && take(at - 1)) {
                --at;
            }
            if (at != run_end) {
                func(at, run_end);
                gap = 0;
            } else {
                --at;
                ++gap;
            }
        }
    }

    /// Pages [first, end) are about to be uploaded: them and the rest of their run.
    /// `is_written(page)`: open and not uploaded since.
    template <typename IsWritten>
    [[nodiscard]] std::pair<size_t, size_t> Upload(size_t first, size_t end,
                                                   IsWritten&& is_written) const {
        const u16 last_frame = is_written(end - 1) ? opened[end - 1] : u16{0};
        const u16 first_frame = is_written(first) ? opened[first] : u16{0};
        for (size_t left = MaxPages; last_frame != 0 && left != 0 && end < NumPages &&
                                     opened[end] == last_frame && is_written(end);
             --left) {
            ++end;
        }
        for (size_t left = MaxPages; first_frame != 0 && left != 0 && first > 0 &&
                                     opened[first - 1] == first_frame && is_written(first - 1);
             --left) {
            --first;
        }
        return {first, end};
    }

    /// EDEN_NX2_RUN_GAPS: Upload, going on over at most `max_gap` pages in a row that the game
    /// did not write (`is_clean(page)`: protected, nothing to upload) to pages it opened in the
    /// same frame.
    template <typename IsWritten, typename IsClean>
    [[nodiscard]] std::pair<size_t, size_t> UploadOverGaps(size_t first, size_t end, size_t max_gap,
                                                           IsWritten&& is_written,
                                                           IsClean&& is_clean) const {
        const u16 last_frame = is_written(end - 1) ? opened[end - 1] : u16{0};
        const u16 first_frame = is_written(first) ? opened[first] : u16{0};
        std::tie(first, end) = Upload(first, end, is_written);
        if (last_frame != 0) {
            const size_t limit = (std::min)(NumPages, end + MaxPages);
            for (size_t page = end, gap = 0; page < limit && gap <= max_gap; ++page) {
                if (is_written(page) && opened[page] == last_frame) {
                    end = page + 1;
                    gap = 0;
                } else if (is_clean(page)) {
                    ++gap;
                } else {
                    break;
                }
            }
        }
        if (first_frame != 0) {
            const size_t limit = first > MaxPages ? first - MaxPages : 0;
            for (size_t page = first, gap = 0; page > limit && gap <= max_gap; --page) {
                if (is_written(page - 1) && opened[page - 1] == first_frame) {
                    first = page - 1;
                    gap = 0;
                } else if (is_clean(page - 1)) {
                    ++gap;
                } else {
                    break;
                }
            }
        }
        return {first, end};
    }

private:
    /// Opens `other` too if it was opened together with the written page last time.
    template <typename CanOpen>
    bool Take(size_t other, u16 last, u16 now, CanOpen&& can_open) {
        if (opened[other] != last || credits[other] == 0 || !can_open(other)) {
            return false;
        }
        opened[other] = now;
        --credits[other];
        return true;
    }

    std::array<u16, NumPages> opened{}; ///< The frame it was opened in, 0: never
    std::array<u8, NumPages> credits{}; ///< Times it may still be opened without a fault
};

} // namespace VideoCommon
