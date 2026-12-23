// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <optional>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/nx2_switch.h"

namespace VideoCommon {

namespace Detail {
/// UsageTracker generations, unique over every tracker of the process (0 is none).
inline std::atomic<u64> g_usage_generation{1};
} // namespace Detail

class UsageTracker {
    // PAGE_SHIFT is a macro on FreeBSD
    static constexpr size_t BUFFER_BYTES_PER_BITSHIFT = 6;
    static constexpr size_t BUFFER_PAGE_SHIFT = 6 + BUFFER_BYTES_PER_BITSHIFT;
    static constexpr size_t BUFFER_PAGE_BYTES = 1 << BUFFER_PAGE_SHIFT;
public:
    explicit UsageTracker(size_t size) : generation{NextGeneration()} {
        const size_t num_pages = (size >> BUFFER_PAGE_SHIFT) + 1;
        pages.resize(num_pages, 0ULL);
        touched_begin = num_pages;
    }

    void Reset() noexcept {
        // EDEN_NX2_USAGE_RESET_SKIP (Selevet d8c95fef47): every free buffer is reset each frame
        // (a word per 4 KiB); one nothing was tracked in since the last reset is already clear.
        if (ResetSkipEnabled() && !tracked) {
            return;
        }
        tracked = false;
        if (touched_begin < touched_end) {
            std::fill(pages.data() + touched_begin, pages.data() + touched_end, 0ULL);
        }
        touched_begin = pages.size();
        touched_end = 0;
        recent.fill({~u64{0}, 0});
        full_begin = 0;
        full_end = 0;
        generation = NextGeneration();
    }

    /// What tracked ranges stay valid for (UsageMarkMemo): a value of this tracker alone, new at
    /// each Reset. Between two Resets a range tracked once is tracked: Track only adds bits. A
    /// Reset EDEN_NX2_USAGE_RESET_SKIP skips keeps it: nothing was tracked in it, so no memo
    /// holds it (a memo notes a generation after its Track).
    [[nodiscard]] u64 Generation() const noexcept {
        return generation;
    }

    /// Whether anything was tracked since the last Reset.
    [[nodiscard]] bool Tracked() const noexcept {
        return tracked;
    }

    /// An empty tracker of the same size.
    [[nodiscard]] UsageTracker MakeEmpty() const {
        return UsageTracker{(pages.size() - 1) << BUFFER_PAGE_SHIFT};
    }

    void Track(u64 offset, u64 size) noexcept {
        // Tracking is idempotent until Reset: skip ranges tracked just before. Draws bind the
        // same (often multi-megabyte) storage buffers again and again, and each Track wrote a
        // word per 4 KiB of the range.
        for (const auto& [recent_offset, recent_size] : recent) {
            if (recent_offset == offset && recent_size == size) {
                return;
            }
        }
        tracked = true;
        recent[recent_cursor++ % recent.size()] = {offset, size};
        const size_t page = offset >> BUFFER_PAGE_SHIFT;
        const size_t page_end = (offset + size) >> BUFFER_PAGE_SHIFT;
        if (page_end < page || page_end >= pages.size()) {
            return;
        }
        touched_begin = (std::min)(touched_begin, page);
        touched_end = (std::max)(touched_end, page_end + 1);
        TrackPage(page, offset, size);
        if (page == page_end) {
            return;
        }
        FillPages(page + 1, page_end);
        const size_t offset_end = offset + size;
        const size_t offset_end_page_aligned = Common::AlignDown(offset_end, BUFFER_PAGE_BYTES);
        TrackPage(page_end, offset_end_page_aligned, offset_end - offset_end_page_aligned);
    }

    [[nodiscard]] bool IsUsed(u64 offset, u64 size) const noexcept {
        const size_t page = offset >> BUFFER_PAGE_SHIFT;
        const size_t page_end = (offset + size) >> BUFFER_PAGE_SHIFT;
        if (page_end < page || page_end >= pages.size()) {
            return false;
        }
        if (IsPageUsed(page, offset, size)) {
            return true;
        }
        for (size_t i = page + 1; i < page_end; i++) {
            if (pages[i] != 0) {
                return true;
            }
        }
        const size_t offset_end = offset + size;
        const size_t offset_end_page_aligned = Common::AlignDown(offset_end, BUFFER_PAGE_BYTES);
        return IsPageUsed(page_end, offset_end_page_aligned, offset_end - offset_end_page_aligned);
    }

private:
    static u64 NextGeneration() noexcept {
        return Detail::g_usage_generation.fetch_add(1, std::memory_order_relaxed);
    }

    /// EDEN_NX2_USAGE_RESET_SKIP=0 clears the pages at every Reset, as before.
    static bool ResetSkipEnabled() {
        static Common::Nx2Switch::Cache<bool> cache;
        return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_USAGE_RESET_SKIP");
    }

    /// EDEN_NX2_USAGE_SKIP=0 writes every whole page of a tracked range, as before.
    static bool FullPagesSkipEnabled() {
        static Common::Nx2Switch::Cache<bool> cache;
        return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_USAGE_SKIP");
    }

    /// Sets pages [begin, end) to all ones. Indexed draws track their index buffer from its
    /// start to first + count indices, a range that grows with 'first' when meshes share one
    /// index buffer (each draw wrote a word per 4 KiB of it; ~0.65% of the GPU thread for
    /// direct draws on title 1), and vertex streams track up to their limit. Page bits are only
    /// ever added until Reset, so the pages a previous call set to all ones still are: this
    /// skips the run of them it remembers ([full_begin, full_end)) and writes the rest. The
    /// pages end up the same either way.
    void FillPages(size_t begin, size_t end) noexcept {
        if (begin >= end) {
            return;
        }
        if (!FullPagesSkipEnabled()) {
            std::fill(pages.data() + begin, pages.data() + end, ~u64{0});
            return;
        }
        if (end < full_begin || begin > full_end) {
            // Apart from the remembered run: keep the longer one.
            std::fill(pages.data() + begin, pages.data() + end, ~u64{0});
            if (end - begin > full_end - full_begin) {
                full_begin = begin;
                full_end = end;
            }
            return;
        }
        // Overlapping or touching: write the parts outside the run and join them to it.
        if (begin < full_begin) {
            std::fill(pages.data() + begin, pages.data() + full_begin, ~u64{0});
        }
        if (end > full_end) {
            std::fill(pages.data() + full_end, pages.data() + end, ~u64{0});
        }
        full_begin = (std::min)(begin, full_begin);
        full_end = (std::max)(end, full_end);
    }

    void TrackPage(u64 page, u64 offset, u64 size) noexcept {
        if (size == 0) {
            return;
        }
        const size_t offset_in_page = offset % BUFFER_PAGE_BYTES;
        const size_t first_bit = offset_in_page >> BUFFER_BYTES_PER_BITSHIFT;
        const size_t bytes = std::min<size_t>(size, BUFFER_PAGE_BYTES - offset_in_page);
        const size_t last_bit = (offset_in_page + bytes - 1) >> BUFFER_BYTES_PER_BITSHIFT;
        const size_t num_bits = last_bit - first_bit + 1;
        const size_t mask = ~u64{0} >> (64 - num_bits);
        pages[page] |= (~u64{0} & mask) << first_bit;
    }

    bool IsPageUsed(u64 page, u64 offset, u64 size) const noexcept {
        if (size == 0) {
            return false;
        }
        const size_t offset_in_page = offset % BUFFER_PAGE_BYTES;
        const size_t first_bit = offset_in_page >> BUFFER_BYTES_PER_BITSHIFT;
        const size_t bytes = std::min<size_t>(size, BUFFER_PAGE_BYTES - offset_in_page);
        const size_t last_bit = (offset_in_page + bytes - 1) >> BUFFER_BYTES_PER_BITSHIFT;
        const size_t num_bits = last_bit - first_bit + 1;
        const size_t mask = ~u64{0} >> (64 - num_bits);
        const size_t mask2 = (~u64{0} & mask) << first_bit;
        return (pages[page] & mask2) != 0;
    }

private:
    std::vector<u64> pages;
    /// Ranges tracked last, (offset, size).
    std::array<std::pair<u64, u64>, 4> recent{{{~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0}}};
    size_t recent_cursor{};
    /// Pages [full_begin, full_end) are all ones (FillPages); empty when equal.
    size_t full_begin{};
    size_t full_end{};
    /// Every page with a bit set is in [touched_begin, touched_end), all Reset has to clear.
    size_t touched_begin{};
    size_t touched_end{};
    /// Whether Track ran since the last Reset (EDEN_NX2_USAGE_RESET_SKIP): else the pages, recent
    /// and the full run are as Reset leaves them.
    bool tracked{};
    u64 generation{};
};

/// A buffer's use in this frame and, with EDEN_NX2_UPLOAD_AHEAD, in the frames before it. A buffer
/// used every frame is never free at the frame's end, so without the split its marks were never
/// cleared and each upload to a range used once stayed among the draws, ending their render pass.
class UsageWindows {
public:
    explicit UsageWindows(size_t size) : current{size} {}

    void Track(u64 offset, u64 size) noexcept {
        current.Track(offset, size);
    }

    void Reset() noexcept {
        current.Reset();
        if (before_tick != 0) {
            before->Reset();
            before_tick = 0;
        }
        dropped_tick = 0;
    }

    /// Starts a new frame; `tick` is the open command buffer's. What is marked now may still be in
    /// it. Marks from before the last call are dropped once that command buffer was submitted;
    /// the GPU may still be at it (DroppedTick).
    void NextFrame(u64 tick) {
        if (before_tick != 0) {
            if (tick <= before_tick) {
                return;
            }
            before->Reset();
            dropped_tick = std::exchange(before_tick, 0);
        }
        if (!current.Tracked()) {
            return;
        }
        if (!before) {
            before.emplace(current.MakeEmpty());
        }
        std::swap(current, *before);
        before_tick = tick;
    }

    [[nodiscard]] bool IsUsedThisFrame(u64 offset, u64 size) const noexcept {
        return current.IsUsed(offset, size);
    }

    [[nodiscard]] bool IsUsedBefore(u64 offset, u64 size) const noexcept {
        return before_tick != 0 && before->IsUsed(offset, size);
    }

    /// The last command buffer that may hold a use IsUsedBefore reports.
    [[nodiscard]] u64 BeforeTick() const noexcept {
        return before_tick;
    }

    /// The last command buffer that may hold a use NextFrame dropped, 0 if none or passed.
    [[nodiscard]] u64 DroppedTick() const noexcept {
        return dropped_tick;
    }

    /// The GPU finished command buffer DroppedTick.
    void DroppedPassed() noexcept {
        dropped_tick = 0;
    }

    [[nodiscard]] u64 Generation() const noexcept {
        return current.Generation();
    }

private:
    UsageTracker current;
    std::optional<UsageTracker> before;
    u64 before_tick{}; ///< 0: `before` is empty
    u64 dropped_tick{};
};

/// Back stages, cut c (BufferCache::MarkVertexStreamsUsed): what one vertex stream tracked last,
/// its buffer's slot and that buffer's tracker generation then. The same range of the same
/// buffer in the same generation is tracked already (Track adds bits until Reset, which starts a
/// new generation; a buffer made in a reused slot has a new one too): only its use stamp is
/// left to renew. Every packet of B's marks every stream (geo-markusage-1): ~12 Tracks a draw,
/// most of them over ranges tracked by the draw before.
struct UsageMarkMemo {
    u32 buffer = ~u32{0};
    u64 generation = 0;
    u64 offset = 0;
    u64 size = 0;

    [[nodiscard]] bool Holds(u32 buffer_, u64 generation_, u64 offset_, u64 size_) const noexcept {
        return generation == generation_ && buffer == buffer_ && offset == offset_ &&
               size == size_;
    }
    void Note(u32 buffer_, u64 generation_, u64 offset_, u64 size_) noexcept {
        buffer = buffer_;
        generation = generation_;
        offset = offset_;
        size = size_;
    }
};

/// A read-only binding may reuse both the usage mark and a clean sync.
struct BindingReadMemo {
    UsageMarkMemo usage;
    u64 clean_epoch{};

    template <typename Tracker>
    bool Holds(const Tracker& tracker, u32 id, u64 generation, DAddr address, u64 offset,
               u32 size) const {
        return clean_epoch && usage.Holds(id, generation, offset, size) &&
               tracker.UnsetSince(address, size, clean_epoch);
    }

    void Note(u32 id, u64 generation, u64 offset, u32 size, bool clean, u64 before, u64 after) {
        usage.Note(id, generation, offset, size);
        clean_epoch = clean && before == after ? before : 0;
    }
};

} // namespace VideoCommon
