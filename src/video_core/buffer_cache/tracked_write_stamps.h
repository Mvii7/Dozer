// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>

#include "common/common_types.h"

namespace VideoCommon {

struct WrittenMemoEntry {
    DAddr begin{};
    DAddr end{};
    u64 state_epoch{};
    u64 flush_epoch{};
    u64 external_cpu_epoch{};
    u32 recent_set{};
    bool has_cpu_read{};

    template <typename Tracker>
    bool Covers(const Tracker& tracker, DAddr first, DAddr limit, u64 state, u32 recent,
                u64 flush) const {
        return state_epoch == state && recent_set == recent && begin <= first && limit <= end &&
               (!has_cpu_read || flush_epoch == flush) &&
               tracker.ExternalUnsetSince(first, limit - first, external_cpu_epoch);
    }
};

/// EDEN_NX2_WRITTEN_PAGES: the 4 KiB pages marked GPU-written lately, 16 to a 64 KiB block. Draws
/// that each write a small buffer next to the last one's mark the same pages again and again,
/// where WrittenMemoEntry only knows ranges marked before. A block holds under the conditions of
/// WrittenMemoEntry; pages the guest CPU reads are left out (their copies back go by bytes).
class WrittenPageBlocks {
public:
    static constexpr u64 PAGE_BITS = 12;
    static constexpr u64 BLOCK_BITS = 16;
    static constexpr size_t NUM_BLOCKS = 4096;
    static constexpr u64 MAX_SIZE = u64{2} << 20;

    /// Whether every page of [begin, end) was marked and nothing undid it since.
    template <typename Tracker>
    [[nodiscard]] bool Covers(const Tracker& tracker, DAddr begin, DAddr end, u64 state,
                              u32 recent) const {
        if (end <= begin || end - begin > MAX_SIZE) {
            return false;
        }
        return ForEachBlock(begin, end, [&](u64 index, u32 pages) {
            const Block& block = blocks[index % NUM_BLOCKS];
            return (block.pages & pages) == pages && Holds(tracker, block, index, state, recent);
        });
    }

    /// Every page of [begin, end) was marked; `external_cpu_epoch` was read before that.
    template <typename Tracker>
    void Store(const Tracker& tracker, DAddr begin, DAddr end, u64 state, u32 recent,
               u64 external_cpu_epoch) {
        if (end <= begin || end - begin > MAX_SIZE) {
            return;
        }
        ForEachBlock(begin, end, [&](u64 index, u32 pages) {
            Block& block = blocks[index % NUM_BLOCKS];
            // The marking itself may have made the region, which counts as a change.
            const u32 kept = Holds(tracker, block, index, state, recent) ? block.pages : 0;
            block = Block{
                .index = index,
                .state_epoch = state,
                .external_cpu_epoch = kept != 0 ? block.external_cpu_epoch : external_cpu_epoch,
                .recent_set = recent,
                .pages = kept | pages,
            };
            return true;
        });
    }

private:
    struct Block {
        u64 index{};
        u64 state_epoch{}; ///< 0: empty (the cache's epoch starts at 1)
        u64 external_cpu_epoch{};
        u32 recent_set{};
        u32 pages{};
    };

    template <typename Tracker>
    static bool Holds(const Tracker& tracker, const Block& block, u64 index, u64 state,
                      u32 recent) {
        return block.index == index && block.state_epoch == state && block.recent_set == recent &&
               tracker.ExternalUnsetSince(index << BLOCK_BITS, u64{1} << BLOCK_BITS,
                                          block.external_cpu_epoch);
    }

    /// func(block index, mask of its pages in the range) until it returns false.
    template <typename Func>
    static bool ForEachBlock(DAddr begin, DAddr end, Func&& func) {
        const u64 last_page = (end - 1) >> PAGE_BITS;
        for (u64 page = begin >> PAGE_BITS; page <= last_page;) {
            const u64 index = page >> (BLOCK_BITS - PAGE_BITS);
            const u64 stop = (std::min)(last_page, page | 15);
            const u32 mask = (0xFFFFU >> (15 - (stop - page))) << (page & 15);
            if (!func(index, mask)) {
                return false;
            }
            page = stop + 1;
        }
        return true;
    }

    std::array<Block, NUM_BLOCKS> blocks{};
};

} // namespace VideoCommon
