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

/// EDEN_NX2_WRITTEN_MEMO_LOCAL: when each 64 KiB of memory last changed, so that a change drops
/// only the written memos over it. Addresses SLOTS granules apart share a slot, which can only
/// report a change that was elsewhere.
class WrittenChangeStamps {
public:
    static constexpr u64 GRANULE_BITS = 16;
    static constexpr u64 SLOTS = 4096;

    void Note(DAddr addr, u64 size, u64 epoch) noexcept {
        if (size == 0) {
            return;
        }
        const u64 first = addr >> GRANULE_BITS;
        const u64 last = (addr + size - 1) >> GRANULE_BITS;
        if (last - first >= SLOTS) {
            stamps.fill(epoch);
            return;
        }
        for (u64 granule = first; granule <= last; ++granule) {
            stamps[granule % SLOTS] = epoch;
        }
    }

    /// Whether nothing in [addr, addr + size) was noted after `epoch`.
    [[nodiscard]] bool UnchangedSince(DAddr addr, u64 size, u64 epoch) const noexcept {
        const u64 first = addr >> GRANULE_BITS;
        const u64 last = (std::min)((addr + size - 1) >> GRANULE_BITS, first + SLOTS - 1);
        for (u64 granule = first; granule <= last; ++granule) {
            if (stamps[granule % SLOTS] > epoch) {
                return false;
            }
        }
        return true;
    }

private:
    std::array<u64, SLOTS> stamps{};
};

} // namespace VideoCommon
