// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>

#include "common/common_types.h"

namespace VideoCommon {

// One 4 MiB manager. Only known, tracked engine writes have subregion stamps.
// External writes, cached writes and manager creation retain the whole-region stamp.
struct TrackedWriteStamps {
    static constexpr u64 Region = 1ULL << 22;
    static constexpr u64 Slice = 1ULL << 16;
    std::array<u64, Region / Slice> stamps{};
    u64 latest{};

    void Mark(u64 offset, u64 size, u64 epoch) noexcept {
        if (!size) {
            return;
        }
        latest = epoch;
        for (u64 i = offset / Slice; i <= (offset + size - 1) / Slice; ++i) {
            stamps[i] = epoch;
        }
    }

    bool Clean(u64 first, u64 last, u64 epoch) const noexcept {
        if (latest <= epoch) {
            return true;
        }
        for (u64 i = first / Slice; i <= last / Slice; ++i) {
            if (stamps[i] > epoch) {
                return false;
            }
        }
        return true;
    }
};

struct WrittenMemoEntry {
    DAddr begin{};
    DAddr end{};
    u64 state_epoch{};
    u64 flush_epoch{};
    u64 cpu_set_epoch{};
    u32 recent_set{};
    bool has_cpu_read{};

    bool Covers(DAddr first, DAddr limit, u64 state, u64 cpu, u32 recent, u64 flush) const {
        return state_epoch == state && cpu_set_epoch == cpu && recent_set == recent &&
               begin <= first && limit <= end && (!has_cpu_read || flush_epoch == flush);
    }

    // Only recover an exact collision within the same flush interval.
    bool MatchesPrevious(DAddr first, DAddr limit, u64 state, u64 cpu, u32 recent, u64 flush) const {
        return begin == first && end == limit && flush_epoch == flush &&
               Covers(first, limit, state, cpu, recent, flush);
    }
};

} // namespace VideoCommon
