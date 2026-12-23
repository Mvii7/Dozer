// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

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

} // namespace VideoCommon
