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
    u64 cpu_set_epoch{};
    u32 recent_set{};
    bool has_cpu_read{};

    bool Covers(DAddr first, DAddr limit, u64 state, u64 cpu, u32 recent, u64 flush) const {
        return state_epoch == state && cpu_set_epoch == cpu && recent_set == recent &&
               begin <= first && limit <= end && (!has_cpu_read || flush_epoch == flush);
    }
};

} // namespace VideoCommon
