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

} // namespace VideoCommon
