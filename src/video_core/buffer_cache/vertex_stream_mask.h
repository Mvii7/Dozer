// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <bit>
#include <bitset>
#include <cstddef>

#include "common/common_types.h"

namespace VideoCommon {

template <size_t First, size_t Streams, size_t Count>
u32 VisitDirtyStreams(const std::bitset<Count>& flags, size_t group, auto&& visit) {
    static_assert(Streams > 0 && Streams <= 32 && First + Streams <= Count);
    constexpr std::bitset<Count> mask{(u64{1} << Streams) - 1};
    const u32 initial = static_cast<u32>(((flags >> First) & mask).to_ullong());
    for (u32 bits = initial; bits; bits &= bits - 1) {
        const auto index = static_cast<u32>(std::countr_zero(bits));
        visit(index);
        // A buffer merge can invalidate more streams during resolution.
        if (flags[group]) {
            for (u32 next = index + 1; next < Streams; ++next) {
                if (flags[First + next]) {
                    visit(next);
                }
            }
            break;
        }
    }
    return initial;
}

} // namespace VideoCommon
