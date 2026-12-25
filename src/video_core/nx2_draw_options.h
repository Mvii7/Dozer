// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <bit>
#include <cstddef>

#include "common/common_types.h"

namespace VideoCommon {

template <u32 Colors>
void VisitActiveTargets(u32 mask, auto&& color, auto&& depth) {
    static_assert(Colors < 32);
    constexpr u32 depth_bit = 1U << Colors;
    for (u32 bits = mask & (depth_bit - 1); bits; bits &= bits - 1) {
        color(static_cast<size_t>(std::countr_zero(bits)));
    }
    if (mask & depth_bit) {
        depth();
    }
}

// Same page-number-plus-one convention as SmallReadCache. Invalidated together
// with the primary on address-space, mapping or device translation changes.
struct ReadPageBackup {
    u64 tag{};
    const u8* base{};

    const u8* Lookup(u64 page, u64 offset) const {
        return tag == page && base ? base + offset : nullptr;
    }
};

} // namespace VideoCommon
