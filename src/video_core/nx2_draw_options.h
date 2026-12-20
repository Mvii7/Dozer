// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <bit>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include "common/common_types.h"

namespace VideoCommon {

struct Nx2DrawOptions {
    bool active_targets;
    bool read_pages;
    bool clean_lock;
    bool uniform_pair;
    bool raster_batch;
    bool retain_descriptors;
    bool compute_descriptors;
    bool written_pair;

    static const Nx2DrawOptions& Get() {
        const auto enabled = [](const char* name) {
            const char* value = std::getenv(name);
            return value && *value == '1';
        };
        static const Nx2DrawOptions options{
            enabled("EDEN_NX2_AB_ACTIVE_TARGETS"),
            enabled("EDEN_NX2_AB_READ_PAGES"),
            enabled("EDEN_NX2_AB_CLEAN_LOCK"),
            enabled("EDEN_NX2_AB_UNIFORM_PAIR"),
            enabled("EDEN_NX2_AB_RASTER_BATCH"),
            enabled("EDEN_NX2_AB_RETAIN_DESCRIPTORS"),
            enabled("EDEN_NX2_AB_COMPUTE_DESCRIPTORS"),
            enabled("EDEN_NX2_AB_WRITTEN_PAIR"),
        };
        return options;
    }
};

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

inline bool MatchesUniformSnapshot(const auto& slice, u64 tick, DAddr address, const u8* bytes,
                                   u32 size) {
    return size && slice.serial && slice.tick == tick && slice.device_addr == address &&
           slice.size == size && std::memcmp(slice.bytes.data(), bytes, size) == 0;
}

} // namespace VideoCommon
