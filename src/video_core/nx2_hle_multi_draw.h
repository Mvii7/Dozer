// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <span>

#include "common/common_types.h"

// EDEN_NX2_HLE_MULTI_DRAW (Maxwell3D's split front, on unless =0): NVN's indexed multi-draw with a count,
// {first draw, end draw, topology, padding words, count, then a 5-word record (and the padding)
// per draw}. Mario Kart World's culling writes the count and the records on the GPU, so running
// the macro on the front meant waiting until the back had caught up and read them back. Here
// the host GPU reads both (vkCmdDrawIndexedIndirectCount) and the front goes on.
namespace VideoCommon::Nx2HleMultiDraw {

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_HLE_MULTI_DRAW");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

/// The parameters before the count, and the words of a record without its padding.
inline constexpr u32 HeaderWords = 4;
inline constexpr u32 RecordWords = 5;

/// The macro's 28 instructions, as they are in the macro RAM.
inline constexpr std::array<u32, 28 * 3> Code{
    0x00000003, 0x1d000000, 0x31c28300, 0x00000003, 0x1d200000, 0x31c40300,
    0x00000003, 0x1c302000, 0x81cc6f00, 0x00000003, 0x18c00000, 0x30030300,
    0x00000003, 0x18c00005, 0x0c5c6700, 0x00000007, 0x18c01a10, 0x3483c300,
    0x00000003, 0x18c02004, 0x8c5c7700, 0x00140003, 0x1d10017d, 0xf1c18300,
    0x4a600003, 0x18c00111, 0xb1d08300, 0x30340003, 0x1c000543, 0x701c0300,
    0x10d41903, 0x18c00638, 0xf01c0300, 0x20200003, 0x05c00000, 0x300c0300,
    0x00000003, 0x18c02001, 0xf02c7700, 0x2c3417e3, 0x03c00161, 0xb08c0300,
    0x01140007, 0x18c00161, 0x74210b00, 0x00000003, 0x18c02001, 0x302c7700,
    0x2c3417e3, 0x03c00161, 0xb07c0300, 0x01140007, 0x18c00161, 0x74210b00,
    0x00000003, 0x18c007ff, 0xb02c7700, 0x00000007, 0x25282001, 0x304c7700,
    0x00000003, 0x18c02000, 0xcc5c7700, 0x00000003, 0x18c00000, 0xb04c5f00,
    0x00000003, 0x18c00000, 0x31cc0300, 0x00000003, 0x18c007fc, 0x0c5c7700,
    0x9d141437, 0x18c00111, 0xb18c0300, 0x0d14638f, 0x18c00143, 0xb18c0300,
    0x60a00003, 0x18c00190, 0x318c0301, 0x50a00003, 0x18c00000, 0x318c0300,
};

/// Whether the macro at `start` is NVN's multi-draw macro.
inline bool Identify(std::span<const u32> code, u32 start) {
    const size_t begin = size_t{start} * 3;
    return begin + Code.size() <= code.size() &&
           std::ranges::equal(code.subspan(begin, Code.size()), Code);
}

} // namespace VideoCommon::Nx2HleMultiDraw
