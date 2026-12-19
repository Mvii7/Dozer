// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/textures/texture.h"

using Tegra::Texture::TextureHandle;
using Tegra::Texture::TextureHeaderIndex;

namespace {
constexpr u64 SportsResort = 0x04008E001F098000ULL;
constexpr u64 OcarinaOfTime = 0x0400000000000000ULL; // any other program
constexpr u32 PoolLimit = 33066;                      // a 33067-entry pool
} // Anonymous namespace

TEST_CASE("Sports Resort byte-offset texture handles name their header", "[video_core][texture]") {
    const u32 index = TextureHandle{0x96e46000}.tic_id;
    REQUIRE(index == 286720);
    REQUIRE(TextureHeaderIndex(index, PoolLimit, SportsResort) == 8960);
}

TEST_CASE("Texture handles that resolve keep their index", "[video_core][texture]") {
    REQUIRE(TextureHeaderIndex(8960, PoolLimit, SportsResort) == 8960);
    REQUIRE(TextureHeaderIndex(PoolLimit, PoolLimit, SportsResort) == PoolLimit);
}

TEST_CASE("Out-of-range handles that are not header offsets stay out of range", "[video_core][texture]") {
    // Not a multiple of 32, or past the pool even as an offset.
    REQUIRE(TextureHeaderIndex(286721, PoolLimit, SportsResort) == 286721);
    REQUIRE(TextureHeaderIndex((PoolLimit + 1) * 32, PoolLimit, SportsResort) == (PoolLimit + 1) * 32);
}

TEST_CASE("Other games' out-of-range handles are left alone", "[video_core][texture]") {
    // Ocarina of Time's 0xbe000 would read as header 24320, a slot it reuses for render targets.
    REQUIRE(TextureHeaderIndex(0xbe000, PoolLimit, OcarinaOfTime) == 0xbe000);
}
