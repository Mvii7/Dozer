// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/storage_write_extent.h"

using Shader::MergeStorageWriteExtent;
using Shader::ResolveStorageWriteExtent;
using Shader::StorageWriteExtent;
using Size = std::array<u32, 3>;

TEST_CASE("Storage write extent grows with the dispatch", "[video_core][shader]") {
    // The Duskbloods' 73d3e20a8f39c476: 16 bytes at 16 * local x + 512 * group x
    const StorageWriteExtent extent{
        .bounded = true, .const_end = 16, .local_stride = {16, 0, 0}, .group_stride = {512, 0, 0}};
    const Size block{32, 1, 1};
    REQUIRE(ResolveStorageWriteExtent(extent, block, Size{1, 1, 1}) == u64{512});
    REQUIRE(ResolveStorageWriteExtent(extent, block, Size{4, 1, 1}) == u64{2048});
    // The GPU reads an indirect dispatch's size: not known
    REQUIRE(!ResolveStorageWriteExtent(extent, block, std::nullopt).has_value());
    REQUIRE(!ResolveStorageWriteExtent(StorageWriteExtent{}, block, Size{1, 1, 1}).has_value());
}

TEST_CASE("Storage write extent is unknown past its guard", "[video_core][shader]") {
    const StorageWriteExtent extent{.bounded = true,
                                    .guarded = true,
                                    .const_end = 4,
                                    .group_stride = {4, 0, 0},
                                    .guard_group_stride = {1, 0, 0}};
    REQUIRE(ResolveStorageWriteExtent(extent, Size{1, 1, 1}, Size{65536, 1, 1}) == u64{262144});
    REQUIRE(!ResolveStorageWriteExtent(extent, Size{1, 1, 1}, Size{65537, 1, 1}).has_value());
}

TEST_CASE("Merged storage write extents cover both", "[video_core][shader]") {
    StorageWriteExtent extent{.bounded = true, .const_end = 16, .local_stride = {4, 0, 0}};
    MergeStorageWriteExtent(extent, {.bounded = true, .const_end = 8, .group_stride = {0, 32, 0}});
    REQUIRE(extent.const_end == 16);
    REQUIRE(extent.local_stride[0] == 4);
    REQUIRE(extent.group_stride[1] == 32);
    MergeStorageWriteExtent(extent, StorageWriteExtent{});
    REQUIRE(!extent.bounded);
}
