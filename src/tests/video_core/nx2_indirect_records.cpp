// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/invalidation_accumulator.h"
#include "video_core/nx2_indirect_records.h"

using VideoCommon::Nx2IndirectRecords;

namespace {
constexpr u64 Page = Nx2IndirectRecords::PageSize;

void CopyAll(Nx2IndirectRecords& records) {
    u32 offset = 0;
    for (const u64 page : records.BeginCopy()) {
        records.SetCopied(page, offset);
        offset += static_cast<u32>(Page);
    }
}
} // namespace

TEST_CASE("Nx2IndirectRecords: copies follow the writes", "[video_core]") {
    Nx2IndirectRecords records;
    bool known = true;
    REQUIRE(!records.Use(5 * Page + 20, known));
    REQUIRE(!known);
    REQUIRE(!records.Use(3 * Page, known));
    REQUIRE(!records.CopyDue(false));
    records.OnDispatch();
    REQUIRE(records.CopyDue(false));
    CopyAll(records);
    REQUIRE(!records.CopyDue(false));
    // Compute work that wrote none of the pages.
    records.OnDispatch();
    REQUIRE(!records.CopyDue(false));
    records.SkipCopy();

    const auto first = records.Use(3 * Page + 40, known);
    const auto second = records.Use(5 * Page, known);
    REQUIRE((first && second && known));
    REQUIRE(first->offset == 0);
    REQUIRE(second->offset == Page);

    // A write next to the pages leaves them, one that touches a page's last byte does not.
    records.OnWrite(4 * Page, Page);
    REQUIRE(records.Use(3 * Page, known));
    REQUIRE(records.Use(5 * Page, known));
    records.OnWrite(4 * Page - 1, 1);
    REQUIRE(!records.Use(3 * Page, known));
    REQUIRE(known);
    REQUIRE(records.Use(5 * Page, known));

    // Only the page written since is copied again, and only after compute work.
    REQUIRE(!records.CopyDue(false));
    records.OnDispatch();
    REQUIRE(records.BeginCopy() == std::vector<u64>{3 * Page});
    records.SetCopied(3 * Page, 0);
    REQUIRE(records.Use(3 * Page, known)->slot == 1);

    records.OnUnknownWrite();
    REQUIRE(!records.Use(3 * Page, known));
    REQUIRE(!records.Use(5 * Page, known));
}

TEST_CASE("Nx2IndirectRecords: records that draws write", "[video_core]") {
    Nx2IndirectRecords records;
    bool known = false;
    static_cast<void>(records.Use(0, known));
    REQUIRE(records.CopyDue(true));
    CopyAll(records);
    REQUIRE(!records.CopyDue(true));
    records.OnWrite(Page, 4);
    REQUIRE(!records.CopyDue(true));
    records.OnWrite(0, 4);
    REQUIRE(records.CopyDue(true));
    REQUIRE(!records.CopyDue(false));

    // Copies after compute work leave those after draws their own share of the frame.
    records.TickFrame();
    for (u32 i = 0; i < Nx2IndirectRecords::MaxCopiesPerFrame; ++i) {
        records.OnWrite(0, 4);
        records.OnDispatch();
        CopyAll(records);
    }
    for (u32 i = 0; i < Nx2IndirectRecords::MaxDrawCopiesPerFrame; ++i) {
        records.OnWrite(0, 4);
        records.OnDispatch();
        REQUIRE(!records.CopyDue(false));
        REQUIRE(records.CopyDue(true));
        CopyAll(records);
    }
    records.OnWrite(0, 4);
    REQUIRE(!records.CopyDue(true));
    records.TickFrame();
    REQUIRE(records.CopyDue(true));
}

TEST_CASE("Nx2IndirectRecords: a slot in use again ends its copies", "[video_core]") {
    Nx2IndirectRecords records;
    bool known = false;
    static_cast<void>(records.Use(0, known));
    static_cast<void>(records.Use(Page, known));
    CopyAll(records);
    for (u32 i = 1; i < Nx2IndirectRecords::NumSlots; ++i) {
        records.OnWrite(0, 4);
        REQUIRE(records.BeginCopy() == std::vector<u64>{0});
        records.SetCopied(0, 0);
    }
    REQUIRE(records.NextSlot() == 0);
    records.OnWrite(0, 4);
    REQUIRE(records.BeginCopy() == std::vector<u64>{0, Page});
    // Not copied after all: neither has a copy.
    REQUIRE(!records.Use(Page, known));
}

TEST_CASE("Nx2IndirectRecords: limits", "[video_core]") {
    Nx2IndirectRecords records;
    bool known = false;
    static_cast<void>(records.Use(0, known));
    for (u32 i = 0; i < Nx2IndirectRecords::MaxCopiesPerFrame; ++i) {
        records.OnWrite(0, 4);
        records.OnDispatch();
        REQUIRE(records.CopyDue(false));
        static_cast<void>(records.BeginCopy());
    }
    records.OnWrite(0, 4);
    records.OnDispatch();
    REQUIRE(!records.CopyDue(false));
    records.TickFrame();
    REQUIRE(records.CopyDue(false));
    for (u64 i = 0; i < 3 * Nx2IndirectRecords::IdleFrames; ++i) {
        records.TickFrame();
    }
    REQUIRE(records.Size() == 0);
    REQUIRE(!records.CopyDue(false));
}

TEST_CASE("InvalidationAccumulator: Overlaps", "[video_core]") {
    VideoCommon::InvalidationAccumulator acc;
    REQUIRE(!acc.Overlaps(0x1000, 8));

    acc.Add(0x1000, 8);
    REQUIRE(acc.Overlaps(0x1000, 8));
    REQUIRE(acc.Overlaps(0x101c, 8));
    REQUIRE(!acc.Overlaps(0x1020, 8));
    REQUIRE(!acc.Overlaps(0x0ff8, 8));
    REQUIRE(!acc.Overlaps(0x1000, 0));

    // Disjoint write moves the first range into buffer.
    acc.Add(0x2000, 8);
    REQUIRE(acc.Overlaps(0x1000, 8));
    REQUIRE(acc.Overlaps(0x2000, 8));
    REQUIRE(!acc.Overlaps(0x1800, 8));

    static_cast<void>(acc.InvalidateAll([](GPUVAddr, size_t) {}));
    REQUIRE(!acc.Overlaps(0x1000, 8));
    REQUIRE(!acc.Overlaps(0x2000, 8));
}
