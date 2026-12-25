// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"
#include "common/range_sets.h"
#include "common/range_sets.inc"

namespace {

std::vector<std::pair<u64, u64>> Pieces(const Common::RangeSet<u64>& set, u64 addr, u64 size) {
    std::vector<std::pair<u64, u64>> pieces;
    set.ForEachInRange(addr, size,
                       [&](u64 lower, u64 upper) { pieces.emplace_back(lower, upper); });
    return pieces;
}

} // Anonymous namespace

TEST_CASE("RangeSet: an empty or wrapping range finds nothing", "[common]") {
    Common::RangeSet<u64> set;
    set.Add(0x861b8000, 0x1000);
    set.Add(0x90000000, 0x2000);
    // Bananza's null written bindings armed 0+0: every range came back as [lower, 0).
    REQUIRE(Pieces(set, 0, 0).empty());
    REQUIRE(Pieces(set, 0x90000000, 0).empty());
    REQUIRE(Pieces(set, 0x90001000, 0).empty());
    set.Subtract(0x90000000, 0);
    // A range whose end wraps is no interval either.
    REQUIRE(Pieces(set, 0x90001000, ~u64{0}).empty());
    REQUIRE(!set.Intersects(0x90001000, ~u64{0}));
    set.Subtract(0x90001000, ~u64{0});
    set.Add(0xfffffffffffff000, 0x2000);
    REQUIRE(Pieces(set, 0x90000000, 0x2000) ==
            std::vector<std::pair<u64, u64>>{{0x90000000, 0x90002000}});
    REQUIRE(Pieces(set, 0x80000000, 0x20000000) ==
            std::vector<std::pair<u64, u64>>{{0x861b8000, 0x861b9000}, {0x90000000, 0x90002000}});
}

TEST_CASE("OverlapRangeSet: an empty or wrapping range finds and removes nothing", "[common]") {
    Common::OverlapRangeSet<u64> set;
    set.Add(0x861b8000, 0x1000);
    u64 found = 0;
    set.ForEachInRange(0, 0, [&](u64, u64, s32) { ++found; });
    REQUIRE(found == 0);
    set.Subtract(0x861b8000, 0);
    set.Subtract(0x861b8000, ~u64{0});
    set.ForEachInRange(0x861b9000, ~u64{0}, [&](u64, u64, s32) { ++found; });
    set.ForEachInRange(0x861b8000, 0x1000, [&](u64, u64, s32) { ++found; });
    REQUIRE(found == 1);
}

TEST_CASE("OverlapRangeSet: ForEachInRangeAndSubtract matches ForEachInRange + Subtract",
          "[common]") {
    using Segment = std::pair<u64, u64>;
    using Entry = std::tuple<u64, u64, s32>;

    const auto dump = [](const Common::OverlapRangeSet<u64>& set) {
        std::vector<Entry> out;
        set.ForEach([&](u64 l, u64 u, s32 c) { out.emplace_back(l, u, c); });
        return out;
    };

    const auto check_case = [&](const std::vector<Segment>& initial_adds, u64 q_addr, u64 q_size) {
        Common::OverlapRangeSet<u64> ref;
        Common::OverlapRangeSet<u64> fast;
        for (const auto& [addr, size] : initial_adds) {
            ref.Add(addr, size);
            fast.Add(addr, size);
        }

        std::vector<Segment> ref_visited;
        std::vector<Segment> ref_deleted;
        ref.ForEachInRange(q_addr, q_size,
                           [&](u64 l, u64 u, s32) { ref_visited.emplace_back(l, u); });
        ref.Subtract(q_addr, q_size, [&](u64 l, u64 u) { ref_deleted.emplace_back(l, u); });

        std::vector<Segment> fast_visited;
        std::vector<Segment> fast_deleted;
        fast.ForEachInRangeAndSubtract(
            q_addr, q_size, [&](u64 l, u64 u) { fast_visited.emplace_back(l, u); },
            [&](u64 l, u64 u) { fast_deleted.emplace_back(l, u); });

        REQUIRE(fast_visited == ref_visited);
        std::sort(ref_deleted.begin(), ref_deleted.end());
        std::sort(fast_deleted.begin(), fast_deleted.end());
        REQUIRE(fast_deleted == ref_deleted);
        REQUIRE(dump(fast) == dump(ref));
    };

    // Exact match with count 1 and count 2
    check_case({{0x1000, 0x1000}}, 0x1000, 0x1000);
    check_case({{0x1000, 0x1000}, {0x1000, 0x1000}}, 0x1000, 0x1000);

    // Partial head and tail overlap with interior count-1, count-2, and gap
    check_case({{0x1000, 0x2000}, {0x4000, 0x1000}, {0x4000, 0x1000}, {0x6000, 0x2000}}, 0x1800,
               0x5000);

    // Single segment covering the entire query range (counts 1 and 2)
    check_case({{0x1000, 0x4000}}, 0x2000, 0x1000);
    check_case({{0x1000, 0x4000}, {0x1000, 0x4000}}, 0x2000, 0x1000);

    // Empty / wrapping / non-overlapping queries
    check_case({{0x2000, 0x1000}}, 0x2000, 0);
    check_case({{0x2000, 0x1000}}, 0x2000, ~u64{0});
    check_case({{0x2000, 0x1000}}, 0x5000, 0x1000);
}

TEST_CASE("OverlapRangeSet: AddMany matches Add for each range", "[common]") {
    using Range = std::pair<u64, size_t>;
    const auto dump = [](const Common::OverlapRangeSet<u64>& set) {
        std::vector<std::tuple<u64, u64, s32>> out;
        set.ForEach([&](u64 l, u64 u, s32 c) { out.emplace_back(l, u, c); });
        return out;
    };
    std::mt19937_64 rng{42};
    for (u32 round = 0; round < 50; ++round) {
        Common::OverlapRangeSet<u64> one_by_one;
        Common::OverlapRangeSet<u64> many;
        std::vector<Range> ranges;
        for (u32 batch = 0; batch < 8; ++batch) {
            // Every other batch repeats the one before, as a copy back of the same buffers.
            if (batch % 2 == 0) {
                ranges.clear();
                for (u32 i = 0; i < 40; ++i) {
                    ranges.emplace_back(0x1000 + rng() % 0x4000, rng() % 0x80);
                }
                if (rng() % 4 != 0) {
                    std::sort(ranges.begin(), ranges.end());
                }
            }
            for (const auto& [address, size] : ranges) {
                one_by_one.Add(address, size);
            }
            many.AddMany(ranges.size(), [&](size_t i) { return ranges[i]; });
            REQUIRE(dump(many) == dump(one_by_one));
            const u64 address = 0x1000 + rng() % 0x4000;
            one_by_one.Subtract(address, 0x800);
            many.Subtract(address, 0x800);
        }
    }
}
