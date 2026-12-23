// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/range_sets.inc"
#include "common/slot_vector.h"
#include "video_core/buffer_cache/usage_tracker.h"
#include "video_core/buffer_cache/nx2_draw_memo.h"

namespace {

using VideoCommon::LayoutRunMemo;
using VideoCommon::SummarizedRangeSet;
using VideoCommon::SyncMemoSets;

/// The memory tracker as SynchronizeBuffer sees it: per 4 KiB page a dirty (CPU or untracked)
/// bit, per 4 MiB region the epoch of the last call that may have set one there.
struct TrackerModel {
    static constexpr u64 PAGES = 4096; // 16 MiB: four regions
    std::vector<bool> dirty = std::vector<bool>(PAGES, true);
    std::vector<u64> stamps = std::vector<u64>(PAGES >> 10, 1);
    u64 epoch = 1;

    void MarkDirty(u64 addr, u64 size) {
        ++epoch;
        for (u64 page = addr >> 12; page < (addr + size + 4095) >> 12; ++page) {
            dirty[page] = true;
            stamps[page >> 10] = epoch;
        }
    }
    /// ForEachUploadRange: whole pages; returns whether any was dirty.
    bool Upload(u64 addr, u64 size) {
        bool any = false;
        for (u64 page = addr >> 12; page < (addr + size + 4095) >> 12; ++page) {
            any |= dirty[page];
            dirty[page] = false;
        }
        return any;
    }
    bool UnsetSince(u64 addr, u64 size, u64 since) const {
        if (since == epoch || size == 0) {
            return true;
        }
        for (u64 region = addr >> 22; region <= (addr + size - 1) >> 22; ++region) {
            if (stamps[region] > since) {
                return false;
            }
        }
        return true;
    }
};

/// SynchronizeBuffer's EDEN_NX2_SYNC_SETS path. Returns whether the call was skipped; a skipped
/// call must have had nothing to upload.
bool Sync(SyncMemoSets& memo, TrackerModel& tracker, u64 addr, u64 size, bool& would_upload) {
    u32 first{};
    u32 end{};
    REQUIRE(SyncMemoSets::Pages(addr, size, first, end));
    SyncMemoSets::Set& set = memo.SetOf(addr);
    const u64 epoch = tracker.epoch;
    if (SyncMemoSets::Find(set, first, end, [&](u64 since) {
            return tracker.UnsetSince(addr, size, since);
        }) != nullptr) {
        would_upload = tracker.Upload(addr, size);
        return true;
    }
    would_upload = tracker.Upload(addr, size);
    SyncMemoSets::Store(set, first, end, epoch, [&](u64 begin, u64 bytes, u64 since) {
        return tracker.UnsetSince(begin, bytes, since);
    });
    return false;
}

} // namespace

TEST_CASE("SyncMemoSets pages", "[video_core][nx2]") {
    u32 first{};
    u32 end{};
    REQUIRE(SyncMemoSets::Pages(0x1234, 0x10, first, end));
    REQUIRE((first == 1 && end == 2));
    REQUIRE(SyncMemoSets::Pages(0x1FF0, 0x20, first, end));
    REQUIRE((first == 1 && end == 3));
    REQUIRE(SyncMemoSets::Pages(0x2000, 0x1000, first, end));
    REQUIRE((first == 2 && end == 3));
    REQUIRE(!SyncMemoSets::Pages(0x2000, 0, first, end));
    REQUIRE(!SyncMemoSets::Pages(u64{1} << 44, 0x10, first, end));
    REQUIRE(!SyncMemoSets::Pages((u64{1} << 44) - 0x1000, 0x1000, first, end));
    REQUIRE(SyncMemoSets::Pages((u64{1} << 44) - 0x2000, 0x1000, first, end));
    REQUIRE(end == 0xFFFF'FFFFU);
}

TEST_CASE("SyncMemoSets neighbours on a page", "[video_core][nx2]") {
    SyncMemoSets memo;
    TrackerModel tracker;
    bool uploaded{};
    REQUIRE(!Sync(memo, tracker, 0x10040, 0x40, uploaded));
    REQUIRE(uploaded);
    // Another range on the same page: clean since the first call cleared the whole page.
    REQUIRE(Sync(memo, tracker, 0x10800, 0x100, uploaded));
    REQUIRE(!uploaded);
    // The next page is not covered.
    REQUIRE(!Sync(memo, tracker, 0x11000, 0x10, uploaded));
    // Touching ranges joined: one range over both pages hits now.
    REQUIRE(Sync(memo, tracker, 0x10f00, 0x200, uploaded));
    REQUIRE(!uploaded);
    // A CPU write in the region makes it miss and upload.
    tracker.MarkDirty(0x10900, 4);
    REQUIRE(!Sync(memo, tracker, 0x10800, 0x100, uploaded));
    REQUIRE(uploaded);
    // A write in another region leaves it.
    tracker.MarkDirty(0x800000, 4);
    REQUIRE(Sync(memo, tracker, 0x10800, 0x100, uploaded));
    REQUIRE(!uploaded);
}

TEST_CASE("SyncMemoSets ways", "[video_core][nx2]") {
    SyncMemoSets::Set set{};
    const auto holds = [](u64, u64, u64) { return true; };
    const auto never = [](u64, u64, u64) { return false; };
    SyncMemoSets::Store(set, 10, 11, 5, holds);
    SyncMemoSets::Store(set, 20, 21, 6, holds);
    SyncMemoSets::Store(set, 30, 31, 7, holds);
    SyncMemoSets::Store(set, 40, 41, 8, holds);
    // Full: the oldest (epoch 5) goes.
    SyncMemoSets::Store(set, 50, 51, 9, holds);
    const auto found = [&](u32 first, u32 end) {
        return SyncMemoSets::Find(set, first, end, [](u64) { return true; }) != nullptr;
    };
    REQUIRE(!found(10, 11));
    REQUIRE(found(20, 21));
    REQUIRE(found(50, 51));
    // Touching and holding: joined.
    SyncMemoSets::Store(set, 21, 23, 10, holds);
    REQUIRE(found(20, 23));
    // Overlapping but no longer holding: replaced, not joined.
    SyncMemoSets::Store(set, 22, 24, 11, never);
    REQUIRE(found(22, 24));
    REQUIRE(!found(20, 21));
    REQUIRE(SyncMemoSets::MissKind(set, 20, 21) == 3);
    REQUIRE(SyncMemoSets::MissKind(set, 21, 22) == 2);
    REQUIRE(SyncMemoSets::MissKind(set, 60, 61) == 3);
    REQUIRE(SyncMemoSets::MissKind(set, 22, 23) == 1);
    const SyncMemoSets::Set empty{};
    REQUIRE(SyncMemoSets::MissKind(empty, 22, 23) == 0);
    // Joining a range inside a way keeps the way's extent.
    SyncMemoSets::Store(set, 50, 60, 12, holds);
    SyncMemoSets::Store(set, 52, 53, 13, holds);
    REQUIRE(found(50, 60));
    // A way that covers but no longer holds is not found.
    REQUIRE(SyncMemoSets::Find(set, 22, 23, [](u64) { return false; }) == nullptr);
}

TEST_CASE("SyncMemoSets random against the tracker model", "[video_core][nx2]") {
    std::mt19937_64 rng{12345};
    for (int round = 0; round < 40; ++round) {
        SyncMemoSets memo;
        TrackerModel tracker;
        u64 hits = 0;
        // Addresses within 16 MiB, clustered around a few objects so that sets and pages are
        // shared.
        std::vector<u64> objects(48);
        for (u64& object : objects) {
            object = rng() % (TrackerModel::PAGES * 4096 - 0x80000);
        }
        for (int step = 0; step < 4000; ++step) {
            const u64 addr = (objects[rng() % objects.size()] + rng() % 0x6000) & ~u64{0xF};
            const u64 size = 1 + rng() % ((rng() & 7) == 0 ? 0x30000 : 0x300);
            if (rng() % 8 == 0) {
                tracker.MarkDirty(addr, size);
                continue;
            }
            bool uploaded{};
            if (Sync(memo, tracker, addr, size, uploaded)) {
                ++hits;
                REQUIRE(!uploaded);
            }
        }
        REQUIRE(hits > 0);
    }
}

namespace {

/// kind_map's answer: runs of one kind between boundaries, joined; kind 0 is unmapped.
struct KindMapModel {
    std::vector<std::pair<u64, int>> starts{{0, 0}}; ///< (start, kind), sorted, neighbours differ

    void Map(u64 begin, u64 end, int kind) {
        // Rebuild from a page view: simple and exact for the test's small space.
        std::vector<int> pages(PAGES);
        for (u64 page = 0; page < PAGES; ++page) {
            pages[page] = KindAt(page << 12);
        }
        for (u64 page = begin >> 12; page < (end >> 12) && page < PAGES; ++page) {
            pages[page] = kind;
        }
        starts.clear();
        for (u64 page = 0; page < PAGES; ++page) {
            if (starts.empty() || starts.back().second != pages[page]) {
                starts.emplace_back(page << 12, pages[page]);
            }
        }
    }
    int KindAt(u64 addr) const {
        int kind = 0;
        for (const auto& [start, value] : starts) {
            if (start > addr) {
                break;
            }
            kind = value;
        }
        return kind;
    }
    u64 LayoutSize(u64 addr) const {
        for (size_t i = 0; i < starts.size(); ++i) {
            const u64 end = i + 1 < starts.size() ? starts[i + 1].first : ~u64{0} >> 1;
            if (starts[i].first <= addr && addr < end) {
                return starts[i].second == 0 ? 0 : end - addr;
            }
        }
        return 0;
    }
    static constexpr u64 PAGES = 512;
};

} // namespace

TEST_CASE("LayoutRunMemo answers as the lookup", "[video_core][nx2]") {
    std::mt19937_64 rng{777};
    for (int round = 0; round < 30; ++round) {
        LayoutRunMemo memo;
        KindMapModel map;
        u64 epoch = 1;
        u64 found = 0;
        for (int step = 0; step < 3000; ++step) {
            if (rng() % 64 == 0) {
                const u64 begin = (rng() % KindMapModel::PAGES) << 12;
                map.Map(begin, begin + ((1 + rng() % 64) << 12), static_cast<int>(rng() % 3));
                ++epoch;
                continue;
            }
            const size_t owner = rng() % 2;
            // Another address space (owner 1) maps everything as one kind.
            const u64 addr = rng() % (KindMapModel::PAGES << 12);
            const u64 truth = owner == 0 ? map.LayoutSize(addr) : (~u64{0} >> 1) - addr;
            u64 size{};
            if (memo.Find(owner, epoch, addr, size)) {
                ++found;
                REQUIRE(size == truth);
            } else {
                memo.Store(owner, epoch, addr, truth);
            }
        }
        REQUIRE(found > 0);
    }
    LayoutRunMemo memo;
    u64 size{};
    memo.Store(0, 1, 0x1000, 0);
    REQUIRE(!memo.Find(0, 1, 0x1000, size));
    memo.Store(0, 1, 0x1000, 0x3000);
    REQUIRE(memo.Find(0, 1, 0x3fff, size));
    REQUIRE(size == 1);
    REQUIRE(!memo.Find(0, 1, 0x4000, size));
    REQUIRE(!memo.Find(0, 1, 0xfff, size));
    REQUIRE(!memo.Find(0, 2, 0x2000, size));
    REQUIRE(!memo.Find(1, 1, 0x2000, size));
    memo.Store(0, 1, ~u64{0} - 0x10, 0x20);
    REQUIRE(!memo.Find(0, 1, ~u64{0} - 0x8, size));
}

namespace {

template <bool PageBits>
void RunSummaryAgainstTree(int mode, u64 seed) {
    std::mt19937_64 rng{seed};
    SummarizedRangeSet<PageBits> summarized;
    summarized.SetMode(mode);
    Common::RangeSet<u64> tree;
    // Mostly a few MiB around two bases, some far away, some at the end of the 64 GiB space
    // and beyond it (never answered by the page bits).
    const u64 bases[] = {0x1'0000'0000ULL, 0x3'4000'0000ULL, (u64{1} << 36) - 0x20000,
                         u64{1} << 37};
    const auto pick = [&] {
        const u64 base = bases[rng() % 4];
        return base + (rng() % 0x400000) - (base == bases[2] ? 0x200000 : 0);
    };
    const auto ranges = [](const auto& set, u64 addr, u64 size) {
        std::vector<std::pair<u64, u64>> result;
        set.ForEachInRange(addr, size, [&](u64 begin, u64 end) { result.emplace_back(begin, end); });
        return result;
    };
    u64 answered = 0;
    for (int step = 0; step < 20000; ++step) {
        const u64 addr = pick();
        const u64 size = (rng() & 15) == 0 ? 0 : 1 + rng() % ((rng() & 3) == 0 ? 0x40000 : 0x80);
        switch (rng() % 8) {
        case 0:
        case 1:
            summarized.Add(addr, size);
            tree.Add(addr, size);
            break;
        case 2:
            summarized.Subtract(addr, size);
            tree.Subtract(addr, size);
            break;
        case 3:
            REQUIRE(ranges(summarized, addr, size) == ranges(tree, addr, size));
            break;
        default:
            if (!summarized.MayIntersect(addr, size)) {
                ++answered;
            }
            REQUIRE(summarized.Intersects(addr, size) == tree.Intersects(addr, size));
            break;
        }
        if (step % 5000 == 4999) {
            summarized.Rebuild();
        }
        if (step == 15000) {
            summarized.Clear();
            tree.Clear();
        }
    }
    REQUIRE(summarized.GetStats().mismatches == 0);
    REQUIRE((mode == 0 || answered > 0));
    std::vector<std::pair<u64, u64>> all_summarized;
    std::vector<std::pair<u64, u64>> all_tree;
    summarized.ForEach([&](u64 begin, u64 end) { all_summarized.emplace_back(begin, end); });
    tree.ForEach([&](u64 begin, u64 end) { all_tree.emplace_back(begin, end); });
    REQUIRE(all_summarized == all_tree);
    REQUIRE(summarized.Count() == all_tree.size());
}

} // namespace

TEST_CASE("SummarizedRangeSet answers as the tree", "[video_core][nx2]") {
    for (u64 seed = 1; seed <= 6; ++seed) {
        RunSummaryAgainstTree<true>(1, seed);
        RunSummaryAgainstTree<true>(2, seed + 100);
        RunSummaryAgainstTree<false>(1, seed + 200);
    }
    RunSummaryAgainstTree<true>(0, 99);
}

TEST_CASE("SummarizedRangeSet repeated adds", "[video_core][nx2]") {
    // The same window added every draw (EDEN_NX2_ADD_MEMO), with subtracts inside and around it.
    std::mt19937_64 rng{7};
    SummarizedRangeSet<true> summarized;
    summarized.SetMode(1);
    Common::RangeSet<u64> tree;
    const u64 windows[] = {0x1'0000'0000ULL, 0x1'0080'0000ULL, 0x1'0100'0000ULL};
    for (int step = 0; step < 20000; ++step) {
        const u64 window = windows[rng() % 3];
        const u64 offset = rng() % 0x80'0000;
        const u64 size = 1 + rng() % 0x1000;
        switch (rng() % 6) {
        case 0:
            summarized.Subtract(window + offset, size);
            tree.Subtract(window + offset, size);
            break;
        case 1:
            summarized.Add(window + offset, size);
            tree.Add(window + offset, size);
            break;
        case 2:
            REQUIRE(summarized.Intersects(window + offset, size) ==
                    tree.Intersects(window + offset, size));
            break;
        default:
            summarized.Add(window, 0x80'0000);
            tree.Add(window, 0x80'0000);
            break;
        }
        if (step == 10000) {
            summarized.Clear();
            tree.Clear();
        }
    }
    std::vector<std::pair<u64, u64>> all_summarized;
    std::vector<std::pair<u64, u64>> all_tree;
    summarized.ForEach([&](u64 begin, u64 end) { all_summarized.emplace_back(begin, end); });
    tree.ForEach([&](u64 begin, u64 end) { all_tree.emplace_back(begin, end); });
    REQUIRE(all_summarized == all_tree);
}

TEST_CASE("SummarizedRangeSet summary", "[video_core][nx2]") {
    SummarizedRangeSet<true> set;
    set.SetMode(1);
    REQUIRE(!set.MayIntersect(0x1000, 0x10));
    set.Add(0x8'0000'0010ULL, 0x20);
    REQUIRE(set.MayIntersect(0x8'0000'0000ULL, 0x1000));
    REQUIRE(set.MayIntersect(0x8'0000'0028ULL, 0x10)); // Partly in the range
    REQUIRE(!set.MayIntersect(0x8'0000'1000ULL, 0x10));
    REQUIRE(!set.MayIntersect(0x8'0000'0000ULL, 0x10)); // Below the hull
    set.Add(0x8'0040'0000ULL, 0x10);                     // Next 4 MiB region
    REQUIRE(!set.MayIntersect(0x8'0020'0000ULL, 0x1000)); // Between: hull yes, pages no
    REQUIRE(set.MayIntersect(0x8'0000'0000ULL, 0x800000)); // Across both regions
    // A subtraction covering the page clears its bit.
    set.Subtract(0x8'0000'0000ULL, 0x1000);
    REQUIRE(!set.MayIntersect(0x8'0000'0010ULL, 0x20));
    REQUIRE(!set.Intersects(0x8'0000'0010ULL, 0x20));
    // One that does not cover it leaves it.
    set.Add(0x8'0000'0010ULL, 0x20);
    set.Subtract(0x8'0000'0010ULL, 0x10);
    REQUIRE(set.MayIntersect(0x8'0000'0010ULL, 0x10));
    REQUIRE(!set.Intersects(0x8'0000'0010ULL, 0x10));
    REQUIRE(set.Intersects(0x8'0000'0020ULL, 0x10));
    // The hull's end is exclusive: the range's last byte is in, the next one is not.
    set.Add(0x8'0000'5000ULL, 0x100);
    REQUIRE(set.Intersects(0x8'0000'50ffULL, 1));
    REQUIRE(!set.Intersects(0x8'0000'5100ULL, 1));
    // Rebuilt from the tree: a large range's later pages and its end are still summarized.
    set.Add(0x8'0100'0000ULL, 0x30000);
    set.Rebuild();
    REQUIRE(set.MayIntersect(0x8'0102'f000ULL, 0x10));
    REQUIRE(set.Intersects(0x8'0102'ffffULL, 1));
    REQUIRE(!set.MayIntersect(0x8'0103'0000ULL, 0x10));
    set.Clear();
    REQUIRE(!set.MayIntersect(0x8'0040'0000ULL, 0x10));
    {
        // The hull's end is exclusive, and a query from an empty region into a marked one
        // still finds the range.
        SummarizedRangeSet<true> fresh;
        fresh.SetMode(1);
        fresh.Add(0x8'0080'0010ULL, 0x10);
        REQUIRE(fresh.Intersects(0x8'0080'001fULL, 1));
        REQUIRE(!fresh.Intersects(0x8'0080'0020ULL, 1));
        REQUIRE(fresh.MayIntersect(0x8'0070'0000ULL, 0x180000));
        REQUIRE(fresh.Intersects(0x8'0070'0000ULL, 0x180000));
    }
    // Moved sets keep their ranges and summary; the source is empty.
    SummarizedRangeSet<false> hull;
    hull.SetMode(1);
    hull.Add(0x5000, 0x100);
    SummarizedRangeSet<false> moved{std::move(hull)};
    REQUIRE(moved.Intersects(0x5080, 1));
    REQUIRE(!moved.MayIntersect(0x5100, 0x100));
    REQUIRE(!hull.MayIntersect(0x5080, 1));
    hull.Add(0x9000, 0x10);
    REQUIRE(hull.Intersects(0x9000, 0x10));
    REQUIRE(!hull.Intersects(0x5080, 1));
}

TEST_CASE("Descriptor word runs visit what every word would", "[video_core][nx2]") {
    struct Word {
        u8 stage;
        u8 slot;
        u32 offset;
    };
    std::mt19937_64 rng{4242};
    for (int round = 0; round < 3000; ++round) {
        std::vector<Word> words;
        const int stages = 1 + static_cast<int>(rng() % 3);
        for (int stage = 0; stage < stages; ++stage) {
            const int groups = 1 + static_cast<int>(rng() % 4);
            for (int group = 0; group < groups; ++group) {
                const u8 slot = static_cast<u8>(rng() % 4);
                const u8 secondary = static_cast<u8>(rng() % 4);
                const bool alternate = rng() % 4 == 0;
                u32 offset = static_cast<u32>(rng() % 0x100) * 4;
                const int count = 1 + static_cast<int>(rng() % 12);
                for (int i = 0; i < count; ++i) {
                    words.push_back({static_cast<u8>(stage), slot, offset});
                    if (alternate) {
                        words.push_back({static_cast<u8>(stage), secondary, offset + 0x40});
                    }
                    offset += static_cast<u32>(4 + (rng() % 3) * 4);
                }
            }
        }
        std::array<std::array<u64, 4>, 3> addresses{};
        for (auto& stage : addresses) {
            for (u64& address : stage) {
                address = 0x10000 + (rng() % 8) * 0x400;
            }
        }
        std::array<u32, 3> rebound{};
        for (u32& bits : rebound) {
            bits = rng() % 6 == 0 ? static_cast<u32>(rng() % 16) : 0;
        }
        std::vector<std::pair<u64, u32>> written;
        const int ranges = static_cast<int>(rng() % 4);
        for (int i = 0; i < ranges; ++i) {
            written.emplace_back(0x10000 + rng() % 0x2400, static_cast<u32>(1 + rng() % 0x40));
        }
        const auto address_of = [&](u8 stage, u8 slot) { return addresses[stage][slot]; };
        const auto moved = [&](u8 stage, u8 slot) { return ((rebound[stage] >> slot) & 1) != 0; };
        const auto rewritten = [&](u32 i) {
            const Word& word = words[i];
            const u64 address = address_of(word.stage, word.slot) + word.offset;
            bool result = moved(word.stage, word.slot);
            for (const auto& [begin, size] : written) {
                result |= address < begin + size && begin < address + 4;
            }
            return result;
        };
        const u32 stop_after = static_cast<u32>(rng() % 6);
        const auto run = [&](bool by_runs) {
            std::vector<u32> seen;
            const auto visit = [&](u32 i) {
                if (!rewritten(i)) {
                    return false;
                }
                seen.push_back(i);
                return seen.size() > stop_after;
            };
            if (by_runs) {
                const auto runs = VideoCommon::MakeDescriptorWordRuns(std::span<const Word>{words});
                VideoCommon::ForEachCandidateWord(runs, written, address_of, moved, visit);
            } else {
                for (u32 i = 0; i < words.size(); ++i) {
                    if (visit(i)) {
                        break;
                    }
                }
            }
            return seen;
        };
        REQUIRE(run(true) == run(false));
    }
    const std::vector<Word> words{{0, 1, 8}, {0, 1, 0}, {0, 2, 4}, {1, 2, 4}, {1, 2, 0x20}};
    const auto runs = VideoCommon::MakeDescriptorWordRuns(std::span<const Word>{words});
    REQUIRE(runs.size() == 3);
    REQUIRE((runs[0].first == 0 && runs[0].count == 2 && runs[0].begin_offset == 0 &&
             runs[0].end_offset == 12));
    REQUIRE((runs[2].first == 3 && runs[2].count == 2 && runs[2].end_offset == 0x24));
}

TEST_CASE("UsageTracker resets as a new one", "[video_core][nx2]") {
    constexpr size_t SIZE = 0x40000;
    std::mt19937_64 rng{99};
    VideoCommon::UsageTracker tracker{SIZE};
    std::vector<std::pair<u64, u64>> since_reset;
    for (int step = 0; step < 20000; ++step) {
        const u64 offset = rng() % SIZE;
        const u64 size = 1 + rng() % ((rng() & 3) == 0 ? 0x8000 : 0x100);
        switch (rng() % 6) {
        case 0:
            tracker.Reset();
            since_reset.clear();
            if (rng() % 2 == 0) {
                tracker.Reset(); // Nothing tracked since: left as it is
            }
            break;
        case 1:
        case 2:
            tracker.Track(offset, size);
            since_reset.emplace_back(offset, size);
            break;
        default: {
            VideoCommon::UsageTracker fresh{SIZE};
            for (const auto& [o, s] : since_reset) {
                fresh.Track(o, s);
            }
            REQUIRE(tracker.IsUsed(offset, size) == fresh.IsUsed(offset, size));
            break;
        }
        }
    }
}

TEST_CASE("SlotVector iterates the stored slots", "[common][nx2]") {
    struct Item {
        u32 value;
    };
    std::mt19937_64 rng{5};
    Common::SlotVector<Item> slots;
    std::vector<Common::SlotId> live;
    // Slot 0 stays, as the caches' null entry does (SlotVector::begin assumes a live first word);
    // a few hundred more spread the live slots over several words.
    const Common::SlotId pinned = slots.insert(Item{0});
    for (int i = 0; i < 700; ++i) {
        live.push_back(slots.insert(Item{static_cast<u32>(i)}));
    }
    for (int step = 0; step < 6000; ++step) {
        if (live.empty() || rng() % 3 != 0) {
            live.push_back(slots.insert(Item{static_cast<u32>(step)}));
        } else {
            const size_t pick = rng() % live.size();
            slots.erase(live[pick]);
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(pick));
        }
        if (step % 97 == 0) {
            // Thin it out: long empty stretches between live slots.
            for (size_t i = 0; i < live.size();) {
                if (rng() % 3 != 0) {
                    slots.erase(live[i]);
                    live.erase(live.begin() + static_cast<std::ptrdiff_t>(i));
                } else {
                    ++i;
                }
            }
        }
        std::vector<u32> expected{pinned.index};
        for (const Common::SlotId id : live) {
            expected.push_back(id.index);
        }
        std::sort(expected.begin(), expected.end());
        std::vector<u32> seen;
        for (const auto [id, item] : slots) {
            seen.push_back(id.index);
        }
        REQUIRE(seen == expected);
    }
}

TEST_CASE("SummarizedRangeSet IsDefinitelyCleanLockFree matches Intersects", "[video_core][nx2]") {
    SummarizedRangeSet<true> set;
    // Mode 0 disables summary: lock-free check must conservatively return false.
    REQUIRE(!set.IsDefinitelyCleanLockFree(0x1000, 0x1000));

    set.SetMode(1);
    REQUIRE(set.IsDefinitelyCleanLockFree(0x1000, 0x1000));

    // Partial-page add + partial-page subtract must keep the page dirty until whole page clears.
    set.Add(0x4000, 0x800);
    REQUIRE(!set.IsDefinitelyCleanLockFree(0x4000, 0x1000));
    set.Subtract(0x4000, 0x400);
    REQUIRE(!set.IsDefinitelyCleanLockFree(0x4000, 0x1000));
    set.Subtract(0x4000, 0x1000);
    REQUIRE(set.IsDefinitelyCleanLockFree(0x4000, 0x1000));

    // Range crossing a 64-page word boundary (0x40000 = 256 KiB).
    set.Add(0x3f000, 0x3000);
    REQUIRE(!set.IsDefinitelyCleanLockFree(0x3e000, 0x2000));
    REQUIRE(!set.IsDefinitelyCleanLockFree(0x40000, 0x2000));
    REQUIRE(set.IsDefinitelyCleanLockFree(0x42000, 0x2000));
    set.Subtract(0x3f000, 0x3000);
    REQUIRE(set.IsDefinitelyCleanLockFree(0x3e000, 0x6000));

    // Range past the 64 GiB summary space must conservatively return false.
    const u64 past_space = u64{1} << SummarizedRangeSet<true>::SPACE_BITS;
    REQUIRE(!set.IsDefinitelyCleanLockFree(past_space - 0x1000, 0x2000));
    REQUIRE(!set.IsDefinitelyCleanLockFree(past_space, 0x1000));

    // Randomized check: whenever IsDefinitelyCleanLockFree returns true, Intersects must be false.
    std::mt19937_64 rng{2026};
    for (int step = 0; step < 2000; ++step) {
        const u64 addr = (rng() % 2048) * 0x800;
        const size_t size = 0x400 + (rng() % 8) * 0x800;
        if (rng() % 3 == 0) {
            set.Add(addr, size);
        } else if (rng() % 3 == 1) {
            set.Subtract(addr, size);
        } else if (rng() % 64 == 0) {
            set.Rebuild();
        }
        const u64 q_addr = (rng() % 2048) * 0x1000;
        const size_t q_size = (1 + (rng() % 8)) * 0x1000;
        if (set.IsDefinitelyCleanLockFree(q_addr, q_size)) {
            REQUIRE(!set.Intersects(q_addr, q_size));
        }
    }
}

TEST_CASE("AtomicPageBitmap tracks pages across word and L1 boundaries", "[video_core][nx2]") {
    AtomicPageBitmap bitmap;
    REQUIRE(!bitmap.ContainsAllLockFree(0x1000, 0x2000));

    // Cross a 64-page word boundary (0x40000).
    bitmap.SetPages(0x3f000, 0x3000);
    REQUIRE(bitmap.ContainsAllLockFree(0x3f000, 0x42000));
    REQUIRE(!bitmap.ContainsAllLockFree(0x3e000, 0x42000));
    REQUIRE(!bitmap.ContainsAllLockFree(0x3f000, 0x43000));

    // Clear middle page and verify containment fails.
    bitmap.ClearPages(0x40000, 0x1000);
    REQUIRE(!bitmap.ContainsAllLockFree(0x3f000, 0x42000));
    REQUIRE(bitmap.ContainsAllLockFree(0x3f000, 0x40000));
    REQUIRE(bitmap.ContainsAllLockFree(0x41000, 0x42000));

    // Cross a 128 MiB L1 block boundary (0x8000000).
    const u64 l1_edge = u64{1} << (AtomicPageBitmap::PAGE_BITS + AtomicPageBitmap::L2_SHIFT);
    bitmap.SetPages(l1_edge - 0x2000, 0x4000);
    REQUIRE(bitmap.ContainsAllLockFree(l1_edge - 0x2000, l1_edge + 0x2000));
    bitmap.ClearPages(l1_edge, 0x1000);
    REQUIRE(!bitmap.ContainsAllLockFree(l1_edge - 0x2000, l1_edge + 0x2000));
    REQUIRE(bitmap.ContainsAllLockFree(l1_edge - 0x2000, l1_edge));
    REQUIRE(bitmap.ContainsAllLockFree(l1_edge + 0x1000, l1_edge + 0x2000));

    // Out-of-space range (>= 64 GiB) must return false.
    const u64 past_space = u64{1} << AtomicPageBitmap::SPACE_BITS;
    REQUIRE(!bitmap.ContainsAllLockFree(past_space - 0x1000, past_space + 0x1000));
}

TEST_CASE("AtomicPageBitmap reports each touched page once", "[video_core][nx2]") {
    AtomicPageBitmap bitmap;
    // No block yet: nothing to mark.
    bitmap.TouchLockFree(0x1000, 0x2000);
    REQUIRE(!bitmap.TakeTouched(0x1000));

    bitmap.SetPages(0x3f000, 0x2000);
    REQUIRE(!bitmap.TakeTouched(0x3f000));
    bitmap.TouchLockFree(0x3f000, 0x41000);
    REQUIRE(bitmap.TakeTouched(0x3f000));
    REQUIRE(!bitmap.TakeTouched(0x3f000));
    REQUIRE(bitmap.TakeTouched(0x40000));
    REQUIRE(!bitmap.TakeTouched(0x41000));
    REQUIRE(bitmap.ContainsAllLockFree(0x3f000, 0x41000));
    REQUIRE(!bitmap.TakeTouched(u64{1} << AtomicPageBitmap::SPACE_BITS));
}
