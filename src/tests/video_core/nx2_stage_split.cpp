// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2_stage_split.h"

using namespace VideoCommon::Nx2Stages;
using VideoCommon::CacheType;
using VideoCommon::QueryPropertiesFlags;
using VideoCommon::QueryType;

TEST_CASE("Nx2StageSplit: a report a fence carries stays on B", "[video_core]") {
    constexpr auto none = QueryPropertiesFlags{};
    constexpr auto fence = QueryPropertiesFlags::IsAFence;
    constexpr auto timed = QueryPropertiesFlags::HasTimeout;
    for (const bool high : {false, true}) {
        // A fence report: CounterReport signals a fence (CommitCacheFlushes takes the buffer
        // cache mutex), whatever its type.
        REQUIRE(!QueryGoesToC(QueryType::Payload, fence, high));
        REQUIRE(!QueryGoesToC(QueryType::Payload, fence | timed, high));
        REQUIRE(!QueryGoesToC(QueryType::ZPassPixelCount64, fence, high));
        REQUIRE(!QueryGoesToC(QueryType::StreamingByteCount, fence | timed, high));
        // Counters without a fence go to C (their write waits for a later fence).
        REQUIRE(QueryGoesToC(QueryType::ZPassPixelCount64, none, high));
        REQUIRE(QueryGoesToC(QueryType::StreamingPrimitivesSucceeded, timed, high));
    }
    // A payload release: written at once on C, or kept for the next fence with high accuracy.
    REQUIRE(QueryGoesToC(QueryType::Payload, none, false));
    REQUIRE(QueryGoesToC(QueryType::Payload, timed, false));
    REQUIRE(!QueryGoesToC(QueryType::Payload, none, true));
    REQUIRE(!QueryGoesToC(QueryType::Payload, timed, true));
}

TEST_CASE("Nx2StageSplit: a report in a join notes the WaitForIdle flag", "[video_core]") {
    // T7c review finding 2: KeplerCompute's report runs its old body on A in a join; B's next
    // WaitForIdle must join (the query cache's sync takes the buffer cache mutex).
    REQUIRE(QueryNotesWfi(true, false));
    // C runs the half B sent: B noted it already, and the flag is B's.
    REQUIRE(!QueryNotesWfi(true, true));
    // Without cut c there is no flag.
    REQUIRE(!QueryNotesWfi(false, false));
    REQUIRE(!QueryNotesWfi(false, true));
}

TEST_CASE("Nx2StageSplit: C takes the buffer cache mutex only in a ParkB op", "[video_core]") {
    // T7d review k2-c-flushregion-bufferlock: a texture upload's ReadBlock flushes the buffer
    // cache from a record of C's.
    REQUIRE(!BufferLockAllowed(true, true, false, false));
    REQUIRE(BufferLockAllowed(true, true, true, false));
    // B and threads that are no stage.
    REQUIRE(BufferLockAllowed(true, false, false, false));
    // A outside its join forwards; inside it, the stages parked.
    REQUIRE(!BufferLockAllowed(true, false, false, true));
    // Without cut c (or the stages off) every thread as before.
    REQUIRE(BufferLockAllowed(false, true, false, false));
    REQUIRE(BufferLockAllowed(false, false, false, true));
    // Its flush there: the other caches still.
    REQUIRE(WithoutBufferCache(CacheType::All) == CacheType::NoBufferCache);
    REQUIRE(WithoutBufferCache(CacheType::NoTextureCache) ==
            (CacheType::QueryCache | CacheType::ShaderCache));
}

TEST_CASE("Nx2StageSplit: the puller's fences run in a join from B", "[video_core]") {
    // T9c (R2 F3): SignalFence, SyncOperation, SignalSyncPoint and SignalReference always.
    for (const bool force : {false, true}) {
        for (const bool async_check : {false, true}) {
            REQUIRE(FenceJoinsB(FenceCall::Signal, force, async_check));
            REQUIRE(FenceJoinsB(FenceCall::Sync, force, async_check));
            REQUIRE(FenceJoinsB(FenceCall::SyncPoint, force, async_check));
            REQUIRE(FenceJoinsB(FenceCall::Reference, force, async_check));
        }
    }
    // ReleaseFences: a forced one waits for the fences (SignalFence and its wait).
    REQUIRE(FenceJoinsB(FenceCall::Release, true, true));
    REQUIRE(FenceJoinsB(FenceCall::Release, true, false));
    // OnCommandListEnd's at each command list: nothing to do with the async check (Vulkan).
    REQUIRE(!FenceJoinsB(FenceCall::Release, false, true));
    // Without it the release checks the fences itself (the fence manager's).
    REQUIRE(FenceJoinsB(FenceCall::Release, false, false));
}

TEST_CASE("Nx2StageSplit: fences split only where their callback runs at once", "[video_core]") {
    REQUIRE(SplitsFences(true, false, false, true));
    REQUIRE(!SplitsFences(false, false, false, true));
    REQUIRE(!SplitsFences(true, true, false, true));
    REQUIRE(!SplitsFences(true, false, true, true));
    REQUIRE(!SplitsFences(true, false, false, false));
}

TEST_CASE("Nx2StageSplit: a cached write's texture half goes to C, its buffer half to B",
          "[video_core]") {
    // T9c (R2c review): OnCachedWrite / OnCacheInvalidation on B outside a join.
    REQUIRE(True(CpuWriteCaches & CacheType::TextureCache));
    REQUIRE(True(CpuWriteCaches & CacheType::BufferCache));
    REQUIRE(True(CpuWriteCaches & CacheType::ShaderCache));
    REQUIRE(False(CpuWriteCaches & CacheType::QueryCache));
    const CacheHalves cpu = SplitCaches(CpuWriteCaches);
    REQUIRE(cpu.c == CacheType::TextureCache);
    REQUIRE(cpu.b == (CacheType::BufferCache | CacheType::ShaderCache));
    // The memory manager's invalidations (InvalidateRegionB): the query cache C's too.
    const CacheHalves all = SplitCaches(CacheType::All);
    REQUIRE(all.c == (CacheType::TextureCache | CacheType::QueryCache));
    REQUIRE(all.b == (CacheType::BufferCache | CacheType::ShaderCache));
    REQUIRE(SplitCaches(CacheType::BufferCache).c == CacheType::None);
    REQUIRE(SplitCaches(CacheType::QueryCache).b == CacheType::None);
}

TEST_CASE("Nx2StageSplit: a write into a pool C reads", "[video_core]") {
    // omur-1: B's inline and constant buffer data writes (InlineToMemoryB, CbWriteJoinsB) against
    // the texture header and sampler pools (limit + 1 entries of 32 bytes).
    constexpr u64 Pool = 0x40000;
    REQUIRE(PoolEnd(Pool, 0) == Pool + 32);
    REQUIRE(PoolEnd(Pool, 15) == Pool + 16 * 32);
    // The last entry's last word.
    REQUIRE(WritesPool(Pool, 15, Pool + 16 * 32 - 4, 4));
    REQUIRE(WritesPool(Pool, 15, Pool - 4, 8));
    REQUIRE(WritesPool(Pool, 0, Pool - 0x100, 0x200));
    // Right after it and right before it.
    REQUIRE(!WritesPool(Pool, 15, Pool + 16 * 32, 4));
    REQUIRE(!WritesPool(Pool, 15, Pool - 4, 4));
    // No pool bound.
    REQUIRE(!WritesPool(0, 15, 0, 0x1000));
    // The sampler pool ends where C reads it: NVN's 4096 samplers beside 2^20 headers do not
    // stretch it over what follows (T7d review cbhook-1).
    REQUIRE(SamplerPoolLimit(false, 0xfffff, 0xfff) == 0xfff);
    REQUIRE(SamplerPoolLimit(true, 0xfffff, 0xfff) == 0xfffff);
    REQUIRE(!WritesPool(Pool, SamplerPoolLimit(false, 0xfffff, 0xfff), Pool + 0x1000 * 32, 4));
}

TEST_CASE("Nx2StageSplit: a write over a report C has not run waits for it", "[video_core]") {
    // T7c review finding 3: B sends C a payload release to X (seq 5: before the next packet),
    // then writes X itself; C would write the release after B's bytes.
    InFlightRanges writes;
    constexpr u64 X = 0x10000;
    writes.Note(X, X + 16, 5, 3);
    REQUIRE(writes.Overlaps(X + 8, X + 12, 4));
    REQUIRE(writes.Overlaps(X - 4, X + 1, 4));
    REQUIRE(!writes.Overlaps(X + 16, X + 32, 4));
    REQUIRE(!writes.Overlaps(X - 16, X, 4));
    // C ran the packet after it: done.
    REQUIRE(!writes.Overlaps(X, X + 16, 5));
    REQUIRE(writes.Size() == 0);
}

TEST_CASE("Nx2StageSplit: B knows the payload of a release C has not written yet", "[video_core]") {
    using Words = std::array<std::optional<u32>, 6>;
    constexpr u64 X = 0x10000;
    InFlightRanges writes;
    writes.Note(X, X + 16, 5, 3);
    Words words{};
    // Something else's write there.
    REQUIRE(!writes.ReleaseWords(X, words, 4, 0));
    writes.SetRelease(X, 7, 8, 1);
    writes.Note(X + 16, X + 32, 5, 3);
    writes.SetRelease(X + 16, 9, 4, 2);
    REQUIRE(writes.ReleaseWords(X, words, 4, 0));
    REQUIRE(words == Words{7U, 0U, std::nullopt, std::nullopt, 9U, std::nullopt});
    // C wrote the first one: guest memory has it, or what the game wrote since.
    words = {};
    REQUIRE(writes.ReleaseWords(X, words, 4, 1));
    REQUIRE(!words[0].has_value());
    REQUIRE(words[4] == 9U);
    // Its timestamp would land in the words asked for.
    words = {};
    REQUIRE(!writes.ReleaseWords(X + 8, words, 4, 0));
    // The last value counts; a short one's upper half is not known.
    writes.Note(X, X + 16, 6, 3);
    writes.SetRelease(X, 8, 8, 3);
    words = {};
    REQUIRE(writes.ReleaseWords(X, words, 4, 2));
    REQUIRE(words[0] == 8U);
    writes.Note(X, X + 16, 7, 3);
    writes.SetRelease(X, 8, 4, 4);
    words = {};
    REQUIRE(!writes.ReleaseWords(X, words, 4, 2));
    // C ran past all of them.
    REQUIRE(writes.ReleaseWords(X, words, 7, 0));
    REQUIRE(words == Words{});
}

TEST_CASE("Nx2StageSplit: a counter C writes from a later fence waits until cancelled",
          "[video_core]") {
    // T7c review finding 3, its fence part: C writes a payload release at once, a counter only once
    // a fence after it passed; running C's packet is not enough.
    REQUIRE(QueryWritesAtOnce(QueryType::Payload));
    REQUIRE(!QueryWritesAtOnce(QueryType::ZPassPixelCount64));
    REQUIRE(!QueryWritesAtOnce(QueryType::StreamingByteCount));
    InFlightRanges later;
    later.Note(0x1000, 0x1010, 5, 0);
    later.Note(0x2000, 0x2010, 6, 0);
    // Kept whatever C ran (B notes them with no seq to drop at).
    REQUIRE(later.Overlaps(0x1008, 0x1009, 0));
    // B's write there cancels the first (QueryCacheBase::InvalidateRegion in the join): gone.
    later.Forget(0x1004, 0x1008);
    REQUIRE(!later.Overlaps(0x1000, 0x1010, 0));
    REQUIRE(later.Overlaps(0x2000, 0x2001, 0));
    // A join drops those the query cache no longer holds.
    later.DropIf([](u64 begin, u64) { return begin == 0x2000; });
    REQUIRE(later.Size() == 0);
}

TEST_CASE("Nx2StageSplit: a held release is in flight until its ticket landed", "[video_core]") {
    // EDEN_NX2_REPORT_WAIT=3: the ranges' seq is the release's ticket.
    InFlightRanges holds;
    holds.Note(0x1000, 0x1010, 1, 0);
    holds.Note(0x2000, 0x2010, 2, 0);
    // The first word again before it landed: in flight until the newer one did.
    holds.Note(0x1000, 0x1010, 3, 0);
    REQUIRE(holds.Overlaps(0x1000, 0x1004, 1));
    REQUIRE(holds.Overlaps(0x2000, 0x2004, 1));
    REQUIRE(!holds.Overlaps(0x2000, 0x2004, 2));
    REQUIRE(holds.Overlaps(0x1000, 0x1004, 2));
    REQUIRE(!holds.Overlaps(0x1000, 0x1004, 3));
    REQUIRE(holds.Size() == 0);
}

TEST_CASE("Nx2StageSplit: in-flight ranges keep the last seq of a range", "[video_core]") {
    InFlightRanges pools;
    pools.Note(0x1000, 0x2000, 10, 0);
    pools.Note(0x8000, 0x9000, 10, 0);
    // The same two pools for the next draws: no new entry, their seq moves on.
    pools.Note(0x1000, 0x2000, 11, 0);
    pools.Note(0x8000, 0x9000, 12, 0);
    REQUIRE(pools.Size() == 2);
    REQUIRE(pools.Overlaps(0x1800, 0x1900, 10));
    REQUIRE(pools.Overlaps(0x1800, 0x1900, 0));
    REQUIRE(!pools.Overlaps(0x1800, 0x1900, 11));
    REQUIRE(pools.Overlaps(0x8800, 0x8900, 11));
    REQUIRE(pools.Any(11));
    REQUIRE(!pools.Any(12));
    pools.Note(0x1000, 0x2000, 13, 12);
    pools.Clear();
    REQUIRE(!pools.Any(0));
}

TEST_CASE("Nx2StageSplit: a page found clear of in-flight ranges is asked again after one comes",
          "[video_core]") {
    InFlightRanges ranges;
    REQUIRE(!ranges.Overlaps(0x5010, 0x5020, 0));
    REQUIRE(!ranges.Overlaps(0x6010, 0x6020, 0));
    // Over the end of the first page only.
    ranges.Note(0x4000, 0x5018, 1, 0);
    REQUIRE(ranges.Overlaps(0x5010, 0x5020, 0));
    REQUIRE(!ranges.Overlaps(0x5020, 0x5030, 0));
    REQUIRE(!ranges.Overlaps(0x6010, 0x6020, 0));
    // Another page of the same slot.
    REQUIRE(!ranges.Overlaps(0x15010, 0x15020, 0));
    REQUIRE(ranges.Overlaps(0x5010, 0x5020, 0));
    // Across two pages.
    REQUIRE(ranges.Overlaps(0x3ff8, 0x4008, 0));
}

TEST_CASE("Nx2StageSplit: in-flight ranges stay bounded while C runs on", "[video_core]") {
    InFlightRanges ranges;
    // Alternating ranges, C a packet behind: the list is pruned with what C ran.
    for (u64 seq = 1; seq <= 1000; ++seq) {
        const u64 base = (seq % 40) * 0x1000;
        ranges.Note(base, base + 0x100, seq, seq - 1);
    }
    REQUIRE(ranges.Size() <= 64);
    // What C has not run stays: the last one.
    REQUIRE(ranges.Overlaps(0, 0x1000 * 40, 999));
    // C far behind: nothing it has not run is dropped.
    InFlightRanges behind;
    for (u64 seq = 1; seq <= 100; ++seq) {
        behind.Note(seq * 0x1000, seq * 0x1000 + 0x10, seq, 0);
    }
    REQUIRE(behind.Size() == 100);
    REQUIRE(behind.Overlaps(0x1000, 0x1001, 0));
    REQUIRE(behind.Overlaps(100 * 0x1000, 100 * 0x1000 + 1, 99));
}

namespace {
GeometrySlot Stream(u8 slot, u64 buffer) {
    return {.slot = slot, .stride = 16, .buffer = buffer, .offset = 0x40, .size = 0x1000};
}
} // namespace

TEST_CASE("Nx2StageSplit: B sends every vertex stream after binds C did not see", "[video_core]") {
    // The stages began, a join's old setup, a light attempt that fell back.
    REQUIRE(GeometryForced(true, 7, 7));
    // Once per command buffer of C's (the use marks, CanReorderUpload).
    REQUIRE(GeometryForced(false, 8, 7));
    // Else only the streams B's replica has dirty.
    REQUIRE(!GeometryForced(false, 7, 7));
}

TEST_CASE("Nx2StageSplit: the geometry mirror binds again what the command buffer lost",
          "[video_core]") {
    GeometryMirror mirror;
    // Packet 1 binds streams 0 and 1 (both live) and an index buffer, replayed at tick 5.
    const GeometrySlot first[] = {Stream(0, 0xa0), Stream(1, 0xa1),
                                  {.slot = GeometryMirror::IndexSlot, .buffer = 0xb0}};
    REQUIRE(mirror.Apply(first, 0b11, 5, false) == 0b11);
    REQUIRE(mirror.Known() == 0b11);
    REQUIRE(!mirror.RebindIndex(5));
    // A submission (tick 6) dropped everything: the live streams and the index bind again.
    REQUIRE(mirror.Rebind(0b11, 0b11) == 0b11);
    REQUIRE(mirror.Missing(0b11, 0b11) == 0);
    REQUIRE(mirror.RebindIndex(6));
    REQUIRE(mirror.Vertex(1).buffer == 0xa1);
    REQUIRE(mirror.Vertex(1).stride == 16);
    REQUIRE(mirror.Index().buffer == 0xb0);
    // Only the dirty ones: a stream whose bind is still in the command buffer stays.
    REQUIRE(mirror.Rebind(0b11, 0b10) == 0b10);

    // Packet 2 binds stream 1 again only (stream 0 kept, B's flag clean): the mirror keeps 0.
    const GeometrySlot second[] = {Stream(1, 0xc1)};
    REQUIRE(mirror.Apply(second, 0b11, 6, false) == 0b10);
    REQUIRE(mirror.Vertex(0).buffer == 0xa0);
    REQUIRE(mirror.Vertex(1).buffer == 0xc1);
    // Its index buffer is its own: none in a packet without one.
    REQUIRE(!mirror.RebindIndex(7));
}

TEST_CASE("Nx2StageSplit: the geometry mirror drops the streams B stopped using",
          "[video_core]") {
    // T3 R2 geometri-2: a stream B no longer binds may name a buffer since freed.
    GeometryMirror mirror;
    const GeometrySlot both[] = {Stream(0, 0xa0), Stream(3, 0xa3)};
    mirror.Apply(both, 0b1001, 1, false);
    // Stream 3 disabled (vertex_live): never bound again from the mirror.
    mirror.Apply({}, 0b0001, 1, false);
    REQUIRE(mirror.Known() == 0b0001);
    REQUIRE(mirror.Rebind(0b1001, 0b1001) == 0b0001);
    // Live but unknown (not expected): left alone, reported.
    REQUIRE(mirror.Missing(0b1001, 0b1001) == 0b1000);
    // Live again: B's flag was dirty (disabled streams are never bound), so it binds it first.
    const GeometrySlot again[] = {Stream(3, 0xd3)};
    mirror.Apply(again, 0b1001, 2, false);
    REQUIRE(mirror.Rebind(0b1001, 0b1001) == 0b1001);
    REQUIRE(mirror.Vertex(3).buffer == 0xd3);
    // Transform feedback slots (Joined draws only) are not the mirror's.
    const GeometrySlot feedback[] = {{.slot = 33, .buffer = 0xe0}};
    REQUIRE(mirror.Apply(feedback, 0b1001, 3, false) == 0);
    mirror.Clear();
    REQUIRE(mirror.Known() == 0);
    REQUIRE(!mirror.RebindIndex(3));
}

TEST_CASE("Nx2StageSplit: the live streams ride in the draw's head", "[video_core]") {
    StageDrawWriter writer;
    writer.Begin();
    writer.Head().vertex_live = 0x8000'0005;
    writer.AddGeometry(Stream(2, 0xa2));
    std::vector<u64> words(writer.Words());
    writer.WriteTo(words.data());
    const StageDrawReader reader{words.data(), static_cast<u32>(words.size())};
    REQUIRE(reader.Head().vertex_live == 0x8000'0005);
    REQUIRE(reader.Geometry().size() == 1);
    REQUIRE(reader.Geometry()[0].buffer == 0xa2);
}

TEST_CASE("Nx2StageSplit: binds B replayed in a join bind again before the draw",
          "[video_core]") {
    // T3 R2 birakma-1: the record owner hook replayed the packet's binds, a submission may have
    // followed; C does not know which command buffer they went to.
    GeometryMirror mirror;
    const GeometrySlot slots[] = {Stream(2, 0xa2), {.slot = GeometryMirror::IndexSlot, .buffer = 0xb0}};
    // The streams to bind again are returned (the caller sets their flags dirty).
    REQUIRE(mirror.Apply(slots, 0b100, 9, true) == 0b100);
    REQUIRE(mirror.Rebind(0b100, 0b100) == 0b100);
    // The index buffer binds again even at the same tick.
    REQUIRE(mirror.RebindIndex(9));
}
