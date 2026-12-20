// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/nx2_slow_frame.h"
#include "video_core/buffer_cache/nx2_list_predictions.h"
#include "video_core/buffer_cache/storage_descriptor.h"
#include "video_core/buffer_cache/vertex_stream_mask.h"
#include "video_core/buffer_cache/tracked_write_stamps.h"
#include "video_core/buffer_cache/usage_tracker.h"
#include "video_core/engines/engine_interface.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/gpu_command_completion.h"
#include "video_core/nx2_ab_experiments.h"
#include "video_core/nx2_draw_options.h"
#include "video_core/nx2_profile_counters.h"
#include "video_core/page_filter.h"
#include "video_core/renderer_vulkan/descriptor_snapshot.h"
#include "video_core/renderer_vulkan/dynamic_enables.h"
#include "video_core/nx2_list_read.h"
#include "video_core/nx2_resident_grid.h"
#include "video_core/nx2_stage_ring.h"
#include "video_core/query_cache/fence_operations.h"
#include "video_core/renderer_vulkan/nx2_submission_queue.h"
#include "video_core/renderer_vulkan/recording_queue.h"
#include "video_core/renderer_vulkan/rescaling_mask.h"
#include "video_core/renderer_vulkan/stage_image_layout.h"
#include "video_core/renderer_vulkan/vertex_input_key.h"

namespace {
using namespace VideoCommon::Nx2Stages;

struct StorageTestMemory {
    std::array<u32, 4> words{0x12345678, 0x34, 0x1000, 0x42};
    u32 blocks{};
    u32 scalars{};

    bool shim{};
    bool page_available{};

    const u8* TryReadPage(GPUVAddr address, size_t bytes) const {
        REQUIRE(address == 0x2000);
        REQUIRE(bytes == sizeof(words));
        return page_available ? reinterpret_cast<const u8*>(words.data()) : nullptr;
    }

    bool ReadWordsUnsafe(GPUVAddr address, u32* dest, size_t count) {
        REQUIRE(address == 0x2000);
        REQUIRE(count == words.size());
        ++blocks;
        std::memcpy(dest, words.data(), sizeof(words));
        if (shim) {
            dest[0] = 99;
        }
        return !shim;
    }

    template <typename T>
    T Read(GPUVAddr address) {
        REQUIRE((address == 0x2000 || address == 0x2008));
        ++scalars;
        T result;
        std::memcpy(&result, words.data() + (address - 0x2000) / sizeof(u32), sizeof(T));
        return result;
    }
};

/// Ends the test run when a test hangs (a deadlock), instead of waiting forever: after
/// NX2_TEST_WATCHDOG seconds (default 120).
class Watchdog {
public:
    explicit Watchdog(const char* name_)
        : thread{[name = name_](std::stop_token token) {
              const char* value = std::getenv("NX2_TEST_WATCHDOG");
              const int seconds = value != nullptr ? std::atoi(value) : 120;
              std::mutex mutex;
              std::condition_variable_any condition;
              std::unique_lock lock{mutex};
              condition.wait_for(lock, token, std::chrono::seconds{seconds}, [] { return false; });
              if (!token.stop_requested()) {
                  std::printf("FAILED %s: no progress in %d s (deadlock)\n", name, seconds);
                  std::fflush(stdout);
                  std::_Exit(1);
              }
          }} {}

private:
    std::jthread thread;
};

/// Checks made on the stages' threads (the test's REQUIRE is for the main thread): counted,
/// the first few printed, required to be none at the end.
std::atomic<u32> g_failures{};
void Expect(bool ok, const char* what, u64 a = 0, u64 b = 0) {
    if (!ok && g_failures.fetch_add(1) < 8) {
        std::printf("  check failed: %s (%llu, %llu)\n", what, static_cast<unsigned long long>(a),
                    static_cast<unsigned long long>(b));
    }
}

void Spin(u32 count) {
    for (u32 i = 0; i < count; ++i) {
        RingPause();
    }
}

struct CbWrite {
    u64 address;
    std::vector<u32> data;
};

/// The stages' handler of the tests: logs what each stage got.
struct FakeHandler {
    using Scopes = RingWaitScopes;

    struct Log {
        std::vector<u64> deltas;
        u64 target{};
        std::vector<CbWrite> cb;
        std::vector<std::pair<u64, u64>> exec;
        u64 last_mark{};
        u32 marks{};
        u32 caught_up_marks{};
        u32 verifies{};
    };

    /// A's register capture (the main thread is A).
    std::vector<u64> capture;
    std::array<Log, 3> logs{};
    std::atomic<u32> threads{};
    std::atomic<u32> bad_sequences{};
    std::atomic<u32> parks{};
    /// Bytes written to each stage's ring (by its one producer).
    std::array<size_t, 3> wrote{};
    const u32* cb_source{};
    bool borrowed_cb{};
    /// Called by Mark (the last stage), if set.
    void (*on_mark)(u64 position){};
    /// Called by Verify, if set.
    void (*on_verify)(u8 stage){};
    /// Called by BoundaryWork (C at a record boundary, asked), if set.
    void (*on_boundary)(){};
    /// Hazard reports by kind (StageHazard).
    std::array<std::atomic<u32>, 2> hazards{};
    /// STAGE_CHECK's reports of a join from B that lasts (JoinStall), the last one's wait, the
    /// ones with C stuck.
    std::atomic<u32> join_stalls{};
    std::atomic<u64> join_stall_ms{};
    std::atomic<u32> join_stuck{};

    u32 PendingDeltas() {
        return static_cast<u32>(capture.size());
    }
    void TakeDeltas(u64* out, u32 count) {
        Expect(count == capture.size(), "TakeDeltas takes everything", count, capture.size());
        std::memcpy(out, capture.data(), size_t{count} * sizeof(u64));
        capture.clear();
    }
    void Apply(u8 stage, const u64* words, u32 count) {
        logs[stage].deltas.insert(logs[stage].deltas.end(), words, words + count);
    }
    void Target(u8 stage, u64 primary) {
        logs[stage].target = primary;
    }
    void CbData(u8 stage, u64 address, const u32* data, u32 count) {
        borrowed_cb = data == cb_source;
        logs[stage].cb.push_back({address, std::vector<u32>(data, data + count)});
    }
    void ExecA(u64 position, u64 words) {
        logs[StageIdB].exec.emplace_back(position, words);
    }
    void Mark(u8 stage, u64 position, bool caught_up) {
        Log& log = logs[stage];
        Expect(position > log.last_mark, "marks reach consumed in order", position, log.last_mark);
        log.last_mark = position;
        ++log.marks;
        log.caught_up_marks += caught_up ? 1 : 0;
        if (on_mark != nullptr) {
            on_mark(position);
        }
    }
    void Verify(u8 stage) {
        ++logs[stage].verifies;
        if (on_verify != nullptr) {
            on_verify(stage);
        }
    }
    void BadSequence(u8, u16, u16) {
        ++bad_sequences;
    }
    void ThreadStart(u8) {
        ++threads;
    }
    void Report(u8) {}
    void Busy(u8, bool) {}
    void Wrote(u8 stage, size_t bytes) {
        wrote[stage] += bytes;
    }
    void Parked() {
        ++parks;
    }
    void Hazard(u8, StageHazard what, u64, u64) {
        ++hazards[static_cast<size_t>(what)];
    }
    void BoundaryWork() {
        if (on_boundary != nullptr) {
            on_boundary();
        }
    }
    void JoinStall(u64, u64, u64 ms, bool stuck) {
        // A wait's first report (after WatchFirst, before WatchEvery) has no report before it.
        Expect(!stuck || ms >= static_cast<u64>(WatchEvery.count()),
               "a wait's first report finds C stuck on nothing", ms);
        join_stall_ms = ms;
        join_stuck += stuck ? 1 : 0;
        ++join_stalls;
    }
};

/// Small rings: records wrap and producers wait for room.
using TestPipeline = StagePipeline<FakeHandler, 4096, 2048>;

FakeHandler* g_handler{};
TestPipeline* g_pipe{};

/// What the Call records ran, in order, on B and on C (each list written by its stage only).
std::vector<u64> g_ran_b;
std::vector<u64> g_ran_c;
/// Deltas B had applied when each call ran.
std::vector<size_t> g_deltas_at_call;

void ResetGlobals(FakeHandler& handler, TestPipeline& pipe) {
    g_handler = &handler;
    g_pipe = &pipe;
    g_ran_b.clear();
    g_ran_c.clear();
    g_deltas_at_call.clear();
    g_failures = 0;
}

void RanOnB(const u64* payload, u32 words) {
    Expect(words == 1, "a call gets its payload's size", words, 1);
    g_ran_b.push_back(payload[0]);
    g_deltas_at_call.push_back(g_handler->logs[StageIdB].deltas.size());
}

void RanOnC(const u64* payload, u32 words) {
    Expect(words >= 1, "a call gets its payload's size", words, 1);
    g_ran_c.push_back(payload[0]);
}

void PostCallB(TestPipeline& pipe, RecordThunk thunk, u64 value) {
    u64* const body = pipe.BeginB(RecordKind::Call, 2);
    body[0] = reinterpret_cast<u64>(thunk);
    body[1] = value;
    pipe.EndB();
}

/// From B: a call record for C.
void PostCallC(TestPipeline& pipe, RecordThunk thunk, u64 value, u32 extra_words = 0) {
    u64* const body = pipe.BeginC(RecordKind::Call, 2 + extra_words);
    body[0] = reinterpret_cast<u64>(thunk);
    body[1] = value;
    for (u32 i = 0; i < extra_words; ++i) {
        body[2 + i] = value + i;
    }
    pipe.EndC();
}

void PostMarkB(TestPipeline& pipe, u64 position, bool caught_up) {
    u64* const body = pipe.BeginB(RecordKind::Mark, 1, caught_up ? MarkCaughtUp : 0);
    body[0] = position;
    pipe.EndB();
}

/// A: everything sent ran on the stages (a join with nothing to do).
void Drain(TestPipeline& pipe) {
    pipe.JoinAEnd(pipe.JoinABegin());
}

} // Anonymous namespace

TEST_CASE("GPU profile draw categories occupy distinct counter slots", "[video_core]") {
    namespace Profile = VideoCommon::Nx2Profile;
    using Counter = Profile::Counter;
    constexpr size_t width = static_cast<size_t>(Profile::DrawChange::Count);
    constexpr size_t direct = static_cast<size_t>(Counter::DrawChangeDirect);
    constexpr size_t indirect = static_cast<size_t>(Counter::DrawChangeIndirect);
    STATIC_REQUIRE(indirect == direct + width);
    STATIC_REQUIRE(static_cast<size_t>(Counter::LightDraws) == indirect + width);
    Profile::CounterValues counters{};
    STATIC_REQUIRE(std::tuple_size_v<Profile::CounterValues> == static_cast<size_t>(Counter::Count));
    counters.at(direct + width - 1) = 1;
    counters.at(indirect + width - 1) = 2;
    counters.at(static_cast<size_t>(Counter::SetPayloadsRetained)) = 3;
    CHECK(counters.at(indirect) == 0);
    CHECK(counters.at(static_cast<size_t>(Counter::LightDraws)) == 0);
    CHECK(counters.at(static_cast<size_t>(Counter::SetPayloadsRetained)) == 3);
}

TEST_CASE("List capture keeps Vulkan snapshots within one page and 64 words", "[video_core]") {
    using namespace Tegra::ListRead;
    CHECK(Select(0xf00, 256, false, true) == Path::Snapshot);
    CHECK(Select(0xf04, 256, false, true) == Path::Owner);
    CHECK(Select(0xf04, 256, true, false) == Path::Drain);
    CHECK(Select(0, 260, false, false) == Path::Drain);
    CHECK(Select(0, 1024, true, false) == Path::Owner);
    CHECK(Select(0, 1028, true, false) == Path::Drain);
    CHECK(Select(0, 319 * 4, false, true) == Path::Owner);
    CHECK(Select(0, 380 * 4, false, true) == Path::Owner);
    CHECK(Select(0, 4098 * 4, true, true) == Path::Owner);
    CHECK(Select(0, 35444 * 4, true, true) == Path::Owner);
    CHECK(Select(0, 35444 * 4, false, true) == Path::Drain);
    CHECK(Select(0, 32768, false, true) == Path::Owner);
    CHECK(Select(0, 32772, false, true) == Path::Drain);
    CHECK(Select(0, 262144, true, true) == Path::Owner);
    CHECK(Select(0, 262148, true, true) == Path::Drain);
    CHECK(Select(0, 0, false, true) == Path::Drain);
    CHECK(Select(0, 3, true, true) == Path::Drain);
    CHECK(Select(~u64{3}, 4, true, true) == Path::Drain);
}

TEST_CASE("List capture checks C hazards on each mapped page", "[video_core]") {
    std::vector<std::pair<u64, size_t>> visits;
    const auto held = [&](u64 address, size_t bytes) {
        visits.emplace_back(address, bytes);
        return address == 0x2000;
    };
    CHECK(Tegra::ListRead::AnyPage(0xffc, 4108, held));
    const decltype(visits) expected{{0xffc, 4}, {0x1000, 4096}, {0x2000, 8}};
    CHECK(visits == expected);
    visits.clear();
    CHECK_FALSE(Tegra::ListRead::AnyPage(0xffc, 4100, held));
    CHECK(visits.size() == 2);
}

TEST_CASE("First list reads stay ordered across suspended channels", "[video_core]") {
    Tegra::ListRead::FirstReadPages pages;
    CHECK(pages.NeedsCapture(63, 10));
    CHECK(pages.NeedsCapture(64, 10));
    pages.Retire(9);
    CHECK(pages.NeedsCapture(63, 10));
    CHECK(pages.NeedsCapture(63, 12));
    pages.Retire(10);
    CHECK_FALSE(pages.NeedsCapture(64, 12));
    CHECK(pages.NeedsCapture(63, 12));
    pages.Retire(12);
    CHECK_FALSE(pages.NeedsCapture(63, 15));
    CHECK(pages.NeedsCapture(65, 15));
    pages.Reset();
    pages.Retire(15);
    CHECK(pages.NeedsCapture(63, 16));
    CHECK(pages.NeedsCapture(65, 16));
    CHECK(pages.NeedsCapture(1ULL << 24, 16));
    pages.Retire(16);
    CHECK(pages.NeedsCapture(1ULL << 24, 17));
}

TEST_CASE("GPU wait sources partition scheduler time and reset each frame", "[video_core]") {
    namespace Slow = Common::Nx2SlowFrame;
    using Slow::Counter;
    using Slow::GpuWaitSource;

    (void)Slow::Take();
    Slow::AddGpuWait(GpuWaitSource::Descriptor, 0);
    Slow::AddGpuWait(GpuWaitSource::Fence, Slow::NowNs() - 1'000'000);
    Slow::AddGpuWait(GpuWaitSource::Fence, Slow::NowNs() - 2'000'000);
    Slow::AddGpuWait(GpuWaitSource::BufferReuse, Slow::NowNs() - 3'000'000);
    Slow::AddWait(Counter::WorkerWaits, Counter::WorkerWaitNs, Counter::WorkerWaitMaxNs,
                  Slow::NowNs() - 4'000'000);

    const auto [values, waits] = Slow::Take();
    const auto fence = waits[static_cast<size_t>(GpuWaitSource::Fence)];
    const auto buffer = waits[static_cast<size_t>(GpuWaitSource::BufferReuse)];
    CHECK(fence >= 3'000'000);
    CHECK(buffer >= 3'000'000);
    CHECK(waits[static_cast<size_t>(GpuWaitSource::Descriptor)] == 0);
    CHECK(values[static_cast<size_t>(Counter::FenceWaits)] == 2);
    CHECK(values[static_cast<size_t>(Counter::FenceWaitMaxNs)] >= 2'000'000);
    CHECK(values[static_cast<size_t>(Counter::GpuWaits)] == 1);
    CHECK(values[static_cast<size_t>(Counter::GpuWaitNs)] == buffer);
    CHECK(values[static_cast<size_t>(Counter::GpuWaitMaxNs)] >= buffer);
    CHECK(values[static_cast<size_t>(Counter::WorkerWaitNs)] >= 4'000'000);

    const auto next = Slow::Take();
    CHECK(next.values[static_cast<size_t>(Counter::GpuWaitNs)] == 0);
    CHECK(next.values[static_cast<size_t>(Counter::GpuWaits)] == 0);
    CHECK(next.values[static_cast<size_t>(Counter::GpuWaitMaxNs)] == 0);
    CHECK(next.values[static_cast<size_t>(Counter::FenceWaits)] == 0);
    CHECK(next.gpu_wait_ns[static_cast<size_t>(GpuWaitSource::Fence)] == 0);
}

TEST_CASE("Storage binding shares its descriptor read with light draw tracking", "[video_core]") {
    StorageTestMemory memory;
    std::array<u32, 4> captured{};
    const auto tracked = VideoCommon::ReadStorageDescriptor(memory, 0x2000, captured.data());
    REQUIRE(captured == memory.words);
    REQUIRE(memory.blocks == 1);
    REQUIRE(memory.scalars == 0);
    REQUIRE(tracked.address == 0x3412345678ULL);
    REQUIRE(tracked.next_qword == 0x4200001000ULL);

    const auto plain = VideoCommon::ReadStorageDescriptor(memory, 0x2000, nullptr);
    REQUIRE(plain.address == tracked.address);
    REQUIRE(plain.next_qword == tracked.next_qword);
    REQUIRE(memory.scalars == 2);

    memory.words = {0, 0, 0x800, 0};
    const auto empty = VideoCommon::ReadStorageDescriptor(memory, 0x2000, captured.data());
    REQUIRE(empty.address == 0);
    REQUIRE(captured == memory.words);
    REQUIRE(memory.blocks == 2);
    REQUIRE(memory.scalars == 2);
    REQUIRE(VideoCommon::ReadStorageDescriptor(memory, 0x2000, nullptr).address == 0);
    REQUIRE(memory.scalars == 3);

    memory.shim = true;
    const auto shim = VideoCommon::ReadStorageDescriptor(memory, 0x2000, captured.data());
    REQUIRE(shim.address == 0);
    REQUIRE(captured[0] == 99);
    REQUIRE(memory.scalars == 4);
}

TEST_CASE("Raw storage reads use one page and fall back to scalar reads", "[video_core]") {
    StorageTestMemory memory;
    memory.page_available = true;
    const auto direct = VideoCommon::ReadStorageDescriptor(memory, 0x2000, nullptr, true);
    CHECK(direct.address == 0x3412345678ULL);
    CHECK(direct.next_qword == 0x4200001000ULL);
    CHECK(memory.scalars == 0);
    memory.words[2] = 0x2000;
    const auto fresh = VideoCommon::ReadStorageDescriptor(memory, 0x2000, nullptr, true);
    CHECK(fresh.next_qword == 0x4200002000ULL);
    memory.page_available = false;
    const auto fallback = VideoCommon::ReadStorageDescriptor(memory, 0x2000, nullptr, true);
    CHECK(fallback.address == fresh.address);
    CHECK(fallback.next_qword == fresh.next_qword);
    CHECK(memory.scalars == 2);
    memory.page_available = true;
    memory.words = {0, 0, 123, 456};
    const auto empty = VideoCommon::ReadStorageDescriptor(memory, 0x2000, nullptr, true);
    CHECK(empty.address == 0);
    CHECK(empty.next_qword == 0);
    memory.shim = true;
    std::array<u32, 4> capture{};
    const auto shim = VideoCommon::ReadStorageDescriptor(memory, 0x2000, capture.data(), true);
    CHECK(shim.address == 0);
    CHECK(capture[0] == 99);
    CHECK(memory.scalars == 3);
}

TEST_CASE("Compute storage masks require supported slots and live constant buffers", "[video_core]") {
    using VideoCommon::ComputeStorageLayout;
    struct Descriptor {
        u32 cbuf_index{};
        u32 count{1};
        bool is_written{};
    };
    std::array<Descriptor, 32> descriptors{};
    descriptors[31] = {7, 1, true};
    descriptors[2].is_written = true;
    const auto layout = ComputeStorageLayout::Build(descriptors);
    CHECK(layout.enabled == 0xffffffffU);
    CHECK(layout.written == 0x80000004U);
    CHECK(layout.CanBind(0x81, false));
    CHECK_FALSE(layout.CanBind(1, false));
    CHECK_FALSE(layout.CanBind(0xff, true));
    descriptors[31].cbuf_index = 8;
    CHECK_FALSE(ComputeStorageLayout::Build(descriptors).valid);
    descriptors[31] = {0, 2, false};
    CHECK_FALSE(ComputeStorageLayout::Build(descriptors).valid);
    const std::array<Descriptor, 33> too_many{};
    CHECK_FALSE(ComputeStorageLayout::Build(too_many).valid);
    const std::array<Descriptor, 0> empty{};
    CHECK(ComputeStorageLayout::Build(empty).CanBind(0, false));
}

TEST_CASE("A gather sees uploads through other bindings in the same tick", "[video_core]") {
    struct Source {
        u64 write_tick;
        u64 content_serial;
    };
    std::array sources{Source{7, 1}, Source{7, 2}};
    const auto key = [&] { return VideoCommon::GatherContentKey(sources); };
    const u64 original = key();
    CHECK(key() == original);
    sources[0].content_serial = 3;
    const u64 partial = key();
    CHECK(partial != original);
    sources[1].content_serial = 4;
    CHECK(key() != partial);
    CHECK(key() != original);
}

TEST_CASE("A light draw cannot reuse a pass after descriptor exhaustion", "[video_core]") {
    struct Recorder {
        u64 generation{};
        bool active{true};
        u64 StateInvalidations() const { return generation; }
        bool IsRenderPassActive() const { return active; }
    } recorder;
    CHECK(Vulkan::PrepareLightDescriptors(recorder, [] { return true; }));
    CHECK_FALSE(Vulkan::PrepareLightDescriptors(recorder, [] { return false; }));
    CHECK_FALSE(Vulkan::PrepareLightDescriptors(recorder, [&] {
        ++recorder.generation;
        return true;
    }));
    CHECK_FALSE(Vulkan::PrepareLightDescriptors(recorder, [&] {
        recorder.active = false;
        return true;
    }));
}

TEST_CASE("Tracked writes stamp both sides of a slice boundary", "[video_core]") {
    VideoCommon::TrackedWriteStamps writes;
    constexpr auto slice = VideoCommon::TrackedWriteStamps::Slice;
    constexpr auto region = VideoCommon::TrackedWriteStamps::Region;
    writes.Mark(slice - 1, 2, 5);
    CHECK_FALSE(writes.Clean(0, 0, 4));
    CHECK_FALSE(writes.Clean(slice, slice, 4));
    CHECK(writes.Clean(slice * 2, region - 1, 4));
    writes.Mark(region - 1, 1, 6);
    CHECK_FALSE(writes.Clean(0, region - 1, 5));
    CHECK(writes.Clean(0, region - slice - 1, 5));
    CHECK(writes.Clean(0, region - 1, 6));
}

TEST_CASE("Descriptor snapshots expire on payload reuse and mode changes", "[video_core]") {
    Vulkan::DescriptorSnapshot<u32> snapshot;
    std::array<u32, 3> first{1, 2, 3};
    auto next = first;
    CHECK_FALSE(snapshot.Matches(next.data(), 3, 1));
    snapshot.Remember(first.data(), 3, 1);
    CHECK(snapshot.Matches(next.data(), 3, 1));
    CHECK_FALSE(snapshot.Matches(next.data(), 2, 1));
    CHECK_FALSE(snapshot.Matches(next.data(), 3, 0));
    next[2] = 4;
    CHECK_FALSE(snapshot.Matches(next.data(), 3, 1));
    first = next; // Same storage after queue wrap.
    CHECK_FALSE(snapshot.Matches(next.data(), 3, 2));
    snapshot.Remember(first.data(), 3, 0);
    first[0] = 42;
    CHECK(snapshot.Matches(next.data(), 3, 0));
    CHECK_FALSE(snapshot.Matches(first.data(), 3, 0));
    CHECK_FALSE(snapshot.Matches(next.data(), 3, 2));
}

TEST_CASE("GPU write collisions require matching ownership and tracking epochs", "[video_core]") {
    VideoCommon::WrittenMemoEntry entry{100, 200, 1, 2, 3, 4, false};
    CHECK(entry.Covers(101, 190, 1, 3, 4, 5));
    CHECK(entry.MatchesPrevious(100, 200, 1, 3, 4, 2));
    CHECK_FALSE(entry.MatchesPrevious(101, 200, 1, 3, 4, 2));
    CHECK_FALSE(entry.MatchesPrevious(100, 201, 1, 3, 4, 2));
    CHECK_FALSE(entry.MatchesPrevious(100, 200, 2, 3, 4, 2));
    CHECK_FALSE(entry.MatchesPrevious(100, 200, 1, 4, 4, 2));
    CHECK_FALSE(entry.MatchesPrevious(100, 200, 1, 3, 5, 2));
    CHECK_FALSE(entry.MatchesPrevious(100, 200, 1, 3, 4, 3));
    entry.has_cpu_read = true;
    CHECK_FALSE(entry.Covers(100, 200, 1, 3, 4, 3));
}

TEST_CASE("Active render targets preserve color then depth order", "[video_core]") {
    for (u32 mask = 0; mask < 512; ++mask) {
        std::vector<size_t> expected;
        std::vector<size_t> visited;
        for (size_t i = 0; i < 9; ++i) {
            if (mask & (1U << i)) {
                expected.push_back(i);
            }
        }
        VideoCommon::VisitActiveTargets<8>(
            mask, [&](size_t index) { visited.push_back(index); }, [&] { visited.push_back(8); });
        CHECK(visited == expected);
    }
}

TEST_CASE("Raster changes replay only touched commands in order", "[video_core]") {
    for (u32 mask = 0; mask < 8; ++mask) {
        const Vulkan::RasterChanges changes{bool(mask & 1), bool(mask & 2), bool(mask & 4)};
        u32 result = 0;
        changes.Apply(result, [](u32& n) { n = 10 * n + 1; }, [](u32& n) { n = 10 * n + 2; },
                      [](u32& n) { n = 10 * n + 3; });
        constexpr std::array<u32, 8> expected{0, 1, 2, 12, 3, 13, 23, 123};
        CHECK(result == expected[mask]);
        CHECK(changes.Count() == std::popcount(mask));
    }
}

TEST_CASE("Read page backups require the exact page and expire on reset", "[video_core]") {
    std::array<u8, 4096> bytes{};
    VideoCommon::ReadPageBackup entry{65, bytes.data()};
    CHECK(entry.Lookup(65, 4095) == bytes.data() + 4095);
    CHECK_FALSE(entry.Lookup(1, 0));
    entry = {};
    CHECK_FALSE(entry.Lookup(65, 0));
}

TEST_CASE("Paired uniforms only reuse live byte-identical snapshots", "[video_core]") {
    struct Slice {
        u64 tick, serial;
        DAddr device_addr;
        u32 size;
        std::array<u8, 4> bytes;
    } slice{5, 1, 4096, 4, {1, 2, 3, 4}};
    auto bytes = slice.bytes;
    using VideoCommon::MatchesUniformSnapshot;
    CHECK(MatchesUniformSnapshot(slice, 5, 4096, bytes.data(), 4));
    CHECK_FALSE(MatchesUniformSnapshot(slice, 6, 4096, bytes.data(), 4));
    CHECK_FALSE(MatchesUniformSnapshot(slice, 5, 8192, bytes.data(), 4));
    CHECK_FALSE(MatchesUniformSnapshot(slice, 5, 4096, bytes.data(), 3));
    bytes[3] = 0;
    CHECK_FALSE(MatchesUniformSnapshot(slice, 5, 4096, bytes.data(), 4));
    slice.serial = 0;
    CHECK_FALSE(MatchesUniformSnapshot(slice, 5, 4096, slice.bytes.data(), 4));
}

TEST_CASE("AB experiment groups allow individual overrides", "[video_core]") {
    using namespace VideoCommon::AbExperiments;
    CHECK_FALSE(Select(Bindings, nullptr, nullptr));
    CHECK(Select(Bindings, nullptr, "1"));
    CHECK_FALSE(Select(Frame, nullptr, "1"));
    CHECK_FALSE(Select(Bindings, nullptr, "2"));
    CHECK(Select(Frame, nullptr, "2"));
    CHECK(Select(Bindings, nullptr, "3"));
    CHECK(Select(Frame, nullptr, "3"));
    CHECK_FALSE(Select(Frame, "0", "3"));
    CHECK(Select(Bindings, "1", "2"));
    CHECK_FALSE(Select(Frame, nullptr, "30"));
}

TEST_CASE("Detached destruction retains ownership through the original expiry tick", "[video_core]") {
    VideoCommon::DelayedDestructionRing<std::shared_ptr<int>, 3> ring;
    auto first = std::make_shared<int>(1);
    std::weak_ptr<int> weak = first;
    ring.Push(std::move(first));
    std::vector<std::shared_ptr<int>> expired;
    ring.TakeExpired(expired);
    CHECK(expired.empty());
    ring.Tick();
    CHECK_FALSE(weak.expired());
    ring.TakeExpired(expired);
    REQUIRE(expired.size() == 1);
    CHECK_FALSE(weak.expired());
    expired.clear();
    CHECK(weak.expired());
}

TEST_CASE("Query page negatives preserve overlapping and out-of-domain ranges", "[video_core]") {
    VideoCommon::PageFilter pages;
    pages.Mark(0x3fffe, 4);
    CHECK(pages.Any(0x3ffff, 1));
    CHECK(pages.Any(0x40000, 1));
    CHECK_FALSE(pages.Any(0x41000, 4096));
    CHECK(pages.Any(1ULL << 36, 4));
}

TEST_CASE("Dynamic batches preserve enable values and command order", "[video_core]") {
    using Packet = Vulkan::DynamicEnables<u32>;
    struct Commands {
        std::vector<u32> values;
        void SetDepthBoundsTestEnableEXT(bool on) { values.push_back(on ? 1 : 0); }
        void SetDepthTestEnableEXT(bool on) { values.push_back(on ? 3 : 2); }
        void SetDepthWriteEnableEXT(bool on) { values.push_back(on ? 5 : 4); }
        void SetStencilTestEnableEXT(bool on) { values.push_back(on ? 7 : 6); }
        void SetPrimitiveTopologyEXT(u32 topology) { values.push_back(topology); }
    };
    for (u32 mask = 0; mask < 32; ++mask) {
        for (u32 values = 0; values < 16; ++values) {
            Packet packet;
            Commands commands;
            std::vector<u32> expected;
            for (u32 i = 0; i < 5; ++i) {
                if (mask & (1U << i)) {
                    const u32 value = (values >> i) & 1U;
                    packet.Set(static_cast<Packet::Bit>(1U << i), value != 0);
                    expected.push_back(i == 4 ? 13U : 2 * i + value);
                }
            }
            packet.topology = 13;
            packet.Apply(commands);
            CHECK(commands.values == expected);
        }
    }
}

TEST_CASE("Vertex stream scans follow invalidations across flag words", "[video_core]") {
    std::bitset<256> flags;
    flags.set(60).set(91).set(92);
    std::vector<u32> visited;
    const auto initial = VideoCommon::VisitDirtyStreams<60, 32>(flags, 59, [&](u32 index) {
        visited.push_back(index);
        if (index == 0) {
            flags.set(59).set(66);
        }
    });
    CHECK(initial == 0x80000001U);
    CHECK((visited == std::vector<u32>{0, 6, 31}));
    flags.reset(59);
    visited.clear();
    VideoCommon::VisitDirtyStreams<60, 16>(flags, 59, [&](u32 i) { visited.push_back(i); });
    CHECK((visited == std::vector<u32>{0, 6}));
}

TEST_CASE("Uniform translations expire on address or mapping changes", "[video_core]") {
    VideoCommon::UniformTranslation entry{};
    CHECK_FALSE(entry.Matches(0, 0, 0));
    entry = {0x4000, 3, 7, 0x8000};
    CHECK(entry.Matches(0x4000, 3, 7));
    CHECK_FALSE(entry.Matches(0x4001, 3, 7));
    CHECK_FALSE(entry.Matches(0x4000, 4, 7));
    CHECK_FALSE(entry.Matches(0x4000, 3, 8));
}

TEST_CASE("Storage buffer IDs expire on changes to ranges or mappings", "[video_core]") {
    const VideoCommon::StorageBufferKey key{0x1000, 0x4000, 256, 2, 11, 17};
    auto next = key;
    CHECK(next == key);
    ++next.device;
    CHECK_FALSE(next == key);
    next = key;
    ++next.gpu;
    CHECK_FALSE(next == key);
    next = key;
    ++next.size;
    CHECK_FALSE(next == key);
    next = key;
    ++next.owner;
    CHECK_FALSE(next == key);
    next = key;
    ++next.mapping;
    CHECK_FALSE(next == key);
    next = key;
    ++next.layout;
    CHECK_FALSE(next == key);
}

TEST_CASE("Contiguous storage prefixes expire on remap and deferred unmap", "[video_core]") {
    const VideoCommon::SingleStorageRange range{0x4000, 7, 10, 3, 8192};
    CHECK(range.Covers(0x4000, 7, 10, 3, 8192));
    CHECK(range.Covers(0x4000, 7, 10, 3, 5000));
    CHECK_FALSE(range.Covers(0x4000, 7, 10, 3, 8193));
    CHECK_FALSE(range.Covers(0x4004, 7, 10, 3, 5000));
    CHECK_FALSE(range.Covers(0x4000, 8, 10, 3, 5000));
    CHECK_FALSE(range.Covers(0x4000, 7, 11, 3, 5000));
    CHECK_FALSE(range.Covers(0x4000, 7, 10, 4, 5000));
}

TEST_CASE("Binding reads require a clean range in the same usage generation", "[video_core]") {
    struct Tracker {
        u64 last_write{};
        bool UnsetSince(DAddr address, u32 size, u64 epoch) const {
            return address == 0x4000 && size == 256 && last_write <= epoch;
        }
    } tracker;
    VideoCommon::BindingReadMemo read;
    const auto hit = [&] { return read.Holds(tracker, 4, 9, 0x4000, 128, 256); };
    CHECK_FALSE(hit());
    read.Note(4, 9, 128, 256, true, 7, 7);
    CHECK(hit());
    CHECK_FALSE(read.Holds(tracker, 5, 9, 0x4000, 128, 256));
    CHECK_FALSE(read.Holds(tracker, 4, 10, 0x4000, 128, 256));
    CHECK_FALSE(read.Holds(tracker, 4, 9, 0x4000, 64, 256));
    CHECK_FALSE(read.Holds(tracker, 4, 9, 0x4000, 128, 128)); // Uniform bind shrank
    CHECK_FALSE(read.Holds(tracker, 4, 9, 0x4000, 128, 512));
    tracker.last_write = 8;
    CHECK_FALSE(hit());
    read.Note(4, 9, 128, 256, false, 8, 8);
    CHECK_FALSE(hit());
    read.Note(4, 9, 128, 256, true, 8, 9);
    CHECK_FALSE(hit());
    read.Note(4, 9, 128, 256, true, 9, 9);
    CHECK(hit());
}

TEST_CASE("Storage cache keeps both access modes and rejects stale bindings", "[video_core]") {
    VideoCommon::StorageBindingCache<u32> cache;
    const VideoCommon::StorageBindingKey input{0x2000, 128, 1, 9, false};
    auto output = input;
    output.written = true;
    cache.Insert(input, 1, true);
    CHECK_FALSE(cache.Find(output, true));
    cache.Insert(output, 2, true);
    REQUIRE(cache.Find(input, true));
    REQUIRE(cache.Find(output, true));
    CHECK(*cache.Find(input, true) == 1);
    CHECK(*cache.Find(output, true) == 2);
    auto key = input;
    ++key.owner;
    CHECK_FALSE(cache.Find(key, true));
    key = input;
    ++key.map_epoch;
    CHECK_FALSE(cache.Find(key, true));
    key = input;
    ++key.next_qword;
    CHECK_FALSE(cache.Find(key, true));
    cache.Insert(key, 3, true);
    CHECK_FALSE(cache.Find(input, true));
    CHECK(cache.Find(output, true));
    auto collision = output;
    collision.address = 0x5c00;
    REQUIRE(cache.Index(collision.address, true) == cache.Index(output.address, true));
    CHECK_FALSE(cache.Find(collision, true));
    cache.Insert(collision, 4, true);
    REQUIRE(cache.Find(collision, true));
    CHECK(*cache.Find(collision, true) == 4);
    CHECK_FALSE(cache.Find(output, true));

    cache.Insert(input, 1, false);
    cache.Insert(output, 2, false);
    CHECK_FALSE(cache.Find(input, false));
    CHECK(cache.Find(output, false));
}

TEST_CASE("Stage image replay tracks writable array slots after sampled views", "[video_core]") {
    struct Image {
        u32 count;
        bool is_written;
    };
    const std::array<Image, 4> images{{{2, false}, {3, true}, {1, false}, {1, true}}};
    const Vulkan::StageImageLayout layout{4, 5, images};
    REQUIRE(layout.buffers == 4);
    REQUIRE(layout.textures == 5);
    REQUIRE(layout.views == 12);
    const std::vector<u32> expected{7, 8, 9, 11};
    REQUIRE(layout.written_views == expected);

    const Vulkan::StageImageLayout buffers_only{2, 0, std::array<Image, 0>{}};
    REQUIRE(buffers_only.views == 0);
    REQUIRE(buffers_only.written_views.empty());
}

TEST_CASE("Rescaling masks preserve new prefix bits and advance both cursors", "[video_core]") {
    Vulkan::RescalingMask<4, 2> original;
    Vulkan::RescalingMask<4, 2> replay;
    for (u32 i = 0; i < 31; ++i) {
        original.PushTexture(i == 0);
        original.PushImage(i == 1);
        replay.PushTexture(i == 2);
        replay.PushImage(i == 3);
    }
    const auto prefix = original;
    original.PushTexture(true);
    original.PushTexture(false);
    original.PushTexture(true);
    original.PushImage(false);
    original.PushImage(true);
    replay.ApplyStage(original.StageSince(prefix));
    replay.PushTexture(true);
    replay.PushImage(true);

    const std::array<u32, 6> expected{0x80000004u, 6u, 0u, 0u, 8u, 3u};
    REQUIRE(replay.Data() == expected);
}

TEST_CASE("GPU command completion handles early signals and cancellation", "[video_core]") {
    VideoCommon::GPUThread::CommandCompletion completion;
    completion.Signal(3);
    REQUIRE(completion.Wait(3));

    Watchdog watchdog{"GPU command completion"};
    std::atomic<bool> first{};
    std::jthread waiter{[&] { first = completion.Wait(5); }};
    completion.Signal(5);
    completion.Signal(9);
    waiter.join();
    REQUIRE(first.load());
    std::jthread dropped{[&] { first = completion.Wait(10); }};
    completion.Cancel();
    dropped.join();
    REQUIRE_FALSE(first.load());
    REQUIRE(completion.Wait(9));
    REQUIRE_FALSE(completion.Wait(11));
}

TEST_CASE("Dynamic vertex layouts preserve shader input classes", "[video_core]") {
    struct Attribute {
        struct Type {
            u32 value{};
            u32 Value() const { return value; }
        } type;
        u32 constant{};
    };
    std::array<Attribute, 32> attrs{};
    const auto pack = [&] { return Vulkan::VertexInputKey::AttributeTypes(attrs); };
    CHECK(pack() == 0);
    attrs[0].type.value = 7; // Float
    attrs[31].type.value = 3; // Signed integer
    const u64 original = pack();
    CHECK(original == ((u64{2} << 62) | 1));
    for (u32 type : {1U, 2U, 5U, 6U}) {
        attrs[0].type.value = type;
        CHECK(pack() == original);
    }
    attrs[31].type.value = 4; // Unsigned integer
    CHECK(pack() == ((u64{3} << 62) | 1));
    attrs[31].constant = 1;
    CHECK(pack() == 1);
}

TEST_CASE("Vertex input keys separate layout changes from buffer moves", "[video_core]") {
    struct Registers {
        enum : u32 { NumVertexArrays = 32, NumVertexAttributes = 32 };
        struct Format {
            u32 hex{};
        };
        struct Stream {
            u32 stride{};
            u32 frequency{};
            u64 address{};
        };
        struct Instances {
            u32 mask{};
            bool IsInstancingEnabled(u32 i) const {
                return (mask & (1U << i)) != 0;
            }
        } vertex_stream_instances;
        std::array<Stream, 32> vertex_streams{};
        std::array<Format, 32> vertex_attrib_format{};
    } regs{};
    const auto capture = [&] { return Vulkan::VertexInputKey::Capture(regs); };
    auto& stream = regs.vertex_streams[31];
    const auto initial = capture();
    stream.address = 4096;
    stream.frequency = 1;
    REQUIRE(capture() == initial);
    regs.vertex_stream_instances.mask = 1U << 31;
    const auto instanced = capture();
    REQUIRE(instanced != initial);
    REQUIRE(instanced.instanced == 0x80000000U);
    stream.frequency = 0;
    REQUIRE(capture() != instanced);
    stream.frequency = 1;
    stream.stride = 4095;
    REQUIRE(capture() != instanced);
    stream.stride = 0;
    regs.vertex_attrib_format[0].hex = 1;
    REQUIRE(capture() != instanced);
}

TEST_CASE("GpuSplit: CB batches preserve order at the run limit and across other methods",
          "[video_core]") {
    struct Engine final : Tegra::Engines::EngineInterface {
        using EngineInterface::ForEachBatchWrite;
        void CallMethod(Core::System&, u32, u32, bool) override {}
        void CallMultiMethod(Core::System&, u32, const u32*, u32, u32) override {}
    } engine;
    engine.method_run_begin = 100;
    engine.method_run_count = 16;
    std::array<u64, 69> words{};
    for (u32 i = 0; i < words.size(); ++i) {
        words[i] = (u64{i} << 32) | (i == 66 ? 116 : 100 + i % 16);
    }
    std::vector<u32> lengths;
    u32 seen = 0;
    const auto check = [&](u32 method, u32 value) {
        REQUIRE(value == seen);
        REQUIRE(method == (words[seen] & 0xffff));
        ++seen;
    };
    engine.ForEachBatchWrite(
        words.data(), static_cast<u32>(words.size()),
        [&](u32 method, u32 value) {
            lengths.push_back(1);
            check(method, value);
        },
        [&](const u32* methods, const u32* values, u32 count) {
            lengths.push_back(count);
            for (u32 i = 0; i < count; ++i) {
                check(methods[i], values[i]);
            }
        });
    REQUIRE(seen == words.size());
    const std::vector<u32> expected{64, 2, 1, 2};
    REQUIRE(lengths == expected);
}

TEST_CASE("Nx2StageRing: a record header keeps its fields apart", "[video_core]") {
    const u64 header = MakeHeader(RecordKind::Forward, 0xabcd, 0xd5b, 0xfedc, 0x5);
    REQUIRE(HeaderKind(header) == RecordKind::Forward);
    REQUIRE(HeaderFlags(header) == 0x5);
    REQUIRE(HeaderWords(header) == 0xabcd);
    REQUIRE(HeaderDeltaWords(header) == 0xd5b);
    REQUIRE(HeaderSeq(header) == 0xfedc);
}

TEST_CASE("Nx2StageRing: the largest record fits its header and a quarter ring", "[video_core]") {
    // MakeHeader stops on a field that does not fit (K9); the largest one keeps every field.
    constexpr u64 largest =
        MakeHeader(RecordKind::CbData, MaxRecordWords, MaxDeltaWords, 0xffff, 0xf);
    REQUIRE(HeaderKind(largest) == RecordKind::CbData);
    REQUIRE(HeaderWords(largest) == MaxRecordWords);
    REQUIRE(HeaderDeltaWords(largest) == MaxDeltaWords);
    REQUIRE(HeaderSeq(largest) == 0xffff);
    REQUIRE(HeaderFlags(largest) == 0xf);
    static_assert(MaxRecordWords <= 0xffffff && MaxDeltaWords <= 0xffff);
    static_assert(size_t{MaxRecordWords} * 4 <= RingToCWords && RingToCWords <= RingToBWords);
    static_assert(MaxDeltaWords + MaxBodyWords == MaxRecordWords);
}

TEST_CASE("Nx2StageRing: sequence numbers compare across a wrap", "[video_core]") {
    REQUIRE(SeqAtLeast<u16>(5, 5));
    REQUIRE(SeqAtLeast<u16>(6, 5));
    REQUIRE(!SeqAtLeast<u16>(5, 6));
    REQUIRE(SeqAtLeast<u16>(2, 0xfffe));
    REQUIRE(!SeqAtLeast<u16>(0xfffe, 2));
    REQUIRE(SeqAtLeast<u32>(3, 0xffffff00u));
    REQUIRE(!SeqAtLeast<u32>(0xffffff00u, 3));
    // Half the range apart or more: the older one reads as later (K5).
    REQUIRE(!SeqAtLeast<u32>(0x80000000u, 0));
    REQUIRE(SeqAtLeast<u64>(u64{1} << 40, 7));
    static_assert(SeqAtLeast<u16>(1, 0xffff) && !SeqAtLeast<u16>(0xffff, 1));
}

TEST_CASE("Nx2StageRing: 10^6 records keep their order across wraps, publishes and wakes",
          "[video_core]") {
    Watchdog watchdog{"ring order"};
    using Ring = StageRing<4096>;
    Ring ring;
    constexpr u32 Records = 1'000'000;
    const auto size_of = [](u32 n) { return (n * 7919U) % 300U + 1U; };
    const auto word_of = [](u32 n, u32 i) { return (u64{n} << 32) | (i * 2654435761U); };
    std::atomic<u32> errors{};
    std::atomic<u32> consumer_sleeps{};
    std::jthread consumer{[&] {
        u64 read = 0;
        u64 available = 0;
        u64 handed = 0;
        u32 expected = 0;
        while (expected < Records) {
            if (read == available) {
                available = ring.WaitForWork(read, [] { return false; });
                continue;
            }
            const u64* const record = ring.Read(read);
            if (HeaderKind(record[0]) == RecordKind::Wrap) {
                read = Ring::AfterWrap(read);
                continue;
            }
            const u32 words = HeaderWords(record[0]);
            if (HeaderKind(record[0]) != RecordKind::Call || words != size_of(expected) ||
                HeaderSeq(record[0]) != static_cast<u16>(expected + 1)) {
                ++errors;
            }
            for (u32 i = 0; i < words; ++i) {
                if (record[1 + i] != word_of(expected, i)) {
                    ++errors;
                }
            }
            read += 1 + words;
            ++expected;
            if (read - handed >= 256) {
                ring.Release(read);
                handed = read;
            }
            if (expected % 200'000 == 0 && expected < Records) {
                // Let the producer fill the ring and sleep waiting for room.
                ++consumer_sleeps;
                std::this_thread::sleep_for(std::chrono::milliseconds{5});
            }
        }
        ring.Release(read);
    }};
    for (u32 n = 0; n < Records; ++n) {
        const u32 words = size_of(n);
        u64* const record = ring.Reserve(1 + words);
        record[0] = MakeHeader(RecordKind::Call, words, 0, static_cast<u16>(n + 1));
        for (u32 i = 0; i < words; ++i) {
            record[1 + i] = word_of(n, i);
        }
        ring.Commit(1 + words);
        if (n % 1000 == 999) {
            ring.Publish();
        }
        if (n % 250'000 == 0) {
            // Let the consumer catch up and sleep waiting for records.
            ring.Publish();
            std::this_thread::sleep_for(std::chrono::milliseconds{5});
        }
    }
    ring.Publish();
    consumer.join();
    REQUIRE(errors == 0);
    REQUIRE(consumer_sleeps == 4);
}

TEST_CASE("Nx2StageRing: caught up requires retirement even for unpublished records",
          "[video_core]") {
    StageRing<4096> ring;
    REQUIRE(ring.CaughtUp());
    for (u16 seq = 1; seq <= 2; ++seq) {
        ring.Reserve(1)[0] = MakeHeader(RecordKind::Call, 0, 0, seq);
        ring.Commit(1);
        REQUIRE_FALSE(ring.CaughtUp());
    }
    ring.Publish();
    REQUIRE_FALSE(ring.CaughtUp());
    ring.Release(1);
    REQUIRE_FALSE(ring.CaughtUp());
    ring.Release(2);
    REQUIRE(ring.CaughtUp());
}

TEST_CASE("Nx2StagePipeline: nothing starts with EDEN_NX2_BACK_STAGES=0", "[video_core]") {
    REQUIRE(ParseStageOptions(nullptr, nullptr, nullptr, nullptr).mode == 0);
    REQUIRE(ParseStageOptions("0", "ac", "1", "4").mode == 0);
    REQUIRE(ParseStageOptions("x", nullptr, nullptr, nullptr).mode == 0);
    REQUIRE(ParseStageOptions("4", nullptr, nullptr, nullptr).mode == 0);
    const StageOptions on = ParseStageOptions("1", nullptr, nullptr, nullptr);
    REQUIRE((on.mode == 1 && !on.cut_c && !on.check && on.verify_every == 1));
    const StageOptions verify = ParseStageOptions("2", "ac", "1", "16");
    REQUIRE((verify.mode == 2 && verify.cut_c && verify.check && verify.verify_every == 16));
    // =3 runs everything on B: never cut c.
    REQUIRE(!ParseStageOptions("3", "ac", nullptr, nullptr).cut_c);

    FakeHandler handler;
    TestPipeline pipe{handler};
    REQUIRE(!pipe.Start(ParseStageOptions("0", "ac", nullptr, nullptr)));
    REQUIRE(!pipe.Running());
    REQUIRE_FALSE(pipe.BcCaughtUp());
    pipe.Stop();
    REQUIRE(handler.threads == 0);
    // On: B (and C with cut c) start, and stop.
    REQUIRE(pipe.Start(ParseStageOptions("1", "ac", nullptr, nullptr)));
    REQUIRE_FALSE(pipe.BcCaughtUp());
    pipe.Stop();
    REQUIRE(handler.threads == 2);
}

TEST_CASE("Nx2StagePipeline: A's deltas ride in the next record, before it, in order",
          "[video_core]") {
    Watchdog watchdog{"embedded deltas"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    REQUIRE(pipe.Start(StageOptions{.mode = 1, .check = true}));
    REQUIRE(pipe.BcCaughtUp());
    std::vector<u64> sent;
    std::vector<size_t> sent_before_call;
    constexpr u32 Calls = 20'000;
    for (u32 n = 0; n < Calls; ++n) {
        // 0 to 6 delta words, sometimes more than a record holds after it (wraps).
        const u32 count = n % 7;
        for (u32 i = 0; i < count; ++i) {
            const u64 word = (u64{n} << 32) | (i << 16) | (n & 0xff);
            handler.capture.push_back(word);
            sent.push_back(word);
        }
        sent_before_call.push_back(sent.size());
        PostCallB(pipe, &RanOnB, n);
        if (n % 97 == 0) {
            // Deltas ride in marks too.
            handler.capture.push_back(u64{0xdead} << 32 | n);
            sent.push_back(u64{0xdead} << 32 | n);
            PostMarkB(pipe, n + 1, false);
        }
    }
    Drain(pipe);
    pipe.Stop();
    REQUIRE(g_failures == 0);
    REQUIRE(handler.bad_sequences == 0);
    REQUIRE(g_ran_b.size() == Calls);
    for (u32 n = 0; n < Calls; ++n) {
        REQUIRE(g_ran_b[n] == n);
        REQUIRE(g_deltas_at_call[n] == sent_before_call[n]);
    }
    REQUIRE(handler.logs[StageIdB].deltas == sent);
}

TEST_CASE("Nx2StagePipeline: CbData joins the record before it only while it may", "[video_core]") {
    Watchdog watchdog{"cb data"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    REQUIRE(pipe.Start(StageOptions{.mode = 1}));
    std::array<u32, 64> data{};
    for (u32 i = 0; i < data.size(); ++i) {
        data[i] = 0x1000 + i;
    }
    // 3 words, then 2, then 1 after them (odd sizes): one record.
    pipe.PostCbData(0x1000, &data[0], 3);
    pipe.PostCbData(0x100C, &data[3], 2);
    pipe.PostCbData(0x1014, &data[5], 1);
    // A delta pending (a register written between the writes, K6): a new record, taking it.
    handler.capture = {0x111};
    pipe.PostCbData(0x1018, &data[6], 1);
    // Elsewhere: a new record.
    pipe.PostCbData(0x2000, &data[7], 1);
    // Published: a new record.
    pipe.PublishB();
    pipe.PostCbData(0x2004, &data[8], 4);
    // Anything else in between: a new record.
    PostCallB(pipe, &RanOnB, 7);
    pipe.PostCbData(0x2014, &data[12], 1);
    pipe.PostCbData(0x2018, &data[13], 2);
    Drain(pipe);
    pipe.Stop();
    REQUIRE(g_failures == 0);
    const auto& cb = handler.logs[StageIdB].cb;
    REQUIRE(cb.size() == 5);
    REQUIRE(cb[0].address == 0x1000);
    REQUIRE(cb[0].data == std::vector<u32>(&data[0], &data[6]));
    REQUIRE(cb[1].address == 0x1018);
    REQUIRE(cb[1].data == std::vector<u32>(&data[6], &data[7]));
    REQUIRE(cb[2].address == 0x2000);
    REQUIRE(cb[2].data == std::vector<u32>(&data[7], &data[8]));
    REQUIRE(cb[3].address == 0x2004);
    REQUIRE(cb[3].data == std::vector<u32>(&data[8], &data[12]));
    REQUIRE(cb[4].address == 0x2014);
    REQUIRE(cb[4].data == std::vector<u32>(&data[12], &data[15]));
    REQUIRE(handler.logs[StageIdB].deltas == std::vector<u64>({0x111}));
    REQUIRE(g_ran_b == std::vector<u64>({7}));
}

TEST_CASE("Nx2StagePipeline: CbData longer than a record goes in several, in order (K9)",
          "[video_core]") {
    Watchdog watchdog{"cb data split"};
    FakeHandler handler;
    // Rings of the real size: a record of MaxBodyWords fits.
    StagePipeline<FakeHandler> pipe{handler};
    g_failures = 0;
    REQUIRE(pipe.Start(StageOptions{.mode = 1, .check = true}));
    constexpr u32 Max = StagePipeline<FakeHandler>::MaxCbDataCount;
    static_assert(2 + Max / 2 == MaxBodyWords);
    std::vector<u32> data(2 * Max + 5);
    for (u32 i = 0; i < data.size(); ++i) {
        data[i] = i * 2654435761U;
    }
    // One write of 2 records and a bit: three records.
    pipe.PostCbData(0x10000, data.data(), static_cast<u32>(data.size()));
    // Just after it: joins the last one (5 words) while the sum fits...
    pipe.PostCbData(0x10000 + data.size() * 4, data.data(), 7);
    // ...but not past MaxBodyWords: a new record.
    pipe.PostCbData(0x10000 + (data.size() + 7) * 4, data.data(), Max - 11);
    pipe.JoinAEnd(pipe.JoinABegin());
    pipe.Stop();
    REQUIRE(g_failures == 0);
    REQUIRE(handler.bad_sequences == 0);
    const auto& cb = handler.logs[StageIdB].cb;
    REQUIRE(cb.size() == 4);
    REQUIRE(cb[0].address == 0x10000);
    REQUIRE(cb[0].data == std::vector<u32>(data.begin(), data.begin() + Max));
    REQUIRE(cb[1].address == 0x10000 + u64{Max} * 4);
    REQUIRE(cb[1].data == std::vector<u32>(data.begin() + Max, data.begin() + 2 * Max));
    REQUIRE(cb[2].address == 0x10000 + u64{Max} * 8);
    std::vector<u32> joined(data.begin() + 2 * Max, data.end());
    joined.insert(joined.end(), data.begin(), data.begin() + 7);
    REQUIRE(cb[2].data == joined);
    REQUIRE(cb[3].data.size() == Max - 11);
}

namespace {
std::atomic<u32> g_b_ran_count{};
void CountOnB(const u64* payload, u32) {
    g_b_ran_count.store(static_cast<u32>(payload[0]) + 1, std::memory_order_relaxed);
}
/// On B: sends C a call record.
void SendToC(const u64* payload, u32) {
    PostCallC(*g_pipe, &RanOnC, payload[0]);
}
} // Anonymous namespace

TEST_CASE("Resident grids track only unmodified macro data RAM moves", "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    // Three TU104 instructions, one DWRITE per parameter. Lane 1 is ADD zero, zero.
    std::array<u32, 9> code{};
    for (u32 i = 0; i < 3; ++i) {
        const u64 low = (31ULL << 10) | (24ULL << 15) | (25ULL << 20) | (28ULL << 25) |
                        (u64{40 + i} << 30) | (24ULL << 51) | (24ULL << 56) | (24ULL << 61);
        code[3 * i + 2] = static_cast<u32>(low) | (i == 1 ? 1U : 0U);
        code[3 * i + 1] = static_cast<u32>(low >> 32);
        code[3 * i] = 24U >> 3;
    }
    TaggedRun run;
    std::vector<Tegra::TuringMacroInterpreter::Decoded> decoded;
    const auto read = [](u32) { return std::pair{0U, false}; };
    const Dimensions axes{0, 1, 2};
    const std::array<u8, 3> tags{1, 1, 1};
    RunTagged(code, 0, axes, tags, read, read, decoded, run);
    Origin origin;
    const Dimensions values{33, 4, 1};
    REQUIRE(origin.Learn(7, run, values));
    REQUIRE(origin.Read(40, 33).second);
    REQUIRE_FALSE(origin.Read(40, 34).second);
    REQUIRE(origin.Read(42, 1).first == 2);
    REQUIRE(origin.Learn(1, run, axes));
    origin.Materialize(values, 89, false);
    REQUIRE(origin.ticket == 89);
    REQUIRE(origin.Read(40, 33).second);
    REQUIRE_FALSE(origin.Read(40, 0).second);
    REQUIRE_FALSE(origin.Read(41, 9).second);
    origin.Materialize(values, 89, true);
    REQUIRE_FALSE(origin.Read(40, 33).second);
    origin.Materialize(values, 0, false);
    REQUIRE_FALSE(origin.Read(40, 33).second);
    run.data_ram[2].address = 40;
    REQUIRE_FALSE(origin.Learn(8, run, values));
    REQUIRE(origin.ticket == 0);

    // Use the parameter as the store address, then as an addend with a nonzero immediate.
    code[2] = (code[2] & ~(31U << 20)) | (28U << 20);
    RunTagged(code, 0, axes, tags, read, read, decoded, run);
    REQUIRE(run.status == TaggedRun::Outcome::Escaped);
    code[2] = (code[2] & ~((31U << 10) | (31U << 20))) | (25U << 20);
    RunTagged(code, 0, axes, tags, read, read, decoded, run);
    REQUIRE(run.status == TaggedRun::Outcome::Escaped);
}

TEST_CASE("Resident dispatch needs a complete inline grid and exact Vulkan dimensions",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    Origin origin{};
    origin.ticket = 1;
    TaggedRun run{};
    run.status = TaggedRun::Outcome::Done;
    run.emits = {{0xd4, 0, true}, {0xd5, 1, true}, {0xd6, 2, true}, {0x107, 0, false}};
    REQUIRE(origin.CanDispatch(run));
    run.emits[1].tagged = false;
    REQUIRE_FALSE(origin.CanDispatch(run));
    run.emits[1] = {0xd5, 2, true};
    REQUIRE_FALSE(origin.CanDispatch(run));
    run.emits[1] = {0xd5, 1, true};
    run.emits.push_back({0x6d, 0, true});
    REQUIRE_FALSE(origin.CanDispatch(run));
    constexpr Dimensions limits{1024, 1024, 1024};
    constexpr Dimensions grid{16, 4, 1};
    REQUIRE(Matches(grid, grid, limits));
    REQUIRE_FALSE(Matches({16, 65540, 1}, grid, limits));
    REQUIRE_FALSE(Matches(grid, grid, {15, 4, 1}));
    REQUIRE_FALSE(Matches({0, 4, 1}, {0, 4, 1}, limits));
}

TEST_CASE("Grid consumers require complete moves with no extra side effects",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    TaggedRun run{};
    run.status = TaggedRun::Outcome::Done;
    run.emits = {{0x60, 12, false}, {0x6d, 0, true}, {0x6d, 1, true}, {0x6d, 2, true}};
    REQUIRE(IsUpload(run));
    run.emits[2].value = 0;
    REQUIRE_FALSE(IsUpload(run));
    run.emits[2].value = 1;
    run.emits[0].address = 0x6c3;
    REQUIRE_FALSE(IsUpload(run));
    Origin origin{};
    origin.ticket = 1;
    REQUIRE_FALSE(IsLaunch(origin, TaggedRun{}));
    run.emits = {{0xd4, 0, true}, {0xd5, 1, true}, {0xd6, 2, true}, {0x107, 0, false}};
    REQUIRE(IsLaunch(origin, run));
    run.emits.push_back({0xc6, 0, false});
    REQUIRE_FALSE(IsLaunch(origin, run));
    run.emits.pop_back();
    run.data_ram.push_back({0, 0, false});
    REQUIRE_FALSE(IsLaunch(origin, run));
}

TEST_CASE("Intervening compute macros must leave the pending grid independent",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    Origin origin{};
    origin.addresses = {40, 41, 42};
    TaggedRun run{};
    run.status = TaggedRun::Outcome::Done;
    run.emits = {{0x6d, 12, false}};
    run.data_ram = {{43, 7, false}};
    REQUIRE(Independent(origin, run, false));
    REQUIRE_FALSE(Independent(origin, run, true));
    run.data_ram[0].address = 41;
    REQUIRE_FALSE(Independent(origin, run, false));
    run.data_ram.clear();
    run.emits[0].tagged = true;
    REQUIRE_FALSE(Independent(origin, run, false));
    for (const u32 method : {0xd4U, 0x107U, 0xb0U, 0x46U}) {
        run.emits[0] = {method, 0, false};
        REQUIRE_FALSE(Independent(origin, run, false));
    }
    run.emits.clear();
    run.status = TaggedRun::Outcome::Escaped;
    REQUIRE_FALSE(Independent(origin, run, false));
}

TEST_CASE("Only owned stage boundaries submit demand readbacks", "[video_core][fused]") {
    using namespace VideoCommon::Nx2Stages;
    REQUIRE(CanSubmitStageRead(true, true, true, false, false));
    REQUIRE_FALSE(CanSubmitStageRead(false, true, true, false, false));
    REQUIRE_FALSE(CanSubmitStageRead(true, false, true, false, false));
    REQUIRE_FALSE(CanSubmitStageRead(true, true, false, false, false));
    REQUIRE_FALSE(CanSubmitStageRead(true, true, true, true, false));
    REQUIRE_FALSE(CanSubmitStageRead(true, true, true, false, true));
}

TEST_CASE("Fused pipeline defaults respect stage modes and environment overrides",
          "[video_core][fused]") {
    using namespace VideoCommon::Nx2Stages;
    REQUIRE(UseFusedBuffers(1, nullptr));
    REQUIRE_FALSE(UseCacheRing(true, false, nullptr));
    REQUIRE(UseCacheRing(true, false, "0"));
    REQUIRE_FALSE(UseCacheRing(true, true, nullptr));
    REQUIRE_FALSE(UseCacheRing(true, true, "1"));
    REQUIRE_FALSE(UseCacheRing(false, false, "0"));
    REQUIRE(UseCacheRing(false, true, "1"));
    REQUIRE_FALSE(UseFusedBuffers(1, "0"));
    for (const auto mode : {0, 2, 3}) {
        REQUIRE_FALSE(UseFusedBuffers(static_cast<u8>(mode), nullptr));
        REQUIRE_FALSE(UseFusedBuffers(static_cast<u8>(mode), "1"));
    }
    REQUIRE(PipelineOption(true, nullptr));
    REQUIRE_FALSE(PipelineOption(true, "0"));
    REQUIRE_FALSE(PipelineOption(false, nullptr));
    REQUIRE(PipelineOption(false, "1"));
}

TEST_CASE("Direct AB requires a single cache owner and retains dispatch prefetch",
          "[video_core][fused]") {
    using namespace VideoCommon::Nx2Stages;
    const auto direct = [](u8 mode, const char* buffers, const char* caches, const char* executor) {
        const bool fused = UseFusedBuffers(mode, buffers);
        return UseDirectAB(fused, UseCacheRing(fused, false, caches), executor);
    };
    REQUIRE(direct(1, nullptr, nullptr, nullptr));
    REQUIRE_FALSE(direct(1, nullptr, nullptr, "0"));
    REQUIRE_FALSE(direct(1, nullptr, "0", "1"));
    REQUIRE_FALSE(direct(1, "0", "1", "1"));
    for (const auto mode : {0, 2, 3}) {
        REQUIRE_FALSE(direct(static_cast<u8>(mode), "1", "1", "1"));
    }

    REQUIRE(CanPrefetchDispatch(true, false, true, false));
    REQUIRE(CanPrefetchDispatch(true, true, false, false));
    REQUIRE_FALSE(CanPrefetchDispatch(true, false, false, false));
    REQUIRE_FALSE(CanPrefetchDispatch(true, false, true, true));
    REQUIRE_FALSE(CanPrefetchDispatch(true, true, false, true));
    REQUIRE_FALSE(CanPrefetchDispatch(false, true, false, false));
}

TEST_CASE("Only independent no-op macro paths can leave unused grid arguments",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    TaggedRun run{};
    run.status = TaggedRun::Outcome::Done;
    run.consumed = 1;
    REQUIRE(CanLeaveArguments(run, 4, true, false));
    REQUIRE_FALSE(CanLeaveArguments(run, 4, false, false));
    REQUIRE_FALSE(CanLeaveArguments(run, 4, true, true));
    REQUIRE_FALSE(CanLeaveArguments(run, 1, true, false));
    REQUIRE_FALSE(CanLeaveArguments(run, 0, true, false));
    run.emits.push_back({0x107, 0, false});
    REQUIRE_FALSE(CanLeaveArguments(run, 4, true, false));
    run.emits.clear();
    run.data_ram.push_back({13, 1, false});
    REQUIRE_FALSE(CanLeaveArguments(run, 4, true, false));
    run.data_ram.clear();
    run.status = TaggedRun::Outcome::Escaped;
    REQUIRE_FALSE(CanLeaveArguments(run, 4, true, false));
    run.status = TaggedRun::Outcome::Failed;
    REQUIRE_FALSE(CanLeaveArguments(run, 4, true, false));
}

TEST_CASE("After launch only concrete overwrites retire deferred grid words",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    Origin origin{};
    origin.addresses = {40, 41, 42};
    DeferredRegisters pending;
    TaggedRun run{};
    run.status = TaggedRun::Outcome::Done;
    run.data_ram = {{41, 22, false}, {44, 8, false}};
    REQUIRE(CanRunAfterLaunch(run, false, 7));
    REQUIRE_FALSE(CanRunAfterLaunch(run, true, 7));
    pending.RetireStores(origin, run);
    REQUIRE(pending.ram_mask == 5);
    run.data_ram = {{40, 2, false}, {42, 4, false}};
    pending.RetireStores(origin, run);
    REQUIRE(pending.ram_mask == 0);
    run.emits = {{0xd4, 6, false}, {0x107, 0, false}};
    REQUIRE_FALSE(CanRunAfterLaunch(run, false, 7));
    REQUIRE(CanRunAfterLaunch(run, false, 1));
    run.emits.push_back({0xd5, 2, false});
    REQUIRE_FALSE(CanRunAfterLaunch(run, false, 3));
    run.emits[0].tagged = true;
    REQUIRE_FALSE(CanRunAfterLaunch(run, false, 1));
    pending.dimensions = std::make_shared<Handoff>();
    pending.dimensions->resolve = [] { return Tegra::ResidentGrid::Result{{8, 4, 2}, 7}; };
    pending.WriteDimension(0xd5);
    REQUIRE_FALSE(pending.Pending(0xd5));
    std::array<u32, 0x1000> registers{};
    registers[0xd5] = 55;
    pending.Restore(registers);
    REQUIRE(registers[0xd4] == 8);
    REQUIRE(registers[0xd5] == 55);
    REQUIRE(registers[0xd6] == 2);
    pending.WriteDimension(0xd4);
    pending.WriteDimension(0xd6);
    REQUIRE_FALSE(pending.dimensions);
}

TEST_CASE("Only a complete independent grid overwrite can retire pending RAM",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    Origin first{};
    first.addresses = {40, 41, 42};
    auto next = first;
    REQUIRE(CanReplace(first, next, false));
    REQUIRE_FALSE(CanReplace(first, next, true));
    next.addresses[2] = 43;
    REQUIRE_FALSE(CanReplace(first, next, false));
}

TEST_CASE("Deferred compute registers retain separate upload and launch generations",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    DeferredRegisters pending;
    pending.dimensions = std::make_shared<Handoff>();
    pending.dimensions->resolve = [] { return Tegra::ResidentGrid::Result{{16, 4, 1}, 1}; };
    pending.upload = std::make_shared<Handoff>();
    pending.upload->resolve = [] { return Tegra::ResidentGrid::Result{{32, 8, 2}, 2}; };
    pending.axis = 1;
    REQUIRE(pending.Pending(0xd4));
    REQUIRE(pending.Pending(0xd6));
    REQUIRE_FALSE(pending.Pending(0xd7));
    REQUIRE(pending.Pending(0x6d));
    std::array<u32, 0x1000> registers{};
    pending.Restore(registers);
    REQUIRE(registers[0xd4] == 16);
    REQUIRE(registers[0xd5] == 4);
    REQUIRE(registers[0xd6] == 1);
    REQUIRE(registers[0x6d] == 8);
    pending.upload.reset();
    registers[0x6d] = 123;
    pending.Restore(registers);
    REQUIRE_FALSE(pending.Pending(0x6d));
    REQUIRE(registers[0x6d] == 123);
}

TEST_CASE("Grid tickets avoid resolution until a concrete reader or verification",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    Handoff handoff;
    u32 reads = 0;
    handoff.resident_ticket = [] { return 42; };
    handoff.resolve = [&] {
        ++reads;
        return Tegra::ResidentGrid::Result{{1, 2, 3}, 0};
    };
    REQUIRE(handoff.Ticket() == 42);
    REQUIRE(reads == 0);
    handoff.verify = true;
    REQUIRE(handoff.Ticket() == 0);
    REQUIRE(handoff.Get().words[1] == 2);
    REQUIRE(reads == 1);
}

TEST_CASE("Only consecutive ordered grid upload words can share one transfer",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    std::array<TaggedWrite, 3> writes{{{0x6d, 0, true}, {0x6d, 1, true}, {0x6d, 2, true}}};
    REQUIRE(ContiguousUpload(writes));
    REQUIRE_FALSE(ContiguousUpload(std::span{writes}.first(2)));
    writes[1].address = 0x6c;
    REQUIRE_FALSE(ContiguousUpload(writes));
    writes[1] = {0x6d, 1, false};
    REQUIRE_FALSE(ContiguousUpload(writes));
    writes[1] = {0x6d, 2, true};
    REQUIRE_FALSE(ContiguousUpload(writes));
}

TEST_CASE("Replacing every deferred dimension drops the snapshot without polling",
          "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    DeferredRegisters pending;
    pending.dimensions = std::make_shared<Handoff>();
    pending.WriteDimension(0xd5);
    REQUIRE_FALSE(pending.Pending(0xd5));
    REQUIRE(pending.Pending(0xd6));
    pending.WriteDimension(0xd4);
    pending.WriteDimension(0xd6);
    REQUIRE_FALSE(pending.dimensions);
}

TEST_CASE("Front and owner share one concrete grid snapshot", "[video_core][grid]") {
    using namespace Tegra::ResidentGrid;
    Handoff handoff;
    std::atomic<unsigned> calls{};
    handoff.resolve = [&] {
        ++calls;
        return Tegra::ResidentGrid::Result{{23, 5, 1}, 42};
    };
    Tegra::ResidentGrid::Result back{};
    std::thread owner{[&] { back = handoff.Get(); }};
    const auto front = handoff.Get();
    owner.join();
    REQUIRE(calls.load() == 1);
    REQUIRE(front.ticket == 42);
    REQUIRE(back.ticket == front.ticket);
    REQUIRE(back.words == front.words);
    REQUIRE_FALSE(handoff.resolve);
}

TEST_CASE("Grid predictions expire on writes and are consumed once", "[video_core][fused]") {
    VideoCommon::GridPredictions grids;
    constexpr u64 addr = 0x1000;
    u64 copied = 0;
    const auto record = [&](u64 source, u64 ticket) {
        REQUIRE(source == addr);
        copied = ticket;
        return true;
    };
    REQUIRE(grids.Read(addr) == 0);
    grids.Write(addr - 16, 16, true);
    grids.Write(addr + 12, 4, true);
    grids.AfterDispatch(record);
    REQUIRE(copied == 0);
    grids.Write(addr + 11, 1, true);
    grids.AfterDispatch(record);
    REQUIRE(copied != 0);
    REQUIRE(grids.Read(addr) == copied);
    REQUIRE(grids.Read(addr) == 0);

    grids.Write(addr, 12, true);
    grids.AfterDispatch(record);
    grids.Write(addr - 1, 2, false);
    grids.AfterDispatch(record);
    REQUIRE(grids.Read(addr) == 0);
    grids.Write(addr, 4, true);
    grids.AfterDispatch(record);
    grids.Write(addr, 8, true);
    grids.AfterDispatch([](u64, u64) { return false; });
    REQUIRE(grids.Read(addr) == 0);
}

TEST_CASE("Grid predictions stop speculating and never recycle a live ticket",
          "[video_core][fused]") {
    VideoCommon::GridPredictions grids;
    u64 last = 0;
    u32 copies = 0;
    const auto record = [&](u64, u64 ticket) {
        REQUIRE(ticket > last);
        last = ticket;
        ++copies;
        return true;
    };
    for (int i = 0; i < 2; ++i) {
        grids.Reset();
        REQUIRE(grids.Read(0x1000) == 0);
        for (int n = 0; n < 10; ++n) {
            grids.Write(0x1000, 12, true);
            grids.AfterDispatch(record);
        }
        REQUIRE(grids.Read(0x1000) == 0);
    }
    REQUIRE(copies == 8);
}

TEST_CASE("Wide grid predictions invalidate across page boundaries and eviction",
          "[video_core][fused]") {
    VideoCommon::GridPredictions grids{true};
    for (u64 i = 0; i < 63; ++i) {
        grids.Read(0x10000 + i * 16);
    }
    constexpr u64 last = 0x1ffc;
    grids.Read(last);
    u64 ticket = 0;
    const auto record = [&](u64 addr, u64 value) {
        REQUIRE(addr == last);
        ticket = value;
        return true;
    };
    grids.Write(0x2000, 4, true);
    grids.AfterDispatch(record);
    REQUIRE(ticket != 0);
    grids.Write(0x1fff, 2, false);
    REQUIRE(grids.Read(last) == 0);
    grids.Write(0x2007, 1, true);
    grids.AfterDispatch(record);
    REQUIRE(grids.Read(last) == ticket);

    grids.Write(0x10000, 12, true);
    grids.Read(0x30000);
    grids.AfterDispatch([](u64, u64) {
        FAIL("Eviction must cancel a pending copy");
        return false;
    });
    grids.Write(last, 12, true);
    grids.Reset();
    grids.Read(0x40000);
    grids.AfterDispatch(record);
    REQUIRE(grids.Read(0x40000) == 0);
}

TEST_CASE("A wide grid write invalidates even predictions outside the copy budget",
          "[video_core][fused]") {
    VideoCommon::GridPredictions grids{true};
    for (u64 i = 1; i <= 64; ++i) {
        grids.Read(i * 4096);
    }
    u32 copies = 0;
    const auto record = [&](u64, u64) {
        ++copies;
        return true;
    };
    grids.Write(64 * 4096, 12, true);
    grids.AfterDispatch(record);
    REQUIRE(copies == 1);
    grids.Write(0, 65 * 4096, true);
    grids.AfterDispatch(record);
    REQUIRE(copies == 5);
    REQUIRE(grids.Read(64 * 4096) == 0);
    grids.AfterDispatch(record);
    REQUIRE(copies == 5);
}

TEST_CASE("A staged read releases the producer before the reader finishes", "[video_core][fused]") {
    Watchdog watchdog{"staged read"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    static std::atomic<bool> woke;
    static std::atomic<bool> submitted;
    woke = false;
    submitted = false;
    handler.on_boundary = [] { g_pipe->ParkB([] { submitted = true; }); };
    REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = true, .fused = true,
                                    .set_role = [](u8) {}, .wake_producer = [] { woke = true; }}));
    PostCallB(pipe, &SendToC, 17);
    pipe.PublishC();
    pipe.RequestBoundaryWork();
    while (!woke.load()) {
        std::this_thread::yield();
    }
    REQUIRE(pipe.ServiceFusedPark());
    REQUIRE(submitted.load());
    REQUIRE(g_ran_c == std::vector<u64>{17});
    // The request is submitted but the simulated GPU has not signalled the reader.
    PostCallB(pipe, &SendToC, 18);
    Drain(pipe);
    REQUIRE(g_ran_c.size() == 2);
    REQUIRE(g_ran_c.back() == 18);
    pipe.Stop();
    REQUIRE(g_failures == 0);
}

TEST_CASE("Fused retirement includes unpublished C records", "[video_core][fused]") {
    Watchdog watchdog{"fused retirement"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = true, .fused = true,
                                    .set_role = [](u8) {}, .wake_producer = [] {}}));
    REQUIRE(pipe.FusedRetired());
    PostCallB(pipe, &SendToC, 99);
    REQUIRE_FALSE(pipe.FusedRetired());
    pipe.PublishC();
    while (!pipe.FusedRetired()) {
        std::this_thread::yield();
    }
    REQUIRE(g_ran_c.size() == 1);
    REQUIRE(g_ran_c.front() == 99);
    pipe.Stop();
    REQUIRE_FALSE(pipe.FusedRetired());
}

TEST_CASE("Fused uploads respect queued readers and A joins preserve C state",
          "[video_core][fused]") {
    Watchdog watchdog{"AB handoff"};
    for (const bool enabled : {false, true}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetGlobals(handler, pipe);
        static u8 role;
        role = StageIdA;
        REQUIRE(pipe.Start(StageOptions{.mode = 1,
                                        .cut_c = true,
                                        .check = true,
                                        .fused = true,
                                        .set_role = [](u8 stage) { role = stage; },
                                        .wake_producer = [] {},
                                        .ab_handoff = enabled}));
        bool uploaded = false;
        const auto upload = [&] { uploaded = role == StageIdB; };
        PostCallB(pipe, &SendToC, 99);
        handler.capture.push_back(7);
        REQUIRE_FALSE(pipe.TryRetiredUpload(upload));
        REQUIRE_FALSE(uploaded);
        REQUIRE(handler.capture.size() == 1);
        pipe.PublishC();
        while (!pipe.FusedRetired()) {
            std::this_thread::yield();
        }
        REQUIRE(pipe.TryRetiredUpload(upload) == enabled);
        REQUIRE(uploaded == enabled);
        REQUIRE(role == StageIdA);
        handler.capture.push_back(8);
        const auto before = handler.wrote[StageIdC];
        const u32 join = pipe.JoinABegin();
        const bool ordered = handler.logs[StageIdC].deltas == std::vector<u64>{7, 8};
        const u32 nested = pipe.JoinABegin();
        pipe.JoinAEnd(nested);
        pipe.JoinAEnd(join);
        REQUIRE(ordered);
        REQUIRE(nested == 0);
        REQUIRE((handler.wrote[StageIdC] == before) == enabled);
        REQUIRE(role == StageIdA);
        PostMarkB(pipe, 42, true);
        Drain(pipe);
        pipe.Stop();
        REQUIRE(handler.logs[StageIdC].deltas == handler.logs[StageIdB].deltas);
        REQUIRE(handler.bad_sequences == 0);
        REQUIRE(g_failures == 0);
    }
}

TEST_CASE("Nx2StagePipeline: AB cache scopes retire without renderer register traffic",
          "[video_core][fused]") {
    Watchdog watchdog{"unified cache owner"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    static u8 role;
    role = StageIdA;
    const StageOptions options{.mode = 1,
                               .check = true,
                               .fused = true,
                               .set_role = [](u8 stage) { role = stage; }};
    REQUIRE(pipe.Start(options));
    REQUIRE(pipe.FusedRetired());
    pipe.BeginB(RecordKind::Target, 1)[0] = 77;
    pipe.EndB();
    const auto& log = handler.logs[StageIdB];
    REQUIRE(log.target == 77);

    // More than one C batch. B must never retain the deltas for a later consumer.
    for (u32 i = 0; i <= MaxDeltaWords; ++i) {
        handler.capture.push_back(i);
        pipe.PostCbData(0x1000, &i, 1);
    }
    REQUIRE(log.cb.size() == MaxDeltaWords + 1);
    REQUIRE(log.deltas.back() == MaxDeltaWords);
    handler.capture.push_back(1234);
    const u32 outer = pipe.JoinABegin();
    REQUIRE(outer != 0);
    REQUIRE(log.deltas.back() == 1234);
    const u32 nested = pipe.JoinABegin();
    REQUIRE(nested == 0);
    pipe.JoinAEnd(nested);
    REQUIRE(pipe.JoinABegin() == 0);
    pipe.JoinAEnd(outer);

    u32 callbacks = 0;
    const bool ran = pipe.TryRunB([&] {
        REQUIRE(role == StageIdB);
        pipe.JoinFromB([&] { ++callbacks; });
        pipe.JoinFromBLocked([&] { ++callbacks; });
        pipe.ParkB([&] { ++callbacks; });
    });
    REQUIRE(ran);
    REQUIRE(callbacks == 3);
    REQUIRE(role == StageIdA);
    pipe.RequestBoundaryWork();
    REQUIRE_FALSE(pipe.ServiceFusedPark());
    REQUIRE(log.marks == 0);
    handler.capture.push_back(4567);
    PostMarkB(pipe, 400, true);
    pipe.PublishB();
    REQUIRE(log.deltas.back() == 4567);
    REQUIRE(log.last_mark == 400);
    REQUIRE(log.caught_up_marks == 1);
    REQUIRE(handler.logs[StageIdC].marks == 0);
    REQUIRE(handler.logs[StageIdC].deltas.empty());
    REQUIRE(handler.threads == 0);
    REQUIRE(handler.parks == 0);
    REQUIRE(handler.wrote[StageIdB] == 0);
    REQUIRE(handler.wrote[StageIdC] == 0);
    pipe.Stop();
    REQUIRE_FALSE(pipe.FusedRetired());
    REQUIRE(pipe.Start(options));
    Drain(pipe);
    pipe.Stop();
    REQUIRE(handler.bad_sequences == 0);
    REQUIRE(g_failures == 0);
}

TEST_CASE("Nx2StagePipeline: fused calls and join deltas respect C order and locked joins",
          "[video_core][fused]") {
    Watchdog watchdog{"fused join deltas"};
    for (const bool borrow : {false, true}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetGlobals(handler, pipe);
        static u8 role;
        role = StageIdA;
        REQUIRE(pipe.Start(StageOptions{.mode = 1,
                                        .cut_c = true,
                                        .check = true,
                                        .fused = true,
                                        .set_role = [](u8 stage) { role = stage; },
                                        .wake_producer = [] {},
                                        .join_deltas = borrow}));
        for (u64 n = 0; n < 256; ++n) {
            pipe.BeginB(RecordKind::Target, 1)[0] = n + 1;
            pipe.EndB();
            handler.capture.push_back(n);
            bool ordered = false;
            bool locked_pending = false;
            bool direct = false;
            const size_t before = handler.wrote[StageIdC];
            const bool ran = pipe.TryRunB([&] {
                pipe.JoinFromBLocked([&] {
                    locked_pending = handler.logs[StageIdC].deltas.size() == n;
                });
                direct = pipe.JoinFromB([&] {
                    const auto& log = handler.logs[StageIdC];
                    ordered = role == StageIdB && log.target == n + 1 &&
                              log.deltas.size() == n + 1 && log.deltas.back() == n;
                });
            });
            REQUIRE(ran);
            REQUIRE(ordered);
            REQUIRE(locked_pending);
            REQUIRE(direct == borrow);
            REQUIRE((handler.wrote[StageIdC] == before) == borrow);
            REQUIRE(role == StageIdA);
        }
        PostMarkB(pipe, 42, true);
        Drain(pipe);
        pipe.Stop();
        REQUIRE(handler.logs[StageIdC].deltas == handler.logs[StageIdB].deltas);
        REQUIRE(handler.bad_sequences == 0);
        REQUIRE(g_failures == 0);
    }
}

TEST_CASE("Nx2StagePipeline: disabled direct calls leave capture for a record", "[video_core]") {
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    REQUIRE(pipe.Start(StageOptions{.mode = 1,
                                    .cut_c = true,
                                    .fused = true,
                                    .set_role = [](u8) {},
                                    .wake_producer = [] {},
                                    .direct_calls = false}));
    handler.capture.push_back(73);
    bool ran = false;
    REQUIRE_FALSE(pipe.TryRunB([&] { ran = true; }));
    REQUIRE_FALSE(ran);
    REQUIRE(handler.capture.size() == 1);
    PostCallB(pipe, &RanOnB, 42);
    Drain(pipe);
    pipe.Stop();
    REQUIRE(handler.logs[StageIdC].deltas == std::vector<u64>{73});
    REQUIRE(g_ran_b == std::vector<u64>{42});
    REQUIRE(g_failures == 0);
}

TEST_CASE("Nx2StagePipeline: fused CB writes preserve splits and delta order across overflow",
          "[video_core][fused]") {
    Watchdog watchdog{"fused CB writes"};
    for (const bool direct : {true, false}) {
        FakeHandler handler;
        StagePipeline<FakeHandler> pipe{handler};
        g_failures = 0;
        static u8 role;
        role = StageIdA;
        StageOptions options{.mode = 1,
                             .cut_c = true,
                             .check = true,
                             .fused = true,
                             .set_role = [](u8 stage) { role = stage; },
                             .wake_producer = [] {},
                             .direct_cb = direct};
        REQUIRE(pipe.Start(options));
        constexpr u32 Max = StagePipeline<FakeHandler>::MaxCbDataCount;
        std::vector<u32> data(Max + 1, 7);
        data.back() = 9;
        handler.cb_source = data.data();
        handler.capture.assign(MaxDeltaWords, 11);
        pipe.PostCbData(0x1000, data.data(), 1);
        REQUIRE(handler.borrowed_cb == direct);
        REQUIRE(role == StageIdA);
        handler.capture.push_back(12);
        pipe.PostCbData(0x1004, data.data(), 1);
        REQUIRE_FALSE(handler.borrowed_cb);
        handler.capture.push_back(13);
        handler.cb_source = data.data() + Max;
        pipe.PostCbData(0x2000, data.data(), Max + 1);
        REQUIRE(handler.borrowed_cb == direct);
        REQUIRE(role == StageIdA);
        pipe.JoinAEnd(pipe.JoinABegin());
        pipe.Stop();

        const auto& cb = handler.logs[StageIdB].cb;
        REQUIRE(cb.size() == 4);
        REQUIRE(cb[2].data.size() == Max);
        REQUIRE(cb[3].address == 0x2000 + u64{Max} * 4);
        REQUIRE(cb[3].data == std::vector<u32>{9});
        std::vector<u64> expected(MaxDeltaWords, 11);
        expected.push_back(12);
        expected.push_back(13);
        REQUIRE(handler.logs[StageIdB].deltas == expected);
        REQUIRE(handler.logs[StageIdC].deltas == expected);
        REQUIRE(handler.bad_sequences == 0);
        REQUIRE(g_failures == 0);
    }
}

TEST_CASE("Nx2StagePipeline: fused buffer work is inline and only C retires marks",
          "[video_core][fused]") {
    Watchdog watchdog{"fused stage"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    static u8 role;
    static std::atomic<bool> woke;
    static std::atomic<bool> parked;
    role = StageIdA;
    woke = false;
    parked = false;
    handler.on_boundary = [] { g_pipe->ParkB([] { parked = true; }); };
    StageOptions options{.mode = 1,
                         .cut_c = true,
                         .check = true,
                         .fused = true,
                         .set_role = [](u8 stage) { role = stage; },
                         .wake_producer = [] { woke = true; }};
    REQUIRE(pipe.Start(options));
    for (u64 n = 0; n < 5000; ++n) {
        handler.capture.push_back(n);
        PostCallB(pipe, &RanOnB, n);
        REQUIRE(g_ran_b.size() == n + 1);
        REQUIRE(role == StageIdA);
        PostCallB(pipe, &SendToC, n);
    }
    const u32 first[]{1, 2};
    const u32 second[]{3};
    pipe.PostCbData(0x1000, first, 2);
    pipe.PostCbData(0x1008, second, 1);
    PostMarkB(pipe, 42, true);
    handler.capture.push_back(5000);
    Drain(pipe);
    REQUIRE(handler.logs[StageIdB].cb.size() == 2);
    REQUIRE(handler.logs[StageIdB].cb.back().data[0] == 3);
    REQUIRE(handler.logs[StageIdB].marks == 0);
    REQUIRE(handler.logs[StageIdC].last_mark == 42);
    REQUIRE(handler.logs[StageIdC].deltas.size() == 5001);
    REQUIRE(handler.logs[StageIdC].deltas == handler.logs[StageIdB].deltas);
    REQUIRE(g_ran_c == g_ran_b);
    REQUIRE(handler.wrote[StageIdB] == 0);
    REQUIRE(handler.threads == 1);

    // No further submissions. A must still wake to service C's request.
    pipe.RequestBoundaryWork();
    while (!woke.load()) {
        std::this_thread::yield();
    }
    REQUIRE(pipe.ServiceFusedPark());
    REQUIRE(parked.load());
    REQUIRE(role == StageIdA);
    pipe.Stop();
    REQUIRE(handler.bad_sequences == 0);
    REQUIRE(g_failures == 0);
}

TEST_CASE("Nx2StagePipeline: a join from A parks B (and C) after everything before it",
          "[video_core]") {
    Watchdog watchdog{"join from A"};
    for (const bool cut_c : {false, true}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetGlobals(handler, pipe);
        g_b_ran_count = 0;
        REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = cut_c}));
        for (u32 round = 0; round < 2000; ++round) {
            PostCallB(pipe, &CountOnB, round);
            if (cut_c) {
                PostCallB(pipe, &SendToC, round);
            }
            const u32 join = pipe.JoinABegin();
            // Everything before the join ran, B's records for C too.
            REQUIRE(g_b_ran_count.load(std::memory_order_relaxed) == round + 1);
            if (cut_c) {
                REQUIRE(g_ran_c.size() == round + 1);
            }
            if (round % 500 == 0) {
                // A sends nothing inside a join (K4); B, parked, runs nothing; after it, B goes on.
                std::this_thread::sleep_for(std::chrono::milliseconds{2});
                REQUIRE(g_b_ran_count.load(std::memory_order_relaxed) == round + 1);
                pipe.JoinAEnd(join);
                PostCallB(pipe, &CountOnB, round + 1000);
                Drain(pipe);
                REQUIRE(g_b_ran_count.load(std::memory_order_relaxed) == round + 1001);
                continue;
            }
            pipe.JoinAEnd(join);
        }
        Drain(pipe);
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(handler.bad_sequences == 0);
    }
}

namespace {
u32 g_committed{};
std::atomic<u32> g_lockstep_ran{};
void LockstepCall(const u64* payload, u32) {
    // A waits for this record: nothing after it was sent yet.
    Expect(payload[0] == g_committed, "lockstep: A waits for the record", payload[0], g_committed);
    g_lockstep_ran.store(static_cast<u32>(payload[0]) + 1, std::memory_order_relaxed);
}
void LockstepVerify(u8) {
    // A is still blocked in its EndB while the stage verifies.
    Expect(g_lockstep_ran.load(std::memory_order_relaxed) == g_committed + 1,
           "lockstep: verify while A waits", g_lockstep_ran.load(), g_committed);
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: =2 runs each record before A goes on, a join too (S8)",
          "[video_core]") {
    Watchdog watchdog{"lockstep"};
    for (const bool cut_c : {false, true}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetGlobals(handler, pipe);
        handler.on_verify = &LockstepVerify;
        g_lockstep_ran = 0;
        REQUIRE(pipe.Start(StageOptions{.mode = 2, .cut_c = cut_c, .verify_every = 3}));
        constexpr u32 Calls = 3000;
        for (u32 n = 0; n < Calls; ++n) {
            g_committed = n;
            PostCallB(pipe, &LockstepCall, n);
            // Depth 1: B ran it before EndB returned.
            REQUIRE(g_lockstep_ran.load(std::memory_order_relaxed) == n + 1);
            if (n % 10 == 9) {
                // A join in lockstep waits for the park ack, not the record's end (S8).
                const u32 join = pipe.JoinABegin();
                REQUIRE(g_lockstep_ran.load(std::memory_order_relaxed) == n + 1);
                pipe.JoinAEnd(join);
            }
        }
        Drain(pipe);
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(handler.bad_sequences == 0);
        // Every third record, the joins too (K8): 3000 calls, 300 joins and the drain's.
        REQUIRE(handler.logs[StageIdB].verifies == (Calls + Calls / 10 + 1) / 3);
    }
}

TEST_CASE("Nx2StagePipeline: marks reach the last stage in order", "[video_core]") {
    Watchdog watchdog{"marks"};
    for (const bool cut_c : {false, true}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetGlobals(handler, pipe);
        REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = cut_c, .check = true}));
        u64 position = 0;
        u32 caught_up = 0;
        for (u32 n = 0; n < 50'000; ++n) {
            position += 1 + n % 13;
            const bool batch_end = n % 5 == 0;
            caught_up += batch_end ? 1 : 0;
            PostMarkB(pipe, position, batch_end);
            if (n % 3 == 0) {
                PostCallB(pipe, &RanOnB, n);
            }
        }
        Drain(pipe);
        pipe.Stop();
        const auto& log = handler.logs[cut_c ? StageIdC : StageIdB];
        REQUIRE(g_failures == 0);
        REQUIRE(handler.bad_sequences == 0);
        REQUIRE(log.marks == 50'000);
        REQUIRE(log.caught_up_marks == caught_up);
        REQUIRE(log.last_mark == position);
        REQUIRE(handler.logs[cut_c ? StageIdB : StageIdC].marks == 0);
    }
}

namespace {
// Joins and parks between B and C (K3 as decided after R2, nx2_stages.h): B parks only at a
// record boundary of ring 2; C asks ParkB at a record boundary of its own and runs ring 3 on
// while it waits; C answers a join only once it ran up to its target.
std::atomic<bool> g_tick_done{};
std::atomic<u32> g_spin_b{};
std::atomic<u32> g_spin_c{};
std::vector<char> g_order;
std::mutex g_order_mutex;
u32 g_extra_records{};

void Order(char what) {
    std::scoped_lock lock{g_order_mutex};
    g_order.push_back(what);
}

/// The op of the ParkB a record of C asked for at its next record boundary (C's own).
void (*g_park_at_boundary)(){};
/// FakeHandler::on_boundary: C at a record boundary runs the ParkB a record asked for.
void ParkAtBoundary() {
    if (void (*const op)() = std::exchange(g_park_at_boundary, nullptr)) {
        g_pipe->ParkB(op);
    }
}
/// On C, inside a record: a ParkB with `op` at the record boundary after it (StageTickWork's
/// way).
void AskPark(void (*op)()) {
    g_park_at_boundary = op;
    g_pipe->RequestBoundaryWork();
}

/// Counted records for C: B numbers them (g_sent, B's own), C keeps the last one's number + 1.
u64 g_sent{};
std::atomic<u64> g_c_count{};
void CountOnC(const u64* payload, u32) {
    g_c_count.store(payload[0] + 1, std::memory_order_relaxed);
}
/// B inside a record of ring 2 (maybe a packet: no park point).
std::atomic<bool> g_b_in_record{};
std::atomic<u32> g_b_progress{};
std::atomic<u32> g_park_ops{};
/// B's g_sent once it ended its record (C reads it in a ParkB op, B parked).
u64 g_expected_c{};

/// A ParkB op: B parked at a record boundary of ring 2, C ran everything B sent before it
/// parked and took B's deltas (R2 F2); B runs nothing meanwhile.
void CheckParked() {
    Expect(!g_b_in_record.load(), "ParkB: B parks only at a record boundary of ring 2");
    Expect(g_c_count.load() == g_expected_c, "ParkB: C ran ring 3 up to where B parked",
           g_c_count.load(), g_expected_c);
    Expect(g_handler->logs[StageIdC].deltas == g_handler->logs[StageIdB].deltas,
           "ParkB: C's replica where B's is", g_handler->logs[StageIdC].deltas.size(),
           g_handler->logs[StageIdB].deltas.size());
    const u32 before = g_b_progress.load();
    Spin(20000);
    Expect(g_b_progress.load() == before, "ParkB: B runs nothing while parked",
           g_b_progress.load(), before);
    ++g_park_ops;
    Order('c');
}

void AskCheckedPark(const u64*, u32) {
    Spin(g_spin_c.load(std::memory_order_relaxed));
    AskPark(&CheckParked);
}

void ResetK3(FakeHandler& handler, TestPipeline& pipe) {
    ResetGlobals(handler, pipe);
    handler.on_boundary = &ParkAtBoundary;
    g_order.clear();
    g_park_at_boundary = nullptr;
    g_sent = 0;
    g_c_count = 0;
    g_expected_c = 0;
    g_b_in_record = false;
    g_b_progress = 0;
    g_park_ops = 0;
    g_tick_done = false;
}

void TickOnC(const u64*, u32) {
    Spin(g_spin_c.load(std::memory_order_relaxed));
    AskPark([] {
        Expect(g_handler->parks.load() == 1, "ParkB: B parked", g_handler->parks.load(), 1);
        Expect(g_ran_c.size() == g_extra_records, "ParkB: C ran ring 3 up to where B parked",
               g_ran_c.size(), g_extra_records);
        Order('c');
    });
    g_tick_done.store(true, std::memory_order_seq_cst);
}

/// On B: C gets a tick (which asks B to park at C's next boundary), a mark, maybe more than ring
/// 3 holds; then, without those, B joins C while C waits for B to park, or before.
void TickAndJoinOnB(const u64* payload, u32) {
    g_b_in_record = true;
    PostCallC(*g_pipe, &TickOnC, payload[0]);
    u64* const body = g_pipe->BeginC(RecordKind::Mark, 1);
    body[0] = payload[0] + 1;
    g_pipe->EndC();
    g_pipe->PublishC();
    for (u32 i = 0; i < g_extra_records; ++i) {
        // Ring 3 fills while C waits in ParkB: C runs it on, B waits for room, parking nowhere.
        PostCallC(*g_pipe, &RanOnC, i, 200);
    }
    if (g_extra_records == 0) {
        Spin(g_spin_b.load(std::memory_order_relaxed));
        g_pipe->JoinFromB([] {
            Expect(g_tick_done.load(), "JoinFromB: C ran the tick B sent before");
            Order('b');
        });
    }
    g_b_in_record = false;
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: JoinFromB and ParkB asked at once (K3)", "[video_core]") {
    Watchdog watchdog{"JoinFromB and ParkB"};
    std::mt19937 random{1234};
    for (const u8 mode : {u8{1}, u8{2}}) {
        for (u32 round = 0; round < 300; ++round) {
            FakeHandler handler;
            TestPipeline pipe{handler};
            ResetK3(handler, pipe);
            // Who asks first varies: B joining before or after C asks B to park.
            g_spin_b = random() % 20000;
            g_spin_c = random() % 20000;
            g_extra_records = round % 3 == 2 ? 40 : 0;
            REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
            PostCallB(pipe, &TickAndJoinOnB, 100);
            PostMarkB(pipe, 1000, true);
            Drain(pipe);
            pipe.Stop();
            REQUIRE(g_failures == 0);
            REQUIRE(g_tick_done);
            if (g_extra_records == 0) {
                // B's join first (C answers it once reached, in its ParkB wait too), then
                // C's park at B's next record boundary of ring 2.
                REQUIRE(g_order == std::vector<char>({'b', 'c'}));
            } else {
                REQUIRE(g_order == std::vector<char>({'c'}));
                REQUIRE(g_ran_c.size() == g_extra_records);
            }
            REQUIRE(handler.parks == 1);
            REQUIRE(handler.hazards[0] == 0);
            REQUIRE(handler.hazards[1] == 0);
            REQUIRE(handler.logs[StageIdC].last_mark == 1000);
        }
    }
}

namespace {
void TickOnly(const u64*, u32) {
    AskPark([] {
        ++g_park_ops;
        Order('c');
    });
}
void SendTick(const u64*, u32) {
    PostCallC(*g_pipe, &TickOnly, 0);
    g_pipe->PublishC();
}
std::atomic<u32> g_boundary_runs{};
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: ParkB wakes a B waiting for records", "[video_core]") {
    Watchdog watchdog{"ParkB wakes B"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetK3(handler, pipe);
    REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = true}));
    PostCallB(pipe, &SendTick, 0);
    pipe.PublishB();
    // B has nothing more and sleeps; C's park request wakes it.
    while (g_park_ops.load() == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    REQUIRE(handler.parks == 1);
    Drain(pipe);
    pipe.Stop();
    REQUIRE(g_failures == 0);
    REQUIRE(g_order == std::vector<char>({'c'}));
}

TEST_CASE("Nx2StagePipeline: C's boundary work runs when asked while C waits", "[video_core]") {
    Watchdog watchdog{"boundary work"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetK3(handler, pipe);
    g_boundary_runs = 0;
    handler.on_boundary = [] { ++g_boundary_runs; };
    REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = true}));
    // C sleeps waiting for ring 3: an ask from another thread wakes it.
    std::this_thread::sleep_for(std::chrono::milliseconds{5});
    pipe.RequestBoundaryWork();
    while (g_boundary_runs.load() == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    Drain(pipe);
    pipe.Stop();
    REQUIRE(g_boundary_runs == 1);
    REQUIRE(g_failures == 0);
}

namespace {
// The wakes C's waits rely on (T9b review sinama-2): an ask or a park C must not sleep through.
std::atomic<bool> g_c_ran{};
void RunOnC(const u64*, u32) {
    g_c_ran = true;
}
void SendRunToC(const u64*, u32) {
    PostCallC(*g_pipe, &RunOnC, 0);
    g_pipe->PublishC();
}
/// Waits (yielding: a sleep is a scheduler tick on Windows) until `done` or `seconds` passed.
template <typename Done>
bool WaitFor(Done&& done, u32 seconds) {
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds{seconds};
    while (!done()) {
        if (std::chrono::steady_clock::now() >= give_up) {
            // A last look: this thread may have been off the processor the whole time.
            return done();
        }
        std::this_thread::yield();
    }
    return true;
}

std::atomic<bool> g_b_second_record{};
/// On C (its own boundary work, asked inside the record): ParkB once B is inside its next
/// record, which sends nothing; C then sleeps in its ParkB wait for records.
void ParkWhileBInSecond() {
    while (!g_b_second_record.load()) {
        std::this_thread::yield();
    }
    g_pipe->ParkB([] {
        ++g_park_ops;
        Order('c');
    });
}
void AskBoundaryOnC(const u64*, u32) {
    g_pipe->RequestBoundaryWork();
}
void SendBoundaryAskToC(const u64*, u32) {
    PostCallC(*g_pipe, &AskBoundaryOnC, 0);
    g_pipe->PublishC();
}
/// On B: long, nothing for C, no delta: B parks after it with nothing to publish.
void SleepOnB(const u64*, u32) {
    g_b_second_record = true;
    std::this_thread::sleep_for(std::chrono::milliseconds{5});
}

std::atomic<u32> g_boundary_asks_inside{};
void AskAgainInside() {
    ++g_boundary_runs;
    if (g_boundary_asks_inside.load() != 0) {
        --g_boundary_asks_inside;
        // Asked while it runs (StageTickWork's tick from inside): it runs again after.
        g_pipe->RequestBoundaryWork();
    }
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: boundary work asked around C's wait wakes it (sinama-2)",
          "[video_core]") {
    Watchdog watchdog{"boundary work around C's wait"};
    std::mt19937 random{8086};
    for (const u8 mode : {u8{1}, u8{2}}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetK3(handler, pipe);
        g_boundary_runs = 0;
        handler.on_boundary = [] { ++g_boundary_runs; };
        REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
        for (u32 round = 0; round < 1000; ++round) {
            g_c_ran = false;
            PostCallB(pipe, &SendRunToC, 0);
            pipe.PublishB();
            // C ran its last record and heads for its wait: ask in its spin, before it reads the
            // wake word or after.
            REQUIRE(WaitFor([] { return g_c_ran.load(); }, 5));
            Spin(random() % 16384);
            pipe.RequestBoundaryWork();
            REQUIRE(WaitFor([round] { return g_boundary_runs.load() == round + 1; }, 5));
        }
        Drain(pipe);
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(g_boundary_runs == 1000);
    }
}

TEST_CASE("Nx2StagePipeline: B parking with nothing to publish wakes C in ParkB (sinama-2)",
          "[video_core]") {
    Watchdog watchdog{"park wakes C"};
    for (const u8 mode : {u8{1}, u8{2}}) {
        for (u32 round = 0; round < 20; ++round) {
            FakeHandler handler;
            TestPipeline pipe{handler};
            ResetK3(handler, pipe);
            handler.on_boundary = &ParkWhileBInSecond;
            g_b_second_record = false;
            REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
            PostCallB(pipe, &SendBoundaryAskToC, 0);
            PostCallB(pipe, &SleepOnB, 0);
            pipe.PublishB();
            REQUIRE(WaitFor([] { return g_park_ops.load() == 1; }, 10));
            Drain(pipe);
            pipe.Stop();
            REQUIRE(g_failures == 0);
            REQUIRE(handler.parks == 1);
            REQUIRE(g_order == std::vector<char>({'c'}));
        }
    }
}

TEST_CASE("Nx2StagePipeline: boundary work asked while it runs runs again after (sinama-2)",
          "[video_core]") {
    Watchdog watchdog{"boundary work asked inside"};
    for (const u8 mode : {u8{1}, u8{2}}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetK3(handler, pipe);
        g_boundary_runs = 0;
        handler.on_boundary = &AskAgainInside;
        REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
        for (u32 round = 0; round < 50; ++round) {
            g_boundary_asks_inside = 1;
            pipe.RequestBoundaryWork();
            const bool twice =
                WaitFor([round] { return g_boundary_runs.load() == 2 * round + 2; }, 2);
            Expect(twice, "an ask made inside the boundary work runs it again",
                   g_boundary_runs.load(), 2 * round + 2);
            if (!twice) {
                break;
            }
        }
        Drain(pipe);
        pipe.Stop();
        REQUIRE(g_failures == 0);
    }
}

namespace {
std::atomic<bool> g_hold_entered{};
std::atomic<bool> g_hold_release{};
void HoldOnB(const u64*, u32) {
    g_hold_entered = true;
    while (!g_hold_release.load()) {
        std::this_thread::yield();
    }
    g_ran_b.push_back(0);
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: Stop ends at a record boundary without what is held", "[video_core]") {
    Watchdog watchdog{"stop"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    g_hold_entered = false;
    g_hold_release = false;
    REQUIRE(pipe.Start(StageOptions{.mode = 1}));
    PostCallB(pipe, &HoldOnB, 0);
    for (u32 n = 1; n < 100; ++n) {
        PostCallB(pipe, &RanOnB, n);
    }
    pipe.PublishB();
    while (!g_hold_entered.load()) {
        std::this_thread::yield();
    }
    // Shutdown: A stopped without a drain; B stops after the record it runs.
    std::jthread stopper{[&] { pipe.Stop(); }};
    std::this_thread::sleep_for(std::chrono::milliseconds{50});
    g_hold_release = true;
    stopper.join();
    REQUIRE(!pipe.Running());
    REQUIRE(g_ran_b.size() == 1);
}


namespace {
/// Stands for the buffer cache's mutex (recursive, B's).
std::recursive_mutex g_buffer_mutex;

/// A ParkB op takes the buffer mutex (K3: C only here, B parked holding none).
void ParkTakesLock() {
    const bool locked = g_buffer_mutex.try_lock();
    Expect(locked, "ParkB: B holds the buffer mutex no more");
    if (locked) {
        g_buffer_mutex.unlock();
    }
    CheckParked();
}
void AskLockedPark(const u64*, u32) {
    Spin(g_spin_c.load(std::memory_order_relaxed));
    AskPark(&ParkTakesLock);
}

/// On B (K3 (a), R2 F6): C asks to park; B sends counted records (with `payload[0]` > 0, more
/// than ring 3 holds), then joins holding the buffer mutex, as the buffer runtime's hook does.
void LockedJoinOnB(const u64* payload, u32) {
    g_b_in_record = true;
    PostCallC(*g_pipe, &AskLockedPark, 0);
    for (u32 i = 0; i < 6; ++i) {
        PostCallC(*g_pipe, &CountOnC, g_sent++);
    }
    g_pipe->PublishC();
    for (u64 i = 0; i < payload[0]; ++i) {
        // Ring 3 full: B waits for room inside its record, serving no park; C runs ring 3 on.
        PostCallC(*g_pipe, &CountOnC, g_sent++, 200);
        ++g_b_progress;
    }
    Spin(g_spin_b.load(std::memory_order_relaxed));
    {
        std::scoped_lock lock{g_buffer_mutex};
        const size_t wrote = g_handler->wrote[StageIdC];
        const u64 expected = g_sent;
        g_pipe->JoinFromBLocked([wrote, expected] {
            Expect(g_c_count.load() == expected, "JoinFromBLocked: C ran everything B sent before",
                   g_c_count.load(), expected);
            Expect(g_handler->wrote[StageIdC] == wrote, "JoinFromBLocked: no ring 3 record",
                   g_handler->wrote[StageIdC], wrote);
            // The op locks it again: B's own, the same thread.
            std::scoped_lock again{g_buffer_mutex};
            Order('b');
        });
        ++g_b_progress;
    }
    g_expected_c = g_sent;
    g_b_in_record = false;
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: a locked join while C asks ParkB, ring 3 full or not (K3 a)",
          "[video_core]") {
    Watchdog watchdog{"locked join"};
    std::mt19937 random{4321};
    for (const u8 mode : {u8{1}, u8{2}}) {
        for (u32 round = 0; round < 200; ++round) {
            FakeHandler handler;
            TestPipeline pipe{handler};
            ResetK3(handler, pipe);
            g_spin_b = random() % 20000;
            g_spin_c = random() % 20000;
            REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
            handler.capture = {u64{round} << 8 | 3};
            // Every other round more than ring 3 holds (40 records of 203 words, 2048 words).
            PostCallB(pipe, &LockedJoinOnB, round % 2 == 0 ? 0 : 40);
            handler.capture = {u64{round} << 8 | 4};
            PostCallB(pipe, &RanOnB, round);
            Drain(pipe);
            pipe.Stop();
            REQUIRE(g_failures == 0);
            REQUIRE(g_order == std::vector<char>({'b', 'c'}));
            REQUIRE(g_park_ops == 1);
            REQUIRE(handler.hazards[0] == 0);
            REQUIRE(handler.hazards[1] == 0);
            REQUIRE(handler.logs[StageIdC].deltas == handler.logs[StageIdB].deltas);
        }
    }
}

namespace {
/// On B: C asks to park, B sends counted records (more than ring 3 holds with `payload[0]`).
void AskParkThenSendOnB(const u64* payload, u32) {
    g_b_in_record = true;
    PostCallC(*g_pipe, &AskLockedPark, 0);
    for (u64 i = 0; i < payload[0]; ++i) {
        PostCallC(*g_pipe, &CountOnC, g_sent++, 200);
        ++g_b_progress;
    }
    g_expected_c = g_sent;
    g_b_in_record = false;
}
/// On B, the record after (with a delta): it sends nothing, takes the buffer mutex and joins at
/// once, as the buffer runtime's hook inside a packet whose draw has not gone to C yet.
void LockedJoinPendingOnB(const u64*, u32) {
    g_b_in_record = true;
    {
        std::scoped_lock lock{g_buffer_mutex};
        const size_t wrote = g_handler->wrote[StageIdC];
        g_pipe->JoinFromBLocked([wrote] {
            Expect(g_handler->wrote[StageIdC] == wrote, "JoinFromBLocked: no ring 3 record",
                   g_handler->wrote[StageIdC], wrote);
            Expect(g_handler->logs[StageIdC].deltas.size() + 1 ==
                       g_handler->logs[StageIdB].deltas.size(),
                   "JoinFromBLocked: the record's delta stays pending",
                   g_handler->logs[StageIdC].deltas.size(),
                   g_handler->logs[StageIdB].deltas.size());
            Order('b');
        });
        ++g_b_progress;
    }
    g_b_in_record = false;
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: a locked join leaves B's pending deltas pending (sinama-1)",
          "[video_core]") {
    Watchdog watchdog{"locked join, deltas pending"};
    std::mt19937 random{1357};
    for (const u8 mode : {u8{1}, u8{2}}) {
        for (u32 round = 0; round < 120; ++round) {
            FakeHandler handler;
            TestPipeline pipe{handler};
            ResetK3(handler, pipe);
            // Wide: C's ParkB served before the join's record or waiting through it.
            g_spin_c = random() % 60000;
            REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
            handler.capture = {u64{round} << 8 | 3};
            PostCallB(pipe, &AskParkThenSendOnB, round % 2 == 0 ? 0 : 40);
            handler.capture = {u64{round} << 8 | 4};
            PostCallB(pipe, &LockedJoinPendingOnB, 0);
            pipe.PublishB();
            while (g_park_ops.load() == 0) {
                std::this_thread::yield();
            }
            Drain(pipe);
            pipe.Stop();
            REQUIRE(g_failures == 0);
            REQUIRE(g_order.size() == 2);
            REQUIRE(g_park_ops == 1);
            REQUIRE(handler.hazards[1] == 0);
            // The pending delta reached C afterwards (ServePark, A's join).
            REQUIRE(handler.logs[StageIdC].deltas == handler.logs[StageIdB].deltas);
            REQUIRE(handler.logs[StageIdB].deltas.size() == 2);
        }
    }
}

namespace {
std::atomic<bool> g_b_waits_record{};

/// On C, inside a record: =2 runs the op at once (B waits for this record's end); =1 is a
/// hazard, served at B's next record boundary of ring 2.
void ParkInsideOnC(const u64*, u32) {
    if (g_pipe->Options().mode == 2) {
        g_pipe->ParkB([] {
            Expect(g_b_waits_record.load(), "=2: B waits for the record C asked inside");
            ++g_park_ops;
            Order('c');
        });
    } else {
        g_pipe->ParkB([] {
            Expect(!g_b_in_record.load(), "=1: B parks at a record boundary of ring 2");
            ++g_park_ops;
            Order('c');
        });
    }
}
/// On B: a record for C that asks ParkB inside it; at =2 then a JoinFromB.
void ParkInsideThenJoinOnB(const u64*, u32) {
    g_b_in_record = true;
    g_b_waits_record = true;
    PostCallC(*g_pipe, &ParkInsideOnC, 0);
    g_b_waits_record = false;
    if (g_pipe->Options().mode == 2) {
        Expect(g_park_ops.load() == 1, "=2: the op ran while B waited for the record's end",
               g_park_ops.load(), 1);
        g_pipe->JoinFromB([] { Order('b'); });
    } else {
        g_pipe->PublishC();
    }
    ++g_b_progress;
    g_b_in_record = false;
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: ParkB inside a record, =2 lockstep and =1 hazard", "[video_core]") {
    Watchdog watchdog{"ParkB inside a record"};
    for (const u8 mode : {u8{2}, u8{1}}) {
        for (u32 round = 0; round < 50; ++round) {
            FakeHandler handler;
            TestPipeline pipe{handler};
            ResetK3(handler, pipe);
            REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
            PostCallB(pipe, &ParkInsideThenJoinOnB, 0);
            pipe.PublishB();
            if (mode == 1) {
                // The hazard's limit: C, not running ring 3 on, would hang on a B blocked on C
                // (a join from A passed on before C's request): B parks idle first.
                while (g_park_ops.load() == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                }
            }
            Drain(pipe);
            pipe.Stop();
            REQUIRE(g_failures == 0);
            REQUIRE(g_park_ops == 1);
            REQUIRE(handler.parks == 1);
            if (mode == 2) {
                REQUIRE(g_order == std::vector<char>({'c', 'b'}));
                REQUIRE(handler.hazards[0] == 0);
            } else {
                REQUIRE(g_order == std::vector<char>({'c'}));
                REQUIRE(handler.hazards[0] == 1);
            }
            REQUIRE(handler.hazards[1] == 0);
        }
    }
}

namespace {
/// On B: maybe C asks to park, B sends `count` counted records, then joins (locked or not):
/// the op runs after every record B sent before (R2 F1), with or without a ParkB waiting. Bare
/// (locked, nothing sent first): the record's deltas still pending at the join, the buffer
/// runtime's case (T9b review sinama-1).
void SendThenJoinB(const u64* payload, u32) {
    const u32 count = static_cast<u32>(payload[0] & 0xff);
    const bool locked = ((payload[0] >> 8) & 1) != 0;
    const bool ask_park = ((payload[0] >> 9) & 1) != 0;
    const bool bare = ((payload[0] >> 10) & 1) != 0;
    g_b_in_record = true;
    if (ask_park) {
        PostCallC(*g_pipe, &AskCheckedPark, 0);
    }
    for (u32 i = 0; i < count; ++i) {
        PostCallC(*g_pipe, &CountOnC, g_sent++);
    }
    const u64 expected = g_sent;
    const size_t wrote = g_handler->wrote[StageIdC];
    const auto op = [locked, bare, expected, wrote] {
        Expect(g_c_count.load() == expected, "a join from B: C ran everything B sent before",
               g_c_count.load(), expected);
        if (locked) {
            Expect(g_handler->wrote[StageIdC] == wrote, "JoinFromBLocked: no ring 3 record",
                   g_handler->wrote[StageIdC], wrote);
            if (bare) {
                // C parked: its replica behind B's by this record's two deltas at least.
                Expect(g_handler->logs[StageIdC].deltas.size() + 2 <=
                           g_handler->logs[StageIdB].deltas.size(),
                       "JoinFromBLocked: the deltas stay pending",
                       g_handler->logs[StageIdC].deltas.size(),
                       g_handler->logs[StageIdB].deltas.size());
            }
        } else {
            Expect(g_handler->logs[StageIdC].deltas == g_handler->logs[StageIdB].deltas,
                   "JoinFromB: C's replica took B's deltas",
                   g_handler->logs[StageIdC].deltas.size(),
                   g_handler->logs[StageIdB].deltas.size());
        }
        Order('b');
    };
    if (locked) {
        g_pipe->JoinFromBLocked(op);
    } else {
        g_pipe->JoinFromB(op);
    }
    ++g_b_progress;
    g_expected_c = g_sent;
    g_b_in_record = false;
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: a join from B runs after everything B sent before (K3, F1)",
          "[video_core]") {
    Watchdog watchdog{"JoinFromB"};
    std::mt19937 random{777};
    for (const u8 mode : {u8{1}, u8{2}}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetK3(handler, pipe);
        REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true, .check = true}));
        u32 parks_asked = 0;
        for (u32 round = 0; round < 600; ++round) {
            g_spin_c = random() % 4000;
            const bool locked = round % 2 == 1;
            const bool bare = locked && round % 6 == 1;
            const bool ask_park = round % 3 == 0;
            parks_asked += ask_park ? 1 : 0;
            handler.capture = {u64{round} << 8 | 1, u64{round} << 8 | 2};
            PostCallB(pipe, &SendThenJoinB,
                      (bare ? 0 : round % 40) | (locked ? 0x100u : 0u) |
                          (ask_park ? 0x200u : 0u) | (bare ? 0x400u : 0u));
            handler.capture = {u64{round} << 8 | 5};
            PostCallB(pipe, &RanOnB, round);
            if (round % 7 == 0) {
                Drain(pipe);
            }
        }
        Drain(pipe);
        // The last park asked runs at B's next record boundary of ring 2: wait for it.
        while (g_park_ops.load() != parks_asked) {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(handler.bad_sequences == 0);
        REQUIRE(g_order.size() == 600 + parks_asked);
        REQUIRE(handler.hazards[0] == 0);
        REQUIRE(handler.hazards[1] == 0);
        REQUIRE(handler.logs[StageIdC].deltas == handler.logs[StageIdB].deltas);
        REQUIRE(handler.logs[StageIdB].deltas.size() == 1800);
    }
}

namespace {
/// On B: C asks to park; B sends `payload[0]` counted records (some long); its next record of
/// ring 2 brings deltas B passes on only when it parks (R2 F2: C runs on up to there first).
void SendAndParkOnB(const u64* payload, u32) {
    g_b_in_record = true;
    PostCallC(*g_pipe, &AskCheckedPark, 0);
    for (u64 i = 0; i < payload[0]; ++i) {
        PostCallC(*g_pipe, &CountOnC, g_sent++, i % 5 == 0 ? 150 : 0);
    }
    ++g_b_progress;
    g_expected_c = g_sent;
    g_b_in_record = false;
}
void ProgressOnB(const u64*, u32) {
    ++g_b_progress;
}
/// A (the main thread) waits for B: in BeginB / EndB or its join. =2 checks C's replica only
/// then, the primaries where the record left them (T9b review protokol-2).
std::atomic<bool> g_a_waiting{};
void VerifyWhileAWaits(u8 stage) {
    if (stage == StageIdC) {
        Expect(g_a_waiting.load(), "=2: C verifies while A waits");
    }
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: a ParkB's op runs once C ran up to where B parked (K3, F2)",
          "[video_core]") {
    Watchdog watchdog{"ParkB run on"};
    std::mt19937 random{99};
    for (const u8 mode : {u8{1}, u8{2}}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetK3(handler, pipe);
        handler.on_verify = &VerifyWhileAWaits;
        REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
        for (u32 round = 0; round < 300; ++round) {
            g_spin_c = random() % 30000;
            handler.capture = {u64{round} << 8 | 6};
            g_a_waiting = true;
            PostCallB(pipe, &SendAndParkOnB, random() % 60);
            g_a_waiting = false;
            // Deltas B applies and has not passed on when C's park comes after this record (B
            // idle after it: A's join, which would pass them on, only once the park ran).
            handler.capture = {u64{round} << 8 | 7, u64{round} << 8 | 8};
            g_a_waiting = true;
            PostCallB(pipe, &ProgressOnB, 0);
            g_a_waiting = false;
            pipe.PublishB();
            while (g_park_ops.load() != round + 1) {
                std::this_thread::yield();
            }
            g_a_waiting = true;
            Drain(pipe);
            g_a_waiting = false;
        }
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(handler.parks == 300);
        REQUIRE(handler.hazards[0] == 0);
        REQUIRE(handler.hazards[1] == 0);
    }
}

namespace {
void SlowAskParkOnC(const u64* payload, u32) {
    std::this_thread::sleep_for(std::chrono::milliseconds{payload[0]});
    AskPark([] {
        const u32 before = g_b_progress.load();
        std::this_thread::sleep_for(std::chrono::milliseconds{2});
        Expect(g_b_progress.load() == before, "ParkB: B runs nothing while parked",
               g_b_progress.load(), before);
        ++g_park_ops;
        Order('c');
    });
}
void SendSlowAsk(const u64* payload, u32) {
    PostCallC(*g_pipe, &SlowAskParkOnC, payload[0]);
    g_pipe->PublishC();
    ++g_b_progress;
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: =2 checks no record B writes as it parks, A going on (protokol-2)",
          "[video_core]") {
    Watchdog watchdog{"park deltas check"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetK3(handler, pipe);
    handler.on_verify = &VerifyWhileAWaits;
    REQUIRE(pipe.Start(StageOptions{.mode = 2, .cut_c = true}));
    for (u32 round = 0; round < 200; ++round) {
        // Deltas B applies and keeps: the record sends nothing to C.
        handler.capture = {u64{round} << 8 | 9, u64{round} << 8 | 10};
        g_a_waiting = true;
        PostCallB(pipe, &ProgressOnB, 0);
        g_a_waiting = false;
        // C's boundary work asked by A (StageTickWork outside a join): B parks idle, passing
        // them in a record of their own while A goes on.
        g_park_at_boundary = &CheckParked;
        pipe.RequestBoundaryWork();
        while (g_park_ops.load() != round + 1) {
            std::this_thread::yield();
        }
    }
    g_a_waiting = true;
    Drain(pipe);
    g_a_waiting = false;
    pipe.Stop();
    REQUIRE(g_failures == 0);
    REQUIRE(handler.parks == 200);
    REQUIRE(handler.logs[StageIdC].deltas == handler.logs[StageIdB].deltas);
    REQUIRE(handler.logs[StageIdB].deltas.size() == 400);
}

namespace {
/// T9b review kilit-4: C held inside a record (as by a lock B holds) while B joins.
std::atomic<bool> g_c_held{};
std::atomic<bool> g_c_release{};
std::chrono::steady_clock::time_point g_c_released_at;
std::atomic<s64> g_op_after_release_ms{-1};
void HoldOnC(const u64*, u32) {
    g_c_held = true;
    while (!g_c_release.load()) {
        std::this_thread::yield();
    }
}
/// C going on (behind, not stuck): record n of these ends once the test let n + 1 of them end.
std::atomic<u64> g_c_steps{};
void StepOnC(const u64* payload, u32) {
    g_c_held = true;
    while (g_c_steps.load() <= payload[0] && !g_c_release.load()) {
        std::this_thread::yield();
    }
}
/// payload[0]: 0, C held on one record; n, C on n records the test ends one by one.
void HoldCThenJoinOnB(const u64* payload, u32) {
    if (payload[0] == 0) {
        PostCallC(*g_pipe, &HoldOnC, 0);
    }
    for (u64 n = 0; n < payload[0]; ++n) {
        PostCallC(*g_pipe, &StepOnC, n);
    }
    g_pipe->JoinFromB([] {
        Expect(g_c_release.load(), "the join's op runs once C went on");
        g_op_after_release_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - g_c_released_at)
                                    .count();
        Order('b');
    });
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: STAGE_CHECK reports a join from B while it waits (kilit-4)",
          "[video_core]") {
    Watchdog watchdog{"join stall"};
    // 0: C held on one record (its second report stuck, a deadlock suspect); 3: C going on from
    // record to record, one a report (slow, never stuck; R2c review).
    for (const u64 steps : {u64{0}, u64{3}, u64{0}, u64{3}}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetK3(handler, pipe);
        g_c_held = false;
        g_c_release = false;
        g_c_steps = 0;
        g_op_after_release_ms = -1;
        REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = true, .check = true}));
        PostCallB(pipe, &HoldCThenJoinOnB, steps);
        pipe.PublishB();
        REQUIRE(WaitFor([] { return g_c_held.load(); }, 10));
        // The reports come while the join waits (C still held), not once it ended.
        const u32 reports = steps == 0 ? 2 : static_cast<u32>(steps);
        for (u32 report = 1; report <= reports; ++report) {
            const bool came = WaitFor([&] { return handler.join_stalls.load() >= report; }, 10);
            Expect(came, "a join waiting past 50 ms is reported while it waits, then every second",
                   handler.join_stalls.load(), report);
            if (!came) {
                break;
            }
            if (steps != 0 && report < reports) {
                // C goes on to its next record before the next report.
                g_c_steps = report;
            }
        }
        Expect(handler.join_stall_ms.load() >= 50, "the report says how long it waited",
               handler.join_stall_ms.load());
        g_c_released_at = std::chrono::steady_clock::now();
        g_c_release = true;
        Drain(pipe);
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(g_order == std::vector<char>({'b'}));
        if (steps == 0) {
            REQUIRE(handler.join_stuck >= 1);
        } else {
            REQUIRE(handler.join_stuck == 0);
        }
        // C's ack wakes B at once (SignalWatched), not at the watch's next timeout (a WatchEvery
        // after the last report, just before the release).
        REQUIRE(g_op_after_release_ms.load() >= 0);
        REQUIRE(g_op_after_release_ms.load() < WatchEvery.count() / 2);
    }
}

TEST_CASE("Nx2StagePipeline: C waiting in ParkB parks for A's join on its way", "[video_core]") {
    Watchdog watchdog{"ParkB and A's join"};
    for (const u8 mode : {u8{1}, u8{2}}) {
        for (const u64 delay : {u64{0}, u64{1}, u64{20}}) {
            FakeHandler handler;
            TestPipeline pipe{handler};
            ResetK3(handler, pipe);
            REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
            PostCallB(pipe, &SendSlowAsk, delay);
            // B passes the join on to C and waits for C's ack (no park point): C, maybe in its
            // ParkB wait, runs ring 3 on to the Join and parks for A.
            const u32 join = pipe.JoinABegin();
            Order('a');
            pipe.JoinAEnd(join);
            while (g_park_ops.load() == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds{1});
            }
            Drain(pipe);
            pipe.Stop();
            REQUIRE(g_failures == 0);
            REQUIRE(g_order.size() == 2);
            REQUIRE(handler.parks == 1);
            REQUIRE(handler.hazards[0] == 0);
        }
    }
}

TEST_CASE("Nx2StagePipeline: a join inside a join sends nothing (K4)", "[video_core]") {
    Watchdog watchdog{"nested join"};
    for (const bool cut_c : {false, true}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetGlobals(handler, pipe);
        g_b_ran_count = 0;
        REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = cut_c, .check = true}));
        PostCallB(pipe, &CountOnB, 0);
        const u32 outer = pipe.JoinABegin();
        REQUIRE(outer != 0);
        const size_t wrote = handler.wrote[StageIdB];
        // Nested: no record, no wait (the stages are parked already), and its end ends nothing.
        const u32 inner = pipe.JoinABegin();
        REQUIRE(inner == 0);
        pipe.JoinAEnd(inner);
        REQUIRE(handler.wrote[StageIdB] == wrote);
        REQUIRE(g_b_ran_count == 1);
        pipe.JoinAEnd(outer);
        PostCallB(pipe, &CountOnB, 1);
        Drain(pipe);
        REQUIRE(g_b_ran_count == 2);
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(handler.bad_sequences == 0);
    }
}

namespace {
std::atomic<bool> g_join_pending_ack{};
std::atomic<u32> g_join_verifies{};
std::vector<u64> g_expected_deltas;
/// =2: the Join's check runs after its deltas, while A still waits for the park ack (K8).
void VerifyAtJoin(u8 stage) {
    if (!g_join_pending_ack.load()) {
        return;
    }
    Expect(g_handler->logs[stage].deltas == g_expected_deltas,
           "K8: a join verifies after its deltas", g_handler->logs[stage].deltas.size(),
           g_expected_deltas.size());
    ++g_join_verifies;
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: =2 verifies a join before its park ack (K8)", "[video_core]") {
    Watchdog watchdog{"K8"};
    for (const bool cut_c : {false, true}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetGlobals(handler, pipe);
        handler.on_verify = &VerifyAtJoin;
        g_join_verifies = 0;
        g_expected_deltas.clear();
        REQUIRE(pipe.Start(StageOptions{.mode = 2, .cut_c = cut_c}));
        for (u32 n = 0; n < 200; ++n) {
            PostCallB(pipe, &RanOnB, n);
            const u64 delta = u64{n} << 16 | 0x7;
            handler.capture = {delta};
            g_expected_deltas.push_back(delta);
            g_join_pending_ack = true;
            const u32 join = pipe.JoinABegin();
            g_join_pending_ack = false;
            pipe.JoinAEnd(join);
        }
        pipe.Stop();
        REQUIRE(g_failures == 0);
        // B's check of each join, and C's (the deltas passed on in its Join record).
        REQUIRE(g_join_verifies == (cut_c ? 400U : 200U));
    }
}

TEST_CASE("Nx2StagePipeline: B passes deltas on in records that hold them (K9, K11)",
          "[video_core]") {
    Watchdog watchdog{"passed deltas"};
    FakeHandler handler;
    // Rings of the real size: a record of MaxDeltaWords deltas fits ring 3.
    StagePipeline<FakeHandler> pipe{handler};
    g_failures = 0;
    REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = true, .check = true}));
    std::vector<u64> sent;
    for (u32 n = 0; n < 20; ++n) {
        // Records B consumes alone, each with most of a header's deltas: more than one ring 3
        // record holds pile up on B.
        const u32 count = MaxDeltaWords - n * 37;
        for (u32 i = 0; i < count; ++i) {
            handler.capture.push_back(u64{n} << 32 | i);
            sent.push_back(u64{n} << 32 | i);
        }
        pipe.PostCbData(0x1000 + n * 0x100, reinterpret_cast<const u32*>(&n), 1);
    }
    pipe.JoinAEnd(pipe.JoinABegin());
    pipe.Stop();
    REQUIRE(g_failures == 0);
    REQUIRE(handler.bad_sequences == 0);
    REQUIRE(handler.logs[StageIdB].deltas == sent);
    REQUIRE(handler.logs[StageIdC].deltas == sent);
}

namespace {
std::atomic<u64> g_stored_mark{};
void StoreMark(u64 position) {
    g_stored_mark.store(position, std::memory_order_release);
}
/// The front's Drain without a join: waits (up to 5 s) for the last stage to store `position`.
bool WaitStored(u64 position) {
    return WaitFor(
        [position] { return g_stored_mark.load(std::memory_order_acquire) == position; }, 5);
}
std::atomic<u32> g_c_calls{};
void CountCallOnC(const u64*, u32) {
    ++g_c_calls;
}
/// On B: a call for C as the last record of B's batch.
void SendCountToC(const u64*, u32) {
    PostCallC(*g_pipe, &CountCallOnC, 0);
}
std::atomic<bool> g_unblock_b{};
void BlockOnB(const u64*, u32) {
    while (!g_unblock_b.load()) {
        std::this_thread::yield();
    }
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: C stores B's marks without a join (R1 dikis-1)", "[video_core]") {
    Watchdog watchdog{"marks without a join"};
    FakeHandler handler;
    TestPipeline pipe{handler};
    ResetGlobals(handler, pipe);
    handler.on_mark = &StoreMark;
    g_stored_mark = 0;
    g_unblock_b = false;
    REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = true}));
    // Batches ending in a caught-up mark, as RunStagedBack's PostBatchEnd: B sleeps after each.
    u64 position = 0;
    for (u32 batch = 0; batch < 200; ++batch) {
        for (u32 n = 0; n < batch % 5; ++n) {
            PostCallB(pipe, &RanOnB, n);
        }
        position += 100;
        PostMarkB(pipe, position, true);
        pipe.PublishB();
        REQUIRE(WaitStored(position));
    }
    // A record for C at the end of B's batch, no mark after it: C runs it while B sleeps.
    g_c_calls = 0;
    PostCallB(pipe, &SendCountToC, 0);
    pipe.PublishB();
    for (u32 ms = 0; ms < 5000 && g_c_calls.load() == 0; ++ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    REQUIRE(g_c_calls == 1);
    // A mark inside B's batch, the record after it long: C stores it meanwhile.
    position += 100;
    PostMarkB(pipe, position, false);
    PostCallB(pipe, &BlockOnB, 0);
    pipe.PublishB();
    const bool stored = WaitStored(position);
    g_unblock_b = true;
    REQUIRE(stored);
    Drain(pipe);
    pipe.Stop();
    REQUIRE(g_failures == 0);
}

namespace {
/// T9b review protokol-1: the mark after which a ParkB's op runs (B asked for it before).
std::atomic<u64> g_held_position{};
std::atomic<bool> g_held_op_ran{};
void HeldMarkOp() {
    // The front's Drain waits for the mark: it must not end while the op uses the caches.
    Expect(g_stored_mark.load() != g_held_position.load(),
           "ParkB's op runs before C stores the mark after its ask", g_stored_mark.load(),
           g_held_position.load());
    g_held_op_ran = true;
    ++g_park_ops;
}
void StoreMarkAfterOp(u64 position) {
    if (position == g_held_position.load()) {
        Expect(g_held_op_ran.load(), "C stores the mark once the op ran", position);
    }
    StoreMark(position);
}
/// On B: counted records for C (some long: C behind), then what StageTickWork does on B: C's
/// boundary work asked, for a ParkB. A's caught-up mark comes next (RunStagedBack's batch end).
void SendThenAskBoundaryOnB(const u64* payload, u32) {
    for (u64 i = 0; i < payload[0]; ++i) {
        PostCallC(*g_pipe, &CountOnC, g_sent++, i % 4 == 0 ? 200 : 0);
    }
    g_pipe->PublishC();
    Spin(g_spin_b.load(std::memory_order_relaxed));
    g_park_at_boundary = &HeldMarkOp;
    g_pipe->RequestBoundaryWork();
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: C stores a mark after the ParkB asked before it (protokol-1)",
          "[video_core]") {
    Watchdog watchdog{"held mark"};
    std::mt19937 random{2027};
    for (const u8 mode : {u8{1}, u8{2}}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetK3(handler, pipe);
        handler.on_mark = &StoreMarkAfterOp;
        g_stored_mark = 0;
        g_held_position = 0;
        REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
        u64 position = 0;
        for (u32 round = 0; round < 300; ++round) {
            g_spin_b = random() % 20000;
            g_held_op_ran = false;
            position += 100;
            g_held_position = position;
            PostCallB(pipe, &SendThenAskBoundaryOnB, random() % 40);
            PostMarkB(pipe, position, true);
            pipe.PublishB();
            // The front's Drain: it ends once C stored the mark, the op having run.
            REQUIRE(WaitStored(position));
            REQUIRE(g_held_op_ran);
        }
        Drain(pipe);
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(g_park_ops == 300);
        REQUIRE(handler.parks == 300);
        REQUIRE(handler.logs[StageIdC].caught_up_marks == 300);
    }
}

namespace {
/// The first mark C holds in a round of the test below: a ParkB's op runs before C stores it.
std::atomic<u64> g_first_held{};
void HeldMarksOp() {
    Expect(g_stored_mark.load() < g_first_held.load(),
           "ParkB's op runs before C stores a mark it held for it", g_stored_mark.load(),
           g_first_held.load());
    ++g_park_ops;
}
/// From B: a mark straight into ring 3 (as B passes A's), not published.
void PostMarkC(u64 position) {
    u64* const body = g_pipe->BeginC(RecordKind::Mark, 1, MarkCaughtUp);
    body[0] = position;
    g_pipe->EndC();
}
void AskHeldMarksParkOnC(const u64*, u32) {
    AskPark(&HeldMarksOp);
}
/// On B: C's boundary work asked for a ParkB, then what C runs in that ParkB's wait (C behind,
/// the marks held meanwhile), by payload[1]:
/// 0: two marks (the last one is stored);
/// 1: a record asking a second ParkB, then a mark (stored after the second op);
/// 2: a record asking boundary work with no ParkB (an empty TickWork queue), then a mark
///    (stored once that boundary work ran).
void HeldMarksOnB(const u64* payload, u32) {
    const u64 position = payload[0];
    g_park_at_boundary = &HeldMarksOp;
    g_pipe->RequestBoundaryWork();
    for (u64 i = 0; i < position % 8; ++i) {
        PostCallC(*g_pipe, &CountOnC, g_sent++, i % 4 == 0 ? 200 : 0);
    }
    switch (payload[1]) {
    case 0:
        PostMarkC(position - 20);
        PostCallC(*g_pipe, &CountOnC, g_sent++);
        break;
    case 1:
        PostCallC(*g_pipe, &AskHeldMarksParkOnC, 0);
        break;
    default:
        PostCallC(*g_pipe, &AskBoundaryOnC, 0);
        break;
    }
    PostMarkC(position);
    g_pipe->PublishC();
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: C stores the marks it held for ParkBs asked around them (protokol-1)",
          "[video_core]") {
    Watchdog watchdog{"held marks"};
    for (const u8 mode : {u8{1}, u8{2}}) {
        for (const u64 kind : {u64{0}, u64{1}, u64{2}}) {
            FakeHandler handler;
            TestPipeline pipe{handler};
            ResetK3(handler, pipe);
            handler.on_mark = &StoreMark;
            g_stored_mark = 0;
            u64 position = 0;
            for (u32 round = 0; round < 100; ++round) {
                position += 100 + round % 8;
                // The two marks of kind 0 (position - 20 and position): the op before both.
                g_first_held = kind == 0 ? position - 20 : position;
                if (round == 0) {
                    REQUIRE(pipe.Start(StageOptions{.mode = mode, .cut_c = true}));
                }
                u64* const body = pipe.BeginB(RecordKind::Call, 3);
                body[0] = reinterpret_cast<u64>(&HeldMarksOnB);
                body[1] = position;
                body[2] = kind;
                pipe.EndB();
                pipe.PublishB();
                REQUIRE(WaitStored(position));
                // Stored once every op of the round ran (the next round changes g_first_held).
                REQUIRE(g_park_ops.load() == (round + 1) * (kind == 1 ? 2U : 1U));
            }
            Drain(pipe);
            pipe.Stop();
            REQUIRE(g_failures == 0);
            REQUIRE(g_park_ops == (kind == 1 ? 200U : 100U));
            REQUIRE(handler.parks == g_park_ops.load());
            // One stored a round: of kind 0's two marks C held, the later one stands for both.
            REQUIRE(handler.logs[StageIdC].marks == 100);
            REQUIRE(handler.logs[StageIdC].caught_up_marks == 100);
        }
    }
}

namespace {
/// C's boundary work asks itself again until the pipeline stops: C holds a mark it ran meanwhile
/// (its ask before the mark) and stops with it held.
std::atomic<bool> g_ask_again{};
void AskAgainAlways() {
    if (g_ask_again.load()) {
        g_pipe->RequestBoundaryWork();
    }
}
void AskAgainOnC(const u64*, u32) {
    g_ask_again = true;
    g_pipe->RequestBoundaryWork();
}
/// On B, one batch of ring 3 (C runs it in one go, asking for boundary work at its start): the
/// ask, a caught-up mark, a record that tells the test C ran past the mark.
void AskThenMarkOnB(const u64* payload, u32) {
    PostCallC(*g_pipe, &AskAgainOnC, 0);
    PostMarkC(payload[0]);
    PostCallC(*g_pipe, &RunOnC, 0);
    g_pipe->PublishC();
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: C stores the mark it held as it stops (protokol-1)",
          "[video_core]") {
    Watchdog watchdog{"held mark at stop"};
    for (u32 round = 0; round < 20; ++round) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetK3(handler, pipe);
        handler.on_boundary = &AskAgainAlways;
        g_ask_again = false;
        g_c_ran = false;
        // =1 only: at =2 B's EndC waits for C to run each record, C busy with its boundary work.
        REQUIRE(pipe.Start(StageOptions{.mode = 1, .cut_c = true}));
        PostCallB(pipe, &AskThenMarkOnB, 700);
        pipe.PublishB();
        REQUIRE(WaitFor([] { return g_c_ran.load(); }, 5));
        pipe.Stop();
        REQUIRE(g_failures == 0);
        REQUIRE(handler.logs[StageIdC].marks == 1);
        REQUIRE(handler.logs[StageIdC].last_mark == 700);
        REQUIRE(handler.logs[StageIdC].caught_up_marks == 1);
    }
}

namespace {
std::atomic<u64> g_verified_target{};
void VerifyTarget(u8 stage) {
    // A Target record is not checked: the target checked is always the one of a record after it.
    Expect(g_handler->logs[stage].target != 0, "=2: a check has a target");
    g_verified_target = g_handler->logs[stage].target;
}
void PostTargetB(TestPipeline& pipe, u64 primary) {
    u64* const body = pipe.BeginB(RecordKind::Target, 1);
    body[0] = primary;
    pipe.EndB();
}
} // Anonymous namespace

TEST_CASE("Nx2StagePipeline: =2 checks no Target record, the record after it (R1 dikis-4)",
          "[video_core]") {
    Watchdog watchdog{"target check"};
    for (const bool cut_c : {false, true}) {
        FakeHandler handler;
        TestPipeline pipe{handler};
        ResetGlobals(handler, pipe);
        handler.on_verify = &VerifyTarget;
        REQUIRE(pipe.Start(StageOptions{.mode = 2, .cut_c = cut_c}));
        for (u64 target = 1; target <= 100; ++target) {
            const u32 before = handler.logs[StageIdB].verifies;
            PostTargetB(pipe, target);
            REQUIRE(handler.logs[StageIdB].verifies == before);
            PostCallB(pipe, &RanOnB, target);
            REQUIRE(handler.logs[StageIdB].verifies == before + 1);
            REQUIRE(g_verified_target == target);
        }
        Drain(pipe);
        pipe.Stop();
        REQUIRE(g_failures == 0);
        // 100 calls and the drain's join; C (cut c) its join alone.
        REQUIRE(handler.logs[StageIdB].verifies == 101);
        REQUIRE(handler.logs[StageIdC].verifies == (cut_c ? 1U : 0U));
    }
}

TEST_CASE("Read copies preserve order across source changes and fragmented staging offsets") {
    struct Region {
        u32 buffer_id;
        u64 offset;
    };
    const std::array<Region, 6> copies{{
        {3, 128}, {3, 192}, {3, 384}, {7, 448}, {3, 640}, {3, 704},
    }};
    std::vector<std::pair<size_t, size_t>> runs;
    std::vector<u64> offsets;
    const auto visit = [&](size_t first, size_t end) {
        runs.emplace_back(first, end);
        for (size_t i = first; i < end; ++i) {
            REQUIRE(copies[i].buffer_id == copies[first].buffer_id);
            offsets.push_back(copies[i].offset);
        }
    };
    REQUIRE(VideoCommon::ForEachReadCopyRun(std::span{copies}.first(0), visit) == 0);
    const size_t count = VideoCommon::ForEachReadCopyRun(copies, visit);
    REQUIRE(count == 3);
    const std::vector<std::pair<size_t, size_t>> expected{{0, 3}, {3, 4}, {4, 6}};
    REQUIRE(runs == expected);
    REQUIRE(offsets.size() == copies.size());
    for (size_t i = 0; i < copies.size(); ++i) {
        REQUIRE(offsets[i] == copies[i].offset);
    }
}

TEST_CASE("Demand extras only spend the budget on gaps in submitted coverage") {
    VideoCommon::ReadBatchBudget budget;
    const auto covered = [](auto visit) {
        visit(0, 16);
        visit(32, 64);
        visit(64, 80);
    };
    const auto scan = [&](auto visit) {
        VideoCommon::VisitReadGaps(0, 128, covered, visit);
    };
    budget.Collect(0, 96, 112, scan, [](DAddr, u64) { return true; });
    REQUIRE(budget.count == 3);
    REQUIRE(budget.bytes == 48);
    VideoCommon::VisitReadGaps(0, 128, [](auto visit) { visit(0, 128); },
                               [](DAddr, DAddr) { FAIL("already covered"); });
}

TEST_CASE("Read batches exclude the primary, skip rejected ranges and wrap at the cursor") {
    VideoCommon::ReadBatchBudget budget;
    std::vector<std::pair<DAddr, u64>> selected;
    budget.Collect(80, 30, 40, [](auto visit) {
        visit(10, 50);
        visit(60, 100);
    }, [&](DAddr addr, u64 length) {
        if (addr == 40) {
            return false;
        }
        selected.emplace_back(addr, length);
        return true;
    });
    const std::vector<std::pair<DAddr, u64>> expected{{80, 20}, {10, 20}, {60, 20}};
    REQUIRE(selected == expected);
    REQUIRE(budget.bytes == 60);
}

TEST_CASE("Demand batching resumes a partial range and caps fragmented work") {
    using Budget = VideoCommon::ReadBatchBudget;
    Budget first;
    const auto scan = [](auto visit) { visit(0, Budget::MaxBytes + 1024); };
    first.Collect(0, 0, 16, scan, [](DAddr, u64) { return true; });
    REQUIRE(first.Full());
    REQUIRE(first.next == Budget::MaxBytes + 16);
    Budget second;
    second.Collect(first.next, 0, 16, scan, [&](DAddr addr, u64 length) {
        if (!second.count) {
            REQUIRE(addr == first.next);
            REQUIRE(length == 1008);
        }
        return true;
    });
    REQUIRE(second.count == 2);
    Budget fragmented;
    for (size_t i = 0; i < Budget::MaxExtras; ++i) {
        REQUIRE(fragmented.Take(2 * i, 2 * i + 1) == 1);
    }
    REQUIRE(fragmented.Full());
    REQUIRE(fragmented.Take(1024, 2048) == 0);
}

TEST_CASE("Associative read predictions survive aliases and preserve a bounded drain tail") {
    using Table = VideoCommon::StageReadPredictions;
    Table table;
    table.Configure(true, false);
    constexpr DAddr first = Table::PageSize;
    constexpr DAddr second = first + 256 * Table::PageSize;
    for (DAddr addr : {first, second}) {
        table.Read(addr, true, false);
        table.Write(addr, 4, true);
        table.Read(addr, true, false);
        table.Write(addr, 4, true);
    }
    DAddr sent{};
    table.DrainBounded([&](DAddr page) {
        sent = page;
        table.Sent(page);
        return false;
    });
    REQUIRE(sent != 0);
    REQUIRE(table.Due());
    table.Write(sent, 4, true);
    REQUIRE(table.TakeOverwrites() == 1);
    REQUIRE(table.TakeOverwrites() == 0);
    u32 remaining{};
    table.DrainBounded([&](DAddr page) {
        REQUIRE(page != sent);
        ++remaining;
        return true;
    });
    REQUIRE(remaining == 1);
    REQUIRE_FALSE(table.Due());
}

TEST_CASE("Shared read predictions stay bounded when dedicated submissions are exhausted") {
    VideoCommon::StageReadPredictions table;
    table.Read(4096, true, false);
    table.Write(4096, 4, true);
    table.Read(4096, true, false);
    table.Write(4096, 4, true);
    for (u32 i = 0; i < table.Limit(); ++i) {
        table.Submitted();
    }
    REQUIRE_FALSE(table.Due());
    REQUIRE(table.Due(true));
    for (u32 i = 0; i < 16; ++i) {
        table.Submitted(true);
    }
    REQUIRE_FALSE(table.Due(true));
    table.Tick();
    REQUIRE(table.Due(true));
    REQUIRE(table.Due());
}

TEST_CASE("Merged early downloads credit every clean page and respect the exclusive end") {
    using Table = VideoCommon::StageReadPredictions;
    constexpr DAddr bytes = Table::PageSize;
    Table table;
    table.Configure(true, true);
    for (DAddr page = bytes; page <= 4 * bytes; page += bytes) {
        table.Read(page, true, false);
        table.Write(page, 4, true);
        table.Read(page, true, false);
        table.Write(page, 4, true);
    }
    table.Drain([&](DAddr page) { table.Sent(page); });
    std::vector<DAddr> visited;
    table.FinishPages(bytes + 8, 4 * bytes, true, [&](DAddr page) {
        visited.push_back(page);
        return page != 2 * bytes;
    });
    const std::vector<DAddr> expected{bytes, 2 * bytes, 3 * bytes};
    REQUIRE(visited == expected);
    REQUIRE(table.Read(bytes, false, false) == Table::Result::Ready);
    REQUIRE(table.Read(2 * bytes, true, false) == Table::Result::Miss);
    REQUIRE(table.Read(3 * bytes, false, false) == Table::Result::Ready);
    REQUIRE(table.Read(4 * bytes, false, false) == Table::Result::Miss);
}

TEST_CASE("Demand landings still retire pages without crediting speculative reads") {
    VideoCommon::StageReadPredictions table;
    constexpr DAddr page = VideoCommon::StageReadPredictions::PageSize;
    table.Read(page, true, false);
    table.Write(page, 4, true);
    table.Read(page, true, false);
    table.Write(page, 4, true);
    table.Drain([&](DAddr addr) { table.Sent(addr); });
    u32 visits{};
    const auto finish = [&](DAddr) {
        ++visits;
        return true;
    };
    table.FinishPages(page, page, true, finish);
    table.FinishPages(page, page + 1, false, finish);
    REQUIRE(visits == 1);
    REQUIRE(table.Read(page, false, false) == VideoCommon::StageReadPredictions::Result::Miss);
}

TEST_CASE("Adaptive read budgets grow only with feedback and shrink when idle") {
    using Table = VideoCommon::StageReadPredictions;
    Table table;
    table.Configure(true, true);
    constexpr DAddr addr = Table::PageSize;
    table.Read(addr, true, false);
    table.Write(addr, 4, true);
    table.Read(addr, true, false);
    for (u32 i = 0; i < 16; ++i) {
        table.Write(addr, 4, true);
        table.Drain([&](DAddr page) { table.Sent(page); });
        REQUIRE(table.Read(addr, true, true) == Table::Result::Pending);
        for (u32 j = 0; j < table.Limit(); ++j) {
            table.Submitted();
        }
        table.Tick();
    }
    REQUIRE(table.Limit() == 6);
    for (u32 i = 0; i < 64; ++i) {
        table.Tick();
    }
    REQUIRE(table.Limit() == 2);
}

TEST_CASE("Staged read prediction requires distinct writes and consumes a prediction once") {
    using Table = VideoCommon::StageReadPredictions;
    using Result = Table::Result;
    constexpr DAddr page = 7 * Table::PageSize;
    Table table;
    table.Read(page, true, false);
    table.Read(page, true, false);
    table.Write(page + 8, 4, true);
    REQUIRE_FALSE(table.Due());
    table.Read(page, true, false);
    table.Write(page - 1, 2, true);
    table.Write(page + 8, 4, true);
    REQUIRE(table.Due());
    u32 count = 0;
    table.Drain([&](DAddr candidate) {
        REQUIRE(candidate == page);
        ++count;
        table.Sent(candidate);
    });
    REQUIRE(count == 1);
    SECTION("Landed bytes") {
        table.Landed(page + 8);
        REQUIRE(table.Read(page, false, false) == Result::Ready);
        REQUIRE(table.Read(page, false, false) == Result::None);
    }
    SECTION("Submitted but still pending") {
        REQUIRE(table.Read(page, true, true) == Result::Pending);
    }
    SECTION("A newer GPU generation supersedes the copy without resubmitting") {
        table.Write(0, 512 * Table::PageSize, true);
        REQUIRE_FALSE(table.Due());
        table.Landed(page);
        REQUIRE(table.Read(page, false, false) == Result::None);
    }
    SECTION("Guest overwrite") {
        table.Write(page, 1, false);
        table.Landed(page);
        REQUIRE(table.Read(page, false, false) == Result::None);
    }
}

TEST_CASE("Staged read prediction bounds work and forgets stale addresses") {
    using Table = VideoCommon::StageReadPredictions;
    Table table;
    constexpr DAddr page = Table::PageSize;
    table.Read(page, true, false);
    table.Write(page, 4, true);
    table.Read(page, true, false);
    table.Write(page, 4, true);
    for (u32 i = 0; i < Table::FrameLimit; ++i) {
        table.Submitted();
    }
    REQUIRE_FALSE(table.Due());
    table.Tick();
    REQUIRE(table.Due());
    SECTION("Slot replacement") {
        table.Read(page + 256 * Table::PageSize, true, false);
    }
    SECTION("Age out") {
        for (u32 i = 0; i < 120; ++i) {
            table.Tick();
        }
    }
    table.Drain([](DAddr) { FAIL("stale candidate"); });
}

TEST_CASE("Dispatch readback shares only an already due grid submission") {
    for (bool shared : {false, true}) {
        for (bool grid_due : {false, true}) {
            for (bool eligible : {false, true}) {
                CAPTURE(shared, grid_due, eligible);
                u32 submits = 0;
                u32 attempts = 0;
                bool pending = false;
                const auto record = [&] {
                    ++attempts;
                    REQUIRE(submits == static_cast<u32>(grid_due && !shared));
                    pending = eligible;
                    return eligible;
                };
                const auto submit = [&] {
                    ++submits;
                    pending = false;
                };
                const bool copied = VideoCommon::SubmitDispatchReads(grid_due, shared, record, submit);
                REQUIRE_FALSE(pending);
                REQUIRE(attempts == static_cast<u32>(grid_due || !shared));
                REQUIRE(copied == (eligible && (grid_due || !shared)));
                REQUIRE(submits == static_cast<u32>(grid_due) + static_cast<u32>(eligible && !shared));
            }
        }
    }
}

TEST_CASE("Only sample state can defer buffer copies at a query fence") {
    using Op = VideoCommon::FenceOperation;
    VideoCommon::FenceOperations batch;
    REQUIRE_FALSE(batch.StateOnly());
    REQUIRE_FALSE(batch.CanReleaseState());
    batch.Add(Op::Cleanup);
    REQUIRE_FALSE(batch.StateOnly());
    REQUIRE_FALSE(batch.CanReleaseState());

    for (const auto state : {Op::ResetSamples, Op::AmendSamples}) {
        batch = {};
        batch.Add(state);
        REQUIRE(batch.StateOnly());
        REQUIRE(batch.CanReleaseState());
        batch.Add(Op::ResetSamples);
        batch.Add(Op::AmendSamples);
        REQUIRE(batch.StateOnly());
        batch.Add(Op::Cleanup);
        REQUIRE_FALSE(batch.StateOnly());
        REQUIRE(batch.CanReleaseState());

        for (const auto strong : {Op::Report, Op::Replicate, Op::Other}) {
            auto late = batch;
            late.Add(strong);
            REQUIRE_FALSE(late.CanReleaseState());
            VideoCommon::FenceOperations mixed;
            mixed.Add(strong);
            mixed.Add(state);
            REQUIRE_FALSE(mixed.StateOnly());
            REQUIRE_FALSE(mixed.CanReleaseState());
        }
    }
}

TEST_CASE("Recording drains include an executing chunk and wake a partial batch",
          "[video_core][fused]") {
    Watchdog watchdog{"recording drain"};
    Vulkan::RecordingQueue<u32> queue;
    std::atomic<bool> entered{};
    std::atomic<bool> release{};
    std::atomic<bool> drained{};
    std::vector<u32> recorded;
    std::jthread recorder{[&](std::stop_token stop) {
        size_t depth{};
        while (auto* value = queue.Next(stop, depth)) {
            entered.store(true);
            entered.notify_one();
            release.wait(false);
            recorded.push_back(*value);
        }
    }};
    auto chunk = std::make_unique<u32>(17);
    const auto* first = chunk.get();
    queue.Dispatch(chunk, true, 4);
    entered.wait(false);
    std::jthread waiter{[&] {
        queue.Drain();
        drained.store(true);
    }};
    std::this_thread::sleep_for(std::chrono::milliseconds{5});
    const bool returned_early = drained.load();
    release.store(true);
    release.notify_one();
    waiter.join();
    REQUIRE_FALSE(returned_early);
    REQUIRE(recorded.size() == 1);
    REQUIRE(recorded.front() == 17);

    *chunk = 23;
    REQUIRE_FALSE(queue.Dispatch(chunk, false, 4));
    REQUIRE(chunk.get() == first);
    queue.Drain();
    REQUIRE(recorded.size() == 2);
    REQUIRE(recorded.back() == 23);
}

TEST_CASE("Recording reuses chunks in order without waiting on a busy submission queue",
          "[video_core][fused]") {
    Watchdog watchdog{"recording and submission"};
    Vulkan::SubmissionQueue submissions;
    Vulkan::RecordingQueue<u32> queue;
    std::atomic<bool> entered{};
    std::atomic<bool> release{};
    std::vector<u32> recorded;
    std::jthread recorder{[&](std::stop_token stop) {
        size_t depth{};
        while (auto* value = queue.Next(stop, depth)) {
            if (*value == 0) {
                submissions.Push([&] {
                    entered.store(true);
                    entered.notify_one();
                    release.wait(false);
                });
            }
            recorded.push_back(*value);
        }
    }};
    auto chunk = std::make_unique<u32>();
    for (u32 i = 0; i < 4096; ++i) {
        *chunk = i;
        queue.Dispatch(chunk, i % 17 == 0, 4);
        if (i == 0) {
            entered.wait(false);
        }
        if (i % 53 == 0) {
            queue.Drain();
        }
    }
    queue.Drain();
    release.store(true);
    release.notify_one();
    submissions.Drain();
    REQUIRE(recorded.size() == 4096);
    for (u32 i = 0; i < recorded.size(); ++i) {
        REQUIRE(recorded[i] == i);
    }
}

TEST_CASE("Vulkan submissions and presentation events stay ordered across wraps and shutdown",
          "[video_core][fused]") {
    Watchdog watchdog{"submission queue"};
    std::vector<u32> events;
    std::thread::id consumer;
    {
        Vulkan::SubmissionQueue queue;
        queue.Push([&] { consumer = std::this_thread::get_id(); });
        for (u32 i = 0; i < 4096; ++i) {
            queue.Push([&, i] { events.push_back(i); });
        }
        queue.Drain();
        REQUIRE(consumer != std::this_thread::get_id());
        REQUIRE(events.size() == 4096);
        queue.Push([&] { events.push_back(4096); });
    }
    REQUIRE(events.size() == 4097);
    for (u32 i = 0; i < events.size(); ++i) {
        REQUIRE(events[i] == i);
    }
}

TEST_CASE("GPURender can record ahead while the submission worker is busy",
          "[video_core][fused]") {
    Watchdog watchdog{"record ahead"};
    std::atomic<bool> entered{};
    std::atomic<bool> release{};
    bool presented = false;
    Vulkan::SubmissionQueue queue;
    queue.Push([&] {
        entered.store(true);
        entered.notify_one();
        release.wait(false);
    });
    entered.wait(false);
    const auto depth = queue.Push([&] { presented = true; });
    release.store(true);
    release.notify_one();
    queue.Drain();
    REQUIRE(depth == 2);
    REQUIRE(presented);
}
