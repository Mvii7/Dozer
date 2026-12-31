// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <type_traits>
#include <unordered_map>

#include "common/common_types.h"

namespace Core {
class System;
}

namespace Tegra::Engines {
class EngineInterface;
}

namespace VideoCommon::Nx2Stages {
enum class JoinReason : u8;
}

namespace VideoCommon {

/// Where a deferred call runs with the back stages on (EDEN_NX2_BACK_STAGES, nx2_stages.h): bits
/// 4-5 of its Call entry, which the unstaged back (GpuSplit::Execute) ignores.
enum class DeferTarget : u8 {
    ReleaseTiming = 3, ///< Owner callback that may run inside an existing engine join
    Owner = 0, ///< The stage owning the caches (K1: BC), forwarded in the stream's order
    OnA = 1,   ///< A: register and draw manager work (FinishFrontMacro, IndirectDrawCall)
    Join = 2,  ///< A, the stages below parked (RunCommand, a channel to stage, ...)
};

// Splits the GPU thread in two (NX2_GPU_THREAD_SPLIT.md). The GPU thread (the front) takes the
// CPU's commands, parses command lists and runs the puller; engine method calls and everything
// behind them (register state, macros, draws, the rasterizer and its caches) run in order on a
// second thread (the back), fed through a single-producer single-consumer ring. Work the front
// would do on back-owned state is deferred into the same ring; the front waits for the back to
// catch up (Drain) only where it needs a result from that state, e.g. a semaphore it acquires.
// On for Switch 2 titles with the 3D and compute engines' macros on the front, against copies of
// the registers they read (Maxwell3D and KeplerCompute Front*), which sends the writes they make.
// EDEN_NX2_SPLIT=1 keeps the macros on the back; EDEN_NX2_SPLIT=0 runs everything on one thread.
class GpuSplit {
public:
    static GpuSplit& Get() {
        return instance;
    }

    /// Whether the front sends work to the back.
    [[nodiscard]] bool Active() const {
        return active.load(std::memory_order_relaxed);
    }
    /// Whether MaybeStart would start the split now (EDEN_NX2_SPLIT, a Switch 2 title, the
    /// accuracy settings).
    [[nodiscard]] bool CanStart() const;
    /// Whether the front runs the engines' macros (EDEN_NX2_SPLIT=2).
    [[nodiscard]] bool FrontMacros() const {
        return front_macros;
    }

    /// Starts the back thread once the split is wanted (EDEN_NX2_SPLIT=1, a Switch 2 title,
    /// commands read without cache flushes). Called by the front between commands.
    void MaybeStart(Core::System& system);
    void Stop();

    /// An engine method write, executed as DmaPusher would (method sink, ConsumeSink, call).
    /// `segment`: the engine's current_dma_segment for the call, when the engine reads it.
    void Method(Tegra::Engines::EngineInterface* engine, u32 method, u32 argument, bool is_last,
                const GPUVAddr* segment) {
        SelectEngine(engine);
        const size_t words = segment != nullptr ? 2 : 1;
        u64* const entry = ReserveEntry(words);
        entry[0] = static_cast<u64>(Kind::Method) | (is_last ? IsLast : 0) |
                   (segment != nullptr ? HasSegment : 0) | (u64{method & 0xffff} << 8) |
                   (u64{argument} << 32);
        if (segment != nullptr) {
            entry[1] = *segment;
        }
        Commit(words);
    }
    void MultiMethod(Tegra::Engines::EngineInterface* engine, u32 method, const u32* words,
                     u32 amount, u32 methods_pending, const GPUVAddr* segment);
    /// A write made by a macro: CallMethod without the method sink, as the engines' macros do.
    void MacroWrite(Tegra::Engines::EngineInterface* engine, u32 method, u32 argument) {
        if (batch_writes) {
            // EDEN_NX2_WRITE_BATCH: held, then sent with the macro writes after it to the same
            // engine as one entry (WritePending) before anything else enters the ring, and
            // published where its own entry would have been (Count).
            if (engine != front_engine || pending_count == MaxPending) [[unlikely]] {
                FlushPending();
                SelectEngine(engine);
            }
            pending[pending_count++] = (u64{argument} << 32) | (method & 0xffff);
            Count(1);
            return;
        }
        SelectEngine(engine);
        u64* const entry = Reserve(1);
        entry[0] = static_cast<u64>(Kind::Method) | IsLast | Direct | (u64{method & 0xffff} << 8) |
                   (u64{argument} << 32);
        Commit(1);
    }

    /// Runs `func` on the back after everything sent before it. Must be trivially copyable.
    template <typename Func>
    void Defer(const Func& func) {
        DeferTo<DeferTarget::Owner>(func);
    }
    /// Defer, on `Target`'s stage when the back stages run.
    template <DeferTarget Target, typename Func>
    void DeferTo(const Func& func) {
        static_assert(std::is_trivially_copyable_v<Func> && alignof(Func) <= alignof(u64));
        constexpr size_t payload = (sizeof(Func) + sizeof(u64) - 1) / sizeof(u64);
        u64* const entry = ReserveEntry(2 + payload);
        entry[0] = static_cast<u64>(Kind::Call) | TargetBits(Target) | (u64{payload} << 8);
        entry[1] = reinterpret_cast<u64>(&CallThunk<Func>);
        std::memcpy(entry + 2, &func, sizeof(Func));
        Commit(2 + payload);
    }
    void DeferFunction(std::function<void()>&& func);
    /// DeferFunction on `Target`'s stage.
    template <DeferTarget Target>
    void DeferFunctionTo(std::function<void()>&& func) {
        auto* const heap = new std::function<void()>(std::move(func));
        DeferTo<Target>([heap] {
            (*heap)();
            delete heap;
        });
    }

    /// Defer, returning where the copy of `func` went. Until Published(start) the back cannot
    /// see it: the front may still change the copy, e.g. merge a following draw into it. Runs on
    /// A with the back stages (its users are register and draw manager work).
    template <typename Func>
    u64* DeferEditable(const Func& func, u64& start) {
        static_assert(std::is_trivially_copyable_v<Func> && alignof(Func) <= alignof(u64));
        constexpr size_t payload = (sizeof(Func) + sizeof(u64) - 1) / sizeof(u64);
        u64* const entry = ReserveEntry(2 + payload);
        // After a skip to the ring's start (ReserveSlow) too, the entry is at write_position.
        start = write_position;
        entry[0] =
            static_cast<u64>(Kind::Call) | TargetBits(DeferTarget::OnA) | (u64{payload} << 8);
        entry[1] = reinterpret_cast<u64>(&CallThunk<Func>);
        std::memcpy(entry + 2, &func, sizeof(Func));
        Commit(2 + payload);
        return entry + 2;
    }
    /// Front: the position the next entry goes to (held macro writes are sent first).
    [[nodiscard]] u64 WritePosition() {
        FlushPending();
        return write_position;
    }
    /// Front: a position strictly after queued or held writes without flushing the current macro
    /// batch (flushes only if within MaxPending words of wrapping the ring).
    [[nodiscard]] u64 PendingPosition() {
        if (pending_count == 0) {
            return write_position;
        }
        if ((write_position & RingMask) + 1 + MaxPending <= RingWords) {
            return write_position + 1;
        }
        FlushPending();
        return write_position;
    }
    /// Front: whether the entry starting at `position` may already be visible to the back.
    [[nodiscard]] bool Published(u64 position) const {
        return position < published_local;
    }
    /// Front: changes with every Stop (positions and the ring start over).
    [[nodiscard]] u64 Session() const {
        return session;
    }

    /// Front, diagnostics (nx2_front_diag_hooks.h; no side effects): the write position, the
    /// macro writes held, how far the back ran; the ring's size and the most a batch holds.
    [[nodiscard]] u64 DiagWritePosition() const {
        return write_position;
    }
    [[nodiscard]] u32 DiagHeldWrites() const {
        return pending_count;
    }
    /// Published and consumed positions are safe to sample from a diagnostic thread.
    [[nodiscard]] u64 DiagPublished() const {
        return published.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 DiagConsumed() const {
        return consumed.load(std::memory_order_acquire);
    }

    /// EDEN_NX2_SPLIT_CHECK=1 (debug): reports, with its stack, a thread other than the back
    /// using back-owned state (the Vulkan scheduler) while the back runs entries.
    static inline bool check_owner{};
    static void CheckOwner(const char* where);

    /// Makes what was sent visible to the back (macro writes held too).
    void Publish();
    /// Waits until the back executed everything sent so far. Returns whether it had to wait.
    bool Drain();

    /// A semaphore release was just sent: once the back ran it, the word at `device_address` holds
    /// `payload`, or a value the front can't tell (`known` false: a reduction, a counter report).
    void NoteSemaphoreWrite(u64 device_address, u32 payload, bool known);
    /// A max release (QMD bit 19) was just sent: once the back ran it, the word holds at least
    /// `payload` (or the previous queued bound, if higher).
    void NoteSemaphoreMax(u64 device_address, u32 payload);
    /// An add release (QMD bit 26) was just sent: once the back ran it, the word advances by
    /// `delta`. When no unconsumed write is queued for `device_address`, `read_memory` is called
    /// after an acquire load of `consumed` to read the current guest word.
    void NoteSemaphoreAdd(u64 device_address, u32 delta, bool (*read_memory)(void*, u32&),
                          void* context);
    /// Something that may release a semaphore the front can't see was just sent (a report
    /// method or a macro of an engine whose macros run on the back).
    void NoteUnknownSemaphoreWrite() {
        unknown_write_position = WritePosition();
    }
    /// A compute launch was just sent: its QMD may release semaphores the front can't see.
    void NoteComputeLaunch() {
        compute_launch_position = WritePosition();
    }
    struct QueuedSemaphoreWrite {
        u32 payload;
        bool known;
        bool at_least;     ///< Lower bound (QMD max/add); valid for greater-or-equal acquires
        bool launch_after; ///< A compute launch was sent after it (NoteComputeLaunch)
    };
    /// The last write sent to the semaphore word at `device_address`, if the back may not have run
    /// it yet.
    [[nodiscard]] std::optional<QueuedSemaphoreWrite> QueuedSemaphoreWriteAt(
        u64 device_address) const;
    /// Diagnostics: the write position after the last release sent to the word at
    /// `device_address` if the back may not have run it, else 0.
    [[nodiscard]] u64 DiagSemaphoreWritePosition(u64 device_address) const;
    /// Whether a write NoteUnknownSemaphoreWrite noted may not have run yet.
    [[nodiscard]] bool UnknownSemaphoreWriteQueued() const {
        return unknown_write_position > consumed.load(std::memory_order_acquire);
    }
    /// Whether a compute launch NoteComputeLaunch noted may not have run yet.
    [[nodiscard]] bool ComputeLaunchQueued() const {
        return compute_launch_position > consumed.load(std::memory_order_acquire);
    }

    /// Whether the back ran everything published (so while the split is off). Any thread.
    [[nodiscard]] bool BackCaughtUp() const {
        return consumed.load(std::memory_order_seq_cst) == published.load(std::memory_order_seq_cst);
    }

    /// Back stages (nx2_stages.h), the last stage at a Mark: the back ran ring 1 up to
    /// `position` (D1; Drain, WaitForSpace and BackCaughtUp read it as from BackLoop).
    /// `caught_up`: A had run everything published then (the busy clock's BackStored).
    void StageConsumed(u64 position, bool caught_up);

    /// C can request exclusive cache access even while A is waiting for the front.
    void WakeFusedProducer() {
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_one();
    }
    /// Back stages, =3 (ExecA): B runs `words` words of ring 1 from `position` as BackLoop did,
    /// handing ring space back every 4096 words (B is the last stage).
    void StageExecute(u64 position, u64 words);
    /// BC: the engine the next StageExecute range starts with (EDEN_NX2_STAGE_COMPUTE).
    void StageSetEngine(Tegra::Engines::EngineInterface* engine) {
        stage_engine = engine;
    }

private:
    enum class Kind : u64 {
        Wrap,   ///< The rest of the ring is unused: continue at its start
        Engine, ///< The engine the next methods go to: word 1
        Method, ///< Bits 8-23 method, 32-63 argument; flags IsLast, HasSegment (word 1)
        Multi,  ///< Bits 8-23 method, 32-63 amount; word 1 methods pending, [segment], words
        Call,   ///< Bits 8-31 payload size in words; word 1 thunk, then the payload
        Batch,  ///< Bits 32-63 count, then a word per macro write: bits 0-15 method, 32-63
                ///< argument (each run as a Method entry with IsLast and Direct)
    };
    static constexpr u64 IsLast = 1 << 4;
    static constexpr u64 HasSegment = 1 << 5;
    static constexpr u64 Direct = 1 << 6; ///< Method: call it even if not executable (macros)
    /// Call: bits 4-5 the DeferTarget.
    static constexpr u64 TargetBits(DeferTarget target) {
        return static_cast<u64>(target) << 4;
    }
    static constexpr DeferTarget CallTarget(u64 head) {
        return static_cast<DeferTarget>((head >> 4) & 3);
    }

    static constexpr size_t RingWords = size_t{1} << 20; // 8 MiB
    static constexpr size_t RingMask = RingWords - 1;
    static constexpr u32 MaxMultiWords = 8192;
    static constexpr size_t PublishEvery = 256;
    /// Words a back waiting for work gets without waiting for publish_every (Commit).
    static constexpr size_t PublishAfterWait = 8;
    static constexpr u32 MaxPending = 64; ///< Macro writes in one Batch entry at most

public:
    static constexpr size_t DiagRingWords = RingWords;
    static constexpr u32 DiagMaxHeld = MaxPending;

private:
    template <typename Func>
    static void CallThunk(const u64* payload) {
        (*reinterpret_cast<const Func*>(payload))();
    }

    /// Room for an entry of `words` at the write position (never across the ring's end).
    u64* Reserve(size_t words) {
        const size_t index = write_position & RingMask;
        if (index + words <= RingWords && write_position + words - consumed_cache <= RingWords)
            [[likely]] {
            return &ring[index];
        }
        return ReserveSlow(words);
    }
    u64* ReserveSlow(size_t words);
    void Commit(size_t words) {
        write_position += words;
        if (batch_writes) {
            Count(words);
        } else if (write_position - published_local >= publish_every) {
            Publish();
            return;
        }
        // The back waits for work at the last position published (back_idle_at): it gets these
        // words after a few, not after publish_every. Acquires that no longer drain left it
        // spinning until then (Lichii #949, from 62db242b34).
        if (write_position - published_local >= PublishAfterWait &&
            back_idle_at.load(std::memory_order_relaxed) == published_local) {
            Publish();
        }
    }
    /// EDEN_NX2_WRITE_BATCH: counts an entry's words as the ring would hold them without
    /// batching (each macro write an entry of one word; a skip to the ring's start where that
    /// ring would skip) and publishes where that ring would have been published: every write
    /// reaches the back no later than its own entry did (a batch's header word, and the ring's
    /// own skips, which come elsewhere, are not counted).
    void Count(size_t words) {
        const size_t index = unbatched_position & RingMask;
        if (index + words > RingWords) {
            unbatched_position += RingWords - index;
        }
        unbatched_position += words;
        if (unbatched_position - unbatched_published >= publish_every) {
            Publish();
        }
    }
    /// Publish without the held writes or the count (WaitForSpace: a full ring, which the
    /// ring without batching filled elsewhere).
    void PublishRing();
    void StoreConsumed(u64 position);
    /// Room for any entry but a batch: the macro writes held so far go before it.
    u64* ReserveEntry(size_t words) {
        FlushPending();
        return Reserve(words);
    }
    /// Sends the held macro writes (EDEN_NX2_WRITE_BATCH) as one Batch entry.
    void FlushPending() {
        if (pending_count != 0) {
            WritePending();
        }
    }
    void WritePending();
    void WaitForSpace(size_t words);
    void SelectEngine(Tegra::Engines::EngineInterface* engine) {
        if (engine != front_engine) [[unlikely]] {
            SwitchEngine(engine);
        }
    }
    void SwitchEngine(Tegra::Engines::EngineInterface* engine);

    void BackLoop(std::stop_token stop_token);
    /// Runs the entry; `published_left`: words published from it on. Returns its size.
    size_t Execute(const u64* entry, u64 published_left);
    /// Execute with the engine in back_engine (the back, A) or in stage_engine (StageExecute).
    template <bool OnStage>
    size_t ExecuteIn(const u64* entry, u64 published_left);
    /// Back stages, EDEN_NX2_STAGE_COMPUTE=1: whether A hands the entry to BC with the compute
    /// engine's that follow it (a method of KeplerCompute, or a switch to it).
    bool StageComputeStarts(const u64* entry) const;

    /// Back stages (nx2_stages.h): BackLoop as stage A. Runs the engines' entries against the
    /// primary registers, sends ring 1's Call entries to their stage (DeferTarget), marks how far
    /// it ran (PostMark) instead of storing `consumed`; =3: only sends ring 1's ranges (ExecA).
    void RunStagedBack(std::stop_token stop_token);
    /// Execute on A: a Call entry runs by its DeferTarget (OnA here; Join in a join; Owner
    /// forwarded to B); the rest as Execute.
    size_t ExecuteStagedA(const u64* entry, u64 published_left);
    /// Whether A runs the entry in a join, and why: an executable method of an engine whose
    /// methods do not run on A (stage_maxwell null), or a Call entry tagged Join.
    bool StagedJoinStarts(const u64* entry, Nx2Stages::JoinReason& reason);
    /// In such a join, whether the next entry joins it too: an entry of an engine whose methods do
    /// not run on A (or a switch to one), a Call entry tagged Join (S9/2).
    bool StagedJoinContinues(const u64* entry) const;

    Core::System* system{};
    std::atomic<bool> active{};
    bool front_macros{};
    std::unique_ptr<u64[]> ring;

    // Front side.
    u64 write_position{};
    u64 published_local{};
    u64 consumed_cache{};
    u64 session{};
    /// Words between publishes: small right after a drain, while the back has nothing to do.
    size_t publish_every{PublishEvery};
    Tegra::Engines::EngineInterface* front_engine{};
    /// EDEN_NX2_WRITE_BATCH: macro writes to front_engine not in the ring yet (WritePending).
    std::array<u64, MaxPending> pending{};
    u32 pending_count{};
    bool batch_writes{};
    /// EDEN_NX2_BATCH_DIRECT: Batch entries go to the engine's CallMethodBatch (back side).
    bool batch_direct{};
    /// See Count: the write position and the last published one without batching.
    u64 unbatched_position{};
    u64 unbatched_published{};
    struct SemaphoreWrite {
        u64 position; ///< The write position once it was sent
        u32 payload;
        bool known;
        bool at_least;
    };
    /// NoteSemaphoreWrite's, by word address.
    std::unordered_map<u64, SemaphoreWrite> semaphore_writes;
    size_t semaphore_writes_limit{1024}; ///< Forget what the back ran past this many
    u64 unknown_write_position{};
    u64 compute_launch_position{};
    u64 sync_diag_position{}; ///< EDEN_NX2_SYNC_DIAG: the last release timed (NoteSemaphoreWrite)

    // Back side.
    Tegra::Engines::EngineInterface* back_engine{};
    /// Back stages: the engine of the ranges BC runs (StageExecute); A's copy of what BC has.
    Tegra::Engines::EngineInterface* stage_engine{};
    Tegra::Engines::EngineInterface* stage_engine_sent{};
    /// EDEN_NX2_STAGE_COMPUTE=1 with stages (=1) and cut a alone: KeplerCompute on BC.
    bool stage_compute{};
    bool compute_to_c{}; ///< Nx2Stages::ComputeToC, read when the back starts

    static GpuSplit instance;

    // 128 bytes: an x86 prefetcher pulls the next 64-byte line too, so these two counters
    // (one written by each thread) do not share a prefetched pair. back_waiting and wake are
    // touched together and stay on one line.
    alignas(128) std::atomic<u64> published{};
    alignas(128) std::atomic<u64> consumed{};
    alignas(128) std::atomic<bool> back_waiting{};
    std::atomic<u32> wake{};
    alignas(128) std::atomic<bool> front_waiting{};
    std::atomic<u32> front_wake{};
    /// The back's read position when it last ran out of work, stored before it waits.
    alignas(128) std::atomic<u64> back_idle_at{~u64{0}};
    std::jthread back_thread;
};

} // namespace VideoCommon
