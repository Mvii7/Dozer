// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/assert.h"
#include "common/logging.h"
#include "common/nx2_switch.h"
#include "common/nx2_sync_serial.h"
#include "common/settings.h"
#include "core/core.h"
#include "video_core/nx2_profile.h"
#include "video_core/control/channel_state.h"
#include "video_core/dma_pusher.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/engines/puller.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_acquire_peek.h"
#include "video_core/nx2_front_diag_hooks.h"
#include "video_core/nx2_mode_diag.h"
#include "video_core/nx2_sync_diag.h"
#include "video_core/rasterizer_interface.h"

namespace Tegra::Engines {

namespace {

namespace Diag = VideoCommon::Nx2FrontDiag;

constexpr u32 Gf100BindClassMask = 0xffff;
constexpr u32 Gf100BindValidMask =  0x1f0000 | Gf100BindClassMask;

// Reads a semaphore word, flushing a GPU-written copy out of the buffer cache first.
u32 ReadSemaphoreWord(DmaPusher& dma_pusher, GPUVAddr address) {
    if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address);
        device && dma_pusher.rasterizer->MustFlushRegion(*device, sizeof(u32),
                                                          VideoCommon::CacheType::BufferCache)) {
        dma_pusher.rasterizer->FlushRegion(*device, sizeof(u32),
                                           VideoCommon::CacheType::BufferCache);
    }
    return dma_pusher.memory_manager.Read<u32>(address);
}

// With the GPU thread split (gpu_split.h) the rasterizer belongs to the back thread: work that
// only feeds it runs there in order; reads of what it wrote first wait for it (DrainBack).
template <typename Func>
void OnBack(const Func& func) {
    if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
        split.Defer(func);
    } else {
        func();
    }
}

namespace Peek = VideoCommon::Nx2AcquirePeek;

// EDEN_NX2_ACQUIRE_PEEK (nx2_acquire_peek.h): =1 an acquire guest memory meets goes on without a
// drain where Decide allows it; =2 drains as before and logs where =1 would have gone on early.
Peek::Mode PeekMode() {
    static std::atomic<u32> cached_gen{0};
    static std::atomic<u8> cached_mode{0};
    const u32 gen = Common::Nx2Switch::Generation();
    if (cached_gen.load(std::memory_order_acquire) != gen) {
        const Peek::Mode mode = Peek::ParseMode(std::getenv("EDEN_NX2_ACQUIRE_PEEK"));
        cached_mode.store(static_cast<u8>(mode), std::memory_order_relaxed);
        cached_gen.store(gen, std::memory_order_release);
        return mode;
    }
    return static_cast<Peek::Mode>(cached_mode.load(std::memory_order_relaxed));
}

// EDEN_NX2_SEMEXEC_DEFER=1 (ProcessSemaphoreExecute): read once.
bool SemExecuteDefer() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_SEMEXEC_DEFER");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

// Switch 2 acquires and the puller's releases are tracked with the split on, for the switches or
// while profiling (the acquire peek line). Front thread only.
bool PeekTracking() {
    return (PeekMode() != Peek::Mode::Off || SemExecuteDefer() ||
            VideoCommon::Nx2Profile::Enabled()) &&
           VideoCommon::GpuSplit::Get().Active();
}

// Started over with each split session (GpuSplit::Session): the next may be another game, at the
// same device addresses.
Peek::Tracker& PeekTracker() {
    static Peek::Tracker tracker;
    static u64 session = ~u64{0};
    if (const u64 now = VideoCommon::GpuSplit::Get().Session(); now != session) {
        tracker = Peek::Tracker{};
        session = now;
    }
    return tracker;
}

// The caller is counted while profiling (EDEN_NX2_GPU_PROFILE, Nx2Profile::CountDrain).
void DrainBack(VideoCommon::Nx2Profile::DrainSite site) {
    VideoCommon::Nx2FrontDiag::CountDrain(VideoCommon::GpuSplit::Get(), site);
    if (PeekTracking()) {
        PeekTracker().Drained();
    }
}

// A release the puller just sent to the split's back (CheckWithoutDrain).
void NoteSplitRelease(DmaPusher& dma_pusher, GPUVAddr address, u32 payload, bool timestamp) {
    auto& split = VideoCommon::GpuSplit::Get();
    if (!split.Active()) {
        return;
    }
    if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address)) {
        split.NoteSemaphoreWrite(*device, payload, true);
        if (timestamp) {
            // The payload as 64 bits, followed by a 64-bit timestamp.
            split.NoteSemaphoreWrite(*device + 4, 0, true);
            split.NoteSemaphoreWrite(*device + 8, 0, false);
            split.NoteSemaphoreWrite(*device + 12, 0, false);
        }
    } else {
        split.NoteUnknownSemaphoreWrite();
    }
}

// A release the puller queued for the back (PeekTracking). A 16-byte one also writes a zero
// word after the payload and the timestamp after that.
void NoteRelease(DmaPusher& dma_pusher, GPUVAddr address, u32 payload, bool timestamp) {
    if (VideoCommon::Nx2FrontDiag::Tracking()) [[unlikely]] {
        VideoCommon::Nx2FrontDiag::NoteWrite(dma_pusher.memory_manager,
                                             VideoCommon::Nx2FrontDiag::WriteKind::Release,
                                             address, timestamp ? 16 : 4);
    }
    NoteSplitRelease(dma_pusher, address, payload, timestamp);
    if (!PeekTracking()) {
        return;
    }
    auto& tracker = PeekTracker();
    const s32 channel = dma_pusher.channel_state.bind_id;
    for (u32 word = 0; word < (timestamp ? 4U : 1U); ++word) {
        if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(address + word * 4)) {
            tracker.NoteRelease(*device, channel, word == 0 ? payload : 0, word < 2);
        }
    }
}

// The acquire peek line (EDEN_NX2_GPU_PROFILE): counted on the front, logged for the front's
// profile window once the next one has begun.
struct PeekStats {
    u64 window{}; ///< Nx2Profile's window start these are counted in
    std::array<u64, 3> acquires{};      ///< Equal, greater or equal, mask
    std::array<u64, 3> met_in_memory{}; ///< Of them: met by guest memory before the drain
    std::array<u64, static_cast<size_t>(Peek::Verdict::Count)> verdicts{}; ///< Of those
    u64 skipped{};        ///< Went on without a drain (=1)
    u64 met_then_unmet{}; ///< Met in memory before the drain, not after it
    u64 may_skip_unmet{}; ///< Of them: Decide said Skip
    u64 resumes{}; ///< Checks of a pending acquire (CanResumeAcquire: the scheduler's, Step's)
    u64 resumes_met{};    ///< Of them: met in memory before the drain
    u64 resumes_may_skip{};
    u64 resumes_latched{}; ///< Resumed without a drain, latched by a release (=1)
    u64 resumes_skipped{}; ///< Resumed without a drain, met in memory (=1)
    u64 sem_execute_deferred{}; ///< SEM_EXECUTE acquires checked on the back (SEMEXEC_DEFER)
    // Acquires memory did not meet before their drain (front diag), by what was pending for the
    // back over the word: a write of each kind, no write but work, nothing. Of them, met after.
    static constexpr size_t NoWriteWork = static_cast<size_t>(Diag::WriteKind::Count);
    static constexpr size_t NothingPending = NoWriteWork + 1;
    std::array<u64, NothingPending + 1> unmet{};
    std::array<u64, NothingPending + 1> unmet_met_after{};
    std::array<u64, static_cast<size_t>(Diag::WorkKind::Count)> unmet_work{}; ///< NoWriteWork's
};

thread_local PeekStats t_peek_stats;

size_t OperationIndex(u32 operation) {
    return operation == Peek::OpEqual ? 0 : operation == Peek::OpGequal ? 1 : 2;
}

void LogPeekStats(const PeekStats& stats, u64 window_ns) {
    const double per_second = 1e9 / static_cast<double>(window_ns);
    const auto rate = [per_second](u64 value) { return static_cast<double>(value) * per_second; };
    const auto verdict = [&](Peek::Verdict which) {
        return rate(stats.verdicts[static_cast<size_t>(which)]);
    };
    const auto& tracker = PeekTracker();
    LOG_INFO(HW_GPU,
             "GPU thread acquire peek per second: acquires {:.0f} (equal {:.0f}, greater or "
             "equal {:.0f}, mask {:.0f}), met in memory before the drain {:.0f} ({:.0f}/{:.0f}/"
             "{:.0f}): may skip {:.0f}, skipped {:.0f}; drain kept for mask {:.0f}, wrapped "
             "{:.0f}, queued release {:.0f}, not monotonic {:.0f}, new {:.0f}, not advanced "
             "{:.0f}, untracked {:.0f}; "
             "met in memory but not after the drain {:.0f} (may skip {:.0f}) | resume checks {:.0f} "
             "(met in memory {:.0f}, may skip {:.0f}; skipped: latched {:.0f}, met {:.0f}) | "
             "sem execute acquires deferred {:.0f} | words {} ({} went down), releases queued {}",
             rate(stats.acquires[0] + stats.acquires[1] + stats.acquires[2]),
             rate(stats.acquires[0]), rate(stats.acquires[1]), rate(stats.acquires[2]),
             rate(stats.met_in_memory[0] + stats.met_in_memory[1] + stats.met_in_memory[2]),
             rate(stats.met_in_memory[0]), rate(stats.met_in_memory[1]),
             rate(stats.met_in_memory[2]), verdict(Peek::Verdict::Skip), rate(stats.skipped),
             verdict(Peek::Verdict::Operation), verdict(Peek::Verdict::Wrapped),
             verdict(Peek::Verdict::QueuedRelease), verdict(Peek::Verdict::NotMonotonic),
             verdict(Peek::Verdict::New), verdict(Peek::Verdict::NotAdvanced),
             verdict(Peek::Verdict::Untracked),
             rate(stats.met_then_unmet), rate(stats.may_skip_unmet), rate(stats.resumes),
             rate(stats.resumes_met), rate(stats.resumes_may_skip), rate(stats.resumes_latched),
             rate(stats.resumes_skipped), rate(stats.sem_execute_deferred), tracker.Words(),
             tracker.WordsNotMonotonic(), tracker.QueuedReleases());
    if (!Diag::On()) {
        return;
    }
    std::string by_kind;
    for (size_t i = 0; i < stats.unmet.size(); ++i) {
        const char* const name = i < Diag::write_kind_names.size() ? Diag::write_kind_names[i]
                                 : i == PeekStats::NoWriteWork   ? "no write, work"
                                                                 : "nothing";
        by_kind += fmt::format("{}{} {:.0f} ({:.0f} met after)", i == 0 ? "" : ", ", name,
                               rate(stats.unmet[i]), rate(stats.unmet_met_after[i]));
    }
    std::string work;
    for (size_t i = 0; i < stats.unmet_work.size(); ++i) {
        work += fmt::format("{}{} {:.0f}", i == 0 ? "" : ", ", Diag::work_kind_names[i],
                            rate(stats.unmet_work[i]));
    }
    LOG_INFO(HW_GPU,
             "GPU thread acquires unmet before the drain per second, by what was pending over the "
             "word: {} | work pending of the no-write ones: {}",
             by_kind, work);
}

PeekStats& PeekStatsNow() {
    auto& stats = t_peek_stats;
    const u64 window = VideoCommon::Nx2Profile::t_data.window_start;
    if (stats.window != window) {
        if (stats.window != 0 && window > stats.window) {
            LogPeekStats(stats, window - stats.window);
        }
        stats = PeekStats{};
        stats.window = window;
    }
    return stats;
}

void CountPeek(u64 PeekStats::*counter) {
    if (VideoCommon::Nx2Profile::Enabled()) {
        ++(PeekStatsNow().*counter);
    }
}

enum class PeekSite { Acquire, Resume, SemExecute };

// An acquire's word in guest memory before the drain (PeekTracking), and what Decide says of it.
struct PeekRead {
    bool tracked{};
    std::optional<u64> device;
    u32 raw{};
    Peek::Verdict verdict{Peek::Verdict::Untracked};
};

PeekRead PeekBefore(DmaPusher& dma_pusher, GPUVAddr address, u32 operation, u32 value,
                    PeekSite site, std::optional<u32> known_raw = std::nullopt) {
    PeekRead read;
    if (!PeekTracking()) {
        return read;
    }
    read.tracked = true;
    read.raw = known_raw ? *known_raw : dma_pusher.memory_manager.Read<u32>(address);
    {
        constexpr u64 page_mask = 0xfffULL;
        const u64 page = address >> 12;
        const auto* mm = &dma_pusher.memory_manager;
        const size_t mm_id = mm->GetID();
        const u64 mapping_epoch = mm->MappingEpoch();
        const u64 generation = mm->TranslationGeneration();
        thread_local bool cached_valid{};
        thread_local size_t cached_mm_id{};
        thread_local u64 cached_mapping_epoch{};
        thread_local u64 cached_generation{};
        thread_local u64 cached_page{};
        thread_local u64 cached_dev_base{};
        thread_local bool cached_mapped{};
        if (cached_valid && cached_mm_id == mm_id && cached_mapping_epoch == mapping_epoch &&
            cached_generation == generation && cached_page == page) {
            if (cached_mapped) {
                read.device = cached_dev_base + (address & page_mask);
            }
        } else {
            read.device = mm->GpuToCpuAddress(address);
            cached_valid = true;
            cached_mm_id = mm_id;
            cached_mapping_epoch = mapping_epoch;
            cached_generation = generation;
            cached_page = page;
            cached_mapped = read.device.has_value();
            cached_dev_base = read.device ? (*read.device & ~page_mask) : 0;
        }
    }
    const bool met = Peek::Matches(operation, read.raw, value);
    if (read.device) {
        auto& tracker = PeekTracker();
        tracker.Observe(*read.device, read.raw);
        read.verdict = tracker.Decide(*read.device, dma_pusher.channel_state.bind_id, operation,
                                      value, read.raw);
    } else {
        read.verdict = met ? Peek::Verdict::Untracked : Peek::Verdict::Unmet;
    }
    if (!VideoCommon::Nx2Profile::Enabled()) {
        return read;
    }
    auto& stats = PeekStatsNow();
    if (site == PeekSite::Resume) {
        ++stats.resumes;
        stats.resumes_met += met ? 1 : 0;
        stats.resumes_may_skip += read.verdict == Peek::Verdict::Skip ? 1 : 0;
    } else if (site == PeekSite::Acquire) {
        const size_t index = OperationIndex(operation);
        ++stats.acquires[index];
        if (met) {
            ++stats.met_in_memory[index];
            ++stats.verdicts[static_cast<size_t>(read.verdict)];
        }
    }
    return read;
}

// The word as the drain left it (`current`). Where it no longer meets an acquire memory met
// before, a skip would have let the channel go on early: logged where Decide said Skip.
void PeekAfter(DmaPusher& dma_pusher, const PeekRead& read, GPUVAddr address, u32 operation,
               u32 value, u32 current) {
    if (!read.tracked) {
        return;
    }
    if (read.device) {
        PeekTracker().Observe(*read.device, current);
    }
    if (!Peek::Matches(operation, read.raw, value) || Peek::Matches(operation, current, value)) {
        return;
    }
    const bool may_skip = read.verdict == Peek::Verdict::Skip;
    if (VideoCommon::Nx2Profile::Enabled()) {
        auto& stats = PeekStatsNow();
        ++stats.met_then_unmet;
        stats.may_skip_unmet += may_skip ? 1 : 0;
    }
    if (!may_skip) {
        return;
    }
    static u64 reported{};
    if (++reported <= 16) {
        LOG_WARNING(HW_GPU,
                    "Acquire peek: channel {} semaphore {:#x} (op {}, {:#x}) met in memory "
                    "({:#x}) but not after the drain ({:#x})",
                    dma_pusher.channel_state.bind_id, address, operation, value, read.raw,
                    current);
    } else if ((reported & (reported - 1)) == 0) {
        LOG_WARNING(HW_GPU, "Acquire peek: {} acquires met in memory but not after the drain",
                    reported);
    }
}

// An acquire memory did not meet before its drain (front diag): what was pending over the word.
struct UnmetClass {
    bool counted{};
    size_t bucket{};
    u32 work{};
};

UnmetClass ClassifyUnmet(const PeekRead& read, u32 operation, u32 value) {
    UnmetClass result;
    if (!read.tracked || !read.device || !VideoCommon::Nx2Profile::Enabled() || !Diag::On() ||
        Peek::Matches(operation, read.raw, value)) {
        return result;
    }
    auto& state = Diag::Window();
    const u64 consumed = VideoCommon::GpuSplit::Get().DiagConsumed();
    const auto pending = state.pending.Query(*read.device, *read.device + 4, consumed);
    result.counted = true;
    result.work = pending.work;
    // The kinds that write a semaphore's value first
    constexpr std::array order{Diag::WriteKind::Release, Diag::WriteKind::Report,
                               Diag::WriteKind::Dma,     Diag::WriteKind::Inline,
                               Diag::WriteKind::CbData,  Diag::WriteKind::Download};
    result.bucket = pending.work != 0 ? PeekStats::NoWriteWork : PeekStats::NothingPending;
    for (const Diag::WriteKind kind : order) {
        if ((pending.writes & (1U << static_cast<u32>(kind))) != 0) {
            result.bucket = static_cast<size_t>(kind);
            break;
        }
    }
    return result;
}

void CountUnmet(const UnmetClass& unmet, bool met_after) {
    if (!unmet.counted) {
        return;
    }
    auto& stats = PeekStatsNow();
    ++stats.unmet[unmet.bucket];
    stats.unmet_met_after[unmet.bucket] += met_after ? 1 : 0;
    if (unmet.bucket == PeekStats::NoWriteWork) {
        for (size_t i = 0; i < stats.unmet_work.size(); ++i) {
            stats.unmet_work[i] += (unmet.work >> i) & 1;
        }
    }
}

bool SemExecuteReady(u32 operation, u32 word, u32 payload) {
    return operation == 0   ? word == payload
           : operation == 2 ? word >= payload
           : operation == 3 ? static_cast<s32>(word - payload) >= 0
           : operation == 4 ? (word & payload) != 0
           : operation == 5 ? (word & payload) == 0
                            : true;
}

// A SEM_EXECUTE acquire's check: it only logs a value it finds unmet.
void CheckSemExecute(u32 operation, GPUVAddr address, u32 word, u32 payload) {
    if (!SemExecuteReady(operation, word, payload)) {
        static std::atomic<u32> reported{};
        if (reported.fetch_add(1) < 8) {
            LOG_WARNING(HW_GPU, "SEM_EXECUTE op {} at {:#x}: {:#x} vs {:#x} not met, continuing",
                        operation, address, word, payload);
        }
    }
}

// An acquire was met: Decide's next skip on the word for this channel must wait for more.
void PeekMet(DmaPusher& dma_pusher, const PeekRead& read, u32 value) {
    if (read.tracked && read.device) {
        PeekTracker().Met(*read.device, dma_pusher.channel_state.bind_id, value);
    }
}

// =1: what an acquire Decide let go on without a drain may see. The word was written on the back
// after the work before its release; the front's reads of guest memory after this one stay after
// it (a compiler barrier: the order of the host's stores and loads is x86-64's).
void PeekSkipped() {
    std::atomic_thread_fence(std::memory_order_acquire);
}

// EDEN_NX2_ACQUIRE_NODRAIN (CheckWithoutDrain): unset or 1, greater-or-equal acquires and the
// polls of suspended ones are checked without draining the split's back where they can be; 0
// drains as before; 2 decides the same way, then drains anyway and logs where the word after the
// drain disagrees.
enum class NoDrainMode : u8 { Off, On, Verify };

NoDrainMode NoDrain() {
    static const NoDrainMode mode = [] {
        const char* value = std::getenv("EDEN_NX2_ACQUIRE_NODRAIN");
        return value == nullptr        ? NoDrainMode::On
               : value[0] == '0'       ? NoDrainMode::Off
               : value[0] == '2'       ? NoDrainMode::Verify
                                       : NoDrainMode::On;
    }();
    return mode;
}

// EDEN_NX2_ACQUIRE_NODRAIN_EQUAL (on unless =0, with ACQUIRE_NODRAIN): an equal acquire goes on
// without a drain when the last release sent to its word carries its value and the back has not
// run it yet. The word holds that release's payload once the back ran it, as a drain would have
// left it. Donkey Kong Bananza's acquires are ~80% equal ones.
bool NoDrainEqual() {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_ACQUIRE_NODRAIN_EQUAL");
}

// EDEN_NX2_ACQUIRE_SUSPEND (on unless =0): an equal acquire that needs a drain to decide and that
// memory does not meet suspends its channel without the drain, its waiter registered first. In
// Donkey Kong Bananza the release such an acquire waits for came from work sent after it (another
// channel's) for ~85% of them, so the drain waited for the back for nothing.
bool SuspendFirst() {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_ACQUIRE_SUSPEND");
}

// EDEN_NX2_ACQUIRE_SUSPEND_GEQ (on unless =0): also suspend a NotMet greater-or-equal acquire
// without draining the back. With FrontQmd active, queued releases already satisfy intra-GPU
// QMD waits; remaining NotMet acquires wait on another channel or the guest CPU.
bool SuspendGequal() {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_ACQUIRE_SUSPEND_GEQ");
}

// Whether the back writes a payload release to memory when it runs it: below High GPU accuracy,
// with fences that run their operations at once (FenceManager::SignalFence).
bool ReleasesLandAtOnce() {
    const bool delay_fence =
        Settings::IsGPUFenceBehaviorDefault()
            ? Settings::IsGPULevelHigh()
            : Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate();
    return !delay_fence && !Settings::IsGPULevelHigh();
}

enum class AcquireCheck {
    Met,         ///< By the word in memory
    MetByQueued, ///< By a release sent to the word that the back has not run yet
    NotMet,      ///< Nothing sent to the word meets it yet
    Drain,       ///< Drain the split and read the word as before
};

// Counted on the front, logged every 10 s with EDEN_NX2_GPU_PROFILE or the verify mode.
struct NoDrainStats {
    u64 passed{};    ///< Acquires and polls met without a drain
    u64 by_queued{}; ///< Of passed: by a release the back had not run yet
    u64 drained{};   ///< Acquires and polls CheckWithoutDrain sent to the drain
    // Of drained, why (CheckWithoutDrain): equal or mask; the settings, the split or its front
    // macros; a release of an engine on the back queued; an unmapped or GPU-written word; a
    // queued release to the word unknown or not meeting it; an acquire not met yet.
    u64 drain_operation{};
    u64 drain_settings{};
    u64 drain_unknown{};
    u64 drain_word{};
    u64 drain_queued{};
    u64 drain_not_met{};
    u64 drain_compute{}; ///< Equal, a compute launch sent after the queued release
    u64 suspended{};     ///< Equal, suspended without a drain (EDEN_NX2_ACQUIRE_SUSPEND)
    u64 polls{};     ///< Polls that kept waiting without a drain
    u64 valve{};     ///< Polls that kept waiting and drained (once per 1 ms)
    u64 mismatches{}; ///< Verify: passed, yet the word after a drain doesn't meet it
    u64 late{};       ///< Verify: a poll kept waiting, yet the word after a drain meets it
    std::chrono::steady_clock::time_point next{};
};
thread_local NoDrainStats t_no_drain;

namespace SyncDiag = VideoCommon::Nx2SyncDiag;
/// EDEN_NX2_SYNC_DIAG: why CheckWithoutDrain last sent an acquire to the drain.
thread_local SyncDiag::DrainWhy t_drain_why{SyncDiag::DrainWhy::NotMet};

/// EDEN_NX2_SYNC_DIAG: an acquire's drain, taken before it (BeginAcquireDrain) and noted after
/// the word was read (EndAcquireDrain).
struct AcquireDrain {
    GPUVAddr address;
    SyncDiag::DrainWhy why;
    bool met_before;
    u64 total;   ///< Words queued for the back
    u64 release; ///< Of those, up to the release queued to the word (0: none)
    s64 start;
};

AcquireDrain BeginAcquireDrain(DmaPusher& dma_pusher, const Puller::PendingAcquire& acquire,
                               SyncDiag::DrainWhy why) {
    auto& split = VideoCommon::GpuSplit::Get();
    const u64 consumed = split.DiagConsumed();
    u64 release = 0;
    if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address)) {
        if (const u64 position = split.DiagSemaphoreWritePosition(*device); position > consumed) {
            release = position - consumed;
        }
    }
    return AcquireDrain{
        .address = acquire.address,
        .why = why,
        .met_before = acquire.Matches(dma_pusher.memory_manager.Read<u32>(acquire.address)),
        .total = split.DiagWritePosition() - consumed,
        .release = release,
        .start = SyncDiag::NowNs(),
    };
}

/// `drain_end`: NowNs when the drain returned.
void EndAcquireDrain(const AcquireDrain& drain, s64 drain_end, bool met_after) {
    SyncDiag::GetFront().NoteDrain(drain.address, drain.why, drain.met_before, drain.total,
                                   drain.release, static_cast<u64>(drain_end - drain.start),
                                   met_after);
}

u64 QueuedWords() {
    auto& split = VideoCommon::GpuSplit::Get();
    return split.DiagWritePosition() - split.DiagConsumed();
}

void CountNoDrain(u64 NoDrainStats::*counter) {
    if (NoDrain() != NoDrainMode::Verify && !VideoCommon::Nx2Profile::Enabled()) {
        return;
    }
    auto& stats = t_no_drain;
    ++(stats.*counter);
    const auto now = std::chrono::steady_clock::now();
    if (stats.next == std::chrono::steady_clock::time_point{}) {
        stats.next = now + std::chrono::seconds{10};
    }
    if (now < stats.next) {
        return;
    }
    LOG_INFO(HW_GPU,
             "Acquires without a drain in 10 s: {} passed ({} by a queued release), {} drained "
             "({} equal or mask, {} settings, {} back engine release queued, {} unmapped or "
             "GPU-written word, {} queued release unknown or short, {} not met, {} equal with a "
             "compute launch after the release), {} suspended without a drain, {} polls kept "
             "waiting, {} polls drained by the 1 ms valve; verify: {} passed but not met after a "
             "drain, {} kept waiting but met after it",
             stats.passed, stats.by_queued, stats.drained, stats.drain_operation,
             stats.drain_settings, stats.drain_unknown, stats.drain_word, stats.drain_queued,
             stats.drain_not_met, stats.drain_compute, stats.suspended, stats.polls, stats.valve,
             stats.mismatches,
             stats.late);
    stats = NoDrainStats{};
    stats.next = now + std::chrono::seconds{10};
}

/// EDEN_NX2_GPU_PROFILE: an acquire CheckWithoutDrain left not met, which then drained.
/// `met_back`: the word met once the back had run the queued methods. `met_done`: the acquire
/// went on, including when only the fence callbacks in ReleaseFences wrote it. `kind` is the
/// release that wrote this semaphore during that window. The top channel and semaphore pairs
/// are logged every 10 s.
void NoteNotMetAcquire(s32 channel, GPUVAddr address, bool met_back, bool met_done,
                       VideoCommon::Nx2AcquireWho::Kind kind) {
    using Kind = VideoCommon::Nx2AcquireWho::Kind;
    struct Key {
        s32 channel;
        GPUVAddr address;
        bool operator==(const Key& other) const {
            return channel == other.channel && address == other.address;
        }
    };
    struct Hash {
        size_t operator()(const Key& key) const noexcept {
            return static_cast<size_t>(static_cast<u64>(static_cast<u32>(key.channel)) ^
                                       (key.address * 0x9e3779b97f4a7c15ULL));
        }
    };
    struct Agg {
        u64 count{};
        u64 back{};
        u64 fence{};
        u64 waiting{};
        std::array<u64, static_cast<size_t>(Kind::Count)> kinds{};
    };
    thread_local std::unordered_map<Key, Agg, Hash> pairs;
    thread_local std::chrono::steady_clock::time_point next{};
    thread_local u64 dropped = 0;
    const Key key{channel, address};
    if (pairs.size() < 64 || pairs.contains(key)) {
        Agg& agg = pairs[key];
        ++agg.count;
        if (met_back) {
            ++agg.back;
        } else if (met_done) {
            ++agg.fence;
        } else {
            ++agg.waiting;
        }
        const size_t index = static_cast<size_t>(kind);
        if (index < agg.kinds.size()) {
            ++agg.kinds[index];
        }
    } else {
        ++dropped;
    }
    const auto now = std::chrono::steady_clock::now();
    if (next == std::chrono::steady_clock::time_point{}) {
        next = now + std::chrono::seconds{10};
    }
    if (now < next) {
        return;
    }
    std::vector<std::pair<Key, Agg>> top(pairs.begin(), pairs.end());
    std::ranges::sort(top, [](const auto& a, const auto& b) {
        return a.second.count > b.second.count;
    });
    u64 count = 0;
    u64 back = 0;
    u64 fence = 0;
    u64 waiting = 0;
    std::string line;
    for (size_t i = 0; i < top.size(); ++i) {
        count += top[i].second.count;
        back += top[i].second.back;
        fence += top[i].second.fence;
        waiting += top[i].second.waiting;
        if (i >= 6) {
            continue;
        }
        size_t most = 0;
        for (size_t k = 1; k < top[i].second.kinds.size(); ++k) {
            if (top[i].second.kinds[k] > top[i].second.kinds[most]) {
                most = k;
            }
        }
        line += fmt::format(
            "{}ch {} {:#x}: {} (back {}, fence {}, waiting {}, {})", i == 0 ? "" : "; ",
            top[i].first.channel, top[i].first.address, top[i].second.count, top[i].second.back,
            top[i].second.fence, top[i].second.waiting,
            VideoCommon::Nx2AcquireWho::KindNames[most]);
    }
    LOG_INFO(HW_GPU,
             "Not-met acquires in 10 s: {} classified ({} met when the back finished, {} met by "
             "a fence after it, {} still waiting), {} past the 64 pairs kept; top "
             "channel/semaphore: {}",
             count, back, fence, waiting, dropped, line.empty() ? "none" : line);
    pairs.clear();
    dropped = 0;
    next = now + std::chrono::seconds{10};
}

// Checks a greater-or-equal acquire (or an equal one, NoDrainEqual) without draining the split. The words Switch 2 syncs on only
// advance (NVN2 releases QMD completions as maxima), so a value that meets one now still does
// once the back ran the queued work. Only the last release the front sent to the word decides
// instead, while the back may not have run it (GpuSplit::NoteSemaphoreWrite: the puller's, the
// 3D and compute report semaphores, the copy engine's). Port of Lichii's #949.
AcquireCheck CheckWithoutDrain(DmaPusher& dma_pusher, const Puller::PendingAcquire& acquire,
                               bool count = true) {
    const auto note = [count](u64 NoDrainStats::*counter, SyncDiag::DrainWhy why) {
        t_drain_why = why;
        if (count) {
            CountNoDrain(counter);
        }
    };
    auto& split = VideoCommon::GpuSplit::Get();
    if (NoDrain() == NoDrainMode::Off) {
        return AcquireCheck::Drain;
    }
    const bool equal = acquire.operation == Peek::OpEqual && NoDrainEqual();
    if (acquire.operation != Peek::OpGequal && !equal) {
        note(&NoDrainStats::drain_operation, SyncDiag::DrainWhy::Operation);
        return AcquireCheck::Drain;
    }
    if (!split.Active() || !split.FrontMacros() || !ReleasesLandAtOnce()) {
        note(&NoDrainStats::drain_settings, SyncDiag::DrainWhy::Settings);
        return AcquireCheck::Drain;
    }
    if (split.UnknownSemaphoreWriteQueued()) {
        note(&NoDrainStats::drain_unknown, SyncDiag::DrainWhy::Unknown);
        return AcquireCheck::Drain;
    }
    // A word the buffer cache may hold newer than memory is read through the back.
    const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address);
    if (!device || Tegra::Nx2IsGpuWritten(*device)) {
        note(&NoDrainStats::drain_word, SyncDiag::DrainWhy::Word);
        return AcquireCheck::Drain;
    }
    if (const auto queued = split.QueuedSemaphoreWriteAt(*device)) {
        // A QMD the front can't read may release the word after it (NVN2's maxima).
        if (equal && queued->launch_after) {
            note(&NoDrainStats::drain_compute, SyncDiag::DrainWhy::Compute);
            return AcquireCheck::Drain;
        }
        if ((queued->known || (!equal && queued->at_least)) && acquire.Matches(queued->payload)) {
            return AcquireCheck::MetByQueued;
        }
        if (queued->known && !equal && !queued->launch_after &&
            !acquire.Matches(dma_pusher.memory_manager.Read<u32>(acquire.address))) {
            return AcquireCheck::NotMet;
        }
        note(&NoDrainStats::drain_queued, SyncDiag::DrainWhy::Queued);
        return AcquireCheck::Drain;
    }
    // Without a queued release (and no unknown write or GPU-written page above), memory already
    // holds every release sent to the back. With EDEN_NX2_FRONT_QMD=0, a pending compute launch
    // only sets compute_launch_position (no word entry), so still drain for equal acquires.
    if (equal && split.ComputeLaunchQueued()) {
        note(&NoDrainStats::drain_compute, SyncDiag::DrainWhy::Compute);
        return AcquireCheck::Drain;
    }
    const u32 current = dma_pusher.memory_manager.Read<u32>(acquire.address);
    if (acquire.Matches(current)) {
        return AcquireCheck::Met;
    }
    if (equal) {
        note(&NoDrainStats::drain_operation, SyncDiag::DrainWhy::Operation);
        return AcquireCheck::Drain;
    }
    return AcquireCheck::NotMet;
}

// Verify mode: drains anyway and counts where the word after it disagrees with `decided`. A
// release met while queued may still be behind a fence then, so only Met and NotMet compare.
void VerifyWithoutDrain(DmaPusher& dma_pusher, const Puller::PendingAcquire& acquire,
                        AcquireCheck decided) {
    if (NoDrain() != NoDrainMode::Verify || decided == AcquireCheck::MetByQueued) {
        return;
    }
    DrainBack(VideoCommon::Nx2Profile::DrainSite::PullerAcquire);
    const u32 word = ReadSemaphoreWord(dma_pusher, acquire.address);
    if (acquire.Matches(word)) {
        if (decided == AcquireCheck::NotMet) {
            CountNoDrain(&NoDrainStats::late);
        }
        return;
    }
    if (decided != AcquireCheck::Met) {
        return;
    }
    CountNoDrain(&NoDrainStats::mismatches);
    if (static u32 logged{}; logged++ < 16) {
        LOG_WARNING(HW_GPU,
                    "Acquire verify: channel {} passed semaphore {:#x} (>= {:#x}) without a "
                    "drain, the word is {:#x} after it",
                    dma_pusher.channel_state.bind_id, acquire.address, acquire.value, word);
    }
}

} // Anonymous namespace

Puller::~Puller() {
    Nx2SemaphoreWaiters::Get().Remove(this);
}

bool Puller::PendingAcquire::Matches(u32 current) const {
    switch (static_cast<GpuSemaphoreOperation>(operation)) {
    case GpuSemaphoreOperation::AcquireEqual:
        return current == value;
    case GpuSemaphoreOperation::AcquireGequal:
        return current >= value;
    case GpuSemaphoreOperation::AcquireMask:
        return (current & value) != 0;
    default:
        return true;
    }
}

namespace {

// EDEN_NX2_GPU_PROFILE: how acquires that had to wait were met at last, and how long the channel
// waited, logged every 10 s. A latch is a GPU-side write (Nx2LatchSource names which); a word met
// in memory without one was stored by the guest CPU or written around the latches.
enum class ResumeHow : u8 {
    Queued,       ///< A release sent to the word, not run yet (no drain)
    Memory,       ///< The word in memory (no drain)
    Latched,      ///< A latch (no drain)
    PeekLatched,  ///< A latch, at the peek before the drain
    PeekSkip,     ///< The peek let it go on
    DrainLatched, ///< A latch, after a drain
    DrainMemory,  ///< The word in memory, after a drain
    HostPending,  ///< A release only the host GPU has still to write
    Count,
};
static_assert(static_cast<size_t>(ResumeHow::Count) ==
              static_cast<size_t>(VideoCommon::Nx2SyncDiag::Met::Count));
constexpr std::array<const char*, static_cast<size_t>(ResumeHow::Count)> resume_how_names{
    "queued release", "memory",          "latch",           "latch at peek",
    "peek",           "latch after drain", "memory after drain", "host GPU release"};
constexpr std::array<const char*, static_cast<size_t>(Nx2LatchSource::Count)> latch_source_names{
    "other", "QMD add", "QMD max", "query fence", "query"};

struct ResumeStats {
    static constexpr size_t Buckets = 5; ///< Waits under 0.1/0.5/2/8 ms and over
    std::array<u64, static_cast<size_t>(ResumeHow::Count)> count{};
    std::array<u64, static_cast<size_t>(ResumeHow::Count)> wait_us{};
    std::array<std::array<u64, Buckets>, static_cast<size_t>(ResumeHow::Count)> buckets{};
    std::array<u64, static_cast<size_t>(Nx2LatchSource::Count)> sources{};
    std::array<u64, 3> operations{}; ///< Equal, greater or equal, mask
    std::chrono::steady_clock::time_point next{};
};
thread_local ResumeStats t_resume;

void NoteResume(ResumeHow how, const Puller::PendingAcquire& acquire, const void* owner) {
    if (!VideoCommon::Nx2Profile::Enabled()) {
        return;
    }
    auto& stats = t_resume;
    const auto now = std::chrono::steady_clock::now();
    const u64 us = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - acquire.since).count());
    const size_t index = static_cast<size_t>(how);
    ++stats.count[index];
    stats.wait_us[index] += us;
    ++stats.buckets[index][us < 100 ? 0 : us < 500 ? 1 : us < 2000 ? 2 : us < 8000 ? 3 : 4];
    if (how == ResumeHow::Latched || how == ResumeHow::PeekLatched ||
        how == ResumeHow::DrainLatched) {
        ++stats.sources[static_cast<size_t>(Nx2SemaphoreWaiters::Get().LatchSource(owner))];
    }
    const u32 op = acquire.operation;
    ++stats.operations[op == Nx2SemaphoreWaiters::AcquireEqual    ? 0
                       : op == Nx2SemaphoreWaiters::AcquireGequal ? 1
                                                                  : 2];
    if (stats.next == std::chrono::steady_clock::time_point{}) {
        stats.next = now + std::chrono::seconds{10};
    }
    if (now < stats.next) {
        return;
    }
    std::string line;
    for (size_t i = 0; i < stats.count.size(); ++i) {
        if (stats.count[i] == 0) {
            continue;
        }
        const auto& b = stats.buckets[i];
        line += fmt::format("{}{} {} ({:.1f} ms; {}/{}/{}/{}/{})", line.empty() ? "" : ", ",
                            resume_how_names[i], stats.count[i],
                            static_cast<double>(stats.wait_us[i]) / 1000.0, b[0], b[1], b[2], b[3],
                            b[4]);
    }
    std::string sources;
    for (size_t i = 0; i < stats.sources.size(); ++i) {
        sources +=
            fmt::format("{}{} {}", i == 0 ? "" : ", ", latch_source_names[i], stats.sources[i]);
    }
    LOG_INFO(HW_GPU,
             "Acquires that waited, in 10 s, by what met them (count, total wait; waits under "
             "0.1/0.5/2/8 ms and over): {} | latches by source: {} | equal {}, greater or equal "
             "{}, mask {}",
             line.empty() ? "none" : line, sources, stats.operations[0], stats.operations[1],
             stats.operations[2]);
    const auto next = now + std::chrono::seconds{10};
    stats = ResumeStats{};
    stats.next = next;
}

// EDEN_NX2_ACQUIRE_SUSPEND: registers the waiter, then reads the word. False (waiter removed) when
// memory meets it: a value from before the work still queued may be met by that work no longer,
// so the drain decides as before.
// Only where a release lands at once and latches the waiter when the back runs it: not with the
// releases in fences, a release the front can't see queued, or a word the caches may hold newer.
bool SuspendUndrainedFor(const void* owner, DmaPusher& dma_pusher, Puller::PendingAcquire& acquire) {
    auto& split = VideoCommon::GpuSplit::Get();
    if (NoDrain() == NoDrainMode::Off || !split.Active() || !split.FrontMacros() ||
        !ReleasesLandAtOnce() || split.UnknownSemaphoreWriteQueued()) {
        return false;
    }
    const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address);
    if (!device || Tegra::Nx2IsGpuWritten(*device)) {
        return false;
    }
    u32* word = reinterpret_cast<u32*>(dma_pusher.memory_manager.GetPointer(acquire.address));
    if (reinterpret_cast<uintptr_t>(word) % alignof(u32) != 0) {
        word = nullptr;
    }
    auto& waiters = Nx2SemaphoreWaiters::Get();
    waiters.Add(owner, *device, acquire.value, acquire.operation, word);
    if (acquire.Matches(dma_pusher.memory_manager.Read<u32>(acquire.address))) {
        waiters.Remove(owner);
        return false;
    }
    acquire.undrained = true;
    acquire.last_drain = std::chrono::steady_clock::now();
    return true;
}

} // Anonymous namespace

bool Puller::CanResumeAcquire(DmaPusher& dma_pusher) {
    if (!pending_acquire) {
        return true;
    }
    const auto resumed = [&](ResumeHow how) {
        // A latch means the back ran the release, maybe before the draws sent ahead of it: with
        // DMA_READ_PEEK=1 the channel's MME DMA reads would not wait for those (flickering rocks
        // in Bananza).
        if ((how == ResumeHow::Latched || how == ResumeHow::PeekLatched) &&
            VideoCommon::Nx2FrontDiag::ReadPeekMode() != 0) {
            DrainBack(VideoCommon::Nx2Profile::DrainSite::PullerResume);
        }
        NoteResume(how, *pending_acquire, this);
        if (SyncDiag::On()) {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - pending_acquire->since);
            SyncDiag::GetFront().NoteWaitEnd(this, pending_acquire->address,
                                             static_cast<SyncDiag::Met>(how),
                                             static_cast<u64>(us.count()), QueuedWords());
        }
        return true;
    };
    const auto rescued = [&](u32 now) {
        if (static std::atomic<u32> count{};
            !pending_acquire->Matches(now) && count.fetch_add(1) < 64) {
            LOG_INFO(HW_GPU, "Channel {} met semaphore {:#x} value {:#x} at its release (now {:#x})",
                     dma_pusher.channel_state.bind_id, pending_acquire->address,
                     pending_acquire->value, now);
        }
    };
    bool valve_passed = false;
    // A suspended acquire's polls count once, as kept waiting or drained, below.
    const bool undrained = pending_acquire->undrained;
    switch (const AcquireCheck check = CheckWithoutDrain(dma_pusher, *pending_acquire, !undrained);
            check) {
    case AcquireCheck::MetByQueued:
        CountNoDrain(&NoDrainStats::by_queued);
        [[fallthrough]];
    case AcquireCheck::Met:
        CountNoDrain(&NoDrainStats::passed);
        VerifyWithoutDrain(dma_pusher, *pending_acquire, check);
        return resumed(check == AcquireCheck::MetByQueued ? ResumeHow::Queued : ResumeHow::Memory);
    case AcquireCheck::NotMet: {
        // A release the back runs latches the waiter or reaches memory on its own: until it runs
        // one, nothing sent to the word meets it. Work only a drain finishes still lands: a
        // waiting acquire drains at most once per 1 ms (Lichii, PantACRO4life's valve), and
        // the drain reports waits over 2 s.
        if (Nx2SemaphoreWaiters::Get().Latched(this)) {
            CountNoDrain(&NoDrainStats::passed);
            return resumed(ResumeHow::Latched);
        }
        const auto now = std::chrono::steady_clock::now();
        const auto since_drain = now - pending_acquire->last_drain;
        const bool keep_waiting =
            undrained ? (since_drain < std::chrono::milliseconds{8} &&
                         !(since_drain >= std::chrono::milliseconds{1} &&
                           VideoCommon::GpuSplit::Get().BackCaughtUp()))
                      : (since_drain < std::chrono::milliseconds{1});
        if (keep_waiting) {
            CountNoDrain(&NoDrainStats::polls);
            VerifyWithoutDrain(dma_pusher, *pending_acquire, check);
            return false;
        }
        pending_acquire->last_drain = now;
        CountNoDrain(&NoDrainStats::valve);
        valve_passed = true;
        break;
    }
    case AcquireCheck::Drain:
        if (!undrained) {
            CountNoDrain(&NoDrainStats::drained);
        }
        break;
    }
    std::optional<u32> known_raw;
    if (undrained && !valve_passed) {
        // A release the back runs latches the waiter, registered before the channel suspended.
        // Anything else (a guest CPU store, a write in the caches) is seen after a drain: at once
        // when memory meets the word, else at most once per 1 ms while the back has nothing left
        // to run (the drain waits for nothing then), and once per 8 ms otherwise. A drain while
        // the back runs other channels' work waited for that work, which the latch already
        // covers (Bananza: ~15% of the GPU thread with a drain every 1 ms).
        if (Nx2SemaphoreWaiters::Get().Latched(this)) {
            return resumed(ResumeHow::Latched);
        }
        const auto now = std::chrono::steady_clock::now();
        const auto since_drain = now - pending_acquire->last_drain;
        const u32 current = dma_pusher.memory_manager.Read<u32>(pending_acquire->address);
        const bool word_met = pending_acquire->Matches(current);
        const bool back_idle = since_drain >= std::chrono::milliseconds{1} &&
                               VideoCommon::GpuSplit::Get().BackCaughtUp();
        if (!word_met && !back_idle && since_drain < std::chrono::milliseconds{8}) {
            CountNoDrain(&NoDrainStats::polls);
            return false;
        }
        CountNoDrain(&NoDrainStats::drained);
        pending_acquire->last_drain = now;
        known_raw = current;
    }
    const PeekRead peek = PeekBefore(dma_pusher, pending_acquire->address,
                                     pending_acquire->operation, pending_acquire->value,
                                     PeekSite::Resume, known_raw);
    if (peek.tracked && PeekMode() == Peek::Mode::Skip) {
        // A release that met the value latched the channel, which no drain undoes; or memory
        // meets it where Decide allows.
        if (Nx2SemaphoreWaiters::Get().Latched(this)) {
            CountPeek(&PeekStats::resumes_latched);
            rescued(peek.raw);
            return resumed(ResumeHow::PeekLatched);
        }
        if (peek.verdict == Peek::Verdict::Skip) {
            CountPeek(&PeekStats::resumes_skipped);
            PeekSkipped();
            return resumed(ResumeHow::PeekSkip);
        }
    }
    // The release may still be queued for the split GPU thread's back half (and the caches
    // ReadSemaphoreWord asks are its state).
    std::optional<AcquireDrain> sync_drain;
    if (SyncDiag::On()) {
        sync_drain = BeginAcquireDrain(dma_pusher, *pending_acquire,
                                       valve_passed ? SyncDiag::DrainWhy::NotMet
                                       : undrained  ? SyncDiag::DrainWhy::Poll
                                                    : t_drain_why);
    }
    DrainBack(VideoCommon::Nx2Profile::DrainSite::PullerResume);
    const s64 drain_end = sync_drain ? SyncDiag::NowNs() : 0;
    const u32 current = ReadSemaphoreWord(dma_pusher, pending_acquire->address);
    PeekAfter(dma_pusher, peek, pending_acquire->address, pending_acquire->operation,
              pending_acquire->value, current);
    if (sync_drain) {
        EndAcquireDrain(*sync_drain, drain_end,
                        pending_acquire->Matches(current) ||
                            Nx2SemaphoreWaiters::Get().Latched(this));
    }
    if (Nx2SemaphoreWaiters::Get().Latched(this)) {
        rescued(current);
        return resumed(ResumeHow::DrainLatched);
    }
    if (pending_acquire->Matches(current)) {
        return resumed(ResumeHow::DrainMemory);
    }
    // A release the GPU already processed may only wait for the host GPU to write it (accurate
    // GPU mode): work after this acquire runs after the work before that release on the host.
    if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(pending_acquire->address)) {
        if (const auto pending = dma_pusher.rasterizer->PendingSemaphoreRelease(*device);
            pending && pending_acquire->Matches(*pending)) {
            return resumed(ResumeHow::HostPending);
        }
    }
    if (!pending_acquire->reported &&
        std::chrono::steady_clock::now() - pending_acquire->since > std::chrono::seconds{2}) {
        pending_acquire->reported = true;
        const auto device = dma_pusher.memory_manager.GpuToCpuAddress(pending_acquire->address);
        LOG_WARNING(HW_GPU, "Channel {} waits on semaphore {:#x} (op {}, {:#x}, now {:#x}) for 2 s; "
                    "device {:#x}, buffer cache holds GPU data: {}, words {:08x} {:08x} {:08x} {:08x}",
                    dma_pusher.channel_state.bind_id, pending_acquire->address,
                    pending_acquire->operation, pending_acquire->value, current, device.value_or(0),
                    device && dma_pusher.rasterizer->MustFlushRegion(*device, 16, VideoCommon::CacheType::All),
                    dma_pusher.memory_manager.Read<u32>(pending_acquire->address & ~GPUVAddr{0xf}),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 4),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 8),
                    dma_pusher.memory_manager.Read<u32>((pending_acquire->address & ~GPUVAddr{0xf}) + 12));
    }
    return false;
}

bool Puller::ResumeAcquire(DmaPusher& dma_pusher) {
    if (!pending_acquire) {
        return true;
    }
    if (!CanResumeAcquire(dma_pusher)) {
        return false;
    }
    if (PeekTracking()) {
        if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(pending_acquire->address)) {
            PeekTracker().Met(*device, dma_pusher.channel_state.bind_id, pending_acquire->value);
        }
    }
    pending_acquire.reset();
    Nx2SemaphoreWaiters::Get().Remove(this);
    Common::Nx2SyncSerial::Bump();
    return true;
}

void Puller::ProcessBindMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    LOG_DEBUG(HW_GPU, "Binding subchannel {} to engine {:#x}", method_call.subchannel, method_call.argument);
    u32 engine = method_call.argument;
    if ((engine & ~Gf100BindClassMask) != 0 && (engine & ~Gf100BindValidMask) == 0) {
        engine &= Gf100BindClassMask;
    }
    // Switch 2 binds Ampere classes; run them on the Maxwell engines (same method layout for
    // most state). Class 0 unbinds the subchannel.
    switch (engine & 0xFFFF) {
    case 0xC797: // AMPERE_B
        engine = static_cast<u32>(EngineID::MAXWELL_B);
        break;
    case 0xC7C0: // AMPERE_COMPUTE_B
        engine = static_cast<u32>(EngineID::KEPLER_COMPUTE_B);
        break;
    case 0xC7B5: // AMPERE_DMA_COPY_B
        engine = static_cast<u32>(EngineID::MAXWELL_DMA_COPY_A);
        break;
    case 0x0:
        if (g_nx2_ampere) {
            LOG_DEBUG(HW_GPU, "Switch 2 unbinds subchannel {}", method_call.subchannel);
            return;
        }
        break;
    default:
        break;
    }

    const auto engine_id = static_cast<EngineID>(engine);
    bound_engines[method_call.subchannel] = engine_id;
    switch (engine_id) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->fermi_2d, method_call.subchannel, EngineTypes::Fermi2D);
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->maxwell_3d, method_call.subchannel, EngineTypes::Maxwell3D);
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->kepler_compute, method_call.subchannel, EngineTypes::KeplerCompute);
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->maxwell_dma, method_call.subchannel, EngineTypes::MaxwellDMA);
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->kepler_memory, method_call.subchannel, EngineTypes::KeplerMemory);
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.BindSubchannel(&dma_pusher.channel_state.payload->nv01_timer, method_call.subchannel, EngineTypes::Nv01Timer);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine {:04X}", engine_id);
        break;
    }
}

void Puller::ProcessFenceActionMethod(DmaPusher& dma_pusher) {
    switch (regs.fence_action.op) {
    case Puller::FenceOperation::Acquire:
        // UNIMPLEMENTED_MSG("Channel Scheduling pending.");
        // WaitFence(regs.fence_action.syncpoint_id, regs.fence_value);
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->ReleaseFences(); });
        if (VideoCommon::Nx2FrontDiag::Tracking()) [[unlikely]] {
            VideoCommon::Nx2FrontDiag::NoteWork(VideoCommon::Nx2FrontDiag::WorkKind::Fences);
        }
        break;
    case Puller::FenceOperation::Increment: {
        // EDEN_NX2_SYNC_DIAG: when its command list arrived and when the front parsed it.
        const s64 parsed = SyncDiag::On() ? SyncDiag::NowNs() : 0;
        const s64 arrived =
            parsed != 0 ? Common::Nx2SyncDiag::Syncpoints::Get().ListArrived(
                              dma_pusher.channel_state.bind_id)
                        : 0;
        OnBack([rasterizer = dma_pusher.rasterizer, id = static_cast<u32>(regs.fence_action.syncpoint_id.Value()),
                arrived, parsed] {
            if (parsed != 0) {
                Common::Nx2SyncDiag::Syncpoints::Get().SetPending(arrived, parsed);
            }
            rasterizer->SignalSyncPoint(id);
        });
        if (VideoCommon::Nx2FrontDiag::Tracking()) [[unlikely]] {
            VideoCommon::Nx2FrontDiag::NoteWork(VideoCommon::Nx2FrontDiag::WorkKind::Syncpoint);
        }
        break;
    }
    default:
        UNIMPLEMENTED_MSG("Unimplemented operation {}", regs.fence_action.op.Value());
        break;
    }
}

void Puller::ProcessSemaphoreTriggerMethod(DmaPusher& dma_pusher) {
    const auto semaphoreOperationMask = 0xF;
    const auto op = GpuSemaphoreOperation(regs.semaphore_trigger & semaphoreOperationMask);
    // EDEN_NX2_SEM_WATCH=<gpu address>: log every release/acquire on the 16 bytes there.
    static const GPUVAddr watch = [] {
        const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
        return value ? GPUVAddr{std::strtoull(value, nullptr, 16)} : GPUVAddr{};
    }();
    if (watch != 0 && (regs.semaphore_address.SemaphoreAddress() & ~GPUVAddr{0xf}) == watch) {
        LOG_INFO(HW_GPU, "Semaphore watch: channel {} as {} device {:#x} op {} {:#x} value {:#x} (now {:#x})",
                 dma_pusher.channel_state.bind_id, dma_pusher.memory_manager.GetID(),
                 dma_pusher.memory_manager.GpuToCpuAddress(regs.semaphore_address.SemaphoreAddress()).value_or(0),
                 static_cast<u32>(op),
                 regs.semaphore_address.SemaphoreAddress(), regs.semaphore_sequence,
                 dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress()));
    }
    if (op == GpuSemaphoreOperation::WriteLong) {
        const GPUVAddr sequence_address{regs.semaphore_address.SemaphoreAddress()};
        const u32 payload = regs.semaphore_sequence;
        // RELEASE_SIZE (bit 24) set means a 4-byte release without the timestamp; writing 16
        // bytes there clobbers the words next to it (Switch 2 packs semaphores tightly).
        const auto properties = g_nx2_ampere && (regs.semaphore_trigger & (1U << 24)) != 0
                                    ? VideoCommon::QueryPropertiesFlags::IsAFence
                                    : VideoCommon::QueryPropertiesFlags::HasTimeout;
        OnBack([rasterizer = dma_pusher.rasterizer, sequence_address, properties, payload] {
            VideoCommon::Nx2ModeDiag::SourceScope diag_source{
                VideoCommon::Nx2ModeDiag::Source::PullerLong};
            rasterizer->Query(sequence_address, VideoCommon::QueryType::Payload, properties, payload, 0);
        });
        NoteRelease(dma_pusher, sequence_address, payload,
                    properties == VideoCommon::QueryPropertiesFlags::HasTimeout);
    } else if (g_nx2_ampere) {
        // Switch 2 waits on semaphores the CPU (or another channel) releases, e.g. once it has
        // written the commands this channel runs next: suspend the channel until the value is
        // met instead of reading ahead (approach from changes.patch).
        PendingAcquire acquire{
            .address = regs.semaphore_address.SemaphoreAddress(),
            .value = regs.semaphore_sequence,
            .operation = static_cast<u32>(op),
            .since = std::chrono::steady_clock::now(),
            .last_drain = std::chrono::steady_clock::now(),
            .reported = false,
        };
        if (op != GpuSemaphoreOperation::AcquireEqual && op != GpuSemaphoreOperation::AcquireGequal &&
            op != GpuSemaphoreOperation::AcquireMask) {
            LOG_ERROR(HW_GPU, "Invalid semaphore operation {}", static_cast<u32>(op));
            return;
        }
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::AcquireChecks, 1);
        const PeekRead peek =
            PeekBefore(dma_pusher, acquire.address, acquire.operation, acquire.value,
                       PeekSite::Acquire);
        const bool sync_diag = SyncDiag::On();
        if (peek.verdict == Peek::Verdict::Skip && PeekMode() == Peek::Mode::Skip) {
            CountPeek(&PeekStats::skipped);
            PeekMet(dma_pusher, peek, acquire.value);
            PeekSkipped();
            if (sync_diag) {
                SyncDiag::GetFront().NoteAcquire(true);
            }
            return;
        }
        const AcquireCheck check = CheckWithoutDrain(dma_pusher, acquire);
        if (check == AcquireCheck::Met || check == AcquireCheck::MetByQueued) {
            if (check == AcquireCheck::MetByQueued) {
                CountNoDrain(&NoDrainStats::by_queued);
            }
            CountNoDrain(&NoDrainStats::passed);
            PeekMet(dma_pusher, peek, acquire.value);
            VerifyWithoutDrain(dma_pusher, acquire, check);
            if (sync_diag) {
                SyncDiag::GetFront().NoteAcquire(true);
            }
            return;
        } else if (check == AcquireCheck::NotMet) {
            CountNoDrain(&NoDrainStats::drain_not_met);
        }
        const bool not_met = check == AcquireCheck::NotMet;
        if (sync_diag) {
            SyncDiag::GetFront().NoteAcquire(false);
        }
        if (SuspendFirst() &&
            (op == GpuSemaphoreOperation::AcquireEqual ||
             (SuspendGequal() && op == GpuSemaphoreOperation::AcquireGequal && not_met)) &&
            SuspendUndrainedFor(this, dma_pusher, acquire)) {
            CountNoDrain(&NoDrainStats::suspended);
            pending_acquire = acquire;
            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::AcquireWaits, 1);
            if (sync_diag) {
                SyncDiag::GetFront().NoteWaitStart(this, QueuedWords());
            }
            return;
        }
        CountNoDrain(&NoDrainStats::drained);
        const UnmetClass unmet = ClassifyUnmet(peek, acquire.operation, acquire.value);
        std::optional<AcquireDrain> sync_drain;
        if (sync_diag) {
            sync_drain = BeginAcquireDrain(dma_pusher, acquire,
                                           check == AcquireCheck::NotMet
                                               ? SyncDiag::DrainWhy::NotMet
                                               : t_drain_why);
        }
        const bool note_who = not_met && VideoCommon::Nx2Profile::Enabled();
        if (note_who) {
            VideoCommon::Nx2AcquireWho::Arm(acquire.address);
        }
        DrainBack(VideoCommon::Nx2Profile::DrainSite::PullerAcquire);
        const s64 drain_end = sync_drain ? SyncDiag::NowNs() : 0;
        const u32 current = ReadSemaphoreWord(dma_pusher, acquire.address);
        const bool met_back = acquire.Matches(current);
        PeekAfter(dma_pusher, peek, acquire.address, acquire.operation, acquire.value, current);
        CountUnmet(unmet, met_back);
        if (sync_drain) {
            EndAcquireDrain(*sync_drain, drain_end, met_back);
        }
        if (met_back) {
            if (note_who) {
                VideoCommon::Nx2AcquireWho::Disarm();
                NoteNotMetAcquire(dma_pusher.channel_state.bind_id, acquire.address, true, true,
                                  VideoCommon::Nx2AcquireWho::Take());
            }
            PeekMet(dma_pusher, peek, acquire.value);
            return;
        }
        // Registered before the fences run, so a release among them that meets the value counts
        // even if a later one overwrites it.
        // The word in memory is watched for the guest CPU's stores (Nx2SemaphoreWaiters::WordStored).
        auto& waiters = Nx2SemaphoreWaiters::Get();
        if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(acquire.address)) {
            u32* word = reinterpret_cast<u32*>(dma_pusher.memory_manager.GetPointer(acquire.address));
            if (reinterpret_cast<uintptr_t>(word) % alignof(u32) != 0) {
                word = nullptr;
            }
            waiters.Add(this, *device, acquire.value, acquire.operation, word);
        }
        dma_pusher.rasterizer->ReleaseFences();
        const bool waiting = !waiters.Latched(this) &&
                             !acquire.Matches(ReadSemaphoreWord(dma_pusher, acquire.address));
        if (note_who) {
            VideoCommon::Nx2AcquireWho::Disarm();
            NoteNotMetAcquire(dma_pusher.channel_state.bind_id, acquire.address, false, !waiting,
                              VideoCommon::Nx2AcquireWho::Take());
        }
        if (waiting) {
            pending_acquire = acquire;
            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::AcquireWaits, 1);
            if (sync_diag) {
                SyncDiag::GetFront().NoteWaitStart(this, QueuedWords());
            }
        } else {
            waiters.Remove(this);
            PeekMet(dma_pusher, peek, acquire.value);
        }
    } else {
        DrainBack(VideoCommon::Nx2Profile::DrainSite::PullerAcquire);
        do {
            u32 word = dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress());
            regs.acquire_source = true;
            regs.acquire_value = regs.semaphore_sequence;
            // A release the GPU already processed may only wait for the host GPU to write it
            // (accurate GPU mode). Work after this acquire runs after the work before that
            // release on the host anyway: no need to wait for the host GPU.
            if (const auto device = dma_pusher.memory_manager.GpuToCpuAddress(
                    regs.semaphore_address.SemaphoreAddress())) {
                if (const auto pending = dma_pusher.rasterizer->PendingSemaphoreRelease(*device)) {
                    const bool satisfies =
                        op == GpuSemaphoreOperation::AcquireEqual
                            ? *pending == regs.semaphore_sequence
                        : op == GpuSemaphoreOperation::AcquireGequal
                            ? *pending >= regs.semaphore_sequence
                            : false;
                    if (satisfies) {
                        word = *pending;
                    }
                }
            }
            if (op == GpuSemaphoreOperation::AcquireEqual) {
                regs.acquire_active = true;
                regs.acquire_mode = false;
                if (word != regs.acquire_value) {
                    dma_pusher.rasterizer->ReleaseFences();
                    continue;
                }
            } else if (op == GpuSemaphoreOperation::AcquireGequal) {
                regs.acquire_active = true;
                regs.acquire_mode = true;
                if (word < regs.acquire_value) {
                    dma_pusher.rasterizer->ReleaseFences();
                    continue;
                }
            } else if (op == GpuSemaphoreOperation::AcquireMask) {
                if (word && regs.semaphore_sequence == 0) {
                    dma_pusher.rasterizer->ReleaseFences();
                    continue;
                }
            } else {
                LOG_ERROR(HW_GPU, "Invalid semaphore operation");
            }
        } while (false);
    }
}

void Puller::ProcessSemaphoreRelease(DmaPusher& dma_pusher) {
    const GPUVAddr sequence_address{regs.semaphore_address.SemaphoreAddress()};
    const u32 payload = regs.semaphore_release;
    OnBack([rasterizer = dma_pusher.rasterizer, sequence_address, payload] {
        VideoCommon::Nx2AcquireWho::Note(sequence_address, VideoCommon::Nx2AcquireWho::Kind::Puller);
        rasterizer->Query(sequence_address, VideoCommon::QueryType::Payload,
                          VideoCommon::QueryPropertiesFlags::IsAFence, payload, 0);
    });
    if (VideoCommon::Nx2FrontDiag::Tracking()) [[unlikely]] {
        VideoCommon::Nx2FrontDiag::NoteWrite(dma_pusher.memory_manager,
                                             VideoCommon::Nx2FrontDiag::WriteKind::Release,
                                             sequence_address, 4);
    }
    NoteSplitRelease(dma_pusher, sequence_address, payload, false);
}

void Puller::ProcessSemaphoreAcquire(DmaPusher& dma_pusher) {
    DrainBack(VideoCommon::Nx2Profile::DrainSite::PullerAcquire);
    u32 word = dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress());
    const auto value = regs.semaphore_acquire;
    while (word != value) {
        regs.acquire_active = true;
        regs.acquire_value = value;
        dma_pusher.rasterizer->ReleaseFences();
        word = dma_pusher.memory_manager.Read<u32>(regs.semaphore_address.SemaphoreAddress());
        // TODO(kemathe73) figure out how to do the acquire_timeout
        regs.acquire_mode = false;
        regs.acquire_source = false;
    }
}

// Ampere SEM_EXECUTE (method 0x1B): operation in bits 2:0 on the semaphore at
// SEM_ADDR_HI:SEM_ADDR_LO (methods 0x18/0x17) with payload SEM_PAYLOAD_LO (0x19).
void Puller::ProcessSemaphoreExecute(DmaPusher& dma_pusher, u32 argument) {
    const GPUVAddr address = (GPUVAddr{regs.reg_array[0x18] & 0x1FFFFFF} << 32) |
                             (regs.reg_array[0x17] & ~3U);
    const u32 payload = regs.reg_array[0x19];
    const u32 operation = argument & 7;
    if (VideoCommon::Nx2ModeDiag::Enabled()) [[unlikely]] {
        VideoCommon::Nx2ModeDiag::SemExecute(argument, address);
    }
    if (operation == 1) { // RELEASE
        OnBack([rasterizer = dma_pusher.rasterizer, address, payload] {
            VideoCommon::Nx2AcquireWho::Note(address, VideoCommon::Nx2AcquireWho::Kind::Puller);
            rasterizer->Query(address, VideoCommon::QueryType::Payload,
                              VideoCommon::QueryPropertiesFlags::IsAFence, payload, 0);
        });
        NoteRelease(dma_pusher, address, payload, false);
        return;
    }
    // Acquires: check once after flushing pending fences; never block the GPU thread on them.
    // The check only logs: with EDEN_NX2_SEMEXEC_DEFER=1 and the split on, the back releases the
    // fences and checks after what was sent before, as after a drain, and the front goes on. Only
    // where the acquire peek would let such an acquire go on (Decide): the release ran, so the
    // work before it ran too (the pages it wrote are marked for the front's command list reads),
    // as the drain had it. Equal as equal, both greater-or-equal kinds as greater or equal (the
    // circular one is met only within 2^31: Wrapped); masks drain. 6 and 7 wait for nothing.
    const u32 peek_operation = operation == 0                     ? Peek::OpEqual
                               : operation == 2 || operation == 3 ? Peek::OpGequal
                                                                  : 0;
    PeekRead peek;
    if (SemExecuteDefer() && VideoCommon::GpuSplit::Get().Active()) {
        if (peek_operation != 0) {
            peek = PeekBefore(dma_pusher, address, peek_operation, payload, PeekSite::SemExecute);
        }
        if (operation >= 6 || peek.verdict == Peek::Verdict::Skip) {
            PeekMet(dma_pusher, peek, payload);
            CountPeek(&PeekStats::sem_execute_deferred);
            OnBack([rasterizer = dma_pusher.rasterizer,
                    memory_manager = &dma_pusher.memory_manager, operation, address, payload] {
                rasterizer->ReleaseFences();
                CheckSemExecute(operation, address, memory_manager->Read<u32>(address), payload);
            });
            if (VideoCommon::Nx2FrontDiag::Tracking()) [[unlikely]] {
                VideoCommon::Nx2FrontDiag::NoteWork(VideoCommon::Nx2FrontDiag::WorkKind::Fences);
            }
            return;
        }
    }
    DrainBack(VideoCommon::Nx2Profile::DrainSite::PullerExecute);
    dma_pusher.rasterizer->ReleaseFences();
    const u32 word = dma_pusher.memory_manager.Read<u32>(address);
    PeekAfter(dma_pusher, peek, address, peek_operation, payload, word);
    if (SemExecuteReady(operation, word, payload)) {
        PeekMet(dma_pusher, peek, payload);
    }
    CheckSemExecute(operation, address, word, payload);
}

/// Calls a GPU puller method.
void Puller::CallPullerMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    static const bool nx2_trace = std::getenv("EDEN_NX2_PULLER_TRACE") != nullptr;
    if (nx2_trace) {
        LOG_INFO(HW_GPU, "nx2 puller sub={} method={:#x} arg={:#x}", method_call.subchannel,
                 method_call.method, method_call.argument);
    }
    regs.reg_array[method_call.method] = method_call.argument;
    const auto method = static_cast<BufferMethods>(method_call.method);
    Common::Nx2SyncSerial::Bump();

    switch (method) {
    case BufferMethods::BindObject: {
        ProcessBindMethod(dma_pusher, method_call);
        break;
    }
    case BufferMethods::Nop:
    case BufferMethods::SemaphoreAddressHigh:
    case BufferMethods::SemaphoreAddressLow:
    case BufferMethods::SemaphoreSequencePayload:
    case BufferMethods::SyncpointPayload:
    case BufferMethods::WrcacheFlush:
        break;
    case BufferMethods::RefCnt:
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->SignalReference(); });
        break;
    case BufferMethods::SyncpointOperation:
        ProcessFenceActionMethod(dma_pusher);
        break;
    case BufferMethods::WaitForIdle:
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->WaitForIdle(); });
        break;
    case BufferMethods::SemaphoreOperation: {
        ProcessSemaphoreTriggerMethod(dma_pusher);
        break;
    }
    case BufferMethods::NonStallInterrupt: {
        LOG_ERROR(HW_GPU, "Special puller engine method NonStallInterrupt not implemented");
        break;
    }
    case BufferMethods::MemOpA: {
        LOG_TRACE(HW_GPU, "Memory Operation A");
        break;
    }
    case BufferMethods::MemOpB: {
        // Implement this better.
        OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->InvalidateGPUCache(); });
        break;
    }
    case BufferMethods::MemOpC: {
        LOG_TRACE(HW_GPU, "Memory Operation C: argument={:#x}", method_call.argument);
        break;
    }
    case BufferMethods::MemOpD: {
        LOG_TRACE(HW_GPU, "Memory Operation D: argument={:#x}", method_call.argument);
        // MEM_OP_D runs the operation MEM_OP_A-C set up; operation 5 (bits 27-31) is MEMBAR
        // (57ffa55a8). EDEN_NX2_MEMBAR: records a real barrier.
        constexpr u32 OperationShift = 27;
        constexpr u32 OperationMask = 0x1f;
        constexpr u32 MembarOperation = 5;
        if (g_nx2_ampere && Nx2MembarEnabled() &&
            ((method_call.argument >> OperationShift) & OperationMask) == MembarOperation) {
            OnBack([rasterizer = dma_pusher.rasterizer] { rasterizer->Nx2Membar(); });
        }
        break;
    }
    case BufferMethods::SemaphoreAcquire: {
        // On Ampere host classes 0x17..0x1A are SEM_ADDR_LO/HI and SEM_PAYLOAD_LO/HI.
        if (!g_nx2_ampere) {
            ProcessSemaphoreAcquire(dma_pusher);
        }
        break;
    }
    case BufferMethods::SemaphoreRelease: {
        if (g_nx2_ampere) {
            ProcessSemaphoreExecute(dma_pusher, method_call.argument);
        } else {
            ProcessSemaphoreRelease(dma_pusher);
        }
        break;
    }
    case BufferMethods::Yield: {
        // TODO(Kmather73): Research and implement this method.
        LOG_ERROR(HW_GPU, "Special puller engine method Yield not implemented");
        break;
    }
    default:
        LOG_ERROR(HW_GPU, "Special puller engine method {:X} not implemented", method);
        if (static bool dumped = false; g_nx2_ampere && !dumped) {
            dumped = true;
            dma_pusher.DumpCurrentEntry("unknown host method");
        }
        break;
    }
    // Again once the method is done: an acquire may have waited for the guest CPU.
    Common::Nx2SyncSerial::Bump();
}

/// Calls a GPU engine method.
static bool Nx2MethodTrace() {
    static const bool trace = std::getenv("EDEN_NX2_METHOD_TRACE") != nullptr;
    return trace;
}

void Puller::CallEngineMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    const EngineID engine = bound_engines[method_call.subchannel];
    if (Nx2MethodTrace()) {
        LOG_INFO(HW_GPU, "nx2 method sub={} engine={:04X} method={:#x} arg={:#x}",
                 method_call.subchannel, static_cast<u32>(engine), method_call.method,
                 method_call.argument);
    }
    switch (engine) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.channel_state.payload->fermi_2d.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.channel_state.payload->maxwell_3d.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.channel_state.payload->kepler_compute.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.channel_state.payload->maxwell_dma.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.channel_state.payload->kepler_memory.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.channel_state.payload->nv01_timer.CallMethod(dma_pusher.system, method_call.method, method_call.argument, method_call.IsLastCall());
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine");
        break;
    }
}

/// Calls a GPU engine multivalue method.
void Puller::CallEngineMultiMethod(DmaPusher& dma_pusher, u32 method, u32 subchannel, const u32* base_start, u32 amount, u32 methods_pending) {
    const EngineID engine = bound_engines[subchannel];
    if (Nx2MethodTrace()) {
        LOG_INFO(HW_GPU, "nx2 multimethod sub={} engine={:04X} method={:#x} amount={} first={:#x}",
                 subchannel, static_cast<u32>(engine), method, amount, base_start[0]);
    }
    switch (engine) {
    case EngineID::FERMI_TWOD_A:
        dma_pusher.channel_state.payload->fermi_2d.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::MAXWELL_B:
        dma_pusher.channel_state.payload->maxwell_3d.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::KEPLER_COMPUTE_B:
        dma_pusher.channel_state.payload->kepler_compute.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::MAXWELL_DMA_COPY_A:
        dma_pusher.channel_state.payload->maxwell_dma.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::KEPLER_INLINE_TO_MEMORY_B:
        dma_pusher.channel_state.payload->kepler_memory.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    case EngineID::NV01_TIMER:
        dma_pusher.channel_state.payload->nv01_timer.CallMultiMethod(dma_pusher.system, method, base_start, amount, methods_pending);
        break;
    default:
        UNIMPLEMENTED_MSG("Unimplemented engine");
        break;
    }
}

/// Calls a GPU method.
void Puller::CallMethod(DmaPusher& dma_pusher, const MethodCall& method_call) {
    LOG_TRACE(HW_GPU, "Processing method {:08X} on subchannel {}", method_call.method, method_call.subchannel);
    ASSERT(method_call.subchannel < bound_engines.size());

    if (ExecuteMethodOnEngine(dma_pusher, method_call.method)) {
        CallEngineMethod(dma_pusher, method_call);
    } else {
        CallPullerMethod(dma_pusher, method_call);
    }
}

/// Calls a GPU multivalue method.
void Puller::CallMultiMethod(DmaPusher& dma_pusher, u32 method, u32 subchannel, const u32* base_start, u32 amount, u32 methods_pending) {
    LOG_TRACE(HW_GPU, "Processing method {:08X} on subchannel {}", method, subchannel);
    ASSERT(subchannel < bound_engines.size());
    if (ExecuteMethodOnEngine(dma_pusher, method)) {
        CallEngineMultiMethod(dma_pusher, method, subchannel, base_start, amount, methods_pending);
    } else {
        for (u32 i = 0; i < amount; i++) {
            CallPullerMethod(dma_pusher, MethodCall{
                method,
                base_start[i],
                subchannel,
                methods_pending - i,
            });
        }
    }
}

/// Determines where the method should be executed.
[[nodiscard]] bool Puller::ExecuteMethodOnEngine(DmaPusher& dma_pusher, u32 method) {
    const auto buffer_method = BufferMethods(method);
    return buffer_method >= BufferMethods::NonPullerMethods;
}

} // namespace Tegra::Engines
