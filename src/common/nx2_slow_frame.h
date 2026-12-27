// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>

#include "common/common_types.h"
#include "common/nx2_frame_timeline.h"

/// EDEN_NX2_SLOW_FRAME_MS=<ms>: one "nx2 slow frame:" line for each present that came more than
/// <ms> after the previous one, with what happened in between (images, uploads, pipelines, waits
/// for the back, read flushes, game file reads, CPU JIT compiles). Unset or 0: no counter is
/// touched; each hook is a load and a branch.
namespace Common::Nx2SlowFrame {

enum class Counter : size_t {
    ImagesCreated,
    ImageCreateNs,
    ImagesDeleted,
    UploadBytes,
    UploadNs,
    CpuUnswizzleBytes,
    Pipelines,
    LowerNs,
    DriverNs,
    Drains,
    DrainNs,
    DrainMaxNs,
    GpfifoComputeTripleNs,
    GpfifoComputeMacroNs,
    GpfifoOtherListNs,
    GpfifoMaxwellNs,
    GpfifoInlineNs,
    ReadFlushes,
    ReadFlushNs,
    ReadFlushMaxNs,
    FsReads,
    FsReadBytes,
    FsReadNs,
    FsThrottleNs,
    FastmemRecompiles,
    UploadStagingNs,   ///< Staging buffers for whole-image uploads
    UploadReadNs,      ///< Guest memory read for them
    UploadUnswizzleNs, ///< CPU unswizzle (and conversion)
    UploadRecordNs,    ///< Recording the CPU or accelerated upload
    LargeReadBytes,    ///< Contiguous accelerated upload reads of at least 1 MiB
    LargeReadNs,       ///< Subset of UploadReadNs, including coherency checks
    UploadZeroScanNs,  ///< EDEN_NX2_ZERO_UPLOAD: the check for all-zero guest memory
    UploadFillNs,      ///< EDEN_NX2_ZERO_UPLOAD: zeros written to the staging buffer
    ZeroUploadBytes,   ///< EDEN_NX2_ZERO_UPLOAD: guest bytes uploaded as zeros
    GpuWaits,          ///< Scheduler waits whose tick was not known complete on entry
    GpuWaitNs,
    GpuWaitMaxNs,
    FenceWaits,
    FenceWaitMaxNs,
    ReadTickNs,  ///< Direct buffer read waits bypass Scheduler::Wait
    WorkerWaits, ///< Vulkan Scheduler::WaitWorker
    WorkerWaitNs,
    WorkerWaitMaxNs,
    Draws,
    Dispatches,
    RenderPasses,
    ClearPassDraws, ///< Passes begun by a clear that the next draw restarted (EDEN_NX2_CLEAR_PASS=1: kept)
    UploadsAhead,  ///< Buffer uploads in the upload command buffer, ahead of the draws
    CopiesInOrder, ///< Buffer uploads and copies among the draws, each with two barriers
    CopyPassEnds,  ///< CopiesInOrder that ended an active render pass
    BackIdleNs,  ///< Split GPU thread: the back waits for the front
    FrontIdleNs, ///< The front waits for the guest's next command list
    FrontHeldNs, ///< The front waits on a suspended channel (acquires, GPU-written lists)
    ReflexNs,    ///< The driver's Reflex sleep, on the back
    LimiterNs,   ///< The FPS limit's sleep, on the back
    BackSleepNs, ///< Of BackIdleNs: blocked in the OS
    BackJoins,   ///< Back stages: the back (AB) waits until GPURender (C) caught up
    BackJoinNs,
    BackJoinMaxNs,
    ProtectClose,   ///< Page protection calls that take write access away (the GPU caches pages)
    ProtectCloseNs,
    ProtectOpen,    ///< Ones that give it back (mostly the game's first write to such a page)
    ProtectOpenNs,
    DecodeImages, ///< Temporary images made to transcode ASTC textures
    DecodeImageNs,
    StagingMade, ///< Buffers made because the staging pool had none free
    StagingMadeNs,
    Count,
};

enum class GpuWaitSource : size_t {
    Fence,
    BufferReuse,
    BufferFinish,
    TextureFinish,
    Descriptor,
    MultiRange,
    Composite,
    Swapchain,
    Finish,
    Count,
};

inline constexpr std::array gpu_wait_names{
    "fence", "buffer reuse", "buffer finish", "texture finish", "descriptor",
    "multi-range", "composite", "swapchain", "finish",
};
static_assert(gpu_wait_names.size() == static_cast<size_t>(GpuWaitSource::Count));
inline std::array<std::atomic<u64>, gpu_wait_names.size()> g_gpu_wait_ns{};

/// The CPU JIT's compiles since the last call (blocks, ns, full cache clears), set by the CPU
/// backend; null without one.
struct JitCounts {
    u64 blocks;
    u64 ns;
    u64 clears;
    u64 again;     ///< compiled before by the same JIT
    u64 other_jit; ///< compiled before by another core's JIT
    u64 ranges;    ///< ranges invalidated
};
inline JitCounts (*g_take_jit)() = nullptr;

inline std::array<std::atomic<u64>, static_cast<size_t>(Counter::Count)> g_counters{};
/// CpuUnswizzleBytes by the image's pixel format (VideoCore::Surface::PixelFormat).
inline std::array<std::atomic<u64>, 256> g_cpu_unswizzle_by_format{};

[[nodiscard]] inline u64 ThresholdUs() {
    static const u64 threshold = [] {
        const char* value = std::getenv("EDEN_NX2_SLOW_FRAME_MS");
        if (value == nullptr) {
            return u64{0};
        }
        char* end = nullptr;
        const unsigned long long ms = std::strtoull(value, &end, 10);
        return end == value || *end != '\0' ? u64{0} : static_cast<u64>(ms) * 1000;
    }();
    return threshold;
}

[[nodiscard]] inline bool Enabled() {
    return ThresholdUs() != 0;
}

inline void Add(Counter counter, u64 value) {
    if (Enabled()) [[unlikely]] {
        g_counters[static_cast<size_t>(counter)].fetch_add(value, std::memory_order_relaxed);
    }
}

inline void Max(Counter counter, u64 value) {
    auto& slot = g_counters[static_cast<size_t>(counter)];
    u64 current = slot.load(std::memory_order_relaxed);
    while (current < value &&
           !slot.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
    }
}

[[nodiscard]] inline s64 NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// A timed wait: its count, its time and the longest of the frame.
inline void AddWait(Counter count, std::atomic<u64>& total, Counter longest, s64 start_ns) {
    if (start_ns == 0) {
        return;
    }
    const u64 ns = static_cast<u64>(NowNs() - start_ns);
    g_counters[static_cast<size_t>(count)].fetch_add(1, std::memory_order_relaxed);
    total.fetch_add(ns, std::memory_order_relaxed);
    Max(longest, ns);
}

inline void AddWait(Counter count, Counter total, Counter longest, s64 start_ns) {
    AddWait(count, g_counters[static_cast<size_t>(total)], longest, start_ns);
}

inline void AddGpuWait(GpuWaitSource source, s64 start_ns) {
    const bool fence = source == GpuWaitSource::Fence;
    if (!fence && start_ns != 0) {
        Nx2FrameTimeline::Add(Nx2FrameTimeline::Kind::GpuWait, start_ns, NowNs());
    }
    AddWait(fence ? Counter::FenceWaits : Counter::GpuWaits,
            g_gpu_wait_ns[static_cast<size_t>(source)],
            fence ? Counter::FenceWaitMaxNs : Counter::GpuWaitMaxNs, start_ns);
}

/// Adds the time from its construction to its destruction.
class Timer {
public:
    explicit Timer(Counter counter_) : counter{counter_}, start{Enabled() ? NowNs() : 0} {}
    ~Timer() {
        if (start != 0) {
            const s64 end = NowNs();
            g_counters[static_cast<size_t>(counter)].fetch_add(static_cast<u64>(end - start),
                                                               std::memory_order_relaxed);
            using Nx2FrameTimeline::Kind;
            switch (counter) {
            case Counter::BackIdleNs:
                Nx2FrameTimeline::Add(Kind::BackIdle, start, end);
                break;
            case Counter::FrontIdleNs:
                Nx2FrameTimeline::Add(Kind::FrontIdle, start, end);
                break;
            case Counter::FrontHeldNs:
                Nx2FrameTimeline::Add(Kind::FrontHeld, start, end);
                break;
            default:
                break;
            }
        }
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;

private:
    Counter counter;
    s64 start;
};

/// Adds the time since `start_ns` (0: off).
inline void AddSince(Counter counter, s64 start_ns) {
    if (start_ns != 0) {
        g_counters[static_cast<size_t>(counter)].fetch_add(static_cast<u64>(NowNs() - start_ns),
                                                           std::memory_order_relaxed);
    }
}

inline void AddCpuUnswizzle(u32 format, u64 bytes) {
    if (Enabled()) [[unlikely]] {
        g_counters[static_cast<size_t>(Counter::CpuUnswizzleBytes)].fetch_add(
            bytes, std::memory_order_relaxed);
        g_cpu_unswizzle_by_format[format & 0xFF].fetch_add(bytes, std::memory_order_relaxed);
    }
}

struct FrameCounters {
    std::array<u64, static_cast<size_t>(Counter::Count)> values{};
    std::array<u64, gpu_wait_names.size()> gpu_wait_ns{};
};

/// The counters since the last present, cleared.
[[nodiscard]] inline FrameCounters Take() {
    FrameCounters frame;
    for (size_t i = 0; i < frame.values.size(); ++i) {
        frame.values[i] = g_counters[i].exchange(0, std::memory_order_relaxed);
    }
    // Derive the total from the same snapshot even if a wait ends during the exchanges.
    for (size_t i = 0; i < frame.gpu_wait_ns.size(); ++i) {
        frame.gpu_wait_ns[i] = g_gpu_wait_ns[i].exchange(0, std::memory_order_relaxed);
        if (i != static_cast<size_t>(GpuWaitSource::Fence)) {
            frame.values[static_cast<size_t>(Counter::GpuWaitNs)] += frame.gpu_wait_ns[i];
        }
    }
    return frame;
}

[[nodiscard]] inline std::array<u64, 256> TakeCpuUnswizzleByFormat() {
    std::array<u64, 256> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = g_cpu_unswizzle_by_format[i].exchange(0, std::memory_order_relaxed);
    }
    return values;
}

} // namespace Common::Nx2SlowFrame
