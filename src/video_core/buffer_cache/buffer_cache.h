// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <fmt/ranges.h>

#include "common/nx2_page_trail.h"
#include "common/nx2_reactive.h"
#include "common/nx2_sync_serial.h"
#include "common/nx2_test_fixes.h"
#include "common/range_sets.inc"
#include "shader_recompiler/shader_info.h"
#include "video_core/buffer_cache/buffer_cache_base.h"
#include "video_core/buffer_cache/word_manager.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_stages.h"
#include "video_core/nx2_uniform_census.h"
#include "video_core/texture_cache/util.h"

namespace VideoCommon {

using Core::DEVICE_PAGESIZE;

template <class P>
BufferCache<P>::BufferCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, Runtime& runtime_)
    : runtime{runtime_}, device_memory{device_memory_}, memory_tracker{device_memory} {
    const char* storage = std::getenv("EDEN_NX2_AB_STORAGE");
    fast_storage = !storage || *storage != '0';
    const char* ranges = std::getenv("EDEN_NX2_AB_RANGES");
    reuse_storage_ranges = !ranges || *ranges != '0';
    const char* reads = std::getenv("EDEN_NX2_AB_BIND");
    reuse_compute_reads = !reads || *reads != '0';
    const char* ids = std::getenv("EDEN_NX2_AB_BUFFER_ID");
    reuse_compute_ids = !ids || *ids != '0';
    // Ensure the first slot is used for the null buffer
    void(slot_buffers.insert(runtime, NullBufferParams{}));
    gpu_modified_ranges.Clear();
    fence_accurate = Settings::IsGPUFenceBehaviorAccurate();
    // EDEN_NX2_GPU_WRITTEN_FILTER: read once, here (after the switches file is loaded).
    const int written_filter = Nx2GpuWrittenFilter();
    gpu_modified_ranges.SetMode(written_filter);
    uncommitted_gpu_modified_ranges.SetMode(written_filter);
    cpu_read_ranges.SetMode(written_filter);
    if (Common::Nx2TestFixes::CopybackGuard()) {
        VideoCore::DownloadLanding::Enable();
    }
    inline_buffer_id = NULL_BUFFER_ID;
#ifdef YUZU_LEGACY
    immediately_free = (Settings::values.vram_usage_mode.GetValue() == Settings::VramUsageMode::Aggressive);
#endif
    if (!runtime.CanReportMemoryUsage()) {
        minimum_memory = DEFAULT_EXPECTED_MEMORY;
        critical_memory = DEFAULT_CRITICAL_MEMORY;
        return;
    }

    const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
    const s64 min_spacing_expected = device_local_memory - 1_GiB;
    const s64 min_spacing_critical = device_local_memory - 512_MiB;
    const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
    const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
    const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
    minimum_memory = static_cast<u64>(
        (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                 DEFAULT_EXPECTED_MEMORY));
    critical_memory = static_cast<u64>(
        (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                 DEFAULT_CRITICAL_MEMORY));
}

template <class P>
BufferCache<P>::~BufferCache() = default;

template <class P>
void BufferCache<P>::RunGarbageCollector(bool aggressive_gc) {
    const u64 ticks_to_destroy = aggressive_gc ? 60 : 120;
    int num_iterations = aggressive_gc ? 64 : 32;
    // Their GPU-written data is downloaded first, all with one wait for the GPU: one wait per
    // buffer stalled the GPU thread every frame on title 1 (an 8 GB GPU near its budget, no
    // per-fence downloads keeping the buffers clean), ~2.5% of its time.
    boost::container::small_vector<BufferId, 64> evicted;
    lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, [&](BufferId buffer_id) {
        if (num_iterations == 0) {
            return true;
        }
        --num_iterations;
        // Below the critical threshold, buffers holding GPU-written data stay: evicting one
        // means downloading it first. The thresholds compare the whole device's use (mostly
        // textures) with fixed headroom, so on an 8 GB GPU the collector ran every frame once a
        // title 1 course was loaded, and the downloads were ~2.7% of the GPU thread.
        const Buffer& buffer = slot_buffers[buffer_id];
        if (!aggressive_gc && gpu_modified_ranges.Intersects(buffer.CpuAddr(), buffer.SizeBytes())) {
            return false;
        }
        evicted.push_back(buffer_id);
        return false;
    });
    if constexpr (USE_MEMORY_MAPS) {
        DownloadBuffersMemory(evicted);
    } else {
        for (const BufferId buffer_id : evicted) {
            DownloadBufferMemory(slot_buffers[buffer_id]);
        }
    }
    for (const BufferId buffer_id : evicted) {
        DeleteBuffer(buffer_id);
    }
}

template <class P>
void BufferCache<P>::TickFrame() {
    fence_accurate = Settings::IsGPUFenceBehaviorAccurate();
    // Homebrew console apps don't create or bind any channels, so this will be nullptr.
    if (!channel_state) {
        return;
    }
    runtime.TickFrame(slot_buffers);
    frame_created_buffers.clear();
    if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        Tegra::Nx2AgeGpuWrittenPages(Common::Nx2Reactive::StatsEnabled());
    }
    if (static u64 frames{}; ++frames % 600 == 0) {
        u64 total{};
        size_t count{};
        std::vector<std::pair<u64, VAddr>> largest;
        for (const auto [buffer_id, buffer] : slot_buffers) {
            total += buffer->SizeBytes();
            ++count;
            largest.emplace_back(buffer->SizeBytes(), buffer->CpuAddr());
        }
        std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(6, largest.size()),
                          largest.end(), std::greater<>{});
        LOG_INFO(HW_GPU, "Buffer cache: {} buffers {} MiB; largest {}", count, total >> 20,
                 fmt::join(largest.begin(), largest.begin() + std::min<size_t>(6, largest.size()), ", "));
        if (Nx2WriteRunsMode() != 0) {
            LOG_INFO(HW_GPU,
                     "nx2 write runs: {} guest writes opened {} more pages, {} uploads took {} more",
                     write_run_stats.writes, write_run_stats.opened, write_run_stats.uploads,
                     write_run_stats.uploaded);
            write_run_stats = {};
        }
    }

    // Calculate hits and shots and move hit bits to the right
    const u32 hits = std::reduce(channel_state->uniform_cache_hits.begin(),
                                 channel_state->uniform_cache_hits.end());
    const u32 shots = std::reduce(channel_state->uniform_cache_shots.begin(),
                                  channel_state->uniform_cache_shots.end());
    std::copy_n(channel_state->uniform_cache_hits.begin(),
                channel_state->uniform_cache_hits.size() - 1,
                channel_state->uniform_cache_hits.begin() + 1);
    std::copy_n(channel_state->uniform_cache_shots.begin(),
                channel_state->uniform_cache_shots.size() - 1,
                channel_state->uniform_cache_shots.begin() + 1);
    channel_state->uniform_cache_hits[0] = 0;
    channel_state->uniform_cache_shots[0] = 0;

    const bool skip_preferred = hits * 256 < shots * 251;
    channel_state->uniform_buffer_skip_cache_size = skip_preferred ? DEFAULT_SKIP_CACHE_SIZE : 0;

    const bool native_tiling = gpu_memory != nullptr && gpu_memory->UsesNativeTiling();
    // If we can obtain the memory info, use it instead of the estimate. Not with native tiling,
    // which collects by the buffers' own size below.
    if (!native_tiling && runtime.CanReportMemoryUsage()) {
        total_used_memory = runtime.GetDeviceMemoryUsage();
    }
    if (native_tiling) {
        // Switch 2 titles fill the device with textures (their collector watches the budget);
        // title 1's buffers were ~200 MiB of an 8 GB GPU's ~6.8 GB in use, yet this collector
        // ran aggressively every frame on the device-wide figure, evicting up to 64 buffers (and
        // downloading the GPU-written ones, ~5% of the GPU thread) that were recreated later.
        // Collect when the buffers themselves are large.
        if (buffer_bytes >= CollectBytes) {
            RunGarbageCollector(buffer_bytes >= 2_GiB);
        }
    } else if (total_used_memory >= minimum_memory) {
        RunGarbageCollector(total_used_memory >= critical_memory);
    }
    // EDEN_NX2_GPU_WRITTEN_FILTER: the page summary only grows between subtractions that cover
    // whole pages; make it exact again once it lets many queries through to nothing.
    if (gpu_modified_ranges.WantsRebuild()) {
        gpu_modified_ranges.Rebuild();
    }
    if (const u64 age = EffectiveReadLatchAge();
        age != 0 && frame_tick % (std::min)(Nx2Reactive::AgeStep(age), u64{30}) == 0) {
        AgeCpuReads();
    }
    if (VideoCommon::Nx2AsyncReadback::Enabled()) [[unlikely]] {
        NoteReadBackPoint();
        early_bytes_this_frame = 0;
        if (frame_tick % 600 == 599) {
            VideoCommon::Nx2AsyncReadback::Report();
        }
        // Checks of reads whose landing went another way (the GPU thread's).
        while (read_checks.size() > 64) {
            async_buffers_death_ring.emplace_back(read_checks.front().staging);
            read_checks.pop_front();
        }
    }
    if (frame_tick % 600 == 0 && !uploaded_buffer_ranges.empty()) {
        if constexpr (requires { device_memory.HintCold(DAddr{}, size_t{}); }) {
            std::ranges::sort(uploaded_buffer_ranges);
            uploaded_buffer_ranges.erase(
                std::unique(uploaded_buffer_ranges.begin(), uploaded_buffer_ranges.end()),
                uploaded_buffer_ranges.end());
            for (const auto& [address, size] : uploaded_buffer_ranges) {
                device_memory.HintCold(address, size);
            }
        }
        uploaded_buffer_ranges.clear();
    }
    if (Common::Nx2TestFixes::BufferRepair()) [[unlikely]] {
        buffer_repair.checks_this_frame = 0;
        CompareGpuPageChecks();
        RecordGpuPageCheck();
        if (frame_tick % 600 == 599) {
            ReportRepairStats();
        }
    }
    ++frame_tick;
    {
        Nx2Profile::Scope timer{Nx2Profile::Zone::BufferDestroy};
        delayed_destruction_ring.Tick();
    }

    for (auto& buffer : async_buffers_death_ring) {
        runtime.FreeDeferredStagingBuffer(buffer);
    }
    async_buffers_death_ring.clear();
}

template <class P>
void BufferCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        virtual_ranges.Unmap(as_id, gpu_addr, size);
    }
}

template <class P>
void BufferCache<P>::WriteMemory(DAddr device_addr, u64 size, bool engine_write) {
    NoteUniformWrite(device_addr, size);
    if (IsRegionGpuModified(device_addr, size)) {
        ClearDownload(device_addr, size);
        gpu_modified_ranges.Subtract(device_addr, size);
        ++written_state_epoch;
    }
    MarkCpuWritten(device_addr, size, engine_write);
}

template <class P>
void BufferCache<P>::MarkCpuWritten(DAddr device_addr, u64 size, bool engine_write) {
    NoteGuestChange(device_addr, size);
    if (engine_write && EngineWriteKeepTracked()) {
        memory_tracker.MarkRegionAsWrittenTracked(device_addr, size);
        return;
    }
    if (size == 0) {
        return;
    }
    DAddr begin = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
    DAddr end = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
    // The first and last page may hold GPU-written bytes next to this write. Untracked, a later
    // CPU write to those goes unseen: the buffer keeps its older bytes, and the next download
    // puts them over the CPU's. Such a page is only marked for upload.
    // Only with EDEN_NX2_SHARED_PAGE_TRACK=1.
    const bool track_shared = Common::Nx2TestFixes::SharedPageTrack();
    const auto keep_page = [&](DAddr page) {
        if (!track_shared || !gpu_modified_ranges.Intersects(page, DEVICE_PAGESIZE)) {
            return false;
        }
        static u64 kept_pages = 0;
        if (std::has_single_bit(++kept_pages)) {
            LOG_INFO(HW_GPU, "Write {:#x}+{:#x} beside GPU-written bytes of page {:#x} ({} so far)",
                     device_addr, size, page, kept_pages);
        }
        memory_tracker.MarkRegionAsWrittenTracked(page, DEVICE_PAGESIZE);
        return true;
    };
    if (begin != device_addr && keep_page(begin)) {
        begin += DEVICE_PAGESIZE;
    }
    if (begin < end && end != device_addr + size && keep_page(end - DEVICE_PAGESIZE)) {
        end -= DEVICE_PAGESIZE;
    }
    if (begin >= end) {
        return;
    }
    memory_tracker.MarkRegionAsCpuModified(begin, end - begin);
    // Untracked pages stop being cached, which drops their read traps (Memory's
    // RasterizerMarkRegionCached): the next GPU write must arm them again.
    if (!read_trapped_ranges.Empty()) {
        CheckTrapSetLock("MarkCpuWritten");
        read_trapped_ranges.Subtract(begin, end - begin);
        ++written_state_epoch;
    }
}

template <class P>
void BufferCache<P>::WriteMemoryRanges(std::span<const std::pair<DAddr, std::size_t>> ranges) {
    // EDEN_NX2_INVAL_HULL=0: one GPU-modified lookup per range, as WriteMemory does.
    static Common::Nx2Switch::Cache<bool> use_hull_cache;
    const bool use_hull =
        Common::Nx2Switch::DefaultOnCached(use_hull_cache, "EDEN_NX2_INVAL_HULL");
    if (use_hull && ranges.size() > 1) {
        // Nothing GPU-modified in the span of all the ranges: nothing in any of them, and
        // WriteMemory is then only the CPU-modified marking (nearly every pre-draw flush).
        DAddr lowest = ~DAddr{};
        DAddr highest = 0;
        for (const auto& [addr, size] : ranges) {
            lowest = (std::min)(lowest, addr);
            highest = (std::max)(highest, static_cast<DAddr>(addr + size));
        }
        if (!IsRegionGpuModified(lowest, static_cast<size_t>(highest - lowest))) {
            for (const auto& [addr, size] : ranges) {
                NoteUniformWrite(addr, size);
                MarkCpuWritten(addr, size, true);
            }
            return;
        }
    }
    for (const auto& [addr, size] : ranges) {
        WriteMemory(addr, size, true);
    }
}

template <class P>
void BufferCache<P>::CachedWriteMemory(DAddr device_addr, u64 size) {
    NoteUniformWrite(device_addr, size);
    const bool is_dirty = IsRegionRegistered(device_addr, size);
    if (!is_dirty) {
        return;
    }
    DAddr aligned_start = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
    DAddr aligned_end = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
    if (!IsRegionGpuModified(aligned_start, aligned_end - aligned_start)) {
        WriteMemory(device_addr, size);
        return;
    }

    tmp_buffer.resize_destructive(size);
    device_memory.ReadBlockUnsafe(device_addr, tmp_buffer.data(), size);

    InlineMemoryImplementation(device_addr, size, tmp_buffer);
}

template <class P>
bool BufferCache<P>::OnCPUWrite(DAddr device_addr, u64 size) {
    NoteUniformWrite(device_addr, size);
    const bool is_dirty = IsRegionRegistered(device_addr, size);
    if (!is_dirty) {
        return false;
    }
    if (memory_tracker.IsRegionGpuModified(device_addr, size)) {
        return true;
    }
    if (Common::Nx2PageTrail::Enabled() && device_memory.WatchCount(device_addr) == 0 &&
        IsRegionGpuModified(device_addr, size)) {
        static u64 unwatched = 0;
        if (const u64 number = ++unwatched; number <= 16 || std::has_single_bit(number)) {
            LOG_WARNING(HW_GPU,
                        "Guest write {:#x}+{:#x} over GPU-written bytes of an unwatched page ({} "
                        "so far)",
                        device_addr, size, number);
        }
    }
    if (Nx2WriteRunsMode() != 0) {
        ++write_run_stats.writes;
        const auto [begin, bytes] = memory_tracker.OpenRun(device_addr, size, frame_tick);
        // The GPU's data in the rest of the run may not be back in guest memory yet.
        if (bytes > size && !IsRegionGpuModified(begin, bytes)) {
            write_run_stats.opened += bytes / DEVICE_PAGESIZE - 1;
            WriteMemory(begin, bytes);
            return false;
        }
    }
    WriteMemory(device_addr, size);
    return false;
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> BufferCache<P>::GetFlushArea(DAddr device_addr,
                                                                              u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    area.emplace();
    DAddr device_addr_start_aligned = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
    DAddr device_addr_end_aligned = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
    area->start_address = device_addr_start_aligned;
    area->end_address = device_addr_end_aligned;
    if (memory_tracker.IsRegionPreflushable(device_addr, size)) {
        area->preemtive = true;
        return area;
    };
    area->preemtive = !IsRegionGpuModified(device_addr_start_aligned,
                                           device_addr_end_aligned - device_addr_start_aligned);
    memory_tracker.MarkRegionAsPreflushable(device_addr_start_aligned,
                                            device_addr_end_aligned - device_addr_start_aligned);
    return area;
}

template <class P>
void BufferCache<P>::DeferCopyBacks() {
    if (uncommitted_gpu_modified_ranges.Empty()) {
        return;
    }
    // Into the last held back set while nothing came after it, so the sets stay few.
    if (deferred_copy_back_sets != 0 &&
        deferred_copy_back_sets == committed_gpu_modified_ranges.size()) {
        auto& held = committed_gpu_modified_ranges.back();
        uncommitted_gpu_modified_ranges.ForEach(
            [&held](DAddr start, DAddr end) { held.Add(start, end - start); });
        uncommitted_gpu_modified_ranges.Clear();
        ++written_flush_epoch;
        return;
    }
    AccumulateFlushes();
    deferred_copy_back_sets = committed_gpu_modified_ranges.size();
}

template <class P>
void BufferCache<P>::NoteDeferredRead(DAddr addr, u64 size) {
    const size_t sets = (std::min)(deferred_copy_back_sets, committed_gpu_modified_ranges.size());
    for (size_t i = 0; i < sets; ++i) {
        if (committed_gpu_modified_ranges[i].Intersects(addr, size)) {
            ++deferred_reads;
            if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
                Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::CoalesceDeferredReads, 1);
            }
            return;
        }
    }
}

template <class P>
void BufferCache<P>::DownloadMemory(DAddr device_addr, u64 size) {
    if (deferred_copy_back_sets != 0) [[unlikely]] {
        NoteDeferredRead(device_addr, size);
    }
    ForEachBufferInRange(device_addr, size, [&](BufferId, Buffer& buffer) {
        // Only this buffer's part: the rest would be copied from outside of it.
        const DAddr begin = (std::max)(device_addr, buffer.CpuAddr());
        const DAddr end = (std::min)(device_addr + size, buffer.CpuAddr() + buffer.SizeBytes());
        if (begin < end) {
            DownloadBufferMemory(buffer, begin, end - begin);
        }
    });
}

template <class P>
std::optional<VideoCore::ReadPoint> BufferCache<P>::DownloadMemoryForRead(
    DAddr device_addr, u64 size, bool staged_submit) {
    namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
    if constexpr (IS_OPENGL || !USE_MEMORY_MAPS) {
        DownloadMemory(device_addr, size);
        return std::nullopt;
    } else {
        if (!staged_submit && !runtime.CanSubmitForRead()) {
            AsyncReadback::Add(AsyncReadback::g_stats.fallbacks, 1);
            DownloadMemory(device_addr, size);
            return std::nullopt;
        }
        if (deferred_copy_back_sets != 0) [[unlikely]] {
            NoteDeferredRead(device_addr, size);
        }
        WriteRunReadDownloads();
        if (staged_submit) {
            CollectStageWrites();
        } else {
            // Early downloads still to record are of older writes: they go first.
            RecordEarlyDownloads();
        }
        boost::container::small_vector<std::pair<DAddr, u64>, 16> ranges{{device_addr, size}};
        if (SkipFenceCopyBackForSwTraps()) {
            constexpr u64 MaxRunBytes = 256ULL << 10;
            const DAddr aligned_begin = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
            const DAddr aligned_end = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
            if (aligned_end > aligned_begin && aligned_end - aligned_begin < MaxRunBytes) {
                const BufferId id = page_table[aligned_begin >> CACHING_PAGEBITS];
                if (id) {
                    const Buffer& buffer = slot_buffers[id];
                    const DAddr buffer_begin = buffer.CpuAddr();
                    const DAddr buffer_end = buffer_begin + buffer.SizeBytes();
                    if (aligned_begin >= buffer_begin && aligned_end <= buffer_end) {
                        const auto eligible = [&](DAddr page) {
                            return IsRegionGpuModified(page, DEVICE_PAGESIZE) &&
                                   !memory_tracker.IsRegionCpuModified(page, DEVICE_PAGESIZE);
                        };
                        DAddr run_begin = aligned_begin;
                        DAddr run_end = aligned_end;
                        while (run_end - run_begin < MaxRunBytes &&
                               buffer_end - run_end >= DEVICE_PAGESIZE && eligible(run_end)) {
                            run_end += DEVICE_PAGESIZE;
                        }
                        while (run_end - run_begin < MaxRunBytes &&
                               run_begin - buffer_begin >= DEVICE_PAGESIZE &&
                               eligible(run_begin - DEVICE_PAGESIZE)) {
                            run_begin -= DEVICE_PAGESIZE;
                        }
                        if (run_begin < aligned_begin || run_end > aligned_end) {
                            ranges[0] = {run_begin, run_end - run_begin};
                        }
                    }
                }
            }
            const auto [primary_begin, primary_size] = ranges[0];
            const DAddr primary_end = primary_begin + primary_size;
            // One read brings every CPU-read page the GPU wrote, so the reads that follow it
            // find nothing left to flush.
            static constexpr size_t MaxBatchRanges = 1024;
            static constexpr u64 MaxBatchBytes = 4ULL << 20;
            u64 batch_bytes = primary_size;
            cpu_read_ranges.ForEach([&](DAddr lower, DAddr upper) {
                if (ranges.size() >= MaxBatchRanges || batch_bytes >= MaxBatchBytes) {
                    return;
                }
                gpu_modified_ranges.ForEachInRange(
                    lower, upper - lower, [&](DAddr start, DAddr end) {
                        if (ranges.size() >= MaxBatchRanges || batch_bytes >= MaxBatchBytes) {
                            return;
                        }
                        if (end <= primary_begin || start >= primary_end) {
                            ranges.emplace_back(start, end - start);
                            batch_bytes += end - start;
                        }
                    });
            });
        }
        RecordReadDownload(ranges, false);
        std::optional<VideoCore::ReadPoint> point;
        for (const ReadDownload& download : read_downloads) {
            if (download.write_ranges.Intersects(device_addr, size)) {
                point = VideoCore::ReadPoint{download.tick, read_download_seq};
            }
        }
        if (AsyncReadback::Verify()) [[unlikely]] {
            VideoCore::g_read_checks.store(true, std::memory_order_relaxed);
            RecordReadCheck(device_addr, size);
            if (!read_checks.empty() && read_checks.back().begin == device_addr &&
                read_checks.back().seq == read_download_seq) {
                const u64 tick = read_checks.back().tick;
                point = VideoCore::ReadPoint{point ? (std::max)(point->tick, tick) : tick,
                                             read_download_seq};
            }
        }
        if (point && !runtime.IsSubmittedForRead(point->tick)) {
            runtime.SubmitForRead();
        }
        return point;
    }
}

template <class P>
bool BufferCache<P>::RecordReadDownload(std::span<const std::pair<DAddr, u64>> ranges,
                                        bool early) {
    namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
    if constexpr (IS_OPENGL || !USE_MEMORY_MAPS) {
        return false;
    } else {
        struct Copy {
            BufferId buffer_id;
            BufferCopy copy;
        };
        boost::container::small_vector<Copy, 16> copies;
        ReadDownload download{};
        download.early = early;
        u64 total_size_bytes = 0;
        boost::container::small_vector<std::pair<DAddr, DAddr>, 8> gaps;
        for (const auto& [range_addr, range_size] : ranges) {
            ForEachBufferInRange(range_addr, range_size, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr buffer_addr = buffer.CpuAddr();
                const DAddr begin = (std::max)(range_addr, buffer_addr);
                const DAddr end =
                    (std::min)(range_addr + range_size, buffer_addr + buffer.SizeBytes());
                if (begin >= end) {
                    return;
                }
                // The bytes DownloadBufferMemory takes, without those a read download brings
                // already.
                memory_tracker.ForEachDownloadRange(
                    begin, end - begin, false, [&](u64 run_addr, u64 run_size) {
                        gpu_modified_ranges.ForEachInRange(
                            run_addr, run_size, [&](DAddr start, DAddr range_end) {
                                gaps.clear();
                                DAddr next = start;
                                read_download_ranges.ForEachInRange(
                                    start, range_end - start, [&](DAddr lower, DAddr upper) {
                                        if (lower > next) {
                                            gaps.emplace_back(next, lower);
                                        }
                                        next = (std::max)(next, upper);
                                    });
                                if (next < range_end) {
                                    gaps.emplace_back(next, range_end);
                                }
                                for (const auto& [gap_begin, gap_end] : gaps) {
                                    copies.push_back(
                                        {buffer_id, BufferCopy{
                                                        .src_offset = gap_begin - buffer_addr,
                                                        .dst_offset = total_size_bytes,
                                                        .size = gap_end - gap_begin,
                                                    }});
                                    total_size_bytes += Common::AlignUp(gap_end - gap_begin, 64);
                                    download.write_ranges.Add(gap_begin, gap_end - gap_begin);
                                    download.clean_ranges.Add(gap_begin, gap_end - gap_begin);
                                    read_download_ranges.Add(gap_begin, gap_end - gap_begin);
                                }
                            });
                    });
            });
        }
        if (copies.empty()) {
            return false;
        }
        download.staging = runtime.DownloadStagingBuffer(total_size_bytes, true);
        DAddr lowest = ~DAddr{0};
        DAddr highest = 0;
        boost::container::small_vector<BufferCopy, 16> batch_copies;
        runtime.PreCopyBarrier();
        for (size_t i = 0; i < copies.size();) {
            const BufferId buffer_id = copies[i].buffer_id;
            Buffer& buffer = slot_buffers[buffer_id];
            batch_copies.clear();
            for (; i < copies.size() && copies[i].buffer_id == buffer_id; ++i) {
                BufferCopy copy = copies[i].copy;
                copy.dst_offset += download.staging.offset;
                buffer.MarkUsage(copy.src_offset, copy.size);
                batch_copies.push_back(copy);
                const DAddr copy_addr = buffer.CpuAddr() + copy.src_offset;
                download.copies.push_back(BufferCopy{
                    .src_offset = copy_addr,
                    .dst_offset = copy.dst_offset,
                    .size = copy.size,
                });
                // An older copy back from a fence must not land over these.
                async_downloads.DeleteAll(copy_addr, copy.size);
                rewritten_downloads.Subtract(copy_addr, copy.size);
                lowest = (std::min)(lowest, copy_addr);
                highest = (std::max)(highest, copy_addr + copy.size);
            }
            runtime.CopyBuffer(download.staging.buffer, buffer, batch_copies, false);
        }
        runtime.PostCopyBarrier();
        download.tick = runtime.ReadTick();
        download.seq = ++read_download_seq;
        if (early) {
            ++pending_early_downloads;
            early_bytes_this_frame += total_size_bytes;
            AsyncReadback::Add(AsyncReadback::g_stats.early, 1);
            AsyncReadback::Add(AsyncReadback::g_stats.early_bytes, total_size_bytes);
        } else {
            AsyncReadback::Add(AsyncReadback::g_stats.recorded, 1);
            AsyncReadback::Add(AsyncReadback::g_stats.bytes, total_size_bytes);
        }
        read_downloads.push_back(std::move(download));
        PublishReadDownloads(lowest, highest, true);
        return true;
    }
}

// Called under the buffer lock before a new snapshot, a landing or verification.
// Only existing generations lose bytes. A later snapshot of the same address is valid.
template <class P>
void BufferCache<P>::CollectStageWrites() {
    std::scoped_lock lock{stage_writes_mutex};
    stage_writes.ForEach([&](DAddr begin, DAddr end) {
        for (auto& download : read_downloads) {
            if (download.write_ranges.Intersects(begin, end - begin)) {
                download.preserved.Add(begin, end - begin);
                Nx2AsyncReadback::Add(Nx2AsyncReadback::g_stats.staged_overwrites, 1);
            }
        }
        NoteGuestChange(begin, end - begin);
    });
    stage_writes.Clear();
}

template <class P>
void BufferCache<P>::PublishReadDownloads(DAddr begin, DAddr end, bool added) {
    auto& state = VideoCore::g_read_downloads;
    if (added) {
        // The hull first: a writer that sees the count sees it too.
        if (begin < state.begin.load(std::memory_order_relaxed)) {
            state.begin.store(begin, std::memory_order_release);
        }
        if (end > state.end.load(std::memory_order_relaxed)) {
            state.end.store(end, std::memory_order_release);
        }
        state.pending.fetch_add(1, std::memory_order_acq_rel);
        return;
    }
    if (state.pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        state.begin.store(~DAddr{0}, std::memory_order_release);
        state.end.store(0, std::memory_order_release);
    }
}

template <class P>
void BufferCache<P>::FinishReadDownloads(DAddr device_addr, u64 size,
                                         VideoCommon::Nx2AsyncReadback::Landing who,
                                         std::unique_lock<Common::SpinRecursiveMutex>* lock,
                                         u64 max_seq) {
    namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        for (;;) {
            // The newest one over the range: those before it land first.
            const ReadDownload* newest = nullptr;
            for (const ReadDownload& download : read_downloads) {
                if (download.seq > max_seq) {
                    break;
                }
                if (download.write_ranges.Intersects(device_addr, size)) {
                    newest = &download;
                }
            }
            if (newest == nullptr) {
                return;
            }
            if (!runtime.IsSubmittedForRead(newest->tick)) {
                if (who == AsyncReadback::Landing::Gpu) {
                    runtime.SubmitForRead();
                } else {
                    // Off the recording thread: an early download not submitted yet gives up
                    // these bytes. They stay GPU-modified, for a later read to download.
                    if (who == AsyncReadback::Landing::Reader) {
                        static bool logged = false;
                        if (!logged) {
                            logged = true;
                            LOG_ERROR(HW_GPU, "Async read-back: a read's download was not "
                                              "submitted when it landed");
                        }
                    }
                    for (ReadDownload& download : read_downloads) {
                        if (!runtime.IsSubmittedForRead(download.tick)) {
                            download.write_ranges.Subtract(device_addr, size);
                            download.clean_ranges.Subtract(device_addr, size);
                        }
                    }
                    read_download_ranges.Subtract(device_addr, size);
                    AsyncReadback::Add(AsyncReadback::g_stats.writer_drops, 1);
                    continue;
                }
            }
            const u64 tick = newest->tick;
            const u64 seq = newest->seq;
            if (!runtime.IsFreeForRead(tick)) {
                if (lock != nullptr) {
                    lock->unlock();
                    runtime.WaitForRead(tick);
                    lock->lock();
                    continue;
                }
                runtime.WaitForRead(tick);
            }
            WriteReadDownloads(seq, who);
            return;
        }
    }
}

template <class P>
void BufferCache<P>::WriteRunReadDownloads(VideoCommon::Nx2AsyncReadback::Landing who) {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        while (!read_downloads.empty() && runtime.IsFreeForRead(read_downloads.front().tick)) {
            WriteReadDownloads(read_downloads.front().seq, who);
        }
    }
}

template <class P>
std::optional<VideoCore::ReadPoint> BufferCache<P>::FindSubmittedReadDownload(
    DAddr device_addr, u64 size) const {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (read_downloads.empty()) {
            return std::nullopt;
        }
        bool covered = true;
        gpu_modified_ranges.ForEachInRange(device_addr, size, [&](DAddr start, DAddr end) {
            DAddr next = start;
            read_download_ranges.ForEachInRange(start, end - start, [&](DAddr lower, DAddr upper) {
                covered = covered && lower <= next;
                next = (std::max)(next, upper);
            });
            covered = covered && next >= end;
        });
        if (!covered) {
            return std::nullopt;
        }
        std::optional<VideoCore::ReadPoint> point;
        for (const ReadDownload& download : read_downloads) {
            if (!download.write_ranges.Intersects(device_addr, size)) {
                continue;
            }
            if (!runtime.IsSubmittedForRead(download.tick)) {
                return std::nullopt;
            }
            point = VideoCore::ReadPoint{download.tick, download.seq};
        }
        return point;
    }
    return std::nullopt;
}

template <class P>
void BufferCache<P>::WriteReadDownloads(u64 seq, VideoCommon::Nx2AsyncReadback::Landing who) {
    namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (AsyncReadback::ReaderLanding()) {
            static const bool enabled = (VideoCore::DownloadLanding::Enable(), true);
            (void)enabled;
        }
        while (!read_downloads.empty() && read_downloads.front().seq <= seq) {
            ReadDownload& download = read_downloads.front();
            if (!runtime.IsFreeForRead(download.tick)) {
                runtime.WaitForRead(download.tick);
            }
            Common::RangeSet<DAddr> cpu_written;
            if (!download.write_ranges.Empty()) {
                DAddr lowest = ~DAddr{0};
                DAddr highest = 0;
                download.write_ranges.ForEach([&](DAddr lower, DAddr upper) {
                    lowest = (std::min)(lowest, lower);
                    highest = (std::max)(highest, upper);
                });
                // Published before the collected writes are looked at (DownloadLanding).
                VideoCore::DownloadLanding landing{lowest, highest};
                if (VideoCore::g_pending_cpu_writes != nullptr) {
                    VideoCore::g_pending_cpu_writes(
                        VideoCore::g_pending_cpu_writes_context, [&](DAddr addr, u64 size) {
                            if (addr < highest && addr + size > lowest) {
                                cpu_written.Add(addr, size);
                            }
                        });
                }
                // The landing is published before draining the writes. A concurrent store
                // either appears here or waits until we have copied the older bytes.
                CollectStageWrites();
                cpu_written.ForEach([&](DAddr lower, DAddr upper) {
                    download.preserved.Add(lower, upper - lower);
                });
                const Common::Nx2PageTrail::ReadBackScope read_back{"read download"};
                const u8* const mapped = download.staging.mapped_span.data();
                u64 kept = 0;
                for (const BufferCopy& copy : download.copies) {
                    const DAddr copy_addr = static_cast<DAddr>(copy.src_offset);
                    const u8* const bytes = mapped + (copy.dst_offset - download.staging.offset);
                    const auto write = [&](DAddr start, DAddr end) {
                        Tegra::Nx2MarkUntrackedWrite(start, end - start);
                        CheckLanding(start, bytes + (start - copy_addr), end - start);
                        device_memory.WriteBlockUnsafe(start, bytes + (start - copy_addr),
                                                       end - start);
                    };
                    download.write_ranges.ForEachInRange(
                        copy_addr, copy.size, [&](DAddr start, DAddr end) {
                            DAddr next = start;
                            download.preserved.ForEachInRange(
                                start, end - start, [&](DAddr lower, DAddr upper) {
                                    if (lower > next) {
                                        write(next, lower);
                                    }
                                    kept += upper - lower;
                                    next = (std::max)(next, upper);
                                });
                            if (next < end) {
                                write(next, end);
                            }
                        });
                }
                AsyncReadback::Add(AsyncReadback::g_stats.cpu_kept, kept);
            }
            // Guest memory there is newer than the reads checked before this download.
            if (!read_checks.empty()) [[unlikely]] {
                for (ReadCheck& check : read_checks) {
                    if (check.seq < download.seq) {
                        download.write_ranges.ForEach([&](DAddr lower, DAddr upper) {
                            check.changed.Add(lower, upper - lower);
                        });
                    }
                }
            }
            // What no GPU write changed since is the guest's now.
            boost::container::small_vector<std::pair<DAddr, DAddr>, 8> landed;
            download.clean_ranges.ForEach([&](DAddr lower, DAddr upper) {
                download.write_ranges.ForEachInRange(
                    lower, upper - lower, [&](DAddr start, DAddr end) {
                        DAddr next = start;
                        cpu_written.ForEachInRange(start, end - start,
                                                   [&](DAddr from, DAddr to) {
                                                       if (from > next) {
                                                           landed.emplace_back(next, from);
                                                       }
                                                       next = (std::max)(next, to);
                                                   });
                        if (next < end) {
                            landed.emplace_back(next, end);
                        }
                    });
            });
            if (!landed.empty()) {
                ++written_state_epoch;
            }
            for (const auto& [start, end] : landed) {
                gpu_modified_ranges.Subtract(start, end - start);
                if (Common::Nx2TestFixes::CopybackGuard()) {
                    // A fence may have recorded a copy back of the same bytes since the read. No
                    // longer GPU-modified, a guest write there would not take them out of it, and
                    // it would land over that write.
                    bool pending = false;
                    async_downloads.ForEachInRange(start, end - start,
                                                   [&](DAddr, DAddr, s32) { pending = true; });
                    if (pending) {
                        async_downloads.DeleteAll(start, end - start);
                        rewritten_downloads.Subtract(start, end - start);
                        static u64 dropped = 0;
                        if (std::has_single_bit(++dropped)) {
                            LOG_INFO(HW_GPU,
                                     "Fence copy back of {:#x}+{:#x} dropped: a read brought its "
                                     "bytes ({} so far)",
                                     start, end - start, dropped);
                        }
                    }
                }
                if (download.early && AsyncReadback::Verify()) [[unlikely]] {
                    early_landed_ranges.Add(start, end - start);
                }
                const DAddr page_end = Common::AlignUp(end, Core::DEVICE_PAGESIZE);
                for (DAddr page = Common::AlignDown(start, Core::DEVICE_PAGESIZE); page < page_end;
                     page += Core::DEVICE_PAGESIZE) {
                    if (!gpu_modified_ranges.Intersects(page, Core::DEVICE_PAGESIZE)) {
                        memory_tracker.ForEachDownloadRange(page, Core::DEVICE_PAGESIZE, true,
                                                            [](u64, u64) {});
                    }
                }
            }
            // A newer GPU write may already have its own download in flight. Retire
            // only coverage that survived both GPU writes and guest overwrites.
            download.clean_ranges.ForEach([&](DAddr lower, DAddr upper) {
                download.write_ranges.ForEachInRange(lower, upper - lower, [&](DAddr from, DAddr to) {
                    read_download_ranges.Subtract(from, to - from);
                });
            });
            if (download.early) {
                --pending_early_downloads;
            }
            switch (who) {
            case AsyncReadback::Landing::Gpu:
                AsyncReadback::Add(AsyncReadback::g_stats.gpu_lands, 1);
                break;
            case AsyncReadback::Landing::Reader:
                AsyncReadback::Add(AsyncReadback::g_stats.reader_lands, 1);
                break;
            case AsyncReadback::Landing::Writer:
                AsyncReadback::Add(AsyncReadback::g_stats.writer_lands, 1);
                break;
            case AsyncReadback::Landing::Fence:
                break;
            }
            async_buffers_death_ring.emplace_back(download.staging);
            read_downloads.pop_front();
            PublishReadDownloads(0, 0, false);
        }
    }
}

template <class P>
void BufferCache<P>::RecordReadCheck(DAddr device_addr, u64 size) {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        struct Copy {
            BufferId buffer_id;
            BufferCopy copy;
        };
        boost::container::small_vector<Copy, 16> copies;
        ReadCheck check{};
        u64 total_size_bytes = 0;
        const auto add = [&](DAddr lower, DAddr upper, bool early_landed) {
            ForEachBufferInRange(lower, upper - lower, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr begin = (std::max)(lower, buffer.CpuAddr());
                const DAddr end = (std::min)(upper, buffer.CpuAddr() + buffer.SizeBytes());
                if (begin >= end) {
                    return;
                }
                copies.push_back({buffer_id, BufferCopy{
                                                 .src_offset = begin - buffer.CpuAddr(),
                                                 .dst_offset = total_size_bytes,
                                                 .size = end - begin,
                                             }});
                check.pieces.push_back({begin, end - begin, total_size_bytes, early_landed});
                total_size_bytes += Common::AlignUp(end - begin, 64);
            });
        };
        // What the GPU has newer than guest memory (as DownloadBufferMemory finds it), and what
        // early downloads brought there.
        memory_tracker.ForEachDownloadRange(
            device_addr, size, false, [&](u64 run_addr, u64 run_size) {
                gpu_modified_ranges.ForEachInRange(
                    run_addr, run_size, [&](DAddr lower, DAddr upper) { add(lower, upper, false); });
            });
        early_landed_ranges.ForEachInRange(device_addr, size,
                                           [&](DAddr lower, DAddr upper) { add(lower, upper, true); });
        if (copies.empty()) {
            return;
        }
        check.staging = runtime.DownloadStagingBuffer(total_size_bytes, true);
        for (Copy& entry : copies) {
            entry.copy.dst_offset += check.staging.offset;
            runtime.CopyBuffer(check.staging.buffer, slot_buffers[entry.buffer_id],
                               std::span{&entry.copy, 1}, true);
        }
        check.tick = runtime.ReadTick();
        check.seq = read_download_seq;
        check.begin = device_addr;
        check.end = device_addr + size;
        if (read_checks.size() >= 256) {
            async_buffers_death_ring.emplace_back(read_checks.front().staging);
            read_checks.pop_front();
        }
        read_checks.push_back(std::move(check));
        VideoCommon::Nx2AsyncReadback::Add(VideoCommon::Nx2AsyncReadback::g_stats.checks, 1);
    }
}

template <class P>
void BufferCache<P>::CompareReadChecks(DAddr device_addr, u64 size, u64 seq) {
    namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        for (auto it = read_checks.begin(); it != read_checks.end();) {
            ReadCheck& check = *it;
            if (check.seq > seq || check.end <= device_addr || check.begin >= device_addr + size) {
                ++it;
                continue;
            }
            if (!runtime.IsFreeForRead(check.tick)) {
                runtime.WaitForRead(check.tick);
            }
            VideoCore::DownloadLanding checking{check.begin, check.end};
            CollectStageWrites();
            Common::RangeSet<DAddr> cpu_written;
            if (VideoCore::g_pending_cpu_writes != nullptr) {
                VideoCore::g_pending_cpu_writes(
                    VideoCore::g_pending_cpu_writes_context, [&](DAddr addr, u64 bytes) {
                        if (addr < check.end && addr + bytes > check.begin) {
                            cpu_written.Add(addr, bytes);
                        }
                    });
            }
            std::vector<u8> guest;
            const u8* const base = check.staging.mapped_span.data();
            bool mismatch = false;
            bool checked_early = false;
            for (const auto& piece : check.pieces) {
                checked_early |= piece.early_landed;
                guest.resize(piece.size);
                device_memory.ReadBlockUnsafe(piece.addr, guest.data(), piece.size);
                const u8* const gpu = base + piece.offset;
                for (u64 i = 0; i < piece.size;) {
                    if (guest[i] == gpu[i]) {
                        ++i;
                        continue;
                    }
                    u64 run = i;
                    while (run < piece.size && guest[run] != gpu[run]) {
                        ++run;
                    }
                    const DAddr addr = piece.addr + i;
                    const u64 bytes = run - i;
                    i = run;
                    if (check.changed.Intersects(addr, bytes) ||
                        cpu_written.Intersects(addr, bytes)) {
                        continue;
                    }
                    mismatch = true;
                    if (AsyncReadback::g_stats.mismatches.load(std::memory_order_relaxed) < 32) {
                        LOG_ERROR(HW_GPU,
                                  "Async read-back check: read [{:#x}, {:#x}) found {:#x}+{:#x} "
                                  "in guest memory differing from the GPU's bytes at its point "
                                  "({}; read downloads pending {})",
                                  check.begin, check.end, addr, bytes,
                                  piece.early_landed ? "an early download had landed them"
                                                     : "GPU-modified at the read",
                                  read_downloads.size());
                    }
                }
            }
            if (checked_early) {
                AsyncReadback::Add(AsyncReadback::g_stats.early_checks, 1);
            }
            if (mismatch) {
                AsyncReadback::Add(AsyncReadback::g_stats.mismatches, 1);
            }
            // Checked once: later reads of these bytes need no flush for it.
            early_landed_ranges.Subtract(check.begin, check.end - check.begin);
            async_buffers_death_ring.emplace_back(check.staging);
            it = read_checks.erase(it);
        }
        if (read_checks.empty()) {
            VideoCore::g_read_checks.store(false, std::memory_order_relaxed);
        }
    }
}

template <class P>
void BufferCache<P>::NoteReadBackPoint(bool dispatch) {
    namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (read_downloads.empty() && early_pages.empty()) {
            return;
        }
        if (!runtime.CanSubmitForRead()) {
            return;
        }
        if (dispatch && !list_download_due && !AsyncReadback::EarlySubmit()) {
            WriteRunReadDownloads();
            return;
        }
        const bool list_batch = list_download_due;
        if (RecordEarlyDownloads() && dispatch) {
            if (list_batch && Nx2Profile::GpfifoProfileEnabled()) {
                ++Nx2Profile::t_data.list_prefetch_batches;
            }
            runtime.SubmitForRead();
            AsyncReadback::Add(AsyncReadback::g_stats.early_submits, 1);
        }
        WriteRunReadDownloads();
    }
}

template <class P>
void BufferCache<P>::NoteReadBack(DAddr begin, DAddr end, bool gpu_modified, bool command_list) {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (!gpu_modified && read_back_pages.empty()) {
            return;
        }
        for (DAddr page = begin; page < end; page += Core::DEVICE_PAGESIZE) {
            auto it = std::ranges::lower_bound(read_back_pages, page, {}, &ReadBackPage::page);
            if (it == read_back_pages.end() || it->page != page) {
                // Learned from reads that find GPU writes.
                if (!gpu_modified) {
                    continue;
                }
                if (read_back_pages.size() >= MaxReadBackPages) {
                    // The page whose writes were read longest ago makes room.
                    read_back_pages.erase(
                        std::ranges::min_element(read_back_pages, {}, &ReadBackPage::last_read));
                    it = std::ranges::lower_bound(read_back_pages, page, {}, &ReadBackPage::page);
                }
                it = read_back_pages.insert(
                    it, ReadBackPage{
                            .page = page, .last_write_frame = frame_tick + 1, .written = true});
                VideoCommon::Nx2AsyncReadback::Add(VideoCommon::Nx2AsyncReadback::g_stats.learned,
                                                   1);
            }
            it->command_list |= command_list;
            if (!it->written) {
                // Nothing new since its last read.
                continue;
            }
            if (!gpu_modified && it->reads >= EarlyAfterReads) {
                // New writes the read found in guest memory already.
                VideoCommon::Nx2AsyncReadback::Add(
                    VideoCommon::Nx2AsyncReadback::g_stats.early_served, 1);
            }
            it->written = false;
            it->unread_writes = 0;
            it->last_write_frame = 0;
            it->reads = (std::min)(static_cast<u16>(it->reads + 1), EarlyAfterReads);
            it->last_read = ++read_back_reads;
        }
    }
}

template <class P>
void BufferCache<P>::NoteReadBackWrite(DAddr device_addr, u64 size) {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (read_back_pages.empty()) {
            return;
        }
        const DAddr end = device_addr + size;
        const u64 write_frame = frame_tick + 1;
        for (auto it = std::ranges::lower_bound(read_back_pages,
                                                Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE),
                                                {}, &ReadBackPage::page);
             it != read_back_pages.end() && it->page < end; ++it) {
            it->written = true;
            if (it->last_write_frame != write_frame) {
                it->last_write_frame = write_frame;
                if (it->unread_writes < MaxUnreadWrites) {
                    ++it->unread_writes;
                } else {
                    // The guest no longer reads it after its writes.
                    it->reads = 0;
                }
            }
            if (it->reads >= EarlyAfterReads && !it->queued) {
                it->queued = true;
                early_pages.push_back(it->page);
                list_download_due |= it->command_list;
            }
        }
    }
}

template <class P>
bool BufferCache<P>::IsEarlyPage(DAddr page) const {
    const auto it = std::ranges::lower_bound(read_back_pages, page, {}, &ReadBackPage::page);
    return it != read_back_pages.end() && it->page == page && it->reads >= EarlyAfterReads;
}

template <class P>
bool BufferCache<P>::RecordEarlyDownloads() {
    namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (early_pages.empty()) {
            return false;
        }
        boost::container::small_vector<std::pair<DAddr, u64>, 16> pages;
        for (const DAddr page : early_pages) {
            const auto it = std::ranges::lower_bound(read_back_pages, page, {}, &ReadBackPage::page);
            if (it != read_back_pages.end() && it->page == page) {
                it->queued = false;
                pages.emplace_back(page, Core::DEVICE_PAGESIZE);
            }
        }
        early_pages.clear();
        list_download_due = false;
        // Bounded: past it, the reads of these pages download on demand.
        if (pending_early_downloads >= MaxPendingEarlyDownloads ||
            early_bytes_this_frame >= EarlyBytesPerFrame) {
            AsyncReadback::Add(AsyncReadback::g_stats.early_capped, 1);
            return false;
        }
        return RecordReadDownload(pages, true);
    }
    return false;
}

template <class P>
void BufferCache<P>::ClearDownload(DAddr device_addr, u64 size) {
    async_downloads.DeleteAll(device_addr, size);
    rewritten_downloads.Subtract(device_addr, size);
    if (!read_downloads.empty()) [[unlikely]] {
        // Guest memory gets newer bytes there (a CPU write, a synchronous download, an inline
        // write), or the caller landed these first (FinishReadDownloads).
        for (ReadDownload& download : read_downloads) {
            download.write_ranges.Subtract(device_addr, size);
        }
        read_download_ranges.Subtract(device_addr, size);
    }
    NoteGuestChange(device_addr, size);
    uncommitted_gpu_modified_ranges.Subtract(device_addr, size);
    ++written_flush_epoch;
    for (auto& interval_set : committed_gpu_modified_ranges) {
        interval_set.Subtract(device_addr, size);
    }
}

template <class P>
bool BufferCache<P>::DMACopy(GPUVAddr src_address, GPUVAddr dest_address, u64 amount) {
    const std::optional<DAddr> cpu_src_address = gpu_memory->GpuToCpuAddress(src_address);
    const std::optional<DAddr> cpu_dest_address = gpu_memory->GpuToCpuAddress(dest_address);
    if (!cpu_src_address || !cpu_dest_address) {
        return false;
    }
    // Separately mapped memory is not adjacent here: the caller copies page by page then.
    if (Common::Nx2TestFixes::SplitCopies() &&
        (!gpu_memory->IsContinuousRange(src_address, amount) ||
         !gpu_memory->IsContinuousRange(dest_address, amount))) {
        static std::atomic<u32> split_copies{};
        if (const u32 count = ++split_copies; std::has_single_bit(count)) {
            LOG_INFO(HW_GPU, "DMA copy {:#x} -> {:#x}+{:#x} spans separate mappings ({} so far)",
                     src_address, dest_address, amount, count);
        }
        return false;
    }
    NoteUniformWrite(*cpu_dest_address, amount);
    const bool source_dirty = IsRegionRegistered(*cpu_src_address, amount);
    const bool dest_dirty = IsRegionRegistered(*cpu_dest_address, amount);
    if (!source_dirty && !dest_dirty) {
        return false;
    }

    // Guest memory doesn't get these bytes: the reads before them must find theirs there.
    FinishReadDownloads(*cpu_dest_address, amount, VideoCommon::Nx2AsyncReadback::Landing::Gpu);
    ClearDownload(*cpu_dest_address, amount);

    BufferId buffer_a;
    BufferId buffer_b;
    do {
        channel_state->has_deleted_buffers = false;
        buffer_a = FindBuffer(*cpu_src_address, static_cast<u32>(amount), false);
        buffer_b = FindBuffer(*cpu_dest_address, static_cast<u32>(amount), false);
    } while (channel_state->has_deleted_buffers);
    auto& src_buffer = slot_buffers[buffer_a];
    auto& dest_buffer = slot_buffers[buffer_b];
    SynchronizeBuffer(src_buffer, *cpu_src_address, static_cast<u32>(amount));
    SynchronizeBuffer(dest_buffer, *cpu_dest_address, static_cast<u32>(amount));
    std::array copies{BufferCopy{
        .src_offset = src_buffer.Offset(*cpu_src_address),
        .dst_offset = dest_buffer.Offset(*cpu_dest_address),
        .size = amount,
    }};

    boost::container::small_vector<std::pair<DAddr, size_t>, 4> tmp_intervals;
    auto mirror = [&](DAddr base_address, DAddr base_address_end) {
        const u64 size = base_address_end - base_address;
        const DAddr diff = base_address - *cpu_src_address;
        const DAddr new_base_address = *cpu_dest_address + diff;
        tmp_intervals.push_back({new_base_address, size});
        QueueDownload(new_base_address, size, "DMACopy");
    };
    gpu_modified_ranges.ForEachInRange(*cpu_src_address, amount, mirror);
    // This subtraction in this order is important for overlapping copies.
    gpu_modified_ranges.Subtract(*cpu_dest_address, amount);
    ForgetRepairPages(*cpu_dest_address, amount);
    ++written_state_epoch;
    const bool has_new_downloads = tmp_intervals.size() != 0;
    for (const auto& pair : tmp_intervals) {
        gpu_modified_ranges.Add(pair.first, pair.second);
        NoteMarkedPages(pair.first, pair.second);
        NoteReadBackWrite(pair.first, pair.second);
        if (Common::Nx2TestFixes::TrapRearmFull()) {
            // The bytes are marked now: a read since QueueDownload took the trap for nothing.
            RearmReadTraps(pair.first, pair.second, "DMACopy");
        }
        if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
            Tegra::Nx2MarkGpuWritten(pair.first, pair.second);
        }
    }
    const auto& copy = copies[0];
    src_buffer.MarkUsage(copy.src_offset, copy.size);
    dest_buffer.MarkUsage(copy.dst_offset, copy.size);
    dest_buffer.content_serial = ++next_content_serial;
    runtime.CopyBuffer(dest_buffer, src_buffer, copies, true);
    if (has_new_downloads) {
        memory_tracker.MarkRegionAsGpuModified(*cpu_dest_address, amount);
        const bool should_sync = Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate();
        if (should_sync) {
            runtime.Finish();
        }
    }

    Tegra::Memory::DeviceGuestMemoryScoped<u8, Tegra::Memory::GuestMemoryFlags::UnsafeReadWrite>
        tmp(device_memory, *cpu_src_address, amount, &tmp_buffer);
    tmp.SetAddressAndSize(*cpu_dest_address, amount);
    // Guest memory written past the texture cache.
    Tegra::Nx2MarkUntrackedWrite(*cpu_dest_address, amount);
    return true;
}

template <class P>
bool BufferCache<P>::DMAClear(GPUVAddr dst_address, u64 amount, u32 value) {
    const std::optional<DAddr> cpu_dst_address = gpu_memory->GpuToCpuAddress(dst_address);
    if (!cpu_dst_address) {
        return false;
    }
    const size_t size = amount * sizeof(u32);
    if (Common::Nx2TestFixes::SplitCopies()) {
        // As in DMACopy; the caller only writes guest memory, so clear each part here.
        const u64 part = gpu_memory->MaxContinuousRange(dst_address, size) / sizeof(u32);
        if (part != 0 && part < amount) {
            const bool first = DMAClear(dst_address, part, value);
            const bool rest = DMAClear(dst_address + part * sizeof(u32), amount - part, value);
            return first || rest;
        }
    }
    NoteUniformWrite(*cpu_dst_address, size);
    const bool dest_dirty = IsRegionRegistered(*cpu_dst_address, size);
    if (!dest_dirty) {
        return false;
    }

    FinishReadDownloads(*cpu_dst_address, size, VideoCommon::Nx2AsyncReadback::Landing::Gpu);
    ClearDownload(*cpu_dst_address, size);
    gpu_modified_ranges.Subtract(*cpu_dst_address, size);
    ForgetRepairPages(*cpu_dst_address, size);
    ++written_state_epoch;

    const BufferId buffer = FindBuffer(*cpu_dst_address, static_cast<u32>(size), false);
    Buffer& dest_buffer = slot_buffers[buffer];
    const u32 offset = dest_buffer.Offset(*cpu_dst_address);
    dest_buffer.content_serial = ++next_content_serial;
    runtime.ClearBuffer(dest_buffer, offset, size, value);
    dest_buffer.MarkUsage(offset, size);
    return true;
}

template <class P>
std::pair<typename P::Buffer*, u32> BufferCache<P>::ObtainBuffer(GPUVAddr gpu_addr, u32 size,
                                                                 ObtainBufferSynchronize sync_info,
                                                                 ObtainBufferOperation post_op) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (!device_addr) {
        return {&slot_buffers[NULL_BUFFER_ID], 0};
    }
    return ObtainCPUBuffer(*device_addr, size, sync_info, post_op);
}

template <class P>
std::pair<typename P::Buffer*, u32> BufferCache<P>::ObtainCPUBuffer(
    DAddr device_addr, u32 size, ObtainBufferSynchronize sync_info, ObtainBufferOperation post_op) {
    const BufferId buffer_id = FindBuffer(device_addr, size, false);
    Buffer& buffer = slot_buffers[buffer_id];

    // synchronize op
    switch (sync_info) {
    case ObtainBufferSynchronize::FullSynchronize:
        SynchronizeBuffer(buffer, device_addr, size);
        break;
    default:
        break;
    }

    switch (post_op) {
    case ObtainBufferOperation::MarkAsWritten:
        MarkWrittenBuffer(buffer_id, device_addr, size);
        break;
    case ObtainBufferOperation::DiscardWrite: {
        FinishReadDownloads(device_addr, size, VideoCommon::Nx2AsyncReadback::Landing::Gpu);
        ClearDownload(device_addr, size);
        gpu_modified_ranges.Subtract(device_addr, size);
        ForgetRepairPages(device_addr, size);
        ++written_state_epoch;
        break;
    }
    case ObtainBufferOperation::MarkQuery:
        // Buffers gathered from these bytes are copied again.
        buffer.content_serial = ++next_content_serial;
        ForgetRepairPages(device_addr, size);
        if (Common::Nx2TestFixes::BufferRepair()) [[unlikely]] {
            buffer_repair.NoteReports(device_addr, size);
        }
        break;
    default:
        break;
    }
    // The caller's GPU work (DMA buffer/image copies, indirect dispatches, query writes) uses
    // these bytes: unmarked, a later upload to them in the same command buffer was reordered in
    // front of that work.
    buffer.MarkUsage(buffer.Offset(device_addr), size);

    return {&buffer, buffer.Offset(device_addr)};
}

template <class P>
void BufferCache<P>::BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr,
                                               u32 size) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (const int skip = Nx2UboBindSkip(); skip != 0) {
        static u64 binds{};
        static u64 kept{};
        if ((++binds & ((u64{1} << 22) - 1)) == 0) {
            LOG_INFO(HW_GPU, "Uniform buffer binds: {} of {} to the binding already resolved",
                     kept, binds);
        }
        if (!device_addr) {
            channel_state->uniform_buffers[stage][index] = NULL_BINDING;
            return;
        }
        // Kept only where UpdateUniformBuffers' FindBuffer would find that buffer: page_table
        // still names it (live, registered there) and it holds the range; it may wait with the
        // accurate GPU fence, so not then. Not with persistent bindings (OpenGL), which
        // UpdateUniformBuffers marks dirty for the bind.
        if constexpr (!HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            const Binding& current = channel_state->uniform_buffers[stage][index];
            if (current.device_addr == *device_addr && current.size == size &&
                current.buffer_id && current.buffer_id != NULL_BUFFER_ID &&
                page_table[*device_addr >> CACHING_PAGEBITS] == current.buffer_id &&
                slot_buffers[current.buffer_id].IsInBounds(*device_addr, size) &&
                !fence_accurate) {
                ++kept;
                if (skip != 2) {
                    return;
                }
            }
        }
    }
    const Binding binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = BufferId{},
    };
    channel_state->uniform_buffers[stage][index] = binding;
}

template <class P>
void BufferCache<P>::DisableGraphicsUniformBuffer(size_t stage, u32 index) {
    channel_state->uniform_buffers[stage][index] = NULL_BINDING;
}

template <class P>
void BufferCache<P>::UpdateGraphicsBuffers(bool is_indexed) {
    do {
        channel_state->has_deleted_buffers = false;
        DoUpdateGraphicsBuffers(is_indexed);
    } while (channel_state->has_deleted_buffers);
}

template <class P>
bool BufferCache<P>::UpdateGeometryBuffers(bool is_indexed) {
    bool deleted = false;
    do {
        channel_state->has_deleted_buffers = false;
        if (is_indexed) {
            UpdateIndexBuffer();
        }
        UpdateVertexBuffers();
        if (current_draw_indirect) {
            UpdateDrawIndirect();
        }
        deleted |= channel_state->has_deleted_buffers;
    } while (channel_state->has_deleted_buffers);
    return !deleted;
}

template <class P>
void BufferCache<P>::UpdateComputeBuffers() {
    do {
        channel_state->has_deleted_buffers = false;
        DoUpdateComputeBuffers();
    } while (channel_state->has_deleted_buffers);
}

template <class P>
void BufferCache<P>::BindHostGeometryBuffers(bool is_indexed) {
    if (is_indexed) {
        Nx2Profile::FineScope scope{Nx2Profile::Zone::IndexBind};
        BindHostIndexBuffer();
    } else if constexpr (!HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        const auto& draw_state = maxwell3d->draw_manager.draw_state;
        if (draw_state.topology == Maxwell::PrimitiveTopology::Quads ||
            draw_state.topology == Maxwell::PrimitiveTopology::QuadStrip) {
            runtime.BindQuadIndexBuffer(draw_state.topology, draw_state.vertex_buffer.first,
                                        draw_state.vertex_buffer.count);
        }
    }
    {
        Nx2Profile::FineScope scope{Nx2Profile::Zone::VertexBind};
        BindHostVertexBuffers();
    }
    BindHostTransformFeedbackBuffers();
    if (current_draw_indirect) {
        BindHostDrawIndirectBuffers();
    }
}

template <class P>
void BufferCache<P>::BindHostStageBuffers(size_t stage) {
    BindHostGraphicsUniformBuffers(stage);
    BindHostGraphicsStorageBuffers(stage);
    BindHostGraphicsTextureBuffers(stage);
}

template <class P>
void BufferCache<P>::BindHostComputeBuffers() {
    {
        Nx2Profile::FineScope scope{Nx2Profile::Zone::ComputeUniformBind};
        BindHostComputeUniformBuffers();
    }
    {
        Nx2Profile::FineScope scope{Nx2Profile::Zone::ComputeStorageBind};
        BindHostComputeStorageBuffers();
    }
    BindHostComputeTextureBuffers();
    if (any_buffer_uploaded) {
        runtime.PostCopyBarrier();
        any_buffer_uploaded = false;
    }
}

template <class P>
void BufferCache<P>::SetUniformBuffersState(const std::array<u32, NUM_STAGES>& mask,
                                            const UniformBufferSizes* sizes) {
    if (channel_state->enabled_uniform_buffer_masks != mask) {
        channel_state->fast_bound_uniform_buffers.fill(0);
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers.fill(~u32{0});
            channel_state->uniform_buffer_binding_sizes.fill({});
        }
    }
    channel_state->enabled_uniform_buffer_masks = mask;
    channel_state->uniform_buffer_sizes = sizes;
}

template <class P>
void BufferCache<P>::SetComputeUniformBufferState(u32 mask,
                                                  const ComputeUniformBufferSizes* sizes) {
    channel_state->enabled_compute_uniform_buffer_mask = mask;
    channel_state->compute_uniform_buffer_sizes = sizes;
}

template <class P>
void BufferCache<P>::UnbindGraphicsStorageBuffers(size_t stage) {
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers()) {
            channel_state->total_graphics_storage_buffers -=
                static_cast<u32>(std::popcount(channel_state->enabled_storage_buffers[stage]));
        }
    }
    channel_state->enabled_storage_buffers[stage] = 0;
    channel_state->written_storage_buffers[stage] = 0;
    channel_state->storage_resolved[stage].valid = false;
}

template <class P>
bool BufferCache<P>::BindGraphicsStorageBuffer(size_t stage, size_t ssbo_index, u32 cbuf_index,
                                               u32 cbuf_offset, bool is_written,
                                               u32 indirect_offset, u32* capture) {
    const auto& cbufs = maxwell3d->state.shader_stages[stage];
    const GPUVAddr ssbo_addr = cbufs.const_buffers[cbuf_index].address + cbuf_offset;
    const bool already_enabled =
        ((channel_state->enabled_storage_buffers[stage] >> ssbo_index) & 1U) != 0;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            const u32 max_bindings = runtime.GetMaxDynamicStorageBuffers();
            if (channel_state->total_graphics_storage_buffers >= max_bindings) {
                if (capture) {
                    gpu_memory->ReadWordsUnsafe(ssbo_addr, capture, 4);
                }
                LOG_WARNING(HW_GPU,
                            "Skipping graphics storage buffer {} due to driver limit {}",
                            ssbo_index, max_bindings);
                return false;
            }
        }
    }
    channel_state->enabled_storage_buffers[stage] |= 1U << ssbo_index;
    channel_state->written_storage_buffers[stage] |= (is_written ? 1U : 0U) << ssbo_index;
    channel_state->storage_resolved[stage].valid = false;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            ++channel_state->total_graphics_storage_buffers;
        }
    }

    channel_state->storage_buffers[stage][ssbo_index] =
        indirect_offset != ~0U
            ? IndirectStorageBufferBinding(ssbo_addr, indirect_offset, cbuf_index, is_written, capture)
            : StorageBufferBinding(ssbo_addr, cbuf_index, is_written, false, capture);
    return (channel_state->storage_buffers[stage][ssbo_index].buffer_id != NULL_BUFFER_ID);
}

template <class P>
void BufferCache<P>::UnbindGraphicsTextureBuffers(size_t stage) {
    channel_state->enabled_texture_buffers[stage] = 0;
    channel_state->written_texture_buffers[stage] = 0;
    channel_state->image_texture_buffers[stage] = 0;
}

template <class P>
void BufferCache<P>::BindGraphicsTextureBuffer(size_t stage, size_t tbo_index, GPUVAddr gpu_addr,
                                               u32 size, PixelFormat format, bool is_written,
                                               bool is_image) {
    channel_state->enabled_texture_buffers[stage] |= 1U << tbo_index;
    channel_state->written_texture_buffers[stage] |= (is_written ? 1U : 0U) << tbo_index;
    if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
        channel_state->image_texture_buffers[stage] |= (is_image ? 1U : 0U) << tbo_index;
    }
    channel_state->texture_buffers[stage][tbo_index] =
        GetTextureBufferBinding(gpu_addr, size, format);
}

template <class P>
void BufferCache<P>::BindComputeStorageBuffers(
    std::span<const Shader::StorageBufferDescriptor> descriptors,
    const ComputeStorageLayout& layout) {
    static_assert(NUM_STORAGE_BUFFERS == 32 && Tegra::Engines::KeplerCompute::NumConstBuffers == 8);
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        const auto& launch = kepler_compute->launch_description;
        if (fast_storage && gpu_memory->UsesNativeTiling() &&
            layout.CanBind(launch.const_buffer_enable_mask.Value(),
                           runtime.ShouldLimitDynamicStorageBuffers())) {
            channel_state->enabled_compute_storage_buffers = layout.enabled;
            channel_state->written_compute_storage_buffers = layout.written;
            channel_state->image_compute_texture_buffers = 0;
            size_t slot = 0;
            for (const auto& desc : descriptors) {
                const auto& cbuf = launch.const_buffer_config[desc.cbuf_index];
                const GPUVAddr ssbo_addr = cbuf.Address() + desc.cbuf_offset;
                channel_state->compute_storage_buffers[slot++] =
                    desc.indirect_offset != ~0U
                        ? IndirectStorageBufferBinding(ssbo_addr, desc.indirect_offset,
                                                       desc.cbuf_index, desc.is_written)
                        : StorageBufferBinding(ssbo_addr, desc.cbuf_index, desc.is_written, true,
                                               nullptr);
            }
            Nx2Profile::Add(Nx2Profile::Counter::ComputeLayouts, 1);
            return;
        }
    }
    UnbindComputeStorageBuffers();
    size_t slot = 0;
    for (const auto& desc : descriptors) {
        ASSERT(desc.count == 1);
        BindComputeStorageBuffer(slot++, desc.cbuf_index, desc.cbuf_offset, desc.is_written,
                                 desc.indirect_offset);
    }
}

template <class P>
void BufferCache<P>::UnbindComputeStorageBuffers() {
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers()) {
            channel_state->total_compute_storage_buffers -=
                static_cast<u32>(std::popcount(channel_state->enabled_compute_storage_buffers));
        }
    }
    channel_state->enabled_compute_storage_buffers = 0;
    channel_state->written_compute_storage_buffers = 0;
    channel_state->image_compute_texture_buffers = 0;
}

template <class P>
void BufferCache<P>::BindComputeStorageBuffer(size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                              bool is_written, u32 indirect_offset) {
    if (ssbo_index >= channel_state->compute_storage_buffers.size()) [[unlikely]] {
        LOG_ERROR(HW_GPU, "Storage buffer index {} exceeds maximum storage buffer count",
                  ssbo_index);
        return;
    }
    const bool already_enabled =
        ((channel_state->enabled_compute_storage_buffers >> ssbo_index) & 1U) != 0;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            const u32 max_bindings = runtime.GetMaxDynamicStorageBuffers();
            if (channel_state->total_compute_storage_buffers >= max_bindings) {
                LOG_WARNING(HW_GPU,
                            "Skipping compute storage buffer {} due to driver limit {}",
                            ssbo_index, max_bindings);
                return;
            }
        }
    }
    channel_state->enabled_compute_storage_buffers |= 1U << ssbo_index;
    channel_state->written_compute_storage_buffers |= (is_written ? 1U : 0U) << ssbo_index;
    if constexpr (requires { runtime.ShouldLimitDynamicStorageBuffers(); }) {
        if (runtime.ShouldLimitDynamicStorageBuffers() && !already_enabled) {
            ++channel_state->total_compute_storage_buffers;
        }
    }

    const auto& launch_desc = kepler_compute->launch_description;
    if (cbuf_index >= launch_desc.const_buffer_config.size() ||
        ((launch_desc.const_buffer_enable_mask >> cbuf_index) & 1) == 0) {
        LOG_WARNING(HW_GPU, "Skipped binding SSBO: cbuf index {} is not enabled", cbuf_index);
        return;
    }
    ASSERT(((launch_desc.const_buffer_enable_mask >> cbuf_index) & 1) != 0);

    const auto& cbufs = launch_desc.const_buffer_config;
    const GPUVAddr ssbo_addr = cbufs[cbuf_index].Address() + cbuf_offset;
    channel_state->compute_storage_buffers[ssbo_index] =
        indirect_offset != ~0U
            ? IndirectStorageBufferBinding(ssbo_addr, indirect_offset, cbuf_index, is_written)
            : StorageBufferBinding(ssbo_addr, cbuf_index, is_written, true, nullptr);
}

template <class P>
void BufferCache<P>::UnbindComputeTextureBuffers() {
    channel_state->enabled_compute_texture_buffers = 0;
    channel_state->written_compute_texture_buffers = 0;
    channel_state->image_compute_texture_buffers = 0;
}

template <class P>
void BufferCache<P>::BindComputeTextureBuffer(size_t tbo_index, GPUVAddr gpu_addr, u32 size,
                                              PixelFormat format, bool is_written, bool is_image) {
    if (tbo_index >= channel_state->compute_texture_buffers.size()) [[unlikely]] {
        LOG_ERROR(HW_GPU, "Texture buffer index {} exceeds maximum texture buffer count",
                  tbo_index);
        return;
    }
    channel_state->enabled_compute_texture_buffers |= 1U << tbo_index;
    channel_state->written_compute_texture_buffers |= (is_written ? 1U : 0U) << tbo_index;
    if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
        channel_state->image_compute_texture_buffers |= (is_image ? 1U : 0U) << tbo_index;
    }
    channel_state->compute_texture_buffers[tbo_index] =
        GetTextureBufferBinding(gpu_addr, size, format);
}

template <class P>
void BufferCache<P>::FlushCachedWrites() {
    memory_tracker.FlushCachedWrites();
}

template <class P>
bool BufferCache<P>::HasUncommittedFlushes() const noexcept {
    return !uncommitted_gpu_modified_ranges.Empty() || !committed_gpu_modified_ranges.empty();
}

template <class P>
void BufferCache<P>::AccumulateFlushes() {
    if (uncommitted_gpu_modified_ranges.Empty()) {
        return;
    }
    committed_gpu_modified_ranges.emplace_back(std::move(uncommitted_gpu_modified_ranges));
    ++written_flush_epoch;
}

template <class P>
bool BufferCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return (!async_buffers.empty() && async_buffers.front().has_value());
}

template <class P>
void BufferCache<P>::CommitAsyncFlushesHigh() {
    AccumulateFlushes();
    deferred_copy_back_sets = 0;

    if (committed_gpu_modified_ranges.empty()) {
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }

    auto it = committed_gpu_modified_ranges.begin();
    while (it != committed_gpu_modified_ranges.end()) {
        auto& current_intervals = *it;
        auto next_it = std::next(it);
        while (next_it != committed_gpu_modified_ranges.end()) {
            next_it->ForEach([&current_intervals](DAddr start, DAddr end) {
                current_intervals.Subtract(start, end - start);
            });
            next_it++;
        }
        it++;
    }

    boost::container::small_vector<std::pair<BufferCopy, BufferId>, 16> downloads;
    u64 total_size_bytes = 0;
    u64 largest_copy = 0;
    for (const auto& range_set : committed_gpu_modified_ranges) {
        range_set.ForEach([&](DAddr interval_lower, DAddr interval_upper) {
            const std::size_t size = interval_upper - interval_lower;
            const DAddr device_addr = interval_lower;
            ForEachBufferInRange(device_addr, size, [&](BufferId buffer_id, Buffer& buffer) {
                const DAddr buffer_start = buffer.CpuAddr();
                const DAddr buffer_end = buffer_start + buffer.SizeBytes();
                const DAddr new_start = (std::max)(buffer_start, device_addr);
                const DAddr new_end = (std::min)(buffer_end, device_addr + size);
                memory_tracker.ForEachDownloadRange(
                    new_start, new_end - new_start, false,
                    [&](u64 device_addr_out, u64 range_size) {
                        const DAddr buffer_addr = buffer.CpuAddr();
                        const auto add_download = [&](DAddr start, DAddr end) {
                            const u64 new_offset = start - buffer_addr;
                            const u64 new_size = end - start;
                            downloads.push_back({
                                BufferCopy{
                                    .src_offset = new_offset,
                                    .dst_offset = total_size_bytes,
                                    .size = new_size,
                                },
                                buffer_id,
                            });
                            // Align up to avoid cache conflicts
                            constexpr u64 align = 64ULL;
                            constexpr u64 mask = ~(align - 1ULL);
                            total_size_bytes += (new_size + align - 1) & mask;
                            largest_copy = (std::max)(largest_copy, new_size);
                        };

                        gpu_modified_ranges.ForEachInRange(device_addr_out, range_size,
                                                           add_download);
                    });
            });
        });
    }
    committed_gpu_modified_ranges.clear();
    if (downloads.empty()) {
        async_buffers.emplace_back(std::optional<Async_Buffer>{});
        return;
    }
    Nx2Profile::Add(Nx2Profile::Counter::DownloadBytes, total_size_bytes);
    Nx2Profile::Add(Nx2Profile::Counter::DownloadCopies, downloads.size());
    if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
        Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::BufferDownloads, downloads.size());
        Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::BufferDownloadBytes,
                                 total_size_bytes);
    }
    auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes, true);
    boost::container::small_vector<BufferCopy, 16> normalized_copies;
    normalized_copies.reserve(downloads.size());
    boost::container::small_vector<BufferCopy, 16> batch_copies;
    runtime.PreCopyBarrier();
    const size_t num_downloads = downloads.size();
    for (size_t i = 0; i < num_downloads;) {
        const BufferId buffer_id = downloads[i].second;
        Buffer& buffer = slot_buffers[buffer_id];
        const DAddr buffer_cpu_addr = buffer.CpuAddr();
        batch_copies.clear();
        while (i < num_downloads && downloads[i].second == buffer_id) {
            BufferCopy copy = downloads[i].first;
            copy.dst_offset += download_staging.offset;
            BufferCopy second_copy{copy};
            second_copy.src_offset = static_cast<size_t>(buffer_cpu_addr) + copy.src_offset;
            const DAddr orig_device_addr = static_cast<DAddr>(second_copy.src_offset);
            if (Nx2Profile::Enabled()) {
                u64 on_dma_pages = 0;
                const auto& pages = Nx2Profile::DmaReadPages();
                for (DAddr page = orig_device_addr >> 12;
                     page <= (orig_device_addr + copy.size - 1) >> 12; ++page) {
                    if (pages.contains(page)) {
                        const DAddr begin = (std::max)(orig_device_addr, page << 12);
                        const DAddr end =
                            (std::min)(orig_device_addr + copy.size, (page + 1) << 12);
                        on_dma_pages += end - begin;
                    }
                }
                Nx2Profile::Add(Nx2Profile::Counter::DownloadBytesOnDmaPages, on_dma_pages);
            }
            async_downloads.Add(orig_device_addr, copy.size);
            rewritten_downloads.Subtract(orig_device_addr, copy.size);
            buffer.MarkUsage(copy.src_offset, copy.size);
            batch_copies.push_back(copy);
            normalized_copies.push_back(second_copy);
            ++i;
        }
        runtime.CopyBuffer(download_staging.buffer, buffer, batch_copies, false);
    }
    runtime.PostCopyBarrier();
    pending_downloads.emplace_back(std::move(normalized_copies));
    pending_download_read_seqs.push_back(read_download_seq);
    async_buffers.emplace_back(download_staging);
}

template <class P>
void BufferCache<P>::CommitAsyncFlushes() {
    CommitAsyncFlushesHigh();
}

template <class P>
void BufferCache<P>::PopAsyncFlushes() {
    if (PopAsyncFlushesBatch(1)) {
        NotifyCopyBackWaiters();
    }
}

template <class P>
Common::RangeSet<DAddr> BufferCache<P>::PendingCpuWrites(DAddr begin, DAddr end) {
    Common::RangeSet<DAddr> writes;
    if (Common::Nx2TestFixes::CopybackGuard() && VideoCore::g_pending_cpu_writes != nullptr) {
        VideoCore::g_pending_cpu_writes(VideoCore::g_pending_cpu_writes_context,
                                        [&](DAddr addr, u64 size) {
                                            if (addr < end && addr + size > begin) {
                                                writes.Add(addr, size);
                                            }
                                        });
    }
    return writes;
}

template <class P>
template <typename Func>
void BufferCache<P>::ForEachOutside(const Common::RangeSet<DAddr>& excluded, DAddr start,
                                    DAddr end, Func&& func) {
    DAddr next = start;
    excluded.ForEachInRange(start, end - start, [&](DAddr lower, DAddr upper) {
        if (lower > next) {
            func(next, lower);
        }
        next = (std::max)(next, upper);
    });
    if (next < end) {
        func(next, end);
    }
}

template <class P>
void BufferCache<P>::NoteMarkedPages(DAddr device_addr, u64 size) {
    if (!Common::Nx2PageTrail::Enabled()) [[likely]] {
        return;
    }
    for (DAddr start = device_addr; start < device_addr + size;) {
        const DAddr end = (std::min)(device_addr + size,
                                     Common::AlignDown(start, DEVICE_PAGESIZE) + DEVICE_PAGESIZE);
        if (const u8* const host = device_memory.template GetPointer<u8>(start)) {
            Common::Nx2PageTrail::NoteMark(host, end - start);
        }
        start = end;
    }
}

template <class P>
void BufferCache<P>::CheckLanding(DAddr device_addr, const u8* bytes, u64 size) {
    if (!Common::Nx2PageTrail::Enabled()) [[likely]] {
        return;
    }
    for (DAddr start = device_addr; start < device_addr + size;) {
        const DAddr end = (std::min)(device_addr + size,
                                     Common::AlignDown(start, DEVICE_PAGESIZE) + DEVICE_PAGESIZE);
        const u8* const host = device_memory.template GetPointer<u8>(start);
        const auto found = host != nullptr ? Common::Nx2PageTrail::FindOverwrite(
                                                 host, bytes + (start - device_addr), end - start)
                                           : std::nullopt;
        if (found) {
            static std::atomic<u64> count{};
            if (const u64 number = ++count; number <= 64 || std::has_single_bit(number)) {
                LOG_ERROR(HW_GPU,
                          "Old GPU {} over newer guest data at {:#x}+{:#x} ({}): the guest wrote it "
                          "{} us ago, the GPU {} ({} so far); page: {}",
                          found->zeros ? "zeros" : "data",
                          Common::AlignDown(start, DEVICE_PAGESIZE) + found->first, found->size,
                          found->name, found->guest_us,
                          found->mark_us ? fmt::format("{} us ago", *found->mark_us) : "unknown",
                          number, Common::Nx2PageTrail::Describe(host));
            }
        }
        start = end;
    }
}

template <class P>
void BufferCache<P>::LandBytes(const Common::RangeSet<DAddr>& cpu_written, DAddr start, DAddr end,
                               const u8* bytes) {
    u64 kept = end - start;
    ForEachOutside(cpu_written, start, end, [&](DAddr lower, DAddr upper) {
        CheckLanding(lower, bytes + (lower - start), upper - lower);
        device_memory.WriteBlockUnsafe(lower, bytes + (lower - start), upper - lower);
        kept -= upper - lower;
    });
    if (kept != 0) {
        VideoCommon::Nx2AsyncReadback::Add(VideoCommon::Nx2AsyncReadback::g_stats.copy_back_kept,
                                           kept);
    }
}

template <class P>
bool BufferCache<P>::PopAsyncFlushesBatch(size_t count) {
    if (count == 0 || async_buffers.empty()) {
        return false;
    }
    const Common::Nx2PageTrail::ReadBackScope read_back{"fence copy back"};
    // EDEN_NX2_REACTIVE_STATS: the parts' times
    const bool stats = Common::Nx2Reactive::StatsEnabled();
    const bool disarm_traps = ReadTrapsActive() && Nx2Reactive::TrapPopDisarm();
    bool any_written = false;
    bool any_unmodified = false;
    bool any_popped = false;
    u64 total_copies = 0;
    u64 read_downloads_ns = 0;
    u64 write_ns = 0;
    u64 disarm_ns = 0;

    for (size_t i = 0; i < count && !async_buffers.empty(); ++i) {
        if (!async_buffers.front().has_value()) {
            async_buffers.pop_front();
            continue;
        }
        any_popped = true;
        s64 part_ns = stats ? Common::Nx2Reactive::NowNs() : 0;
        const auto add_part = [&](u64& acc) {
            if (stats) {
                const s64 now = Common::Nx2Reactive::NowNs();
                acc += static_cast<u64>(now - part_ns);
                part_ns = now;
            }
        };
        // Read downloads recorded before this copy back are older: they land first. Its fence has
        // signalled, so their copies have run.
        const u64 read_seq = pending_download_read_seqs.front();
        pending_download_read_seqs.pop_front();
        if (!read_downloads.empty()) {
            WriteReadDownloads(read_seq, VideoCommon::Nx2AsyncReadback::Landing::Fence);
        }
        add_part(read_downloads_ns);
        auto& downloads = pending_downloads.front();
        auto& async_buffer = async_buffers.front();
        u8* base = async_buffer->mapped_span.data();
        const size_t base_offset = async_buffer->offset;
        DAddr lowest = ~DAddr{0};
        DAddr highest = 0;
        for (const auto& copy : downloads) {
            const DAddr device_addr = static_cast<DAddr>(copy.src_offset);
            lowest = (std::min)(lowest, device_addr);
            highest = (std::max)(highest, device_addr + copy.size);
        }
        // Published before the collected writes are looked at (DownloadLanding).
        VideoCore::DownloadLanding landing{lowest, highest};
        const Common::RangeSet<DAddr> cpu_written = PendingCpuWrites(lowest, highest);
        for (const auto& copy : downloads) {
            const DAddr device_addr = static_cast<DAddr>(copy.src_offset);
            const u64 dst_offset = copy.dst_offset - base_offset;
            const u8* read_mapped_memory = base + dst_offset;
            async_downloads.ForEachInRangeAndSubtract(
                device_addr, copy.size,
                [&](DAddr start, DAddr end) {
                    Tegra::Nx2MarkUntrackedWritePages(start, end - start);
                    LandBytes(cpu_written, start, end, &read_mapped_memory[start - device_addr]);
                    any_written = true;
                },
                [&](DAddr start, DAddr end) {
                    // What a pending guest write kept is still only in the buffer.
                    ForEachOutside(rewritten_downloads, start, end, [&](DAddr from, DAddr to) {
                        ForEachOutside(cpu_written, from, to, [&](DAddr lower, DAddr upper) {
                            gpu_modified_ranges.Subtract(lower, upper - lower);
                        });
                    });
                    rewritten_downloads.Subtract(start, end - start);
                    any_unmodified = true;
                });
        }
        total_copies += downloads.size();
        add_part(write_ns);
        if (disarm_traps) {
            for (const auto& copy : downloads) {
                DisarmCopiedReadTraps(static_cast<DAddr>(copy.src_offset), copy.size);
            }
            add_part(disarm_ns);
        }
        async_buffers_death_ring.emplace_back(*async_buffer);
        async_buffers.pop_front();
        pending_downloads.pop_front();
    }
    if (any_written) {
        Common::Nx2SyncSerial::Bump();
    }
    if (any_unmodified) {
        ++written_state_epoch;
    }
    if (stats && any_popped) {
        using Common::Nx2Reactive::Counter;
        Common::Nx2Reactive::Add(Counter::PopReadDownloadsNs, read_downloads_ns);
        Common::Nx2Reactive::Add(Counter::PopWriteNs, write_ns);
        Common::Nx2Reactive::Add(Counter::PopCopies, total_copies);
        if (disarm_ns != 0) {
            Common::Nx2Reactive::Add(Counter::PopDisarmNs, disarm_ns);
        }
    }
    return any_popped && copy_back_waiters != 0;
}

template <class P>
void BufferCache<P>::PopAsyncBuffers() {
    if (PopAsyncFlushesBatch(1)) {
        NotifyCopyBackWaiters();
    }
}

template <class P>
void BufferCache<P>::ReportTrapSet(TrapSetIssue issue, const char* where, DAddr addr, u64 size,
                                  DAddr lower, DAddr upper) {
    static std::array<std::atomic<u64>, 3> counts{};
    const u64 n = counts[static_cast<size_t>(issue)].fetch_add(1, std::memory_order_relaxed) + 1;
    if (n > 16 && !std::has_single_bit(n)) {
        return;
    }
    switch (issue) {
    case TrapSetIssue::NoLock:
        LOG_WARNING(HW_GPU, "Trap set check: {} changed the read trap set without the lock ({})",
                    where, n);
        break;
    case TrapSetIssue::OddRange:
        LOG_WARNING(HW_GPU, "Trap set check: {} armed {:#x}+{:#x} ({})", where, addr, size, n);
        break;
    case TrapSetIssue::PieceOutside: {
        // The set's pieces near the range, read in order without ForEachInRange.
        std::string nearby;
        size_t pieces = 0;
        read_trapped_ranges.ForEach([&](DAddr piece_lower, DAddr piece_upper) {
            ++pieces;
            if (piece_upper + 16_MiB >= addr && piece_lower <= addr + size + 16_MiB &&
                nearby.size() < 600) {
                nearby += fmt::format(" [{:#x},{:#x})", piece_lower, piece_upper);
            }
        });
        LOG_WARNING(HW_GPU,
                    "Trap set check: {}: asked for [{:#x},{:#x}), got [{:#x},{:#x}) ({}); {} "
                    "pieces, near:{}",
                    where, addr, addr + size, lower, upper, n, pieces, nearby);
        break;
    }
    }
}

template <class P>
void BufferCache<P>::DisarmCopiedReadTraps(DAddr addr, u64 size) {
    const DAddr begin = Common::AlignDown(addr, Core::DEVICE_PAGESIZE);
    const DAddr end = Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE);
    boost::container::small_vector<std::pair<DAddr, DAddr>, 4> runs;
    CheckTrapSetLock("DisarmCopiedReadTraps");
    read_trapped_ranges.ForEachInRange(begin, end - begin, [&](DAddr lower, DAddr upper) {
        for (DAddr page = lower; page < upper; page += Core::DEVICE_PAGESIZE) {
            // A GPU write since this copy was committed keeps its trap.
            if (IsRegionGpuModified(page, Core::DEVICE_PAGESIZE)) {
                continue;
            }
            if (!runs.empty() && runs.back().second == page) {
                runs.back().second = page + Core::DEVICE_PAGESIZE;
            } else {
                runs.emplace_back(page, page + Core::DEVICE_PAGESIZE);
            }
        }
    });
    u64 pages = 0;
    for (const auto& [run_begin, run_end] : runs) {
        device_memory.DisarmReadTraps(run_begin, run_end - run_begin);
        read_trapped_ranges.Subtract(run_begin, run_end - run_begin);
        pages += (run_end - run_begin) / Core::DEVICE_PAGESIZE;
    }
    if (pages != 0) {
        ++written_state_epoch;
        if (Common::Nx2Reactive::StatsEnabled()) {
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::TrapsDisarmedAtCopyBack, pages);
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::PopDisarmRuns, runs.size());
        }
    }
}

template <class P>
bool BufferCache<P>::CopyBackCovers(DAddr addr, u64 size) const {
    u64 modified = 0;
    u64 covered = 0;
    gpu_modified_ranges.ForEachInRange(addr, size, [&](DAddr start, DAddr end) {
        modified += end - start;
        async_downloads.ForEachInRange(
            start, end - start, [&](DAddr lower, DAddr upper, s32) { covered += upper - lower; });
    });
    return modified != 0 && covered >= modified;
}

template <class P>
bool BufferCache<P>::WaitForCopyBack(std::unique_lock<Common::SpinRecursiveMutex>& lock,
                                     DAddr addr, u64 size, std::chrono::microseconds timeout,
                                     bool* timed_out) {
    if (!Nx2Reactive::CopyBackWait() || !CopyBackCovers(addr, size)) {
        return !IsRegionGpuModified(addr, size);
    }
    // The fence thread lands copies as the host GPU finishes them; past the timeout, a sync
    // flush (or, out of the read trap budget, nothing).
    const bool stats = Common::Nx2Reactive::StatsEnabled();
    const s64 start_ns = stats ? Common::Nx2Reactive::NowNs() : 0;
    ++copy_back_waiters;
    const bool landed = [&] {
        SCOPE_EXIT {
            --copy_back_waiters;
        };
        return copy_back_cv.wait_for(lock, timeout, [&] { return !CopyBackCovers(addr, size); });
    }();
    const bool fresh = !IsRegionGpuModified(addr, size);
    if (stats) [[unlikely]] {
        using Common::Nx2Reactive::Counter;
        Common::Nx2Reactive::Add(Counter::CopyBackWaits, 1);
        Common::Nx2Reactive::Add(Counter::CopyBackWaitUs,
                                 Common::Nx2Reactive::MicrosecondsSince(start_ns));
        if (!landed || !fresh) {
            Common::Nx2Reactive::Add(Counter::CopyBackWaitMisses, 1);
        }
    }
    if (timed_out != nullptr) {
        *timed_out = !landed;
    }
    return fresh;
}

template <class P>
bool BufferCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    // One lookup instead of visiting every range inside (~4% of the GPU thread for title 1's
    // inline uploads once GPU-written ranges are no longer cleared by downloads).
    if (gpu_modified_ranges.Mode() != 0) {
        const auto& stats = gpu_modified_ranges.GetStats();
        if ((stats.queries & ((u64{1} << 20) - 1)) == 0 && stats.queries != 0) {
            LOG_INFO(HW_GPU,
                     "GPU-written ranges: {} ranges; {} queries, {} answered by the summary, {} "
                     "let through to nothing; {} adds, {} subtracts ({} answered by the summary); "
                     "{} disagreements",
                     gpu_modified_ranges.Count(), stats.queries, stats.query_misses,
                     stats.false_positives, stats.adds, stats.subtracts, stats.subtract_misses,
                     stats.mismatches);
        }
        if (stats.mismatches != 0) {
            static bool reported = false;
            if (!reported) {
                reported = true;
                LOG_ERROR(HW_GPU, "EDEN_NX2_GPU_WRITTEN_FILTER: the summary missed a range");
            }
        }
    }
    return gpu_modified_ranges.Intersects(addr, size);
}

template <class P>
bool BufferCache<P>::IsRegionFullyGpuModified(DAddr addr, size_t size) const {
    size_t covered = 0;
    gpu_modified_ranges.ForEachInRange(addr, size,
                                       [&](DAddr start, DAddr end) { covered += end - start; });
    return covered >= size;
}

template <class P>
bool BufferCache<P>::ComputeWritesHoldGpuData() const {
    bool holds = true;
    const auto check = [&](const Binding& binding) {
        if (binding.size == 0) {
            return;
        }
        // A binding over several device ranges has no single range to ask about.
        holds &= binding.segment_count < 2 &&
                 IsRegionFullyGpuModified(binding.device_addr, binding.size);
    };
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers &
                          channel_state->written_compute_storage_buffers,
                      [&](u32 index) { check(channel_state->compute_storage_buffers[index]); });
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers &
                          channel_state->written_compute_texture_buffers,
                      [&](u32 index) { check(channel_state->compute_texture_buffers[index]); });
    return holds;
}

template <class P>
bool BufferCache<P>::NoteCpuRead(DAddr addr, size_t size) {
    if (AsyncBufferDownloads()) {
        return false;
    }
    if (no_copy_back) [[unlikely]] {
        return false;
    }
    if (EffectiveReadLatchAge() != 0) {
        read_page_ages.Note(addr, size, frame_tick);
    }
    size_t covered = 0;
    cpu_read_ranges.ForEachInRange(addr, size,
                                   [&](DAddr start, DAddr end) { covered += end - start; });
    if (covered >= size) {
        return false;
    }
    cpu_read_ranges.Add(addr, size);
    cpu_read_bitmap.SetPages(addr, size);
    ++written_state_epoch;
    if (Nx2Profile::Enabled()) {
        static u64 noted{};
        if ((++noted & 255) == 1) {
            LOG_INFO(HW_GPU, "CPU-read buffer pages noted: {} (latest {:#x})", noted, addr);
        }
    }
    return true;
}

template <class P>
void BufferCache<P>::AgeCpuReads() {
    const u64 age = EffectiveReadLatchAge();
    if (age == 0) {
        return;
    }
    const bool sw_skip = SkipFenceCopyBackForSwTraps();
    read_page_ages.Refresh(frame_tick,
                           [this](DAddr page) { return cpu_read_bitmap.TakeTouched(page); });
    const u64 dropped = read_page_ages.Expire(frame_tick, age, [this, sw_skip](DAddr page) {
        cpu_read_bitmap.ClearPages(page, DEVICE_PAGESIZE);
        cpu_read_ranges.Subtract(page, DEVICE_PAGESIZE);
        if (!sw_skip) {
            // Neither copied back nor trapped any more: the next GPU write traps it again.
            CheckTrapSetLock("AgeCpuReads");
            read_trapped_ranges.Subtract(page, DEVICE_PAGESIZE);
        }
    });
    if (!sw_skip) {
        Common::Nx2Reactive::BumpReadAreaEpoch();
    }
    if (dropped != 0) {
        ++written_state_epoch;
        if (Common::Nx2Reactive::StatsEnabled()) {
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::LatchPagesDropped, dropped);
        }
    }
}

template <class P>
u64 BufferCache<P>::CpuReadPages() const {
    u64 pages = 0;
    cpu_read_ranges.ForEach([&pages](DAddr start, DAddr end) {
        pages += (Common::AlignUp(end, DEVICE_PAGESIZE) - Common::AlignDown(start, DEVICE_PAGESIZE)) /
                 DEVICE_PAGESIZE;
    });
    return pages;
}

template <class P>
bool BufferCache<P>::IsRegionRegistered(DAddr addr, size_t size) {
    const DAddr end_addr = addr + size;
    const u64 page_end = Common::DivCeil(end_addr, CACHING_PAGESIZE);
    for (u64 page = addr >> CACHING_PAGEBITS; page < page_end;) {
        const BufferId buffer_id = page_table[page];
        if (!buffer_id) {
            ++page;
            continue;
        }
        Buffer& buffer = slot_buffers[buffer_id];
        const DAddr buf_start_addr = buffer.CpuAddr();
        const DAddr buf_end_addr = buf_start_addr + buffer.SizeBytes();
        if (buf_start_addr < end_addr && addr < buf_end_addr) {
            return true;
        }
        page = Common::DivCeil(end_addr, CACHING_PAGESIZE);
    }
    return false;
}

template <class P>
bool BufferCache<P>::IsRegionCpuModified(DAddr addr, size_t size) {
    return memory_tracker.IsRegionCpuModified(addr, size);
}

template <class P>
void BufferCache<P>::BindHostIndexBuffer() {
    Buffer& buffer = slot_buffers[channel_state->index_buffer.buffer_id];
    TouchBuffer(buffer, channel_state->index_buffer.buffer_id);
    const u32 offset = buffer.Offset(channel_state->index_buffer.device_addr);
    const u32 size = channel_state->index_buffer.size;
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    if (draw_state.inline_index_draw_indexes.empty()) {
        SynchronizeBuffer(buffer, channel_state->index_buffer.device_addr, size);
    } else {
        if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
            auto upload_staging = runtime.UploadStagingBuffer(size);
            std::array<BufferCopy, 1> copies{{BufferCopy{.src_offset = upload_staging.offset, .dst_offset = 0, .size = size}}};
            std::memcpy(upload_staging.mapped_span.data(), draw_state.inline_index_draw_indexes.data(), size);
            runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true);
        } else {
            buffer.ImmediateUpload(0, draw_state.inline_index_draw_indexes);
        }
    }
    if constexpr (HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT) {
        const u32 new_offset = offset + draw_state.index_buffer.first * u32(draw_state.index_buffer.FormatSizeInBytes());
        runtime.BindIndexBuffer(buffer, new_offset, size);
    } else {
        buffer.MarkUsage(offset, size);
        runtime.BindIndexBuffer(draw_state.topology, draw_state.index_buffer.format, draw_state.index_buffer.first, draw_state.index_buffer.count, buffer, offset, size);
    }
}

template <class P>
void BufferCache<P>::BindHostVertexBuffer(u32 index, Buffer& buffer, u32 offset, u32 size,
                                          u32 stride) {
    if constexpr (IS_OPENGL) {
        runtime.BindVertexBuffer(index, buffer, offset, size, stride);
    } else {
        runtime.BindVertexBuffer(index, buffer.Handle(), offset, size, stride);
    }
}

template <class P>
Binding& BufferCache<P>::VertexBufferSlot(u32 index) {
    ASSERT(index < NUM_VERTEX_BUFFERS);
    return v_buffer[index];
}

template <class P>
const Binding& BufferCache<P>::VertexBufferSlot(u32 index) const {
    ASSERT(index < NUM_VERTEX_BUFFERS);
    return v_buffer[index];
}

template <class P>
void BufferCache<P>::UpdateVertexBufferSlot(u32 index, const Binding& binding) {
    // EDEN_NX2_VERTEX_FAST: every caller passes index < NUM_VERTEX_BUFFERS (<= v_buffer's 32),
    // and VertexBufferSlot's ASSERT is an out-of-line lambda call each time (~0.5% of the split
    // back on the wide view with BindHostVertexBuffers' one).
    Binding& slot = Nx2VertexFast() ? v_buffer[index] : VertexBufferSlot(index);
    if (slot.device_addr != binding.device_addr || slot.size != binding.size) {
        ++vertex_buffers_serial;
    }
    slot = binding;
    if (binding.buffer_id != NULL_BUFFER_ID && binding.size != 0) {
        enabled_vertex_buffers_mask |= (1u << index);
    } else {
        enabled_vertex_buffers_mask &= ~(1u << index);
    }
}

template <class P>
void BufferCache<P>::NoteVertexStreams(u32 enabled_mask) {
    // EDEN_NX2_GPU_PROFILE: what this draw binds, before BindHostVertexBuffers clears flags.
    // Kept until the draw is recorded (CommitVertexStreamNote): a light draw that falls back
    // binds again in the full setup, and only that one counts.
    const auto& flags = maxwell3d->dirty.flags;
    std::array<BufferId, NUM_VERTEX_BUFFERS> seen;
    u32 num_seen = 0;
    u32 dirty = 0;
    for (u32 mask = enabled_mask; mask != 0; mask &= mask - 1) {
        const u32 index = static_cast<u32>(std::countr_zero(mask));
        const BufferId buffer_id = v_buffer[index].buffer_id;
        if (std::find(seen.begin(), seen.begin() + num_seen, buffer_id) ==
            seen.begin() + num_seen) {
            seen[num_seen++] = buffer_id;
        }
        dirty += flags[Dirty::VertexBuffer0 + index] ? 1 : 0;
    }
    vertex_note = VertexStreamNote{
        .enabled = static_cast<u32>(std::popcount(enabled_mask)),
        .buffers = num_seen,
        .dirty = dirty,
        .pending = true,
    };
}

template <class P>
void BufferCache<P>::CommitVertexStreamNote() {
    if (!vertex_note.pending) {
        return;
    }
    vertex_note.pending = false;
    Nx2Profile::Add(Nx2Profile::Counter::VertexDraws, 1);
    Nx2Profile::Add(Nx2Profile::Counter::VertexEnabled, vertex_note.enabled);
    Nx2Profile::Add(Nx2Profile::Counter::VertexBuffers, vertex_note.buffers);
    Nx2Profile::Add(Nx2Profile::Counter::VertexDirtyEnabled, vertex_note.dirty);
    Nx2Profile::Add(Nx2Profile::Counter::VertexSyncSkipped, vertex_note.sync_skipped);
    Nx2Profile::Add(Nx2Profile::Counter::VertexSyncWouldSkip, vertex_note.sync_would_skip);
    Nx2Profile::Add(Nx2Profile::Counter::VertexSyncGuarded, vertex_note.sync_guarded);
}

template <class P>
bool BufferCache<P>::MarkVertexStreamUsed(u32 index, Buffer& buffer, const Binding& binding,
                                          u64 offset) {
    if constexpr (requires { buffer.UsageGeneration(); buffer.StampUsage(); }) {
        UsageMarkMemo& memo = vertex_usage_marks[index];
        if (memo.Holds(binding.buffer_id.index, buffer.UsageGeneration(), offset, binding.size)) {
            buffer.StampUsage();
            return true;
        }
        buffer.MarkUsage(offset, binding.size);
        memo.Note(binding.buffer_id.index, buffer.UsageGeneration(), offset, binding.size);
    } else {
        buffer.MarkUsage(offset, binding.size);
    }
    return false;
}

template <class P>
void BufferCache<P>::MarkVertexStreamsUsed() {
    u32 seen = 0;
    u32 stamped = 0;
    for (u32 mask = enabled_vertex_buffers_mask; mask != 0; mask &= mask - 1) {
        const u32 index = static_cast<u32>(std::countr_zero(mask));
        const Binding& binding = v_buffer[index];
        if (binding.buffer_id == NULL_BUFFER_ID) {
            continue;
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u64 offset = buffer.Offset(binding.device_addr);
        ++seen;
        stamped += MarkVertexStreamUsed(index, buffer, binding, offset) ? 1 : 0;
    }
    Nx2Profile::Add(Nx2Profile::Counter::StreamMarks, seen);
    Nx2Profile::Add(Nx2Profile::Counter::StreamMarksStamped, stamped);
}

template <class P>
void BufferCache<P>::BindHostVertexBuffers() {

#ifdef __ANDROID__
    const bool use_optimized_vertex_buffers = Settings::values.use_optimized_vertex_buffers.GetValue();
#else
    constexpr bool use_optimized_vertex_buffers = true;
#endif

    if (use_optimized_vertex_buffers) {
        auto& flags = maxwell3d->dirty.flags;
        u32 enabled_mask = enabled_vertex_buffers_mask;
        const bool vertex_skip = VertexSkipEnabled();
        if (Nx2Profile::Enabled()) {
            NoteVertexStreams(enabled_mask);
        }
        HostBindings<Buffer> bindings{};
        u32 last_index = (std::numeric_limits<u32>::max)();
        // EDEN_NX2_GPU_PROFILE: clean streams of a plain light draw skipped, checked instead
        // (=2) and synchronized as their range may have changed.
        u32 sync_skipped = 0;
        u32 sync_would_skip = 0;
        u32 sync_guarded = 0;
        const auto flush_bindings = [&]() {
            if (bindings.buffers.empty()) {
                return;
            }
            bindings.max_index = bindings.min_index + static_cast<u32>(bindings.buffers.size());
            runtime.BindVertexBuffers(bindings);
            bindings = HostBindings<Buffer>{};
            last_index = (std::numeric_limits<u32>::max)();
        };
        while (enabled_mask != 0) {
            const u32 index = std::countr_zero(enabled_mask);
            enabled_mask &= (enabled_mask - 1);
            // index is a bit of the u32 enabled_vertex_buffers_mask: below v_buffer's 32.
            // EDEN_NX2_LIGHT_SYNC_SKIP: a plain light draw's clean stream binds what the draw
            // before bound, synchronized and touched (this frame, no memory written since but
            // the same bytes): nothing to do for it, as below where the flag is clean. Only while
            // its range holds no CPU-modified or untracked page since that synchronization
            // (UnsetSince; one compare while the tracker's epoch is unchanged): a same-byte
            // write that was made (not skipped) marks its page so at the next flush, untracking
            // it, and CPU writes there then reach neither the tracker nor the light epoch.
            // Otherwise the stream is synchronized as below, as before.
            // EDEN_NX2_UNIFORM_SYNC_SKIP: a uniform light draw too; it follows the same anchor
            // chain in the same frame and epoch, and its constant buffer writes mark their pages
            // at FlushCaching like any other (so UnsetSince fails where they landed).
            if ((plain_light_draw || uniform_light_draw) && !flags[Dirty::VertexBuffer0 + index]) {
                const Binding& clean = v_buffer[index];
                if (memory_tracker.UnsetSince(clean.device_addr, clean.size,
                                              vertex_synced_epoch[index])) {
                    if ((uniform_light_draw ? Nx2UniformSyncSkip() : Nx2LightSyncSkip()) != 2) {
                        ++sync_skipped;
                    } else {
                        ++sync_would_skip;
                        if (!SynchronizeBuffer(slot_buffers[clean.buffer_id], clean.device_addr,
                                               clean.size)) {
                            static u32 reported{};
                            if (reported++ < 16) {
                                LOG_ERROR(HW_GPU,
                                          "{}: clean stream {} of a light draw uploaded",
                                          uniform_light_draw ? "EDEN_NX2_UNIFORM_SYNC_SKIP"
                                                             : "EDEN_NX2_LIGHT_SYNC_SKIP",
                                          index);
                            }
                        }
                    }
                    flush_bindings();
                    continue;
                }
                ++sync_guarded;
            }
            const Binding& binding = Nx2VertexFast() ? v_buffer[index] : VertexBufferSlot(index);
            Buffer& buffer = slot_buffers[binding.buffer_id];
            // Touch returns at once for a buffer already touched this frame: skip its LRU lookup
            // when this stream touched the same buffer this frame.
            if (!vertex_skip || vertex_touched_ids[index] != binding.buffer_id ||
                vertex_touched_ticks[index] != frame_tick + 1) {
                TouchBuffer(buffer, binding.buffer_id);
                vertex_touched_ids[index] = binding.buffer_id;
                vertex_touched_ticks[index] = frame_tick + 1;
            }
            const u64 sync_epoch = memory_tracker.CpuSetEpoch();
            SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            vertex_synced_epoch[index] = sync_epoch;
            const u32 offset = buffer.Offset(binding.device_addr);
            // Still read by this draw when the binding is unchanged: unmarked, a later upload to
            // these vertices was reordered in front of this draw.
            MarkVertexStreamUsed(index, buffer, binding, offset);
            if (!flags[Dirty::VertexBuffer0 + index]) {
                flush_bindings();
                continue;
            }
            flags[Dirty::VertexBuffer0 + index] = false;
            const u32 stride = maxwell3d->regs.vertex_streams[index].stride;
            if constexpr (!IS_OPENGL) {
                // Each changed stream on its own (~40 bytes recorded) instead of in a batch
                // carrying four 32-entry arrays (~1.3 KiB a record: a full command chunk,
                // DispatchWork and a worker wake-up every ~24 draws). Same bindings.
                if (vertex_skip) {
                    BindHostVertexBuffer(index, buffer, offset, binding.size, stride);
                    continue;
                }
            }
            if (!bindings.buffers.empty() && index != last_index + 1) {
                flush_bindings();
            }
            if (bindings.buffers.empty()) {
                bindings.min_index = index;
            }
            bindings.buffers.push_back(&buffer);
            bindings.offsets.push_back(offset);
            bindings.sizes.push_back(binding.size);
            bindings.strides.push_back(stride);
            last_index = index;
        }
        flush_bindings();
        if (Nx2Profile::Enabled()) {
            vertex_note.sync_skipped = sync_skipped;
            vertex_note.sync_would_skip = sync_would_skip;
            vertex_note.sync_guarded = sync_guarded;
        }
    } else {
        HostBindings<typename P::Buffer> host_bindings;
        bool any_valid{false};
        auto& flags = maxwell3d->dirty.flags;
        for (u32 index = 0; index < NUM_VERTEX_BUFFERS; ++index) {
            const Binding& binding = channel_state->vertex_buffers[index];
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            SynchronizeBuffer(buffer, binding.device_addr, binding.size);
            if (!flags[Dirty::VertexBuffer0 + index]) {
                continue;
            }
            flags[Dirty::VertexBuffer0 + index] = false;

            host_bindings.min_index = (std::min)(host_bindings.min_index, index);
            host_bindings.max_index = (std::max)(host_bindings.max_index, index);
            any_valid = true;
        }

        if (any_valid) {
            host_bindings.max_index++;
            for (u32 index = host_bindings.min_index; index < host_bindings.max_index; index++) {
                flags[Dirty::VertexBuffer0 + index] = false;

                const Binding& binding = channel_state->vertex_buffers[index];
                Buffer& buffer = slot_buffers[binding.buffer_id];

                const u32 stride = maxwell3d->regs.vertex_streams[index].stride;
                const u32 offset = buffer.Offset(binding.device_addr);
                buffer.MarkUsage(offset, binding.size);

                host_bindings.buffers.push_back(&buffer);
                host_bindings.offsets.push_back(offset);
                host_bindings.sizes.push_back(binding.size);
                host_bindings.strides.push_back(stride);
            }
            runtime.BindVertexBuffers(host_bindings);
        }
    }
}

template <class P>
void BufferCache<P>::BindHostDrawIndirectBuffers() {
    const auto bind_buffer = [this](const Binding& binding) {
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        SynchronizeBuffer(buffer, binding.device_addr, binding.size);
        // Later uploads to the arguments then stay in the stream, after this draw reads them.
        buffer.MarkUsage(buffer.Offset(binding.device_addr), binding.size);
    };
    if (current_draw_indirect->include_count) {
        bind_buffer(channel_state->count_buffer_binding);
    }
    bind_buffer(channel_state->indirect_buffer_binding);
}

template <class P>
void BufferCache<P>::BindHostGraphicsUniformBuffers(size_t stage) {
    u32 dirty = ~0U;
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        dirty = std::exchange(channel_state->dirty_uniform_buffers[stage], 0);
    }
    u32 binding_index = 0;
    ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
        const bool needs_bind = ((dirty >> index) & 1) != 0;
        BindHostGraphicsUniformBuffer(stage, index, binding_index, needs_bind);
        if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
            ++binding_index;
        }
    });
}

template <class P>
void BufferCache<P>::BindHostGraphicsUniformBuffer(size_t stage, u32 index, u32 binding_index, bool needs_bind) {
    ++channel_state->uniform_cache_shots[0];
    Nx2UniformCensus::Add(Nx2UniformCensus::UniformBinds, 1);
    // EDEN_NX2_ROOT_TABLES (shader_recompiler/ir_opt/nx2_root.h; `loaded` is set only with it):
    // bank 24, root table 0, is read as bank 17, which such games do not bind; stream the table's
    // words as that buffer (Duck912 0e0ccd768b). A table write makes the next draw a full setup,
    // which gets here again.
    if (index == 17 && maxwell3d->root_tables.loaded &&
        channel_state->uniform_buffers[stage][index].size == 0) [[unlikely]] {
        Nx2UniformCensus::Add(Nx2UniformCensus::UniformRootTable, 1);
        const auto& words = maxwell3d->root_tables.tables[0];
        const u32 size = (*channel_state->uniform_buffer_sizes)[stage][index];
        const u32 copied = (std::min)(size, static_cast<u32>(sizeof(words)));
        if constexpr (IS_OPENGL) {
            std::array<u8, sizeof(words)> data{};
            std::memcpy(data.data(), words.data(), copied);
            runtime.BindFastUniformBuffer(stage, binding_index, copied);
            runtime.PushFastUniformBuffer(stage, binding_index, std::span<const u8>(data.data(), copied));
        } else {
            const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
            std::memset(span.data(), 0, span.size());
            std::memcpy(span.data(), words.data(), copied);
        }
        channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
        return;
    }
    const Binding& binding = channel_state->uniform_buffers[stage][index];
    const DAddr device_addr = binding.device_addr;
    const u32 size = (std::min)(binding.size, (*channel_state->uniform_buffer_sizes)[stage][index]);
    Buffer& buffer = slot_buffers[binding.buffer_id];
    TouchBuffer(buffer, binding.buffer_id);
    const bool has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
    const u32 offset = has_host_buffer ? buffer.Offset(device_addr) : 0;
    const bool needs_alignment_stream = [&]() {
        if constexpr (IS_OPENGL) {
            return false;
        } else {
            if (!has_host_buffer) {
                return false;
            }
            const u32 alignment = runtime.GetUniformBufferAlignment();
            return alignment > 1 && (offset % alignment) != 0;
        }
    }();
    if (needs_alignment_stream && VideoCommon::Nx2AsyncReadback::DeferredGrid() &&
        IsRegionGpuModified(device_addr, size)) {
        DownloadMemory(device_addr, size);
    }
    const bool use_fast_buffer = needs_alignment_stream
        || (has_host_buffer && size <= channel_state->uniform_buffer_skip_cache_size
            && ((!fence_accurate && !gpu_modified_ranges.Intersects(device_addr, size))
                || !memory_tracker.IsRegionGpuModified(device_addr, size)));
    if (use_fast_buffer) {
        Nx2UniformCensus::Add(Nx2UniformCensus::UniformFast, 1);
        Nx2UniformCensus::Add(Nx2UniformCensus::UniformBytes, size);
    } else {
        using namespace Nx2UniformCensus;
        Add(!has_host_buffer                                         ? UniformNoBuffer
            : channel_state->uniform_buffer_skip_cache_size == 0     ? UniformNoSkip
            : size > channel_state->uniform_buffer_skip_cache_size   ? UniformTooBig
                                                                     : UniformGpuWritten,
            1);
    }
    if (use_fast_buffer) {
        if constexpr (IS_OPENGL) {
            if (runtime.HasFastBufferSubData()) {
                // Fast path for Nvidia
                const bool should_fast_bind =
                    !HasFastUniformBufferBound(stage, binding_index) ||
                    channel_state->uniform_buffer_binding_sizes[stage][binding_index] != size;
                if (should_fast_bind) {
                    // We only have to bind when the currently bound buffer is not the fast version
                    channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
                    channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
                    runtime.BindFastUniformBuffer(stage, binding_index, size);
                }
                const auto span = ImmediateBufferWithData(device_addr, size);
                runtime.PushFastUniformBuffer(stage, binding_index, span);
                return;
            }
        }
        channel_state->fast_bound_uniform_buffers[stage] |= 1u << binding_index;
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
        if constexpr (!IS_OPENGL) {
            // EDEN_NX2_UBO_REUSE: read the guest bytes into the runtime's scratch first; the
            // runtime binds the slice it streamed for this range earlier in the same scheduler
            // tick when size and bytes match (constants rebound every draw, one buffer bound to
            // several stages) and streams a new one otherwise. One descriptor per bind either way.
            // EDEN_NX2_UBO_STAGE: also the slice this stage's slot was bound to last.
            if (runtime.UniformReuseEnabled()) {
                // EDEN_NX2_UBO_KEEP: taken before guest memory is read, what a later bind of the
                // slot compares with.
                const int keep_mode = Nx2UniformKeep();
                const u64 sync_serial = Common::Nx2SyncSerial::Get();
                const u64 writes = uniform_write_log.count;
                const u64 cb_writes = cb_uniform_write_log.count;
                if (keep_mode != 0) {
                    const auto* const kept =
                        runtime.KeptUniform(stage, index, device_addr, size, sync_serial);
                    if (kept != nullptr &&
                        !UniformWrittenSince(runtime.KeptUniformWrites(stage, index), device_addr,
                                             size) &&
                        !CbUniformWrittenSince(runtime.KeptUniformCbWrites(stage, index),
                                               device_addr, size)) {
                        if (keep_mode != 2) {
                            runtime.BindKeptUniform(stage, index, *kept, size, writes, cb_writes);
                            ++uniform_keeps;
                            Nx2Profile::Add(Nx2Profile::Counter::UniformKept, 1);
                            return;
                        }
                        const std::span<u8> bytes = runtime.UniformReuseScratch(size);
                        device_memory.ReadBlockUnsafe(device_addr, bytes.data(), size);
                        ++uniform_keep_checks;
                        if (std::memcmp(kept->bytes.data(), bytes.data(), size) != 0 &&
                            uniform_keep_mismatches++ < 16) {
                            LOG_ERROR(HW_GPU,
                                      "EDEN_NX2_UBO_KEEP: stage {} slot {} range {:#x}+{:#x} "
                                      "changed without a write notice or sync",
                                      stage, index, device_addr, size);
                        }
                    }
                }
                // EDEN_NX2_UBO_DIRECT: when the guest bytes lie in one run of host memory (at most
                // two device pages, the second right after the first), the runtime compares and
                // copies them in place instead of from a copy read into the scratch first.
                const u8* guest = nullptr;
                if (runtime.UniformDirectEnabled() && size != 0 && size <= Core::DEVICE_PAGESIZE) {
                    const u8* const first = device_memory.GetPointer<u8>(device_addr);
                    const DAddr last = device_addr + size - 1;
                    if (first != nullptr &&
                        ((last >> Core::DEVICE_PAGEBITS) == (device_addr >> Core::DEVICE_PAGEBITS) ||
                         device_memory.GetPointer<u8>(last) == first + (size - 1))) {
                        guest = first;
                    }
                }
                if (!guest) {
                    const std::span<u8> bytes = runtime.UniformReuseScratch(size);
                    device_memory.ReadBlockUnsafe(device_addr, bytes.data(), size);
                }
                const bool reused = runtime.BindMappedUniformBufferReuse(
                    stage, index, device_addr, size, guest, sync_serial, writes, cb_writes);
                static u64 binds{};
                static u64 reuses{};
                static u64 reused_bytes{};
                ++binds;
                if (reused) {
                    ++reuses;
                    reused_bytes += size;
                }
                if ((binds & ((u64{1} << 22) - 1)) == 0) {
                    LOG_INFO(HW_GPU,
                             "Uniform buffer reuse: {} of {} streamed binds reused, {} MiB not "
                             "copied ({} only through EDEN_NX2_UBO_STAGE); {} kept without "
                             "reading (EDEN_NX2_UBO_KEEP), {} checked, {} changed",
                             reuses, binds, reused_bytes >> 20, runtime.UniformStageReuses(),
                             uniform_keeps, uniform_keep_checks, uniform_keep_mismatches);
                }
                return;
            }
        }
        // Stream buffer path to avoid stalling on non-Nvidia drivers or Vulkan
        const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
        device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
        return;
    }
    // Classic cached path
    if (SynchronizeBuffer(buffer, device_addr, size)) {
        ++channel_state->uniform_cache_hits[0];
    }
    // Skip binding if it's not needed and if the bound buffer is not the fast version
    // This exists to avoid instances where the fast buffer is bound and a GPU write happens
    needs_bind |= HasFastUniformBufferBound(stage, binding_index);
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        needs_bind |= channel_state->uniform_buffer_binding_sizes[stage][binding_index] != size;
    }
    if (!needs_bind) {
        return;
    }
    if constexpr (IS_OPENGL) {
        // Mark the index as dirty if offset doesn't match
        const bool is_copy_bind = offset != 0 && !runtime.SupportsNonZeroUniformOffset();
        channel_state->dirty_uniform_buffers[stage] |= (is_copy_bind ? 1U : 0U) << index;
    }
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        channel_state->uniform_buffer_binding_sizes[stage][binding_index] = size;
    }
    buffer.MarkUsage(offset, size);
    if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
        runtime.BindUniformBuffer(stage, binding_index, buffer, offset, size);
    } else {
        runtime.BindUniformBuffer(buffer, offset, size);
    }
    channel_state->fast_bound_uniform_buffers[stage] &= ~(1u << binding_index);
}

template <class P>
void BufferCache<P>::ResolveMultiRangeStorage(Binding& binding, bool is_written,
                                              std::vector<MultiRangeSegment>& pool) {
    binding.segment_first = 0;
    binding.segment_count = 0;
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        if (binding.gpu_addr == 0 || binding.size == 0) {
            return;
        }
        if (is_written && !runtime.PrefersSparseSources()) {
            return;
        }
        // EDEN_NX2_SSBO_FAST: within one 4 KiB page the range is one GPU page's, mapped to one
        // device page: one segment or none, for which QueryMultiRange returns null (its lookup
        // and, for a new range, the change count that drops every remembered answer are left).
        if (const int fast = Nx2SsboFast();
            fast != 0 && (binding.gpu_addr >> 12) == ((binding.gpu_addr + binding.size - 1) >> 12)) {
            if (fast == 2 &&
                virtual_ranges.QueryMultiRange(*gpu_memory, binding.gpu_addr, binding.size)) {
                static u32 reported{};
                if (reported++ < 16) {
                    LOG_ERROR(HW_GPU, "EDEN_NX2_SSBO_FAST: {:#x}+{:#x} has several segments",
                              binding.gpu_addr, binding.size);
                }
            } else {
                return;
            }
        }
        // Null unless the range has two or more segments (EDEN_NX2_SSBO_MEMO remembers it).
        const bool reuse = reuse_storage_ranges && gpu_memory->UsesNativeTiling() &&
                           Nx2SsboFast() == 1;
        const VirtualSegments* found =
            virtual_ranges.QueryMultiRange(*gpu_memory, binding.gpu_addr, binding.size, reuse);
        if (!found) {
            return;
        }
        const VirtualSegments& segments = *found; // FindBuffer does not touch virtual_ranges
        const u32 first = static_cast<u32>(pool.size());
        const bool prefer_sparse = runtime.PrefersSparseSources();
        for (const VirtualSegment& segment : segments) {
            const BufferId buffer_id =
                FindBuffer(segment.device_addr, segment.size, prefer_sparse);
            if (!buffer_id) {
                pool.resize(first);
                return;
            }
            pool.push_back(MultiRangeSegment{
                .buffer_id = buffer_id,
                .device_addr = segment.device_addr,
                .size = segment.size,
            });
        }
        binding.segment_first = first;
        binding.segment_count = static_cast<u32>(segments.size());
    }
}

template <class P>
bool BufferCache<P>::BindMultiRangeStorage(const Binding& binding, bool is_written,
                                           std::span<const MultiRangeSegment> pool) {
    if constexpr (requires { runtime.BindMultiRangeStorageBuffer(u64{}, bool{}); }) {
        if (binding.segment_count < 2) {
            return false;
        }
        if (binding.segment_first + binding.segment_count > pool.size()) {
            return false;
        }
        const u64 key = (static_cast<u64>(gpu_memory->GetID()) << 48) ^ binding.gpu_addr;
        runtime.ResetMultiRange();
        for (u32 index = 0; index < binding.segment_count; ++index) {
            const MultiRangeSegment& segment = pool[binding.segment_first + index];
            Buffer& buffer = slot_buffers[segment.buffer_id];
            TouchBuffer(buffer, segment.buffer_id);
            // SynchronizeBuffer returns false when it uploaded new CPU bytes.
            if (!SynchronizeBuffer(buffer, segment.device_addr, segment.size)) {
                runtime.InvalidateMultiRange(key);
            }
            const u32 offset = buffer.Offset(segment.device_addr);
            buffer.MarkUsage(offset, segment.size);
            if (is_written) {
                MarkWrittenBuffer(segment.buffer_id, segment.device_addr, segment.size);
            }
            runtime.PushMultiRangeSource(buffer, offset, segment.size);
        }
        return runtime.BindMultiRangeStorageBuffer(key, is_written);
    } else {
        return false;
    }
}

template <class P>
void BufferCache<P>::BindHostGraphicsStorageBuffers(size_t stage) {
    u32 binding_index = 0;
    ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
        const Binding& binding = channel_state->storage_buffers[stage][index];
        const bool is_written = ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0;
        if (BindMultiRangeStorage(binding, is_written, graphics_segments)) {
            return;
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size = binding.size;
        SynchronizeBuffer(buffer, binding.device_addr, size);
        const u32 offset = buffer.Offset(binding.device_addr);
        buffer.MarkUsage(offset, size);

        if (is_written) {
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        if constexpr (NEEDS_BIND_STORAGE_INDEX) {
            runtime.BindStorageBuffer(stage, binding_index, buffer, offset, size, is_written);
            ++binding_index;
        } else {
            runtime.BindStorageBuffer(buffer, offset, size, is_written);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostGraphicsTextureBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
        const TextureBufferBinding& binding = channel_state->texture_buffers[stage][index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u32 size = binding.size;
        SynchronizeBuffer(buffer, binding.device_addr, size);

        const bool is_written = ((channel_state->written_texture_buffers[stage] >> index) & 1) != 0;
        if (is_written) {
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        const PixelFormat format = binding.format;
        buffer.MarkUsage(offset, size);
        if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
            if (((channel_state->image_texture_buffers[stage] >> index) & 1) != 0) {
                runtime.BindImageBuffer(buffer, offset, size, format);
            } else {
                runtime.BindTextureBuffer(buffer, offset, size, format);
            }
        } else {
            runtime.BindTextureBuffer(buffer, offset, size, format);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostTransformFeedbackBuffers() {
    if (maxwell3d->regs.transform_feedback_enabled == 0) {
        return;
    }
    HostBindings<typename P::Buffer> host_bindings;
    for (u32 index = 0; index < NUM_TRANSFORM_FEEDBACK_BUFFERS; ++index) {
        const Binding& binding = channel_state->transform_feedback_buffers[index];
        const auto& control = maxwell3d->regs.transform_feedback.controls[index];
        const bool has_layout = control.varying_count != 0 || control.stride != 0;

        Buffer* host_buffer = &slot_buffers[NULL_BUFFER_ID];
        u32 offset = 0;
        u32 size = 0;

        if (has_layout && binding.buffer_id != NULL_BUFFER_ID && binding.size != 0) {
            Buffer& buffer = slot_buffers[binding.buffer_id];
            TouchBuffer(buffer, binding.buffer_id);
            size = binding.size;
            SynchronizeBuffer(buffer, binding.device_addr, size);
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
            offset = buffer.Offset(binding.device_addr);
            buffer.MarkUsage(offset, size);
            host_buffer = &buffer;
        }

        host_bindings.buffers.push_back(host_buffer);
        host_bindings.offsets.push_back(offset);
        host_bindings.sizes.push_back(size);
    }
    runtime.BindTransformFeedbackBuffers(host_bindings);
}

template <class P>
bool BufferCache<P>::CanReuseBindingReads() const {
#ifdef __ANDROID__
    const bool optimized = Settings::values.use_optimized_vertex_buffers.GetValue();
#else
    constexpr bool optimized = true;
#endif
    return optimized && gpu_memory->UsesNativeTiling() &&
           !fence_accurate && Nx2SyncMemo() && Nx2SyncSets() == 1 &&
           Nx2SyncSkipMode() == 1;
}

template <class P>
bool BufferCache<P>::TrackBindingRead(Buffer& buffer, const Binding& binding, u32 offset,
                                      u32 size, BindingReadMemo* memo) {
    // A reusable read still needs the current submission stamp and a descriptor bind.
    if constexpr (requires { buffer.UsageGeneration(); buffer.StampUsage(); }) {
        if (memo && binding.buffer_id != NULL_BUFFER_ID && size) {
            if (memo->Holds(memory_tracker, binding.buffer_id.index, buffer.UsageGeneration(),
                            binding.device_addr, offset, size)) {
                buffer.StampUsage();
                return true;
            }
            const u64 epoch = memory_tracker.CpuSetEpoch();
            const bool clean = SynchronizeBuffer(buffer, binding.device_addr, size);
            buffer.MarkUsage(offset, size);
            memo->Note(binding.buffer_id.index, buffer.UsageGeneration(), offset, size, clean,
                       epoch, memory_tracker.CpuSetEpoch());
            return false;
        }
    }
    SynchronizeBuffer(buffer, binding.device_addr, size);
    buffer.MarkUsage(offset, size);
    return false;
}

template <class P>
void BufferCache<P>::BindHostComputeUniformBuffers() {
    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        // Mark all uniform buffers as dirty
        channel_state->dirty_uniform_buffers.fill(~u32{0});
        channel_state->fast_bound_uniform_buffers.fill(0);
    }
    u32 binding_index = 0;
    const auto stream = [&](DAddr address, u32 size) {
        if constexpr (!IS_OPENGL) {
            if constexpr (requires { runtime.BindGridUniform(address, size, device_memory); }) {
                if (runtime.grid_uniform.source && runtime.BindGridUniform(address, size, device_memory)) {
                    return;
                }
            }
            const auto span = runtime.BindMappedUniformBuffer(0, binding_index, size);
            device_memory.ReadBlockUnsafe(address, span.data(), size);
        }
    };
    const u32 fast_mask = channel_state->fast_compute_uniform_buffers;
    ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
        const Binding& binding = channel_state->compute_uniform_buffers[index];
        const u32 size =
            (std::min)(binding.size, (*channel_state->compute_uniform_buffer_sizes)[index]);
        if constexpr (!IS_OPENGL) {
            if (((fast_mask >> index) & 1U) != 0) {
                stream(binding.device_addr, size);
                if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
                    ++binding_index;
                }
                return;
            }
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const bool has_host_buffer = binding.buffer_id != NULL_BUFFER_ID;
        const u32 offset = has_host_buffer ? buffer.Offset(binding.device_addr) : 0;
        const bool needs_alignment_stream = [&]() {
            if constexpr (IS_OPENGL) {
                return false;
            } else {
                if (!has_host_buffer) {
                    return false;
                }
                const u32 alignment = runtime.GetUniformBufferAlignment();
                return alignment > 1 && (offset % alignment) != 0;
            }
        }();
        // Small buffers the GPU has not written are streamed, as graphics ones are: synchronizing
        // them made every dispatch re-protect pages an inline upload had just unprotected (two
        // VirtualProtect calls per dispatch, ~4,000 dispatches a second in title 1).
        if (needs_alignment_stream && VideoCommon::Nx2AsyncReadback::DeferredGrid() &&
            IsRegionGpuModified(binding.device_addr, size)) {
            DownloadMemory(binding.device_addr, size);
        }
        const bool use_fast_buffer =
            needs_alignment_stream ||
            (has_host_buffer && size <= channel_state->uniform_buffer_skip_cache_size &&
             ((!fence_accurate && !gpu_modified_ranges.Intersects(binding.device_addr, size)) ||
              !memory_tracker.IsRegionGpuModified(binding.device_addr, size)));
        if constexpr (!IS_OPENGL) {
            if (use_fast_buffer) {
                stream(binding.device_addr, size);
                if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
                    ++binding_index;
                }
                return;
            }
        }

        SynchronizeBuffer(buffer, binding.device_addr, size);
        buffer.MarkUsage(offset, size);
        if constexpr (NEEDS_BIND_UNIFORM_INDEX) {
            runtime.BindComputeUniformBuffer(binding_index, buffer, offset, size);
            ++binding_index;
        } else {
            runtime.BindUniformBuffer(buffer, offset, size);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostComputeStorageBuffers() {
    const bool reuse = reuse_compute_reads && CanReuseBindingReads();
    u32 binding_index = 0;
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
        const Binding& binding = channel_state->compute_storage_buffers[index];
        const bool is_written =
            ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
        if (BindMultiRangeStorage(binding, is_written, compute_segments)) {
            return;
        }
        Buffer& buffer = slot_buffers[binding.buffer_id];
        TouchBuffer(buffer, binding.buffer_id);
        const u32 size = binding.size;
        const u32 offset = buffer.Offset(binding.device_addr);
        if (TrackBindingRead(buffer, binding, offset, size,
                             reuse ? &compute_reads[index] : nullptr)) {
            Nx2Profile::Add(Nx2Profile::Counter::ComputeReadHits, 1);
        }

        if (is_written) {
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size, true);
        }

        if constexpr (NEEDS_BIND_STORAGE_INDEX) {
            runtime.BindComputeStorageBuffer(binding_index, buffer, offset, size, is_written);
            ++binding_index;
        } else {
            runtime.BindStorageBuffer(buffer, offset, size, is_written);
        }
    });
}

template <class P>
void BufferCache<P>::BindHostComputeTextureBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
        const TextureBufferBinding& binding = channel_state->compute_texture_buffers[index];
        Buffer& buffer = slot_buffers[binding.buffer_id];
        const u32 size = binding.size;
        SynchronizeBuffer(buffer, binding.device_addr, size);

        const bool is_written =
            ((channel_state->written_compute_texture_buffers >> index) & 1) != 0;
        if (is_written) {
            MarkWrittenBuffer(binding.buffer_id, binding.device_addr, size);
        }

        const u32 offset = buffer.Offset(binding.device_addr);
        const PixelFormat format = binding.format;
        buffer.MarkUsage(offset, size);
        if constexpr (SEPARATE_IMAGE_BUFFERS_BINDINGS) {
            if (((channel_state->image_compute_texture_buffers >> index) & 1) != 0) {
                runtime.BindImageBuffer(buffer, offset, size, format);
            } else {
                runtime.BindTextureBuffer(buffer, offset, size, format);
            }
        } else {
            runtime.BindTextureBuffer(buffer, offset, size, format);
        }
    });
}

template <class P>
void BufferCache<P>::DoUpdateGraphicsBuffers(bool is_indexed) {
    graphics_segments.clear();
    BufferOperations([&]() {
        if (is_indexed) {
            UpdateIndexBuffer();
        }
        UpdateVertexBuffers();
        UpdateTransformFeedbackBuffers();
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            UpdateUniformBuffers(stage);
            UpdateStorageBuffers(stage);
            UpdateTextureBuffers(stage);
        }
        if (current_draw_indirect) {
            UpdateDrawIndirect();
        }
    });
}

template <class P>
void BufferCache<P>::DoUpdateComputeBuffers() {
    compute_segments.clear();
    BufferOperations([&]() {
        UpdateComputeUniformBuffers();
        UpdateComputeStorageBuffers();
        UpdateComputeTextureBuffers();
    });
}

template <class P>
void BufferCache<P>::UpdateIndexBuffer() {
    // We have to check for the dirty flags and index count
    // The index count is currently changed without updating the dirty flags
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    const auto& index_buffer_ref = draw_state.index_buffer;
    auto& flags = maxwell3d->dirty.flags;
    if (!flags[Dirty::IndexBuffer]) {
        return;
    }
    flags[Dirty::IndexBuffer] = false;
    if (!draw_state.inline_index_draw_indexes.empty()) [[unlikely]] {
        auto inline_index_size = static_cast<u32>(draw_state.inline_index_draw_indexes.size());
        u32 buffer_size = Common::AlignUp(inline_index_size, CACHING_PAGESIZE);
        if (inline_buffer_id == NULL_BUFFER_ID) [[unlikely]] {
            inline_buffer_id = CreateBuffer(0, buffer_size, false);
        }
        if (slot_buffers[inline_buffer_id].SizeBytes() < buffer_size) [[unlikely]] {
            if (Nx2InlineFix()) {
                // DeleteBuffer drops it from page_table (a later CreateBuffer would join a
                // freed slot found there) and the LRU list, and keeps it until the GPU is done.
                DeleteBuffer(inline_buffer_id, true);
            } else {
                // As DeleteBuffer: memo entries naming this id are stale from here on.
                if (inline_buffer_id.Value() < vertex_memo_generations.size()) {
                    ++vertex_memo_generations[inline_buffer_id.Value()];
                }
                slot_buffers.erase(inline_buffer_id);
            }
            inline_buffer_id = CreateBuffer(0, buffer_size, false);
        }
        channel_state->index_buffer = Binding{
            .device_addr = 0,
            .size = inline_index_size,
            .buffer_id = inline_buffer_id,
        };
        return;
    }

    const GPUVAddr gpu_addr_begin = index_buffer_ref.StartAddress();
    const GPUVAddr gpu_addr_end = index_buffer_ref.EndAddress();
    const u32 address_size = static_cast<u32>(gpu_addr_end - gpu_addr_begin);
    const u32 draw_size = (index_buffer_ref.count + index_buffer_ref.first) * u32(index_buffer_ref.FormatSizeInBytes());
    const u32 size = (std::min)(address_size, draw_size);
    // EDEN_NX2_INDEX_SKIP: every indexed draw marks the index buffer dirty (its count and first
    // change), and each paid a page table walk plus a buffer lookup for a start address that
    // rarely changes. While the page table is unchanged the start translates the same, and while
    // the buffer found for it is alive and page_table still names it, FindBuffer returns it for
    // any size within its bounds (with accurate GPU fences FindBuffer also synchronizes writes).
    IndexBufferMemo* memo = nullptr;
    u64 map_epoch = 0;
    if (IndexSkipEnabled() && !fence_accurate) {
        if (vertex_memo_owner != gpu_memory->GetID()) {
            vertex_memo_owner = gpu_memory->GetID();
            ++vertex_memo_epoch;
        }
        map_epoch = gpu_memory->MappingEpoch();
        memo = &index_memo[((gpu_addr_begin >> 8) ^ (gpu_addr_begin >> 20)) &
                           (INDEX_MEMO_SIZE - 1)];
        if (size != 0 && memo->memo_epoch == vertex_memo_epoch && memo->map_epoch == map_epoch &&
            memo->gpu_addr_begin == gpu_addr_begin &&
            memo->generation == vertex_memo_generations[memo->buffer_id.Value()] &&
            page_table[memo->device_addr >> CACHING_PAGEBITS] == memo->buffer_id &&
            memo->device_addr + size <= memo->buffer_end) {
            channel_state->index_buffer = Binding{
                .device_addr = memo->device_addr,
                .size = size,
                .buffer_id = memo->buffer_id,
            };
            return;
        }
    }
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr_begin);
    if (size == 0 || !device_addr) {
        channel_state->index_buffer = NULL_BINDING;
        return;
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    channel_state->index_buffer = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
    if (memo != nullptr && *device_addr != 0 && buffer_id != NULL_BUFFER_ID) {
        const Buffer& buffer = slot_buffers[buffer_id];
        if (buffer.IsInBounds(*device_addr, size)) {
            const size_t slot = buffer_id.Value();
            if (slot >= vertex_memo_generations.size()) {
                vertex_memo_generations.resize(slot + 1);
            }
            *memo = IndexBufferMemo{
                .gpu_addr_begin = gpu_addr_begin,
                .device_addr = *device_addr,
                .buffer_end = buffer.CpuAddr() + buffer.SizeBytes(),
                .map_epoch = map_epoch,
                .buffer_id = buffer_id,
                .generation = vertex_memo_generations[slot],
                .memo_epoch = vertex_memo_epoch,
            };
        }
    }
}

template <class P>
void BufferCache<P>::UpdateVertexBuffers() {
    auto& flags = maxwell3d->dirty.flags;
    if (!maxwell3d->dirty.flags[Dirty::VertexBuffers]) {
        return;
    }
    flags[Dirty::VertexBuffers] = false;

    const bool vertex_skip = VertexSkipEnabled();
    if (Nx2VertexClean() == 2) {
        // A cleaned stream must stay disabled until one of its registers is written. Checked
        // where the streams are resolved again (Dirty::VertexBuffers set): what =0 would resolve
        // here and =1 no longer does.
        const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
        for (u32 mask = vertex_clean_mask; mask != 0; mask &= mask - 1) {
            const u32 index = static_cast<u32>(std::countr_zero(mask));
            if (flags[Dirty::VertexBuffer0 + index]) {
                vertex_clean_mask &= ~(1u << index);
                continue;
            }
            const auto& array = maxwell3d->regs.vertex_streams[index];
            const GPUVAddr begin = array.Address();
            const GPUVAddr end =
                native ? begin + maxwell3d->regs.NativeVertexStreamSize(index)
                       : maxwell3d->regs.vertex_stream_limits[index].Address() + 1;
            if (array.enable != 0 && static_cast<u32>(end - begin) != 0) {
                static u32 reported{};
                if (reported++ < 16) {
                    LOG_ERROR(HW_GPU,
                              "EDEN_NX2_VERTEX_CLEAN: stream {} enabled without its dirty flag",
                              index);
                }
                flags[Dirty::VertexBuffer0 + index] = true;
                vertex_clean_mask &= ~(1u << index);
            }
        }
    }
    // EDEN_NX2_GPU_PROFILE: the streams resolved again below (UpdateVertexBuffer passes clean
    // ones), and of them those that bind nothing after.
    u32 resolved_mask = 0;
    if (Nx2Profile::Enabled()) {
        for (u32 index = 0; index < NUM_VERTEX_BUFFERS; ++index) {
            resolved_mask |= flags[Dirty::VertexBuffer0 + index] ? 1u << index : 0;
        }
    }
    for (u32 index = 0; index < NUM_VERTEX_BUFFERS; ++index) {
        // Clean streams cost a flag test here instead of a call each.
        if (!vertex_skip || flags[Dirty::VertexBuffer0 + index]) {
            UpdateVertexBuffer(index);
        }
    }
    if (Nx2Profile::Enabled()) {
        Nx2Profile::Add(Nx2Profile::Counter::VertexUpdates, 1);
        Nx2Profile::Add(Nx2Profile::Counter::VertexResolved,
                        static_cast<u64>(std::popcount(resolved_mask)));
        Nx2Profile::Add(Nx2Profile::Counter::VertexResolvedDisabled,
                        static_cast<u64>(
                            std::popcount(resolved_mask & ~enabled_vertex_buffers_mask)));
    }
}

template <class P>
void BufferCache<P>::UpdateVertexBuffer(u32 index) {
    if (!maxwell3d->dirty.flags[Dirty::VertexBuffer0 + index]) {
        return;
    }
    const auto& array = maxwell3d->regs.vertex_streams[index];
    const auto& limit = maxwell3d->regs.vertex_stream_limits[index];
    const GPUVAddr gpu_addr_begin = array.Address();
    const bool native = maxwell3d->GetNativeMacroEngine().native_turing;
    const u64 native_size = native ? maxwell3d->regs.NativeVertexStreamSize(index) : 0;
    if (native && array.enable != 0 && native_size > (std::numeric_limits<u32>::max)()) {
        throw std::runtime_error("Native vertex stream exceeds supported 32-bit buffer size");
    }
    const GPUVAddr gpu_addr_end = native ? gpu_addr_begin + native_size : limit.Address() + 1;
    // EDEN_NX2_VERTEX_SKIP: a disabled or empty stream binds nothing whatever its address
    // translates to, and a stream range seen before reuses its translation and buffer while the
    // GPU page table and that buffer are unchanged (VertexBufferMemo). ~5,000 draws a frame
    // switch streams between meshes; each switch was a page table walk plus a buffer lookup.
    VertexBufferMemo* memo = nullptr;
    u64 map_epoch = 0;
    if (VertexSkipEnabled()) {
        if (array.enable == 0 || static_cast<u32>(gpu_addr_end - gpu_addr_begin) == 0) {
            channel_state->vertex_buffers[index] = NULL_BINDING;
            UpdateVertexBufferSlot(index, NULL_BINDING);
            // EDEN_NX2_VERTEX_CLEAN: a function of this stream's registers only (enable, address,
            // limit or native size), all in its dirty block: nothing to resolve again until one
            // is written. Disabled streams are never bound (BindHostVertexBuffers), so nothing
            // else clears this flag.
            if (Nx2VertexClean() != 0) {
                maxwell3d->dirty.flags[Dirty::VertexBuffer0 + index] = false;
                vertex_clean_mask |= 1u << index;
            }
            return;
        }
        // With accurate GPU fences FindBuffer also synchronizes the buffer's writes.
        if (!fence_accurate) {
            if (!vertex_memo) {
                vertex_memo = std::make_unique<VertexMemoLine[]>(VERTEX_MEMO_SIZE);
            }
            if (vertex_memo_owner != gpu_memory->GetID()) {
                vertex_memo_owner = gpu_memory->GetID();
                ++vertex_memo_epoch;
            }
            map_epoch = gpu_memory->MappingEpoch();
            // The page_table test is FindBuffer's own: a buffer created at device page 0
            // (ResolveOverlaps skips overlaps there, the inline index buffer) can take over the
            // pages of a buffer that is still alive. EDEN_NX2_VERTEX_FAST: page_table changes
            // only in ChangeRegister, which bumps buffer_layout_epoch, so an entry whose
            // layout_epoch is the current one passes it without loading from the 4 MiB table.
            const auto memo_holds = [&](const VertexBufferMemo& entry) {
                return entry.memo_epoch == vertex_memo_epoch && entry.map_epoch == map_epoch &&
                       entry.gpu_addr_begin == gpu_addr_begin &&
                       entry.gpu_addr_end == gpu_addr_end &&
                       entry.generation == vertex_memo_generations[entry.buffer_id.Value()] &&
                       ((Nx2VertexFast() && entry.layout_epoch == buffer_layout_epoch) ||
                        page_table[entry.device_addr >> CACHING_PAGEBITS] == entry.buffer_id);
            };
            const auto bind_entry = [&](const VertexBufferMemo& entry) {
                const Binding binding{
                    .device_addr = entry.device_addr,
                    .size = entry.size,
                    .buffer_id = entry.buffer_id,
                };
                channel_state->vertex_buffers[index] = binding;
                UpdateVertexBufferSlot(index, binding);
            };
            // EDEN_NX2_VERTEX_FAST: a stream marked dirty with the range it resolved last time.
            if (Nx2VertexFast() && memo_holds(vertex_stream_memo[index])) {
                bind_entry(vertex_stream_memo[index]);
                return;
            }
            memo = &vertex_memo[((gpu_addr_begin >> 8) ^ (gpu_addr_begin >> 20)) &
                                (VERTEX_MEMO_SIZE - 1)]
                        .entry;
            if (memo_holds(*memo)) {
                if (Nx2VertexFast()) {
                    // page_table names the buffer now (tested, or unchanged since it did).
                    memo->layout_epoch = buffer_layout_epoch;
                    vertex_stream_memo[index] = *memo;
                }
                bind_entry(*memo);
                return;
            }
        }
    }
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr_begin);
    const u32 address_size = static_cast<u32>(gpu_addr_end - gpu_addr_begin);
    u32 size = address_size; // TODO: Analyze stride and number of vertices
    if (array.enable == 0 || size == 0 || !device_addr) {
        channel_state->vertex_buffers[index] = NULL_BINDING;
        UpdateVertexBufferSlot(index, NULL_BINDING);
        return;
    }
    if (!gpu_memory->IsWithinGPUAddressRange(gpu_addr_end) || size >= 64_MiB) {
        size = static_cast<u32>(gpu_memory->MaxContinuousRange(gpu_addr_begin, size));
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    const Binding binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
    channel_state->vertex_buffers[index] = binding;
    UpdateVertexBufferSlot(index, binding);
    if (memo != nullptr) {
        const size_t slot = buffer_id.Value();
        if (slot >= vertex_memo_generations.size()) {
            vertex_memo_generations.resize(slot + 1);
        }
        *memo = VertexBufferMemo{
            .gpu_addr_begin = gpu_addr_begin,
            .gpu_addr_end = gpu_addr_end,
            .device_addr = *device_addr,
            .map_epoch = map_epoch,
            // ~u64{0} is never reached: a later hit then tests page_table as before.
            .layout_epoch = Nx2VertexFast() &&
                                    page_table[*device_addr >> CACHING_PAGEBITS] == buffer_id
                                ? buffer_layout_epoch
                                : ~u64{0},
            .size = size,
            .buffer_id = buffer_id,
            .generation = vertex_memo_generations[slot],
            .memo_epoch = vertex_memo_epoch,
        };
        if (Nx2VertexFast()) {
            vertex_stream_memo[index] = *memo;
        }
    }
}

template <class P>
void BufferCache<P>::UpdateDrawIndirect() {
    const auto update = [this](GPUVAddr gpu_addr, size_t size, Binding& binding) {
        const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!device_addr) {
            binding = NULL_BINDING;
            return;
        }
        binding = Binding{
            .device_addr = *device_addr,
            .size = static_cast<u32>(size),
            .buffer_id = FindBuffer(*device_addr, static_cast<u32>(size), false),
        };
    };
    if (current_draw_indirect->include_count) {
        update(current_draw_indirect->count_start_address, sizeof(u32),
               channel_state->count_buffer_binding);
    }
    update(current_draw_indirect->indirect_start_address, current_draw_indirect->buffer_size,
           channel_state->indirect_buffer_binding);
}

template <class P>
void BufferCache<P>::UpdateUniformBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_uniform_buffer_masks[stage], [&](u32 index) {
        Binding& binding = channel_state->uniform_buffers[stage][index];
        if (binding.buffer_id) {
            // Already updated
            return;
        }
        // Mark as dirty
        if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
            channel_state->dirty_uniform_buffers[stage] |= 1U << index;
        }
        // Resolve buffer
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    });
}

template <class P>
bool BufferCache<P>::ResolveStorageId(Binding& binding, StorageBufferEntry& entry, size_t owner,
                                      u64 mapping) {
    // Earlier slots can merge buffers. Capture the layout per slot, before any creation.
    const StorageBufferKey key{binding.device_addr, binding.gpu_addr, binding.size,
                               owner, mapping, buffer_layout_epoch};
    if (entry.key == key && entry.id && entry.id != NULL_BUFFER_ID) {
        binding.buffer_id = entry.id;
        return true;
    }
    binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    entry = {key, binding.buffer_id};
    return false;
}

template <class P>
void BufferCache<P>::UpdateStorageBuffers(size_t stage) {
    // EDEN_NX2_STORAGE_KEEP: a uniform light draw that did not bind storage buffers again
    // resolves the same bindings as the draw before. page_table is unchanged while
    // buffer_layout_epoch is (every Register / Unregister bumps it, DeleteBuffer's included), so
    // FindBuffer would return each binding's buffer again (with the accurate GPU fence it may wait
    // too: not skipped then); the GPU mappings and address space decide the segments, none then.
    auto& resolved = channel_state->storage_resolved[stage];
    const int keep = Nx2StorageKeep();
    const u64 layout_epoch = buffer_layout_epoch;
    const u64 map_epoch = gpu_memory->MappingEpoch();
    const size_t owner = gpu_memory->GetID();
    const bool unchanged = keep != 0 && resolved.valid && resolved.layout_epoch == layout_epoch &&
                           resolved.map_epoch == map_epoch && resolved.owner == owner &&
                           !fence_accurate;
    if (unchanged && keep != 2) {
        return;
    }
    std::array<BufferId, NUM_STORAGE_BUFFERS> kept_ids{};
    if (unchanged) {
        for (u32 index = 0; index < NUM_STORAGE_BUFFERS; ++index) {
            kept_ids[index] = channel_state->storage_buffers[stage][index].buffer_id;
        }
    }
    bool segmented = false;
    ForEachEnabledBit(channel_state->enabled_storage_buffers[stage], [&](u32 index) {
        // Resolve buffer
        Binding& binding = channel_state->storage_buffers[stage][index];
        if (keep != 2 && !fence_accurate && binding.device_addr &&
            binding.size && gpu_memory->UsesNativeTiling()) {
            if (ResolveStorageId(binding, graphics_ids[stage][index], owner, map_epoch)) {
                Nx2Profile::Add(Nx2Profile::Counter::GraphicsIdHits, 1);
            }
        } else {
            binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        }
        const BufferId buffer_id = binding.buffer_id;
        const bool is_written = ((channel_state->written_storage_buffers[stage] >> index) & 1) != 0;
        ResolveMultiRangeStorage(binding, is_written, graphics_segments);
        segmented |= binding.segment_count != 0;
        if (unchanged && kept_ids[index] != buffer_id) {
            static u32 reported{};
            if (reported++ < 16) {
                LOG_ERROR(HW_GPU,
                          "EDEN_NX2_STORAGE_KEEP: stage {} storage buffer {} resolved to {} "
                          "instead of {}",
                          stage, index, buffer_id.index, kept_ids[index].index);
            }
        }
    });
    // Kept only when resolving changed no layout (a buffer created on the way) and found no
    // segments (graphics_segments is cleared for every update).
    resolved = {
        .layout_epoch = layout_epoch,
        .map_epoch = map_epoch,
        .owner = owner,
        .valid = keep != 0 && !segmented && buffer_layout_epoch == layout_epoch &&
                 gpu_memory->MappingEpoch() == map_epoch,
    };
}

template <class P>
void BufferCache<P>::UpdateTextureBuffers(size_t stage) {
    ForEachEnabledBit(channel_state->enabled_texture_buffers[stage], [&](u32 index) {
        Binding& binding = channel_state->texture_buffers[stage][index];
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    });
}

template <class P>
void BufferCache<P>::UpdateTransformFeedbackBuffers() {
    if (maxwell3d->regs.transform_feedback_enabled == 0) {
        return;
    }
    for (u32 index = 0; index < NUM_TRANSFORM_FEEDBACK_BUFFERS; ++index) {
        UpdateTransformFeedbackBuffer(index);
    }
}

template <class P>
void BufferCache<P>::UpdateTransformFeedbackBuffer(u32 index) {
    const auto& binding = maxwell3d->regs.transform_feedback.buffers[index];
    const GPUVAddr gpu_addr = binding.Address() + binding.start_offset;
    const u32 size = binding.size;
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    if (binding.enable == 0 || size == 0 || !device_addr) {
        channel_state->transform_feedback_buffers[index] = NULL_BINDING;
        return;
    }
    const BufferId buffer_id = FindBuffer(*device_addr, size, false);
    channel_state->transform_feedback_buffers[index] = Binding{
        .device_addr = *device_addr,
        .size = size,
        .buffer_id = buffer_id,
    };
}

template <class P>
void BufferCache<P>::UpdateComputeUniformBuffers() {
    u32 fast_mask = 0;
    ForEachEnabledBit(channel_state->enabled_compute_uniform_buffer_mask, [&](u32 index) {
        Binding& binding = channel_state->compute_uniform_buffers[index];
        binding = NULL_BINDING;
        const auto& launch_desc = kepler_compute->launch_description;
        if (((launch_desc.const_buffer_enable_mask >> index) & 1) != 0) {
            const auto& cbuf = launch_desc.const_buffer_config[index];
            const auto address = cbuf.Address();
            const bool reuse = gpu_memory->UsesNativeTiling();
            auto& entry = uniform_addresses[index];
            const u64 epoch = reuse ? gpu_memory->MappingEpoch() : 0;
            if (reuse && entry.Matches(address, gpu_memory->GetID(), epoch)) {
                binding.device_addr = entry.device;
                binding.size = cbuf.size;
                Nx2Profile::Add(Nx2Profile::Counter::UniformAddressHits, 1);
            } else if (const auto device = gpu_memory->GpuToCpuAddress(address)) {
                binding.device_addr = *device;
                binding.size = cbuf.size;
                if (reuse) {
                    entry = {address, gpu_memory->GetID(), epoch, *device};
                }
            }
        }
        if constexpr (!IS_OPENGL) {
            const u32 bind_size =
                (std::min)(binding.size, (*channel_state->compute_uniform_buffer_sizes)[index]);
            if (!fence_accurate && binding.device_addr != 0 && bind_size != 0 &&
                bind_size <= channel_state->uniform_buffer_skip_cache_size &&
                !gpu_modified_ranges.Intersects(binding.device_addr, bind_size)) {
                fast_mask |= 1U << index;
                return;
            }
        }
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    });
    channel_state->fast_compute_uniform_buffers = fast_mask;
}

template <class P>
void BufferCache<P>::UpdateComputeStorageBuffers() {
    const bool reuse = reuse_compute_ids && !fence_accurate && gpu_memory->UsesNativeTiling();
    const size_t owner = reuse ? gpu_memory->GetID() : 0;
    const u64 mapping = reuse ? gpu_memory->MappingEpoch() : 0;
    ForEachEnabledBit(channel_state->enabled_compute_storage_buffers, [&](u32 index) {
        Binding& binding = channel_state->compute_storage_buffers[index];
        if (reuse && binding.device_addr && binding.size) {
            if (ResolveStorageId(binding, compute_ids[index], owner, mapping)) {
                Nx2Profile::Add(Nx2Profile::Counter::ComputeIdHits, 1);
            }
        } else {
            binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
        }
        const bool is_written =
            ((channel_state->written_compute_storage_buffers >> index) & 1) != 0;
        ResolveMultiRangeStorage(binding, is_written, compute_segments);
    });
}

template <class P>
void BufferCache<P>::UpdateComputeTextureBuffers() {
    ForEachEnabledBit(channel_state->enabled_compute_texture_buffers, [&](u32 index) {
        Binding& binding = channel_state->compute_texture_buffers[index];
        binding.buffer_id = FindBuffer(binding.device_addr, binding.size, false);
    });
}

template <class P>
void BufferCache<P>::MarkWrittenBuffer(BufferId buffer_id, DAddr device_addr, u32 size, bool needs_sync) {
    if constexpr (!IS_OPENGL) {
        if (needs_sync) {
            Buffer& buffer = slot_buffers[buffer_id];
            buffer.setWriteTick(runtime.CurrentTick());
        }
    }
    if (buffer_id != NULL_BUFFER_ID && size != 0) {
        slot_buffers[buffer_id].content_serial = ++next_content_serial;
    }
    static Common::Nx2Switch::Cache<bool> written_memo_cache;
    const bool written_memo_enabled =
        Common::Nx2Switch::DefaultOnCached(written_memo_cache, "EDEN_NX2_WRITTEN_MEMO");
    const DAddr end = device_addr + size;
    const bool can_memo = written_memo_enabled && size != 0 && end > device_addr &&
                          !read_download_ranges.Intersects(device_addr, size) &&
                          !early_landed_ranges.Intersects(device_addr, size) &&
                          !HasReadBackPagesIn(device_addr, size);
    WrittenMemoEntry* memo_entry = nullptr;
    u64 external_cpu_epoch = 0;
    u32 recent_set = 0;
    if (can_memo) {
        external_cpu_epoch = memory_tracker.ExternalCpuEpoch();
        recent_set = Tegra::g_nx2_recent_set.load(std::memory_order_acquire);
        const size_t slot = ((device_addr >> 6) ^ (device_addr >> 14)) & (WRITTEN_MEMO_SIZE - 1);
        memo_entry = &written_memo[slot];
        if (memo_entry->Covers(memory_tracker, device_addr, end, written_state_epoch, recent_set,
                               written_flush_epoch)) {
            Nx2Profile::Add(Nx2Profile::Counter::WrittenMemoHits, 1);
            if (SoftwareReadTrapsActive()) {
                ArmReadTraps(device_addr, size, "WrittenMemo");
            }
            written_since_indirect = true;
            return;
        }
    }
    Nx2Profile::Add(Nx2Profile::Counter::WrittenMemoMisses, 1);
    memory_tracker.MarkRegionAsGpuModified(device_addr, size);
    gpu_modified_ranges.Add(device_addr, size);
    ForgetRepairPages(device_addr, size);
    NoteMarkedPages(device_addr, size);
    if (Common::Nx2TestFixes::CopybackGuard()) {
        async_downloads.ForEachInRange(device_addr, size, [this](DAddr start, DAddr end, s32) {
            rewritten_downloads.Add(start, end - start);
        });
    }
    if (!read_downloads.empty()) [[unlikely]] {
        // The read downloads over it still land (their reads came before this write), but the
        // bytes stay GPU-modified, so a later read downloads them again.
        for (ReadDownload& download : read_downloads) {
            download.clean_ranges.Subtract(device_addr, size);
        }
        read_download_ranges.Subtract(device_addr, size);
    }
    if (!early_landed_ranges.Empty()) [[unlikely]] {
        early_landed_ranges.Subtract(device_addr, size);
    }
    NoteReadBackWrite(device_addr, size);
    written_since_indirect = true;
    const bool has_cpu_read = QueueDownload(device_addr, size, "MarkWrittenBuffer");
    if (Tegra::g_nx2_ampere.load(std::memory_order_relaxed)) {
        Tegra::Nx2MarkGpuWritten(device_addr, size);
    }
    if (memo_entry != nullptr) {
        *memo_entry = WrittenMemoEntry{
            .begin = device_addr,
            .end = end,
            .state_epoch = written_state_epoch,
            .flush_epoch = written_flush_epoch,
            .external_cpu_epoch = external_cpu_epoch,
            .recent_set = recent_set,
            .has_cpu_read = has_cpu_read,
        };
    }
}

template <class P>
BufferId BufferCache<P>::FindBuffer(DAddr device_addr, u32 size, bool sparse_compatible) {
    if (device_addr == 0) {
        return NULL_BUFFER_ID;
    }
    const u64 page = device_addr >> CACHING_PAGEBITS;
    const BufferId buffer_id = page_table[page];
    if (buffer_id) {
        Buffer& buffer = slot_buffers[buffer_id];
        if (buffer.IsInBounds(device_addr, size)) {
            const bool should_sync = fence_accurate;
            if (should_sync) {
                SynchronizeBufferWrites(buffer);
            }
            bool usable = true;
            if constexpr (requires { buffer.IsSparseCompatible(); }) {
                if (sparse_compatible && !buffer.IsSparseCompatible()) {
                    usable = false;
                }
            }
            if (usable) {
                return buffer_id;
            }
        }
    }
    return CreateBuffer(device_addr, size, sparse_compatible);
}

template <class P>
void BufferCache<P>::SynchronizeBufferWrites(Buffer& buffer) {
    if constexpr (!IS_OPENGL) {
        const u64 buffer_tick = buffer.getWriteTick();
        if (!runtime.IsFree(buffer_tick)) {
            runtime.Wait(buffer_tick);
        }
    }
}

template <class P>
typename BufferCache<P>::OverlapResult BufferCache<P>::ResolveOverlaps(DAddr device_addr,
                                                                       u32 wanted_size) {
    static constexpr int STREAM_LEAP_THRESHOLD = 16;
    boost::container::small_vector<BufferId, 16> overlap_ids;
    boost::container::small_vector<BufferId, 2> cut_ids;
    DAddr begin = device_addr;
    DAddr end = device_addr + wanted_size;
    const DAddr wanted_begin = begin;
    const DAddr wanted_end = end;
    // A buffer this large that shares no more than a page with the wanted range is not joined
    // but deleted, after what the GPU wrote of it is downloaded. Yoshi and the Mysterious Book
    // reads 4 MiB texel buffers from blocks laid end to end in its heap; joining each into the
    // buffer before it grew one past 3.5 GiB, copied whole for every block.
    // A buffer made this frame is always joined: callers resolve their ranges again after a
    // delete, and two large ranges of one draw sharing a page would otherwise cut each other
    // forever.
    static constexpr u64 CHAIN_LIMIT = 128_MiB;
    int stream_score = 0;
    bool has_stream_leap = false;
    auto expand_begin = [&](DAddr add_value) {
        static constexpr DAddr min_page = CACHING_PAGESIZE + Core::DEVICE_PAGESIZE;
        if (add_value > begin - min_page) {
            begin = min_page;
            device_addr = Core::DEVICE_PAGESIZE;
            return;
        }
        begin -= add_value;
        device_addr = begin - CACHING_PAGESIZE;
    };
    auto expand_end = [&](DAddr add_value) {
        static constexpr DAddr max_page = 1ULL << Tegra::MaxwellDeviceMemoryManager::AS_BITS;
        if (add_value > max_page - end) {
            end = max_page;
            return;
        }
        end += add_value;
    };
    if (begin == 0) {
        return OverlapResult{
            .ids = std::move(overlap_ids),
            .cut = std::move(cut_ids),
            .begin = begin,
            .end = end,
            .has_stream_leap = has_stream_leap,
        };
    }
    for (; device_addr >> CACHING_PAGEBITS < Common::DivCeil(end, CACHING_PAGESIZE);
         device_addr += CACHING_PAGESIZE) {
        const BufferId overlap_id = page_table[device_addr >> CACHING_PAGEBITS];
        if (!overlap_id) {
            continue;
        }
        Buffer& overlap = slot_buffers[overlap_id];
        if (overlap.IsPicked()) {
            continue;
        }
        const DAddr overlap_device_addr = overlap.CpuAddr();
        if (overlap.SizeBytes() >= CHAIN_LIMIT &&
            std::ranges::find(frame_created_buffers, overlap_id) == frame_created_buffers.end()) {
            const DAddr shared_begin = (std::max)(overlap_device_addr, wanted_begin);
            const DAddr shared_end =
                (std::min)(overlap_device_addr + overlap.SizeBytes(), wanted_end);
            if (shared_end <= shared_begin + CACHING_PAGESIZE) {
                overlap.Pick();
                cut_ids.push_back(overlap_id);
                continue;
            }
        }
        overlap_ids.push_back(overlap_id);
        overlap.Pick();
        const bool expands_left = overlap_device_addr < begin;
        if (expands_left) {
            begin = overlap_device_addr;
        }
        const DAddr overlap_end = overlap_device_addr + overlap.SizeBytes();
        const bool expands_right = overlap_end > end;
        if (overlap_end > end) {
            end = overlap_end;
        }
        stream_score += overlap.StreamScore();
        if (stream_score > STREAM_LEAP_THRESHOLD && !has_stream_leap) {
            // When this memory region has been joined a bunch of times, we assume it's being used
            // as a stream buffer. Increase the size to skip constantly recreating buffers.
            has_stream_leap = true;
            if (expands_right) {
                expand_begin(CACHING_PAGESIZE * 128);
            }
            if (expands_left) {
                expand_end(CACHING_PAGESIZE * 128);
            }
        }
    }
    return OverlapResult{
        .ids = std::move(overlap_ids),
        .cut = std::move(cut_ids),
        .begin = begin,
        .end = end,
        .has_stream_leap = has_stream_leap,
    };
}

template <class P>
void BufferCache<P>::JoinOverlap(BufferId new_buffer_id, BufferId overlap_id,
                                 bool accumulate_stream_score) {
    Buffer& new_buffer = slot_buffers[new_buffer_id];
    Buffer& overlap = slot_buffers[overlap_id];
    if (accumulate_stream_score) {
        new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
    }
    boost::container::small_vector<BufferCopy, 10> copies;
    const size_t dst_base_offset = overlap.CpuAddr() - new_buffer.CpuAddr();
    copies.push_back(BufferCopy{
        .src_offset = 0,
        .dst_offset = dst_base_offset,
        .size = overlap.SizeBytes(),
    });
    new_buffer.MarkUsage(copies[0].dst_offset, copies[0].size);
    runtime.CopyBuffer(new_buffer, overlap, copies, true);
#ifdef YUZU_LEGACY
    if (immediately_free)
        runtime.Finish();
#endif
    DeleteBuffer(overlap_id, true);
}

template <class P>
BufferId BufferCache<P>::CreateBuffer(DAddr device_addr, u32 wanted_size,
                                      bool sparse_compatible) {
    DAddr device_addr_end = Common::AlignUp(device_addr + wanted_size, CACHING_PAGESIZE);
    device_addr = Common::AlignDown(device_addr, CACHING_PAGESIZE);
    wanted_size = static_cast<u32>(device_addr_end - device_addr);
    const OverlapResult overlap = ResolveOverlaps(device_addr, wanted_size);
    for (const BufferId cut_id : overlap.cut) {
        DownloadBufferMemory(slot_buffers[cut_id]);
        DeleteBuffer(cut_id);
    }
    const u32 size = static_cast<u32>(overlap.end - overlap.begin);
    const BufferId new_buffer_id =
        slot_buffers.insert(runtime, overlap.begin, size, sparse_compatible);
    frame_created_buffers.push_back(new_buffer_id);
    auto& new_buffer = slot_buffers[new_buffer_id];
    const size_t size_bytes = new_buffer.SizeBytes();
    new_buffer.content_serial = ++next_content_serial;
    runtime.ClearBuffer(new_buffer, 0, size_bytes, 0);
    new_buffer.MarkUsage(0, size_bytes);
    for (const BufferId overlap_id : overlap.ids) {
        JoinOverlap(new_buffer_id, overlap_id, !overlap.has_stream_leap);
    }
    Register(new_buffer_id);
    TouchBuffer(new_buffer, new_buffer_id);
    return new_buffer_id;
}

template <class P>
void BufferCache<P>::Register(BufferId buffer_id) {
    ChangeRegister<true>(buffer_id);
}

template <class P>
void BufferCache<P>::Unregister(BufferId buffer_id) {
    ChangeRegister<false>(buffer_id);
}

template <class P>
template <bool insert>
void BufferCache<P>::ChangeRegister(BufferId buffer_id) {
    Buffer& buffer = slot_buffers[buffer_id];
    const auto size = buffer.SizeBytes();
    if (insert) {
        buffer_bytes += Common::AlignUp(size, 1024);
        total_used_memory += Common::AlignUp(size, 1024);
        buffer.setLRUID(lru_cache.Insert(buffer_id, frame_tick));
    } else {
        buffer_bytes -= Common::AlignUp(size, 1024);
        total_used_memory -= Common::AlignUp(size, 1024);
        lru_cache.Free(buffer.getLRUID());
    }
    const DAddr device_addr_begin = buffer.CpuAddr();
    const DAddr device_addr_end = device_addr_begin + size;
    const u64 page_begin = device_addr_begin / CACHING_PAGESIZE;
    const u64 page_end = Common::DivCeil(device_addr_end, CACHING_PAGESIZE);
    // EDEN_NX2_VERTEX_FAST: vertex memo entries take page_table as unchanged while this holds.
    ++buffer_layout_epoch;
    for (u64 page = page_begin; page != page_end; ++page) {
        if constexpr (insert) {
            page_table[page] = buffer_id;
        } else {
            page_table[page] = BufferId{};
        }
    }
}

template <class P>
void BufferCache<P>::TouchBuffer(Buffer& buffer, BufferId buffer_id) noexcept {
    if (buffer_id != NULL_BUFFER_ID) {
        // The LRU list moves a buffer to its end once per frame tick (Touch returns at once when
        // its item already has the tick), but finding the item is two dependent loads into a
        // std::deque of one-item blocks, for each of ~20 bindings a draw (~2.8% of the GPU thread
        // on title 1). The tick each slot was last touched in, kept in a flat array, skips that;
        // a slot reused within the tick holds a buffer inserted with this tick, which Touch
        // skips too. EDEN_NX2_TOUCH_SKIP=0 turns it off.
        static Common::Nx2Switch::Cache<bool> touch_skip_cache;
        const bool touch_skip =
            Common::Nx2Switch::DefaultOnCached(touch_skip_cache, "EDEN_NX2_TOUCH_SKIP");
        if (touch_skip) {
            const size_t index = buffer_id.index;
            if (index < touch_ticks.size()) {
                if (touch_ticks[index] == frame_tick) {
                    return;
                }
            } else {
                touch_ticks.resize(index + 1 + index / 2, ~u64{});
            }
            touch_ticks[index] = frame_tick;
        }
        lru_cache.Touch(buffer.getLRUID(), frame_tick);
    }
}

template <class P>
std::pair<DAddr, u64> BufferCache<P>::UploadRun(Buffer& buffer, DAddr device_addr, u64 size) {
    const auto [run_addr, run_size] = memory_tracker.UploadRun(device_addr, size);
    if (run_size <= size) {
        return {device_addr, size};
    }
    const DAddr buffer_begin = buffer.CpuAddr();
    DAddr begin = (std::max)(static_cast<DAddr>(run_addr), buffer_begin);
    DAddr end = (std::min)(static_cast<DAddr>(run_addr + run_size),
                           static_cast<DAddr>(buffer_begin + buffer.SizeBytes()));
    // Bytes this frame's draws read already would keep the whole upload behind them.
    const auto can_take = [&](DAddr first, DAddr last) {
        const std::array<BufferCopy, 1> copy{BufferCopy{
            .src_offset = 0,
            .dst_offset = first - buffer_begin,
            .size = last - first,
        }};
        return !IsRegionGpuModified(first, last - first) && runtime.CanReorderUpload(buffer, copy);
    };
    const DAddr first_page = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
    const DAddr last_page = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
    if (begin >= first_page || !can_take(begin, first_page)) {
        begin = device_addr;
    }
    if (end <= last_page || !can_take(last_page, end)) {
        end = device_addr + size;
    }
    if (begin != device_addr || end != device_addr + size) {
        ++write_run_stats.uploads;
        write_run_stats.uploaded += (Common::AlignUp(end, DEVICE_PAGESIZE) -
                                     Common::AlignDown(begin, DEVICE_PAGESIZE) -
                                     (last_page - first_page)) /
                                    DEVICE_PAGESIZE;
    }
    return {begin, end - begin};
}

template <class P>
void BufferCache<P>::RepairPage(Nx2BufferRepair::Entry& entry) {
    const DAddr page = entry.page;
    if (memory_tracker.IsRegionCpuModified(page, DEVICE_PAGESIZE)) {
        return; // Its next use uploads it.
    }
    const u8* const guest = device_memory.template GetPointer<u8>(page);
    if (guest == nullptr) {
        return;
    }
    auto& stats = buffer_repair.stats;
    ++stats.checked;
    const auto& kept = *entry.bytes;
    if (std::memcmp(guest, kept.data(), DEVICE_PAGESIZE) == 0) {
        return;
    }
    memory_tracker.MarkRegionAsWrittenTracked(page, DEVICE_PAGESIZE);
    NoteUniformWrite(page, DEVICE_PAGESIZE);
    NoteGuestChange(page, DEVICE_PAGESIZE);
    bool queued = false;
    if (VideoCore::g_pending_cpu_writes != nullptr) {
        VideoCore::g_pending_cpu_writes(
            VideoCore::g_pending_cpu_writes_context, [&](DAddr addr, u64 size) {
                queued |= addr < page + DEVICE_PAGESIZE && addr + size > page;
            });
    }
    if (queued) {
        ++stats.late;
        return;
    }
    ++stats.missed;
    if (!buffer_repair.TakeLine(frame_tick)) {
        return;
    }
    size_t first = 0;
    size_t last = 0;
    size_t changed = 0;
    for (size_t offset = 0; offset < DEVICE_PAGESIZE; offset += sizeof(u32)) {
        if (std::memcmp(guest + offset, kept.data() + offset, sizeof(u32)) != 0) {
            first = changed++ == 0 ? offset : first;
            last = offset;
        }
    }
    u32 old_word;
    u32 new_word;
    std::memcpy(&old_word, kept.data() + first, sizeof(u32));
    std::memcpy(&new_word, guest + first, sizeof(u32));
    LOG_WARNING(HW_GPU,
                "Buffer repair: page {:#x} changed without a notice ({} so far): {} words in "
                "+{:#x}..{:#x}, the first {:#x} -> {:#x}; watched {} times; page: {}",
                page, stats.missed, changed, first, last + sizeof(u32), old_word, new_word,
                device_memory.WatchCount(page), Common::Nx2PageTrail::Describe(guest));
}

template <class P>
void BufferCache<P>::RepairRange(DAddr device_addr, u64 size) {
    if (size == 0) {
        return;
    }
    const DAddr begin = Common::AlignDown(device_addr, DEVICE_PAGESIZE);
    const DAddr end = Common::AlignUp(device_addr + size, DEVICE_PAGESIZE);
    if (!buffer_repair.WantsCheck(begin, end, frame_tick)) {
        return;
    }
    for (DAddr page = begin; page < end; page += DEVICE_PAGESIZE) {
        if (buffer_repair.checks_this_frame >= Nx2BufferRepair::MaxChecksPerFrame) {
            return;
        }
        auto* const entry = buffer_repair.Find(page);
        if (entry != nullptr && entry->checked_frame != frame_tick) {
            entry->checked_frame = frame_tick;
            ++buffer_repair.checks_this_frame;
            RepairPage(*entry);
        }
    }
}

template <class P>
void BufferCache<P>::RecordGpuPageCheck() {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        if (gpu_page_checks.size() >= 8) {
            return;
        }
        Common::RangeSet<DAddr> queued;
        if (VideoCore::g_pending_cpu_writes != nullptr) {
            VideoCore::g_pending_cpu_writes(
                VideoCore::g_pending_cpu_writes_context,
                [&queued](DAddr addr, u64 size) { queued.Add(addr, size); });
        }
        GpuPageCheck check{};
        std::vector<std::pair<BufferId, BufferCopy>> copies;
        size_t num_pages = 0;
        const auto add_page = [&](DAddr page) {
            const BufferId buffer_id = page_table[page >> CACHING_PAGEBITS];
            if (!buffer_id || !slot_buffers[buffer_id].IsInBounds(page, DEVICE_PAGESIZE) ||
                memory_tracker.IsRegionCpuModified(page, DEVICE_PAGESIZE) ||
                buffer_repair.HoldsReports(page) || queued.Intersects(page, DEVICE_PAGESIZE)) {
                return;
            }
            const u8* const guest = device_memory.template GetPointer<u8>(page);
            if (guest == nullptr) {
                return;
            }
            const DAddr buffer_addr = slot_buffers[buffer_id].CpuAddr();
            const auto* const entry = buffer_repair.Find(page);
            const KeptBytes kept =
                entry == nullptr ? KeptBytes::None
                : std::memcmp(entry->bytes->data(), guest, DEVICE_PAGESIZE) == 0
                    ? KeptBytes::Same
                    : KeptBytes::Different;
            // Not what the GPU wrote and guest memory does not have yet.
            const auto add_piece = [&](DAddr start, DAddr end) {
                if (start >= end) {
                    return;
                }
                const u64 offset = check.guest.size();
                const u64 size = end - start;
                check.pieces.push_back({start, size, offset, kept});
                check.guest.insert(check.guest.end(), guest + (start - page),
                                   guest + (end - page));
                const u64 src_offset = start - buffer_addr;
                if (!copies.empty() && copies.back().first == buffer_id &&
                    copies.back().second.src_offset + copies.back().second.size == src_offset) {
                    copies.back().second.size += size;
                    return;
                }
                copies.emplace_back(buffer_id, BufferCopy{
                                                   .src_offset = src_offset,
                                                   .dst_offset = offset,
                                                   .size = size,
                                               });
            };
            DAddr next = page;
            gpu_modified_ranges.ForEachInRange(page, DEVICE_PAGESIZE, [&](DAddr start, DAddr end) {
                add_piece(next, start);
                next = end;
            });
            add_piece(next, page + DEVICE_PAGESIZE);
            ++num_pages;
        };
        for (const DAddr page : std::exchange(buffer_repair.second_looks, {})) {
            add_page(page);
        }
        auto& round = buffer_repair.round;
        if (round.empty()) {
            ++buffer_repair.stats.gpu_rounds;
            for (const auto [buffer_id, buffer] : slot_buffers) {
                if (buffer_id != NULL_BUFFER_ID && buffer_id != inline_buffer_id) {
                    round.emplace_back(buffer->CpuAddr(), buffer->CpuAddr() + buffer->SizeBytes());
                }
            }
        }
        // Pages passed over cost little, but not nothing.
        for (size_t visits = 0; num_pages < Nx2BufferRepair::GpuPagesPerFrame && !round.empty() &&
                                visits < 8 * Nx2BufferRepair::GpuPagesPerFrame;
             ++visits) {
            auto& [next, end] = round.back();
            if (next >= end) {
                round.pop_back();
                continue;
            }
            add_page(next);
            next += DEVICE_PAGESIZE;
        }
        if (copies.empty()) {
            return;
        }
        buffer_repair.stats.gpu_checked += num_pages;
        check.staging = runtime.DownloadStagingBuffer(check.guest.size(), true);
        std::vector<BufferCopy> batch;
        for (size_t i = 0; i < copies.size();) {
            const BufferId buffer_id = copies[i].first;
            Buffer& buffer = slot_buffers[buffer_id];
            batch.clear();
            for (; i < copies.size() && copies[i].first == buffer_id; ++i) {
                BufferCopy copy = copies[i].second;
                // A later upload must not be recorded in front of this copy.
                buffer.MarkUsage(copy.src_offset, copy.size);
                copy.dst_offset += check.staging.offset;
                batch.push_back(copy);
            }
            runtime.CopyBuffer(check.staging.buffer, buffer, batch, true);
        }
        check.tick = runtime.CurrentTick();
        gpu_page_checks.push_back(std::move(check));
    }
}

template <class P>
void BufferCache<P>::CompareGpuPageChecks() {
    if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
        while (!gpu_page_checks.empty() && runtime.IsFree(gpu_page_checks.front().tick)) {
            GpuPageCheck& check = gpu_page_checks.front();
            const u8* const gpu = check.staging.mapped_span.data();
            for (const auto& piece : check.pieces) {
                const u8* const guest = check.guest.data() + piece.offset;
                if (std::memcmp(guest, gpu + piece.offset, piece.size) != 0) {
                    ReportGpuPage(piece.addr, piece.size, guest, gpu + piece.offset, piece.kept);
                }
            }
            async_buffers_death_ring.emplace_back(check.staging);
            gpu_page_checks.pop_front();
        }
    }
}

template <class P>
void BufferCache<P>::ReportGpuPage(DAddr addr, u64 size, const u8* guest, const u8* gpu,
                                   KeptBytes kept) {
    const DAddr page = Common::AlignDown(addr, DEVICE_PAGESIZE);
    auto& stats = buffer_repair.stats;
    if (!buffer_repair.ConfirmDifference(page, frame_tick)) {
        ++stats.gpu_first;
        return;
    }
    const char* cause;
    if (kept == KeptBytes::None) {
        // Which side is right is not known: only logged, once a page.
        if (!buffer_repair.FirstReport(page)) {
            return;
        }
        ++stats.gpu_other;
        cause = "GPU data was there before, or it was never uploaded whole; left as it is";
    } else {
        if (kept == KeptBytes::Same) {
            ++stats.gpu_lost;
            cause = "its upload had the right bytes and was lost or overwritten; uploaded again";
        } else {
            ++stats.gpu_missed;
            cause = "the game changed it without a notice; uploaded again";
        }
        if (!memory_tracker.IsRegionCpuModified(page, DEVICE_PAGESIZE)) {
            memory_tracker.MarkRegionAsWrittenTracked(page, DEVICE_PAGESIZE);
            NoteUniformWrite(page, DEVICE_PAGESIZE);
            NoteGuestChange(page, DEVICE_PAGESIZE);
        }
    }
    if (!buffer_repair.TakeLine(frame_tick)) {
        return;
    }
    u64 first = size;
    u64 last = 0;
    u64 changed = 0;
    for (u64 i = 0; i < size; ++i) {
        if (guest[i] != gpu[i]) {
            first = (std::min)(first, i);
            last = i;
            ++changed;
        }
    }
    const auto word_at = [&](const u8* bytes) {
        u32 word = 0;
        std::memcpy(&word, bytes + first, (std::min)(sizeof(word), static_cast<size_t>(size - first)));
        return word;
    };
    const u8* const host = device_memory.template GetPointer<u8>(page);
    LOG_WARNING(HW_GPU,
                "GPU buffer check: page {:#x} is wrong on the GPU: {} bytes in +{:#x}..{:#x}, the "
                "first {:#x} instead of {:#x}: {}; page: {}",
                page, changed, addr - page + first, addr - page + last + 1, word_at(gpu),
                word_at(guest), cause,
                host != nullptr ? Common::Nx2PageTrail::Describe(host) : "unmapped");
}

template <class P>
void BufferCache<P>::ReportRepairStats() {
    const auto& stats = buffer_repair.stats;
    LOG_INFO(HW_GPU,
             "Buffer repair: {} pages kept, {} checks at use: {} changed without a notice, {} with "
             "it still queued. GPU buffer check: {} pages read back, {} rounds: {} lost or "
             "overwritten uploads, {} missed writes, {} others wrong ({} differed at first look)",
             buffer_repair.KeptPages(), stats.checked, stats.missed, stats.late, stats.gpu_checked,
             stats.gpu_rounds, stats.gpu_lost, stats.gpu_missed, stats.gpu_other, stats.gpu_first);
}

template <class P>
void BufferCache<P>::ReadKeepingPages(DAddr device_addr, u8* dest, u64 size) {
    const DAddr limit = device_addr + size;
    for (DAddr start = device_addr; start < limit;) {
        const DAddr end =
            (std::min)(limit, Common::AlignDown(start, DEVICE_PAGESIZE) + DEVICE_PAGESIZE);
        auto* const kept = end - start == DEVICE_PAGESIZE ? buffer_repair.Take(start) : nullptr;
        if (kept != nullptr) {
            device_memory.ReadBlockUnsafe(start, kept->data(), DEVICE_PAGESIZE);
            std::memcpy(dest, kept->data(), DEVICE_PAGESIZE);
        } else {
            buffer_repair.Forget(start, end - start);
            device_memory.ReadBlockUnsafe(start, dest, end - start);
        }
        dest += end - start;
        start = end;
    }
}

template <class P>
bool BufferCache<P>::SynchronizeBuffer(Buffer& buffer, DAddr device_addr, u32 size) {
    if (Common::Nx2TestFixes::BufferRepair()) [[unlikely]] {
        RepairRange(device_addr, size);
    }
#ifdef __ANDROID__
    const bool use_optimized_vertex_buffers = Settings::values.use_optimized_vertex_buffers.GetValue();
#else
    constexpr bool use_optimized_vertex_buffers = true;
#endif

    if (use_optimized_vertex_buffers) {
        // EDEN_NX2_SYNC_MEMO: every draw synchronizes each vertex stream, the index buffer and
        // each storage buffer again (~12.8% of the split back on the wide view, uploads ~0.2%).
        // A range this call left clean stays clean while no call could set a CPU or untracked
        // bit in it: the tracker's CPU-set epoch is unchanged (one compare) or none of its 4 MiB
        // regions was stamped since (any CPU-modified marking there, DeleteBuffer's included).
        // Until then the walk below would find nothing, and true is what it returns then.
        SyncMemo* memo = nullptr;
        const u64 sync_epoch = memory_tracker.CpuSetEpoch();
        const DAddr range_end = device_addr + size;
        const auto memo_holds = [&] {
            return memo->epoch != 0 &&
                   memory_tracker.UnsetSince(memo->begin, memo->end - memo->begin, memo->epoch);
        };
        // EDEN_NX2_SYNC_SKIP=2 still walks a remembered range and reports any upload found there.
        bool memo_hit = false;
        bool memo_missed = false; // Counted only while profiling (EDEN_NX2_GPU_PROFILE)
        // EDEN_NX2_SYNC_SETS: the range's pages, looked up in sync_sets instead of sync_memo.
        SyncMemoSets::Set* memo_set = nullptr;
        u32 first_page{};
        u32 end_page{};
        if (Nx2SyncMemo() && size != 0) {
            static u64 syncs{};
            static u64 skipped{};
            if ((++syncs & ((u64{1} << 22) - 1)) == 0) {
                LOG_INFO(HW_GPU, "Buffer sync memo: {} of {} synchronizations skipped", skipped,
                         syncs);
            }
            const int sets_mode = Nx2SyncSets();
            if (sets_mode != 0 && SyncMemoSets::Pages(device_addr, size, first_page, end_page)) {
                memo_set = &sync_sets.SetOf(device_addr);
                const auto query_holds = [&](u64 epoch) {
                    return memory_tracker.UnsetSince(device_addr, size, epoch);
                };
                if (SyncMemoSets::Find(*memo_set, first_page, end_page, query_holds) != nullptr) {
                    ++skipped;
                    Nx2Profile::Add(Nx2Profile::Counter::SyncMemoHits, 1);
                    if (Nx2SyncSkipMode() != 2 && sets_mode != 2) {
                        return true;
                    }
                    memo_hit = true;
                } else if (Nx2Profile::Enabled()) {
                    memo_missed = true;
                    static constexpr std::array kinds{
                        Nx2Profile::Counter::SyncMemoMissEmpty,
                        Nx2Profile::Counter::SyncMemoMissStamped,
                        Nx2Profile::Counter::SyncMemoMissPartial,
                        Nx2Profile::Counter::SyncMemoMissOther,
                    };
                    Nx2Profile::Add(kinds[SyncMemoSets::MissKind(*memo_set, first_page, end_page)],
                                    1);
                }
            } else if (sets_mode == 0) {
                memo = &sync_memo[((device_addr >> CACHING_PAGEBITS) ^ (device_addr >> 26)) &
                                  (SYNC_MEMO_SIZE - 1)];
                // Only the range's own regions: one stamped elsewhere in a joined memo is no
                // change here.
                if (memo->epoch != 0 && memo->begin <= device_addr && range_end <= memo->end &&
                    memory_tracker.UnsetSince(device_addr, size, memo->epoch)) {
                    ++skipped;
                    Nx2Profile::Add(Nx2Profile::Counter::SyncMemoHits, 1);
                    if (Nx2SyncSkipMode() != 2) {
                        return true;
                    }
                    memo_hit = true;
                } else if (Nx2Profile::Enabled()) {
                    // Why: no range yet, another range in the slot (a collision), one
                    // overlapping or touching this (not covering it), or this range's regions
                    // stamped since.
                    memo_missed = true;
                    Nx2Profile::Add(memo->epoch == 0 ? Nx2Profile::Counter::SyncMemoMissEmpty
                                    : memo->begin <= device_addr && range_end <= memo->end
                                        ? Nx2Profile::Counter::SyncMemoMissStamped
                                    : memo->begin <= range_end && device_addr <= memo->end
                                        ? Nx2Profile::Counter::SyncMemoMissPartial
                                        : Nx2Profile::Counter::SyncMemoMissOther,
                                    1);
                }
            }
        }
        upload_copies.clear();
        u64 total_size_bytes = 0;
        u64 largest_copy = 0;
        const DAddr buffer_start = buffer.cpu_addr_cached;
        const bool rearm_traps = Common::Nx2TestFixes::TrapRearmFull();
        boost::container::small_vector<std::pair<DAddr, u64>, 4> gpu_kept;
        const auto add_upload = [&](DAddr start, DAddr end) {
            if (start == end) return;
            const u64 range_size = end - start;
            upload_copies.push_back(BufferCopy{
                .src_offset = total_size_bytes,
                .dst_offset = start - buffer_start,
                .size = range_size,
            });
            total_size_bytes += range_size;
            largest_copy = (std::max)(largest_copy, range_size);
        };
        DAddr upload_begin = device_addr;
        u64 upload_size = size;
        if (Nx2WriteRunsMode() == 1) {
            std::tie(upload_begin, upload_size) = UploadRun(buffer, device_addr, size);
        }
        memory_tracker.ForEachUploadRange(upload_begin, upload_size, [&](u64 device_addr_out, u64 range_size) {
            DAddr upload_start = device_addr_out;
            gpu_modified_ranges.ForEachInRange(device_addr_out, range_size, [&](DAddr gpu_start, DAddr gpu_end) {
                add_upload(upload_start, gpu_start);
                upload_start = gpu_end;
                if (rearm_traps) {
                    gpu_kept.emplace_back(gpu_start, gpu_end - gpu_start);
                }
            });
            add_upload(upload_start, device_addr_out + range_size);
        });
        // These pages are tracked again: a read meanwhile may have used up their traps.
        for (const auto& [kept_addr, kept_size] : gpu_kept) {
            RearmReadTraps(kept_addr, kept_size, "SynchronizeBuffer");
        }
        if (memo_set != nullptr && memory_tracker.CpuSetEpoch() == sync_epoch) {
            // ForEachUploadRange cleared the CPU and untracked bits of every page the range
            // touches (whole-page masks) and nothing could set one since.
            SyncMemoSets::Store(*memo_set, first_page, end_page, sync_epoch,
                                [&](u64 begin, u64 bytes, u64 epoch) {
                                    return memory_tracker.UnsetSince(begin, bytes, epoch);
                                });
        }
        if (memo != nullptr && memory_tracker.CpuSetEpoch() == sync_epoch) {
            // ForEachUploadRange cleared the CPU and untracked bits of every page in the range and
            // nothing could set one since. A remembered range that overlaps or touches it and
            // still holds is clean now too: keep their union.
            if (memo->begin <= range_end && device_addr <= memo->end && memo_holds()) {
                memo->begin = (std::min)(memo->begin, device_addr);
                memo->end = (std::max)(memo->end, range_end);
            } else {
                memo->begin = device_addr;
                memo->end = range_end;
            }
            memo->epoch = sync_epoch;
        }
        if (memo_missed && total_size_bytes != 0) {
            Nx2Profile::Add(Nx2Profile::Counter::SyncMemoMissUploaded, 1);
        }
        if (memo_hit && total_size_bytes != 0) {
            static bool reported = false;
            if (!reported) {
                reported = true;
                LOG_ERROR(HW_GPU, "EDEN_NX2_SYNC_MEMO: remembered range {:#x}+{:#x} uploads {:#x} bytes",
                          device_addr, size, total_size_bytes);
            }
        }
        if (total_size_bytes == 0) {
            return true;
        }
        const std::span<BufferCopy> copies_span(upload_copies.data(), upload_copies.size());
        UploadMemory(buffer, total_size_bytes, largest_copy, copies_span);
        any_buffer_uploaded = true;
        return false;
    } else {
        boost::container::small_vector<BufferCopy, 4> copies;
        u64 total_size_bytes = 0;
        u64 largest_copy = 0;
        DAddr buffer_start = buffer.CpuAddr();
        memory_tracker.ForEachUploadRange(device_addr, size, [&](u64 device_addr_out, u64 range_size) {
            copies.push_back(BufferCopy{
                .src_offset = total_size_bytes,
                .dst_offset = device_addr_out - buffer_start,
                .size = range_size,
            });
            total_size_bytes += range_size;
            largest_copy = (std::max)(largest_copy, range_size);
        });
        if (total_size_bytes == 0) {
            return true;
        }
        const std::span<BufferCopy> copies_span(copies.data(), copies.size());
        UploadMemory(buffer, total_size_bytes, largest_copy, copies_span);
        return false;
    }
}

template <class P>
void BufferCache<P>::UploadMemory(Buffer& buffer, u64 total_size_bytes, u64 largest_copy,
                                  std::span<BufferCopy> copies) {
    buffer.content_serial = ++next_content_serial;
    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        MappedUploadMemory(buffer, total_size_bytes, copies);
    } else {
        ImmediateUploadMemory(buffer, largest_copy, copies);
    }
}

template <class P>
void BufferCache<P>::ImmediateUploadMemory([[maybe_unused]] Buffer& buffer,
                                           [[maybe_unused]] u64 largest_copy,
                                           [[maybe_unused]] std::span<const BufferCopy> copies) {
    if constexpr (!USE_MEMORY_MAPS_FOR_UPLOADS) {
        std::span<u8> immediate_buffer;
        for (const BufferCopy& copy : copies) {
            std::span<const u8> upload_span;
            const DAddr device_addr = buffer.CpuAddr() + copy.dst_offset;
            if (IsRangeGranular(device_addr, copy.size)) {
                auto* const ptr = device_memory.GetPointer<u8>(device_addr);
                if (ptr != nullptr) {
                    upload_span = std::span(ptr, copy.size);
                }
            } else {
                if (immediate_buffer.empty()) {
                    immediate_buffer = ImmediateBuffer(largest_copy);
                }
                device_memory.ReadBlockUnsafe(device_addr, immediate_buffer.data(), copy.size);
                upload_span = immediate_buffer.subspan(0, copy.size);
            }
            buffer.ImmediateUpload(copy.dst_offset, upload_span);
        }
    }
}

template <class P>
void BufferCache<P>::MappedUploadMemory([[maybe_unused]] Buffer& buffer,
                                        [[maybe_unused]] u64 total_size_bytes,
                                        [[maybe_unused]] std::span<BufferCopy> copies) {
    if constexpr (USE_MEMORY_MAPS) {
        auto upload_staging = runtime.UploadStagingBuffer(total_size_bytes);
        const std::span<u8> staging_pointer = upload_staging.mapped_span;
        for (BufferCopy& copy : copies) {
            u8* const src_pointer = staging_pointer.data() + copy.src_offset;
            const DAddr device_addr = buffer.CpuAddr() + copy.dst_offset;
            if (Common::Nx2TestFixes::BufferRepair()) [[unlikely]] {
                ReadKeepingPages(device_addr, src_pointer, copy.size);
            } else {
                device_memory.ReadBlockUnsafe(device_addr, src_pointer, copy.size);
            }
            // Large uploads are mostly geometry the host GPU now has its own copy of.
            if (copy.size >= (u64{256} << 10)) {
                uploaded_buffer_ranges.emplace_back(device_addr, copy.size);
            }
            // Apply the staging offset
            copy.src_offset += upload_staging.offset;
        }
        const bool can_reorder = runtime.CanReorderUpload(buffer, copies);
        runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true, can_reorder);
        MarkUploaded(buffer, copies);
    }
}

template <class P>
void BufferCache<P>::MarkUploaded(Buffer& buffer, std::span<const BufferCopy> copies) {
    // An upload that stayed in this command buffer (its region was in use, or the stream buffer
    // was full) did not mark its bytes: a later upload to them was reordered in front of it, and
    // this older copy overwrote the newer data.
    for (const BufferCopy& copy : copies) {
        buffer.MarkUsage(copy.dst_offset, copy.size);
    }
}

template <class P>
bool BufferCache<P>::InlineMemory(DAddr dest_address, size_t copy_size,
                                  std::span<const u8> inlined_buffer) {
    NoteUniformWrite(dest_address, copy_size);
    Nx2UniformCensus::Add(Nx2UniformCensus::InlineWrites, 1);
    Nx2UniformCensus::Add(Nx2UniformCensus::InlineWriteBytes, copy_size);
    const bool is_dirty = IsRegionRegistered(dest_address, copy_size);
    if (!is_dirty) {
        return false;
    }
    DAddr aligned_start = Common::AlignDown(dest_address, DEVICE_PAGESIZE);
    DAddr aligned_end = Common::AlignUp(dest_address + copy_size, DEVICE_PAGESIZE);
    if (!IsRegionGpuModified(aligned_start, aligned_end - aligned_start)) {
        return false;
    }
    Nx2UniformCensus::Add(Nx2UniformCensus::InlineGpuWritten, 1);

    InlineMemoryImplementation(dest_address, copy_size, inlined_buffer);

    return true;
}

template <class P>
void BufferCache<P>::InlineMemoryImplementation(DAddr dest_address, size_t copy_size,
                                                std::span<const u8> inlined_buffer) {
    ClearDownload(dest_address, copy_size);
    gpu_modified_ranges.Subtract(dest_address, copy_size);
    ForgetRepairPages(dest_address, copy_size);
    ++written_state_epoch;

    BufferId buffer_id = FindBuffer(dest_address, static_cast<u32>(copy_size), false);
    auto& buffer = slot_buffers[buffer_id];
    SynchronizeBuffer(buffer, dest_address, static_cast<u32>(copy_size));
    buffer.content_serial = ++next_content_serial;

    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        auto upload_staging = runtime.UploadStagingBuffer(copy_size);
        std::array copies{BufferCopy{
            .src_offset = upload_staging.offset,
            .dst_offset = buffer.Offset(dest_address),
            .size = copy_size,
        }};
        u8* const src_pointer = upload_staging.mapped_span.data();
        std::memcpy(src_pointer, inlined_buffer.data(), copy_size);
        const bool can_reorder = runtime.CanReorderUpload(buffer, copies);
        runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true, can_reorder);
        MarkUploaded(buffer, copies);
    } else {
        buffer.ImmediateUpload(buffer.Offset(dest_address), inlined_buffer.first(copy_size));
    }
}

template <class P>
bool BufferCache<P>::InlineMemoryBatched(DAddr dest_address, size_t copy_size,
                                         std::span<const u8> inlined_buffer, InlineBatch& batch) {
    // InlineMemory and InlineMemoryImplementation step by step, the upload's copy left in the
    // batch, to be recorded with the following ones into the same buffer. Recorded first: the
    // batch when FindBuffer may make a buffer (joining overlapping ones copies their contents,
    // and frees them), when finding one may wait for the host GPU (accurate GPU fences: the
    // write goes the unbatched way), when this copy goes to another buffer or does not start
    // after the previous one's end (one copy command, regions in ascending order: overlapping
    // writes keep their order), and when it is full. Until then this records only uploads of
    // CPU-modified guest memory into the buffer (SynchronizeBuffer), the bytes an upload made
    // in its place would have found there: each byte of the buffer ends up as it would have.
    if (fence_accurate) {
        FlushInlineBatch(batch);
        return InlineMemory(dest_address, copy_size, inlined_buffer);
    }
    NoteUniformWrite(dest_address, copy_size);
    Nx2UniformCensus::Add(Nx2UniformCensus::InlineWrites, 1);
    Nx2UniformCensus::Add(Nx2UniformCensus::InlineWriteBytes, copy_size);
    if (!IsRegionRegistered(dest_address, copy_size)) {
        return false;
    }
    const DAddr aligned_start = Common::AlignDown(dest_address, DEVICE_PAGESIZE);
    const DAddr aligned_end = Common::AlignUp(dest_address + copy_size, DEVICE_PAGESIZE);
    if (!IsRegionGpuModified(aligned_start, aligned_end - aligned_start)) {
        return false;
    }
    Nx2UniformCensus::Add(Nx2UniformCensus::InlineGpuWritten, 1);
    ClearDownload(dest_address, copy_size);
    gpu_modified_ranges.Subtract(dest_address, copy_size);
    ForgetRepairPages(dest_address, copy_size);
    ++written_state_epoch;

    // FindBuffer's own test for a buffer holding the range (it makes one otherwise).
    const BufferId held = page_table[dest_address >> CACHING_PAGEBITS];
    if (!held || !slot_buffers[held].IsInBounds(dest_address, copy_size)) {
        FlushInlineBatch(batch);
    }
    const BufferId buffer_id = FindBuffer(dest_address, static_cast<u32>(copy_size), false);
    Buffer& buffer = slot_buffers[buffer_id];
    SynchronizeBuffer(buffer, dest_address, static_cast<u32>(copy_size));

    const u64 dst_offset = buffer.Offset(dest_address);
    // Where the copy would go alone: the upload command buffer (ahead of the tick's commands)
    // or in order. A batch holds copies of one answer only: recorded in order, a copy that
    // would have gone ahead could land after a later upload over its bytes that does go ahead
    // (a CPU write, an inline write, a synchronization). The answer does not change until the
    // batch is recorded: it reads the buffer's use in this tick, which uploads (these copies,
    // SynchronizeBuffer's) do not mark, and the buffer is not replaced meanwhile (FindBuffer).
    bool can_reorder = false;
    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        const std::array one{BufferCopy{.src_offset = 0, .dst_offset = dst_offset, .size = copy_size}};
        can_reorder = runtime.CanReorderUpload(buffer, one);
    }
    if (!batch.copies.empty() &&
        (buffer_id != batch.buffer_id || can_reorder != batch.can_reorder ||
         dst_offset < batch.copies.back().dst_offset + batch.copies.back().size ||
         batch.bytes.size() + copy_size > InlineBatch::MaxBytes)) {
        FlushInlineBatch(batch);
    }
    batch.buffer_id = buffer_id;
    batch.can_reorder = can_reorder;
    batch.copies.push_back(BufferCopy{
        .src_offset = batch.bytes.size(),
        .dst_offset = dst_offset,
        .size = copy_size,
    });
    batch.bytes.insert(batch.bytes.end(), inlined_buffer.data(),
                       inlined_buffer.data() + copy_size);
    return true;
}

template <class P>
bool BufferCache<P>::FlushInlineBatch(InlineBatch& batch) {
    if (batch.copies.empty()) {
        return false;
    }
    Buffer& buffer = slot_buffers[batch.buffer_id];
    buffer.content_serial = ++next_content_serial;
    if constexpr (USE_MEMORY_MAPS_FOR_UPLOADS) {
        auto upload_staging = runtime.UploadStagingBuffer(batch.bytes.size());
        std::memcpy(upload_staging.mapped_span.data(), batch.bytes.data(), batch.bytes.size());
        for (BufferCopy& copy : batch.copies) {
            copy.src_offset += upload_staging.offset;
        }
        const std::span<const BufferCopy> copies(batch.copies.data(), batch.copies.size());
        // Each copy's own answer (InlineMemoryBatched); asked again for the whole batch, which
        // gives the same while nothing marked a use since.
        const bool can_reorder = batch.can_reorder && runtime.CanReorderUpload(buffer, copies);
        runtime.CopyBuffer(buffer, upload_staging.buffer, copies, true, can_reorder);
        MarkUploaded(buffer, copies);
    } else {
        for (const BufferCopy& copy : batch.copies) {
            buffer.ImmediateUpload(copy.dst_offset,
                                   std::span<const u8>(batch.bytes.data() + copy.src_offset,
                                                       copy.size));
        }
    }
    batch.copies.clear();
    batch.bytes.clear();
    return true;
}

template <class P>
void BufferCache<P>::DownloadBufferMemory(Buffer& buffer) {
    DownloadBufferMemory(buffer, buffer.CpuAddr(), buffer.SizeBytes());
}

template <class P>
void BufferCache<P>::DownloadBuffersMemory(std::span<const BufferId> buffer_ids) {
    sync_downloads_in_flight.fetch_add(1, std::memory_order_seq_cst);
    SCOPE_EXIT {
        sync_downloads_in_flight.fetch_sub(1, std::memory_order_release);
    };
    struct Download {
        BufferId buffer_id;
        BufferCopy copy;
    };
    std::vector<Download> downloads;
    u64 total_size_bytes = 0;
    for (const BufferId buffer_id : buffer_ids) {
        Buffer& buffer = slot_buffers[buffer_id];
        const DAddr buffer_addr = buffer.CpuAddr();
        memory_tracker.ForEachDownloadRangeAndClear(
            buffer_addr, buffer.SizeBytes(), [&](u64 device_addr_out, u64 range_size) {
                gpu_modified_ranges.ForEachInRange(device_addr_out, range_size,
                                                   [&](DAddr start, DAddr end) {
                    downloads.push_back({buffer_id, BufferCopy{
                                                        .src_offset = start - buffer_addr,
                                                        .dst_offset = total_size_bytes,
                                                        .size = end - start,
                                                    }});
                    total_size_bytes += Common::AlignUp(end - start, 64);
                });
                ClearDownload(device_addr_out, range_size);
                gpu_modified_ranges.Subtract(device_addr_out, range_size);
                ++written_state_epoch;
            });
    }
    if (total_size_bytes == 0) {
        return;
    }
    auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes);
    for (Download& download : downloads) {
        download.copy.dst_offset += download_staging.offset;
        Buffer& buffer = slot_buffers[download.buffer_id];
        buffer.MarkUsage(download.copy.src_offset, download.copy.size);
        runtime.CopyBuffer(download_staging.buffer, buffer, std::span{&download.copy, 1}, true);
    }
    runtime.Finish();
    const u8* const mapped_memory = download_staging.mapped_span.data();
    const auto address_of = [this](const Download& download) {
        return slot_buffers[download.buffer_id].CpuAddr() + download.copy.src_offset;
    };
    DAddr lowest = ~DAddr{0};
    DAddr highest = 0;
    for (const Download& download : downloads) {
        const DAddr device_addr = address_of(download);
        lowest = (std::min)(lowest, device_addr);
        highest = (std::max)(highest, device_addr + download.copy.size);
    }
    const Common::Nx2PageTrail::ReadBackScope read_back{"synchronous download"};
    // The guest CPU ran on while the host GPU finished: its writes since then stay.
    VideoCore::DownloadLanding landing{lowest, highest};
    const Common::RangeSet<DAddr> cpu_written = PendingCpuWrites(lowest, highest);
    for (const Download& download : downloads) {
        const DAddr device_addr = address_of(download);
        Tegra::Nx2MarkUntrackedWrite(device_addr, download.copy.size);
        LandBytes(cpu_written, device_addr, device_addr + download.copy.size,
                  mapped_memory + (download.copy.dst_offset - download_staging.offset));
    }
}

template <class P>
void BufferCache<P>::DownloadBufferMemory(Buffer& buffer, DAddr device_addr, u64 size) {
    sync_downloads_in_flight.fetch_add(1, std::memory_order_seq_cst);
    SCOPE_EXIT {
        sync_downloads_in_flight.fetch_sub(1, std::memory_order_release);
    };
    boost::container::small_vector<BufferCopy, 1> copies;
    u64 total_size_bytes = 0;
    u64 largest_copy = 0;
    memory_tracker.ForEachDownloadRangeAndClear(
        device_addr, size, [&](u64 device_addr_out, u64 range_size) {
            const DAddr buffer_addr = buffer.CpuAddr();
            const auto add_download = [&](DAddr start, DAddr end) {
                const u64 new_offset = start - buffer_addr;
                const u64 new_size = end - start;
                copies.push_back(BufferCopy{
                    .src_offset = new_offset,
                    .dst_offset = total_size_bytes,
                    .size = new_size,
                });
                // Align up to avoid cache conflicts
                constexpr u64 align = 64ULL;
                constexpr u64 mask = ~(align - 1ULL);
                total_size_bytes += (new_size + align - 1) & mask;
                largest_copy = (std::max)(largest_copy, new_size);
            };

            gpu_modified_ranges.ForEachInRange(device_addr_out, range_size, add_download);
            ClearDownload(device_addr_out, range_size);
            gpu_modified_ranges.Subtract(device_addr_out, range_size);
            ++written_state_epoch;
        });
    if (total_size_bytes == 0) {
        return;
    }

    if constexpr (USE_MEMORY_MAPS) {
        auto download_staging = runtime.DownloadStagingBuffer(total_size_bytes);
        const u8* const mapped_memory = download_staging.mapped_span.data();
        const std::span<BufferCopy> copies_span(copies.data(), copies.data() + copies.size());
        for (BufferCopy& copy : copies) {
            // Modify copies to have the staging offset in mind
            copy.dst_offset += download_staging.offset;
            buffer.MarkUsage(copy.src_offset, copy.size);
        }
        runtime.CopyBuffer(download_staging.buffer, buffer, copies_span, true);
        runtime.Finish();
        DAddr lowest = ~DAddr{0};
        DAddr highest = 0;
        for (const BufferCopy& copy : copies) {
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            lowest = (std::min)(lowest, copy_device_addr);
            highest = (std::max)(highest, copy_device_addr + copy.size);
        }
        const Common::Nx2PageTrail::ReadBackScope read_back{"synchronous download"};
        // As in DownloadBuffersMemory.
        VideoCore::DownloadLanding landing{lowest, highest};
        const Common::RangeSet<DAddr> cpu_written = PendingCpuWrites(lowest, highest);
        for (const BufferCopy& copy : copies) {
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            // Undo the modified offset
            const u64 dst_offset = copy.dst_offset - download_staging.offset;
            const u8* copy_mapped_memory = mapped_memory + dst_offset;
            Tegra::Nx2MarkUntrackedWrite(copy_device_addr, copy.size);
            LandBytes(cpu_written, copy_device_addr, copy_device_addr + copy.size,
                      copy_mapped_memory);
        }
    } else {
        const std::span<u8> immediate_buffer = ImmediateBuffer(largest_copy);
        for (const BufferCopy& copy : copies) {
            buffer.ImmediateDownload(copy.src_offset, immediate_buffer.subspan(0, copy.size));
            const DAddr copy_device_addr = buffer.CpuAddr() + copy.src_offset;
            Tegra::Nx2MarkUntrackedWrite(copy_device_addr, copy.size);
            device_memory.WriteBlockUnsafe(copy_device_addr, immediate_buffer.data(), copy.size);
        }
    }
}

template <class P>
void BufferCache<P>::DeleteBuffer(BufferId buffer_id, bool do_not_mark) {
    if (buffer_id == inline_buffer_id && Nx2InlineFix()) {
        // EDEN_NX2_INLINE_FIX: the collector may take the inline index buffer; made again at its
        // next use.
        inline_buffer_id = NULL_BUFFER_ID;
    }
    if constexpr (requires { runtime.OnBufferDeleted(slot_buffers[buffer_id]); }) {
        runtime.OnBufferDeleted(slot_buffers[buffer_id]);
    }
    CheckTrapSetLock("DeleteBuffer");
    read_trapped_ranges.Subtract(slot_buffers[buffer_id].CpuAddr(),
                                 slot_buffers[buffer_id].SizeBytes());
    if (SkipFenceCopyBackForSwTraps()) {
        cpu_read_bitmap.ClearPages(slot_buffers[buffer_id].CpuAddr(),
                                   slot_buffers[buffer_id].SizeBytes());
        cpu_read_ranges.Subtract(slot_buffers[buffer_id].CpuAddr(),
                                 slot_buffers[buffer_id].SizeBytes());
    }
    ++written_state_epoch;
    bool dirty_index{false};
    boost::container::small_vector<u64, NUM_VERTEX_BUFFERS> dirty_vertex_buffers;
    const auto scalar_replace = [buffer_id](Binding& binding) {
        if (binding.buffer_id == buffer_id) {
            binding.buffer_id = BufferId{};
        }
    };
    const auto replace = [scalar_replace](std::span<Binding> bindings) {
        std::ranges::for_each(bindings, scalar_replace);
    };

    if (channel_state->index_buffer.buffer_id == buffer_id) {
        channel_state->index_buffer.buffer_id = BufferId{};
        dirty_index = true;
    }

    // UpdateVertexBuffer's memo entries naming this id are stale from here on.
    if (buffer_id.Value() < vertex_memo_generations.size()) {
        ++vertex_memo_generations[buffer_id.Value()];
    }
    for (u32 index = 0; index < channel_state->vertex_buffers.size(); index++) {
        auto& binding = channel_state->vertex_buffers[index];
        if (binding.buffer_id == buffer_id) {
            binding.buffer_id = BufferId{};
            UpdateVertexBufferSlot(index, binding);
            dirty_vertex_buffers.push_back(index);
        }
    }
    std::ranges::for_each(channel_state->uniform_buffers, replace);
    std::ranges::for_each(channel_state->storage_buffers, replace);
    replace(channel_state->transform_feedback_buffers);
    replace(channel_state->compute_uniform_buffers);
    replace(channel_state->compute_storage_buffers);

    // Mark the whole buffer as CPU written to stop tracking CPU writes
    if (!do_not_mark) {
        Buffer& buffer = slot_buffers[buffer_id];
        memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddr(), buffer.SizeBytes());
        ForgetRepairPages(buffer.CpuAddr(), buffer.SizeBytes());
    }

    Unregister(buffer_id);

#ifdef YUZU_LEGACY
    if (!do_not_mark || !immediately_free)
#endif
        delayed_destruction_ring.Push(std::move(slot_buffers[buffer_id]));

    slot_buffers.erase(buffer_id);

    if constexpr (HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS) {
        channel_state->dirty_uniform_buffers.fill(~u32{0});
        channel_state->uniform_buffer_binding_sizes.fill({});
    }

    auto& flags = maxwell3d->dirty.flags;
    if (dirty_index) {
        flags[Dirty::IndexBuffer] = true;
    }

    if (dirty_vertex_buffers.size() > 0) {
        flags[Dirty::VertexBuffers] = true;
        for (auto index : dirty_vertex_buffers) {
            flags[Dirty::VertexBuffer0 + index] = true;
        }
    }
    channel_state->has_deleted_buffers = true;
}

template <class P>
Binding BufferCache<P>::IndirectStorageBufferBinding(GPUVAddr ssbo_addr, u32 indirect_offset,
                                                     u32 cbuf_index, bool is_written,
                                                     u32* capture) const {
    if (capture) {
        gpu_memory->ReadWordsUnsafe(ssbo_addr, capture, 4);
    }
    const GPUVAddr table = gpu_memory->Read<u64>(ssbo_addr);
    if (table == 0) {
        return NULL_BINDING;
    }
    const GPUVAddr gpu_addr = gpu_memory->Read<u64>(table + indirect_offset);
    if (gpu_addr == 0) {
        return NULL_BINDING;
    }
    // The table holds addresses only: no size follows, the memory layout gives it. Such buffers
    // are pools indexed far past 8 MiB (Sports Resort's light probes are read ~42 MiB in).
    return StorageBufferBindingAt(gpu_addr, 0, cbuf_index, is_written, 64U << 20);
}

template <class P>
Binding BufferCache<P>::StorageBufferBinding(GPUVAddr ssbo_addr, u32 cbuf_index,
                                             bool is_written, bool compute, u32* capture) {
    const bool fast = fast_storage && gpu_memory->UsesNativeTiling();
    const auto [gpu_addr, next_qword] =
        ReadStorageDescriptor(*gpu_memory, ssbo_addr, capture, fast);
    if (gpu_addr == 0) {
        return NULL_BINDING;
    }
    if (!Nx2SsboMemo()) {
        return StorageBufferBindingAt(gpu_addr, next_qword, cbuf_index, is_written);
    }
    const StorageBindingKey key{gpu_addr, next_qword, gpu_memory->MappingEpoch(),
                                gpu_memory->GetID(), is_written};
    const Binding* memo = storage_binding_memo.Find(key, fast);
    if (Nx2Profile::Enabled()) {
        auto& stats = Nx2Profile::t_data.storage[compute ? 1 : 0];
        ++stats.lookups;
        stats.hits += memo != nullptr;
    }
    if (memo) {
        return *memo;
    }
    const Binding binding = StorageBufferBindingAt(gpu_addr, next_qword, cbuf_index, is_written);
    if (binding.buffer_id != NULL_BUFFER_ID) {
        storage_binding_memo.Insert(key, binding, fast);
    }
    return binding;
}

template <class P>
Binding BufferCache<P>::StorageBufferBindingAt(GPUVAddr gpu_addr, u64 next_qword, u32 cbuf_index,
                                               bool is_written, u32 max_size) const {
    const int fast = Nx2SsboFast();
    const auto layout_size = [&]() -> u64 {
        if (fast == 0) {
            return gpu_memory->GetMemoryLayoutSize(gpu_addr);
        }
        const size_t owner = gpu_memory->GetID();
        // Read before the lookup: a change meanwhile leaves a run no later call matches.
        const u64 epoch = gpu_memory->MappingEpoch();
        u64 run_size{};
        if (layout_runs.Find(owner, epoch, gpu_addr, run_size)) {
            if (fast == 2) {
                const u64 looked_up = gpu_memory->GetMemoryLayoutSize(gpu_addr);
                if (looked_up != run_size) {
                    static u32 reported{};
                    if (reported++ < 16) {
                        LOG_ERROR(HW_GPU,
                                  "EDEN_NX2_SSBO_FAST: layout size of {:#x} is {:#x}, the run "
                                  "gave {:#x}",
                                  gpu_addr, looked_up, run_size);
                    }
                    return looked_up;
                }
            }
            return run_size;
        }
        const u64 looked_up = gpu_memory->GetMemoryLayoutSize(gpu_addr);
        layout_runs.Store(owner, epoch, gpu_addr, looked_up);
        return looked_up;
    };
    const auto size = [&]() {
        const u32 memory_layout_size = static_cast<u32>(layout_size());
        const u32 packed_size = static_cast<u32>(next_qword);
        const bool next_qword_is_size = static_cast<u32>(next_qword >> 32) == 0 &&
                                        packed_size != 0 &&
                                        packed_size <= memory_layout_size;
        if (next_qword_is_size) {
            return packed_size;
        }
        return (std::min)(memory_layout_size, max_size);
    }();

    // Alignment only applies to the offset of the buffer
    const u32 alignment = runtime.GetStorageBufferAlignment();
    const GPUVAddr aligned_gpu_addr = Common::AlignDown(gpu_addr, alignment);
    const u32 aligned_size = static_cast<u32>(gpu_addr - aligned_gpu_addr) + size;

    const std::optional<DAddr> aligned_device_addr = gpu_memory->GpuToCpuAddress(aligned_gpu_addr);
    if (!aligned_device_addr || size == 0) {
        LOG_DEBUG(HW_GPU, "Failed to find storage buffer for cbuf index {}", cbuf_index);
        return NULL_BINDING;
    }
    // EDEN_NX2_SSBO_FAST: on the aligned address's 4 KiB page (alignments divide 4 KiB) both
    // translate through one GPU page, mapped to consecutive device pages: one translation.
    std::optional<DAddr> device_addr;
    if (fast != 0 && (aligned_gpu_addr >> 12) == (gpu_addr >> 12)) {
        device_addr = *aligned_device_addr + (gpu_addr - aligned_gpu_addr);
        if (fast == 2) {
            const std::optional<DAddr> translated = gpu_memory->GpuToCpuAddress(gpu_addr);
            if (translated != device_addr) {
                static u32 reported{};
                if (reported++ < 16) {
                    LOG_ERROR(HW_GPU, "EDEN_NX2_SSBO_FAST: {:#x} translates to {:#x}, not {:#x}",
                              gpu_addr, translated.value_or(0), *device_addr);
                }
                device_addr = translated;
            }
        }
    } else {
        device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    }
    ASSERT_MSG(device_addr, "Unaligned storage buffer address not found for cbuf index {}",
               cbuf_index);
    // The end address used for size calculation does not need to be aligned
    const DAddr cpu_end = Common::AlignUp(*device_addr + size, Core::DEVICE_PAGESIZE);

    u32 binding_size = static_cast<u32>(cpu_end - *aligned_device_addr);
    if (is_written) {
        binding_size = aligned_size;
    }
    const Binding binding{
        .device_addr = *aligned_device_addr,
        .gpu_addr = aligned_gpu_addr,
        .size = binding_size,
        .buffer_id = BufferId{},
    };
    return binding;
}

template <class P>
TextureBufferBinding BufferCache<P>::GetTextureBufferBinding(GPUVAddr gpu_addr, u32 size,
                                                             PixelFormat format) {
    const std::optional<DAddr> device_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
    TextureBufferBinding binding;
    if (!device_addr || size == 0) {
        binding.device_addr = 0;
        binding.size = 0;
        binding.buffer_id = NULL_BUFFER_ID;
        binding.format = PixelFormat::Invalid;
    } else {
        binding.device_addr = *device_addr;
        binding.size = size;
        binding.buffer_id = BufferId{};
        binding.format = format;
    }
    return binding;
}

template <class P>
std::span<const u8> BufferCache<P>::ImmediateBufferWithData(DAddr device_addr, size_t size) {
    u8* const base_pointer = device_memory.GetPointer<u8>(device_addr);
    if (IsRangeGranular(device_addr, size) ||
        base_pointer + size == device_memory.GetPointer<u8>(device_addr + size)) {
        return std::span(base_pointer, size);
    } else {
        const std::span<u8> span = ImmediateBuffer(size);
        device_memory.ReadBlockUnsafe(device_addr, span.data(), size);
        return span;
    }
}

template <class P>
std::span<u8> BufferCache<P>::ImmediateBuffer(size_t wanted_capacity) {
    immediate_buffer_alloc.resize_destructive(wanted_capacity);
    return std::span<u8>(immediate_buffer_alloc.data(), wanted_capacity);
}

template <class P>
bool BufferCache<P>::HasFastUniformBufferBound(size_t stage, u32 binding_index) const noexcept {
    return ((channel_state->fast_bound_uniform_buffers[stage] >> binding_index) & 1u) != 0;
}

template <class P>
std::pair<typename BufferCache<P>::Buffer*, u32> BufferCache<P>::GetDrawIndirectCount() {
    auto& buffer = slot_buffers[channel_state->count_buffer_binding.buffer_id];
    return std::make_pair(&buffer, buffer.Offset(channel_state->count_buffer_binding.device_addr));
}

template <class P>
std::pair<typename BufferCache<P>::Buffer*, u32> BufferCache<P>::GetDrawIndirectBuffer() {
    auto& buffer = slot_buffers[channel_state->indirect_buffer_binding.buffer_id];
    return std::make_pair(&buffer,
                          buffer.Offset(channel_state->indirect_buffer_binding.device_addr));
}

} // namespace VideoCommon
