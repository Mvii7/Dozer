// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <numeric>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <vector>
#include <optional>
#include <bit>
#include "common/container/unordered_map.h"
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/nx2_zero_check.h"
#include "common/nx2_reactive.h"
#include "common/settings.h"
#include "common/slot_vector.h"
#include "core/nx2_vp9_playing.h"
#include "video_core/control/channel_state.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/gob_writes.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/guest_memory.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/texture_cache/eviction_age.h"
#include "video_core/texture_cache/image_view_base.h"
#include "video_core/texture_cache/samples_helper.h"
#include "video_core/texture_cache/physical_alias.h"
#include "video_core/texture_cache/texture_cache_base.h"
#include "video_core/texture_cache/util.h"
#include "video_core/nx2.h"
#include "video_core/nx2_gpu_pages.h"
#include "video_core/nx2_draw_options.h"
#include "video_core/nx2_profile.h"
#include "common/nx2_slow_frame.h"
#include "video_core/nx2_stages.h"
#include "video_core/nx2_mode_diag.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/textures/decoders.h"

namespace VideoCommon {

using Tegra::Texture::TICEntry;
using Tegra::Texture::TSCEntry;
using VideoCore::Surface::GetFormatType;
using VideoCore::Surface::PixelFormat;
using VideoCore::Surface::SurfaceType;
using namespace Common::Literals;

// SynchronizeAliases walks an image's aliases only when one of them may have a newer tick
// (ImageBase::alias_check). EDEN_NX2_ALIAS_LAZY=0 walks them on every use (for comparisons),
// EDEN_NX2_ALIAS_LAZY=2 also checks every skip against the full walk.
[[nodiscard]] inline bool Nx2AliasLazy() noexcept {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_ALIAS_LAZY");
}
[[nodiscard]] inline bool Nx2AliasVerify() noexcept {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* value = Common::Nx2Switch::GetEnv("EDEN_NX2_ALIAS_LAZY");
        return value != nullptr && value[0] == '2';
    });
}
// Back stages, cut c or STAGE_CHECK: the page summary B asks instead of this cache whether a page
// holds GPU-written data (Nx2Stages::GpuPages, nx2_gpu_pages.h). The hooks keep a mark on every
// page an image marked GPU-modified covers (ImageBase::nx2_pages_set: once until it is unmarked)
// and queue the pages no such image covers any more for clearing. Off: one branch each.

/// An image's device ranges are marked: its own, or a sparse image's mapped segments
/// (`for_each_segment` runs TextureCache::ForEachSparseSegment on it).
template <typename ForEachSegment>
void Nx2MarkImagePages(ImageBase& image, ForEachSegment&& for_each_segment) {
    auto& pages = Nx2Stages::GpuPages();
    if (False(image.flags & ImageFlagBits::Sparse)) {
        pages.MarkImage(image.cpu_addr, image.guest_size_bytes);
    } else {
        for_each_segment([&pages](GPUVAddr, DAddr cpu_addr, size_t size) {
            pages.MarkImage(cpu_addr, size);
        });
    }
    image.nx2_pages_set = true;
}

/// The pages of [begin, begin + size) no registered image marked GPU-modified overlaps are
/// queued for clearing. Walks the page table itself (no Picked flags): it may run inside another
/// walk (UnregisterImage). `table_bits` is the page table's (YUZU_PAGEBITS).
template <typename PageTable, typename MapViews, typename Images>
void Nx2UnmarkUncovered(const PageTable& page_table, MapViews& map_views, Images& images,
                        u64 table_bits, DAddr begin, size_t size) {
    if (size == 0) {
        return;
    }
    constexpr u32 bits = Nx2Stages::Nx2GpuPages::PageBits;
    const DAddr end = begin + size;
    const u64 first = begin >> bits;
    const u64 last = (end - 1) >> bits;
    boost::container::small_vector<u64, 16> covered((last - first) / 64 + 1);
    for (u64 page = begin >> table_bits; page <= (end - 1) >> table_bits; ++page) {
        const auto it = page_table.find(page);
        if (it == page_table.end()) {
            continue;
        }
        for (const ImageMapId map_id : it->second) {
            const ImageMapView& map = map_views[map_id];
            if (!map.Overlaps(begin, size) ||
                False(images[map.image_id].flags & ImageFlagBits::GpuModified)) {
                continue;
            }
            const u64 from = ((std::max)(DAddr{map.cpu_addr}, begin) >> bits) - first;
            const u64 to = (((std::min)(DAddr{map.cpu_addr + map.size}, end) - 1) >> bits) - first;
            for (u64 i = from; i <= to; ++i) {
                covered[i / 64] |= u64{1} << (i % 64);
            }
        }
    }
    auto& pages = Nx2Stages::GpuPages();
    u64 run = 0;
    bool in_run = false;
    for (u64 i = 0; i <= last - first + 1; ++i) {
        const bool held = i > last - first || ((covered[i / 64] >> (i % 64)) & 1) != 0;
        if (!held && !in_run) {
            run = i;
            in_run = true;
        } else if (held && in_run) {
            pages.UnmarkImage((first + run) << bits, (i - run) << bits);
            in_run = false;
        }
    }
}

/// An image marked for the summary is no GPU-modified registered image any more: its ranges (a
/// sparse image's from its map views, as registered) are unmarked where nothing else covers them.
template <typename SparseViews, typename PageTable, typename MapViews, typename Images>
void Nx2UnmarkImagePages(ImageBase& image, ImageId image_id, const SparseViews& sparse_views,
                         const PageTable& page_table, MapViews& map_views, Images& images,
                         u64 table_bits) {
    image.nx2_pages_set = false;
    if (False(image.flags & ImageFlagBits::Sparse)) {
        Nx2UnmarkUncovered(page_table, map_views, images, table_bits, image.cpu_addr,
                           image.guest_size_bytes);
        return;
    }
    const auto it = sparse_views.find(image_id);
    if (it == sparse_views.end()) {
        return;
    }
    for (const auto map_id : it->second) {
        const ImageMapView& map = map_views[map_id];
        Nx2UnmarkUncovered(page_table, map_views, images, table_bits, map.cpu_addr, map.size);
    }
}

// PrepareImage touches an image in the LRU once per frame: a second Touch with the same frame_tick
// returns at once (its item's tick is not older), but finding the item costs two dependent loads
// into the LRU's deque for every texture of every draw. EDEN_NX2_TEX_TOUCH_SKIP=0 touches on every
// use.
[[nodiscard]] inline bool Nx2TexTouchSkip() noexcept {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_TEX_TOUCH_SKIP");
}

template <class P>
TextureCache<P>::TextureCache(Runtime& runtime_, Tegra::MaxwellDeviceMemoryManager& device_memory_)
    : runtime{runtime_}, device_memory{device_memory_} {
    // Configure null sampler
    TSCEntry sampler_descriptor{};
    sampler_descriptor.min_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mag_filter.Assign(Tegra::Texture::TextureFilter::Linear);
    sampler_descriptor.mipmap_filter.Assign(Tegra::Texture::TextureMipmapFilter::Linear);
    sampler_descriptor.cubemap_anisotropy.Assign(1);

    // These values were chosen based on typical peak swizzle data sizes seen in some titles
    constexpr size_t SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 8_MiB;
    constexpr size_t UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY = 1_MiB;
    swizzle_data_buffer.resize_destructive(SWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);
    unswizzle_data_buffer.resize_destructive(UNSWIZZLE_DATA_BUFFER_INITIAL_CAPACITY);

    // Make sure the first index is reserved for the null resources
    // This way the null resource becomes a compile time constant
    void(slot_images.insert(NullImageParams{}));
    void(slot_image_views.insert(runtime, NullImageViewParams{}));
    void(slot_samplers.insert(runtime, sampler_descriptor));

    LOG_INFO(HW_GPU, "Texture cache: alias checks {}",
             !Nx2AliasLazy() ? "full (EDEN_NX2_ALIAS_LAZY=0)"
             : Nx2AliasVerify() ? "lazy, verified (EDEN_NX2_ALIAS_LAZY=2)"
                                : "lazy");

    if constexpr (HAS_DEVICE_MEMORY_INFO) {
        const s64 device_local_memory = static_cast<s64>(runtime.GetDeviceLocalMemory());
        const s64 min_spacing_expected = device_local_memory - 1_GiB;
        const s64 min_spacing_critical = device_local_memory - 512_MiB;
        const s64 mem_threshold = (std::min)(device_local_memory, TARGET_THRESHOLD);
        const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
        const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
        expected_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_expected, min_spacing_expected),
                     DEFAULT_EXPECTED_MEMORY));
        critical_memory = static_cast<u64>(
            (std::max)((std::min)(device_local_memory - min_vacancy_critical, min_spacing_critical),
                     DEFAULT_CRITICAL_MEMORY));
        minimum_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
    } else {
        expected_memory = DEFAULT_EXPECTED_MEMORY + 512_MiB;
        critical_memory = DEFAULT_CRITICAL_MEMORY + 1_GiB;
        minimum_memory = 0;
    }
    ApplyThresholdOverrides();

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled) {
        switch (Settings::values.gpu_unswizzle_texture_size.GetValue()) {
            case Settings::GpuUnswizzleSize::VerySmall:    gpu_unswizzle_maxsize = 16_MiB; break;
            case Settings::GpuUnswizzleSize::Small:        gpu_unswizzle_maxsize = 32_MiB; break;
            case Settings::GpuUnswizzleSize::Normal:       gpu_unswizzle_maxsize = 128_MiB; break;
            case Settings::GpuUnswizzleSize::Large:        gpu_unswizzle_maxsize = 256_MiB; break;
            case Settings::GpuUnswizzleSize::VeryLarge:    gpu_unswizzle_maxsize = 512_MiB; break;
            default:                                       gpu_unswizzle_maxsize = 128_MiB; break;
        }

        switch (Settings::values.gpu_unswizzle_stream_size.GetValue()) {
            case Settings::GpuUnswizzle::VeryLow: swizzle_chunk_size = 4_MiB; break;
            case Settings::GpuUnswizzle::Low:     swizzle_chunk_size = 8_MiB; break;
            case Settings::GpuUnswizzle::Normal:  swizzle_chunk_size = 16_MiB; break;
            case Settings::GpuUnswizzle::Medium:  swizzle_chunk_size = 32_MiB; break;
            case Settings::GpuUnswizzle::High:    swizzle_chunk_size = 64_MiB; break;
            default:                              swizzle_chunk_size = 16_MiB;
        }

        switch (Settings::values.gpu_unswizzle_chunk_size.GetValue()) {
            case Settings::GpuUnswizzleChunk::VeryLow: swizzle_slices_per_batch = 32; break;
            case Settings::GpuUnswizzleChunk::Low:     swizzle_slices_per_batch = 64; break;
            case Settings::GpuUnswizzleChunk::Normal:  swizzle_slices_per_batch = 128; break;
            case Settings::GpuUnswizzleChunk::Medium:  swizzle_slices_per_batch = 256; break;
            case Settings::GpuUnswizzleChunk::High:    swizzle_slices_per_batch = 512; break;
            default:                                   swizzle_slices_per_batch = 128;
        }
    } else {
        gpu_unswizzle_maxsize = 0;
        swizzle_chunk_size = 0;
        swizzle_slices_per_batch = 0;
    }

    // Back stages with cut c, =2 or STAGE_CHECK: the page summary from the first image on (before
    // any exists, no stage runs yet); its hazard counters with =2 and STAGE_CHECK.
    const Nx2Stages::Config& stages = Nx2Stages::Get();
    const bool verify = stages.mode == 2 || (stages.mode == 1 && stages.check);
    if (verify || (stages.mode == 1 && stages.cut_c)) {
        Nx2Stages::GpuPages().Start(verify);
    } else {
        Nx2Stages::GpuPages().Stop();
    }
}

template <class P>
void TextureCache<P>::RunGarbageCollector() {
    bool high_priority_mode = false;
    bool aggressive_mode = false;
    u64 ticks_to_destroy = 0;
    size_t num_iterations = 0;
    // Costly (ASTC) images are normally kept until the critical line. Past the expected line the
    // ones unused for EDEN_NX2_TC_STALE_COSTLY frames (default 150, 0 = off) go a few per frame,
    // including after the critical line. A gigabyte past the expected line that grace is 90
    // frames: 150 never fired during a Mario Kart World race, and 50 recreated textures.
    static const u64 stale_costly_ticks = [] {
        const char* value = std::getenv("EDEN_NX2_TC_STALE_COSTLY");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 150ULL;
    }();
    bool allow_costly = false;
    bool gc_deleted_any = false;
    // Evicting a GPU-modified image downloads it and waits for the GPU: a few per frame at most.
    size_t downloads_left = 1;
    // EDEN_NX2_TC_GC_BUDGET_US: a pass stops after this long (default 1500, 0 = no limit), so a
    // burst of evictions is spread over frames. A gigabyte past the critical line the limit is
    // four times that, so memory still comes back quickly. It used to be no limit there, and one
    // frame then deleted thousands of images.
    static const u64 budget_us = [] {
        const char* value = std::getenv("EDEN_NX2_TC_GC_BUDGET_US");
        return value != nullptr ? std::strtoull(value, nullptr, 10) : 1500ULL;
    }();
    const u64 pass_budget_us =
        total_used_memory >= critical_memory + 1_GiB ? budget_us * 4 : budget_us;
    const auto start_time = std::chrono::steady_clock::now();
    defer_view_removal = true;
    const auto Configure = [&](bool allow_aggressive) {
        high_priority_mode = total_used_memory >= expected_memory;
        aggressive_mode = allow_aggressive && total_used_memory >= critical_memory;
        const u64 mode_age = aggressive_mode ? 10ULL : high_priority_mode ? 25ULL : 50ULL;
        // EDEN_NX2_TC_MIN_AGE=<frames>: keep images used more recently while there is room.
        static const u64 min_age = [] {
            const char* value = std::getenv("EDEN_NX2_TC_MIN_AGE");
            return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ULL;
        }();
        // Switch 2 titles: images used in the last MinEvictionAge frames stay until usage reaches
        // retention_limit (the critical line without a budget). EDEN_NX2_TC_KEEP_RECENT=0: the
        // mode's age only.
        const u64 limit = !KeepRecentEnabled() || !native_thresholds_applied ? 0
                          : retention_limit != 0 ? retention_limit
                                                 : critical_memory;
        ticks_to_destroy = EvictionAge(mode_age, min_age, total_used_memory, limit);
        if (limit == 0) {
            ticks_to_destroy = (std::max)(ticks_to_destroy, min_age);
        }
        num_iterations = aggressive_mode ? 40 : (high_priority_mode ? 20 : 10);
    };
    // A skipped image used to take one of the 10-40 delete slots. Old GPU-modified images sit at
    // the front of the list and are kept until the heap itself is short, so the walk stopped on
    // them and the textures behind them stayed for the whole race. Slots count deletes only.
    // Each pass gets its own looks: the first pass skips costly images, and sharing the cap
    // used those looks up before the pass that is allowed to delete them.
    size_t examined = 0;
    // EDEN_NX2_GC_DOWNLOAD_OVERLAPS: GPU-written bad overlaps aren't downloaded as other GPU-written
    // images are, and an image made over them later loads guest memory without their data. Their
    // copies are recorded as they
    // go and written back after one wait, oldest first, with the pass's downloads: a download
    // swizzled at once could be overwritten by an older write-back, and its wait would free the
    // staging buffers the queued ones still hold.
    struct OverlapWriteBack {
        GPUVAddr gpu_addr;
        ImageInfo info;
        u64 tick;
        decltype(FullDownloadCopies(std::declval<const ImageInfo&>())) copies;
        decltype(runtime.DownloadStagingBuffer(size_t{})) map;
    };
    std::vector<OverlapWriteBack> overlap_write_backs;
    size_t overlap_write_back_bytes = 0;
    constexpr size_t MaxOverlapWriteBackBytes = 64_MiB;
    const bool write_back_overlaps = CollectorWritebackEnabled();
    const auto Cleanup = [this, &num_iterations, &examined, &high_priority_mode, &aggressive_mode,
                          &allow_costly, &downloads_left, &start_time, &gc_deleted_any,
                          pass_budget_us, &overlap_write_backs, &overlap_write_back_bytes,
                          write_back_overlaps](ImageId image_id) {
        if (num_iterations == 0 || examined >= 512) {
            return true;
        }
        if (pass_budget_us != 0 && std::chrono::steady_clock::now() - start_time >
                                       std::chrono::microseconds{pass_budget_us}) {
            return true;
        }
        ++examined;
        auto& image = slot_images[image_id];
        if (True(image.flags & ImageFlagBits::IsDecoding)) {
            return false;
        }
        const bool must_download = IsDownloadable(image) && False(image.flags & ImageFlagBits::BadOverlap);
        // Evicting a GPU-modified image waits for the GPU (Finish): only once the heap itself
        // runs short (retention_limit), not at the critical line, whose reserve leaves VRAM free.
        const bool heap_has_room =
            KeepRecentEnabled() && retention_limit != 0 && total_used_memory < retention_limit;
        if ((!aggressive_mode && !allow_costly && True(image.flags & ImageFlagBits::CostlyLoad)) ||
            ((!aggressive_mode || heap_has_room) && must_download) ||
            (must_download && downloads_left == 0)) {
            return false;
        }
        const bool lost_data = write_back_overlaps && !must_download && True(image.flags & ImageFlagBits::GpuModified) &&
                               !WrittenBackForJoins(image);
        // Not over newer data an overlap already wrote back: that stays in guest memory.
        const auto newer_written_back = [&] {
            return std::ranges::any_of(image.overlapping_images, [&](ImageId overlap_id) {
                const ImageBase& overlap = slot_images[overlap_id];
                return overlap.nx2_written_back_tick != ~u64{0} &&
                       overlap.nx2_written_back_tick > image.modification_tick;
            });
        };
        const bool write_back = lost_data &&
                                False(image.flags & ImageFlagBits::CpuModified) &&
                                CanWriteBackOverlap(image) && !newer_written_back();
        if (write_back &&
            overlap_write_back_bytes + image.unswizzled_size_bytes > MaxOverlapWriteBackBytes) {
            // Kept for a later pass rather than dropped without its data.
            return false;
        }
        --num_iterations;
        if (must_download && !write_back_overlaps) {
            --downloads_left;
            auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
            const auto copies = FullDownloadCopies(image.info);
            image.DownloadMemory(map, copies);
            runtime.Finish();
            SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, map.mapped_span, swizzle_data_buffer);
            ++gc_download_deletes;
        } else if (must_download || write_back) {
            auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
            auto copies = FullDownloadCopies(image.info);
            image.DownloadMemory(map, copies);
            overlap_write_backs.push_back(OverlapWriteBack{
                image.gpu_addr, image.info, image.modification_tick, std::move(copies), map});
            if (must_download) {
                --downloads_left;
                ++gc_download_deletes;
            } else {
                overlap_write_back_bytes += image.unswizzled_size_bytes;
                gc_writeback_bytes += image.guest_size_bytes;
                ++gc_writebacks;
            }
        } else if (lost_data) {
            gc_lost_bytes += image.guest_size_bytes;
            ++gc_lost;
        }
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id);
        }
        ++(True(image.flags & ImageFlagBits::CostlyLoad) ? gc_costly_deletes : gc_deletes);
        UnregisterImage(image_id);
        // A queued write-back still copies from it on the GPU.
        const bool queued = write_back || (must_download && write_back_overlaps);
        DeleteImage(image_id, !queued && image.scale_tick > frame_tick + 5);
        gc_deleted_any = true;
        if (aggressive_mode && total_used_memory < critical_memory) {
            num_iterations >>= 2;
            aggressive_mode = false;
        } else if (high_priority_mode && total_used_memory < expected_memory) {
            num_iterations >>= 1;
            high_priority_mode = false;
        }
        return false;
    };
    Configure(false);
    examined = 0;
    if (frame_tick >= ticks_to_destroy) {
        lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, Cleanup);
    }
    // Above the critical line this used to be skipped, so images that had already gone stale
    // waited for the age-10 wipe. That wipe deleted 4851 costly images in one frame.
    if (stale_costly_ticks != 0 && total_used_memory >= expected_memory) {
        const bool piled = total_used_memory >= expected_memory + 1_GiB;
        const u64 grace = piled ? (std::min)(stale_costly_ticks, u64{90}) : stale_costly_ticks;
        if (frame_tick > grace) {
            Configure(false);
            allow_costly = true;
            num_iterations = piled ? 32 : 16;
            examined = 0;
            lru_cache.ForEachItemBelow(frame_tick - grace, Cleanup);
        }
    }
    // EDEN_NX2_TC_EVICT_BAD_OVERLAP=<frames> (default 4, 0 = off): evict unused BadOverlap images
    // (no GPU download/Finish wait) from bad_overlap_ids without walking the full LRU. Runs below
    // expected_memory with a smaller per-frame cap so dead transient RTs do not pile up to the
    // critical line. Skipped when collector write-back is enabled.
    const u64 bad_overlap_age = BadOverlapEvictAge();
    if (!write_back_overlaps && bad_overlap_age != 0 && !bad_overlap_ids.empty() &&
        frame_tick >= bad_overlap_age) {
        const size_t max_bad_deletes = total_used_memory >= expected_memory ? 256 : 32;
        const u64 cutoff_tick = frame_tick - bad_overlap_age;
        size_t bad_deleted = 0;
        for (size_t i = 0; i < bad_overlap_ids.size();) {
            if (bad_deleted >= max_bad_deletes) {
                break;
            }
            if (pass_budget_us != 0 && std::chrono::steady_clock::now() - start_time >
                                           std::chrono::microseconds{pass_budget_us}) {
                break;
            }
            const ImageId image_id = bad_overlap_ids[i];
            auto& image = slot_images[image_id];
            if (False(image.flags & ImageFlagBits::BadOverlap) || image.lru_index == SIZE_MAX) {
                UntrackBadOverlap(image);
                continue;
            }
            if (True(image.flags & ImageFlagBits::IsDecoding) ||
                True(image.flags & ImageFlagBits::CostlyLoad) ||
                static_cast<s64>(cutoff_tick) -
                        static_cast<s64>(lru_cache.GetTick(image.lru_index)) <
                    0) {
                ++i;
                continue;
            }
            if (True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, image_id);
            }
            ++gc_deletes;
            UnregisterImage(image_id);
            DeleteImage(image_id, image.scale_tick > frame_tick + 5);
            gc_deleted_any = true;
            ++bad_deleted;
        }
    }
    if (total_used_memory >= critical_memory) {
        Configure(true);
        allow_costly = false;
        examined = 0;
        if (frame_tick >= ticks_to_destroy) {
            lru_cache.ForEachItemBelow(frame_tick - ticks_to_destroy, Cleanup);
        }
    }
    if (!overlap_write_backs.empty()) {
        runtime.Finish();
        std::ranges::sort(overlap_write_backs,
                          [](const OverlapWriteBack& lhs, const OverlapWriteBack& rhs) {
                              return lhs.tick < rhs.tick;
                          });
        for (auto& item : overlap_write_backs) {
            SwizzleImage(*gpu_memory, item.gpu_addr, item.info, item.copies,
                         item.map.mapped_span, swizzle_data_buffer);
        }
    }
    defer_view_removal = false;
    if (gc_deleted_any) {
        for (size_t c : active_channel_ids) {
            channel_storage[c].graphics_image_table.Invalidate();
            channel_storage[c].compute_image_table.Invalidate();
        }
    }
    FlushDeferredViewRemovals();
}

template <class P>
void TextureCache<P>::ApplyThresholdOverrides(bool log) {
    // EDEN_NX2_TC_EXPECTED_MIB / EDEN_NX2_TC_CRITICAL_MIB override the collector's thresholds.
    for (const auto& [name, target] : {std::pair{"EDEN_NX2_TC_EXPECTED_MIB", &expected_memory},
                                       std::pair{"EDEN_NX2_TC_CRITICAL_MIB", &critical_memory}}) {
        if (const char* value = std::getenv(name)) {
            *target = std::strtoull(value, nullptr, 10) << 20;
        }
    }
    if (log) {
        LOG_INFO(HW_GPU, "Texture cache thresholds: expected {} MiB, critical {} MiB, minimum {} MiB",
                 expected_memory >> 20, critical_memory >> 20, minimum_memory >> 20);
    }
}

template <class P>
void TextureCache<P>::TickFrame() {
    if (Nx2Stages::GpuPages().Live()) [[unlikely]] {
        // Between cache operations: the page summary's queued clean-ups are made.
        Nx2Stages::GpuPages().Settle();
    }
    // Upload buffers grown for one huge image (title 1's 341 MiB terrain layer pools) are freed
    // rather than kept for the rest of the session.
    for (auto* const scratch : {&swizzle_data_buffer, &unswizzle_data_buffer}) {
        if (scratch->capacity() > LargeScratchCapacity) {
            scratch->release();
        }
    }
    if constexpr (HAS_DEVICE_MEMORY_INFO) {
        // Switch 2 titles (native tiling) stream far more texture data than Eden's thresholds
        // were tuned for: title 1's attract loop alone keeps ~5.3 GB resident, so the collector
        // sat in aggressive mode evicting decoded ASTC (and decoding it again). Total use is
        // measured from the driver, so collect only near the device budget instead.
        if (!native_thresholds_applied && gpu_memory != nullptr && gpu_memory->UsesNativeTiling()) {
            native_thresholds_applied = true;
            const u64 device_local = runtime.GetDeviceLocalMemory();
            critical_memory = (std::max)(critical_memory, device_local - 256_MiB);
            expected_memory = (std::max)(expected_memory, device_local - 1280_MiB);
            ApplyThresholdOverrides();
            native_critical_memory = critical_memory;
            native_expected_memory = expected_memory;
        }
        // Follow the driver's budget (re-read now and then): it shrinks when other programs use
        // VRAM (another game: 7.0 -> 6.4 GB), and collecting only past it means the driver pages
        // textures out. It is also the room to use: Eden's device memory figure is capped near
        // 7 GB, which on a 12 GB card (11.2 GB budget) kept title 1 evicting textures with 3 GB
        // unused. Both thresholds stay under it with a margin (1/8 of it, at most 1 GiB): past it
        // allocations fail and images end up unbacked (garbage textures), and Windows shrinks the
        // budget as the card fills (16 GB card: 13.5 GB left mid-race), hence the re-read every 30
        // frames. EDEN_NX2_TC_*_MIB overrides still win.
        if constexpr (requires { runtime.GetDeviceMemoryBudget(); }) {
            if (native_thresholds_applied && budget_check_frames++ % 30 == 0) {
                const u64 budget = runtime.GetDeviceMemoryBudget();
                if (budget > 2_GiB) {
                    const u64 old_critical = critical_memory;
                    const u64 margin = (std::min)(budget / 8, 1_GiB);
                    // The usage figure leaves out the allocator's unused block space, which is
                    // still VRAM: keep it (rises at once, falls slowly, capped) under the budget
                    // as well, so no manual thresholds are needed.
                    const u64 slack_cap = (std::min)(budget / 5, 3_GiB);
                    const u64 raw_slack = runtime.GetDeviceMemorySlack();
                    const u64 slack = (std::min)(raw_slack, slack_cap);
                    memory_slack_estimate = (std::max)(
                        slack, memory_slack_estimate - (std::min)(memory_slack_estimate, 64_MiB));
                    // The hidden space only shows up after the collector has evicted, so the first
                    // overshoot has none measured yet (a 16 GB card peaked 0.4 GB under its budget):
                    // assume at least an eighth of the budget.
                    const u64 reserve = (std::max)(memory_slack_estimate, budget / 8);
                    critical_memory = (std::max)(budget - margin - reserve, budget / 2);
                    expected_memory = (std::max)(critical_memory - 2 * margin, budget / 3);
                    // A 16 GB card leaves this line near 10 GB, and the critical line near 12 GB.
                    // Mario Kart World then keeps every image touched in the last 150 frames until
                    // that higher line, and one frame of the race deletes thousands of costly ones.
                    // Hold the expected line at 5/8 of the budget (about 9 GB there) so those
                    // images leave steadily first. A gigabyte past it their grace is 90 frames.
                    // EDEN_NX2_TC_EXPECTED_MIB still overrides.
                    expected_memory = (std::min)(expected_memory, budget / 8 * 5);
                    // On a 12 GB card (11.3 GB budget) that line sat near 7 GB, and Mario Kart
                    // World evicted and rebuilt 500-1500 costly images per 600 frames with 4 GB
                    // unused: start a margin under critical there. Decided from the first read,
                    // as a 16 GB card's budget later shrinks to about 13.5 GB.
                    if (budget_check_frames == 1) {
                        small_budget = budget < 13_GiB;
                    }
                    if (small_budget) {
                        expected_memory = (std::max)(expected_memory, critical_memory - margin);
                    }
                    // Recently used images stay while the heap itself (usage plus the block slack
                    // measured now, uncapped) is a margin under the budget: the heavy part of a
                    // Mario Kart World race sits at the critical line, where the collector deleted
                    // images unused for 10 frames and made them again. The critical line keeps
                    // its reserve for slack not yet measured; this limit has the slack itself.
                    const u64 room = budget - margin;
                    retention_limit =
                        (std::max)(room > raw_slack ? room - raw_slack : 0, critical_memory);
                    // Log the first values and real changes (the budget moves by a few MiB all
                    // the time).
                    const u64 change = critical_memory > old_critical
                                           ? critical_memory - old_critical
                                           : old_critical - critical_memory;
                    ApplyThresholdOverrides(budget_check_frames == 1 || change >= 256_MiB);
                }
            }
        }
    }
    // If we can obtain the memory info, use it instead of the estimate.
    if (runtime.CanReportMemoryUsage()) {
        total_used_memory = runtime.GetDeviceMemoryUsage();
    }
    // Every 600 frames: device memory in use against the collector's thresholds, and what the
    // images themselves account for (VRAM pressure makes the collector thrash).
    if (static u64 frames{}; ++frames % 600 == 0) {
        u64 image_bytes{};
        size_t images{};
        u64 bad_overlap_bytes{};
        size_t bad_overlap_images{};
        static const bool tc_diag = [] {
            const char* value = std::getenv("EDEN_NX2_TC_DIAG");
            return value != nullptr && value[0] != '\0' && value[0] != '0';
        }();
        std::vector<std::pair<u64, const Image*>> largest;
        std::map<u32, std::pair<u64, u32>> by_format;
        for (const auto [image_id, image] : slot_images) {
            const u64 bytes = GetScaledImageSizeBytes(*image);
            image_bytes += bytes;
            ++images;
            if (True(image->flags & ImageFlagBits::BadOverlap)) {
                bad_overlap_bytes += bytes;
                ++bad_overlap_images;
            }
            largest.emplace_back(bytes, image);
            auto& format = by_format[static_cast<u32>(image->info.format)];
            format.first += bytes;
            ++format.second;
        }
        LOG_INFO(HW_GPU, "Texture cache: device memory {} MiB (expected {} MiB, critical {} MiB), {} images {} MiB",
                 total_used_memory >> 20, expected_memory >> 20, critical_memory >> 20, images,
                 image_bytes >> 20);
        if (tc_diag) {
            LOG_INFO(HW_GPU, "Texture cache bad overlaps: {} images {} MiB", bad_overlap_images,
                     bad_overlap_bytes >> 20);
        }
        std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(12, largest.size()),
                          largest.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < std::min<size_t>(12, largest.size()); ++i) {
            const Image& image = *largest[i].second;
            LOG_DEBUG(HW_GPU, "  {} MiB: {:#x} {}x{}x{} layers {} levels {} format {} type {} flags {:#x}",
                     largest[i].first >> 20, image.gpu_addr, image.info.size.width, image.info.size.height,
                     image.info.size.depth, image.info.resources.layers, image.info.resources.levels,
                     static_cast<u32>(image.info.format), static_cast<u32>(image.info.type),
                     static_cast<u32>(image.flags));
        }
        std::vector<std::pair<u64, u32>> formats;
        for (const auto& [format, total] : by_format) formats.emplace_back(total.first, format);
        std::sort(formats.rbegin(), formats.rend());
        for (size_t i = 0; i < std::min<size_t>(8, formats.size()); ++i) {
            LOG_DEBUG(HW_GPU, "  format {}: {} MiB in {} images", formats[i].second, formats[i].first >> 20,
                     by_format[formats[i].second].second);
        }
        if constexpr (requires { runtime.LogMemoryStatistics(); }) {
            runtime.LogMemoryStatistics();
        }
        LOG_INFO(HW_GPU, "Texture cache last 600 frames: created {} images, deleted {} (collector {}, {} costly, {} downloaded), {} async decodes, ASTC {} opaque / {} alpha",
                 images_created, images_deleted, gc_deletes + gc_costly_deletes, gc_costly_deletes,
                 gc_download_deletes,
                 async_decodes_queued, astc_opaque_images, astc_alpha_images);
        LOG_INFO(HW_GPU, "Texture cache last 600 frames: {} uploads from guest memory, {} MiB (largest {} MiB, {} by layer)",
                 images_uploaded, uploaded_bytes >> 20, largest_upload >> 20, layer_uploads);
        if (JoinWritebackEnabled() || CollectorWritebackEnabled()) {
            LOG_INFO(HW_GPU,
                     "GPU-written images last 600 frames: {} written back for a new image ({} KiB), {} "
                     "new images without their data ({} KiB); the collector wrote back {} ({} KiB), "
                     "dropped {} without their data ({} KiB)",
                     join_writebacks, join_writeback_bytes >> 10, stale_joins,
                     stale_join_bytes >> 10, gc_writebacks, gc_writeback_bytes >> 10, gc_lost,
                     gc_lost_bytes >> 10);
        }
        stale_joins = stale_join_bytes = 0;
        join_writebacks = join_writeback_bytes = 0;
        gc_writebacks = gc_writeback_bytes = gc_lost = gc_lost_bytes = 0;
        images_uploaded = uploaded_bytes = largest_upload = layer_uploads = 0;
        if (nx2_clear_uploads_skipped != 0) {
            LOG_INFO(HW_GPU,
                     "Texture cache last 600 frames: skipped {} clear uploads ({} MiB)",
                     nx2_clear_uploads_skipped, nx2_clear_upload_bytes_skipped >> 20);
            nx2_clear_uploads_skipped = nx2_clear_upload_bytes_skipped = 0;
        }
        astc_opaque_images = astc_alpha_images = 0;
        std::vector<std::pair<u32, u64>> shapes;
        for (const auto& [key, value] : created_shapes) shapes.emplace_back(value.first, key);
        std::sort(shapes.rbegin(), shapes.rend());
        for (size_t i = 0; i < std::min<size_t>(10, shapes.size()); ++i) {
            const u64 key = shapes[i].second;
            if (tc_diag) {
                LOG_INFO(HW_GPU, "  created {}x: format {} type {} levels {} layers {} {}x{} (last at {:#x})",
                         shapes[i].first, key >> 56, (key >> 52) & 0xF, (key >> 48) & 0xF,
                         (key >> 36) & 0xFFF, (key >> 18) & 0x3FFFF, key & 0x3FFFF,
                         created_shapes[key].second);
            } else {
                LOG_DEBUG(HW_GPU, "  created {}x: format {} type {} levels {} layers {} {}x{} (last at {:#x})",
                          shapes[i].first, key >> 56, (key >> 52) & 0xF, (key >> 48) & 0xF,
                          (key >> 36) & 0xFFF, (key >> 18) & 0x3FFFF, key & 0x3FFFF,
                          created_shapes[key].second);
            }
        }
        created_shapes.clear();
        gc_deletes = gc_costly_deletes = gc_download_deletes = async_decodes_queued = 0;
        images_created = images_deleted = 0;
        LOG_INFO(HW_GPU, "Texture cache last 600 frames: alias checks {} walked, {} skipped, {} synchronized",
                 alias_checks_walked, alias_checks_skipped, alias_syncs);
        alias_checks_walked = alias_checks_skipped = alias_syncs = 0;
    }
    if (total_used_memory > minimum_memory) {
        Nx2Profile::Scope timer{Nx2Profile::Zone::TextureGC};
        RunGarbageCollector();
    }
    {
        Nx2Profile::Scope timer{Nx2Profile::Zone::TextureDestroy};
        sentenced_images.Tick();
        sentenced_framebuffers.Tick();
        sentenced_image_view.Tick();
    }
    {
        Nx2Profile::Scope timer{Nx2Profile::Zone::TextureDecode};
        TickAsyncDecode();
        TickAsyncUnswizzle();
    }
    if (frame_tick % 600 == 0 && !uploaded_ranges.empty()) {
        if constexpr (requires { device_memory.HintCold(DAddr{}, size_t{}); }) {
            std::ranges::sort(uploaded_ranges);
            uploaded_ranges.erase(std::unique(uploaded_ranges.begin(), uploaded_ranges.end()),
                                  uploaded_ranges.end());
            for (const auto& [address, size] : uploaded_ranges) {
                device_memory.HintCold(address, size);
            }
        }
        uploaded_ranges.clear();
    }

    runtime.TickFrame();
    if (read_latch_age != 0 && frame_tick % Nx2Reactive::AgeStep(read_latch_age) == 0) [[unlikely]] {
        AgeReadLatches();
    }
    ++frame_tick;

    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        for (auto& buffer : async_buffers_death_ring) {
            runtime.FreeDeferredStagingBuffer(buffer);
        }
        async_buffers_death_ring.clear();
    }
}

template <class P>
const typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) const noexcept {
    return slot_image_views[id];
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(ImageViewId id) noexcept {
    return slot_image_views[id];
}

template <class P>
bool TextureCache<P>::ColorTargetWrittenBeforeThisFrame(u32 index) {
    const auto& regs = maxwell3d->regs;
    const auto& rt = regs.rt[index];
    const GPUVAddr gpu_addr = rt.Address();
    if (gpu_addr == 0 || rt.format == Tegra::RenderTargetFormat::NONE) {
        return false;
    }
    const ImageInfo info(rt, regs.anti_alias_samples_mode);
    if (info.format == PixelFormat::Invalid || info.size.width == 0 || info.size.height == 0) {
        return false;
    }
    const ImageId image_id = FindImage(info, gpu_addr, RelaxedOptions{});
    if (!image_id) {
        return false;
    }
    const ImageBase& image = slot_images[image_id];
    return image.first_gpu_write_frame != 0 && image.first_gpu_write_frame <= frame_tick;
}

template <class P>
bool TextureCache<P>::HoldsGpuData(ImageViewId id) const noexcept {
    const ImageId image_id = slot_image_views[id].image_id;
    if (!image_id || image_id == NULL_IMAGE_ID) {
        return true;
    }
    // Written in an earlier frame: an image first written this frame (or built once) would keep
    // nothing useful if the write were skipped.
    const ImageBase& image = slot_images[image_id];
    return True(image.flags & ImageFlagBits::GpuModified) && image.first_gpu_write_frame != 0 &&
           image.first_gpu_write_frame <= frame_tick;
}

template <class P>
bool TextureCache<P>::PublishComputeCollisionImage(u32 index) {
    const auto view_id = VisitImageView(index, true);
    if (view_id == NULL_IMAGE_VIEW_ID || !slot_image_views[view_id].image_id) {
        return false;
    }
    const ImageId image_id = slot_image_views[view_id].image_id;
    Image& image = slot_images[image_id];
    const auto& info = image.info;
    if (info.type != ImageType::Linear || info.format != PixelFormat::R16G16B16A16_SNORM ||
        info.size.width != 256 || info.size.height != 256 || info.size.depth != 1 ||
        info.pitch != 2048 || info.resources.layers != 1 || info.resources.levels != 1 ||
        !IsDownloadable(image) ||
        !gpu_memory->IsFullyMappedRange(image.gpu_addr, image.guest_size_bytes)) {
        return false;
    }
    // The next fence downloads it and writes it back once the GPU reaches that fence, the same
    // path as a preemptive render-target download. No wait for the GPU here.
    uncommitted_downloads.emplace_back(PendingImageDownload<Image>{true, 0, image_id});
    return true;
}

template <class P>
typename P::ImageView& TextureCache<P>::GetImageView(u32 index) noexcept {
    // Not compute!
    const auto image_view_id = VisitImageView(index, false);
    return slot_image_views[image_view_id];
}

template <class P>
void TextureCache<P>::MarkModification(ImageId id) noexcept {
    MarkModification(slot_images[id]);
}

template <class P>
void TextureCache<P>::FillImageViews(std::span<ImageViewInOut> views, bool compute, bool blacklist) {
    bool has_blacklisted = false;
    do {
        has_deleted_images = false;
        if (blacklist) {
            has_blacklisted = false;
        }
        const ImageViewInOut* previous = nullptr;
        for (ImageViewInOut& view : views) {
            // The unused end of a handle table repeats one index.
            if (!blacklist && previous && previous->index == view.index) {
                view.id = previous->id;
                continue;
            }
            previous = &view;
            view.id = VisitImageView(view.index, compute);
            if (blacklist) {
                if (view.blacklist && view.id != NULL_IMAGE_VIEW_ID) {
                    const ImageViewBase& image_view = slot_image_views[view.id];
                    // Buffer views have no backing image.
                    if (image_view.image_id == NULL_IMAGE_ID) {
                        continue;
                    }
                    auto& image = slot_images[image_view.image_id];
                    has_blacklisted |= ScaleDown(image);
                    image.scale_rating = 0;
                }
            }
        }
    } while (has_deleted_images || (blacklist && has_blacklisted));
}

template <class P>
bool TextureCache<P>::TextureMemoStillHolds(const SampledTextureMemo& memo,
                                            std::span<const GPUVAddr> handle_addresses,
                                            bool is_compute) const {
    const auto& image_table =
        is_compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
    const auto& sampler_table =
        is_compute ? channel_state->compute_sampler_table : channel_state->graphics_sampler_table;
    const bool via_header_index =
        is_compute ? (kepler_compute->launch_description.linked_tsc != 0)
                   : (maxwell3d->regs.sampler_binding ==
                      Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding);
    if (!memo.valid || memo.memory != gpu_memory || memo.image_table != &image_table ||
        memo.image_changes != image_table.changes ||
        memo.sampler_changes != sampler_table.changes ||
        memo.via_header_index != via_header_index ||
        memo.entries.size() != handle_addresses.size() ||
        memo.mapping_epoch != gpu_memory->MappingEpoch() ||
        memo.device_generation != device_memory.TranslationGeneration() ||
        memo.syncpoint_shim != gpu_memory->NativeSyncpointShim() || gpu_memory->HasPendingWrites() ||
        memo.sparse_epoch != Tegra::Nx2SparseBackingEpoch()) {
        return false;
    }
    for (size_t i = 0; i < handle_addresses.size(); ++i) {
        const SampledTextureMemo::Entry& entry = memo.entries[i];
        if (entry.handle_address != handle_addresses[i] ||
            std::memcmp(entry.handle_host, &entry.raw, sizeof(entry.raw)) != 0 ||
            entry.view_index >= image_table.bound_ids.size() ||
            image_table.bound_ids[entry.view_index] != entry.view ||
            entry.sampler_index >= sampler_table.bound_ids.size() ||
            sampler_table.bound_ids[entry.sampler_index] != entry.sampler ||
            std::memcmp(entry.tic_host, &entry.tic, sizeof(entry.tic)) != 0 ||
            std::memcmp(entry.tsc_host, &entry.tsc, sizeof(entry.tsc)) != 0) {
            return false;
        }
    }
    return true;
}

template <class P>
bool TextureCache<P>::ResolveMemoizedTextures(SampledTextureMemo& memo,
                                              std::span<const GPUVAddr> handle_addresses,
                                              std::span<ImageViewInOut> views,
                                              std::span<SamplerId> samplers, bool is_compute) {
    if (views.size() != handle_addresses.size() || samplers.size() != handle_addresses.size() ||
        !TextureMemoStillHolds(memo, handle_addresses, is_compute)) {
        return false;
    }
    has_deleted_images = false;
    ImageViewId prev_view = NULL_IMAGE_VIEW_ID;
    for (size_t i = 0; i < handle_addresses.size(); ++i) {
        const SampledTextureMemo::Entry& entry = memo.entries[i];
        views[i] = ImageViewInOut{.index = entry.view_index, .blacklist = false, .id = entry.view};
        samplers[i] = entry.sampler;
        if (entry.view == prev_view && !has_deleted_images) {
            continue;
        }
        prev_view = entry.view;
        if (entry.view != NULL_IMAGE_VIEW_ID) {
            const ImageViewBase& image_view = slot_image_views[entry.view];
            if (!image_view.IsBuffer()) {
                Image& image = slot_images[image_view.image_id];
                if (False(image.flags & ImageFlagBits::CpuModified) &&
                    image.aliased_images.empty()) {
                    if (!Nx2TexTouchSkip() || image.lru_tick < frame_tick) {
                        lru_cache.Touch(image.lru_index, frame_tick);
                        image.lru_tick = frame_tick;
                    }
                } else {
                    PrepareImage(image_view.image_id, false, false);
                }
            }
        }
    }
    if (has_deleted_images) {
        memo.valid = false;
        return false;
    }
    return true;
}

template <class P>
void TextureCache<P>::MemoizeTextures(SampledTextureMemo& memo,
                                      std::span<const TextureHandleRead> reads,
                                      std::span<const ImageViewInOut> views,
                                      std::span<const SamplerId> samplers, bool is_compute) {
    memo.valid = false;
    memo.entries.clear();
    const auto mapping = gpu_memory->MappingEpoch();
    const auto generation = device_memory.TranslationGeneration();
    const auto shim = gpu_memory->NativeSyncpointShim();
    const auto sparse = Tegra::Nx2SparseBackingEpoch();
    auto& image_table =
        is_compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
    auto& sampler_table =
        is_compute ? channel_state->compute_sampler_table : channel_state->graphics_sampler_table;
    if (reads.size() != views.size() || reads.size() != samplers.size()) {
        return;
    }
    const bool via_header_index =
        is_compute ? (kepler_compute->launch_description.linked_tsc != 0)
                   : (maxwell3d->regs.sampler_binding ==
                      Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding);
    const auto host_of = [&](GPUVAddr address, size_t size) -> const u8* {
        if ((address & (Core::DEVICE_PAGESIZE - 1)) + size > Core::DEVICE_PAGESIZE) {
            return nullptr;
        }
        if (gpu_memory->UsesNativeTiling()) {
            return gpu_memory->TryReadPage(address, size);
        }
        return gpu_memory->GetPointer(address);
    };
    memo.entries.reserve(reads.size());
    for (size_t i = 0; i < reads.size(); ++i) {
        // Read<u32> synthesizes syncpoint values. Raw host bytes cannot validate them.
        if (shim && reads[i].address >= shim &&
            reads[i].address - shim < Tegra::MemoryManager::NumShimSyncpoints * sizeof(u32)) {
            return;
        }
        const auto [view_index, sampler_index] =
            Tegra::Texture::TexturePair(reads[i].raw, via_header_index);
        if (!views[i].id || !samplers[i] || !image_table.ContainsIndex(view_index) ||
            !sampler_table.ContainsIndex(sampler_index) ||
            view_index >= image_table.bound_ids.size() ||
            sampler_index >= sampler_table.bound_ids.size() ||
            image_table.bound_ids[view_index] != views[i].id ||
            sampler_table.bound_ids[sampler_index] != samplers[i]) {
            memo.entries.clear();
            return;
        }
        SampledTextureMemo::Entry entry{
            .handle_address = reads[i].address,
            .handle_host = host_of(reads[i].address, sizeof(u32)),
            .tic_host =
                host_of(image_table.current_gpu_addr + view_index * sizeof(TICEntry),
                        sizeof(TICEntry)),
            .tsc_host =
                host_of(sampler_table.current_gpu_addr + sampler_index * sizeof(TSCEntry),
                        sizeof(TSCEntry)),
            .tic = image_table.descriptors[view_index],
            .tsc = sampler_table.descriptors[sampler_index],
            .raw = reads[i].raw,
            .view_index = view_index,
            .sampler_index = sampler_index,
            .view = views[i].id,
            .sampler = samplers[i],
        };
        if (entry.handle_host == nullptr || entry.tic_host == nullptr ||
            entry.tsc_host == nullptr ||
            std::memcmp(entry.handle_host, &entry.raw, sizeof(entry.raw)) != 0 ||
            std::memcmp(entry.tic_host, &entry.tic, sizeof(entry.tic)) != 0 ||
            std::memcmp(entry.tsc_host, &entry.tsc, sizeof(entry.tsc)) != 0) {
            memo.entries.clear();
            return;
        }
        memo.entries.push_back(entry);
    }
    if (mapping != gpu_memory->MappingEpoch() || generation != device_memory.TranslationGeneration() ||
        sparse != Tegra::Nx2SparseBackingEpoch()) {
        return;
    }
    memo.memory = gpu_memory;
    memo.image_table = &image_table;
    memo.mapping_epoch = mapping;
    memo.device_generation = generation;
    memo.syncpoint_shim = shim;
    memo.sparse_epoch = sparse;
    memo.image_changes = image_table.changes;
    memo.sampler_changes = sampler_table.changes;
    memo.via_header_index = via_header_index;
    memo.valid = true;
}

template <class P>
void TextureCache<P>::CheckFeedbackLoop(std::span<const ImageViewInOut> views,
                                        size_t first_fragment_view) {
    // EDEN_NX2_RX_RT_FIT=3: this draw's, set below when it samples a color target's image.
    nx2_in_pass_feedback = false;
    if (!Settings::values.barrier_feedback_loops.GetValue()) {
        return;
    }

    // EDEN_NX2_RX_RT_FIT=1 / 3 check every draw: the color feedback barrier is all that orders a
    // draw after the previous ones, and the cache key does not follow the views a draw samples.
    if (render_targets_serial == last_feedback_loop_serial &&
        texture_bindings_serial == last_feedback_texture_serial &&
        !Nx2Reactive::FitOrdersFeedback(rt_fit)) {
        if (last_feedback_loop_result) {
            runtime.BarrierFeedbackLoop();
        }
        return;
    }

    if (rt_active_mask == 0) {
        last_feedback_loop_serial = render_targets_serial;
        last_feedback_texture_serial = texture_bindings_serial;
        last_feedback_loop_result = false;
        return;
    }
    const u32 depth_bit = 1u << NUM_RT;
    const bool depth_active = (rt_active_mask & depth_bit) != 0;

    const bool requires_barrier = [&] {
        for (size_t view_index = 0; view_index < views.size(); ++view_index) {
            const ImageViewInOut& view = views[view_index];
            if (!view.id) {
                continue;
            }

            const ImageId view_image_id = slot_image_views[view.id].image_id;
            if (Nx2Reactive::FitOrdersFeedback(rt_fit)) [[unlikely]] {
                // EDEN_NX2_RX_RT_FIT=1 / 3: a draw sampling a color target's image (the target it
                // renders into, RtFit) sees the previous draws' writes, as the alias copy did: 1
                // ends the render pass, 3 records a barrier inside it (ConfigureDraw, light
                // draws) for a view its fragment stage reads (a storage image's `blacklist` is
                // its write), and looks on for a depth feedback loop (the view is a target's
                // below).
                bool target_image = false;
                for (size_t i = 0; i < NUM_RT && !target_image; ++i) {
                    target_image = (rt_active_mask & (1u << i)) && view_image_id == rt_image_id[i];
                }
                switch (Nx2Reactive::FitFeedbackFor(
                    rt_fit, target_image, view_index >= first_fragment_view && !view.blacklist)) {
                case Nx2Reactive::FitFeedback::EndPass:
                    return true;
                case Nx2Reactive::FitFeedback::InPass:
                    nx2_in_pass_feedback = true;
                    break;
                case Nx2Reactive::FitFeedback::None:
                    break;
                }
            }
            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view.id == render_targets.color_buffer_ids[i];
                if (is_continue)
                    continue;
            }

            if (depth_active && view.id == render_targets.depth_buffer_id)
                continue;

            {
                bool is_continue = false;
                for (size_t i = 0; i < 8; ++i)
                    is_continue |= (rt_active_mask & (1u << i)) && view_image_id == rt_image_id[i];
                if (is_continue)
                    continue;
            }
            if (depth_active && view_image_id == rt_depth_image_id) {
                return true;
            }
        }

        return false;
    }();

    last_feedback_loop_serial = render_targets_serial;
    last_feedback_texture_serial = texture_bindings_serial;
    last_feedback_loop_result = requires_barrier;
    if (requires_barrier) {
        // The render pass ends: its barrier covers the color targets too.
        nx2_in_pass_feedback = false;
        runtime.BarrierFeedbackLoop();
    }
}

template <class P>
typename P::Sampler* TextureCache<P>::GetSampler(u32 index, bool compute) {
    return &slot_samplers[GetSamplerId(index, compute)];
}

template <class P>
SamplerId TextureCache<P>::GetSamplerId(u32 index, bool compute) {
    auto& table = compute ? channel_state->compute_sampler_table : channel_state->graphics_sampler_table;
    if (index > table.current_limit) {
        LOG_TRACE(HW_GPU, "Invalid sampler index={}", index);
        return NULL_SAMPLER_ID;
    }
    auto const [descriptor, is_new] = table.Read(*gpu_memory, index);
    if (is_new) {
        const auto id = FindSampler(descriptor, compute);
        table.bound_ids[index] = id;
        return id;
    }
    return table.bound_ids[index];
}

template <class P>
const typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) const noexcept {
    return slot_samplers[id];
}

template <class P>
typename P::Sampler& TextureCache<P>::GetSampler(SamplerId id) noexcept {
    return slot_samplers[id];
}

template <class P>
void TextureCache<P>::SynchronizeComputeDescriptors(GPUVAddr tic_address, u32 tic_limit,
                                                    GPUVAddr tsc_address, u32 tsc_limit) {
    const bool samplers_changed =
        channel_state->compute_sampler_table.Synchronize(tsc_address, tsc_limit);
    const bool images_changed =
        channel_state->compute_image_table.Synchronize(tic_address, tic_limit);
    if (samplers_changed || images_changed) {
        ++texture_bindings_serial;
    }
}

template <class P>
void TextureCache<P>::SynchronizeDescriptors(bool compute) {
    if (compute) {
        const bool linked_tsc = kepler_compute->launch_description.linked_tsc;
        const u32 tic_limit = kepler_compute->regs.tic.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : kepler_compute->regs.tsc.limit;
        SynchronizeComputeDescriptors(kepler_compute->regs.tic.Address(), tic_limit,
                                      kepler_compute->regs.tsc.Address(), tsc_limit);
    } else {
        const bool linked_tsc = maxwell3d->regs.sampler_binding == Tegra::Engines::Maxwell3D::Regs::SamplerBinding::ViaHeaderBinding;
        const u32 tic_limit = maxwell3d->regs.tex_header.limit;
        const u32 tsc_limit = linked_tsc ? tic_limit : maxwell3d->regs.tex_sampler.limit;
        bool bindings_changed = false;
        if (channel_state->graphics_sampler_table.Synchronize(maxwell3d->regs.tex_sampler.Address(), tsc_limit))
            bindings_changed = true;
        if (channel_state->graphics_image_table.Synchronize(maxwell3d->regs.tex_header.Address(), tic_limit))
            bindings_changed = true;
        if (bindings_changed) {
            ++texture_bindings_serial;
        }
    }
}

template <class P>
bool TextureCache<P>::RescaleRenderTargets(bool is_clear) {
    static const bool skip_clear_upload = [] {
        const char* value = std::getenv("EDEN_NX2_SKIP_CLEAR_UPLOAD");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    auto& flags = maxwell3d->dirty.flags;
    const auto& regs = maxwell3d->regs;
    const bool clear_color_full = is_clear && skip_clear_upload && regs.clear_surface.layer == 0 &&
                                  regs.clear_surface.R && regs.clear_surface.G &&
                                  regs.clear_surface.B && regs.clear_surface.A;
    const bool clear_depth_full =
        is_clear && skip_clear_upload && regs.clear_surface.layer == 0 && regs.clear_surface.Z;
    u32 scale_rating = 0;
    bool rescaled = false;
    std::array<ImageId, NUM_RT> tmp_color_images{};
    ImageId tmp_depth_image{};
    do {
        flags[Dirty::RenderTargets] = false;

        has_deleted_images = false;
        // Render target control is used on all render targets, so force look ups when this one is
        // up
        // EDEN_NX2_RX_RT_FIT: a surface clip write dirties only RenderTargets, and a target taken
        // for one clip (Nx2FindFitTarget) is looked up again for another.
        const bool force = Nx2FitForcesLookup(flags[Dirty::RenderTargetControl]);
        flags[Dirty::RenderTargetControl] = false;

        scale_rating = 0;
        bool any_rescaled = false;
        bool can_rescale = true;
        const auto check_rescale = [&](ImageViewId view_id, ImageId& id_save) {
            if (view_id != NULL_IMAGE_VIEW_ID && view_id != ImageViewId{}) {
                const auto& view = slot_image_views[view_id];
                const auto image_id = view.image_id;
                id_save = image_id;
                auto& image = slot_images[image_id];
                can_rescale &= ImageCanRescale(image);
                any_rescaled |= True(image.flags & ImageFlagBits::Rescaled) ||
                                GetFormatType(image.info.format) != SurfaceType::ColorTexture;
                scale_rating = std::max<u32>(scale_rating, image.scale_tick <= frame_tick
                                                               ? image.scale_rating + 1U
                                                               : image.scale_rating);
            } else {
                id_save = CORRUPT_ID;
            }
        };
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            if (flags[Dirty::ColorBuffer0 + index] || force) {
                flags[Dirty::ColorBuffer0 + index] = false;
                nx2_skip_clear_upload = clear_color_full && regs.clear_surface.RT == index;
                BindRenderTarget(&color_buffer_id, FindColorBuffer(index));
                nx2_skip_clear_upload = false;
            }
            check_rescale(color_buffer_id, tmp_color_images[index]);
        }
        // The surface clip, which a padded depth target's size depends on, has no flag of its own.
        if (flags[Dirty::ZetaBuffer] || force || depth_target_padded) {
            flags[Dirty::ZetaBuffer] = false;
            nx2_skip_clear_upload = clear_depth_full;
            BindRenderTarget(&render_targets.depth_buffer_id, FindDepthBuffer());
            nx2_skip_clear_upload = false;
        }
        check_rescale(render_targets.depth_buffer_id, tmp_depth_image);

        if (can_rescale) {
            rescaled = any_rescaled || scale_rating >= 2;
            const auto scale_up = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleUp(image);
                }
            };
            if (rescaled) {
                for (size_t index = 0; index < NUM_RT; ++index) {
                    scale_up(tmp_color_images[index]);
                }
                scale_up(tmp_depth_image);
                scale_rating = 2;
            }
        } else {
            rescaled = false;
            const auto scale_down = [this](ImageId image_id) {
                if (image_id != CORRUPT_ID) {
                    Image& image = slot_images[image_id];
                    ScaleDown(image);
                }
            };
            for (size_t index = 0; index < NUM_RT; ++index) {
                scale_down(tmp_color_images[index]);
            }
            scale_down(tmp_depth_image);
            scale_rating = 1;
        }
    } while (has_deleted_images);
    const auto set_rating = [this, scale_rating](ImageId image_id) {
        if (image_id != CORRUPT_ID) {
            Image& image = slot_images[image_id];
            image.scale_rating = scale_rating;
            if (image.scale_tick <= frame_tick) {
                image.scale_tick = frame_tick + 1;
            }
        }
    };
    for (size_t index = 0; index < NUM_RT; ++index) {
        set_rating(tmp_color_images[index]);
    }
    set_rating(tmp_depth_image);

    return rescaled;
}

template <class P>
void TextureCache<P>::UpdateRenderTargets(bool is_clear) {
    using namespace VideoCommon::Dirty;
    auto& flags = maxwell3d->dirty.flags;
    // EDEN_NX2_RX_MASKED_TARGETS: only the targets this draw can write are modified by it.
    const auto& regs = maxwell3d->regs;
    const auto color_marked = [&](size_t index) {
        if (!masked_targets) {
            return true;
        }
        const auto& mask = regs.color_mask[regs.color_mask_common ? 0 : index];
        const bool marked = Nx2Reactive::MarksTarget(
            true, is_clear, Nx2Reactive::ColorMaskWrites(mask.R, mask.G, mask.B, mask.A));
        if (!marked && render_targets.color_buffer_ids[index] &&
            ::Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
            ::Common::Nx2Reactive::Add(::Common::Nx2Reactive::Counter::MaskedColorTargets, 1);
        }
        return marked;
    };
    const auto depth_marked = [&] {
        if (!masked_targets) {
            return true;
        }
        const bool marked = Nx2Reactive::MarksTarget(
            true, is_clear, regs.depth_write_enabled != 0 || regs.stencil_enable != 0);
        if (!marked && render_targets.depth_buffer_id && ::Common::Nx2Reactive::StatsEnabled())
            [[unlikely]] {
            ::Common::Nx2Reactive::Add(::Common::Nx2Reactive::Counter::MaskedDepthTargets, 1);
        }
        return marked;
    };
    if (!flags[Dirty::RenderTargets]) {
        if (!is_clear && gpu_memory->UsesNativeTiling()) {
            // Reuse the mask built when these bindings changed. Active views still
            // need synchronization and the draw's current color/depth write masks.
            VisitActiveTargets<NUM_RT>(
                rt_active_mask,
                [&](size_t index) {
                    PrepareImageView(render_targets.color_buffer_ids[index], color_marked(index),
                                     false);
                },
                [&] { PrepareImageView(render_targets.depth_buffer_id, depth_marked(), false); });
            Nx2Profile::Add(Nx2Profile::Counter::InactiveTargetsSkipped,
                            NUM_RT + 1 - std::popcount(rt_active_mask));
            return;
        }
        {
            Nx2Profile::Scope scope{Nx2Profile::Zone::ClearPrepare,
                                    is_clear && Nx2Profile::FineEnabled()};
            for (size_t index = 0; index < NUM_RT; ++index) {
                ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
                PrepareImageView(color_buffer_id, color_marked(index),
                                 is_clear && IsFullClear(color_buffer_id));
            }
            const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;
            PrepareImageView(depth_buffer_id, depth_marked(),
                             is_clear && IsFullClear(depth_buffer_id));
        }
        return;
    }

    const VideoCommon::RenderTargets previous_render_targets = render_targets;
    const bool rescaled = [&] {
        Nx2Profile::Scope scope{Nx2Profile::Zone::ClearRescale,
                                is_clear && Nx2Profile::FineEnabled()};
        return RescaleRenderTargets(is_clear);
    }();
    if (is_rescaling != rescaled) {
        flags[Dirty::RescaleViewports] = true;
        flags[Dirty::RescaleScissors] = true;
        is_rescaling = rescaled;
    }

    const ImageViewId depth_buffer_id = render_targets.depth_buffer_id;
    {
        Nx2Profile::Scope scope{Nx2Profile::Zone::ClearPrepare,
                                is_clear && Nx2Profile::FineEnabled()};
        for (size_t index = 0; index < NUM_RT; ++index) {
            ImageViewId& color_buffer_id = render_targets.color_buffer_ids[index];
            PrepareImageView(color_buffer_id, color_marked(index),
                             is_clear && IsFullClear(color_buffer_id));
        }

        PrepareImageView(depth_buffer_id, depth_marked(),
                         is_clear && IsFullClear(depth_buffer_id));
    }

    rt_active_mask = 0;
    rt_image_id = {};
    for (size_t i = 0; i < rt_image_id.size(); ++i) {
        if (ImageViewId const view = render_targets.color_buffer_ids[i]; view) {
            rt_active_mask |= 1u << i;
            rt_image_id[i] = slot_image_views[view].image_id;
        }
    }
    if (depth_buffer_id) {
        rt_active_mask |= (1u << NUM_RT);
        rt_depth_image_id = slot_image_views[depth_buffer_id].image_id;
    } else {
        rt_depth_image_id = ImageId{};
    }

    for (size_t index = 0; index < NUM_RT; ++index) {
        render_targets.draw_buffers[index] = static_cast<u8>(maxwell3d->regs.rt_control.Map(index));
    }
    u32 up_scale = 1;
    u32 down_shift = 0;
    if (is_rescaling) {
        up_scale = Settings::values.resolution_info.up_scale;
        down_shift = Settings::values.resolution_info.down_shift;
    }
    render_targets.size = Extent2D{
        (maxwell3d->regs.surface_clip.width * up_scale) >> down_shift,
        (maxwell3d->regs.surface_clip.height * up_scale) >> down_shift,
    };
    render_targets.is_rescaled = is_rescaling;

    if (render_targets != previous_render_targets) {
        ++render_targets_serial;
    }
    if (Nx2ModeDiag::Enabled()) [[unlikely]] {
        // A dynamic resolution shows as other target or viewport sizes (nx2_mode_diag.h).
        const ImageId sized = rt_image_id[0] ? rt_image_id[0] : rt_depth_image_id;
        const auto& viewport = maxwell3d->regs.viewport_transform[0];
        Nx2ModeDiag::RenderTarget(sized ? slot_images[sized].info.size.width : 0,
                                  sized ? slot_images[sized].info.size.height : 0,
                                  viewport.scale_x, viewport.scale_y);
    }

    flags[Dirty::DepthBiasGlobal] = true;
}

template <class P>
typename P::Framebuffer* TextureCache<P>::GetFramebuffer() {
    if (last_framebuffer_id && last_framebuffer_serial == render_targets_serial) {
        return &slot_framebuffers[last_framebuffer_id];
    }
    const FramebufferId framebuffer_id = GetFramebufferId(render_targets);
    last_framebuffer_id = framebuffer_id;
    last_framebuffer_serial = render_targets_serial;
    return &slot_framebuffers[framebuffer_id];
}

template <class P>
ImageViewId TextureCache<P>::VisitImageView(u32 index, bool compute) {
    auto& table = compute ? channel_state->compute_image_table : channel_state->graphics_image_table;
    if (index > table.current_limit) {
        index = Tegra::Texture::TextureHeaderIndex(index, table.current_limit,
                                                   Settings::GetCurrentProgramID());
    }
    if (index > table.current_limit) {
        LOG_TRACE(HW_GPU, "Invalid image view index={}", index);
        return NULL_IMAGE_VIEW_ID;
    }
    auto const [descriptor, is_new] = table.Read(*gpu_memory, index);
    if (is_new) {
        if (IsValidEntry(*gpu_memory, descriptor)) {
            const auto [pair, is_new_tc] = channel_state->image_views.try_emplace(descriptor);
            if (is_new_tc)
                pair->second = CreateImageView(descriptor);
            PrepareImageView(pair->second, false, false);
            table.bound_ids[index] = pair->second;
            return pair->second;
        }
        table.bound_ids[index] = NULL_IMAGE_VIEW_ID;
        return NULL_IMAGE_VIEW_ID;
    }
    const auto id = table.bound_ids[index];
    if (id != NULL_IMAGE_VIEW_ID)
        PrepareImageView(id, false, false);
    return id;
}

template <class P>
FramebufferId TextureCache<P>::GetFramebufferId(const RenderTargets& key) {
    const auto [pair, is_new] = framebuffers.try_emplace(key);
    FramebufferId& framebuffer_id = pair->second;
    if (!is_new) {
        return framebuffer_id;
    }
    std::array<ImageView*, NUM_RT> color_buffers;
    std::ranges::transform(key.color_buffer_ids, color_buffers.begin(), [this](ImageViewId id) {
        return id ? &slot_image_views[id] : nullptr;
    });
    ImageView* const depth_buffer = key.depth_buffer_id ? &slot_image_views[key.depth_buffer_id] : nullptr;
    runtime.FlushDeferredClear();
    framebuffer_id = slot_framebuffers.insert(runtime, color_buffers, depth_buffer, key);
    return framebuffer_id;
}

template <class P>
void TextureCache<P>::WriteMemory(DAddr cpu_addr, size_t size) {
    ForEachImageInRegion(cpu_addr, size, [this, cpu_addr, size](ImageId image_id, Image& image) {
        MarkImageWritten(image_id, image, cpu_addr, size);
    });
}

template <class P>
void TextureCache<P>::MarkImageWritten(ImageId image_id, Image& image, DAddr cpu_addr,
                                       size_t size) {
    write_hits.fetch_add(1, std::memory_order_relaxed);
    if (True(image.flags & ImageFlagBits::UnwrittenSparse)) {
        // Written at last: a backed image replaces it where it is used next.
        image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
        return;
    }
    if (UploadsByLayer(image)) {
        MarkLayersWritten(image, cpu_addr, size);
        return;
    }
    if (MarkPartialWrite(image, cpu_addr, size)) {
        return;
    }
    if (True(image.flags & ImageFlagBits::CpuModified)) {
        return;
    }
    image.flags |= ImageFlagBits::CpuModified;
    if (True(image.flags & ImageFlagBits::Tracked)) {
        UntrackImage(image, image_id);
    }
}

template <class P>
void TextureCache<P>::WriteDmaCopy(GPUVAddr src_addr, GPUVAddr dest_addr, size_t size,
                                   std::span<const std::pair<DAddr, size_t>> gpu_written_dest) {
    const std::optional<DAddr> src = gpu_memory->GpuToCpuAddress(src_addr);
    const std::optional<DAddr> dest = gpu_memory->GpuToCpuAddress(dest_addr);
    if (!src || !dest) {
        return;
    }
    // Destination bytes guest memory doesn't hold yet: the buffer cache's GPU writes and the
    // bytes of images the GPU wrote over the source.
    boost::container::small_vector<std::pair<DAddr, size_t>, 8> unheld(gpu_written_dest.begin(),
                                                                       gpu_written_dest.end());
    ForEachImageInRegion(*src, size, [&](ImageId, Image& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return;
        }
        const DAddr begin = (std::max)(static_cast<DAddr>(image.cpu_addr), *src);
        const DAddr end = (std::min)(static_cast<DAddr>(image.cpu_addr_end), *src + size);
        unheld.emplace_back(*dest + (begin - *src), end - begin);
    });
    const DAddr dest_end = *dest + size;
    ForEachImageInRegion(*dest, size, [&](ImageId image_id, Image& image) {
        // An upload would take bytes guest memory doesn't hold.
        const bool takes_unheld = std::ranges::any_of(unheld, [&image](const auto& range) {
            return range.first < image.cpu_addr_end && image.cpu_addr < range.first + range.second;
        });
        // GPU-written contents outside the copy are only in the image.
        const bool keeps_gpu_contents = True(image.flags & ImageFlagBits::GpuModified) &&
                                        (image.cpu_addr < *dest || image.cpu_addr_end > dest_end);
        if (!takes_unheld && !keeps_gpu_contents) {
            MarkImageWritten(image_id, image, *dest, size);
        }
    });
}

template <class P>
bool TextureCache<P>::IsDownloadable(const ImageBase& image) const noexcept {
    if (!image.IsSafeGpuCopy() || True(image.flags & (ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels))) {
        return false;
    }
    if (image.info.num_samples == 1) {
        return true;
    }
    if constexpr (P::HAS_MSAA_DOWNLOADS) {
        return runtime.CanDownloadMsaa(image.info);
    } else {
        return false;
    }
}

template <class P>
bool TextureCache<P>::WrittenBackForJoins(const ImageBase& image) const noexcept {
    return image.nx2_written_back_tick == image.modification_tick &&
           False(image.flags & ImageFlagBits::CpuModified);
}

template <class P>
bool TextureCache<P>::CanWriteBackOverlap(const ImageBase& image) const {
    // Written through the bound address space, so only images it maps at their own address.
    return True(image.flags & ImageFlagBits::GpuModified) && IsDownloadable(image) &&
           False(image.flags & (ImageFlagBits::IsDecoding | ImageFlagBits::Sparse)) &&
           gpu_memory->GpuToCpuAddress(image.gpu_addr) == std::optional{image.cpu_addr};
}

template <class P>
void TextureCache<P>::WriteBackBadOverlaps(ImageId new_image_id) {
    // Oldest first, so where they overlap the newest data lands last.
    boost::container::small_vector<ImageId, 8> ids;
    for (const ImageId overlap_id : join_bad_overlap_ids) {
        const Image& overlap = slot_images[overlap_id];
        if (overlap_id == new_image_id || WrittenBackForJoins(overlap) ||
            !CanWriteBackOverlap(overlap)) {
            continue;
        }
        ids.push_back(overlap_id);
    }
    // Newer data an earlier join wrote back goes back again after the older image it overlaps. If
    // it cannot (the CPU wrote there since), the older image stays out.
    for (size_t index = 0; index < ids.size();) {
        const Image& image = slot_images[ids[index]];
        bool keep = true;
        for (const ImageId other_id : image.overlapping_images) {
            const Image& other = slot_images[other_id];
            if (other_id == new_image_id || other.nx2_written_back_tick == ~u64{0} ||
                other.nx2_written_back_tick <= image.modification_tick ||
                std::ranges::find(ids, other_id) != ids.end()) {
                continue;
            }
            if (True(other.flags & ImageFlagBits::CpuModified) || !CanWriteBackOverlap(other)) {
                keep = false;
                break;
            }
            ids.push_back(other_id);
        }
        if (keep) {
            ++index;
        } else {
            ids.erase(ids.begin() + index);
        }
    }
    if (ids.empty()) {
        return;
    }
    std::ranges::sort(ids, [this](ImageId lhs, ImageId rhs) {
        return slot_images[lhs].modification_tick < slot_images[rhs].modification_tick;
    });
    struct Pending {
        ImageId id;
        decltype(FullDownloadCopies(std::declval<const ImageInfo&>())) copies;
        decltype(runtime.DownloadStagingBuffer(size_t{})) map;
    };
    boost::container::small_vector<Pending, 8> pending;
    for (const ImageId id : ids) {
        Image& overlap = slot_images[id];
        auto map = runtime.DownloadStagingBuffer(overlap.unswizzled_size_bytes);
        auto copies = FullDownloadCopies(overlap.info);
        overlap.DownloadMemory(map, copies);
        pending.push_back(Pending{id, std::move(copies), map});
    }
    runtime.Finish();
    for (auto& item : pending) {
        ImageBase& overlap = slot_images[item.id];
        SwizzleImage(*gpu_memory, overlap.gpu_addr, overlap.info, item.copies,
                     item.map.mapped_span, swizzle_data_buffer);
        // Guest memory holds this image as it is now: a later join over it need not wait again.
        overlap.nx2_written_back_tick = overlap.modification_tick;
        join_writeback_bytes += overlap.guest_size_bytes;
    }
    join_writebacks += pending.size();
}

template <class P>
void TextureCache<P>::DownloadMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> images;
    ForEachImageInRegion(cpu_addr, size, [this, &images](ImageId image_id, ImageBase& image) {
        if (!IsDownloadable(image)) {
            return;
        }
        image.flags &= ~ImageFlagBits::GpuModified;
        images.push_back(image_id);
    });
    if (images.empty()) {
        return;
    }
    if (Nx2Stages::GpuPages().Live()) [[unlikely]] {
        for (const ImageId image_id : images) {
            Nx2UnmarkImagePages(slot_images[image_id], image_id, sparse_views, page_table,
                                slot_map_views, slot_images, YUZU_PAGEBITS);
        }
    }
    std::ranges::sort(images, [this](ImageId lhs, ImageId rhs) {
        return slot_images[lhs].modification_tick < slot_images[rhs].modification_tick;
    });
    for (const ImageId image_id : images) {
        Image& image = slot_images[image_id];
        auto map = runtime.DownloadStagingBuffer(image.unswizzled_size_bytes);
        const auto copies = FullDownloadCopies(image.info);
        image.DownloadMemory(map, copies);
        runtime.Finish();
        SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, map.mapped_span,
                     swizzle_data_buffer);
    }
}

template <class P>
std::optional<VideoCore::RasterizerDownloadArea> TextureCache<P>::GetFlushArea(DAddr cpu_addr,
                                                                               u64 size) {
    std::optional<VideoCore::RasterizerDownloadArea> area{};
    ForEachImageInRegion(cpu_addr, size, [&](ImageId image_id, ImageBase& image) {
        if (read_latch_age != 0) [[unlikely]] {
            image.nx2_last_cpu_read = frame_tick;
        }
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return;
        }
        if (!area) {
            area.emplace();
            area->start_address = cpu_addr;
            area->end_address = cpu_addr + size;
            area->preemtive = true;
        }
        area->start_address = (std::min)(area->start_address, image.cpu_addr);
        area->end_address = (std::max)(area->end_address, image.cpu_addr_end);
        if (no_rt_latch) [[unlikely]] {
            return;
        }
        for (auto image_view_id : image.image_view_ids) {
            auto& image_view = slot_image_views[image_view_id];
            image_view.flags |= ImageViewFlagBits::PreemtiveDownload;
        }
        area->preemtive &= image.info.forced_flushed;
        if (!image.info.forced_flushed) {
            image.nx2_read_latched = true;
            if (track_read_latches) [[unlikely]] {
                read_latches.Add(image_id);
            }
        }
        image.info.forced_flushed = true;
    });
    return area;
}

template <class P>
void TextureCache<P>::UnmapMemory(DAddr cpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, id);
        }
        UnregisterImage(id);
        DeleteImage(id);
    }
}

template <class P>
void TextureCache<P>::UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size) {
    boost::container::small_vector<ImageId, 16> deleted_images;
    ForEachImageInRegionGPU(as_id, gpu_addr, size,
                            [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        Image& image = slot_images[id];
        if (MarkPartialRemap(image, gpu_addr, size)) {
            continue;
        }
        if (False(image.flags & ImageFlagBits::CpuModified)) {
            image.flags |= ImageFlagBits::CpuModified;
            if (True(image.flags & ImageFlagBits::Tracked)) {
                UntrackImage(image, id);
            }
        }
        image.dirty_layers.clear(); // all of it
        if (True(image.flags & ImageFlagBits::Remapped)) {
            continue;
        }
        image.flags |= ImageFlagBits::Remapped;
    }
}

// A 2D-engine copy between two 3D surfaces names one depth slice by its address inside the
// volume (The Duskbloods network test copies its 16x16x16 grading table slice by slice). Copy
// that slice of the cached 3D images when both exist with the surface's size and format;
// otherwise the 2D engine copies it in guest memory (Fermi2D::CopyVolumeSliceInMemory).
template <class P>
std::optional<bool> TextureCache<P>::CopyVolumeSlice(const Tegra::Engines::Fermi2D::Surface& dst,
                                                     const Tegra::Engines::Fermi2D::Surface& src,
                                                     const Tegra::Engines::Fermi2D::Config& copy) {
    using Tegra::Engines::Fermi2D;
    const auto is_volume = [](const Fermi2D::Surface& surface) {
        return surface.depth > 1 && surface.linear == Fermi2D::MemoryLayout::BlockLinear &&
               surface.layer == 0;
    };
    const bool whole_slice = copy.src_x0 == 0 && copy.src_y0 == 0 && copy.dst_x0 == 0 &&
                             copy.dst_y0 == 0 && copy.src_x1 == static_cast<s32>(src.width) &&
                             copy.src_y1 == static_cast<s32>(src.height) &&
                             copy.dst_x1 == static_cast<s32>(dst.width) &&
                             copy.dst_y1 == static_cast<s32>(dst.height);
    if (!is_volume(src) || !is_volume(dst) || !whole_slice || src.format != dst.format ||
        src.width != dst.width || src.height != dst.height) {
        return std::nullopt;
    }
    const auto format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(src.format);
    struct Slice {
        ImageId id;
        s32 depth;
    };
    // `covered`: a volume of the surface's shape covers the address (with or without a slice there).
    const auto find_slice = [&](const Fermi2D::Surface& surface,
                                bool* covered = nullptr) -> std::optional<Slice> {
        std::optional<Slice> found;
        const GPUVAddr address = surface.Address();
        ForEachImageInRegionGPU(channel_state->gpu_memory.GetID(), address, 1,
                                [&](ImageId id, Image& image) {
            if (image.info.type != ImageType::e3D || image.info.format != format ||
                image.info.size.width != surface.width ||
                image.info.size.height != surface.height ||
                image.info.size.depth != surface.depth || address < image.gpu_addr) {
                return false;
            }
            if (covered) {
                *covered = true;
            }
            const auto offset = static_cast<u32>(address - image.gpu_addr);
            const auto it = std::ranges::find(image.slice_offsets, offset);
            if (it == image.slice_offsets.end()) {
                return false;
            }
            const SubresourceBase base =
                image.slice_subresources[std::distance(image.slice_offsets.begin(), it)];
            if (base.level != 0) {
                return false;
            }
            found = Slice{id, base.layer};
            return true;
        });
        return found;
    };
    bool src_covered = false;
    bool dst_covered = false;
    auto src_slice = find_slice(src, &src_covered);
    auto dst_slice = find_slice(dst, &dst_covered);
    // A volume the cache doesn't hold (not sampled yet, or collected) is made here: falling back
    // to the generic path turns each slice into a 2D image of its own, and the table sampled next
    // misses what the copy wrote. Only at slice 0, where the slice's address is the volume's base
    // (the game copies slices in order, each to the same slice): a later slice's base would be
    // guessed from the other side's slice, and a copy between different slices would put the
    // volume over unrelated memory.
    if (!src_slice || !dst_slice) {
        const s32 depth = src_slice ? src_slice->depth : dst_slice ? dst_slice->depth : 0;
        const auto make_volume = [&](const Fermi2D::Surface& surface) {
            if (depth != 0) {
                return;
            }
            ImageInfo info{surface};
            info.type = ImageType::e3D;
            info.size.depth = surface.depth;
            info.rescaleable = false;
            info.downscaleable = false;
            const GPUVAddr base = surface.Address();
            if (FindOrInsertImage(info, base)) {
                static u32 made{};
                if (made++ < 16) {
                    LOG_INFO(HW_GPU, "2D copy between 3D surfaces: made volume {:#x} {}x{}x{}",
                             base, surface.width, surface.height, surface.depth);
                }
            }
        };
        if (!src_slice && !src_covered) {
            make_volume(src);
            src_slice = find_slice(src);
        }
        if (!dst_slice && !dst_covered) {
            make_volume(dst);
            dst_slice = find_slice(dst);
        }
    }
    if (!src_slice || !dst_slice || src_slice->id == dst_slice->id) {
        static u32 reported{};
        if (reported++ < 16) {
            LOG_WARNING(HW_GPU,
                        "2D copy between 3D surfaces {:#x} -> {:#x} without cached volumes "
                        "(source {}, destination {}): copied in guest memory",
                        src.Address(), dst.Address(), src_slice ? "found" : "missing",
                        dst_slice ? "found" : "missing");
        }
        return false;
    }
    runtime.FlushDeferredClear();
    PrepareImage(src_slice->id, false, false);
    PrepareImage(dst_slice->id, true, false);
    const ImageCopy slice_copy{
        .src_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1},
        .dst_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1},
        .src_offset = {0, 0, src_slice->depth},
        .dst_offset = {0, 0, dst_slice->depth},
        .extent = {src.width, src.height, 1},
    };
    runtime.CopyImage(slot_images[dst_slice->id], slot_images[src_slice->id],
                      std::span{&slice_copy, 1});
    static u32 logged{};
    if (logged++ < 16) {
        LOG_INFO(HW_GPU, "2D copy of a 3D slice {:#x} -> {:#x} ({}x{}, depth {} -> {})",
                 src.Address(), dst.Address(), src.width, src.height, src_slice->depth,
                 dst_slice->depth);
    }
    return true;
}

template <class P>
bool TextureCache<P>::TemporalUpscale(const Tegra::Engines::Fermi2D::Surface& dst,
                                      const Tegra::Engines::Fermi2D::Surface& src,
                                      const Tegra::Engines::Fermi2D::Surface& motion_vectors,
                                      std::array<f32, 2> jitter, std::array<f32, 2> motion_scale,
                                      bool use_history,
                                      std::optional<std::array<u32, 2>> render_region,
                                      std::optional<std::array<u32, 2>> output_region,
                                      const UpscaleDepth* depth) {
    if constexpr (FRAMEBUFFER_BLITS) {
        return false;
    } else {
        // Each place the images cannot be resolved is logged once (by line).
        const auto declined = [](int line) {
            static std::vector<int> logged;
            if (std::ranges::find(logged, line) == logged.end()) {
                logged.push_back(line);
                LOG_WARNING(HW_GPU, "Temporal upscale declined by the texture cache (line {})",
                            line);
            }
            return false;
        };
        const Tegra::Engines::Fermi2D::Config copy{
            .operation = Tegra::Engines::Fermi2D::Operation::SrcCopy,
            .filter = Tegra::Engines::Fermi2D::Filter::Bilinear,
            .must_accelerate = true,
            .dst_x0 = 0,
            .dst_y0 = 0,
            .dst_x1 = static_cast<s32>(dst.width),
            .dst_y1 = static_cast<s32>(dst.height),
            .src_x0 = 0,
            .src_y0 = 0,
            .src_x1 = static_cast<s32>(src.width),
            .src_y1 = static_cast<s32>(src.height),
        };
        const auto result = GetBlitImages(dst, src, copy);
        if (!result) {
            return declined(__LINE__);
        }
        const auto& motion_surface = use_history ? motion_vectors : src;
        const ImageInfo motion_info(motion_surface);
        has_deleted_images = false;
        const ImageId motion_id =
            FindOrInsertImage(motion_info, motion_surface.Address(), RelaxedOptions{});
        // Only FSR 3.1 reads the depth: without a usable one the stand-in draws.
        ImageId depth_id{};
        if (use_history && depth && runtime.WantsUpscaleDepth()) {
            depth_id = FindOrInsertImage(ImageInfo(depth->tic), depth->tic.Address(),
                                         RelaxedOptions{});
        }
        if (has_deleted_images || !motion_id) {
            return declined(__LINE__);
        }
        const ImageId dst_id = result->dst_id;
        const ImageId src_id = result->src_id;
        PrepareImage(src_id, false, false);
        PrepareImage(motion_id, false, false);
        PrepareImage(dst_id, true, false);
        for (const ImageId id : {src_id, motion_id, dst_id}) {
            if (slot_images[id].info.num_samples != 1) {
                return declined(__LINE__);
            }
        }
        if (depth_id) {
            PrepareImage(depth_id, false, false);
            if (slot_images[depth_id].info.num_samples != 1 ||
                !IsUpscaleDepthFormat(slot_images[depth_id].info.format)) {
                depth_id = {};
            }
        }
        // With resolution scaling, bring the images that can follow to the same scale, as BlitImage
        // does; the stand-in reads each image at its own size, so any left behind still work.
        const auto rescaled = [&](ImageId id) {
            return True(slot_images[id].flags & ImageFlagBits::Rescaled);
        };
        if (rescaled(src_id) || rescaled(motion_id) || rescaled(dst_id)) {
            for (const ImageId id : {src_id, motion_id, dst_id, depth_id}) {
                if (id && !rescaled(id) && ImageCanRescale(slot_images[id])) {
                    ScaleUp(slot_images[id]);
                }
            }
        }
        // FSR 3.1 reads colour, motion and depth texel for texel: all at the colour's scale.
        if (depth_id && (rescaled(depth_id) != rescaled(src_id) ||
                         rescaled(motion_id) != rescaled(src_id))) {
            depth_id = {};
        }
        const Extent3D src_size = slot_images[src_id].info.size;
        if (src_size.width != src.width || src_size.height != src.height) {
            return declined(__LINE__);
        }
        // The game may render only part of its colour target.
        const std::array<u32, 2> guest_size =
            render_region.value_or(std::array{src_size.width, src_size.height});
        const std::array<u32, 2> render_size =
            rescaled(src_id)
                ? std::array{Settings::values.resolution_info.ScaleUp(guest_size[0]),
                             Settings::values.resolution_info.ScaleUp(guest_size[1])}
                : guest_size;
        // The jitter is in the input's guest pixels.
        if (rescaled(src_id)) {
            const f32 factor = Settings::values.resolution_info.up_factor;
            jitter = {jitter[0] * factor, jitter[1] * factor};
        }
        std::optional<std::array<u32, 2>> output_size;
        if (output_region) {
            output_size = rescaled(dst_id)
                              ? std::array{Settings::values.resolution_info.ScaleUp((*output_region)[0]),
                                           Settings::values.resolution_info.ScaleUp((*output_region)[1])}
                              : *output_region;
        }
        const auto view = [&](ImageId id, const Tegra::Engines::Fermi2D::Surface& surface,
                              PixelFormat format) -> std::optional<std::pair<FramebufferId, ImageViewId>> {
            const std::optional base = slot_images[id].TryFindBase(surface.Address());
            if (!base) {
                return std::nullopt;
            }
            const SubresourceRange range{.base = *base, .extent = {1, 1}};
            return RenderTargetFromImage(id, ImageViewInfo(ImageViewType::e2D, format, range));
        };
        const auto src_view = view(src_id, src, result->src_format);
        const auto motion_view = view(motion_id, motion_surface, motion_info.format);
        const auto dst_view = view(dst_id, dst, result->dst_format);
        if (!src_view || !motion_view || !dst_view) {
            return declined(__LINE__);
        }
        ImageViewId depth_view{};
        if (depth_id) {
            if (const std::optional base = slot_images[depth_id].TryFindBase(depth->tic.Address())) {
                const SubresourceRange range{.base = *base, .extent = {1, 1}};
                depth_view = FindOrEmplaceImageView(
                    depth_id, ImageViewInfo(ImageViewType::e2D, slot_images[depth_id].info.format,
                                            range));
            }
        }
        // After the views: creating them may reallocate the framebuffer slots.
        Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_view->first];
        return runtime.TemporalUpscale(
            dst_framebuffer, slot_image_views[dst_view->second], slot_image_views[src_view->second],
            slot_image_views[motion_view->second],
            depth_view ? &slot_image_views[depth_view] : nullptr, depth && depth->inverted,
            render_size, jitter, motion_scale, use_history, output_size);
    }
}

template <class P>
bool TextureCache<P>::BlitImage(const Tegra::Engines::Fermi2D::Surface& dst,
                                const Tegra::Engines::Fermi2D::Surface& src,
                                const Tegra::Engines::Fermi2D::Config& copy) {
    // A slice of a 3D image (a grading table) is copied within the cached volumes.
    if (const std::optional<bool> volume = CopyVolumeSlice(dst, src, copy)) {
        return *volume;
    }
    // A deferred clear parked before this copy has to land before it: realizing it afterwards
    // starts its clear pass after the copy and wipes what the copy wrote. That is what made
    // Ocarina of Time draw its terrain layer over the scene (#101): the game clears the
    // occlusion depth, blits the scene depth over it, and reads it back during the layer draw.
    // GetFramebufferId only flushes when it creates a framebuffer, so the bug starts on the
    // second frame. Texture cache copies bypass render passes and keep stream order here.
    // Only when the copy proceeds: a rejected blit writes nothing and must not realize the
    // clear ahead of the next draw that consumes it as its load-op. GetBlitImages cannot
    // invalidate the parked clear: framebuffer removal flushes first (RemoveFramebuffers).
    const auto result = GetBlitImages(dst, src, copy);
    if (!result) {
        return false;
    }
    runtime.FlushDeferredClear();
    const BlitImages images = *result;
    const ImageId dst_id = images.dst_id;
    const ImageId src_id = images.src_id;

    PrepareImage(src_id, false, false);
    PrepareImage(dst_id, true, false);

    Image& dst_image = slot_images[dst_id];
    Image& src_image = slot_images[src_id];
    if (True(dst_image.flags & ImageFlagBits::Unbacked)) {
        static u32 logged{};
        if (logged++ < 64) {
            LOG_INFO(HW_GPU, "2D blit into unbacked image {:#x}: dst {:#x} {}x{} from {:#x} {}x{}",
                     dst_image.gpu_addr, dst.Address(), dst.width, dst.height, src.Address(),
                     src.width, src.height);
        }
    }
    bool is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
    bool is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);

    const bool is_resolve = src_image.info.num_samples != 1 && dst_image.info.num_samples == 1;
    if (is_src_rescaled != is_dst_rescaled) {
        if (ImageCanRescale(src_image)) {
            ScaleUp(src_image);
            is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
            if (is_resolve) {
                dst_image.info.rescaleable = true;
                for (const auto& alias : dst_image.aliased_images) {
                    Image& other_image = slot_images[alias.id];
                    other_image.info.rescaleable = true;
                }
            }
        }
        if (ImageCanRescale(dst_image)) {
            ScaleUp(dst_image);
            is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
        }
    }
    if (is_resolve && (is_src_rescaled != is_dst_rescaled)) {
        // A resolve requires both images to be the same dimensions. Resize down if needed.
        ScaleDown(src_image);
        ScaleDown(dst_image);
        is_src_rescaled = True(src_image.flags & ImageFlagBits::Rescaled);
        is_dst_rescaled = True(dst_image.flags & ImageFlagBits::Rescaled);
    }
    const auto& resolution = Settings::values.resolution_info;
    const auto scale_region = [&](Region2D& region) {
        region.start.x = resolution.ScaleUp(region.start.x);
        region.start.y = resolution.ScaleUp(region.start.y);
        region.end.x = resolution.ScaleUp(region.end.x);
        region.end.y = resolution.ScaleUp(region.end.y);
    };

    // TODO: Deduplicate
    const std::optional src_base = src_image.TryFindBase(src.Address());
    const SubresourceRange src_range{.base = src_base.value(), .extent = {1, 1}};
    const ImageViewInfo src_view_info(ImageViewType::e2D, images.src_format, src_range);
    const auto [src_framebuffer_id, src_view_id] = RenderTargetFromImage(src_id, src_view_info);
    const auto [src_samples_x, src_samples_y] = SamplesLog2(src_image.info.num_samples);
    Region2D src_region{
        Offset2D{.x = copy.src_x0 >> src_samples_x, .y = copy.src_y0 >> src_samples_y},
        Offset2D{.x = copy.src_x1 >> src_samples_x, .y = copy.src_y1 >> src_samples_y},
    };
    if (is_src_rescaled) {
        scale_region(src_region);
    }

    const std::optional dst_base = dst_image.TryFindBase(dst.Address());
    const SubresourceRange dst_range{.base = dst_base.value(), .extent = {1, 1}};
    const ImageViewInfo dst_view_info(ImageViewType::e2D, images.dst_format, dst_range);
    const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
    const auto [dst_samples_x, dst_samples_y] = SamplesLog2(dst_image.info.num_samples);
    Region2D dst_region{
        Offset2D{.x = copy.dst_x0 >> dst_samples_x, .y = copy.dst_y0 >> dst_samples_y},
        Offset2D{.x = copy.dst_x1 >> dst_samples_x, .y = copy.dst_y1 >> dst_samples_y},
    };
    if (is_dst_rescaled) {
        scale_region(dst_region);
    }

    // Always call this after src_framebuffer_id was queried, as the address might be invalidated.
    Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
    if constexpr (FRAMEBUFFER_BLITS) {
        // OpenGL blits from framebuffers, not images
        Framebuffer* const src_framebuffer = &slot_framebuffers[src_framebuffer_id];
        runtime.BlitFramebuffer(dst_framebuffer, src_framebuffer, dst_region, src_region,
                                copy.filter, copy.operation);
    } else {
        // Vulkan can blit images, but it lacks format reinterpretations
        // Provide a framebuffer in case it's necessary
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        runtime.BlitImage(dst_framebuffer, dst_view, src_view, dst_region, src_region, copy.filter,
                          copy.operation);
    }
    return true;
}

template <class P>
std::pair<typename P::ImageView*, bool> TextureCache<P>::TryFindFramebufferImageView(
    const Tegra::FramebufferConfig& config, DAddr cpu_addr) {
    const auto view_format = [&]() {
        switch (config.pixel_format) {
        case Service::android::PixelFormat::Rgb565:
            return PixelFormat::R5G6B5_UNORM;
        case Service::android::PixelFormat::Bgra8888:
            return PixelFormat::B8G8R8A8_UNORM;
        case Service::android::PixelFormat::Rgba1010102:
            return PixelFormat::A2B10G10R10_UNORM;
        case Service::android::PixelFormat::RgbaFp16:
            return PixelFormat::R16G16B16A16_FLOAT;
        default:
            return PixelFormat::A8B8G8R8_UNORM;
        }
    }();

    boost::container::small_vector<ImageId, 4> valid_image_ids;
    u32 incompatible{};
    // The game may render the present image through another GPU mapping of the same memory: an
    // image at another device address counts when it covers exactly that memory (port from
    // Orchid).
    const auto add_candidates = [&](DAddr address, bool physical_alias) {
        const auto it = page_table.find(address >> YUZU_PAGEBITS);
        if (it == page_table.end()) {
            return;
        }
        for (const ImageMapId map_id : it->second) {
            const ImageMapView& map = slot_map_views[map_id];
            const ImageBase& image = slot_images[map.image_id];
            if (image.cpu_addr != address || image.image_view_ids.empty()) {
                continue;
            }
            if (!VideoCore::Surface::IsViewCompatible(image.info.format, view_format, false, true)) {
                ++incompatible;
                continue;
            }
            if (physical_alias) {
                if (image.info.type != ImageType::e2D || image.info.num_samples != 1 ||
                    True(image.flags & (ImageFlagBits::Sparse | ImageFlagBits::SparseLayers |
                                        ImageFlagBits::Unbacked)) ||
                    image.info.resources.levels != 1 || image.info.resources.layers != 1 ||
                    image.info.block.width != 0 || image.info.block.depth != 0 ||
                    !config.block_height_log2 ||
                    image.info.block.height != *config.block_height_log2 ||
                    image.info.tile_width_spacing != 0 || config.allocation_size == 0 ||
                    image.guest_size_bytes != config.allocation_size ||
                    u64{config.stride} * BytesPerBlock(view_format) !=
                        Common::AlignUp(u64{config.width} * BytesPerBlock(view_format), u64{64}) ||
                    image.info.size.width != config.width || image.info.size.height != config.height ||
                    image.info.size.depth != 1 ||
                    !IsSamePhysicalRange(cpu_addr, address, config.allocation_size, [&](DAddr value) {
                        return value < (DAddr{1} << Tegra::MaxwellDeviceMemoryManager::AS_BITS)
                                   ? device_memory.GetPhysicalRawAddressFromDAddr(value) : PAddr{0};
                    })) {
                    continue;
                }
            }
            if (std::ranges::find(valid_image_ids, map.image_id) == valid_image_ids.end()) {
                valid_image_ids.push_back(map.image_id);
            }
        }
    };
    add_candidates(cpu_addr, false);
    const bool direct = !valid_image_ids.empty();
    if (!direct && config.allocation_size != 0) {
        if (const PAddr backing = device_memory.GetPhysicalRawAddressFromDAddr(cpu_addr);
            backing != 0) {
            Common::ScratchBuffer<u32> aliases;
            device_memory.ApplyOpOnPAddr(backing, aliases, [&](DAddr alias) {
                if (alias != cpu_addr) {
                    add_candidates(alias, true);
                }
            });
        }
    }

    const auto GetImageViewForFramebuffer = [&](ImageId image_id) {
        ImageViewInfo info{ImageViewType::e2D, view_format};
        if (config.blending == Tegra::BlendMode::Opaque) {
            info.x_source = static_cast<u8>(SwizzleSource::R);
            info.y_source = static_cast<u8>(SwizzleSource::G);
            info.z_source = static_cast<u8>(SwizzleSource::B);
            info.w_source = static_cast<u8>(SwizzleSource::OneFloat);
        }
        return std::make_pair(&slot_image_views[FindOrEmplaceImageView(image_id, info)],
                              slot_images[image_id].IsRescaled());
    };

    if (valid_image_ids.empty()) {
        // The presenter then shows guest memory, which a render target the GPU keeps leaves black.
        static std::atomic<u32> fallbacks{};
        if (const u32 count = fallbacks.fetch_add(1, std::memory_order_relaxed);
            count < 8 || (count & (count - 1)) == 0) {
            LOG_WARNING(HW_GPU,
                        "Present image at {:#x} ({}x{} {}) has no GPU image ({} incompatible), "
                        "shown from guest memory (#{})",
                        cpu_addr, config.width, config.height, view_format, incompatible,
                        count + 1);
        }
        return {};
    }
    if (!direct) {
        static std::atomic<u32> aliased{};
        if (aliased.fetch_add(1, std::memory_order_relaxed) < 4) {
            LOG_INFO(HW_GPU, "Present image at {:#x} found through a physical alias", cpu_addr);
        }
    }
    if (valid_image_ids.size() == 1) [[likely]] {
        return GetImageViewForFramebuffer(valid_image_ids.front());
    }
    auto most_recent = std::ranges::max_element(valid_image_ids, [&](auto a, auto b) {
        return slot_images[a].modification_tick < slot_images[b].modification_tick;
    });
    return GetImageViewForFramebuffer(*most_recent);
}

template <class P>
bool TextureCache<P>::HasUncommittedFlushes() const noexcept {
    return !uncommitted_downloads.empty();
}

template <class P>
bool TextureCache<P>::HasAsyncFlushWork() const noexcept {
    return !uncommitted_downloads.empty() || !uncommitted_async_buffers.empty();
}

template <class P>
bool TextureCache<P>::ShouldWaitAsyncFlushes() const noexcept {
    return !committed_downloads.empty() && !committed_downloads.front().empty();
}

template <class P>
void TextureCache<P>::CommitAsyncFlushes() {
    // This is intentionally passing the value by copy
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        auto& download_ids = uncommitted_downloads;
        const size_t redundant_images = DeduplicatePendingImageDownloads(download_ids, slot_images);
        if (download_ids.empty()) {
            committed_downloads.emplace_back(std::move(uncommitted_downloads));
            uncommitted_downloads.clear();
            async_buffers.emplace_back(std::move(uncommitted_async_buffers));
            uncommitted_async_buffers.clear();
            return;
        }
        size_t total_size_bytes = 0;
        size_t last_async_buffer_id = uncommitted_async_buffers.size();
        bool any_none_dma = false;
        for (PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes +=
                    Common::AlignUp(download_info.GetImage(slot_images).unswizzled_size_bytes, 64);
                any_none_dma = true;
                download_info.async_buffer_id = last_async_buffer_id;
            }
        }

        if (any_none_dma) {
            if (std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") && total_size_bytes >= 64_MiB) {
                LOG_WARNING(HW_GPU, "Large image readback batch: bytes={}, entries={}, duplicates_removed={}, submitted_batches={}, retained_buffers={}",
                            total_size_bytes, download_ids.size(), redundant_images,
                            committed_downloads.size(), async_buffers_death_ring.size());
                size_t traced_images = 0;
                for (const auto& download : download_ids) {
                    if (!download.is_swizzle || traced_images++ >= 8) continue;
                    const auto& image = download.GetImage(slot_images);
                    LOG_WARNING(HW_GPU, "Readback image: gpu={:#x}, cpu={:#x}, format={}, size={}x{}x{}, levels={}, layers={}, layer_stride={}, guest_bytes={}, download_bytes={}",
                                image.gpu_addr, image.cpu_addr, image.info.format,
                                image.info.size.width, image.info.size.height, image.info.size.depth,
                                image.info.resources.levels, image.info.resources.layers,
                                image.info.layer_stride, image.guest_size_bytes, image.unswizzled_size_bytes);
                }
            }
            auto download_map = runtime.DownloadStagingBuffer(total_size_bytes, true);
            for (const PendingDownload& download_info : download_ids) {
                if (download_info.is_swizzle) {
                    Image& image = download_info.GetImage(slot_images);
                    const auto copies = FullDownloadCopies(image.info);
                    image.DownloadMemory(download_map, copies);
                    download_map.offset += Common::AlignUp(image.unswizzled_size_bytes, 64);
                }
            }
            uncommitted_async_buffers.emplace_back(download_map);
        }

        async_buffers.emplace_back(std::move(uncommitted_async_buffers));
        uncommitted_async_buffers.clear();
    }
    committed_downloads.emplace_back(std::move(uncommitted_downloads));
    uncommitted_downloads.clear();
}

template <class P>
void TextureCache<P>::PopAsyncFlushes() {
    if (committed_downloads.empty()) {
        return;
    }
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            async_buffers.pop_front();
            return;
        }
        auto download_map = std::move(async_buffers.front());
        for (size_t i = download_ids.size(); i > 0; i--) {
            auto& download_info = download_ids[i - 1];
            auto& download_buffer = download_map[download_info.async_buffer_id];
            if (download_info.is_swizzle) {
                const ImageBase& image = download_info.GetImage(slot_images);
                const auto copies = FullDownloadCopies(image.info);
                download_buffer.offset -= Common::AlignUp(image.unswizzled_size_bytes, 64);
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                // Written by the CPU since the download was taken: these bytes are older.
                if (False(image.flags & ImageFlagBits::CpuModified)) {
                    SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, download_span,
                                 swizzle_data_buffer);
                }
            } else {
                const BufferDownload& buffer_info = slot_buffer_downloads[download_info.object_id];
                std::span<u8> download_span =
                    download_buffer.mapped_span.subspan(download_buffer.offset);
                gpu_memory->WriteBlockUnsafe(buffer_info.address, download_span.data(),
                                             buffer_info.size);
                slot_buffer_downloads.erase(download_info.object_id);
            }
        }
        for (auto& download_buffer : download_map) {
            async_buffers_death_ring.emplace_back(download_buffer);
        }
        committed_downloads.pop_front();
        async_buffers.pop_front();
    } else {
        const auto& download_ids = committed_downloads.front();
        if (download_ids.empty()) {
            committed_downloads.pop_front();
            return;
        }
        size_t total_size_bytes = 0;
        for (const PendingDownload& download_info : download_ids) {
            if (download_info.is_swizzle) {
                total_size_bytes += download_info.GetImage(slot_images).unswizzled_size_bytes;
            }
        }
        auto download_map = runtime.DownloadStagingBuffer(total_size_bytes);
        const size_t original_offset = download_map.offset;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            Image& image = download_info.GetImage(slot_images);
            const auto copies = FullDownloadCopies(image.info);
            image.DownloadMemory(download_map, copies);
            download_map.offset += image.unswizzled_size_bytes;
        }
        // Wait for downloads to finish
        runtime.Finish();
        download_map.offset = original_offset;
        std::span<u8> download_span = download_map.mapped_span;
        for (const PendingDownload& download_info : download_ids) {
            if (!download_info.is_swizzle) {
                continue;
            }
            const ImageBase& image = download_info.GetImage(slot_images);
            const auto copies = FullDownloadCopies(image.info);
            if (False(image.flags & ImageFlagBits::CpuModified)) {
                SwizzleImage(*gpu_memory, image.gpu_addr, image.info, copies, download_span,
                             swizzle_data_buffer);
            }
            download_map.offset += image.unswizzled_size_bytes;
            download_span = download_span.subspan(image.unswizzled_size_bytes);
        }
        committed_downloads.pop_front();
    }
}

template <class P>
ImageId TextureCache<P>::DmaImageId(const Tegra::DMA::ImageOperand& operand, bool is_upload) {
    const ImageInfo dst_info(operand);
    const ImageId dst_id = FindDMAImage(dst_info, operand.address);
    if (!dst_id) {
        return NULL_IMAGE_ID;
    }
    auto& image = slot_images[dst_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        // No need to waste time on an image that's synced with guest
        return NULL_IMAGE_ID;
    }
    if (image.info.type == ImageType::e3D) {
        // Don't accelerate 3D images.
        return NULL_IMAGE_ID;
    }
    if (!is_upload && !image.info.dma_downloaded) {
        // Force a full sync.
        image.info.dma_downloaded = true;
        return NULL_IMAGE_ID;
    }
    const auto base = image.TryFindBase(operand.address);
    if (!base) {
        return NULL_IMAGE_ID;
    }
    return dst_id;
}

template <class P>
bool TextureCache<P>::IsRescaling() const noexcept {
    return is_rescaling;
}

template <class P>
bool TextureCache<P>::IsRescaling(const ImageViewBase& image_view) const noexcept {
    if (image_view.type == ImageViewType::Buffer) {
        return false;
    }
    const ImageBase& image = slot_images[image_view.image_id];
    return True(image.flags & ImageFlagBits::Rescaled);
}

template <class P>
void TextureCache<P>::Nx2NoteRepeat(Common::Nx2Reactive::Counter reason, ImageId image_id) const {
    namespace Reactive = Common::Nx2Reactive;
    Reactive::Add(reason, 1);
    if (image_id) {
        std::scoped_lock lock{nx2_top_mutex};
        Nx2RepeatCount& entry = nx2_repeat_top[image_id.index];
        if (entry.count++ == 0) {
            entry.text = Nx2ImageText(image_id);
        }
        entry.reason = static_cast<u32>(reason);
    }
    if (!image_id || !Reactive::TakeRepeatLog()) {
        return;
    }
    const ImageBase& image = slot_images[image_id];
    std::string aliases;
    for (const AliasedImage& alias : image.aliased_images) {
        const ImageBase& other = slot_images[alias.id];
        aliases += fmt::format(" [{}x{} format {} gpu {:#x} tick {}]", other.info.size.width,
                               other.info.size.height, other.info.format, other.gpu_addr,
                               other.modification_tick);
    }
    LOG_INFO(HW_GPU,
             "nx2 reactive: light refusal {}: image {} gpu {:#x} cpu {:#x}, {}x{}x{} format {}, "
             "{} levels {} layers, flags {:#x}, forced flushed {}, read latched {}, tick {}, {} "
             "aliases{}",
             static_cast<u32>(reason), image_id.index, image.gpu_addr, image.cpu_addr,
             image.info.size.width, image.info.size.height, image.info.size.depth,
             image.info.format, image.info.resources.levels, image.info.resources.layers,
             static_cast<u32>(image.flags), image.info.forced_flushed, image.nx2_read_latched,
             image.modification_tick, image.aliased_images.size(), aliases);
}

template <class P>
std::string TextureCache<P>::Nx2ImageText(ImageId image_id) const {
    const ImageBase& image = slot_images[image_id];
    return fmt::format("image {} gpu {:#x} cpu {:#x} {}x{}x{} format {} type {} {} levels {} "
                       "layers flags {:#x} forced {} latched {} tick {} aliases {}",
                       image_id.index, image.gpu_addr, image.cpu_addr, image.info.size.width,
                       image.info.size.height, image.info.size.depth, image.info.format,
                       static_cast<u32>(image.info.type), image.info.resources.levels,
                       image.info.resources.layers, static_cast<u32>(image.flags),
                       image.info.forced_flushed, image.nx2_read_latched, image.modification_tick,
                       image.aliased_images.size());
}

template <class P>
void TextureCache<P>::Nx2ReportTop() {
    std::vector<std::pair<u64, std::string>> repeats;
    std::vector<std::pair<u64, std::string>> pairs;
    {
        std::scoped_lock lock{nx2_top_mutex};
        for (auto& [index, entry] : nx2_repeat_top) {
            repeats.emplace_back(entry.count,
                                 fmt::format("reason {}, {}", entry.reason, std::move(entry.text)));
        }
        for (auto& [key, entry] : nx2_alias_pairs) {
            pairs.emplace_back(entry.count, std::move(entry.text));
        }
        nx2_repeat_top.clear();
        nx2_alias_pairs.clear();
    }
    constexpr size_t TOP = 4;
    const auto by_count = [](const auto& lhs, const auto& rhs) { return lhs.first > rhs.first; };
    std::ranges::sort(repeats, by_count);
    std::ranges::sort(pairs, by_count);
    for (size_t i = 0; i < (std::min)(TOP, repeats.size()); ++i) {
        LOG_INFO(HW_GPU, "nx2 reactive: top light refusal {}: {} draws, {}", i, repeats[i].first,
                 repeats[i].second);
    }
    for (size_t i = 0; i < (std::min)(TOP, pairs.size()); ++i) {
        LOG_INFO(HW_GPU, "nx2 reactive: top alias sync {}: {} copies {}", i, pairs[i].first,
                 pairs[i].second);
    }
}

template <class P>
bool TextureCache<P>::RenderTargetsNeedRepeat() const {
    if (Settings::values.barrier_feedback_loops.GetValue() && last_feedback_loop_result) {
        if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
            Nx2NoteRepeat(Common::Nx2Reactive::Counter::RepeatFeedback, ImageId{});
        }
        return true;
    }
    // An alias with an older tick is left alone (SynchronizeAliases copies newer ones only), and
    // stays older while nothing else is drawn, copied or uploaded.
    const auto repeats = [this](ImageId image_id) {
        const ImageBase& image = slot_images[image_id];
        if (True(image.flags & (ImageFlagBits::CpuModified | ImageFlagBits::SparseLayers |
                                ImageFlagBits::UnwrittenSparse))) {
            if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
                Nx2NoteRepeat(True(image.flags & ImageFlagBits::CpuModified)
                                  ? Common::Nx2Reactive::Counter::RepeatRtCpuModified
                                  : Common::Nx2Reactive::Counter::RepeatRtSparse,
                              image_id);
            }
            return true;
        }
        const bool newer_alias =
            std::ranges::any_of(image.aliased_images, [&](const AliasedImage& alias) {
                return slot_images[alias.id].modification_tick > image.modification_tick;
            });
        if (newer_alias && Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
            Nx2NoteRepeat(Common::Nx2Reactive::Counter::RepeatRtAlias, image_id);
        }
        return newer_alias;
    };
    for (size_t index = 0; index < NUM_RT; ++index) {
        if ((rt_active_mask & (1u << index)) != 0 && repeats(rt_image_id[index])) {
            return true;
        }
    }
    return (rt_active_mask & (1u << NUM_RT)) != 0 && repeats(rt_depth_image_id);
}

template <class P>
bool TextureCache<P>::ViewsNeedRepeat(std::span<const ImageViewInOut> views) const {
    for (const ImageViewInOut& view : views) {
        if (!view.id) {
            continue;
        }
        const ImageViewBase& image_view = slot_image_views[view.id];
        if (image_view.IsBuffer()) {
            continue;
        }
        const ImageBase& image = slot_images[image_view.image_id];
        if (True(image.flags & ImageFlagBits::CpuModified)) {
            if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
                Nx2NoteRepeat(Common::Nx2Reactive::Counter::RepeatViewCpuModified,
                              image_view.image_id);
            }
            return true;
        }
        for (const AliasedImage& alias : image.aliased_images) {
            if (slot_images[alias.id].modification_tick > image.modification_tick) {
                if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
                    Nx2NoteRepeat(Common::Nx2Reactive::Counter::RepeatViewAlias,
                                  image_view.image_id);
                }
                return true;
            }
        }
    }
    return false;
}

template <class P>
bool TextureCache<P>::IsRegionGpuModified(DAddr addr, size_t size) {
    bool is_modified = false;
    ForEachImageInRegion(addr, size, [&is_modified](ImageId, ImageBase& image) {
        if (False(image.flags & ImageFlagBits::GpuModified)) {
            return false;
        }
        is_modified = true;
        return true;
    });
    return is_modified;
}

template <class P>
bool TextureCache<P>::UsesMaxwellGobsAt(GPUVAddr gpu_addr, size_t size, bool is_write) {
    if (!Tegra::Nx2HonorsGobHint() || !gpu_memory->UsesNativeTiling()) {
        return false;
    }
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, size);
    if (!cpu_addr) {
        return false;
    }
    // Index 1: images that start at the address, which count before others in the range.
    std::array<bool, 2> hinted{};
    std::array<bool, 2> gpu_output{};
    ForEachImageInRegion(*cpu_addr, size, [&](ImageId, ImageBase& image) {
        if (True(image.flags & ImageFlagBits::Remapped)) {
            return;
        }
        const size_t exact = image.gpu_addr == gpu_addr ? 1 : 0;
        if (image.info.maxwell_gobs) {
            hinted[exact] = true;
        } else if (image.IsSafeGpuCopy()) {
            // The GPU's own output, in the Switch 2 order. GpuModified alone stays set after a
            // copy replaced what the GPU drew.
            gpu_output[exact] = true;
        }
    });
    if (hinted[1]) {
        // What the GPU drew there before matters to a read; a write replaces it. Tears of the
        // Kingdom's movie network reuses the frame's memory for its own output.
        return is_write || !gpu_output[1];
    }
    return hinted[0] && !gpu_output[0] && !gpu_output[1];
}

template <class P>
std::pair<typename TextureCache<P>::Image*, BufferImageCopy> TextureCache<P>::DmaBufferImageCopy(
    const Tegra::DMA::ImageCopy& copy_info, const Tegra::DMA::BufferOperand& buffer_operand,
    const Tegra::DMA::ImageOperand& image_operand, ImageId image_id, bool modifies_image) {
    const auto [level, base] = PrepareDmaImage(image_id, image_operand.address, modifies_image);
    auto* image = &slot_images[image_id];
    const u32 buffer_size = static_cast<u32>(buffer_operand.pitch * buffer_operand.height);
    const u32 bpp = VideoCore::Surface::BytesPerBlock(image->info.format);
    const auto convert = [old_bpp = image_operand.bytes_per_pixel, bpp](u32 value) {
        return (old_bpp * value) / bpp;
    };
    const u32 base_x = convert(image_operand.params.origin.x.Value());
    const u32 base_y = image_operand.params.origin.y.Value();
    const u32 length_x = convert(copy_info.length_x);
    const u32 length_y = copy_info.length_y;

    const BufferImageCopy copy{
        .buffer_offset = 0,
        .buffer_size = buffer_size,
        .buffer_row_length = convert(buffer_operand.pitch),
        .buffer_image_height = buffer_operand.height,
        .image_subresource =
            {
                .base_level = static_cast<s32>(level),
                .base_layer = static_cast<s32>(base),
                .num_layers = 1,
            },
        .image_offset =
            {
                .x = static_cast<s32>(base_x),
                .y = static_cast<s32>(base_y),
                .z = 0,
            },
        .image_extent =
            {
                .width = length_x,
                .height = length_y,
                .depth = 1,
            },
    };
    return {image, copy};
}

template <class P>
void TextureCache<P>::DownloadImageIntoBuffer(typename TextureCache<P>::Image* image,
                                              typename TextureCache<P>::BufferType buffer,
                                              size_t buffer_offset,
                                              std::span<const VideoCommon::BufferImageCopy> copies,
                                              GPUVAddr address, size_t size) {
    if constexpr (IMPLEMENTS_ASYNC_DOWNLOADS) {
        const BufferDownload new_buffer_download{address, size};
        auto slot = slot_buffer_downloads.insert(new_buffer_download);
        const PendingDownload new_download{false, uncommitted_async_buffers.size(), slot};
        uncommitted_downloads.emplace_back(new_download);
        auto download_map = runtime.DownloadStagingBuffer(size, true);
        uncommitted_async_buffers.emplace_back(download_map);
        std::array buffers{
            buffer,
            download_map.buffer,
        };
        std::array<size_t, 2> buffer_offsets{
            buffer_offset,
            download_map.offset,
        };
        image->DownloadMemory(buffers, buffer_offsets, copies);
    } else {
        image->DownloadMemory(buffer, buffer_offset, copies);
    }
}

template <class P>
void TextureCache<P>::RefreshContents(Image& image, ImageId image_id) {
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        // Only upload modified images
        return;
    }
    if (image.guest_size_bytes >= 0x80000 && Tegra::Nx2HonorsGobHint() && Core::Nx2Vp9Playing()) {
        // Which order a movie's frames are read in, to set beside the copies' (gob_order.h).
        static u32 logged{};
        if (logged++ < 16) {
            LOG_INFO(HW_GPU, "nx2 movie upload at {:#x}: {}x{} format {} in the Switch {} block order",
                     image.gpu_addr, image.info.size.width, image.info.size.height,
                     static_cast<u32>(image.info.format), image.info.maxwell_gobs ? 1 : 2);
        }
    }
    Common::Nx2SlowFrame::Timer slow_timer{Common::Nx2SlowFrame::Counter::UploadNs};
    image.first_gpu_write_frame = 0;
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::TextureUpload};

    if (!image.partial_dirty_pages.empty() || !image.partial_remapped.empty()) {
        // Only some pages changed and the rest of the image is still tracked.
        const bool uploaded = RefreshPartialContents(image);
        RestorePartialPages(image);
        if (uploaded) {
            image.flags &= ~ImageFlagBits::CpuModified;
            return;
        }
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, image_id); // the layout is not handled: upload it whole below
        }
    }

    image.flags &= ~ImageFlagBits::CpuModified;

    // Images uploaded by layer stay tracked while some of their layers are dirty.
    if (False(image.flags & ImageFlagBits::Tracked)) {
        TrackImage(image, image_id);
    }

    if (True(image.flags & ImageFlagBits::SparseLayers)) {
        RefreshSparseLayers(image);
        return;
    }
    if (!image.dirty_layers.empty() && UploadWrittenLayers(image)) {
        runtime.InsertUploadMemoryBarrier();
        return;
    }
    image.dirty_layers.clear();

    if (True(image.flags & ImageFlagBits::Unbacked)) {
        // Nothing to upload into (and staging it could take tens of GB).
        runtime.TransitionImageLayout(image);
        return;
    }

    if (image.info.num_samples > 1 && !runtime.CanUploadMSAA()) {
        LOG_WARNING(HW_GPU, "MSAA image uploads are not implemented");
        runtime.TransitionImageLayout(image);
        return;
    }
    if (True(image.flags & ImageFlagBits::AsynchronousDecode)) {
        QueueAsyncDecode(image, image_id);
        return;
    }

    const bool gpu_unswizzle_enabled = Settings::values.gpu_unswizzle_enabled.GetValue();

    if (gpu_unswizzle_enabled &&
        IsPixelFormatBCn(image.info.format) &&
        image.info.type == ImageType::e3D &&
        image.info.resources.levels == 1 &&
        image.info.resources.layers == 1 &&
        MapSizeBytes(image) >= gpu_unswizzle_maxsize &&
        False(image.flags & ImageFlagBits::GpuModified)) {

        QueueAsyncUnswizzle(image, image_id);
        return;
    }
    ++images_uploaded;
    uploaded_bytes += image.guest_size_bytes;
    Common::Nx2SlowFrame::Add(Common::Nx2SlowFrame::Counter::UploadBytes, image.guest_size_bytes);
    largest_upload = (std::max<u64>)(largest_upload, image.guest_size_bytes);
    bool skip_zero_check = false;
    if constexpr (requires { runtime.ClearImageZero(image); }) {
        static const bool zero_gpu_clear = [] {
            const char* value = std::getenv("EDEN_NX2_ZERO_GPU_CLEAR");
            return value == nullptr || value[0] == '\0' || value[0] != '0';
        }();
        if (zero_gpu_clear && ZeroUploadMode() == 1 &&
            False(image.flags & (ImageFlagBits::Converted | ImageFlagBits::Sparse |
                                 ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels)) &&
            image.info.num_samples == 1 &&
            (image.info.type == ImageType::e2D || image.info.type == ImageType::e3D) &&
            VideoCore::Surface::DefaultBlockWidth(image.info.format) == 1 &&
            VideoCore::Surface::DefaultBlockHeight(image.info.format) == 1) {
            const s64 scan_start =
                Common::Nx2SlowFrame::Enabled() ? Common::Nx2SlowFrame::NowNs() : 0;
            const bool zero = gpu_memory->IsZeroUnsafe(image.gpu_addr, image.guest_size_bytes);
            Common::Nx2SlowFrame::AddSince(Common::Nx2SlowFrame::Counter::UploadZeroScanNs,
                                           scan_start);
            if (zero && runtime.ClearImageZero(image)) {
                Common::Nx2SlowFrame::Add(Common::Nx2SlowFrame::Counter::ZeroUploadBytes,
                                           image.guest_size_bytes);
                runtime.InsertUploadMemoryBarrier();
                return;
            }
            skip_zero_check = !zero;
        }
    }
    if (!UploadInChunks(image)) {
        const s64 staging_start =
            Common::Nx2SlowFrame::Enabled() ? Common::Nx2SlowFrame::NowNs() : 0;
        auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
        Common::Nx2SlowFrame::AddSince(Common::Nx2SlowFrame::Counter::UploadStagingNs,
                                       staging_start);
        UploadImageContents(image, staging, skip_zero_check);
        runtime.InsertUploadMemoryBarrier();
    }
    constexpr u64 ColdHintMinBytes = u64{64} << 10;
    if (image.guest_size_bytes >= ColdHintMinBytes &&
        False(image.flags & ImageFlagBits::GpuModified)) {
        if (True(image.flags & ImageFlagBits::Sparse)) {
            ForEachSparseSegment(image, [&](GPUVAddr, DAddr address, size_t size) {
                uploaded_ranges.emplace_back(address, size);
            });
        } else {
            uploaded_ranges.emplace_back(image.cpu_addr, image.guest_size_bytes);
        }
    }
}

template <class P>
bool TextureCache<P>::UploadsByLayer(const ImageBase& image) const noexcept {
    // Title 1's terrain arrays (8192x8192x68 ASTC, 1.45 GB each) get a few layers streamed in at a
    // time; re-decoding all of them for each took a 2 GiB staging buffer and stalled the GPU.
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
        if (True(image.flags & ImageFlagBits::SparseLayers)) {
            return true;
        }
        return True(image.flags & ImageFlagBits::AcceleratedUpload) &&
               image.info.type == ImageType::e2D && image.info.resources.layers > 1 &&
               image.guest_size_bytes >= LayerUploadMinSize &&
               False(image.flags & (ImageFlagBits::Unbacked | ImageFlagBits::Sparse |
                                    ImageFlagBits::Remapped));
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::MarkLayersWritten(Image& image, DAddr cpu_addr, size_t size) {
    if (True(image.flags & ImageFlagBits::CpuModified) && image.dirty_layers.empty()) {
        return; // all of it is dirty already
    }
    const u32 layers = static_cast<u32>(image.info.resources.layers);
    if (False(image.flags & ImageFlagBits::CpuModified)) {
        image.flags |= ImageFlagBits::CpuModified;
        image.dirty_layers.assign(Common::DivCeil(layers, 64U), 0);
    }
    const DAddr begin = (std::max<DAddr>)(cpu_addr, image.cpu_addr) - image.cpu_addr;
    const DAddr end = (std::min<DAddr>)(cpu_addr + size, image.cpu_addr + image.guest_size_bytes) -
                      image.cpu_addr;
    const u32 stride = image.info.layer_stride;
    if (end <= begin || stride == 0) {
        return;
    }
    const u32 last = (std::min)(static_cast<u32>((end - 1) / stride), layers - 1);
    for (u32 layer = static_cast<u32>(begin / stride); layer <= last; ++layer) {
        image.dirty_layers[layer / 64] |= u64{1} << (layer % 64);
    }
}

template <class P>
bool TextureCache<P>::UploadWrittenLayers(Image& image) {
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
        const u32 num_layers = static_cast<u32>(image.info.resources.layers);
        std::vector<u32> layers;
        for (u32 layer = 0; layer < num_layers; ++layer) {
            if ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) {
                layers.push_back(layer);
            }
        }
        image.dirty_layers.clear();
        if (layers.empty() || layers.size() == num_layers) {
            return false;
        }
        UploadLayers(image, layers);
        return true;
    } else {
        return false;
    }
}

template <class P>
void TextureCache<P>::RefreshSparseLayers(Image& image) {
    if constexpr (requires { &Image::BindLayers; }) {
        // The layers written since the last upload, or, for a new image, every layer any of whose
        // blocks has been written.
        const u32 num_layers = static_cast<u32>(image.info.resources.layers);
        const u64 stride = image.info.layer_stride;
        std::vector<u32> layers;
        for (u32 layer = 0; layer < num_layers; ++layer) {
            const bool written =
                image.dirty_layers.empty()
                    ? !Tegra::Nx2SparseUnwritten(image.gpu_addr + layer * stride, stride)
                    : ((image.dirty_layers[layer / 64] >> (layer % 64)) & 1) != 0;
            if (written) {
                layers.push_back(layer);
            }
        }
        image.dirty_layers.clear();
        const std::vector<u32> bound = layers.empty() ? std::vector<u32>{} : image.BindLayers(layers);
        if (bound.empty()) {
            runtime.TransitionImageLayout(image);
            return;
        }
        UploadLayers(image, bound);
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
void TextureCache<P>::UploadLayers(Image& image, std::span<const u32> layers) {
    if constexpr (requires { &Runtime::AccelerateImageUploadLayers; }) {
        if (False(image.flags & ImageFlagBits::AcceleratedUpload)) {
            // Plain formats: each layer unswizzled on its own into its layer of the image.
            ImageInfo layer_info = image.info;
            layer_info.resources.layers = 1;
            const size_t layer_size = CalculateUnswizzledSizeBytes(layer_info);
            auto staging = runtime.UploadStagingBuffer(layer_size * layers.size());
            std::vector<BufferImageCopy> copies;
            for (size_t i = 0; i < layers.size(); ++i) {
                const GPUVAddr layer_addr = image.gpu_addr + u64{layers[i]} * image.info.layer_stride;
                Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead>
                    swizzle_data(*gpu_memory, layer_addr, image.info.layer_stride,
                                 &swizzle_data_buffer);
                auto layer_copies =
                    UnswizzleImage(*gpu_memory, layer_addr, layer_info, swizzle_data,
                                   staging.mapped_span.subspan(i * layer_size, layer_size));
                for (BufferImageCopy copy : layer_copies) {
                    copy.buffer_offset += i * layer_size;
                    copy.image_subresource.base_layer = static_cast<s32>(layers[i]);
                    copies.push_back(copy);
                }
            }
            image.UploadMemory(staging, copies);
            ++images_uploaded;
            uploaded_bytes += u64{image.info.layer_stride} * layers.size();
            Common::Nx2SlowFrame::Add(Common::Nx2SlowFrame::Counter::UploadBytes,
                                      u64{image.info.layer_stride} * layers.size());
            ++layer_uploads;
            return;
        }
        // Each layer's mip chain from the first level the host keeps on (as UploadImageContents).
        auto uploads = FullUploadSwizzles(image.info);
        const size_t level_offset = uploads[image.host_level_offset].buffer_offset;
        const size_t tail = image.info.layer_stride - level_offset;
        auto staging = runtime.UploadStagingBuffer(tail * layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            gpu_memory->ReadBlock(image.gpu_addr + u64{layers[i]} * image.info.layer_stride +
                                      level_offset,
                                  staging.mapped_span.data() + i * tail, tail,
                                  VideoCommon::CacheType::NoTextureCache);
        }
        uploads.erase(uploads.begin(), uploads.begin() + image.host_level_offset);
        for (auto& upload : uploads) {
            upload.buffer_offset -= level_offset;
        }
        runtime.AccelerateImageUploadLayers(image, staging, uploads, layers);
        ++images_uploaded;
        uploaded_bytes += tail * layers.size();
        Common::Nx2SlowFrame::Add(Common::Nx2SlowFrame::Counter::UploadBytes, tail * layers.size());
        ++layer_uploads;
    }
}

template <class P>
template <typename StagingBuffer>
void TextureCache<P>::UploadImageContents(Image& image, StagingBuffer& staging,
                                          bool skip_zero_check) {
    const std::span<u8> mapped_span = staging.mapped_span;
    const GPUVAddr gpu_addr = image.gpu_addr;

    namespace Slow = Common::Nx2SlowFrame;
    s64 slow_start = Slow::Enabled() ? Slow::NowNs() : 0;
    const auto slow_phase = [&slow_start](Slow::Counter counter) {
        if (slow_start != 0) {
            const s64 now = Slow::NowNs();
            Slow::Add(counter, static_cast<u64>(now - slow_start));
            slow_start = now;
        }
    };
    if (True(image.flags & ImageFlagBits::AcceleratedUpload) && image.host_level_offset != 0) {
        // Only levels >= host_level_offset exist on the host: read each layer's tail of the mip
        // chain into a compact buffer (layer stride = that tail's size) and decode those levels.
        auto uploads = FullUploadSwizzles(image.info);
        const size_t level_offset = uploads[image.host_level_offset].buffer_offset;
        const size_t tail = image.info.layer_stride - level_offset;
        for (s32 layer = 0; layer < image.info.resources.layers; ++layer) {
            gpu_memory->ReadBlock(gpu_addr + layer * image.info.layer_stride + level_offset,
                                  mapped_span.data() + layer * tail, tail,
                                  VideoCommon::CacheType::NoTextureCache);
        }
        slow_phase(Slow::Counter::UploadReadNs);
        uploads.erase(uploads.begin(), uploads.begin() + image.host_level_offset);
        for (auto& upload : uploads) {
            upload.buffer_offset -= level_offset;
        }
        runtime.AccelerateImageUpload(image, staging, uploads, 0, 0);
        slow_phase(Slow::Counter::UploadRecordNs);
        return;
    }
    if (True(image.flags & ImageFlagBits::AcceleratedUpload)) {
        gpu_memory->ReadBlock(gpu_addr, mapped_span.data(), mapped_span.size_bytes(),
                              VideoCommon::CacheType::NoTextureCache);
        const s64 read_start = slow_start;
        slow_phase(Slow::Counter::UploadReadNs);
        if (read_start != 0 && mapped_span.size_bytes() >= 1_MiB) {
            Slow::Add(Slow::Counter::LargeReadBytes, mapped_span.size_bytes());
            Slow::Add(Slow::Counter::LargeReadNs, static_cast<u64>(slow_start - read_start));
        }
        const auto uploads = FullUploadSwizzles(image.info);
        runtime.AccelerateImageUpload(image, staging, uploads, 0, 0);
        slow_phase(Slow::Counter::UploadRecordNs);
        return;
    }

    if (!skip_zero_check && False(image.flags & ImageFlagBits::Converted) && ZeroUploadEnabled()) {
        const bool zero = gpu_memory->IsZeroUnsafe(gpu_addr, image.guest_size_bytes);
        slow_phase(Slow::Counter::UploadZeroScanNs);
        if (zero) {
            // Zeros unswizzle to zeros (most new render targets): only the layout is needed.
            const auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, {}, {});
            if (ZeroUploadMode() == 2) [[unlikely]] {
                CheckZeroUpload(image, mapped_span, copies);
            }
            if (!copies.empty()) {
                std::memset(mapped_span.data(), 0,
                            copies.back().buffer_offset + copies.back().buffer_size);
            }
            slow_phase(Slow::Counter::UploadFillNs);
            Slow::Add(Slow::Counter::ZeroUploadBytes, image.guest_size_bytes);
            image.UploadMemory(staging, copies);
            slow_phase(Slow::Counter::UploadRecordNs);
            return;
        }
    }
    Common::Nx2SlowFrame::AddCpuUnswizzle(static_cast<u32>(image.info.format),
                                          image.guest_size_bytes);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(
        *gpu_memory, gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    slow_phase(Slow::Counter::UploadReadNs);
    if (True(image.flags & ImageFlagBits::Converted)) {
        unswizzle_data_buffer.resize_destructive(image.unswizzled_size_bytes);
        auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data, unswizzle_data_buffer);
        ConvertImage(unswizzle_data_buffer, image.info, mapped_span, copies);
        slow_phase(Slow::Counter::UploadUnswizzleNs);
        image.UploadMemory(staging, copies);
    } else {
        const auto copies = UnswizzleImage(*gpu_memory, gpu_addr, image.info, swizzle_data, mapped_span);
        slow_phase(Slow::Counter::UploadUnswizzleNs);
        image.UploadMemory(staging, copies);
    }
    slow_phase(Slow::Counter::UploadRecordNs);
}

template <class P>
ImageViewId TextureCache<P>::CreateImageView(const TICEntry& raw_config) {
    const bool native = gpu_memory->UsesNativeTiling();
    if (native && raw_config.BaseLayer() && std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS")) {
        static u32 texture_view_traces{};
        if (texture_view_traces++ < 8) {
            LOG_WARNING(HW_GPU, "Native texture view header: address={:#x}, dimensions={}x{}x{}, type={}, legacy_layer={}, raw={:016x}/{:016x}/{:016x}/{:016x}",
                        raw_config.Address(), raw_config.Width(), raw_config.Height(), raw_config.Depth(),
                        static_cast<u32>(raw_config.texture_type.Value()), raw_config.BaseLayer(),
                        raw_config.raw[0], raw_config.raw[1], raw_config.raw[2], raw_config.raw[3]);
        }
    }
    const TICEntry config = TextureViewHeader(raw_config, native);
    const ImageInfo info(config);
    if (info.type == ImageType::Buffer) {
        const ImageViewInfo view_info(config, 0);
        return slot_image_views.insert(runtime, info, view_info, config.Address());
    }
    const u32 layer_offset = config.BaseLayer() * info.layer_stride;
    const GPUVAddr image_gpu_addr = config.Address() - layer_offset;
    const ImageId image_id = FindOrInsertImage(info, image_gpu_addr);
    if (!image_id) {
        return NULL_IMAGE_VIEW_ID;
    }
    ImageBase& image = slot_images[image_id];
    const std::optional<SubresourceBase> found_base = image.TryFindBase(config.Address());
    if (!found_base) {
        LOG_WARNING(HW_GPU, "No subresource of image {:#x} at {:#x}, dropping the view",
                    image.gpu_addr, config.Address());
        return NULL_IMAGE_VIEW_ID;
    }
    const SubresourceBase base = *found_base;
    ASSERT(base.level == 0);
    const ImageViewInfo view_info(config, base.layer);
    const ImageViewId image_view_id = FindOrEmplaceImageView(image_id, view_info);
    ImageViewBase& image_view = slot_image_views[image_view_id];
    image_view.flags |= ImageViewFlagBits::Strong;
    image.flags |= ImageFlagBits::Strong;
    return image_view_id;
}

/// Whether an image without the Switch 1 GOB order hint decodes the guest's data wrongly for a
/// header that has it. What the GPU drew is already decoded, and stays usable. Not the reverse: an
/// unhinted render target inside a hinted texture must not take the texture over.
inline bool MissesMaxwellGobs(const ImageInfo& info, const ImageBase& existing) {
    return info.maxwell_gobs && !existing.info.maxwell_gobs && !existing.IsSafeGpuCopy() &&
           existing.partial_dirty_pages.empty() && existing.partial_remapped.empty();
}

template <class P>
ImageId TextureCache<P>::FindOrInsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                           RelaxedOptions options) {
    if (const ImageId image_id = FindImage(info, gpu_addr, options); image_id) {
        return image_id;
    }
    return InsertImage(info, gpu_addr, options);
}

template <class P>
ImageId TextureCache<P>::FindImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                   RelaxedOptions options) {
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
    if (!cpu_addr) {
        return ImageId{};
    }
    const bool broken_views =
        runtime.HasBrokenTextureViewFormats() || True(options & RelaxedOptions::ForceBrokenViews);
    const bool native_bgr = runtime.HasNativeBgr();
    const bool flexible_formats = True(options & RelaxedOptions::Format);
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (existing_image.gpu_addr == gpu_addr && MissesMaxwellGobs(info, existing_image)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = False(options & RelaxedOptions::Size) &&
                                     True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, broken_views, native_bgr)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return !flexible_formats && existing.format == info.format;
            }
        } else if (IsSubresource(info, existing_image, gpu_addr, options, broken_views,
                                 native_bgr)) {
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return !flexible_formats && existing_image.info.format == info.format;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
bool TextureCache<P>::ImageCanRescale(ImageBase& image) {
    if (!image.info.rescaleable) {
        return false;
    }
    if (Settings::values.resolution_info.downscale && !image.info.downscaleable) {
        return false;
    }
    if (True(image.flags & (ImageFlagBits::Rescaled | ImageFlagBits::CheckingRescalable))) {
        return true;
    }
    if (True(image.flags & ImageFlagBits::IsRescalable)) {
        return true;
    }
    image.flags |= ImageFlagBits::CheckingRescalable;
    for (const auto& alias : image.aliased_images) {
        Image& other_image = slot_images[alias.id];
        if (!ImageCanRescale(other_image)) {
            image.flags &= ~ImageFlagBits::CheckingRescalable;
            return false;
        }
    }
    image.flags &= ~ImageFlagBits::CheckingRescalable;
    image.flags |= ImageFlagBits::IsRescalable;
    return true;
}

template <class P>
void TextureCache<P>::InvalidateScale(Image& image) {
    if (image.scale_tick <= frame_tick) {
        image.scale_tick = frame_tick + 1;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    RemoveImageViewReferences(image_view_ids);
    RemoveFramebuffers(image_view_ids);
    for (const ImageViewId image_view_id : image_view_ids) {
        sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        slot_image_views.erase(image_view_id);
    }
    ++image_view_epoch;
    image.image_view_ids.clear();
    image.image_view_infos.clear();
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];

#ifndef NDEBUG
        if constexpr (ENABLE_VALIDATION) {
            std::ranges::fill(channel_info.graphics_image_table.bound_ids, CORRUPT_ID);
            std::ranges::fill(channel_info.compute_image_table.bound_ids, CORRUPT_ID);
        }
#endif
        channel_info.graphics_image_table.Invalidate();
        channel_info.compute_image_table.Invalidate();
    }
    has_deleted_images = true;
}

template <class P>
u64 TextureCache<P>::GetScaledImageSizeBytes(const ImageBase& image) {
    const u64 scale_up = static_cast<u64>(Settings::values.resolution_info.up_scale *
                                          Settings::values.resolution_info.up_scale);
    const u64 down_shift = static_cast<u64>(Settings::values.resolution_info.down_shift +
                                            Settings::values.resolution_info.down_shift);
    const u64 image_size_bytes =
        static_cast<u64>((std::max)(image.guest_size_bytes, image.unswizzled_size_bytes));
    const u64 tentative_size = (image_size_bytes * scale_up) >> down_shift;
    const u64 fitted_size = Common::AlignUp(tentative_size, 1024);
    return fitted_size;
}

template <class P>
void TextureCache<P>::QueueAsyncDecode(Image& image, ImageId image_id) {
    UNIMPLEMENTED_IF(False(image.flags & ImageFlagBits::Converted));
    LOG_DEBUG(HW_GPU, "Queuing async texture decode {:#x}", image.gpu_addr);

    image.flags |= ImageFlagBits::IsDecoding;
    ++async_decodes_queued;
    auto decode = std::make_unique<AsyncDecodeContext>();
    auto* decode_ptr = decode.get();
    decode->image_id = image_id;
    async_decodes.push_back(std::move(decode));

    std::vector<u8> local_unswizzle_data_buffer(image.unswizzled_size_bytes, 0);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(*gpu_memory, image.gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    auto copies = UnswizzleImage(*gpu_memory, image.gpu_addr, image.info, swizzle_data, local_unswizzle_data_buffer);
    const size_t out_size = MapSizeBytes(image);
    if (False(image.flags & ImageFlagBits::ZeroFilled)) {
        // Until the decode lands (a second or more while title 1 streams ~40 textures a second)
        // a new image showed whatever its memory last held, often other textures. Zero blocks
        // read as opaque black (BC1) or transparent (BC3) instead.
        image.flags |= ImageFlagBits::ZeroFilled;
        auto zero_copies = copies;
        ConvertedLayout(image.info, zero_copies);
        auto staging = runtime.UploadStagingBuffer(out_size);
        std::memset(staging.mapped_span.data(), 0, out_size);
        image.UploadMemory(staging, zero_copies);
        runtime.InsertUploadMemoryBarrier();
    }

    auto func = [out_size, copies, info = image.info,
                 input = std::move(local_unswizzle_data_buffer),
                 async_decode = decode_ptr]() mutable {
        async_decode->decoded_data.resize_destructive(out_size);
        std::span copies_span{copies.data(), copies.size()};
        ConvertImage(input, info, async_decode->decoded_data, copies_span);

        // TODO: Do we need this lock?
        std::unique_lock lock{async_decode->mutex};
        async_decode->copies = std::move(copies);
        async_decode->complete = true;
    };
    texture_decode_worker.QueueWork(std::move(func));
}

template <class P>
void TextureCache<P>::QueueAsyncUnswizzle(Image& image, ImageId image_id) {
    if (True(image.flags & ImageFlagBits::IsDecoding)) {
        return;
    }

    image.flags |= ImageFlagBits::IsDecoding;

    unswizzle_queue.push_back({
        .image_id = image_id,
        .info = image.info
    });
}

template <class P>
void TextureCache<P>::TickAsyncDecode() {
    bool has_uploads{};
    auto i = async_decodes.begin();
    while (i != async_decodes.end()) {
        auto* async_decode = i->get();
        {
            // Release the lock before the context is erased below: unlocking it afterwards wrote
            // into freed memory (heap corruption, crashes minutes into title 1).
            std::unique_lock lock{async_decode->mutex};
            if (!async_decode->complete) {
                ++i;
                continue;
            }
        }
        if (async_decode->cancelled) {
            i = async_decodes.erase(i);
            continue;
        }
        Image& image = slot_images[async_decode->image_id];
        if (async_decode->decoded_data.size() > MapSizeBytes(image)) {
            LOG_ERROR(HW_GPU, "Async decode of {} bytes for a {}-byte image at {:#x}, dropped",
                      async_decode->decoded_data.size(), MapSizeBytes(image), image.gpu_addr);
            i = async_decodes.erase(i);
            continue;
        }
        auto staging = runtime.UploadStagingBuffer(MapSizeBytes(image));
        std::memcpy(staging.mapped_span.data(), async_decode->decoded_data.data(),
                    async_decode->decoded_data.size());
        image.UploadMemory(staging, async_decode->copies);
        image.flags &= ~ImageFlagBits::IsDecoding;
        has_uploads = true;
        i = async_decodes.erase(i);
    }
    if (has_uploads) {
        runtime.InsertUploadMemoryBarrier();
    }
}

template <class P>
void TextureCache<P>::TickAsyncUnswizzle() {
    if (unswizzle_queue.empty()) {
        return;
    }

    if(current_unswizzle_frame > 0) {
        current_unswizzle_frame--;
        return;
    }

    PendingUnswizzle& task = unswizzle_queue.front();
    Image& image = slot_images[task.image_id];

    if (!task.initialized) {
        task.total_size = MapSizeBytes(image);
        task.staging_buffer = runtime.UploadStagingBuffer(task.total_size, true);

        const auto& info = image.info;
        const u32 bytes_per_block = BytesPerBlock(info.format);
        const u32 width_blocks = Common::DivCeil(info.size.width, 4u);
        const u32 height_blocks = Common::DivCeil(info.size.height, 4u);

        const u32 stride = width_blocks * bytes_per_block;
        const u32 aligned_height = height_blocks;
        task.bytes_per_slice = static_cast<size_t>(stride) * aligned_height;
        task.last_submitted_offset = 0;
        task.initialized = true;
    }

    // Read data
    if (task.current_offset < task.total_size) {
        const size_t remaining = task.total_size - task.current_offset;

        size_t copy_amount = (std::min)(swizzle_chunk_size, remaining);

        if (remaining > swizzle_chunk_size) {
            copy_amount = (copy_amount / task.bytes_per_slice) * task.bytes_per_slice;
            if (copy_amount == 0) copy_amount = task.bytes_per_slice;
        }

        gpu_memory->ReadBlock(image.gpu_addr + task.current_offset,
                              task.staging_buffer.mapped_span.data() + task.current_offset,
                              copy_amount);
        task.current_offset += copy_amount;
    }

    const bool is_final_batch = task.current_offset >= task.total_size;
    const size_t bytes_ready = task.current_offset - task.last_submitted_offset;
    const u32 complete_slices = static_cast<u32>(bytes_ready / task.bytes_per_slice);

    if (complete_slices >= swizzle_slices_per_batch || (is_final_batch && complete_slices > 0)) {
        const u32 z_start = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
        const u32 slices_to_process = (std::min)(complete_slices, swizzle_slices_per_batch);
        const u32 z_count = (std::min)(slices_to_process, image.info.size.depth - z_start);

        if (z_count > 0) {
            const auto uploads = FullUploadSwizzles(task.info);
            runtime.AccelerateImageUpload(image, task.staging_buffer, uploads, z_start, z_count);
            task.last_submitted_offset += (static_cast<size_t>(z_count) * task.bytes_per_slice);
        }
    }

    // Check if complete
    const u32 slices_submitted = static_cast<u32>(task.last_submitted_offset / task.bytes_per_slice);
    const bool all_slices_submitted = slices_submitted >= image.info.size.depth;

    if (is_final_batch && all_slices_submitted) {
        runtime.FreeDeferredStagingBuffer(task.staging_buffer);
        image.flags &= ~ImageFlagBits::IsDecoding;
        unswizzle_queue.pop_front();

        // Wait 4 frames to process the next entry
        current_unswizzle_frame = 4u;
    }
}

template <class P>
bool TextureCache<P>::ScaleUp(Image& image) {
    const bool has_copy = image.HasScaled();
    const bool was_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    const bool rescaled = image.ScaleUp();
    if (True(image.flags & ImageFlagBits::Rescaled) != was_rescaled) {
        ++image_view_epoch;
    }
    if (!has_copy && image.HasScaled()) {
        total_used_memory += GetScaledImageSizeBytes(image);
    }
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
bool TextureCache<P>::ScaleDown(Image& image) {
    const bool was_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    const bool rescaled = image.ScaleDown();
    if (True(image.flags & ImageFlagBits::Rescaled) != was_rescaled) {
        ++image_view_epoch;
    }
    if (!rescaled) {
        return false;
    }
    InvalidateScale(image);
    return true;
}

template <class P>
std::optional<DAddr> TextureCache<P>::ImageCpuAddress(GPUVAddr gpu_addr, size_t size) const {
    if (const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr)) {
        return cpu_addr;
    }
    if (const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr, size)) {
        return cpu_addr;
    }
    // No CPU backing (title 1 renders a bloom chain at GPU 0xf0000-0x15b600): a stand-in address
    // fixed by the GPU address, at or above ~(1 << 40) so TrackImage skips it. A fresh address per
    // lookup made every use create another image (thousands a minute, never found again).
    constexpr GPUVAddr StandInRange = 1ULL << 40;
    if (gpu_addr >= StandInRange || size > StandInRange - gpu_addr - 1) {
        return std::nullopt;
    }
    return ~(1ULL << 40ULL) + gpu_addr;
}

template <class P>
ImageId TextureCache<P>::InsertImage(const ImageInfo& info, GPUVAddr gpu_addr,
                                     RelaxedOptions options) {
    std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
    if (!cpu_addr) {
        const DAddr fake_addr = ~(1ULL << 40ULL) + virtual_invalid_space;
        virtual_invalid_space += Common::AlignUp(CalculateGuestSizeInBytes(info), 32);
        cpu_addr = std::optional<DAddr>(fake_addr);
    }
    ASSERT_MSG(cpu_addr, "Tried to insert an image to an invalid gpu_addr={:#x}", gpu_addr);
    ImageInfo storage_info = info;
    storage_info.native_tiling = UsesNativeGobs(*gpu_memory, info);
    if (info.maxwell_gobs) {
        static u32 logged{};
        const size_t guest_size = CalculateGuestSizeInBytes(info);
        if (logged < 16 && Tegra::Engines::Nx2GobWrites::Contains(gpu_addr, guest_size)) {
            ++logged;
            LOG_WARNING(HW_GPU,
                        "nx2 texture at {:#x} ({}x{} format {}) is read in the Switch 1 block "
                        "order but was copied in the Switch 2 one",
                        gpu_addr, info.size.width, info.size.height,
                        static_cast<u32>(info.format));
        }
    }
    if (gpu_memory->UsesNativeTiling() && info.type == ImageType::e3D) {
        // Switch 2 3D images (lighting/fog volumes) are rare: log each one's shape.
        LOG_DEBUG(HW_GPU, "3D image at {:#x}: {}x{}x{} levels {} format {} block {}x{}x{}",
                 gpu_addr, info.size.width, info.size.height, info.size.depth, info.resources.levels,
                 static_cast<u32>(info.format), info.block.width, info.block.height, info.block.depth);
    }
    const ImageId image_id = JoinImages(storage_info, gpu_addr, *cpu_addr);
    const Image& image = slot_images[image_id];
    // Using "image.gpu_addr" instead of "gpu_addr" is important because it might be different
    const auto [it, is_new] = image_allocs_table.try_emplace(image.gpu_addr);
    if (is_new) {
        it->second = slot_image_allocs.insert();
    }
    slot_image_allocs[it->second].images.push_back(image_id);
    return image_id;
}

template <class P>
ImageId TextureCache<P>::JoinImages(const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr) {
    ImageInfo new_info = info;
    const size_t size_bytes = CalculateGuestSizeInBytes(new_info);
    const bool broken_views = runtime.HasBrokenTextureViewFormats();
    const bool native_bgr = runtime.HasNativeBgr();
    join_overlap_ids.clear();
    join_overlaps_found.clear();
    join_left_aliased_ids.clear();
    join_right_aliased_ids.clear();
    join_ignore_textures.clear();
    join_bad_overlap_ids.clear();
    join_copies_to_do.clear();
    join_alias_indices.clear();
    const bool this_is_linear = info.type == ImageType::Linear;
    const auto region_check = [&](ImageId overlap_id, ImageBase& overlap) {
        if (True(overlap.flags & ImageFlagBits::Remapped)) {
            join_ignore_textures.insert(overlap_id);
            return;
        }
        const bool overlap_is_linear = overlap.info.type == ImageType::Linear;
        if (this_is_linear != overlap_is_linear) {
            return;
        }
        if (this_is_linear && overlap_is_linear) {
            if (info.pitch == overlap.info.pitch && gpu_addr == overlap.gpu_addr) {
                // Alias linear images with the same pitch
                join_left_aliased_ids.push_back(overlap_id);
            }
            return;
        }
        join_overlaps_found.insert(overlap_id);
        constexpr bool strict_size = true;
        const std::optional<OverlapResult> solution = ResolveOverlap(
            new_info, gpu_addr, cpu_addr, overlap, strict_size, broken_views, native_bgr);
        if (solution) {
            gpu_addr = solution->gpu_addr;
            cpu_addr = solution->cpu_addr;
            new_info.resources = solution->resources;
            join_overlap_ids.push_back(overlap_id);
            join_copies_to_do.emplace_back(JoinCopy{false, overlap_id});
            return;
        }
        constexpr auto options = RelaxedOptions::Size | RelaxedOptions::Format;
        const ImageBase new_image_base(new_info, gpu_addr, cpu_addr);
        if (IsSubresource(new_info, overlap, gpu_addr, options, broken_views, native_bgr)) {
            join_left_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else if (IsSubresource(overlap.info, new_image_base, overlap.gpu_addr, options,
                                 broken_views, native_bgr)) {
            join_right_aliased_ids.push_back(overlap_id);
            overlap.flags |= ImageFlagBits::Alias;
            join_copies_to_do.emplace_back(JoinCopy{true, overlap_id});
        } else {
            join_bad_overlap_ids.push_back(overlap_id);
        }
    };
    ForEachImageInRegion(cpu_addr, size_bytes, region_check);
    const auto region_check_gpu = [&](ImageId overlap_id, ImageBase& overlap) {
        if (!join_overlaps_found.contains(overlap_id)) {
            if (True(overlap.flags & ImageFlagBits::Remapped)) {
                join_ignore_textures.insert(overlap_id);
            }
            if (overlap.gpu_addr == gpu_addr && overlap.guest_size_bytes == size_bytes) {
                join_ignore_textures.insert(overlap_id);
            }
        }
    };
    ForEachSparseImageInRegion(channel_state->gpu_memory.GetID(), gpu_addr, size_bytes,
                               region_check_gpu);
    // A remapped image whose memory moved is not in the device range checked above, but views
    // cached for its descriptors still name it, and draws would go on reading it instead of the
    // new image. Keep GPU-modified images so their contents are not dropped.
    ForEachImageInRegionGPU(channel_state->gpu_memory.GetID(), gpu_addr, size_bytes,
                            [this](ImageId overlap_id, ImageBase& overlap) {
                                if (True(overlap.flags & ImageFlagBits::Remapped) &&
                                    False(overlap.flags & ImageFlagBits::GpuModified)) {
                                    join_ignore_textures.insert(overlap_id);
                                }
                            });

    bool can_rescale = info.rescaleable;
    bool any_rescaled = false;
    for (const auto& copy : join_copies_to_do) {
        if (!can_rescale) {
            break;
        }
        Image& sibling = slot_images[copy.id];
        can_rescale &= ImageCanRescale(sibling);
        any_rescaled |= True(sibling.flags & ImageFlagBits::Rescaled);
    }

    can_rescale &= any_rescaled;

    if (can_rescale) {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleUp(sibling);
        }
    } else {
        for (const auto& copy : join_copies_to_do) {
            Image& sibling = slot_images[copy.id];
            ScaleDown(sibling);
        }
    }

    if constexpr (requires { runtime.UseOpaqueAstcFormat(); }) {
        // Opaque ASTC goes to BC1 rather than BC3 when it is re-compressed (the Vulkan runtime
        // decides). The guest data is already there when an image is first used.
        constexpr size_t MaxScanBytes = 64_MiB;
        if (IsPixelFormatASTC(new_info.format) && runtime.UseOpaqueAstcFormat()) {
            const size_t scan_bytes = CalculateGuestSizeInBytes(new_info);
            if (scan_bytes <= MaxScanBytes) {
                astc_scan_buffer.resize(scan_bytes);
                gpu_memory->ReadBlockUnsafe(gpu_addr, astc_scan_buffer.data(), scan_bytes);
                new_info.astc_opaque = AstcDataLooksOpaque(astc_scan_buffer);
                ++(new_info.astc_opaque ? astc_opaque_images : astc_alpha_images);
            }
        }
    }
    const ImageId new_image_id = [&] {
        Common::Nx2SlowFrame::Timer slow_timer{Common::Nx2SlowFrame::Counter::ImageCreateNs};
        return slot_images.insert(runtime, new_info, gpu_addr, cpu_addr);
    }();
    Image& new_image = slot_images[new_image_id];

    new_image.allocation_tick = frame_tick;
    {
        // Which shapes are being created (periodic log): format, type, levels, layers, size.
        const u64 key = (u64{static_cast<u32>(new_info.format)} << 56) |
                        (u64{static_cast<u32>(new_info.type)} << 52) |
                        (u64{static_cast<u32>(new_info.resources.levels) & 0xF} << 48) |
                        (u64{static_cast<u32>(new_info.resources.layers) & 0xFFF} << 36) |
                        (u64{new_info.size.width & 0x3FFFF} << 18) | (new_info.size.height & 0x3FFFF);
        auto& shape = created_shapes[key];
        ++shape.first;
        shape.second = gpu_addr;
        ++images_created;
        Common::Nx2SlowFrame::Add(Common::Nx2SlowFrame::Counter::ImagesCreated, 1);
    }

    if (!gpu_memory->IsContinuousRange(new_image.gpu_addr, new_image.guest_size_bytes) &&
        new_info.is_sparse) {
        new_image.flags |= ImageFlagBits::Sparse;
    }

    for (const ImageId overlap_id : join_ignore_textures) {
        Image& overlap = slot_images[overlap_id];
        if (True(overlap.flags & ImageFlagBits::GpuModified)) {
            UNIMPLEMENTED();
        }
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, overlap_id);
        }
        UnregisterImage(overlap_id);
        DeleteImage(overlap_id);
    }

    // A new image loads guest memory, which holds none of what bad overlaps (kept, not copied
    // in) drew on the GPU. The Duskbloods reuses render target memory for other images (its UI
    // and detail maps), which then showed garbage: write those overlaps back first (Lichii's
    // join write-back, synchronous here).
    if (JoinWritebackEnabled() && True(new_image.flags & ImageFlagBits::CpuModified)) {
        WriteBackBadOverlaps(new_image_id);
        u32 written_overlaps = 0;
        for (const ImageId overlap_id : join_bad_overlap_ids) {
            const ImageBase& overlap = slot_images[overlap_id];
            if (overlap_id != new_image_id && True(overlap.flags & ImageFlagBits::GpuModified) &&
                IsDownloadable(overlap) && !WrittenBackForJoins(overlap)) {
                ++written_overlaps;
                stale_join_bytes += overlap.guest_size_bytes;
                static u32 reported{};
                if (reported++ < 16) {
                    LOG_INFO(HW_GPU,
                             "Image {:#x} {}x{} format {} made over GPU-written image {:#x} {}x{} "
                             "format {} without its data",
                             gpu_addr, new_info.size.width, new_info.size.height,
                             static_cast<u32>(new_info.format), overlap.gpu_addr,
                             overlap.info.size.width, overlap.info.size.height,
                             static_cast<u32>(overlap.info.format));
                }
            }
        }
        stale_joins += written_overlaps != 0;
    }

    bool skip_initial_upload = false;
    if (nx2_skip_clear_upload && !JoinWritebackEnabled() &&
        new_image.info.type == ImageType::e2D && new_image.info.resources.levels == 1 &&
        new_image.info.resources.layers == 1 &&
        False(new_image.flags & (ImageFlagBits::Converted | ImageFlagBits::Sparse |
                                 ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels))) {
        using RenderEnable = Tegra::Engines::Maxwell3D::Regs::RenderEnable;
        const auto& regs = maxwell3d->regs;
        const auto& scissor = regs.scissor_test[0];
        const auto& clip = regs.surface_clip;
        const bool unconditional =
            regs.render_enable_override == RenderEnable::Override::AlwaysRender ||
            (regs.render_enable_override == RenderEnable::Override::UseRenderEnable &&
             regs.render_enable.mode == RenderEnable::Mode::True);
        const bool clip_covers_all = clip.x.Value() == 0 && clip.y.Value() == 0 &&
                                     clip.width.Value() >= new_image.info.size.width &&
                                     clip.height.Value() >= new_image.info.size.height;
        const bool scissor_covers_all = regs.clear_control.use_scissor == 0 ||
                                        (scissor.min_x == 0 && scissor.min_y == 0 &&
                                         scissor.max_x >= new_image.info.size.width &&
                                         scissor.max_y >= new_image.info.size.height);
        const bool color_only_clear = !regs.clear_surface.Z && !regs.clear_surface.S;
        bool no_smaller_attachment = true;
        if (!color_only_clear) {
            for (u32 i = 0; i < regs.rt_control.count; ++i) {
                const auto& rt = regs.rt[i];
                if (rt.Address() != 0 && rt.format != Tegra::RenderTargetFormat::NONE &&
                    (rt.width < new_image.info.size.width ||
                     rt.height < new_image.info.size.height)) {
                    no_smaller_attachment = false;
                    break;
                }
            }
            if (no_smaller_attachment && regs.zeta_enable && regs.zeta.Address() != 0 &&
                (regs.zeta_size.width < new_image.info.size.width ||
                 regs.zeta_size.height < new_image.info.size.height)) {
                no_smaller_attachment = false;
            }
        }
        const auto format_type = GetFormatType(new_image.info.format);
        const bool has_stencil =
            format_type == SurfaceType::DepthStencil || format_type == SurfaceType::Stencil;
        const bool stencil_ok = !has_stencil || (regs.clear_surface.S &&
                                                 (regs.stencil_front_mask == 0xFF ||
                                                  regs.stencil_front_mask == 0));
        skip_initial_upload =
            unconditional && clip_covers_all && scissor_covers_all && no_smaller_attachment &&
            stencil_ok;
    }
    if (skip_initial_upload) {
        runtime.TransitionImageLayout(new_image);
        ++nx2_clear_uploads_skipped;
        nx2_clear_upload_bytes_skipped += new_image.guest_size_bytes;
    } else {
        // TODO: Only upload what we need
        RefreshContents(new_image, new_image_id);
    }

    if (can_rescale) {
        ScaleUp(new_image);
    } else {
        ScaleDown(new_image);
    }

    std::ranges::sort(join_copies_to_do, [this](const JoinCopy& lhs, const JoinCopy& rhs) {
        const ImageBase& lhs_image = slot_images[lhs.id];
        const ImageBase& rhs_image = slot_images[rhs.id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });

    ImageBase& new_image_base = new_image;
    for (const ImageId aliased_id : join_right_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(new_image_base, aliased, new_image_id, aliased_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_left_aliased_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        size_t alias_index = new_image_base.aliased_images.size();
        if (!AddImageAlias(aliased, new_image_base, aliased_id, new_image_id)) {
            continue;
        }
        join_alias_indices.emplace(aliased_id, alias_index);
        new_image.flags |= ImageFlagBits::Alias;
    }
    for (const ImageId aliased_id : join_bad_overlap_ids) {
        ImageBase& aliased = slot_images[aliased_id];
        aliased.overlapping_images.push_back(new_image_id);
        new_image.overlapping_images.push_back(aliased_id);
        if (aliased.info.resources.levels == 1 && aliased.info.block.depth == 0 &&
            aliased.overlapping_images.size() > 1) {
            TrackBadOverlap(aliased, aliased_id);
        }
        if (new_image.info.resources.levels == 1 && new_image.info.block.depth == 0 &&
            new_image.overlapping_images.size() > 1) {
            TrackBadOverlap(new_image, new_image_id);
        }
    }

    for (const auto& copy_object : join_copies_to_do) {
        Image& overlap = slot_images[copy_object.id];
        if (copy_object.is_alias) {
            if (!overlap.IsSafeGpuCopy()) {
                continue;
            }
            if (overlap.info.num_samples != new_image.info.num_samples) {
                continue;
            }
            const auto alias_pointer = join_alias_indices.find(copy_object.id);
            if (alias_pointer == join_alias_indices.end()) {
                continue;
            }
            const AliasedImage& aliased = new_image.aliased_images[alias_pointer->second];
            CopyImage(new_image_id, aliased.id, aliased.copies);
            new_image.modification_tick = overlap.modification_tick;
            continue;
        }
        // Newer guest data replaced what the GPU drew in an image MissesMaxwellGobs is true for.
        if (True(overlap.flags & ImageFlagBits::GpuModified) &&
            !MissesMaxwellGobs(new_info, overlap)) {
            new_image.flags |= ImageFlagBits::GpuModified;
            MarkImageGpuModifiedPages(new_image);
            ArmImageReadTraps(new_image);
            const auto& resolution = Settings::values.resolution_info;
            const SubresourceBase base = new_image.TryFindBase(overlap.gpu_addr).value();
            const u32 up_scale = can_rescale ? resolution.up_scale : 1;
            const u32 down_shift = can_rescale ? resolution.down_shift : 0;
            auto copies = MakeShrinkImageCopies(new_info, overlap.info, base, up_scale, down_shift);
            if (overlap.info.num_samples != new_image.info.num_samples) {
                runtime.CopyImageMSAA(new_image, overlap, copies);
            } else {
                runtime.CopyImage(new_image, overlap, copies);
            }
            new_image.modification_tick = overlap.modification_tick;
        }
        if (True(overlap.flags & ImageFlagBits::Tracked)) {
            UntrackImage(overlap, copy_object.id);
        }
        UnregisterImage(copy_object.id);
        DeleteImage(copy_object.id);
    }

    // The ticks set above may have moved either way past the aliases': check both sides on their
    // next use (EDEN_NX2_ALIAS_LAZY; AddImageAlias flagged them too).
    if (!new_image.aliased_images.empty()) {
        new_image.alias_check = true;
        for (const AliasedImage& alias : new_image.aliased_images) {
            slot_images[alias.id].alias_check = true;
        }
    }
    RegisterImage(new_image_id);
    return new_image_id;
}

template <class P>
std::optional<typename TextureCache<P>::BlitImages> TextureCache<P>::GetBlitImages(
    const Tegra::Engines::Fermi2D::Surface& dst, const Tegra::Engines::Fermi2D::Surface& src,
    const Tegra::Engines::Fermi2D::Config& copy) {

    constexpr auto FIND_OPTIONS = RelaxedOptions::Samples;
    const GPUVAddr dst_addr = dst.Address();
    const GPUVAddr src_addr = src.Address();
    ImageInfo dst_info(dst);
    ImageInfo src_info(src);
    const bool can_be_depth_blit =
        dst_info.format == src_info.format && copy.filter == Tegra::Engines::Fermi2D::Filter::Point;
    ImageId dst_id;
    ImageId src_id;
    RelaxedOptions try_options = FIND_OPTIONS;
    if (can_be_depth_blit) {
        try_options |= RelaxedOptions::Format;
    }
    do {
        has_deleted_images = false;
        src_id = FindImage(src_info, src_addr, try_options);
        dst_id = FindImage(dst_info, dst_addr, try_options);
        if (!copy.must_accelerate) {
            do {
                if (!src_id && !dst_id) {
                    return std::nullopt;
                }
                if (src_id && True(slot_images[src_id].flags & ImageFlagBits::GpuModified)) {
                    break;
                }
                if (dst_id && True(slot_images[dst_id].flags & ImageFlagBits::GpuModified)) {
                    break;
                }
                return std::nullopt;
            } while (false);
        }
        const ImageBase* const src_image = src_id ? &slot_images[src_id] : nullptr;
        if (src_image && src_image->info.num_samples > 1) {
            RelaxedOptions find_options{FIND_OPTIONS | RelaxedOptions::ForceBrokenViews};
            src_id = FindOrInsertImage(src_info, src_addr, find_options);
            dst_id = FindOrInsertImage(dst_info, dst_addr, find_options);
            if (has_deleted_images) {
                continue;
            }
            break;
        }
        if (can_be_depth_blit) {
            const ImageBase* const dst_image = dst_id ? &slot_images[dst_id] : nullptr;
            DeduceBlitImages(dst_info, src_info, dst_image, src_image);
            if (GetFormatType(dst_info.format) != GetFormatType(src_info.format)) {
                continue;
            }
        }
        if (!src_id) {
            src_id = InsertImage(src_info, src_addr, RelaxedOptions{});
        }
        if (!dst_id) {
            dst_id = InsertImage(dst_info, dst_addr, RelaxedOptions{});
        }
    } while (has_deleted_images);
    const ImageBase& src_image = slot_images[src_id];
    const ImageBase& dst_image = slot_images[dst_id];
    const bool native_bgr = runtime.HasNativeBgr();
    if (GetFormatType(dst_info.format) != GetFormatType(dst_image.info.format) ||
        GetFormatType(src_info.format) != GetFormatType(src_image.info.format) ||
        !VideoCore::Surface::IsViewCompatible(dst_info.format, dst_image.info.format, false,
                                              native_bgr) ||
        !VideoCore::Surface::IsViewCompatible(src_info.format, src_image.info.format, false,
                                              native_bgr)) {
        // Make sure the images match the expected format.
        do {
            has_deleted_images = false;
            src_id = FindOrInsertImage(src_info, src_addr, RelaxedOptions{});
            dst_id = FindOrInsertImage(dst_info, dst_addr, RelaxedOptions{});
        } while (has_deleted_images);
    }
    return {BlitImages{
        .dst_id = dst_id,
        .src_id = src_id,
        .dst_format = dst_info.format,
        .src_format = src_info.format,
    }};
}

template <class P>
ImageId TextureCache<P>::FindDMAImage(const ImageInfo& info, GPUVAddr gpu_addr) {
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, CalculateGuestSizeInBytes(info));
    if (!cpu_addr) {
        return ImageId{};
    }
    ImageId image_id{};
    boost::container::small_vector<ImageId, 8> image_ids;
    const auto lambda = [&](ImageId existing_image_id, ImageBase& existing_image) {
        if (True(existing_image.flags & ImageFlagBits::Remapped)) {
            return false;
        }
        if (info.type == ImageType::Linear || existing_image.info.type == ImageType::Linear)
            [[unlikely]] {
            const bool strict_size = True(existing_image.flags & ImageFlagBits::Strong);
            const ImageInfo& existing = existing_image.info;
            if (existing_image.gpu_addr == gpu_addr && existing.type == info.type &&
                existing.pitch == info.pitch &&
                IsPitchLinearSameSize(existing, info, strict_size) &&
                IsViewCompatible(existing.format, info.format, false, true)) {
                image_id = existing_image_id;
                image_ids.push_back(existing_image_id);
                return true;
            }
        } else if (IsSubCopy(info, existing_image, gpu_addr)) {
            if (True(existing_image.flags & ImageFlagBits::Unbacked)) {
                static u32 logged{};
                if (logged++ < 64) {
                    LOG_INFO(HW_GPU, "DMA copy at {:#x} ({}x{}) into unbacked image {:#x}", gpu_addr,
                             info.size.width, info.size.height, existing_image.gpu_addr);
                }
            }
            image_id = existing_image_id;
            image_ids.push_back(existing_image_id);
            return true;
        }
        return false;
    };
    ForEachImageInRegion(*cpu_addr, CalculateGuestSizeInBytes(info), lambda);
    if (image_ids.size() <= 1) [[likely]] {
        return image_id;
    }
    auto image_ids_compare = [this](ImageId a, ImageId b) {
        auto& image_a = slot_images[a];
        auto& image_b = slot_images[b];
        return image_a.modification_tick < image_b.modification_tick;
    };
    return *std::ranges::max_element(image_ids, image_ids_compare);
}

template <class P>
std::pair<u32, u32> TextureCache<P>::PrepareDmaImage(ImageId dst_id, GPUVAddr base_addr,
                                                     bool mark_as_modified) {
    // As in BlitImage: land a parked deferred clear before the DMA write, but only when the
    // write happens (mark_as_modified); a read-only access writes nothing.
    if (mark_as_modified) {
        runtime.FlushDeferredClear();
    }
    const auto& image = slot_images[dst_id];
    const auto base = image.TryFindBase(base_addr);
    PrepareImage(dst_id, mark_as_modified, false);
    const auto& new_image = slot_images[dst_id];
    lru_cache.Touch(new_image.lru_index, frame_tick);
    return std::make_pair(base->level, base->layer);
}

template <class P>
SamplerId TextureCache<P>::FindSampler(const TSCEntry& config, bool compute) {
    if (std::ranges::all_of(config.raw, [](u64 value) { return value == 0; })) {
        return NULL_SAMPLER_ID;
    }
    const auto [pair, is_new] = channel_state->samplers.try_emplace(config);
    if (is_new) {
        pair->second = slot_samplers.insert(runtime, config);
    }
    return pair->second;
}

template <class P>
ImageViewId TextureCache<P>::FindColorBuffer(size_t index) {
    const auto& regs = maxwell3d->regs;
    if (index >= regs.rt_control.count) {
        return ImageViewId{};
    }
    const auto& rt = regs.rt[index];
    const GPUVAddr gpu_addr = rt.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    if (rt.format == Tegra::RenderTargetFormat::NONE) {
        return ImageViewId{};
    }
    const ImageInfo info(regs.rt[index], regs.anti_alias_samples_mode);
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
ImageViewId TextureCache<P>::FindDepthBuffer() {
    const auto& regs = maxwell3d->regs;
    depth_target_padded = false;
    if (!regs.zeta_enable) {
        return ImageViewId{};
    }
    const GPUVAddr gpu_addr = regs.zeta.Address();
    if (gpu_addr == 0) {
        return ImageViewId{};
    }
    ImageInfo info(regs.zeta, regs.zeta_size, regs.anti_alias_samples_mode);
    depth_target_padded = IsPaddedSquare(info);
    // Ocarina of Time draws its shadow maps into depth targets padded to whole GOBs (800x793) and
    // samples them as the square texture they are (793x793). The padding is not part of the
    // image: the surface clip bounds rendering, so a clip inside the square never reaches it.
    // One image then serves both, instead of two with a copy for each new size.
    const u32 clip_right = regs.surface_clip.x.Value() + regs.surface_clip.width.Value();
    if (depth_target_padded && clip_right <= info.size.height) {
        info.size.width = info.size.height;
    }
    return FindRenderTargetView(info, gpu_addr);
}

template <class P>
bool TextureCache<P>::Nx2FitForcesLookup(bool control_dirty) {
    if (rt_fit == 0) {
        return control_dirty;
    }
    const auto& clip = maxwell3d->regs.surface_clip;
    return Nx2Reactive::FitLookupForced(
        rt_fit, control_dirty, nx2_fit_clip,
        {clip.x.Value(), clip.width.Value(), clip.y.Value(), clip.height.Value()}, maxwell3d);
}

template <class P>
ImageId TextureCache<P>::Nx2FindFitTarget(const ImageInfo& info, GPUVAddr gpu_addr) {
    if (info.type != ImageType::e2D) {
        return ImageId{};
    }
    const size_t size = CalculateGuestSizeInBytes(info);
    const std::optional<DAddr> cpu_addr = ImageCpuAddress(gpu_addr, size);
    if (!cpu_addr) {
        return ImageId{};
    }
    const auto& clip = maxwell3d->regs.surface_clip;
    const bool broken_views = runtime.HasBrokenTextureViewFormats();
    const bool native_bgr = runtime.HasNativeBgr();
    ImageId fit{};
    u32 fit_width = info.size.width;
    ForEachImageInRegion(*cpu_addr, size, [&](ImageId image_id, ImageBase& image) {
        // Same address and format, narrower, exactly the surface clip, and the same block
        // linear layout (same blocks and tile spacing, a relaxed size subresource at level 0,
        // layer 0): the target's memory as the guest renders it. Backed, not sparse.
        constexpr ImageFlagBits unfit = ImageFlagBits::Remapped | ImageFlagBits::Unbacked |
                                        ImageFlagBits::UnwrittenSparse |
                                        ImageFlagBits::SparseLayers;
        if (True(image.flags & unfit) || image.gpu_addr != gpu_addr ||
            image.info.type != info.type || image.info.format != info.format ||
            image.info.block != info.block ||
            image.info.tile_width_spacing != info.tile_width_spacing ||
            !Nx2Reactive::FitsTarget(clip.x, clip.width, clip.y, clip.height,
                                     image.info.size.width, image.info.size.height, fit_width,
                                     info.size.height)) {
            return false;
        }
        const std::optional<SubresourceBase> base =
            FindSubresource(info, image, gpu_addr, RelaxedOptions::Size, broken_views, native_bgr);
        if (!base || base->level != 0 || base->layer != 0) {
            return false;
        }
        fit = image_id;
        fit_width = image.info.size.width;
        return false;
    });
    if (fit) {
        if (static u32 logged{}; logged++ < 16) {
            LOG_INFO(HW_GPU, "nx2 rt fit: {}x{} target at {:#x} renders into image {}x{} (clip {}x{})",
                     info.size.width, info.size.height, gpu_addr, slot_images[fit].info.size.width,
                     slot_images[fit].info.size.height, clip.width.Value(), clip.height.Value());
        }
    }
    return fit;
}

template <class P>
ImageViewId TextureCache<P>::FindRenderTargetView(const ImageInfo& info, GPUVAddr gpu_addr) {
    ImageId image_id{};
    if (rt_fit != 0) [[unlikely]] {
        image_id = Nx2FindFitTarget(info, gpu_addr);
    }
    if (!image_id) {
        bool delete_state = has_deleted_images;
        do {
            has_deleted_images = false;
            image_id = FindOrInsertImage(info, gpu_addr);
            delete_state |= has_deleted_images;
        } while (has_deleted_images);
        has_deleted_images = delete_state;
    }
    if (!image_id) {
        // No attachment rather than the null view: it has no render target view, and a
        // framebuffer made with it hands the driver a null handle (AMD: access violation).
        return ImageViewId{};
    }
    Image& image = slot_images[image_id];
    const ImageViewType view_type = RenderTargetImageViewType(info);
    SubresourceBase base;
    if (image.info.type == ImageType::Linear) {
        base = SubresourceBase{.level = 0, .layer = 0};
    } else {
        base = image.TryFindBase(gpu_addr).value();
    }
    const s32 layers = image.info.type == ImageType::e3D ? info.size.depth : info.resources.layers;
    if (True(image.flags & ImageFlagBits::Unbacked)) {
        static u32 logged{};
        if (logged++ < 64) {
            LOG_INFO(HW_GPU, "Render target in unbacked image {:#x} at {:#x}: {}x{} level {} layer {}",
                     image.gpu_addr, gpu_addr, info.size.width, info.size.height, base.level, base.layer);
        }
    }
    const SubresourceRange range{
        .base = base,
        .extent = {.levels = 1, .layers = layers},
    };
    return FindOrEmplaceImageView(image_id, ImageViewInfo(view_type, info.format, range));
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegion(DAddr cpu_addr, size_t size, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 32> images;
    boost::container::small_vector<ImageMapId, 32> maps;
    ForEachCPUPage(cpu_addr, size, [this, &images, &maps, cpu_addr, size, func](u64 page) {
        const auto it = page_table.find(page);
        if (it == page_table.end()) {
            if constexpr (BOOL_BREAK) {
                return false;
            } else {
                return;
            }
        }
        for (const ImageMapId map_id : it->second) {
            ImageMapView& map = slot_map_views[map_id];
            if (map.picked) {
                continue;
            }
            if (!map.Overlaps(cpu_addr, size)) {
                continue;
            }
            map.picked = true;
            maps.push_back(map_id);
            Image& image = slot_images[map.image_id];
            if (True(image.flags & ImageFlagBits::Picked)) {
                continue;
            }
            image.flags |= ImageFlagBits::Picked;
            images.push_back(map.image_id);
            if constexpr (BOOL_BREAK) {
                if (func(map.image_id, image)) {
                    return true;
                }
            } else {
                func(map.image_id, image);
            }
        }
        if constexpr (BOOL_BREAK) {
            return false;
        }
    });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
    for (const ImageMapId map_id : maps) {
        slot_map_views[map_id].picked = false;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachImageInRegionGPU(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                              Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& gpu_page_table = gpu_page_table_storage[*storage_id * 2];
    ForEachGPUPage(gpu_addr, size,
                   [this, &gpu_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = gpu_page_table.find(page);
                       if (it == gpu_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseImageInRegion(size_t as_id, GPUVAddr gpu_addr, size_t size,
                                                 Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, ImageId, Image&>::type;
    constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
    boost::container::small_vector<ImageId, 8> images;
    auto storage_id = getStorageID(as_id);
    if (!storage_id) {
        return;
    }
    auto& sparse_page_table = gpu_page_table_storage[*storage_id * 2 + 1];
    ForEachGPUPage(gpu_addr, size,
                   [this, &sparse_page_table, &images, gpu_addr, size, func](u64 page) {
                       const auto it = sparse_page_table.find(page);
                       if (it == sparse_page_table.end()) {
                           if constexpr (BOOL_BREAK) {
                               return false;
                           } else {
                               return;
                           }
                       }
                       for (const ImageId image_id : it->second) {
                           Image& image = slot_images[image_id];
                           if (True(image.flags & ImageFlagBits::Picked)) {
                               continue;
                           }
                           if (!image.OverlapsGPU(gpu_addr, size)) {
                               continue;
                           }
                           image.flags |= ImageFlagBits::Picked;
                           images.push_back(image_id);
                           if constexpr (BOOL_BREAK) {
                               if (func(image_id, image)) {
                                   return true;
                               }
                           } else {
                               func(image_id, image);
                           }
                       }
                       if constexpr (BOOL_BREAK) {
                           return false;
                       }
                   });
    for (const ImageId image_id : images) {
        slot_images[image_id].flags &= ~ImageFlagBits::Picked;
    }
}

template <class P>
template <typename Func>
void TextureCache<P>::ForEachSparseSegment(ImageBase& image, Func&& func) {
    using FuncReturn = typename std::invoke_result<Func, GPUVAddr, DAddr, size_t>::type;
    constexpr bool RETURNS_BOOL = std::is_same_v<FuncReturn, bool>;
    const auto segments = gpu_memory->GetSubmappedRange(image.gpu_addr, image.guest_size_bytes);
    for (const auto& [gpu_addr, size] : segments) {
        const std::optional<DAddr> cpu_addr = gpu_memory->GpuToCpuAddress(gpu_addr);
        if (!cpu_addr) {
            static std::atomic<u32> logged{};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
                LOG_WARNING(HW_GPU,
                            "Skipping sparse texture segment {:#x}+{:#x}: no device address",
                            gpu_addr, size);
            }
            continue;
        }
        if constexpr (RETURNS_BOOL) {
            if (func(gpu_addr, *cpu_addr, size)) {
                break;
            }
        } else {
            func(gpu_addr, *cpu_addr, size);
        }
    }
}

template <class P>
ImageViewId TextureCache<P>::FindOrEmplaceImageView(ImageId image_id, const ImageViewInfo& info) {
    Image& image = slot_images[image_id];
    if (const ImageViewId image_view_id = image.FindView(info); image_view_id) {
        return image_view_id;
    }
    if (True(image.flags & ImageFlagBits::Unbacked) &&
        False(image.flags & ImageFlagBits::SparseLayers)) {
        // How the game uses an image too large to back (e.g. a sparse virtual texture).
        LOG_INFO(HW_GPU, "View of unbacked image {:#x}: type {} format {} levels {}+{} layers {}+{}",
                 image.gpu_addr, static_cast<u32>(info.type), static_cast<u32>(info.format),
                 info.range.base.level, info.range.extent.levels, info.range.base.layer,
                 info.range.extent.layers);
    }
    const ImageViewId image_view_id = slot_image_views.insert(runtime, info, image_id, image, slot_images);
    image.InsertView(info, image_view_id);
    return image_view_id;
}

template <class P>
void TextureCache<P>::RegisterImage(ImageId image_id) {
    ImageBase& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    if (Nx2Stages::GpuPages().Live() && True(image.flags & ImageFlagBits::GpuModified))
        [[unlikely]] {
        // A GPU-modified image registered (JoinImages' new image): marked whatever it was.
        Nx2MarkImagePages(image, [&](auto&& func) { ForEachSparseSegment(image, func); });
    }
    u64 tentative_size = (std::max)(image.guest_size_bytes, image.unswizzled_size_bytes);
    if ((IsPixelFormatASTC(image.info.format) &&
         True(image.flags & ImageFlagBits::AcceleratedUpload)) ||
        True(image.flags & ImageFlagBits::Converted)) {
        tentative_size = TranscodedAstcSize(tentative_size, image.info.format);
    }
    total_used_memory += Common::AlignUp(tentative_size, 1024);
    image.lru_index = lru_cache.Insert(image_id, frame_tick);

    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->gpu_page_table)[page].push_back(image_id);
    });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        auto map_id =
            slot_map_views.insert(image.gpu_addr, image.cpu_addr, image.guest_size_bytes, image_id);
        page_filter.Mark(image.cpu_addr, image.guest_size_bytes);
        if (True(image.flags & ImageFlagBits::GpuModified)) {
            gpu_modified_page_filter.Mark(image.cpu_addr, image.guest_size_bytes);
        }
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes,
                       [this, map_id](u64 page) { page_table[page].push_back(map_id); });
        image.map_view_id = map_id;
        return;
    }
    const bool gpu_mod = True(image.flags & ImageFlagBits::GpuModified);
    boost::container::small_vector<ImageViewId, 16> sparse_maps;
    ForEachSparseSegment(
        image, [this, image_id, gpu_mod, &sparse_maps](GPUVAddr gpu_addr, DAddr cpu_addr,
                                                       size_t size) {
            auto map_id = slot_map_views.insert(gpu_addr, cpu_addr, size, image_id);
            page_filter.Mark(cpu_addr, size);
            if (gpu_mod) {
                gpu_modified_page_filter.Mark(cpu_addr, size);
            }
            ForEachCPUPage(cpu_addr, size,
                           [this, map_id](u64 page) { page_table[page].push_back(map_id); });
            sparse_maps.push_back(map_id);
        });
    sparse_views.emplace(image_id, std::move(sparse_maps));
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, image_id](u64 page) {
        (*channel_state->sparse_page_table)[page].push_back(image_id);
    });
}

template <class P>
void TextureCache<P>::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already registered image");
    image.flags &= ~ImageFlagBits::Registered;
    image.flags &= ~ImageFlagBits::BadOverlap;
    UntrackBadOverlap(image);
    lru_cache.Free(image.lru_index);
    // Page summary: once out of the page tables, its pages no other GPU-modified image covers are
    // unmarked (a sparse image's ranges taken now, before its map views go).
    boost::container::small_vector<std::pair<DAddr, size_t>, 4> nx2_unmark;
    if (Nx2Stages::GpuPages().Live() &&
        (image.nx2_pages_set || True(image.flags & ImageFlagBits::GpuModified))) [[unlikely]] {
        image.nx2_pages_set = false;
        if (False(image.flags & ImageFlagBits::Sparse)) {
            nx2_unmark.emplace_back(image.cpu_addr, image.guest_size_bytes);
        } else if (const auto it = sparse_views.find(image_id); it != sparse_views.end()) {
            for (const auto map_id : it->second) {
                nx2_unmark.emplace_back(slot_map_views[map_id].cpu_addr,
                                        slot_map_views[map_id].size);
            }
        }
    }
    const auto nx2_unmark_pages = [&] {
        for (const auto& [cpu_addr, size] : nx2_unmark) {
            Nx2UnmarkUncovered(page_table, slot_map_views, slot_images, YUZU_PAGEBITS, cpu_addr,
                               size);
        }
    };
    const auto& clear_page_table =
        [image_id](u64 page, ::Common::unordered_map<u64, std::vector<ImageId>, Common::IdentityHash<u64>>& selected_page_table) {
            const auto page_it = selected_page_table.find(page);
            if (page_it == selected_page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageId>& image_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_ids, image_id);
            if (vector_it == image_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << YUZU_PAGEBITS);
                return;
            }
            image_ids.erase(vector_it);
        };
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, &clear_page_table](u64 page) {
        clear_page_table(page, (*channel_state->gpu_page_table));
    });
    if (False(image.flags & ImageFlagBits::Sparse)) {
        const auto map_id = image.map_view_id;
        ForEachCPUPage(image.cpu_addr, image.guest_size_bytes, [this, map_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            const auto vector_it = std::ranges::find(image_map_ids, map_id);
            if (vector_it == image_map_ids.end()) {
                ASSERT_MSG(false, "Unregistering unregistered image in page={:#x}",
                           page << YUZU_PAGEBITS);
                return;
            }
            image_map_ids.erase(vector_it);
        });
        slot_map_views.erase(map_id);
        nx2_unmark_pages();
        return;
    }
    ForEachGPUPage(image.gpu_addr, image.guest_size_bytes, [this, &clear_page_table](u64 page) {
        clear_page_table(page, (*channel_state->sparse_page_table));
    });
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map_range = slot_map_views[map_view_id];
        const DAddr cpu_addr = map_range.cpu_addr;
        const std::size_t size = map_range.size;
        ForEachCPUPage(cpu_addr, size, [this, image_id](u64 page) {
            const auto page_it = page_table.find(page);
            if (page_it == page_table.end()) {
                ASSERT_MSG(false, "Unregistering unregistered page={:#x}", page << YUZU_PAGEBITS);
                return;
            }
            std::vector<ImageMapId>& image_map_ids = page_it->second;
            auto vector_it = image_map_ids.begin();
            while (vector_it != image_map_ids.end()) {
                ImageMapView& map = slot_map_views[*vector_it];
                if (map.image_id != image_id) {
                    vector_it++;
                    continue;
                }
                if (!map.picked) {
                    map.picked = true;
                }
                vector_it = image_map_ids.erase(vector_it);
            }
        });
        slot_map_views.erase(map_view_id);
    }
    sparse_views.erase(it);
    nx2_unmark_pages();
}

template <class P>
void TextureCache<P>::TrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(False(image.flags & ImageFlagBits::Tracked));
    image.flags |= ImageFlagBits::Tracked;
    // Marked before the pages trap: a new image is tracked (and uploaded) before RegisterImage.
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            page_filter.Mark(image.cpu_addr, image.guest_size_bytes);
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.guest_size_bytes, 1);
            if (True(image.flags & ImageFlagBits::GpuModified)) {
                gpu_modified_page_filter.Mark(image.cpu_addr, image.guest_size_bytes);
                ArmReadTraps(image.cpu_addr, image.guest_size_bytes);
            }
        }
        return;
    }
    if (True(image.flags & ImageFlagBits::Registered)) {
        auto it = sparse_views.find(image_id);
        ASSERT(it != sparse_views.end());
        auto& sparse_maps = it->second;
        for (auto& map_view_id : sparse_maps) {
            const auto& map = slot_map_views[map_view_id];
            const DAddr cpu_addr = map.cpu_addr;
            const std::size_t size = map.size;
            page_filter.Mark(cpu_addr, size);
            device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
            if (True(image.flags & ImageFlagBits::GpuModified)) {
                gpu_modified_page_filter.Mark(cpu_addr, size);
                ArmReadTraps(cpu_addr, size);
            }
        }
        return;
    }
    ForEachSparseSegment(image,
                         [this, gpu_mod = True(image.flags & ImageFlagBits::GpuModified)](
                             [[maybe_unused]] GPUVAddr gpu_addr, DAddr cpu_addr, size_t size) {
                             page_filter.Mark(cpu_addr, size);
                             device_memory.UpdatePagesCachedCount(cpu_addr, size, 1);
                             if (gpu_mod) {
                                 gpu_modified_page_filter.Mark(cpu_addr, size);
                                 ArmReadTraps(cpu_addr, size);
                             }
                         });
}

template <class P>
bool TextureCache<P>::MarkPartialWrite(ImageBase& image, DAddr cpu_addr, size_t size) {
    // Games stream small updates into very large textures (lookup tables, virtual texture pages)
    // every frame; re-uploading the whole image for each costs hundreds of milliseconds.
    constexpr size_t min_size = 16_MiB;
    constexpr ImageFlagBits excluded = ImageFlagBits::Sparse | ImageFlagBits::Converted |
                                       ImageFlagBits::AcceleratedUpload | ImageFlagBits::Unbacked |
                                       ImageFlagBits::TrimmedLevels | ImageFlagBits::AsynchronousDecode;
    if (False(image.flags & ImageFlagBits::Tracked) || True(image.flags & excluded) ||
        image.info.type != ImageType::e2D || image.guest_size_bytes < min_size ||
        image.cpu_addr >= ~(1ULL << 40) ||
        (True(image.flags & ImageFlagBits::CpuModified) && image.partial_dirty_pages.empty() &&
         image.partial_remapped.empty())) {
        return false;
    }
    const DAddr image_begin = image.cpu_addr;
    const DAddr image_end = image.cpu_addr + image.guest_size_bytes;
    const DAddr begin = std::max<DAddr>(cpu_addr, image_begin);
    const DAddr end = std::min<DAddr>(cpu_addr + size, image_end);
    if (begin >= end) {
        return true;
    }
    const DAddr base_page = image_begin >> Core::DEVICE_PAGEBITS;
    const u32 first = static_cast<u32>((begin >> Core::DEVICE_PAGEBITS) - base_page);
    const u32 last = static_cast<u32>(((end - 1) >> Core::DEVICE_PAGEBITS) - base_page);
    const u32 total_pages =
        static_cast<u32>(((image_end - 1) >> Core::DEVICE_PAGEBITS) - base_page + 1);
    auto& pages = image.partial_dirty_pages;
    for (u32 page = first; page <= last; ++page) {
        const auto it = std::lower_bound(pages.begin(), pages.end(), page);
        if (it != pages.end() && *it == page) {
            continue;
        }
        pages.insert(it, page);
        device_memory.UpdatePagesCachedCount((base_page + page) << Core::DEVICE_PAGEBITS,
                                             Core::DEVICE_PAGESIZE, -1);
    }
    image.flags |= ImageFlagBits::CpuModified;
    if (pages.size() > total_pages / 4) {
        // Most of the image changed: untrack it whole and upload it whole.
        UntrackImage(image, ImageId{});
    }
    return true;
}

template <class P>
bool TextureCache<P>::UploadInChunks(Image& image) {
    // A whole upload of a very large image needs a staging buffer of its full size (rounded up to
    // a power of two: 1 GiB for 600 MiB of data), which can fail when memory is tight.
    constexpr u64 min_size = 64_MiB;
    constexpr u64 chunk_size = 32_MiB;
    constexpr ImageFlagBits excluded = ImageFlagBits::Sparse | ImageFlagBits::Converted |
                                       ImageFlagBits::AcceleratedUpload | ImageFlagBits::Unbacked |
                                       ImageFlagBits::TrimmedLevels;
    if (True(image.flags & excluded) || image.info.type != ImageType::e2D ||
        MapSizeBytes(image) < min_size) {
        return false;
    }
    std::vector<u8> data;
    for (u64 offset = 0; offset < image.guest_size_bytes; offset += chunk_size) {
        const std::array range{
            std::pair<u64, u64>{offset, std::min<u64>(offset + chunk_size, image.guest_size_bytes)}};
        data.clear();
        const auto copies = UnswizzleImageRows(*gpu_memory, image.gpu_addr, image.info, range, data);
        if (copies.empty()) {
            if (offset == 0) {
                return false; // layout not handled: one staging buffer after all
            }
            continue; // padding between levels or layers
        }
        auto staging = runtime.UploadStagingBuffer(data.size());
        std::memcpy(staging.mapped_span.data(), data.data(), data.size());
        image.UploadMemory(staging, copies);
    }
    runtime.InsertUploadMemoryBarrier();
    return true;
}

template <class P>
bool TextureCache<P>::MarkPartialRemap(ImageBase& image, GPUVAddr gpu_addr, size_t size) {
    // Virtual textures remap a few 64 KiB pages of a huge sparse texture every frame.
    constexpr size_t min_size = 16_MiB;
    constexpr ImageFlagBits excluded = ImageFlagBits::Sparse | ImageFlagBits::Converted |
                                       ImageFlagBits::AcceleratedUpload | ImageFlagBits::Unbacked |
                                       ImageFlagBits::TrimmedLevels | ImageFlagBits::AsynchronousDecode |
                                       ImageFlagBits::Remapped;
    if (True(image.flags & excluded) || image.info.type != ImageType::e2D ||
        image.guest_size_bytes < min_size) {
        return false;
    }
    const GPUVAddr begin = std::max<GPUVAddr>(gpu_addr, image.gpu_addr);
    const GPUVAddr end = std::min<GPUVAddr>(gpu_addr + size, image.gpu_addr + image.guest_size_bytes);
    if (begin >= end) {
        return true;
    }
    if (True(image.flags & ImageFlagBits::CpuModified) && image.partial_dirty_pages.empty() &&
        image.partial_remapped.empty()) {
        return true; // already due for a whole upload, which reads through the new mapping
    }
    image.partial_remapped.emplace_back(begin - image.gpu_addr, end - image.gpu_addr);
    image.flags |= ImageFlagBits::CpuModified;
    u64 remapped = 0;
    for (const auto& [low, high] : image.partial_remapped) {
        remapped += high - low;
    }
    if (remapped > image.guest_size_bytes / 4) {
        // Most of the image moved: upload it whole.
        if (True(image.flags & ImageFlagBits::Tracked)) {
            UntrackImage(image, ImageId{});
        } else {
            RestorePartialPages(image);
        }
    }
    return true;
}

template <class P>
void TextureCache<P>::RestorePartialPages(ImageBase& image) {
    const DAddr base_page = image.cpu_addr >> Core::DEVICE_PAGEBITS;
    for (const u32 page : image.partial_dirty_pages) {
        device_memory.UpdatePagesCachedCount((base_page + page) << Core::DEVICE_PAGEBITS,
                                             Core::DEVICE_PAGESIZE, 1);
    }
    image.partial_dirty_pages.clear();
    image.partial_remapped.clear();
}

template <class P>
bool TextureCache<P>::RefreshPartialContents(Image& image) {
    std::vector<std::pair<u64, u64>> ranges;
    const u64 head = image.cpu_addr & Core::DEVICE_PAGEMASK; // the image starts inside its first page
    for (const u32 page : image.partial_dirty_pages) {
        const u64 page_begin = u64{page} << Core::DEVICE_PAGEBITS;
        const u64 begin = page_begin > head ? page_begin - head : 0;
        const u64 end =
            (std::min<u64>)(page_begin + Core::DEVICE_PAGESIZE - head, image.guest_size_bytes);
        if (!ranges.empty() && ranges.back().second >= begin) {
            ranges.back().second = (std::max)(ranges.back().second, end);
        } else {
            ranges.emplace_back(begin, end);
        }
    }
    if (!image.partial_remapped.empty()) {
        ranges.insert(ranges.end(), image.partial_remapped.begin(), image.partial_remapped.end());
        std::ranges::sort(ranges);
        std::vector<std::pair<u64, u64>> merged;
        for (const auto& range : ranges) {
            if (!merged.empty() && merged.back().second >= range.first) {
                merged.back().second = (std::max)(merged.back().second, range.second);
            } else {
                merged.push_back(range);
            }
        }
        ranges = std::move(merged);
    }
    std::vector<u8> data;
    auto copies = UnswizzleImageRows(*gpu_memory, image.gpu_addr, image.info, ranges, data);
    if (copies.empty()) {
        return false;
    }
    auto staging = runtime.UploadStagingBuffer(data.size());
    std::memcpy(staging.mapped_span.data(), data.data(), data.size());
    image.UploadMemory(staging, copies);
    runtime.InsertUploadMemoryBarrier();
    return true;
}

template <class P>
void TextureCache<P>::UntrackImage(ImageBase& image, ImageId image_id) {
    ASSERT(True(image.flags & ImageFlagBits::Tracked));
    RestorePartialPages(image);
    image.flags &= ~ImageFlagBits::Tracked;
    if (False(image.flags & ImageFlagBits::Sparse)) {
        if (image.cpu_addr < ~(1ULL << 40)) {
            device_memory.UpdatePagesCachedCount(image.cpu_addr, image.guest_size_bytes, -1);
        }
        return;
    }
    ASSERT(True(image.flags & ImageFlagBits::Registered));
    auto it = sparse_views.find(image_id);
    ASSERT(it != sparse_views.end());
    auto& sparse_maps = it->second;
    for (auto& map_view_id : sparse_maps) {
        const auto& map = slot_map_views[map_view_id];
        const DAddr cpu_addr = map.cpu_addr;
        const std::size_t size = map.size;
        device_memory.UpdatePagesCachedCount(cpu_addr, size, -1);
    }
}

template <class P>
void TextureCache<P>::DeleteImage(ImageId image_id, bool immediate_delete) {
    ImageBase& image = slot_images[image_id];
    UntrackBadOverlap(image);
    ++images_deleted;
    Common::Nx2SlowFrame::Add(Common::Nx2SlowFrame::Counter::ImagesDeleted, 1);
    if (image.nx2_read_latched && track_read_latches) [[unlikely]] {
        read_latches.Remove(image_id);
    }
    // Drop every decode still queued for it, whatever IsDecoding says: an image re-decoded while
    // a decode was in flight has two, and the first to finish clears the flag. A decode left
    // behind was uploaded into the next image to take this slot (another texture's data: garbage
    // textures, and a staging overrun when that image was smaller).
    for (auto& async_decode : async_decodes) {
        if (async_decode->image_id == image_id) {
            async_decode->cancelled = true;
        }
    }
    if (image.HasScaled()) {
        total_used_memory -= GetScaledImageSizeBytes(image);
    }
    u64 tentative_size = (std::max)(image.guest_size_bytes, image.unswizzled_size_bytes);
    if ((IsPixelFormatASTC(image.info.format) &&
         True(image.flags & ImageFlagBits::AcceleratedUpload)) ||
        True(image.flags & ImageFlagBits::Converted)) {
        tentative_size = TranscodedAstcSize(tentative_size, image.info.format);
    }
    total_used_memory -= Common::AlignUp(tentative_size, 1024);
    const GPUVAddr gpu_addr = image.gpu_addr;
    const auto alloc_it = image_allocs_table.find(gpu_addr);
    if (alloc_it == image_allocs_table.end()) {
        ASSERT_MSG(false, "Trying to delete an image alloc that does not exist in address {:#x}",
                   gpu_addr);
        return;
    }
    const ImageAllocId alloc_id = alloc_it->second;
    std::vector<ImageId>& alloc_images = slot_image_allocs[alloc_id].images;
    const auto alloc_image_it = std::ranges::find(alloc_images, image_id);
    if (alloc_image_it == alloc_images.end()) {
        ASSERT_MSG(false, "Trying to delete an image that does not exist");
        return;
    }
    ASSERT_MSG(False(image.flags & ImageFlagBits::Tracked), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    // Mark render targets as dirty
    auto& dirty = maxwell3d->dirty.flags;
    dirty[Dirty::RenderTargets] = true;
    dirty[Dirty::ZetaBuffer] = true;
    for (size_t rt = 0; rt < NUM_RT; ++rt) {
        dirty[Dirty::ColorBuffer0 + rt] = true;
    }
    const std::span<const ImageViewId> image_view_ids = image.image_view_ids;
    for (const ImageViewId image_view_id : image_view_ids) {
        std::ranges::replace(render_targets.color_buffer_ids, image_view_id, ImageViewId{});
        if (render_targets.depth_buffer_id == image_view_id) {
            render_targets.depth_buffer_id = ImageViewId{};
        }
    }
    if (defer_view_removal) {
        deferred_removed_views.insert(deferred_removed_views.end(), image_view_ids.begin(),
                                      image_view_ids.end());
    } else {
        RemoveImageViewReferences(image_view_ids);
        RemoveFramebuffers(image_view_ids);
    }

    for (const AliasedImage& alias : image.aliased_images) {
        ImageBase& other_image = slot_images[alias.id];
        [[maybe_unused]] const size_t num_removed_aliases =
            std::erase_if(other_image.aliased_images, [image_id](const AliasedImage& other_alias) {
                return other_alias.id == image_id;
            });
        other_image.CheckAliasState();
        ASSERT_MSG(num_removed_aliases == 1, "Invalid number of removed aliases: {}",
                   num_removed_aliases);
    }
    for (const ImageId overlap_id : image.overlapping_images) {
        ImageBase& other_image = slot_images[overlap_id];
        [[maybe_unused]] const size_t num_removed_overlaps = std::erase_if(
            other_image.overlapping_images,
            [image_id](const ImageId other_overlap_id) { return other_overlap_id == image_id; });
        other_image.CheckBadOverlapState();
        ASSERT_MSG(num_removed_overlaps == 1, "Invalid number of removed overlapps: {}",
                   num_removed_overlaps);
    }
    for (const ImageViewId image_view_id : image_view_ids) {
        if (!immediate_delete) {
            sentenced_image_view.Push(std::move(slot_image_views[image_view_id]));
        }
        slot_image_views.erase(image_view_id);
    }
    ++image_view_epoch;
    const bool retained = RetainPendingImageDownloads(image_id, slot_images[image_id],
                                                       uncommitted_downloads, committed_downloads);
    if (retained) {
        LOG_INFO(Render_Vulkan, "Retained image for queued download: id={}", image_id.Value());
    } else if (!immediate_delete) {
        sentenced_images.Push(std::move(slot_images[image_id]));
    }
    slot_images.erase(image_id);

    alloc_images.erase(alloc_image_it);
    if (alloc_images.empty()) {
        image_allocs_table.erase(alloc_it);
        slot_image_allocs.erase(alloc_id);
    }
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
#ifndef NDEBUG
        if constexpr (ENABLE_VALIDATION) {
            std::ranges::fill(channel_info.graphics_image_table.bound_ids, CORRUPT_ID);
            std::ranges::fill(channel_info.compute_image_table.bound_ids, CORRUPT_ID);
        }
#endif
        if (!defer_view_removal) {
            channel_info.graphics_image_table.Invalidate();
            channel_info.compute_image_table.Invalidate();
        }
    }
    has_deleted_images = true;
}

template <class P>
void TextureCache<P>::RemoveImageViewReferences(std::span<const ImageViewId> removed_views) {
    for (size_t c : active_channel_ids) {
        auto& channel_info = channel_storage[c];
        auto it = channel_info.image_views.begin();
        while (it != channel_info.image_views.end()) {
            const auto found = std::ranges::find(removed_views, it->second);
            if (found != removed_views.end()) {
                it = channel_info.image_views.erase(it);
            } else {
                ++it;
            }
        }
    }
}

template <class P>
void TextureCache<P>::RemoveFramebuffers(std::span<const ImageViewId> removed_views) {
    runtime.FlushDeferredClear();
    auto it = framebuffers.begin();
    while (it != framebuffers.end()) {
        if (it->first.Contains(removed_views)) {
            auto framebuffer_id = it->second;
            ASSERT(framebuffer_id);
            if (framebuffer_id == last_framebuffer_id) {
                last_framebuffer_id = {};
                last_framebuffer_serial = 0;
            }
            sentenced_framebuffers.Push(std::move(slot_framebuffers[framebuffer_id]));
            slot_framebuffers.erase(framebuffer_id);
            it = framebuffers.erase(it);
        } else {
            ++it;
        }
    }
}

template <class P>
void TextureCache<P>::FlushDeferredViewRemovals() {
    if (deferred_removed_views.empty()) {
        return;
    }
    std::vector<ImageViewId> removed = std::move(deferred_removed_views);
    deferred_removed_views.clear();
    std::ranges::sort(removed);
    removed.erase(std::unique(removed.begin(), removed.end()), removed.end());
    const auto is_removed = [&removed](ImageViewId id) {
        return std::ranges::binary_search(removed, id);
    };
    for (size_t c : active_channel_ids) {
        std::erase_if(channel_storage[c].image_views,
                      [&](const auto& entry) { return is_removed(entry.second); });
    }
    runtime.FlushDeferredClear();
    auto it = framebuffers.begin();
    while (it != framebuffers.end()) {
        const RenderTargets& key = it->first;
        if (std::ranges::any_of(key.color_buffer_ids, is_removed) ||
            is_removed(key.depth_buffer_id)) {
            const auto framebuffer_id = it->second;
            ASSERT(framebuffer_id);
            if (framebuffer_id == last_framebuffer_id) {
                last_framebuffer_id = {};
                last_framebuffer_serial = 0;
            }
            sentenced_framebuffers.Push(std::move(slot_framebuffers[framebuffer_id]));
            it = framebuffers.erase(it);
        } else {
            ++it;
        }
    }
}

template <class P>
void TextureCache<P>::MarkModification(ImageBase& image) noexcept {
    const bool was_modified = True(image.flags & ImageFlagBits::GpuModified);
    image.flags |= ImageFlagBits::GpuModified;
    if (!was_modified) {
        MarkImageGpuModifiedPages(image);
    }
    if (!was_modified || image.info.forced_flushed) {
        ArmImageReadTraps(image);
    }
    if (image.first_gpu_write_frame == 0) {
        image.first_gpu_write_frame = frame_tick + 1;
    }
    image.modification_tick = ++modification_tick;
    if (Nx2Stages::GpuPages().Live() && !image.nx2_pages_set) [[unlikely]] {
        Nx2MarkImagePages(image, [&](auto&& func) { ForEachSparseSegment(image, func); });
    }
    // The aliases are now older than this image: flag them for SynchronizeAliases, once until one
    // of them walks again (ImageBase::aliases_flagged).
    if (Nx2AliasLazy() && !image.aliases_flagged && !image.aliased_images.empty()) {
        image.aliases_flagged = true;
        for (const AliasedImage& alias : image.aliased_images) {
            slot_images[alias.id].alias_check = true;
        }
    }
}

template <class P>
void TextureCache<P>::SynchronizeAliases(ImageId image_id) {
    boost::container::small_vector<const AliasedImage*, 8> aliased_images;
    Image& image = slot_images[image_id];
    const bool alias_lazy = Nx2AliasLazy();
    if (alias_lazy) {
        // No alias got a newer tick since the last walk (ImageBase::alias_check): the walk would
        // find nothing to copy. EDEN_NX2_ALIAS_LAZY=2 checks that (logs a miss and walks).
        if (!image.alias_check) {
            const bool missed = Nx2AliasVerify() &&
                                std::ranges::any_of(image.aliased_images, [&](const AliasedImage& aliased) {
                                    return image.modification_tick <
                                           slot_images[aliased.id].modification_tick;
                                });
            if (!missed) {
                ++alias_checks_skipped;
                return;
            }
            if (static u32 logged{}; logged++ < 16) {
                LOG_ERROR(HW_GPU, "Lazy alias check missed a newer alias of image {:#x}",
                          image.gpu_addr);
            }
        }
        image.alias_check = false;
    }
    ++alias_checks_walked;
    bool any_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    const bool was_modified = True(image.flags & ImageFlagBits::GpuModified);
    bool any_modified = was_modified;
    u64 most_recent_tick = image.modification_tick;
    for (const AliasedImage& aliased : image.aliased_images) {
        ImageBase& aliased_image = slot_images[aliased.id];
        if (alias_lazy) {
            // This image's check is clear again: the alias flags it on its next modification.
            aliased_image.aliases_flagged = false;
        }
        if (image.modification_tick < aliased_image.modification_tick) {
            most_recent_tick = (std::max)(most_recent_tick, aliased_image.modification_tick);
            aliased_images.push_back(&aliased);
            any_rescaled |= True(aliased_image.flags & ImageFlagBits::Rescaled);
            any_modified |= True(aliased_image.flags & ImageFlagBits::GpuModified);
        }
    }
    if (aliased_images.empty()) {
        return;
    }
    bool can_rescale = ImageCanRescale(image);
    if constexpr (requires { runtime.GetMaxScaledExtent(); }) {
        for (const AliasedImage* const aliased : aliased_images) {
            can_rescale &= ScaledImageFits(slot_images[aliased->id].info,
                                           Settings::values.resolution_info,
                                           runtime.GetMaxScaledExtent());
        }
    }
    if (any_rescaled) {
        if (can_rescale) {
            ScaleUp(image);
        } else {
            ScaleDown(image);
        }
    }
    image.modification_tick = most_recent_tick;
    ++alias_syncs;
    if (alias_lazy) {
        // This image is now newer than the aliases it did not copy from: they copy from it on
        // their next use, as their full walk would.
        for (const AliasedImage& aliased : image.aliased_images) {
            ImageBase& other_image = slot_images[aliased.id];
            if (other_image.modification_tick < most_recent_tick) {
                other_image.alias_check = true;
            }
        }
    }
    if (any_modified) {
        image.flags |= ImageFlagBits::GpuModified;
        if (!was_modified) {
            MarkImageGpuModifiedPages(image);
        }
        ArmImageReadTraps(image);
        if (Nx2Stages::GpuPages().Live() && !image.nx2_pages_set) [[unlikely]] {
            Nx2MarkImagePages(image, [&](auto&& func) { ForEachSparseSegment(image, func); });
        }
    }
    std::ranges::sort(aliased_images, [this](const AliasedImage* lhs, const AliasedImage* rhs) {
        const ImageBase& lhs_image = slot_images[lhs->id];
        const ImageBase& rhs_image = slot_images[rhs->id];
        return lhs_image.modification_tick < rhs_image.modification_tick;
    });
    const auto& resolution = Settings::values.resolution_info;
    if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
        std::scoped_lock lock{nx2_top_mutex};
        for (const AliasedImage* const aliased : aliased_images) {
            Nx2PairCount& entry = nx2_alias_pairs[(u64{image_id.index} << 32) | aliased->id.index];
            if (entry.count++ == 0) {
                entry.text = fmt::format("to {} from {}", Nx2ImageText(image_id),
                                         Nx2ImageText(aliased->id));
            }
        }
    }
    for (const AliasedImage* const aliased : aliased_images) {
        if (!resolution.active || !any_rescaled) {
            CopyImage(image_id, aliased->id, aliased->copies);
            continue;
        }
        Image& aliased_image = slot_images[aliased->id];
        if (!can_rescale) {
            ScaleDown(aliased_image);
            CopyImage(image_id, aliased->id, aliased->copies);
            continue;
        }
        ScaleUp(aliased_image);
        CopyImage(image_id, aliased->id, aliased->copies);
    }
}

template <class P>
int TextureCache<P>::ZeroUploadMode() {
    static const int mode = [] {
        const char* value = std::getenv("EDEN_NX2_ZERO_UPLOAD");
        if (value == nullptr) {
            return 1;
        }
        return value[0] == '1' || value[0] == '2' ? value[0] - '0' : 0;
    }();
    return mode;
}

template <class P>
bool TextureCache<P>::ZeroUploadEnabled() {
    return ZeroUploadMode() != 0;
}

template <class P>
void TextureCache<P>::CheckZeroUpload(Image& image, std::span<u8> mapped_span,
                                      std::span<const BufferImageCopy> copies) {
    // The unswizzle the zero path skips, run as without it (same time spent), its result
    // compared with the zeros and the layout uploaded instead.
    static u64 checked = 0;
    static u64 differed = 0;
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::UnsafeRead> swizzle_data(
        *gpu_memory, image.gpu_addr, image.guest_size_bytes, &swizzle_data_buffer);
    const auto unswizzled =
        UnswizzleImage(*gpu_memory, image.gpu_addr, image.info, swizzle_data, mapped_span);
    const auto same = [](const BufferImageCopy& a, const BufferImageCopy& b) {
        return a.buffer_offset == b.buffer_offset && a.buffer_size == b.buffer_size &&
               a.buffer_row_length == b.buffer_row_length &&
               a.buffer_image_height == b.buffer_image_height &&
               a.image_subresource.base_level == b.image_subresource.base_level &&
               a.image_subresource.base_layer == b.image_subresource.base_layer &&
               a.image_subresource.num_layers == b.image_subresource.num_layers &&
               a.image_offset.x == b.image_offset.x && a.image_offset.y == b.image_offset.y &&
               a.image_offset.z == b.image_offset.z &&
               a.image_extent.width == b.image_extent.width &&
               a.image_extent.height == b.image_extent.height &&
               a.image_extent.depth == b.image_extent.depth;
    };
    bool same_layout = unswizzled.size() == copies.size();
    for (size_t i = 0; same_layout && i < copies.size(); ++i) {
        same_layout = same(unswizzled[i], copies[i]);
    }
    const size_t size =
        unswizzled.empty() ? 0 : unswizzled.back().buffer_offset + unswizzled.back().buffer_size;
    const bool zero = Common::IsAllZero(mapped_span.data(), size);
    ++checked;
    if (!same_layout || !zero) {
        if (++differed <= 64) {
            LOG_WARNING(HW_GPU,
                        "EDEN_NX2_ZERO_UPLOAD=2: {} {}x{}x{} at {:#x} ({} bytes, {} levels, {} "
                        "layers) differs: layout {}, unswizzled data {} ({} of {} checked differ)",
                        image.info.format, image.info.size.width, image.info.size.height,
                        image.info.size.depth, image.gpu_addr, image.guest_size_bytes,
                        image.info.resources.levels, image.info.resources.layers,
                        same_layout ? "same" : "differs", zero ? "zero" : "not zero", differed,
                        checked);
        }
    } else if ((checked & (checked - 1)) == 0) {
        LOG_INFO(HW_GPU, "EDEN_NX2_ZERO_UPLOAD=2: {} images checked, {} differed", checked,
                 differed);
    }
}

template <class P>
void TextureCache<P>::PrepareImage(ImageId image_id, bool is_modification, bool invalidate) {
    Image& image = slot_images[image_id];
    if (invalidate) {
        RestorePartialPages(image);
        image.flags &= ~(ImageFlagBits::CpuModified | ImageFlagBits::GpuModified);
        if (!is_modification && image.nx2_pages_set && Nx2Stages::GpuPages().Live())
            [[unlikely]] {
            // Marked again below when it is a modification (a full clear): nothing to unmark.
            Nx2UnmarkImagePages(image, image_id, sparse_views, page_table, slot_map_views,
                                slot_images, YUZU_PAGEBITS);
        }
        if (False(image.flags & ImageFlagBits::Tracked)) {
            TrackImage(image, image_id);
        }
    } else {
        RefreshContents(image, image_id);
        if (!image.aliased_images.empty()) {
            SynchronizeAliases(image_id);
        }
    }
    if (is_modification) {
        if constexpr (requires { &Image::BindLayers; }) {
            if (True(image.flags & ImageFlagBits::SparseLayers)) {
                std::vector<u32> layers(static_cast<size_t>(image.info.resources.layers));
                std::iota(layers.begin(), layers.end(), 0U);
                // Layers over the image's memory cap stay unbacked (logged once).
                image.BindLayers(layers);
            }
        }
        if (True(image.flags & ImageFlagBits::UnwrittenSparse) &&
            False(image.flags & ImageFlagBits::Remapped)) {
            // The GPU renders into it: these writes are lost, later uses get a backed image.
            LOG_WARNING(HW_GPU, "GPU write into unwritten sparse image {:#x}; replacing it",
                        image.gpu_addr);
            Tegra::Nx2SparseMarkWritten(image.gpu_addr, image.guest_size_bytes);
            image.flags |= ImageFlagBits::CpuModified | ImageFlagBits::Remapped;
        }
        MarkModification(image);
    }
    if (!Nx2TexTouchSkip() || image.lru_tick < frame_tick) {
        lru_cache.Touch(image.lru_index, frame_tick);
        image.lru_tick = frame_tick;
    }
}

template <class P>
void TextureCache<P>::PrepareImageView(ImageViewId image_view_id, bool is_modification,
                                       bool invalidate) {
    if (!image_view_id) {
        return;
    }
    const ImageViewBase& image_view = slot_image_views[image_view_id];
    // Views of empty descriptors point at the null image: there is nothing to upload or track.
    if (image_view.IsBuffer() || image_view.image_id == NULL_IMAGE_ID) {
        return;
    }
    PrepareImage(image_view.image_id, is_modification, invalidate);
}

template <class P>
void TextureCache<P>::CopyImage(ImageId dst_id, ImageId src_id, std::vector<ImageCopy> copies) {
    Image& dst = slot_images[dst_id];
    Image& src = slot_images[src_id];
    if (dst.info.astc_opaque != src.info.astc_opaque) {
        // BC1 and BC3 blocks differ in size, so the host can't copy between them; both hold the
        // same guest data, which is uploaded from guest memory instead.
        return;
    }
    // As in BlitImage: land a parked deferred clear before the copy overwrites the image.
    runtime.FlushDeferredClear();
    const bool is_rescaled = True(src.flags & ImageFlagBits::Rescaled);
    if (is_rescaled) {
        ASSERT(True(dst.flags & ImageFlagBits::Rescaled));
        const bool both_2d{src.info.type == ImageType::e2D && dst.info.type == ImageType::e2D};
        const auto& resolution = Settings::values.resolution_info;
        for (auto& copy : copies) {
            copy.src_offset.x = resolution.ScaleUp(copy.src_offset.x);
            copy.dst_offset.x = resolution.ScaleUp(copy.dst_offset.x);
            copy.extent.width = resolution.ScaleUp(copy.extent.width);
            if (both_2d) {
                copy.src_offset.y = resolution.ScaleUp(copy.src_offset.y);
                copy.dst_offset.y = resolution.ScaleUp(copy.dst_offset.y);
                copy.extent.height = resolution.ScaleUp(copy.extent.height);
            }
        }
    }
    const auto dst_format_type = GetFormatType(dst.info.format);
    const auto src_format_type = GetFormatType(src.info.format);
    if (src_format_type == dst_format_type) {
        if constexpr (HAS_EMULATED_COPIES) {
            if (!runtime.CanImageBeCopied(dst, src)) {
                return runtime.EmulateCopyImage(dst, src, copies);
            }
        }
        return runtime.CopyImage(dst, src, copies);
    }
    UNIMPLEMENTED_IF(dst.info.type != ImageType::e2D);
    UNIMPLEMENTED_IF(src.info.type != ImageType::e2D);
    if (runtime.ShouldReinterpret(dst, src)) {
        return runtime.ReinterpretImage(dst, src, copies);
    }
    for (const ImageCopy& copy : copies) {
        UNIMPLEMENTED_IF(copy.dst_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_subresource.num_layers != 1);
        UNIMPLEMENTED_IF(copy.src_offset != Offset3D{});
        UNIMPLEMENTED_IF(copy.dst_offset != Offset3D{});

        const SubresourceBase dst_base{
            .level = copy.dst_subresource.base_level,
            .layer = copy.dst_subresource.base_layer,
        };
        const SubresourceBase src_base{
            .level = copy.src_subresource.base_level,
            .layer = copy.src_subresource.base_layer,
        };
        const SubresourceExtent dst_extent{.levels = 1, .layers = 1};
        const SubresourceExtent src_extent{.levels = 1, .layers = 1};
        const SubresourceRange dst_range{.base = dst_base, .extent = dst_extent};
        const SubresourceRange src_range{.base = src_base, .extent = src_extent};
        PixelFormat dst_format = dst.info.format;
        if (GetFormatType(src.info.format) == SurfaceType::DepthStencil &&
            GetFormatType(dst_format) == SurfaceType::ColorTexture &&
            BytesPerBlock(dst_format) == 4) {
            dst_format = PixelFormat::A8B8G8R8_UNORM;
        }
        const ImageViewInfo dst_view_info(ImageViewType::e2D, dst_format, dst_range);
        const ImageViewInfo src_view_info(ImageViewType::e2D, src.info.format, src_range);
        const auto [dst_framebuffer_id, dst_view_id] = RenderTargetFromImage(dst_id, dst_view_info);
        Framebuffer* const dst_framebuffer = &slot_framebuffers[dst_framebuffer_id];
        const ImageViewId src_view_id = FindOrEmplaceImageView(src_id, src_view_info);
        ImageView& dst_view = slot_image_views[dst_view_id];
        ImageView& src_view = slot_image_views[src_view_id];
        [[maybe_unused]] const Extent3D expected_size{
            .width = (std::min)(dst_view.size.width, src_view.size.width),
            .height = (std::min)(dst_view.size.height, src_view.size.height),
            .depth = (std::min)(dst_view.size.depth, src_view.size.depth),
        };
        const Extent3D scaled_extent = [is_rescaled, expected_size]() {
            if (!is_rescaled) {
                return expected_size;
            }
            const auto& resolution = Settings::values.resolution_info;
            return Extent3D{
                .width = resolution.ScaleUp(expected_size.width),
                .height = resolution.ScaleUp(expected_size.height),
                .depth = expected_size.depth,
            };
        }();
        UNIMPLEMENTED_IF(copy.extent != scaled_extent);

        runtime.ConvertImage(dst_framebuffer, dst_view, src_view);
    }
}

template <class P>
void TextureCache<P>::BindRenderTarget(ImageViewId* old_id, ImageViewId new_id) {
    if (*old_id == new_id) {
        return;
    }
    if (new_id) {
        const ImageViewBase& old_view = slot_image_views[new_id];
        if (True(old_view.flags & ImageViewFlagBits::PreemtiveDownload) &&
            False(slot_images[old_view.image_id].flags & (ImageFlagBits::Unbacked | ImageFlagBits::TrimmedLevels))) {
            const PendingDownload new_download{true, 0, old_view.image_id};
            uncommitted_downloads.emplace_back(new_download);
            if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
                NoteReactiveRtDownload(slot_images[old_view.image_id]);
            }
        }
    }
    *old_id = new_id;
}

template <class P>
void TextureCache<P>::AgeReadLatches() {
    const u64 cleared = read_latches.Age([this](ImageId image_id) {
        ImageBase& image = slot_images[image_id];
        if (!Nx2Reactive::Expired(frame_tick, image.nx2_last_cpu_read, read_latch_age)) {
            return false;
        }
        // Back to how a read found it: not forced_flushed (it was not pitch linear forced, or it
        // would not have latched), its views not downloaded at a render target bind.
        image.nx2_read_latched = false;
        image.info.forced_flushed = false;
        for (const ImageViewId view_id : image.image_view_ids) {
            slot_image_views[view_id].flags &= ~ImageViewFlagBits::PreemtiveDownload;
        }
        return true;
    });
    if (cleared != 0 && ::Common::Nx2Reactive::StatsEnabled()) {
        ::Common::Nx2Reactive::Add(::Common::Nx2Reactive::Counter::LatchImagesCleared, cleared);
    }
}

template <class P>
void TextureCache<P>::NoteReactiveRtDownload(ImageBase& image) {
    namespace Reactive = Common::Nx2Reactive;
    const bool latched = image.nx2_read_latched;
    Reactive::Add(latched ? Reactive::Counter::RtDownloadsLatched
                          : Reactive::Counter::RtDownloadsForced,
                  1);
    Reactive::Add(latched ? Reactive::Counter::RtDownloadBytesLatched
                          : Reactive::Counter::RtDownloadBytesForced,
                  image.unswizzled_size_bytes);
    if (!image.nx2_rt_download_logged) {
        image.nx2_rt_download_logged = true;
        if (Reactive::TakeImageLog()) {
            LOG_INFO(HW_GPU,
                     "nx2 reactive: render target download ({}): gpu {:#x} cpu {:#x}, {}x{}x{} "
                     "format {}, {} levels {} layers, {} bytes",
                     latched ? "latched by a CPU read" : "pitch linear", image.gpu_addr,
                     image.cpu_addr, image.info.size.width, image.info.size.height,
                     image.info.size.depth, image.info.format, image.info.resources.levels,
                     image.info.resources.layers, image.unswizzled_size_bytes);
        }
    }
}

template <class P>
std::pair<FramebufferId, ImageViewId> TextureCache<P>::RenderTargetFromImage(
    ImageId image_id, const ImageViewInfo& view_info) {
    const ImageViewId view_id = FindOrEmplaceImageView(image_id, view_info);
    const ImageBase& image = slot_images[image_id];
    const bool is_rescaled = True(image.flags & ImageFlagBits::Rescaled);
    const bool is_color = GetFormatType(image.info.format) == SurfaceType::ColorTexture;
    const ImageViewId color_view_id = is_color ? view_id : ImageViewId{};
    const ImageViewId depth_view_id = is_color ? ImageViewId{} : view_id;
    Extent3D extent = MipSize(image.info.size, view_info.range.base.level);
    if (is_rescaled) {
        const auto& resolution = Settings::values.resolution_info;
        extent.width = resolution.ScaleUp(extent.width);
        if (image.info.type == ImageType::e2D) {
            extent.height = resolution.ScaleUp(extent.height);
        }
    }
    const u32 num_samples = image.info.num_samples;
    const auto [samples_x, samples_y] = SamplesLog2(num_samples);
    const FramebufferId framebuffer_id = GetFramebufferId(RenderTargets{
        .color_buffer_ids = {color_view_id},
        .depth_buffer_id = depth_view_id,
        .size = {extent.width >> samples_x, extent.height >> samples_y},
        .is_rescaled = is_rescaled,
    });
    return {framebuffer_id, view_id};
}

template <class P>
bool TextureCache<P>::IsFullClear(ImageViewId id) {
    if (!id) {
        return true;
    }
    const ImageViewBase& image_view = slot_image_views[id];
    const ImageBase& image = slot_images[image_view.image_id];
    const Extent3D size = image_view.size;
    const auto& regs = maxwell3d->regs;
    const auto& scissor = regs.scissor_test[0];
    if (image.info.resources.levels > 1 || image.info.resources.layers > 1) {
        // Images with multiple resources can't be cleared in a single call
        return false;
    }
    if (regs.clear_control.use_scissor == 0) {
        // If scissor testing is disabled, the clear is always full
        return true;
    }
    // Make sure the clear covers all texels in the subresource
    return scissor.min_x == 0 && scissor.min_y == 0 && scissor.max_x >= size.width &&
           scissor.max_y >= size.height;
}

template <class P>
void TextureCache<P>::CreateChannel(struct Tegra::Control::ChannelState& channel) {
    VideoCommon::ChannelSetupCaches<TextureCacheChannelInfo>::CreateChannel(channel);
    const auto it = channel_map.find(channel.bind_id);
    auto* this_state = &channel_storage[it->second];
    const auto& this_as_ref = address_spaces[channel.memory_manager->GetID()];
    this_state->gpu_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2];
    this_state->sparse_page_table = &gpu_page_table_storage[this_as_ref.storage_id * 2 + 1];
}

/// Bind a channel for execution.
template <class P>
void TextureCache<P>::OnGPUASRegister([[maybe_unused]] size_t map_id) {
    gpu_page_table_storage.emplace_back();
    gpu_page_table_storage.emplace_back();
}

} // namespace VideoCommon
