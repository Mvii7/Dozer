// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstdlib>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "common/container/unordered_map.h"
#include <boost/container/static_vector.hpp>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/spin_recursive_mutex.h"
#include "common/div_ceil.h"
#include "common/literals.h"
#include "common/lru_cache.h"
#include "common/range_sets.h"
#include "common/scope_exit.h"
#include "common/nx2_switch.h"
#include "common/settings.h"
#include "common/slot_vector.h"
#include "video_core/buffer_cache/buffer_base.h"
#include "video_core/buffer_cache/nx2_draw_memo.h"
#include "video_core/buffer_cache/storage_descriptor.h"
#include "video_core/buffer_cache/tracked_write_stamps.h"
#include "video_core/buffer_cache/usage_tracker.h"
#include "video_core/buffer_cache/virtual_range_cache.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/nx2.h"
#include "video_core/rasterizer_download_area.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/nx2_reactive_flush.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/types.h"

namespace Shader {
struct StorageBufferDescriptor;
}

namespace VideoCommon {

/// A 0/1/2 switch (unset or another value: 1), refreshed on Common::Nx2Switch::Generation().
inline int ReadNx2Mode(Common::Nx2Switch::Cache<s8>& mode, const char* name) {
    return Common::Nx2Switch::Mode012Cached(mode, name);
}
// EDEN_NX2_VERTEX_SKIP (BufferCache::VertexSkipEnabled) and EDEN_NX2_SYNC_MEMO (SynchronizeBuffer):
// per-draw queries, read through ReadNx2Mode.
inline bool Nx2VertexSkip() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_VERTEX_SKIP") != 0;
}
/// EDEN_NX2_SYNC_MEMO=0 synchronizes every range as before.
inline bool Nx2SyncMemo() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_SYNC_MEMO") != 0;
}
/// EDEN_NX2_SYNC_SETS (with EDEN_NX2_SYNC_MEMO): ranges are remembered as the 4 KiB pages they
/// left clean, four to a set (SyncMemoSets). =0 the direct-mapped byte ranges as before; =2 still
/// walks a remembered range and reports any upload found there (as EDEN_NX2_SYNC_SKIP=2).
inline int Nx2SyncSets() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_SYNC_SETS");
}
/// EDEN_NX2_SSBO_FAST: a storage buffer binding's layout size from a remembered run of one page
/// kind (LayoutRunMemo), its device address from the aligned one's when both lie on one 4 KiB
/// page, and no multi-range query for a range within one 4 KiB page (one segment at most). =0
/// as before; =2 also does each the old way and logs any difference ("EDEN_NX2_SSBO_FAST: ...").
inline int Nx2SsboFast() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_SSBO_FAST");
}
/// Storage buffer sizing made for The Duskbloods network test, on for it in core/nx2_game_defaults.h
/// (StorageRules). EDEN_NX2_SSBO_CBUF0_SIZE: the word after a storage buffer's address is its size
/// only in constant buffer 0 (the game's 0x3f810000 word made a new 1 GiB buffer every few draws).
inline bool Nx2SsboCbuf0Size() {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_SSBO_CBUF0_SIZE");
        return value != nullptr && value[0] != '0';
    });
}
/// EDEN_NX2_SSBO_NATIVE_BARE: a native program's pointer binds up to 8 MiB, stopping at its device
/// range, and a size word only extends a compute or NVN slot binding (from Lichii).
inline bool Nx2SsboNativeBare() {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_SSBO_NATIVE_BARE");
        return value != nullptr && value[0] != '0';
    });
}
/// EDEN_NX2_WRITE_MARK=0: with EDEN_NX2_TABLE_TRACKING, a dispatch marks each storage buffer it
/// writes GPU-written in full again, not only what its stores can reach (StorageWriteMark).
inline bool Nx2WriteMark() {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_WRITE_MARK");
}
/// EDEN_NX2_TABLE_REACH=0: a read-only pointer read from a table (EDEN_NX2_TABLE_TRACKING) is
/// capped as other bindings instead of bound to the end of its device range.
inline bool Nx2TableReach() {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_TABLE_REACH");
}
/// EDEN_NX2_GPU_WRITTEN_FILTER: the GPU-written ranges and the download range sets answer queries
/// far from their ranges from a summary instead of their trees (SummarizedRangeSet: hull, and for
/// gpu_modified_ranges a 4 KiB page bitmap). =0 as before; =2 also asks the trees and counts any
/// disagreement (the "GPU-written ranges" line, every 2^20 queries, shows it).
inline int Nx2GpuWrittenFilter() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_GPU_WRITTEN_FILTER");
}
/// EDEN_NX2_UNIFORM_SYNC_SKIP: EDEN_NX2_LIGHT_SYNC_SKIP for the uniform way's light draws too
/// (GraphicsPipeline::ConfigureUniforms; same anchor chain, frame and epoch guard). =0 as before;
/// =2 synchronizes the streams it would skip and logs any that uploaded.
/// EDEN_NX2_UBO_KEEP: a uniform buffer bound to the same stage slot and range as the slot's last
/// bind takes that bind's slice again without reading guest memory while nothing could have
/// changed the range (Common::Nx2SyncSerial, BufferCache::uniform_write_log). =0 as before; =2
/// reads and compares anyway, binds as before and logs any range that changed.
inline int Nx2UniformKeep() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_UBO_KEEP");
}
/// EDEN_NX2_UBO_STREAM: Switch 2 titles always stream small uniform buffers the GPU has not
/// written. =0: TickFrame binds them from the buffer cache while at least 98% of a channel's
/// binds hit it, which no binds at all counts as. It rarely sees the channel that draws, so a
/// wrong choice can last: each guest write to one uploads its pages and tracks them again.
inline bool Nx2UniformStream() {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_UBO_STREAM");
}
inline int Nx2UniformSyncSkip() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_UNIFORM_SYNC_SKIP");
}
/// EDEN_NX2_STORAGE_KEEP: UpdateStorageBuffers leaves a stage whose storage bindings are as it
/// resolved them last (no bind or unbind since, page_table, the GPU mappings and the address space
/// unchanged, no binding over several segments): FindBuffer would return the same buffers and
/// ResolveMultiRangeStorage no segments again. =0 as before; =2 resolves anyway and logs a
/// binding that resolved differently.
inline int Nx2StorageKeep() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_STORAGE_KEEP");
}
/// EDEN_NX2_UBO_BIND_SKIP (elBart0 0015): BindGraphicsUniformBuffer keeps a binding resolved to
/// the same device address and size whose buffer FindBuffer would return again, instead of
/// clearing it for UpdateUniformBuffers to find; an unmapped address binds NULL_BINDING. =0 as
/// before; =2 only counts them ("Uniform buffer binds" line, every 2^22 binds).
inline int Nx2UboBindSkip() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_UBO_BIND_SKIP");
}
/// EDEN_NX2_INLINE_FIX (Duck912 4a6b890171): the inline index buffer, when it grows or the
/// collector takes it, is deleted as any other buffer (DeleteBuffer: unregistered from page_table
/// and the LRU list, destroyed after the GPU is done with it). =0 erases its slot as before, which
/// left page_table entries and an LRU item naming a freed slot and destroyed the buffer at once.
inline bool Nx2InlineFix() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_INLINE_FIX") != 0;
}
/// EDEN_NX2_VERTEX_FAST=0: UpdateVertexBuffer tests page_table on every memo hit and keeps no
/// per-stream memo, and vertex slots are reached through VertexBufferSlot's index check, as before.
inline bool Nx2VertexFast() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_VERTEX_FAST") != 0;
}
/// EDEN_NX2_VERTEX_CLEAN (with EDEN_NX2_VERTEX_SKIP): a stream its registers disable (enable bit
/// clear or an empty range) is resolved to NULL_BINDING once and its VertexBuffer<n> flag cleared.
/// BindHostVertexBuffers visits enabled streams only, so that flag was never cleared before and
/// every draw with Dirty::VertexBuffers set resolved each disabled stream again (~18 of 32 a draw
/// in title 4). Those registers are in the stream's dirty block (dirty_flags.cpp), so writing any
/// of them sets the flag again; InvalidateCommandBufferState does too.
/// =0 as before; =2 also checks, each time the streams are resolved again, that no cleaned stream
/// got enabled without its flag (logs "EDEN_NX2_VERTEX_CLEAN: stream N enabled without its dirty
/// flag", first 16, and resolves it).
inline int Nx2VertexClean() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_VERTEX_CLEAN");
}
/// EDEN_NX2_LIGHT_SYNC_SKIP: in a plain light draw (RasterizerVulkan::TryLightDraw: nothing but
/// stream/index/draw registers changed, no memory changed but same-byte constant buffer writes,
/// same frame) an enabled stream whose flag is clean keeps the binding the draw before
/// synchronized and touched; BindHostVertexBuffers skips its TouchBuffer and SynchronizeBuffer
/// while no CPU-modified or untracked page can have appeared in the stream's range since its
/// last synchronization there (vertex_synced_epoch, MemoryTracker::UnsetSince), and does both as
/// before otherwise. =0 as before; =2 synchronizes the streams it would skip anyway and logs any
/// that uploaded ("EDEN_NX2_LIGHT_SYNC_SKIP: clean stream N of a plain light draw uploaded"; none
/// expected).
inline int Nx2LightSyncSkip() {
    static Common::Nx2Switch::Cache<s8> mode;
    return ReadNx2Mode(mode, "EDEN_NX2_LIGHT_SYNC_SKIP");
}

using BufferId = Common::SlotId;

using VideoCore::Surface::PixelFormat;
using namespace Common::Literals;

#ifdef __APPLE__
constexpr u32 NUM_VERTEX_BUFFERS = 16;
#else
constexpr u32 NUM_VERTEX_BUFFERS = 32;
#endif
constexpr u32 NUM_TRANSFORM_FEEDBACK_BUFFERS = 4;
constexpr u32 NUM_GRAPHICS_UNIFORM_BUFFERS = 18;
constexpr u32 NUM_COMPUTE_UNIFORM_BUFFERS = 8;
// Native compute shaders bind up to 18 global memory ranges; the enable masks are 32 bits wide.
constexpr u32 NUM_STORAGE_BUFFERS = 32;
constexpr u32 NUM_TEXTURE_BUFFERS = 32;
constexpr u32 NUM_STAGES = 5;

static_assert(NUM_GRAPHICS_UNIFORM_BUFFERS <= 32, "fast bitmask must fit u32");

using UniformBufferSizes = std::array<std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>;
using ComputeUniformBufferSizes = std::array<u32, NUM_COMPUTE_UNIFORM_BUFFERS>;

enum class ObtainBufferSynchronize : u32 {
    NoSynchronize = 0,
    FullSynchronize = 1,
    SynchronizeNoDirty = 2,
};

enum class ObtainBufferOperation : u32 {
    DoNothing = 0,
    MarkAsWritten = 1,
    DiscardWrite = 2,
    MarkQuery = 3,
};

static constexpr BufferId NULL_BUFFER_ID{0};
static constexpr u32 DEFAULT_SKIP_CACHE_SIZE = static_cast<u32>(4_KiB);

struct Binding {
    DAddr device_addr{};
    GPUVAddr gpu_addr{};
    u32 size{};
    BufferId buffer_id;
    u32 segment_first{};
    u32 segment_count{};
};

struct MultiRangeSegment {
    BufferId buffer_id;
    DAddr device_addr{};
    u32 size{};
};

struct TextureBufferBinding : Binding {
    PixelFormat format;
};

static constexpr Binding NULL_BINDING{
    .device_addr = 0,
    .size = 0,
    .buffer_id = NULL_BUFFER_ID,
};

template <typename Buffer>
struct HostBindings {
    boost::container::static_vector<Buffer*, NUM_VERTEX_BUFFERS> buffers;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> offsets;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> sizes;
    boost::container::static_vector<u64, NUM_VERTEX_BUFFERS> strides;
    u32 min_index{NUM_VERTEX_BUFFERS};
    u32 max_index{0};
};

class BufferCacheChannelInfo : public ChannelInfo {
public:
    BufferCacheChannelInfo() = delete;
    BufferCacheChannelInfo(Tegra::Control::ChannelState& state) noexcept : ChannelInfo(state) {}
    BufferCacheChannelInfo(const BufferCacheChannelInfo& state) = delete;
    BufferCacheChannelInfo& operator=(const BufferCacheChannelInfo&) = delete;

    Binding index_buffer;
    std::array<Binding, NUM_VERTEX_BUFFERS> vertex_buffers;
    std::array<std::array<Binding, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES> uniform_buffers;
    std::array<std::array<Binding, NUM_STORAGE_BUFFERS>, NUM_STAGES> storage_buffers;
    std::array<std::array<TextureBufferBinding, NUM_TEXTURE_BUFFERS>, NUM_STAGES> texture_buffers;
    std::array<Binding, NUM_TRANSFORM_FEEDBACK_BUFFERS> transform_feedback_buffers;
    Binding count_buffer_binding;
    Binding indirect_buffer_binding;

    std::array<Binding, NUM_COMPUTE_UNIFORM_BUFFERS> compute_uniform_buffers;
    std::array<Binding, NUM_STORAGE_BUFFERS> compute_storage_buffers;
    /// How much of each binding, from its start, the dispatch marks GPU-written (StorageWriteMark)
    std::array<u32, NUM_STORAGE_BUFFERS> compute_storage_write_marks{};
    std::array<TextureBufferBinding, NUM_TEXTURE_BUFFERS> compute_texture_buffers;

    std::array<u32, NUM_STAGES> enabled_uniform_buffer_masks{};
    u32 enabled_compute_uniform_buffer_mask = 0;
    u32 fast_compute_uniform_buffers = 0;

    const UniformBufferSizes* uniform_buffer_sizes{};
    const ComputeUniformBufferSizes* compute_uniform_buffer_sizes{};

    std::array<u32, NUM_STAGES> enabled_storage_buffers{};
    std::array<u32, NUM_STAGES> written_storage_buffers{};
    u32 enabled_compute_storage_buffers = 0;
    u32 written_compute_storage_buffers = 0;

    u32 total_graphics_storage_buffers = 0;
    u32 total_compute_storage_buffers = 0;

    std::array<u32, NUM_STAGES> enabled_texture_buffers{};
    std::array<u32, NUM_STAGES> written_texture_buffers{};
    std::array<u32, NUM_STAGES> image_texture_buffers{};
    u32 enabled_compute_texture_buffers = 0;
    u32 written_compute_texture_buffers = 0;
    u32 image_compute_texture_buffers = 0;

    std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS> uniform_cache_hits{};
    std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS> uniform_cache_shots{};

    u32 uniform_buffer_skip_cache_size = DEFAULT_SKIP_CACHE_SIZE;

    bool has_deleted_buffers = false;

    /// EDEN_NX2_STORAGE_KEEP: what each stage's storage bindings were last resolved under.
    struct StorageResolved {
        u64 layout_epoch;
        u64 map_epoch;
        size_t owner;
        bool valid;
    };
    std::array<StorageResolved, NUM_STAGES> storage_resolved{};

    std::array<u32, NUM_STAGES> dirty_uniform_buffers{};
    std::array<u32, NUM_STAGES> fast_bound_uniform_buffers{};
    std::array<std::array<u32, NUM_GRAPHICS_UNIFORM_BUFFERS>, NUM_STAGES>
        uniform_buffer_binding_sizes{};
};

template <class P>
class BufferCache : public VideoCommon::ChannelSetupCaches<BufferCacheChannelInfo> {
    // Page size for caching purposes.
    // This is unrelated to the CPU page size and it can be changed as it seems optimal.
#ifdef YUZU_LEGACY
    static constexpr u32 CACHING_PAGEBITS = 12;
#else
    static constexpr u32 CACHING_PAGEBITS = 16;
#endif
    static constexpr u64 CACHING_PAGESIZE = u64{1} << CACHING_PAGEBITS;

    static constexpr bool IS_OPENGL = P::IS_OPENGL;
    static constexpr bool HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS =
        P::HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS;
    static constexpr bool HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT =
        P::HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT;
    static constexpr bool NEEDS_BIND_UNIFORM_INDEX = P::NEEDS_BIND_UNIFORM_INDEX;
    static constexpr bool NEEDS_BIND_STORAGE_INDEX = P::NEEDS_BIND_STORAGE_INDEX;
    static constexpr bool USE_MEMORY_MAPS = P::USE_MEMORY_MAPS;
    static constexpr bool SEPARATE_IMAGE_BUFFERS_BINDINGS = P::SEPARATE_IMAGE_BUFFER_BINDINGS;
    static constexpr bool USE_MEMORY_MAPS_FOR_UPLOADS = P::USE_MEMORY_MAPS_FOR_UPLOADS;

#ifdef YUZU_LEGACY
    static constexpr s64 TARGET_THRESHOLD = 3_GiB;
#else
    static constexpr s64 TARGET_THRESHOLD = 4_GiB;
#endif

    static constexpr s64 DEFAULT_EXPECTED_MEMORY = 512_MiB;
    static constexpr s64 DEFAULT_CRITICAL_MEMORY = 1_GiB;
    static constexpr u64 CollectBytes = 1_GiB; ///< Native tiling: the buffers' size to collect at

    // Debug Flags.

    static constexpr bool DISABLE_DOWNLOADS = true;

    using Maxwell = Tegra::Engines::Maxwell3D::Regs;

    using Runtime = typename P::Runtime;
    using Buffer = typename P::Buffer;
    using Async_Buffer = typename P::Async_Buffer;
    using MemoryTracker = typename P::MemoryTracker;

    struct OverlapResult {
        boost::container::small_vector<BufferId, 16> ids;
        /// Large buffers that only touch the range: deleted, not joined
        boost::container::small_vector<BufferId, 2> cut;
        DAddr begin;
        DAddr end;
        bool has_stream_leap = false;
    };

public:
    explicit BufferCache(Tegra::MaxwellDeviceMemoryManager& device_memory_, Runtime& runtime_);

    ~BufferCache();

    void TickFrame();

    /// Whether TickFrame may collect buffers, downloading what the GPU wrote in them.
    [[nodiscard]] bool TickMayCollect() const {
        const bool native_tiling = gpu_memory != nullptr && gpu_memory->UsesNativeTiling();
        return !native_tiling || buffer_bytes >= CollectBytes;
    }

    bool BindMultiRangeStorage(const Binding& binding, bool is_written,
                               std::span<const MultiRangeSegment> pool);

    void ResolveMultiRangeStorage(Binding& binding, bool is_written,
                                  std::vector<MultiRangeSegment>& pool);

    void UnmapGPUMemory(size_t as_id, GPUVAddr gpu_addr, size_t size);

    /// `engine_write`: the GPU's own engines wrote it (inline constant buffer data,
    /// MemoryManager::FlushCaching), not the guest CPU.
    void WriteMemory(DAddr device_addr, u64 size, bool engine_write = false);

    /// WriteMemory for each range, in order (the pre-draw invalidation of engine writes).
    void WriteMemoryRanges(std::span<const std::pair<DAddr, std::size_t>> ranges);

    void CachedWriteMemory(DAddr device_addr, u64 size);

    bool OnCPUWrite(DAddr device_addr, u64 size);

    void DownloadMemory(DAddr device_addr, u64 size);

    /// EDEN_NX2_ASYNC_READBACK: DownloadMemory for a guest CPU read, on the GPU thread, without
    /// waiting for the host GPU. Returns where the read's bytes are (the tick to wait for and the
    /// newest download the read lands), nothing once guest memory is up to date there. The bytes
    /// stay GPU-modified until FinishReadDownloads writes them.
    std::optional<VideoCore::ReadPoint> DownloadMemoryForRead(DAddr device_addr, u64 size,
                                                             bool staged_submit = false);

    /// Waits for a tick DownloadMemoryForRead returned, on any thread without the lock.
    void WaitForReadDownload(u64 tick) {
        if constexpr (!IS_OPENGL && USE_MEMORY_MAPS) {
            runtime.WaitForRead(tick);
        }
    }

    /// Writes the read downloads over the range (up to max_seq), and those before them, to guest
    /// memory. `lock` (the caller's, of `mutex`) is let go while waiting for the host GPU; without
    /// it the wait holds the lock. A Gpu landing submits what is not submitted yet; a Writer one
    /// takes its bytes out of those instead.
    void FinishReadDownloads(DAddr device_addr, u64 size, VideoCommon::Nx2AsyncReadback::Landing who,
                             std::unique_lock<Common::SpinRecursiveMutex>* lock = nullptr,
                             u64 max_seq = ~u64{0});

    /// A GPU write the cache doesn't record (a query result copy, QueryCacheRuntime::SyncValues;
    /// guest memory gets the value when the query cache writes it): read downloads taken before
    /// it no longer bring the newest bytes, nor are early-landed ones the GPU's any more.
    void OutdateReadDownloads(DAddr device_addr, u64 size) {
        if (!read_downloads.empty()) [[unlikely]] {
            for (ReadDownload& download : read_downloads) {
                download.clean_ranges.Subtract(device_addr, size);
            }
            read_download_ranges.Subtract(device_addr, size);
        }
        if (!early_landed_ranges.Empty()) [[unlikely]] {
            early_landed_ranges.Subtract(device_addr, size);
        }
    }

    /// A stage that cannot take the cache lock publishes the guest bytes it will
    /// replace, just as a CPU writer publishes its write before awaiting a landing.
    void PreserveStageWrite(DAddr device_addr, u64 size) {
        {
            std::scoped_lock lock{stage_writes_mutex};
            stage_writes.Add(device_addr, size);
        }
        VideoCore::DownloadLanding::Await(device_addr, size);
    }

    /// A write to guest memory from the GPU's side, after FinishReadDownloads landed what was
    /// under it.
    void NoteGpuSideWrite(DAddr device_addr, u64 size) {
        NoteGuestChange(device_addr, size);
    }

    /// EDEN_NX2_ASYNC_READBACK=2: early downloads brought bytes here no write changed since (a
    /// read of them is flushed, to be checked).
    [[nodiscard]] bool EarlyLandedIn(DAddr device_addr, u64 size) const {
        return early_landed_ranges.Intersects(device_addr, size);
    }

    /// EDEN_NX2_EARLY_DOWNLOADS: a guest CPU read of [begin, end) (GetFlushArea), which found
    /// GPU writes there or not.
    void NoteCpuReadBack(DAddr begin, DAddr end, bool gpu_modified) {
        NoteReadBack(begin, end, gpu_modified);
    }

    /// EDEN_NX2_ASYNC_READBACK=2: compares guest memory with the checks of the reads up to seq
    /// over the range, once their downloads landed.
    void CompareReadChecks(DAddr device_addr, u64 size, u64 seq);

    /// EDEN_NX2_EARLY_DOWNLOADS: records the early downloads due and lands those the host GPU
    /// ran (after a dispatch, at fences and frames). dispatch: EDEN_NX2_EARLY_SUBMIT may submit.
    void NoteReadBackPoint(bool dispatch = false);

    void NoteListRead(DAddr page) {
        NoteReadBack(page, page + Core::DEVICE_PAGESIZE, true, true);
    }
    [[nodiscard]] bool ListDownloadDue() const {
        return list_download_due;
    }

    /// Lands read downloads the host GPU has already finished (non-blocking).
    void WriteRunReadDownloads(
        VideoCommon::Nx2AsyncReadback::Landing who = VideoCommon::Nx2AsyncReadback::Landing::Gpu);

    /// Returns the newest covering ReadPoint if already-submitted read downloads cover all
    /// GPU-modified bytes in [device_addr, device_addr + size).
    [[nodiscard]] std::optional<VideoCore::ReadPoint> FindSubmittedReadDownload(
        DAddr device_addr, u64 size) const;

    std::optional<VideoCore::RasterizerDownloadArea> GetFlushArea(DAddr device_addr, u64 size);

    bool InlineMemory(DAddr dest_address, size_t copy_size, std::span<const u8> inlined_buffer);

    /// EDEN_NX2_RESET_BATCH: uploads gathered by InlineMemoryBatched and not recorded yet, all
    /// into one buffer, each after the previous one's end.
    struct InlineBatch {
        static constexpr size_t MaxBytes = 256 * 1024;
        BufferId buffer_id{};
        bool can_reorder{}; ///< Every copy's CanReorderUpload answer (all the same)
        std::vector<BufferCopy> copies; ///< src_offset: where the copy's bytes start in `bytes`
        std::vector<u8> bytes;
    };

    /// InlineMemory with the upload's copy left in `batch` (FlushInlineBatch records it).
    bool InlineMemoryBatched(DAddr dest_address, size_t copy_size,
                             std::span<const u8> inlined_buffer, InlineBatch& batch);

    /// Records the uploads gathered in `batch`: one staging buffer, one copy command between
    /// the two barriers. Returns whether there were any.
    bool FlushInlineBatch(InlineBatch& batch);

    void BindGraphicsUniformBuffer(size_t stage, u32 index, GPUVAddr gpu_addr, u32 size);

    void DisableGraphicsUniformBuffer(size_t stage, u32 index);

    void UpdateGraphicsBuffers(bool is_indexed);

    /// EDEN_NX2_LIGHT_DRAW: updates the index, vertex and indirect buffers only, what a draw
    /// that changed nothing else needs. Returns false when a buffer was deleted on the way (the
    /// other bindings may have named it): the draw then needs the full setup.
    [[nodiscard]] bool UpdateGeometryBuffers(bool is_indexed);

    void UpdateComputeBuffers();

    void BindHostGeometryBuffers(bool is_indexed);

    /// Binds them again when a submission since `bound_tick` dropped them.
    void RebindHostGeometryBuffersIfSubmitted(bool is_indexed, u64 bound_tick);

    void BindHostStageBuffers(size_t stage);

    void BindHostComputeBuffers();

    void SetUniformBuffersState(const std::array<u32, NUM_STAGES>& mask,
                                const UniformBufferSizes* sizes);

    void SetComputeUniformBufferState(u32 mask, const ComputeUniformBufferSizes* sizes);

    void UnbindGraphicsStorageBuffers(size_t stage);

    bool BindGraphicsStorageBuffer(size_t stage, size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                   bool is_written, u32 indirect_offset = ~0U,
                                   u32 indirect_offset2 = ~0U, u32* capture = nullptr);

    void UnbindGraphicsTextureBuffers(size_t stage);

    void BindGraphicsTextureBuffer(size_t stage, size_t tbo_index, GPUVAddr gpu_addr, u32 size,
                                   PixelFormat format, bool is_written, bool is_image);

    void BindComputeStorageBuffers(std::span<const Shader::StorageBufferDescriptor> descriptors,
                                   const ComputeStorageLayout& layout);

    void UnbindComputeStorageBuffers();

    void BindComputeStorageBuffer(size_t ssbo_index, u32 cbuf_index, u32 cbuf_offset,
                                  bool is_written, u32 indirect_offset = ~0U,
                                  u32 indirect_offset2 = ~0U);

    /// The binding BindComputeStorageBuffer made at ssbo_index (for traces)
    [[nodiscard]] const Binding& ComputeStorageBufferBinding(size_t ssbo_index) const {
        return channel_state->compute_storage_buffers[ssbo_index];
    }

    void UnbindComputeTextureBuffers();

    void BindComputeTextureBuffer(size_t tbo_index, GPUVAddr gpu_addr, u32 size, PixelFormat format,
                                  bool is_written, bool is_image);

    [[nodiscard]] std::pair<Buffer*, u32> ObtainBuffer(GPUVAddr gpu_addr, u32 size,
                                                       ObtainBufferSynchronize sync_info,
                                                       ObtainBufferOperation post_op);

    [[nodiscard]] std::pair<Buffer*, u32> ObtainCPUBuffer(DAddr gpu_addr, u32 size,
                                                          ObtainBufferSynchronize sync_info,
                                                          ObtainBufferOperation post_op);

    /// Profiling: the buffer of vertex stream `index`'s current binding (32: the index buffer).
    [[nodiscard]] BufferId BoundGeometryBuffer(u32 index) const noexcept {
        if (index == 32) {
            return channel_state->index_buffer.buffer_id;
        }
        return index < NUM_VERTEX_BUFFERS ? channel_state->vertex_buffers[index].buffer_id
                                          : NULL_BUFFER_ID;
    }

    void FlushCachedWrites();

    /// Return true when there are uncommitted buffers to be downloaded
    [[nodiscard]] bool HasUncommittedFlushes() const noexcept;

    void AccumulateFlushes();

    /// Return true when the caller should wait for async downloads
    [[nodiscard]] bool ShouldWaitAsyncFlushes() const noexcept;

    /// Commit asynchronous downloads
    void CommitAsyncFlushes();
    void CommitAsyncFlushesHigh();

    /// Pop asynchronous downloads
    void PopAsyncFlushes();
    /// Pops up to `count` committed async buffer flushes in one pass under buffer_cache.mutex,
    /// coalescing sync-serial/epoch bumps and returning whether copy-back waiters should be
    /// notified after the caller releases buffer_cache.mutex.
    [[nodiscard]] bool PopAsyncFlushesBatch(size_t count);
    void NotifyCopyBackWaiters() {
        copy_back_cv.notify_all();
    }
    void PopAsyncBuffers();

    bool DMACopy(GPUVAddr src_address, GPUVAddr dest_address, u64 amount);

    bool DMAClear(GPUVAddr src_address, u64 amount, u32 value);

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(DAddr addr, size_t size);

    /// Whether all of [addr, addr + size) holds GPU writes.
    [[nodiscard]] bool IsRegionFullyGpuModified(DAddr addr, size_t size) const;

    /// CPU-read pages last read within `age` frames.
    [[nodiscard]] u64 CpuReadPagesWithin(u64 age) const {
        return read_page_ages.CountWithin(frame_tick, age);
    }

    /// Whether every buffer the bound compute program writes already holds GPU writes in full
    /// (after UpdateComputeBuffers, before BindHostComputeBuffers marks them written).
    [[nodiscard]] bool ComputeWritesHoldGpuData() const;

    /// The guest CPU reads [addr, addr + size) (pages its reads are tracked on): without
    /// AsyncBufferDownloads, GPU writes there are still copied back at fences from now on.
    /// Returns whether part of it was not noted before.
    bool NoteCpuRead(DAddr addr, size_t size);

    /// Refreshes read_page_ages for pages already in cpu_read_ranges (so pages served by a
    /// batched read-back stay hot and do not expire while actively read).
    void RefreshCpuReadAge(DAddr addr, size_t size) {
        if (EffectiveReadLatchAge() == 0) {
            return;
        }
        cpu_read_ranges.ForEachInRange(addr, size, [this](DAddr start, DAddr end) {
            read_page_ages.Note(start, end - start, frame_tick);
        });
    }

    /// Read traps (ZendNevs): with reactive flushing off, GPU writes the CPU has not read yet are
    /// trapped instead (QueueDownload), and a trapped read flushes them (GetFlushArea in the
    /// rasterizer). EDEN_NX2_READ_TRAPS=0 turns them off.
    [[nodiscard]] bool ReadTrapsActive() const {
        return !Common::Nx2Reactive::ReadTrapsDisabled() &&
               !Settings::values.use_reactive_flushing.GetValue() && !AsyncBufferDownloads();
    }

    /// Lock-free software read traps when reactive flushing is enabled: filters cached CPU reads
    /// to GPU-written pages without VirtualProtect syscalls or hardware page faults.
    [[nodiscard]] bool SoftwareReadTrapsActive() const {
        return Common::Nx2Reactive::SoftwareReadTrapsEnabled(
            Settings::values.use_reactive_flushing.GetValue(),
            Settings::values.cpu_backend.GetValue() == Settings::CpuBackend::Nce);
    }

    /// Optional Switch 2 experiment: skip eager fence copy-backs under software read traps and
    /// flush GPU-written buffer pages on demand via async read-back (EDEN_NX2_SW_TRAP_COPYBACK=0
    /// enables skipping; default keeps fence copy-backs on to avoid synchronous CPU reader stalls).
    [[nodiscard]] bool SkipFenceCopyBackForSwTraps() const {
        static const bool skip_copyback = [] {
            const char* value = std::getenv("EDEN_NX2_SW_TRAP_COPYBACK");
            return value != nullptr && value[0] == '0';
        }();
        return skip_copyback && SoftwareReadTrapsActive() && !AsyncBufferDownloads() &&
               Tegra::g_nx2_ampere.load(std::memory_order_relaxed);
    }

    /// EDEN_NX2_RX_COALESCE: a fence leaves the copies back pending so far for a later one; they
    /// are kept apart, so reads that fetch them count (NoteDeferredRead).
    void DeferCopyBacks();

    /// Reads that fetched data a fence held back, since the last call.
    [[nodiscard]] u64 TakeDeferredReads() noexcept {
        return std::exchange(deferred_reads, 0);
    }

    /// The guest CPU read these pages, which used up their read traps: the next GPU write here
    /// arms them again, so a read after it flushes instead of finding data the fences have not
    /// copied back yet. EDEN_NX2_TRAP_REARM=0: they stay unarmed after their first read.
    void ForgetReadTraps(DAddr device_addr, u64 size) {
        CheckTrapSetLock("ForgetReadTraps");
        if (Nx2Reactive::TrapRearm()) {
            read_trapped_ranges.Subtract(device_addr, size);
            ++written_state_epoch;
        }
    }

    /// A read trap found GPU writes here not in guest memory yet. When all of them are in copies
    /// back already committed at a fence, waits for the fence thread to land them instead of a
    /// sync flush (EDEN_NX2_COPYBACK_WAIT=0: never). Returns whether none is left; `timed_out`:
    /// whether it gave up after `timeout` with copies still on their way.
    bool WaitForCopyBack(std::unique_lock<Common::SpinRecursiveMutex>& lock, DAddr addr,
                         u64 size,
                         std::chrono::microseconds timeout = std::chrono::milliseconds{8},
                         bool* timed_out = nullptr);

    /// 4 KiB pages in the CPU-read ranges (EDEN_NX2_REACTIVE_STATS; walks them).
    [[nodiscard]] u64 CpuReadPages() const;

    /// Return true when a region is registered on the cache
    [[nodiscard]] bool IsRegionRegistered(DAddr addr, size_t size);

    /// Return true when a CPU region is modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(DAddr addr, size_t size);

    void SetDrawIndirect(
        const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* current_draw_indirect_) {
        current_draw_indirect = current_draw_indirect_;
    }

    /// Whether a draw or dispatch has written buffers (MarkWrittenBuffer) since the last call:
    /// an indirect draw must then wait for those writes before it reads its arguments.
    [[nodiscard]] bool TakeIndirectBarrier() {
        return std::exchange(written_since_indirect, false);
    }

    [[nodiscard]] std::pair<Buffer*, u32> GetDrawIndirectCount();

    /// The vertex streams BindHostVertexBuffers binds (a non-null binding of non-zero size): back
    /// stages, cut c, the geometry mirror's live streams (DrawToC::vertex_live).
    [[nodiscard]] u32 EnabledVertexBuffersMask() const noexcept {
        return enabled_vertex_buffers_mask;
    }

    /// Back stages, cut c (geo-markusage-1): marks every enabled vertex stream's range used, for
    /// each draw packet of B's. BindHostVertexBuffers marks only the streams it binds again (dirty
    /// ones); B does not see the command buffer C records into, so a stream bound in an older one
    /// would go unmarked there once TickFrame reset its buffer's marks, and an upload to it could
    /// be moved ahead of the draws that read it (CanReorderUpload). A stream whose range its
    /// buffer tracked in the tracker's current generation (vertex_usage_marks) is only stamped:
    /// TickFrame's reset starts a new generation, the next packet tracks it again.
    void MarkVertexStreamsUsed();

    /// Marks a vertex stream's range used, unless its buffer tracked it already
    /// (vertex_usage_marks): then it is only stamped. Returns whether it was only stamped.
    bool MarkVertexStreamUsed(u32 index, Buffer& buffer, const Binding& binding, u64 offset);

    [[nodiscard]] std::pair<Buffer*, u32> GetDrawIndirectBuffer();

    /// EDEN_NX2_WRITE_DRAWS (diagnostic): func(binding) for each storage buffer bound for the
    /// last draw that its shaders write.
    template <typename Func>
    void ForEachWrittenStorage(Func&& func) const {
        for (size_t stage = 0; stage < NUM_STAGES; ++stage) {
            u32 mask = channel_state->enabled_storage_buffers[stage] &
                       channel_state->written_storage_buffers[stage];
            for (; mask != 0; mask &= mask - 1) {
                func(channel_state->storage_buffers[stage][std::countr_zero(mask)]);
            }
        }
    }
    [[nodiscard]] const Binding& BoundIndexBuffer() const {
        return channel_state->index_buffer;
    }
    [[nodiscard]] const Binding& BoundIndirectBuffer() const {
        return channel_state->indirect_buffer_binding;
    }

    template <typename Func>
    void BufferOperations(Func&& func) {
        do {
            channel_state->has_deleted_buffers = false;
            func();
        } while (channel_state->has_deleted_buffers);
    }

    Common::SpinRecursiveMutex mutex;
    Runtime& runtime;
    bool any_buffer_uploaded = false;
    bool written_since_indirect = false; ///< See TakeIndirectBarrier
    /// EDEN_NX2_LIGHT_SYNC_SKIP: set by the rasterizer around a plain light draw's
    /// BindHostGeometryBuffers only.
    bool plain_light_draw = false;
    /// EDEN_NX2_UNIFORM_SYNC_SKIP: the same, set by GraphicsPipeline::ConfigureUniforms.
    bool uniform_light_draw = false;

    /// EDEN_NX2_UBO_KEEP: the last ranges of guest memory written with a notice to this cache
    /// (constant buffer and inline data, DMA, CPU writes the caches watch), in order.
    struct UniformWriteLog {
        static constexpr u64 SIZE = 128;
        std::array<std::pair<DAddr, DAddr>, SIZE> ranges{};
        u64 count = 0;
    } uniform_write_log;
    u64 uniform_keeps = 0;           ///< Binds EDEN_NX2_UBO_KEEP made without reading
    u64 uniform_keep_checks = 0;     ///< =2: keeps compared with guest memory instead
    u64 uniform_keep_mismatches = 0; ///< =2: of them, ranges that had changed
    bool uniform_skip_preferred = true; ///< TickFrame's last choice (EDEN_NX2_UBO_STREAM)
    u32 uniform_skip_changes = 0;       ///< How often it changed
    void NoteUniformWrite(DAddr device_addr, u64 size) {
        UniformWriteLog& log = uniform_write_log;
        log.ranges[log.count % UniformWriteLog::SIZE] = {device_addr, device_addr + size};
        ++log.count;
    }
    /// Whether a write noted since the log counted `since` may have reached the range.
    [[nodiscard]] bool UniformWrittenSince(u64 since, DAddr device_addr, u64 size) const {
        const UniformWriteLog& log = uniform_write_log;
        if (log.count - since > UniformWriteLog::SIZE) {
            return true;
        }
        const DAddr end = device_addr + size;
        for (u64 i = since; i < log.count; ++i) {
            const auto& [begin, write_end] = log.ranges[i % UniformWriteLog::SIZE];
            if (begin < end && device_addr < write_end) {
                return true;
            }
        }
        return false;
    }
    /// GPUBack-only ring of CB-only invalidations that skipped buffer_cache.mutex.
    UniformWriteLog cb_uniform_write_log;
    void NoteCbUniformData(std::span<const std::pair<DAddr, std::size_t>> ranges) {
        UniformWriteLog& log = cb_uniform_write_log;
        for (const auto& [addr, size] : ranges) {
            log.ranges[log.count % UniformWriteLog::SIZE] = {addr, addr + size};
            ++log.count;
        }
    }
    [[nodiscard]] bool CbUniformWrittenSince(u64 since, DAddr device_addr, u64 size) const {
        const UniformWriteLog& log = cb_uniform_write_log;
        if (log.count - since > UniformWriteLog::SIZE) {
            return true;
        }
        const DAddr end = device_addr + size;
        for (u64 i = since; i < log.count; ++i) {
            const auto& [begin, write_end] = log.ranges[i % UniformWriteLog::SIZE];
            if (begin < end && device_addr < write_end) {
                return true;
            }
        }
        return false;
    }
    /// EDEN_NX2_VERTEX_CLEAN=2: streams whose flag UpdateVertexBuffer cleared as disabled.
    u32 vertex_clean_mask = 0;

    /// EDEN_NX2_GPU_PROFILE: counts the vertex streams the last BindHostVertexBuffers bound, once
    /// its draw is recorded (the rasterizer calls it then, with the profile on; a light draw that
    /// falls back binds them again in the full setup and is counted once, as set up there).
    void CommitVertexStreamNote();

private:
    /// Marks a written range CPU-modified; an engine write keeps its pages tracked.
    void MarkCpuWritten(DAddr device_addr, u64 size, bool engine_write);

    template <typename Func>
    static void ForEachEnabledBit(u32 enabled_mask, Func&& func) {
        for (u32 index = 0; enabled_mask != 0; ++index, enabled_mask >>= 1) {
            const int disabled_bits = std::countr_zero(enabled_mask);
            index += disabled_bits;
            enabled_mask >>= disabled_bits;
            func(index);
        }
    }

    template <typename Func>
    void ForEachBufferInRange(DAddr device_addr, u64 size, Func&& func) {
        const u64 page_end = Common::DivCeil(device_addr + size, CACHING_PAGESIZE);
        for (u64 page = device_addr >> CACHING_PAGEBITS; page < page_end;) {
            const BufferId buffer_id = page_table[page];
            if (!buffer_id) {
                ++page;
                continue;
            }
            Buffer& buffer = slot_buffers[buffer_id];
            func(buffer_id, buffer);

            const DAddr end_addr = buffer.CpuAddr() + buffer.SizeBytes();
            page = Common::DivCeil(end_addr, CACHING_PAGESIZE);
        }
    }

    static bool IsRangeGranular(DAddr device_addr, size_t size) {
        return (device_addr & ~Core::DEVICE_PAGEMASK) ==
               ((device_addr + size) & ~Core::DEVICE_PAGEMASK);
    }

    void RunGarbageCollector(bool aggressive_gc);

    void BindHostIndexBuffer();

    void MarkUploaded(Buffer& buffer, std::span<const BufferCopy> copies);

    void BindHostVertexBuffers();

    /// EDEN_NX2_GPU_PROFILE: notes the streams a draw binds (BindHostVertexBuffers).
    void NoteVertexStreams(u32 enabled_mask);

    void BindHostDrawIndirectBuffers();

    void BindHostGraphicsUniformBuffers(size_t stage);

    void BindHostGraphicsUniformBuffer(size_t stage, u32 index, u32 binding_index, bool needs_bind);

    void BindHostGraphicsStorageBuffers(size_t stage);

    void BindHostGraphicsTextureBuffers(size_t stage);

    void BindHostTransformFeedbackBuffers();

    void BindHostVertexBuffer(u32 index, Buffer& buffer, u32 offset, u32 size, u32 stride);

    bool CanReuseBindingReads() const;
    bool TrackBindingRead(Buffer& buffer, const Binding& binding, u32 offset, u32 size,
                          BindingReadMemo* memo);
    void BindHostComputeUniformBuffers();

    void BindHostComputeStorageBuffers();

    void BindHostComputeTextureBuffers();

    void DoUpdateGraphicsBuffers(bool is_indexed);

    void DoUpdateComputeBuffers();

    void UpdateIndexBuffer();

    void UpdateVertexBuffers();

    void UpdateVertexBuffer(u32 index);

    void UpdateDrawIndirect();

    void UpdateUniformBuffers(size_t stage);

    void UpdateStorageBuffers(size_t stage);

    void UpdateTextureBuffers(size_t stage);

    void UpdateTransformFeedbackBuffers();

    void UpdateTransformFeedbackBuffer(u32 index);

    void UpdateComputeUniformBuffers();

    void UpdateComputeStorageBuffers();

    void UpdateComputeTextureBuffers();

    void MarkWrittenBuffer(BufferId buffer_id, DAddr device_addr, u32 size, bool needs_sync = false);

    [[nodiscard]] BufferId FindBuffer(DAddr device_addr, u32 size, bool sparse_compatible);

    void SynchronizeBufferWrites(Buffer& buffer);

    [[nodiscard]] OverlapResult ResolveOverlaps(DAddr device_addr, u32 wanted_size);

    void JoinOverlap(BufferId new_buffer_id, BufferId overlap_id, bool accumulate_stream_score);

    [[nodiscard]] BufferId CreateBuffer(DAddr device_addr, u32 wanted_size,
                                        bool sparse_compatible);

    void Register(BufferId buffer_id);

    void Unregister(BufferId buffer_id);

    template <bool insert>
    void ChangeRegister(BufferId buffer_id);

    void TouchBuffer(Buffer& buffer, BufferId buffer_id) noexcept;

    bool SynchronizeBuffer(Buffer& buffer, DAddr device_addr, u32 size);

    /// EDEN_NX2_WRITE_RUNS: what SynchronizeBuffer uploads for the range, with the rest of the
    /// run of pages the game rewrote when that costs no render pass.
    std::pair<DAddr, u64> UploadRun(Buffer& buffer, DAddr device_addr, u64 size);

    void UploadMemory(Buffer& buffer, u64 total_size_bytes, u64 largest_copy,
                      std::span<BufferCopy> copies);

    void ImmediateUploadMemory(Buffer& buffer, u64 largest_copy,
                               std::span<const BufferCopy> copies);

    void MappedUploadMemory(Buffer& buffer, u64 total_size_bytes, std::span<BufferCopy> copies);

    void DownloadBufferMemory(Buffer& buffer_id);

    void DownloadBufferMemory(Buffer& buffer_id, DAddr device_addr, u64 size);

    /// Downloads the GPU-written data of several buffers with one wait for the GPU.
    void DownloadBuffersMemory(std::span<const BufferId> buffer_ids);

    void DeleteBuffer(BufferId buffer_id, bool do_not_mark = false);

    /// The binding of a storage buffer whose address is in a table at indirect_offset, the
    /// table's address being at ssbo_addr (Shader::StorageBufferDescriptor::indirect_offset).
    [[nodiscard]] Binding IndirectStorageBufferBinding(GPUVAddr ssbo_addr, u32 indirect_offset,
                                                       u32 cbuf_index, bool is_written,
                                                       u32* capture = nullptr) const;

    /// Where a storage buffer's descriptor is under EDEN_NX2_TABLE_TRACKING: at indirect_offset
    /// in the table the constant buffer points to (and at indirect_offset2 in the table found
    /// there); 0 when a table pointer is null
    [[nodiscard]] GPUVAddr StorageDescriptorAddress(GPUVAddr cbuf_addr, u32 indirect_offset,
                                                    u32 indirect_offset2) const;

    /// The binding of a storage buffer bound at ssbo_addr, through either table tracking
    /// (IndirectStorageBufferBinding, or StorageDescriptorAddress with EDEN_NX2_TABLE_TRACKING)
    [[nodiscard]] Binding ResolveStorageBinding(GPUVAddr ssbo_addr, u32 cbuf_index, bool is_written,
                                                u32 indirect_offset, u32 indirect_offset2,
                                                u32 sizing, bool compute, u32* capture);

    /// How many bytes of a compute binding the program can write, from the binding's start. A
    /// native pointer has no size, so its binding reaches up to 8 MiB past it: marked GPU-written
    /// in full, the CPU's own data there was held back and overwritten by older copies of the
    /// buffer (The Duskbloods' streamed meshes). From Lichii, extended to view records.
    [[nodiscard]] u32 StorageWriteMark(const Shader::StorageBufferDescriptor& desc,
                                       GPUVAddr ssbo_addr, const Binding& binding) const;

    /// How StorageBufferBindingAt sizes a binding, besides main's rule. Only the Duskbloods
    /// switches (Nx2SsboCbuf0Size, Nx2SsboNativeBare) and table tracking set any (StorageRules).
    enum StorageSizing : u32 {
        STORAGE_NATIVE = 1U << 0,  ///< A native program's pointer: the next word is not a size
        STORAGE_TABLE = 1U << 1,   ///< A pointer read from a table in memory
        STORAGE_COMPUTE = 1U << 2, ///< Bound for a dispatch
        STORAGE_SIZED = 1U << 3,   ///< In an NVN descriptor slot, which declares a size
        STORAGE_NO_SIZE_WORD = 1U << 4, ///< Not constant buffer 0 under EDEN_NX2_SSBO_CBUF0_SIZE
    };

    /// MaxContinuousRange answered from the runs earlier calls found (ContinuousRunIndex)
    [[nodiscard]] u64 ContinuousRange(GPUVAddr gpu_addr, u64 size) const;

    /// The StorageSizing bits of sizing the running game's switches use
    [[nodiscard]] static u32 StorageRules(u32 sizing, u32 cbuf_index);

    [[nodiscard]] Binding StorageBufferBinding(GPUVAddr ssbo_addr, u32 cbuf_index,
                                                bool is_written, bool compute, u32* capture,
                                                u32 rules = 0);

    /// StorageBufferBinding from the two words already read at ssbo_addr (gpu_addr non-zero).
    /// Without a size word the binding spans the memory mapping, up to max_size.
    [[nodiscard]] Binding StorageBufferBindingAt(GPUVAddr gpu_addr, u64 next_qword,
                                                 u32 cbuf_index, bool is_written,
                                                 u32 max_size = 8U << 20, u32 rules = 0) const;

    [[nodiscard]] TextureBufferBinding GetTextureBufferBinding(GPUVAddr gpu_addr, u32 size,
                                                               PixelFormat format);

    [[nodiscard]] std::span<const u8> ImmediateBufferWithData(DAddr device_addr, size_t size);

    [[nodiscard]] std::span<u8> ImmediateBuffer(size_t wanted_capacity);

    [[nodiscard]] bool HasFastUniformBufferBound(size_t stage, u32 binding_index) const noexcept;

    [[nodiscard]] Binding& VertexBufferSlot(u32 index);

    [[nodiscard]] const Binding& VertexBufferSlot(u32 index) const;

    void UpdateVertexBufferSlot(u32 index, const Binding& binding);

    void ClearDownload(DAddr base_addr, u64 size);

    /// Guest CPU writes to [begin, end) collected and not applied yet: a download landing there
    /// keeps their bytes. Asked inside the landing's DownloadLanding.
    [[nodiscard]] static Common::RangeSet<DAddr> PendingCpuWrites(DAddr begin, DAddr end);

    /// Calls func(start, end) for the parts of [start, end) outside `excluded`.
    template <typename Func>
    static void ForEachOutside(const Common::RangeSet<DAddr>& excluded, DAddr start, DAddr end,
                               Func&& func);

    /// Writes downloaded bytes to [start, end), but not over `cpu_written`.
    void LandBytes(const Common::RangeSet<DAddr>& cpu_written, DAddr start, DAddr end,
                   const u8* bytes);

    void InlineMemoryImplementation(DAddr dest_address, size_t copy_size,
                                    std::span<const u8> inlined_buffer);

    Tegra::MaxwellDeviceMemoryManager& device_memory;

    Common::SlotVector<Buffer> slot_buffers;
#ifdef YUZU_LEGACY
    static constexpr size_t TICKS_TO_DESTROY = 6;
#else
    static constexpr size_t TICKS_TO_DESTROY = 8;
#endif
    DelayedDestructionRing<Buffer, TICKS_TO_DESTROY> delayed_destruction_ring;

    const Tegra::Engines::Maxwell3D::DrawManager::IndirectParams* current_draw_indirect{};

    u32 last_index_count = 0;

    u32 enabled_vertex_buffers_mask = 0;
    u64 vertex_buffers_serial = 0;
    std::array<Binding, 32> v_buffer{};

    /// EDEN_NX2_VERTEX_SKIP (UpdateVertexBuffer): vertex stream address ranges and what they
    /// resolved to, direct-mapped by address. An entry holds while its memory manager's page
    /// table (MappingEpoch) and its buffer (vertex_memo_generations, bumped by DeleteBuffer) are
    /// unchanged and page_table still names that buffer: then FindBuffer would return it again.
    /// layout_epoch is buffer_layout_epoch when page_table was last seen naming the buffer
    /// (~u64{0} when it did not): while that holds page_table still does (EDEN_NX2_VERTEX_FAST).
    struct VertexBufferMemo {
        GPUVAddr gpu_addr_begin;
        GPUVAddr gpu_addr_end;
        DAddr device_addr;
        u64 map_epoch;
        u64 layout_epoch;
        u32 size;
        BufferId buffer_id;
        u32 generation;
        u32 memo_epoch;
    };
    static constexpr size_t VERTEX_MEMO_SIZE = 4096;
    /// One vertex_memo entry per cache line: at 56 bytes most entries would straddle two.
    struct alignas(64) VertexMemoLine {
        VertexBufferMemo entry;
    };
    std::unique_ptr<VertexMemoLine[]> vertex_memo;
    std::vector<u32> vertex_memo_generations;
    size_t vertex_memo_owner = ~size_t{0};
    u32 vertex_memo_epoch = 0;
    /// EDEN_NX2_INDEX_SKIP (UpdateIndexBuffer): index buffer start addresses, what they translated
    /// to and the buffer that held them, direct-mapped by address. Valid on the same terms as
    /// VertexBufferMemo (same owner check, epoch and generations); the buffer's end is kept so
    /// draws reading a different number of indices from the same start reuse the entry too.
    struct IndexBufferMemo {
        GPUVAddr gpu_addr_begin;
        DAddr device_addr;
        DAddr buffer_end;
        u64 map_epoch;
        BufferId buffer_id;
        u32 generation;
        u32 memo_epoch;
    };
    static constexpr size_t INDEX_MEMO_SIZE = 64;
    std::array<IndexBufferMemo, INDEX_MEMO_SIZE> index_memo{};

    /// Whether UpdateIndexBuffer reuses translations (index_memo). EDEN_NX2_INDEX_SKIP=0 turns it
    /// off.
    static bool IndexSkipEnabled() {
        static Common::Nx2Switch::Cache<bool> cache;
        return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_INDEX_SKIP");
    }

    /// The range each vertex stream tracked last (MarkVertexStreamUsed).
    std::array<UsageMarkMemo, 32> vertex_usage_marks{};
    /// The buffer each vertex stream touched last and frame_tick + 1 then (BindHostVertexBuffers).
    std::array<BufferId, 32> vertex_touched_ids{};
    std::array<u64, 32> vertex_touched_ticks{};
    /// EDEN_NX2_LIGHT_SYNC_SKIP: the memory tracker's CPU-set epoch taken before each vertex
    /// stream's last synchronization in BindHostVertexBuffers (0, never matching, before the
    /// first). Its range held no CPU-modified or untracked page as of then.
    std::array<u64, 32> vertex_synced_epoch{};
    /// EDEN_NX2_GPU_PROFILE: what the last BindHostVertexBuffers bound (NoteVertexStreams),
    /// counted by CommitVertexStreamNote.
    struct VertexStreamNote {
        u32 enabled;
        u32 buffers;
        u32 dirty;
        u32 sync_skipped;
        u32 sync_would_skip;
        u32 sync_guarded;
        bool pending;
    };
    VertexStreamNote vertex_note{};

    /// Whether unchanged vertex stream work is skipped (UpdateVertexBuffer(s),
    /// BindHostVertexBuffers). EDEN_NX2_VERTEX_SKIP=0 turns it off.
    static bool VertexSkipEnabled() {
        return Nx2VertexSkip();
    }

    /// Bumped by every page_table change (ChangeRegister) (EDEN_NX2_VERTEX_FAST).
    u64 buffer_layout_epoch = 0;
    u64 next_content_serial{};
    /// The memo entry each vertex stream resolved through last (EDEN_NX2_VERTEX_FAST). Valid on
    /// the same terms as vertex_memo's; a stream marked dirty with the range it had (its stride,
    /// enable or frequency changed, or the state was invalidated) finds it here without hashing
    /// into vertex_memo.
    std::array<VertexBufferMemo, NUM_VERTEX_BUFFERS> vertex_stream_memo{};

    boost::container::small_vector<BufferCopy, 4> upload_copies;

    /// EDEN_NX2_SYNC_MEMO (SynchronizeBuffer): ranges left synchronized (no CPU-modified or
    /// untracked page), with the memory tracker's CPU-set epoch at which that held, direct-mapped
    /// by the 64 KiB block of the start; ranges may cross regions, and ranges that overlap or
    /// touch while both hold are joined. A range inside one that still holds (UnsetSince) has no
    /// page to upload, clear or retrack, whichever buffer holds it: the call does nothing.
    struct SyncMemo {
        DAddr begin;
        DAddr end;
        u64 epoch; ///< 0: empty (the tracker's epoch starts at 1)
    };
    static constexpr size_t SYNC_MEMO_SIZE = 2048;
    std::array<SyncMemo, SYNC_MEMO_SIZE> sync_memo{};
    /// EDEN_NX2_SYNC_SETS: the same, in pages and sets (Nx2SyncSets).
    SyncMemoSets sync_sets;

    /// Only cache successful address resolutions. The alignment is fixed and mapping changes
    /// advance the memory manager's epoch. Buffer IDs and synchronization are resolved later.
    StorageBindingCache<Binding> storage_binding_memo;
    bool fast_storage{};
    bool reuse_storage_ranges{};
    bool reuse_compute_reads{};
    bool reuse_compute_ids{};
    std::array<UniformTranslation, NUM_COMPUTE_UNIFORM_BUFFERS> uniform_addresses{};
    struct StorageBufferEntry {
        StorageBufferKey key{};
        BufferId id{};
    };
    bool ResolveStorageId(Binding& binding, StorageBufferEntry& entry, size_t owner, u64 mapping);
    std::array<StorageBufferEntry, NUM_STORAGE_BUFFERS> compute_ids{};
    std::array<std::array<StorageBufferEntry, NUM_STORAGE_BUFFERS>, NUM_STAGES> graphics_ids{};
    std::array<BindingReadMemo, NUM_STORAGE_BUFFERS> compute_reads{};
    /// EDEN_NX2_SSBO_FAST: GetMemoryLayoutSize answers (StorageBufferBindingAt).
    mutable LayoutRunMemo layout_runs;
    mutable ContinuousRunIndex continuous_runs;

    MemoryTracker memory_tracker;
    SummarizedRangeSet<false> uncommitted_gpu_modified_ranges;

    /// Whether GPU-written buffer ranges are copied back to guest memory at the next fence;
    /// otherwise only when something flushes them (as upstream yuzu below High GPU accuracy).
    /// Not for Switch 2 titles: title 1 had 250-330 MB/s copied back (a fence per compute
    /// dispatch, the fencing thread holding the buffer cache while it wrote them), while its CPU
    /// read GPU-written memory at most 64 times in 200 s (counted with reactive flushing) and
    /// the native MME's DMA reads never touched those pages. Without them a fence costs ~1 us
    /// instead of ~5 and draw setup ~7% less. EDEN_NX2_BUFFER_DOWNLOADS=0/1 overrides this; Pokemon
    /// Pokopia reads those pages back on a path the buffer cache does not see and has it at 1
    /// (core/nx2_game_defaults.h). Open work: find what reads them.
    bool AsyncBufferDownloads() const {
        static Common::Nx2Switch::Cache<int> cache;
        const int forced = cache.Get([] {
            const char* value = Common::Nx2Switch::GetEnv("EDEN_NX2_BUFFER_DOWNLOADS");
            return value == nullptr ? -1 : (value[0] == '0' ? 0 : 1);
        });
        if (forced >= 0) {
            return forced == 1;
        }
        return gpu_memory == nullptr || !gpu_memory->UsesNativeTiling();
    }
    SummarizedRangeSet<true> gpu_modified_ranges;
    std::deque<SummarizedRangeSet<false>> committed_gpu_modified_ranges;
    /// The first of them a fence held back (DeferCopyBacks), until the next commit
    size_t deferred_copy_back_sets{};
    u64 deferred_reads{};

    /// A read fetches [addr, addr + size): counts it if a fence held its data back.
    void NoteDeferredRead(DAddr addr, u64 size);
    /// Buffer pages the guest CPU reads (NoteCpuRead). Without AsyncBufferDownloads, GPU writes
    /// to them are still copied back at fences: Pokemon Pokopia builds its sky, fog and exposure
    /// constants from values the GPU computes, and drew a black, flickering sky without them.
    /// Copying every GPU-written range back instead (each written native storage binding is an
    /// 8 MiB window) dropped it from 60 to about 42 frames a second.
    SummarizedRangeSet<false> cpu_read_ranges;
    AtomicPageBitmap cpu_read_bitmap;
    /// Non-zero while DownloadBufferMemory / DownloadBuffersMemory has subtracted from
    /// gpu_modified_ranges before WriteBlockUnsafe has landed the bytes in guest memory.
    std::atomic<u32> sync_downloads_in_flight{0};
    /// EDEN_NX2_READ_LATCH_AGE (0: off): the frame each of cpu_read_ranges' pages was last read in
    const u64 read_latch_age = Nx2Reactive::ReadLatchAge();
    /// Under software read traps without fence copy-backs, expire pages not read for 120 frames
    /// so batched on-demand read-backs stay small instead of accumulating stale pages.
    [[nodiscard]] u64 EffectiveReadLatchAge() const noexcept {
        if (read_latch_age != 0) {
            return read_latch_age;
        }
        return SkipFenceCopyBackForSwTraps() ? u64{120} : u64{0};
    }

public:
    [[nodiscard]] static bool EngineWriteKeepTracked() noexcept {
        static const bool keep_tracked = [] {
            const char* value = std::getenv("EDEN_NX2_ENGINE_WRITE_TRACKED");
            return value == nullptr || value[0] != '0';
        }();
        return keep_tracked;
    }

    /// Lock-free check: true when a CB-only data write may affect cached buffers, GPU-written
    /// state or read-back verification and must take buffer_cache.mutex.
    [[nodiscard]] bool ConstantDataReachesBuffers(DAddr device_addr,
                                                  std::size_t size) const noexcept {
        if (size == 0) {
            return false;
        }
        return !EngineWriteKeepTracked() ||
               memory_tracker.IsRegionEverSynchronized(device_addr, size) ||
               !DefinitelyClean(device_addr, size) ||
               Tegra::Nx2MayBeGpuWritten(device_addr, size) ||
               VideoCommon::Nx2AsyncReadback::Verify() ||
               VideoCore::g_read_checks.load(std::memory_order_relaxed);
    }

    /// A synchronous download can clear the summary before landing its bytes.
    [[nodiscard]] bool DefinitelyClean(DAddr addr, size_t size) const noexcept {
        return sync_downloads_in_flight.load(std::memory_order_acquire) == 0 &&
               gpu_modified_ranges.IsDefinitelyCleanLockFree(addr, size) &&
               sync_downloads_in_flight.load(std::memory_order_acquire) == 0;
    }

    /// Lock-free fast-out for RasterizerVulkan::GetFlushArea under software read traps: returns
    /// true when every page in [page_start, page_end) is already noted in cpu_read_ranges and is
    /// definitely not GPU-modified, avoiding buffer_cache.mutex contention on clean CPU reads.
    [[nodiscard]] bool CanSkipFlushAreaLockFree(DAddr page_start, DAddr page_end) const noexcept {
        if (page_end <= page_start || !SoftwareReadTrapsActive() || SkipFenceCopyBackForSwTraps() ||
            VideoCommon::Nx2AsyncReadback::EarlyDownloads() ||
            VideoCommon::Nx2AsyncReadback::Verify() ||
            VideoCommon::Nx2Reactive::FlushFirstRead() ||
            sync_downloads_in_flight.load(std::memory_order_acquire) != 0) {
            return false;
        }
        if (!cpu_read_bitmap.ContainsAllLockFree(page_start, page_end) ||
            !gpu_modified_ranges.IsDefinitelyCleanLockFree(page_start, page_end - page_start)) {
            return false;
        }
        return sync_downloads_in_flight.load(std::memory_order_acquire) == 0;
    }

    /// A read CanSkipFlushAreaLockFree let through keeps its pages from aging.
    void TouchCpuReadLockFree(DAddr page_start, DAddr page_end) noexcept {
        cpu_read_bitmap.TouchLockFree(page_start, page_end);
    }

private:
    /// EDEN_NX2_RX_NO_COPYBACK (diagnostic: no CPU-read page, no copy back)
    const bool no_copy_back = Nx2Reactive::NoCopyBack();
    Nx2Reactive::ReadPageAges read_page_ages;
    /// Drops the CPU-read pages not read for read_latch_age frames and makes the cores' reads
    /// reach GetFlushArea again (TickFrame, every AgeStep frames).
    void AgeCpuReads();

    /// Queues the parts of a GPU write to [addr, addr + size) that are copied back at the next
    /// fence. Returns true if any part of [addr, addr + size) overlapped cpu_read_ranges (or
    /// AsyncBufferDownloads is active) so uncommitted_gpu_modified_ranges was touched.
    bool QueueDownload(DAddr addr, u64 size, const char* from = "QueueDownload") {
        if (size == 0) {
            // A null written binding (MarkWrittenBuffer with 0+0, many per frame in Bananza).
            return false;
        }
        if (AsyncBufferDownloads()) {
            uncommitted_gpu_modified_ranges.Add(addr, size);
            if (SoftwareReadTrapsActive()) {
                ArmReadTraps(addr, size, from);
            }
            return true;
        }
        if (SkipFenceCopyBackForSwTraps()) {
            ArmReadTraps(addr, size, from);
            return false;
        }
        bool queued = false;
        if (!read_back_pages.empty() && SkipEarlyCopyBack()) [[unlikely]] {
            // EDEN_NX2_EARLY_SKIP_COPYBACK: early downloads bring these pages, and a read they
            // miss downloads on demand (read traps, or reactive flushing's RX_READBACK).
            cpu_read_ranges.ForEachInRange(addr, size, [this, &queued](DAddr start, DAddr end) {
                queued = true;
                for (DAddr page = Common::AlignDown(start, Core::DEVICE_PAGESIZE); page < end;
                     page += Core::DEVICE_PAGESIZE) {
                    if (IsEarlyPage(page)) {
                        continue;
                    }
                    const DAddr range_begin = (std::max)(start, page);
                    const DAddr to = (std::min)(end, page + Core::DEVICE_PAGESIZE);
                    uncommitted_gpu_modified_ranges.Add(range_begin, to - range_begin);
                }
            });
        } else {
            cpu_read_ranges.ForEachInRange(addr, size, [this, &queued](DAddr start, DAddr end) {
                queued = true;
                uncommitted_gpu_modified_ranges.Add(start, end - start);
            });
        }
        if (ReadTrapsActive() || SoftwareReadTrapsActive()) {
            ArmReadTraps(addr, size, from);
        }
        return queued;
    }

    static constexpr size_t WRITTEN_MEMO_SIZE = 128;
    std::array<WrittenMemoEntry, WRITTEN_MEMO_SIZE> written_memo{};
    WrittenPageBlocks written_pages;
    /// EDEN_NX2_WRITTEN_PAGES=2: logs a page of the range that lacks a mark written_pages promised.
    void CheckWrittenPages(DAddr device_addr, u64 size);
    u64 written_state_epoch = 1;
    u64 written_flush_epoch = 1;

    [[nodiscard]] bool SkipEarlyCopyBack() const {
        namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
        return AsyncReadback::EarlySkipCopyBack() &&
               (ReadTrapsActive() || (AsyncReadback::RxReadback() &&
                                      Settings::values.use_reactive_flushing.GetValue()));
    }

    /// Traps the guest CPU's next read of these pages (ReadTrapsActive). Its flush notes the
    /// page as CPU-read, so later GPU writes there are copied back at fences instead.
    void ArmReadTraps(DAddr device_addr, u64 size, const char* from) {
        if (SoftwareReadTrapsActive()) {
            if (size == 0 || device_addr + size < device_addr) {
                return;
            }
            const DAddr begin = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
            const DAddr end = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
            device_memory.ArmSoftwareReadTraps(begin, end - begin);
            return;
        }
        const bool check = TrapSetCheck();
        if (check) [[unlikely]] {
            CheckTrapSetLock(from);
            if (size == 0 || device_addr + size < device_addr || size > (u64{4} << 30)) {
                ReportTrapSet(TrapSetIssue::OddRange, from, device_addr, size, 0, 0);
            }
        }
        const DAddr begin = Common::AlignDown(device_addr, Core::DEVICE_PAGESIZE);
        const DAddr end = Common::AlignUp(device_addr + size, Core::DEVICE_PAGESIZE);
        u64 armed_bytes = 0;
        bool outside = false;
        DAddr outside_lower = 0;
        DAddr outside_upper = 0;
        read_trapped_ranges.ForEachInRange(begin, end - begin, [&](DAddr lower, DAddr upper) {
            // A piece outside the range asked for counts nothing (its size would wrap).
            if (lower < begin || upper > end || upper <= lower) [[unlikely]] {
                if (!outside) {
                    outside = true;
                    outside_lower = lower;
                    outside_upper = upper;
                }
                return;
            }
            armed_bytes += upper - lower;
        });
        if (outside && check) [[unlikely]] {
            ReportTrapSet(TrapSetIssue::PieceOutside, from, begin, end - begin, outside_lower,
                          outside_upper);
        }
        if (armed_bytes == end - begin) {
            return;
        }
        read_trapped_ranges.Add(begin, end - begin);
        device_memory.ArmReadTraps(begin, end - begin);
    }

    /// EDEN_NX2_TRAP_SET_CHECK=1 (diagnostic): "Trap set check" lines name changes to
    /// read_trapped_ranges made without this cache's lock, odd ranges given to ArmReadTraps, and
    /// pieces of the set it returned outside the range asked for (the first 16 of each kind,
    /// then at each power of two).
    static bool TrapSetCheck() {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_TRAP_SET_CHECK");
            return value != nullptr && value[0] == '1';
        }();
        return enabled;
    }

    enum class TrapSetIssue : u32 { NoLock, OddRange, PieceOutside };

    void CheckTrapSetLock(const char* where) {
        if (TrapSetCheck() && !mutex.HeldByCurrentThread()) [[unlikely]] {
            ReportTrapSet(TrapSetIssue::NoLock, where, 0, 0, 0, 0);
        }
    }

    void ReportTrapSet(TrapSetIssue issue, const char* where, DAddr addr, u64 size, DAddr lower,
                       DAddr upper);

    /// Pages handed to ArmReadTraps and not read since (ForgetReadTraps): a GPU write to one of
    /// them arms nothing new.
    Common::RangeSet<DAddr> read_trapped_ranges;

    /// Whether every GPU write in this range is in a committed copy back (async_downloads).
    [[nodiscard]] bool CopyBackCovers(DAddr addr, u64 size) const;
    /// A copy back landed in [addr, addr + size): disarms the read traps of its pages the GPU
    /// has not written since (EDEN_NX2_TRAP_POP_DISARM=1; unset: they stay armed until a read).
    void DisarmCopiedReadTraps(DAddr addr, u64 size);
    /// Notified after each PopAsyncFlushesBatch that landed a copy back (WaitForCopyBack).
    std::condition_variable_any copy_back_cv;
    u32 copy_back_waiters{};

    // Async Buffers
    Common::OverlapRangeSet<DAddr> async_downloads;
    /// Bytes of async_downloads the GPU wrote again after their newest copy was recorded: they
    /// stay GPU-modified when it lands, or the newer data would never reach guest memory.
    Common::RangeSet<DAddr> rewritten_downloads;
    std::deque<std::optional<Async_Buffer>> async_buffers;
    std::deque<boost::container::small_vector<BufferCopy, 16>> pending_downloads;
    std::optional<Async_Buffer> current_buffer;

    std::deque<Async_Buffer> async_buffers_death_ring;
    /// Guest memory large uploads came from since the last cold hint (device address, size).
    std::vector<std::pair<DAddr, u64>> uploaded_buffer_ranges;

    /// EDEN_NX2_ASYNC_READBACK: copies for guest CPU reads (and early ones, before them) not in
    /// guest memory yet
    struct ReadDownload {
        Async_Buffer staging;
        boost::container::small_vector<BufferCopy, 4> copies; ///< src_offset is the device address
        u64 tick;
        u64 seq; ///< Recording order
        bool early{};
        /// The bytes it writes: a CPU write, an inline write or a synchronous download over
        /// them takes them out (ClearDownload).
        Common::RangeSet<DAddr> write_ranges;
        /// The bytes no GPU write changed since: GPU-modified no longer once written.
        Common::RangeSet<DAddr> clean_ranges;
        Common::RangeSet<DAddr> preserved; ///< Newer guest stores made outside the buffer lock.
    };
    std::deque<ReadDownload> read_downloads;
    /// What the read downloads bring that is still the GPU's latest
    Common::RangeSet<DAddr> read_download_ranges;
    u64 read_download_seq{};
    /// The newest read download when each of pending_downloads was committed
    std::deque<u64> pending_download_read_seqs;

    /// Records copies of the GPU-modified bytes in `ranges` no read download brings yet. Not
    /// submitted: the caller does, or the next submission takes them. Returns whether it did.
    bool RecordReadDownload(std::span<const std::pair<DAddr, u64>> ranges, bool early);
    /// Writes the read downloads up to (and with) seq, oldest first; their copies have run.
    void WriteReadDownloads(u64 seq, VideoCommon::Nx2AsyncReadback::Landing who);
    /// Updates VideoCore::g_read_downloads after read_downloads changed.
    void PublishReadDownloads(DAddr begin, DAddr end, bool added);

    /// EDEN_NX2_ASYNC_READBACK=2: a read's bytes as the GPU had them at its point of the work
    struct ReadCheck {
        Async_Buffer staging;
        struct Piece {
            DAddr addr;
            u64 size;
            u64 offset; ///< In staging, past its own offset
            bool early_landed; ///< Guest memory had them from an early download already
        };
        std::vector<Piece> pieces;
        u64 tick;
        u64 seq; ///< The newest read download at its point
        DAddr begin;
        DAddr end;
        /// Bytes guest memory legitimately got since (CPU writes, writes from the GPU's side,
        /// newer downloads)
        Common::RangeSet<DAddr> changed;
    };
    std::deque<ReadCheck> read_checks;
    std::mutex stage_writes_mutex;
    Common::RangeSet<DAddr> stage_writes;

    void CollectStageWrites();

    /// Bytes early downloads landed that no write changed since (=2 only)
    Common::RangeSet<DAddr> early_landed_ranges;
    void RecordReadCheck(DAddr device_addr, u64 size);
    void NoteGuestChange(DAddr device_addr, u64 size) {
        if (read_checks.empty() && early_landed_ranges.Empty()) [[likely]] {
            return;
        }
        for (ReadCheck& check : read_checks) {
            check.changed.Add(device_addr, size);
        }
        early_landed_ranges.Subtract(device_addr, size);
    }

    /// EDEN_NX2_EARLY_DOWNLOADS: a page the guest CPU read GPU writes from. Pages read after
    /// each of their writes get their download recorded right behind the write (a dispatch, a
    /// fence) instead, which the read then finds landed or on its way.
    struct ReadBackPage {
        DAddr page{};
        u64 last_read{};        ///< read_back_reads at its last read of a write (eviction)
        u64 last_write_frame{}; ///< frame_tick + 1 at its last GPU write (per-frame dedupe)
        u16 reads{};            ///< Writes in a row the guest read, up to EarlyAfterReads
        u16 unread_writes{};    ///< Frames with GPU writes since its last read
        bool written{};         ///< A GPU write since its last read
        bool queued{};          ///< In early_pages
        bool command_list{};
    };
    static constexpr u16 EarlyAfterReads = 2;
    /// Writes in a row without a read that stop early downloads (matches Lichii).
    static constexpr u16 MaxUnreadWrites = 256;
    static constexpr size_t MaxReadBackPages = 512;
    static constexpr u64 EarlyBytesPerFrame = 2ULL << 20;
    static constexpr u32 MaxPendingEarlyDownloads = 64;
    std::vector<ReadBackPage> read_back_pages; ///< Sorted by page
    [[nodiscard]] bool HasReadBackPagesIn(DAddr addr, u64 size) const noexcept {
        if (read_back_pages.empty() || size == 0) {
            return false;
        }
        const DAddr begin = Common::AlignDown(addr, Core::DEVICE_PAGESIZE);
        const DAddr end = Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE);
        const auto it = std::ranges::lower_bound(read_back_pages, begin, {}, &ReadBackPage::page);
        return it != read_back_pages.end() && it->page < end;
    }
    bool list_download_due{};
    std::vector<DAddr> early_pages;            ///< Written since their last early download
    u64 read_back_reads{};
    u64 early_bytes_this_frame{};
    u32 pending_early_downloads{};
    /// A read (GetFlushArea) of [begin, end): learns the pages it finds GPU writes in.
    void NoteReadBack(DAddr begin, DAddr end, bool gpu_modified, bool command_list = false);
    /// A GPU write: the learned pages under it get an early download.
    void NoteReadBackWrite(DAddr device_addr, u64 size);
    [[nodiscard]] bool IsEarlyPage(DAddr page) const;
    bool RecordEarlyDownloads();

    size_t immediate_buffer_capacity = 0;
    Common::ScratchBuffer<u8> immediate_buffer_alloc;

    struct LRUItemParams {
        using ObjectType = BufferId;
        using TickType = u64;
    };
    Common::LeastRecentlyUsedCache<LRUItemParams> lru_cache;
    /// Frame tick of each buffer slot's last LRU touch (TouchBuffer, EDEN_NX2_TOUCH_SKIP).
    std::vector<u64> touch_ticks;
    VirtualRangeCache virtual_ranges;
    std::vector<MultiRangeSegment> graphics_segments;
    std::vector<MultiRangeSegment> compute_segments;
    u64 frame_tick = 0;
    /// EDEN_NX2_WRITE_RUNS, since the last log line
    struct WriteRunStats {
        u64 writes{};
        u64 opened{};
        u64 uploads{};
        u64 uploaded{};
    };
    WriteRunStats write_run_stats{};
    /// Buffers created since the last TickFrame; ResolveOverlaps does not cut these
    std::vector<BufferId> frame_created_buffers;
    /// Settings::IsGPUFenceBehaviorAccurate(), read once a frame for the per-draw paths.
    bool fence_accurate = false;
    u64 total_used_memory = 0;
    u64 buffer_bytes = 0; ///< The buffers' own size (total_used_memory may be the device's)
    u64 minimum_memory = 0;
    u64 critical_memory = 0;
    BufferId inline_buffer_id;
#ifdef YUZU_LEGACY
    bool immediately_free = false;
#endif

    // Covers the device address space (MaxwellDeviceTraits::device_virtual_bits).
    std::array<BufferId, ((1ULL << 36) >> CACHING_PAGEBITS)> page_table;
    Common::ScratchBuffer<u8> tmp_buffer;
};

} // namespace VideoCommon
