// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/multi_level_page_table.h"
#include "common/range_map.h"
#include "common/scratch_buffer.h"
#include "common/sparse_large_vector.h"
#include "video_core/invalidation_accumulator.h"
#include "video_core/cache_types.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/pte_kind.h"

namespace VideoCore {
class RasterizerInterface;
}

namespace Core {
class System;
} // namespace Core

namespace Tegra {

class MemoryManager final {
public:
    explicit MemoryManager(Core::System& system_, u64 address_space_bits_ = 40,
                           GPUVAddr split_address = 1ULL << 34, u64 big_page_bits_ = 16,
                           u64 page_bits_ = 12);
    explicit MemoryManager(Core::System& system_, MaxwellDeviceMemoryManager& memory_,
                           u64 address_space_bits_ = 40, GPUVAddr split_address = 1ULL << 34,
                           u64 big_page_bits_ = 16, u64 page_bits_ = 12);
    ~MemoryManager();

    // Switch 2: GPU address of the read-only syncpoint shim (u32 per syncpoint); 0 = none.
    void SetNativeSyncpointShim(GPUVAddr address);
    [[nodiscard]] GPUVAddr NativeSyncpointShim() const noexcept {
        return native_syncpoint_shim.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool HasPendingWrites() const noexcept {
        return pending_write_count.load(std::memory_order_acquire) != 0;
    }
    static constexpr u32 NumShimSyncpoints = 192; // Tegra::Host1x::SyncpointManager

    /// Switch 2 lays out block-linear surfaces with the console's GOB swizzle.
    void EnableNativeTiling() {
        native_tiling = true;
    }
    bool UsesNativeTiling() const {
        return native_tiling;
    }
    bool IsShuttingDown() const;

    static constexpr bool HAS_FLUSH_INVALIDATION = true;

    inline size_t GetID() const noexcept {
        return unique_identifier;
    }

    /// Binds a renderer to the memory manager.
    void BindRasterizer(VideoCore::RasterizerInterface* rasterizer);

    /// Changes after every page table change (PageTableOp, BigPageTableOp): until it does,
    /// GpuToCpuAddress and MaxContinuousRange answer the same for the same arguments.
    [[nodiscard]] u64 MappingEpoch() const noexcept {
        return mapping_epoch.load(std::memory_order_acquire);
    }

    /// Synchronizes CPU-side pushbuffer snapshots with deferred GPU-thread Map/Unmap/SMMU calls.
    [[nodiscard]] std::mutex& MapMutex() const noexcept {
        return map_mutex;
    }
    void BeginPendingMap(GPUVAddr start, u64 size) {
        if (size == 0) {
            return;
        }
        std::scoped_lock lock{map_mutex};
        pending_map_ranges.emplace_back(start, start + size);
    }
    void EndPendingMapLocked(GPUVAddr start, u64 size) {
        if (size == 0) {
            return;
        }
        const std::pair<GPUVAddr, GPUVAddr> target{start, start + size};
        for (auto it = pending_map_ranges.begin(); it != pending_map_ranges.end(); ++it) {
            if (*it == target) {
                pending_map_ranges.erase(it);
                return;
            }
        }
    }
    [[nodiscard]] bool OverlapsPendingMapLocked(GPUVAddr start, u64 size) const noexcept {
        if (size == 0 || pending_map_ranges.empty()) {
            return false;
        }
        const GPUVAddr end = start + size;
        for (const auto& [range_start, range_end] : pending_map_ranges) {
            if (range_start < end && start < range_end) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] std::optional<DAddr> GpuToCpuAddress(GPUVAddr addr) const;

    [[nodiscard]] std::optional<DAddr> GpuToCpuAddress(GPUVAddr addr, std::size_t size) const;

    /// GpuToCpuAddress, and the bytes from `addr` to the end of the GPU page (big or small) that
    /// maps it: they follow each other in device memory.
    [[nodiscard]] std::pair<std::optional<DAddr>, u64> TranslatePage(GPUVAddr addr) const;

    template <typename T>
    [[nodiscard]] T Read(GPUVAddr addr) const;

    template <typename T>
    void Write(GPUVAddr addr, T data);

    [[nodiscard]] u8* GetPointer(GPUVAddr addr);
    [[nodiscard]] const u8* GetPointer(GPUVAddr addr) const;

    template <typename T>
    [[nodiscard]] inline T* GetPointer(GPUVAddr addr) noexcept {
        const auto address = GpuToCpuAddress(addr);
        if (!address)
            return {};
        return memory.GetPointer<T>(*address);
    }

    template <typename T>
    [[nodiscard]] inline const T* GetPointer(GPUVAddr addr) const noexcept {
        return GetPointer<T*>(addr);
    }

    /**
     * ReadBlock and WriteBlock are full read and write operations over virtual
     * GPU Memory. It's important to use these when GPU memory may not be continuous
     * in the Host Memory counterpart. Note: This functions cause Host GPU Memory
     * Flushes and Invalidations, respectively to each operation.
     */
    void ReadBlock(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size, VideoCommon::CacheType which = VideoCommon::CacheType::All) const;
    void WriteBlock(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size, VideoCommon::CacheType which = VideoCommon::CacheType::All);
    void CopyBlock(GPUVAddr gpu_dest_addr, GPUVAddr gpu_src_addr, std::size_t size, VideoCommon::CacheType which = VideoCommon::CacheType::All);

    /**
     * ReadBlockUnsafe and WriteBlockUnsafe are special versions of ReadBlock and
     * WriteBlock respectively. In this versions, no flushing or invalidation is actually
     * done and their performance is similar to a memcpy. This functions can be used
     * on either of this 2 scenarios instead of their safe counterpart:
     * - Memory which is sure to never be represented in the Host GPU.
     * - Memory Managed by a Cache Manager. Example: Texture Flushing should use
     * WriteBlockUnsafe instead of WriteBlock since it shouldn't invalidate the texture
     * being flushed.
     */
    void ReadBlockUnsafe(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size) const;
    /// True when the range reads as all zeros (as ReadBlockUnsafe would), checked in place.
    [[nodiscard]] bool IsZeroUnsafe(GPUVAddr gpu_addr, std::size_t size) const;
    /// Reads `count` consecutive words as Read<u32> would, including the syncpoint shim,
    /// in one copy when the range does not overlap that shim.
    /// Returns false if the range overlaps the syncpoint shim.
    bool ReadWordsUnsafe(GPUVAddr gpu_src_addr, u32* dest, std::size_t count) const;
    /// `caches_told`: the caller hands the range to every cache itself (else its pages count as
    /// written around the caches, Tegra::Nx2MarkUntrackedWrite).
    void WriteBlockUnsafe(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size,
                          bool caches_told = false);

    /// Notes the device pages of a GPU range written around the caches (Tegra::Nx2UntrackedWritten).
    void MarkUntracked(GPUVAddr gpu_addr, std::size_t size) const;
    void WriteBlockCached(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size);

    /**
     * Checks if a gpu region can be simply read with a pointer.
     */
    [[nodiscard]] bool IsGranularRange(GPUVAddr gpu_addr, std::size_t size) const;

    /**
     * Checks if a gpu region is mapped by a single range of device addresses.
     */
    [[nodiscard]] bool IsContinuousRange(GPUVAddr gpu_addr, std::size_t size) const;

    /**
     * Checks if a gpu region is mapped entirely.
     */
    [[nodiscard]] bool IsFullyMappedRange(GPUVAddr gpu_addr, std::size_t size) const;

    /**
     * Returns a vector with all the subranges of device addresses mapped beneath.
     * if the region is continuous, a single pair will be returned. If it's unmapped, an empty
     * vector will be returned;
     */
    boost::container::small_vector<std::pair<GPUVAddr, std::size_t>, 32> GetSubmappedRange(
        GPUVAddr gpu_addr, std::size_t size) const;

    GPUVAddr Map(GPUVAddr gpu_addr, DAddr dev_addr, std::size_t size,
                 PTEKind kind = PTEKind::INVALID, bool is_big_pages = true);
    GPUVAddr MapSparse(GPUVAddr gpu_addr, std::size_t size, bool is_big_pages = true);
    void Unmap(GPUVAddr gpu_addr, std::size_t size);

    void FlushRegion(GPUVAddr gpu_addr, size_t size,
                     VideoCommon::CacheType which = VideoCommon::CacheType::All) const;

    void InvalidateRegion(GPUVAddr gpu_addr, size_t size,
                          VideoCommon::CacheType which = VideoCommon::CacheType::All) const;

    bool IsMemoryDirty(GPUVAddr gpu_addr, size_t size,
                       VideoCommon::CacheType which = VideoCommon::CacheType::All) const;

    size_t MaxContinuousRange(GPUVAddr gpu_addr, size_t size) const;

    bool IsWithinGPUAddressRange(GPUVAddr gpu_addr) const {
        return gpu_addr < address_space_size;
    }

    PTEKind GetPageKind(GPUVAddr gpu_addr) const;

    size_t GetMemoryLayoutSize(GPUVAddr gpu_addr,
                               size_t max_size = (std::numeric_limits<size_t>::max)()) const;

    /// Hands the ranges written since the last call to the caches. Returns whether there were any.
    bool FlushCaching();

    [[nodiscard]] u64 TranslationGeneration() const noexcept;

    [[nodiscard]] u8* GetDevicePointer(DAddr device_addr) const noexcept;

    [[nodiscard]] bool IsDeviceRangeWritable(GPUVAddr gpu_addr, std::size_t size) const;

    /// Records a constant buffer write already made directly to guest memory at `device_addr`.
    void WriteConstantBufferDevice(DAddr device_addr, std::size_t size);

    /// EDEN_NX2_SAME_SKIP (Maxwell3D::ProcessCBMultiData): a constant buffer write of the bytes
    /// memory holds, within one 4 KiB page at `device_addr`, left unmade. False: it must be made
    /// (too many left since the last FlushCaching). The next FlushCaching invalidates it as if it
    /// had been made where that could matter by then (ReviewSkippedWrites).
    bool NoteSkippedWrite(GPUVAddr gpu_addr, DAddr device_addr, u32 size);

    /// Leaves the caches' invalidation of a range already written for the next FlushCaching
    /// (before every draw, dispatch, clear and copy), merged with neighbouring ranges.
    void AccumulateInvalidation(GPUVAddr gpu_addr, std::size_t size) {
        ++cached_writes;
        accumulator.Add(gpu_addr, size);
    }

    /// EDEN_NX2_LIGHT_DRAW: writes left for FlushCaching so far (WriteBlockCached,
    /// AccumulateInvalidation).
    [[nodiscard]] u64 CachedWrites() const noexcept {
        return cached_writes;
    }

    /// True if a queued invalidation for FlushCaching overlaps the range (including GPU aliases).
    [[nodiscard]] bool HasPendingInvalidation(GPUVAddr gpu_addr, std::size_t size,
                                              DAddr dev_addr) const noexcept {
        if (accumulator.Overlaps(gpu_addr, size)) {
            return true;
        }
        const DAddr dev_end = dev_addr + size;
        const bool alias_hit = accumulator.AnyOverlaps([this, dev_addr, dev_end](GPUVAddr start,
                                                                                 size_t len) {
            if (len == 0) {
                return false;
            }
            if ((start >> cpu_page_bits) != ((start + len - 1) >> cpu_page_bits)) {
                return true;
            }
            const auto mapped = GpuToCpuAddress(start);
            if (!mapped) {
                return true;
            }
            return dev_addr < *mapped + len && dev_end > *mapped;
        });
        if (alias_hit) {
            return true;
        }
        if (!cb_inval_ranges.empty()) {
            for (const auto& [cb_start, cb_size] : cb_inval_ranges) {
                if (dev_addr < cb_start + cb_size && dev_end > cb_start) {
                    return true;
                }
            }
        }
        return false;
    }

    /// Also return the device address behind a successful read when requested.
    const u8* GetSpan(GPUVAddr src_addr, std::size_t size, DAddr* device = nullptr) const;
    u8* GetSpan(const GPUVAddr src_addr, const std::size_t size);

    /// Raw, single-page read. Fall back to individual reads if a blit may be pending.
    [[nodiscard]] const u8* TryReadPage(GPUVAddr address, std::size_t size) const;

    /// Host memory backing part of a GPU range.
    struct HostSegment {
        u8* pointer;
        std::size_t size;
    };

    /// The host memory a GPU range is backed by, in order, adjacent pages merged. False, with
    /// `segments` cleared, when part of the range has none.
    bool GetHostSegments(GPUVAddr gpu_addr, std::size_t size, std::vector<HostSegment>& segments);

    /// A write another thread makes to [gpu_addr, +size) until `done` is set (the 2D software
    /// blitter's copies): reads, writes and mapping changes of an overlapping range wait for it.
    void AddPendingWrite(GPUVAddr gpu_addr, std::size_t size,
                         std::shared_ptr<std::atomic<bool>> done);

private:
    void WaitPendingWrites(GPUVAddr gpu_addr, std::size_t size) const {
        if (pending_write_count.load(std::memory_order_acquire) != 0) [[unlikely]] {
            WaitPendingWritesSlow(gpu_addr, size);
        }
    }
    void WaitPendingWritesSlow(GPUVAddr gpu_addr, std::size_t size) const;

    struct PendingWrite {
        GPUVAddr begin;
        GPUVAddr end;
        std::shared_ptr<std::atomic<bool>> done;
    };
    mutable std::mutex pending_write_mutex;
    mutable std::vector<PendingWrite> pending_writes;
    mutable std::atomic<u32> pending_write_count{};

    template <typename FuncMapped, typename FuncReserved, typename FuncUnmapped>
    inline void MemoryOperation(GPUVAddr gpu_src_addr, std::size_t size, bool is_big_page, FuncMapped&& func_mapped, FuncReserved&& func_reserved, FuncUnmapped&& func_unmapped) const;

    void ReadBlockImpl(GPUVAddr gpu_src_addr, void* dest_buffer, std::size_t size, VideoCommon::CacheType which, bool unsafe) const;

    /// GetPointer(gpu_addr) through this thread's page translations (EDEN_NX2_DESC_XLAT).
    [[nodiscard]] const u8* SmallReadPointer(GPUVAddr gpu_addr) const;
    /// Like SmallReadPointer, returning nullptr when the big page is EntryType::Reserved.
    [[nodiscard]] u8* SmallWritePointer(GPUVAddr gpu_addr) const;
    /// Translates gpu_addr to DAddr through this thread's SmallReadCache (std::nullopt on miss/unmapped).
    [[nodiscard]] std::optional<DAddr> SmallDevAddress(GPUVAddr gpu_addr) const;

    /// EDEN_NX2_DESC_XLAT=2: compares a small read with the page walk, logs a difference.
    void CheckSmallRead(GPUVAddr gpu_addr, const void* read, std::size_t size) const;

    /// A write within one 4 KiB page through the same translations, as WriteBlockImpl (unsafe)
    /// makes it; false, with nothing written, where WriteBlockImpl must walk the page tables
    /// (EDEN_NX2_SMALL_WRITE).
    bool WriteSmall(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size);

    void WriteBlockImpl(GPUVAddr gpu_dest_addr, const void* src_buffer, std::size_t size, VideoCommon::CacheType which, bool unsafe);

    [[nodiscard]] std::size_t PageEntryIndex(GPUVAddr gpu_addr, bool is_big_page) const {
        if (is_big_page) {
            return (gpu_addr >> big_page_bits) & big_page_table_mask;
        } else {
            return (gpu_addr >> page_bits) & page_table_mask;
        }
    }

    inline bool IsBigPageContinuous(size_t big_page_index) const;
    inline void SetBigPageContinuous(size_t big_page_index, bool value);

    template <bool is_gpu_address>
    void GetSubmappedRangeImpl(
        GPUVAddr gpu_addr, std::size_t size,
        boost::container::small_vector<std::pair<std::conditional_t<is_gpu_address, GPUVAddr, DAddr>, std::size_t>, 32>& result) const;

    std::atomic<GPUVAddr> native_syncpoint_shim{};
    std::atomic<u64> mapping_epoch{};
    mutable std::mutex map_mutex;
    std::vector<std::pair<GPUVAddr, GPUVAddr>> pending_map_ranges;
    Core::System& system;
    MaxwellDeviceMemoryManager& memory;

    const u64 address_space_bits;
    GPUVAddr split_address;
    const u64 page_bits;
    u64 address_space_size;
    u64 page_size;
    u64 page_mask;
    u64 page_table_mask;
    static constexpr u64 cpu_page_bits{12};

    const u64 big_page_bits;
    u64 big_page_size;
    u64 big_page_mask;
    u64 big_page_table_mask;

    /// Lands the read downloads (EDEN_NX2_ASYNC_READBACK) a write from the GPU's side covers.
    void FinishReadsBefore(GPUVAddr gpu_addr, std::size_t size) const;

    VideoCore::RasterizerInterface* rasterizer = nullptr;

    enum class EntryType : u64 {
        Free = 0,
        Reserved = 1,
        Mapped = 2,
    };

    std::vector<u64> entries;
    std::vector<u64> big_entries;

    GPUVAddr PageTableOp(GPUVAddr gpu_addr, [[maybe_unused]] DAddr dev_addr, size_t size, PTEKind kind, EntryType entry_type);
    GPUVAddr BigPageTableOp(GPUVAddr gpu_addr, [[maybe_unused]] DAddr dev_addr, size_t size, PTEKind kind, EntryType entry_type);

    inline EntryType GetEntry(size_t position, bool is_big_page) const;
    inline void SetEntry(size_t position, EntryType entry, bool is_big_page);

    Common::MultiLevelPageTable<u32> page_table;
    Common::RangeMap<GPUVAddr, PTEKind> kind_map;
    Common::SparseLargeVector<u32> big_page_table_dev;

    std::vector<u64> big_page_continuous;
    boost::container::small_vector<std::pair<DAddr, std::size_t>, 32> page_stash{};
    boost::container::small_vector<std::pair<DAddr, std::size_t>, 32> page_stash2{};

    bool native_tiling{};
    mutable std::mutex guard;

    static constexpr size_t continuous_bits = 64;

    const size_t unique_identifier;
    VideoCommon::InvalidationAccumulator accumulator;
    boost::container::small_vector<std::pair<DAddr, std::size_t>, 32> cb_inval_ranges{};
    u64 cached_writes{};

    /// See NoteSkippedWrite.
    struct SkippedWrite {
        GPUVAddr gpu_addr;
        DAddr device_addr;
        u32 size;
    };
    std::array<SkippedWrite, 16> skipped_writes{};
    u32 skipped_count{};
    u64 skipped_epoch{};   ///< The rasterizer's WorkEpoch at the first of them
    u64 skipped_flushes{}; ///< Tegra::g_nx2_flushes then
    void ReviewSkippedWrites();

    static std::atomic<size_t> unique_identifier_generator;

    Common::ScratchBuffer<u8> tmp_buffer;
};

} // namespace Tegra
