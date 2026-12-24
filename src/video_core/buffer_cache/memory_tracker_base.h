// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <deque>
#include <limits>
#include <type_traits>
#include "common/container/unordered_set.h"
#include <utility>

#include "common/alignment.h"
#include "common/common_types.h"
#include "video_core/buffer_cache/word_manager.h"
#include "video_core/page_filter.h"

namespace VideoCommon {

template <typename DeviceTracker>
class MemoryTrackerBase {
    static constexpr size_t MAX_CPU_PAGE_BITS = 36; // device addresses (MaxwellDeviceTraits)
    static constexpr size_t HIGHER_PAGE_BITS = 22;
    static constexpr size_t HIGHER_PAGE_SIZE = 1ULL << HIGHER_PAGE_BITS;
    static constexpr size_t HIGHER_PAGE_MASK = HIGHER_PAGE_SIZE - 1ULL;
    static constexpr size_t NUM_HIGH_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - HIGHER_PAGE_BITS);
    static constexpr size_t MANAGER_POOL_SIZE = 32;
    static constexpr size_t WORDS_STACK_NEEDED = HIGHER_PAGE_SIZE / BYTES_PER_WORD;
    static_assert(NUM_HIGH_PAGES % 64 == 0);
    static_assert(BYTES_PER_PAGE == 4096);
    using Manager = WordManager<DeviceTracker, WORDS_STACK_NEEDED, HIGHER_PAGE_SIZE>;

public:
    explicit MemoryTrackerBase(DeviceTracker& device_tracker_)
        : device_tracker{&device_tracker_} {
        dirty_managers.fill(~u64{0});
    }
    ~MemoryTrackerBase() = default;

    /// Returns the inclusive CPU modified range in a begin end pair
    [[nodiscard]] std::pair<u64, u64> ModifiedCpuRegion(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePairs<true>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->ModifiedRegion(Type::CPU, offset, size);
        });
    }

    /// Returns the inclusive GPU modified range in a begin end pair
    [[nodiscard]] std::pair<u64, u64> ModifiedGpuRegion(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePairs<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->ModifiedRegion(Type::GPU, offset, size);
        });
    }

    /// Returns true if a region has been modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<true>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::CPU, offset, size);
        });
    }

    /// Returns true if a region has been modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::GPU, offset, size);
        });
    }

    /// Returns true if a region has been marked as Preflushable
    [[nodiscard]] bool IsRegionPreflushable(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::Preflushable, offset, size);
        });
    }

    /// Lock-free check: true if any 4 KiB page in [addr, addr + size) has ever been synchronized
    /// or unmarked CPU-modified in this tracker.
    [[nodiscard]] bool IsRegionEverSynchronized(VAddr addr, u64 size) const noexcept {
        return size != 0 && ever_synchronized_pages.Any(addr, size);
    }

    /// EDEN_NX2_SYNC_MEMO: the CPU-set epoch. Every call that may set a CPU, CachedCPU or
    /// Untracked bit (MarkRegionAsCpuModified, CachedCpuWrite, FlushCachedWrites) takes a new one
    /// before it runs and stamps the regions it visits with the latest, and so does making a
    /// region (it starts with all of them set). A new such call must do the same.
    [[nodiscard]] u64 CpuSetEpoch() const noexcept {
        return cpu_set_epoch;
    }

    /// External CPU-set epoch: advances on external CPU writes, cached writes, flushes, and region
    /// creation, but not on MarkRegionAsWrittenTracked (engine writes that keep pages tracked).
    [[nodiscard]] u64 ExternalCpuEpoch() const noexcept {
        return external_cpu_epoch;
    }

    /// EDEN_NX2_SYNC_MEMO: for a range whose pages held no CPU or Untracked bit when the epoch
    /// was 'epoch' (its regions existed then): true when no call could set one there since, as
    /// the epoch is unchanged (one compare) or no region of the range was stamped later (one load
    /// per 4 MiB region). Its pages then still hold none, and ForEachUploadRange over it would
    /// pass nothing and change nothing.
    [[nodiscard]] bool UnsetSince(VAddr query_cpu_addr, u64 query_size, u64 epoch) const noexcept {
        if (epoch == cpu_set_epoch || query_size == 0) {
            return true;
        }
        const size_t first = static_cast<size_t>(query_cpu_addr >> HIGHER_PAGE_BITS);
        const size_t last =
            static_cast<size_t>((query_cpu_addr + query_size - 1) >> HIGHER_PAGE_BITS);
        if (last >= NUM_HIGH_PAGES) {
            return false;
        }
        for (size_t page_index = first; page_index <= last; ++page_index) {
            const Manager* const manager = top_tier[page_index];
            if (manager == nullptr || manager->cpu_set_stamp > epoch) {
                return false;
            }
        }
        return true;
    }

    /// True when no external CPU write, cached write, flush, or region creation touched any 4 MiB
    /// region covering [query_cpu_addr, query_cpu_addr + query_size) since 'epoch'.
    [[nodiscard]] bool ExternalUnsetSince(VAddr query_cpu_addr, u64 query_size,
                                          u64 epoch) const noexcept {
        if (epoch == external_cpu_epoch || query_size == 0) {
            return true;
        }
        const size_t first = static_cast<size_t>(query_cpu_addr >> HIGHER_PAGE_BITS);
        const size_t last =
            static_cast<size_t>((query_cpu_addr + query_size - 1) >> HIGHER_PAGE_BITS);
        if (last >= NUM_HIGH_PAGES) {
            return false;
        }
        for (size_t page_index = first; page_index <= last; ++page_index) {
            const Manager* const manager = top_tier[page_index];
            if (manager == nullptr || manager->external_cpu_stamp > epoch) {
                return false;
            }
        }
        return true;
    }

    /// Mark region as CPU modified, notifying the device_tracker about this change
    void MarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        ++cpu_set_epoch;
        ++external_cpu_epoch;
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            manager->cpu_set_stamp = cpu_set_epoch;
            manager->external_cpu_stamp = external_cpu_epoch;
            MarkDirtyManager(static_cast<size_t>(manager->cpu_addr >> HIGHER_PAGE_BITS));
            manager->ChangeRegionState(Type::CPU, true, manager->cpu_addr + offset, size);
        });
    }

    /// As MarkRegionAsCpuModified, for data the GPU's own engines wrote to guest memory (inline
    /// constant buffer data): the pages stay tracked, as no guest CPU write needs to be let
    /// through, and the next upload has nothing to track again.
    void MarkRegionAsWrittenTracked(VAddr dirty_cpu_addr, u64 query_size) {
        ++cpu_set_epoch;
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            manager->cpu_set_stamp = cpu_set_epoch;
            MarkDirtyManager(static_cast<size_t>(manager->cpu_addr >> HIGHER_PAGE_BITS));
            manager->MarkWrittenTracked(manager->cpu_addr + offset, size);
        });
    }

    /// Unmark region as CPU modified, notifying the device_tracker about this change
    void UnmarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        ever_synchronized_pages.Mark(dirty_cpu_addr, query_size);
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::CPU, false, manager->cpu_addr + offset, size);
            if (manager->AllCpuClean()) {
                ClearDirtyManager(static_cast<size_t>(manager->cpu_addr >> HIGHER_PAGE_BITS));
            }
        });
    }

    /// Mark region as modified from the host GPU
    void MarkRegionAsGpuModified(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::GPU, true, manager->cpu_addr + offset, size);
        });
    }

    /// Mark region as modified from the host GPU
    void MarkRegionAsPreflushable(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::Preflushable, true, manager->cpu_addr + offset, size);
        });
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsGpuModified(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::GPU, false, manager->cpu_addr + offset, size);
        });
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsPreflushable(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::Preflushable, false, manager->cpu_addr + offset, size);
        });
    }

    /// Mark region as modified from the CPU
    /// but don't mark it as modified until FlusHCachedWrites is called.
    void CachedCpuWrite(VAddr dirty_cpu_addr, u64 query_size) {
        ++cpu_set_epoch;
        ++external_cpu_epoch;
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            const VAddr cpu_address = manager->cpu_addr + offset;
            const u32 page_id = u32(cpu_address >> HIGHER_PAGE_BITS);
            manager->cpu_set_stamp = cpu_set_epoch;
            manager->external_cpu_stamp = external_cpu_epoch;
            MarkDirtyManager(page_id);
            manager->ChangeRegionState(Type::CachedCPU, true, cpu_address, size);
            cached_pages.insert(page_id);
        });
    }

    /// Flushes cached CPU writes, and notify the device_tracker about the deltas
    void FlushCachedWrites(VAddr query_cpu_addr, u64 query_size) noexcept {
        ++cpu_set_epoch;
        ++external_cpu_epoch;
        IteratePages<false>(query_cpu_addr, query_size, [this](Manager* manager, [[maybe_unused]] u64 offset, [[maybe_unused]] size_t size) {
            manager->cpu_set_stamp = cpu_set_epoch;
            manager->external_cpu_stamp = external_cpu_epoch;
            MarkDirtyManager(static_cast<size_t>(manager->cpu_addr >> HIGHER_PAGE_BITS));
            manager->FlushCachedWrites();
        });
    }

    void FlushCachedWrites() noexcept {
        ++cpu_set_epoch;
        ++external_cpu_epoch;
        for (auto id : cached_pages) {
            top_tier[id]->cpu_set_stamp = cpu_set_epoch;
            top_tier[id]->external_cpu_stamp = external_cpu_epoch;
            MarkDirtyManager(id);
            top_tier[id]->FlushCachedWrites();
        }
        cached_pages.clear();
    }

    /// EDEN_NX2_WRITE_RUNS: the range to mark CPU modified for a guest write of [addr, addr + size):
    /// that range, or whole pages around it when the game rewrites them together.
    [[nodiscard]] std::pair<VAddr, u64> OpenRun(VAddr addr, u64 size, u64 frame) noexcept {
        Manager* const manager = top_tier[addr >> HIGHER_PAGE_BITS];
        const u64 offset = addr & HIGHER_PAGE_MASK;
        const size_t page = static_cast<size_t>(offset / BYTES_PER_PAGE);
        if (manager == nullptr || (offset + size - 1) / BYTES_PER_PAGE != page) {
            return {addr, size};
        }
        const auto [first, end] = manager->OpenRun(page, frame);
        if (end - first == 1) {
            return {addr, size};
        }
        return {manager->cpu_addr + first * BYTES_PER_PAGE, (end - first) * BYTES_PER_PAGE};
    }

    /// EDEN_NX2_OPEN_GAPS: func(address, size) for each run of pages to mark CPU modified with a
    /// guest write of [addr, addr + size), over gaps of at most `max_gap` pages. The write itself
    /// may be in none.
    template <typename Func>
    void OpenRuns(VAddr addr, u64 size, u64 frame, size_t max_gap, Func&& func) {
        Manager* const manager = top_tier[addr >> HIGHER_PAGE_BITS];
        const u64 offset = addr & HIGHER_PAGE_MASK;
        const size_t page = static_cast<size_t>(offset / BYTES_PER_PAGE);
        if (manager == nullptr || (offset + size - 1) / BYTES_PER_PAGE != page) {
            return;
        }
        manager->OpenRuns(page, frame, max_gap, [&](size_t first, size_t end) {
            func(manager->cpu_addr + first * BYTES_PER_PAGE, (end - first) * BYTES_PER_PAGE);
        });
    }

    /// EDEN_NX2_WRITE_RUNS: the range to upload for a use of [addr, addr + size): that range, or
    /// whole pages around it that the game rewrote together with it, over gaps of at most
    /// `max_gap` pages.
    [[nodiscard]] std::pair<VAddr, u64> UploadRun(VAddr addr, u64 size,
                                                  size_t max_gap = 0) const noexcept {
        const size_t index = static_cast<size_t>(addr >> HIGHER_PAGE_BITS);
        const u64 offset = addr & HIGHER_PAGE_MASK;
        const Manager* const manager = top_tier[index];
        if (size == 0 || offset + size > HIGHER_PAGE_SIZE || manager == nullptr ||
            !IsDirtyManager(index) || !manager->MayHaveCpuDirtyWords(offset, size)) {
            return {addr, size};
        }
        const size_t first = static_cast<size_t>(offset / BYTES_PER_PAGE);
        const size_t end = static_cast<size_t>((offset + size - 1) / BYTES_PER_PAGE + 1);
        const auto [run_first, run_end] = manager->UploadRun(first, end, max_gap);
        if (run_first == first && run_end == end) {
            return {addr, size};
        }
        return {manager->cpu_addr + run_first * BYTES_PER_PAGE,
                (run_end - run_first) * BYTES_PER_PAGE};
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified
    template <typename Func>
    void ForEachUploadRange(VAddr query_cpu_range, u64 query_size, Func&& func) {
        if (query_size == 0) {
            return;
        }
        const bool fast_skip = Manager::SyncSkipMode() == 1;
        const size_t first = static_cast<size_t>(query_cpu_range >> HIGHER_PAGE_BITS);
        const size_t last =
            static_cast<size_t>((query_cpu_range + query_size - 1) >> HIGHER_PAGE_BITS);
        if (fast_skip && first == last && !IsDirtyManager(first)) {
            return;
        }
        std::size_t remaining_size{query_size};
        std::size_t page_index{first};
        u64 page_offset{query_cpu_range & HIGHER_PAGE_MASK};
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                (std::min<std::size_t>)(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            if (!fast_skip || IsDirtyManager(page_index)) {
                auto* manager{top_tier[page_index]};
                if (!manager) {
                    CreateRegion(page_index);
                    manager = top_tier[page_index];
                }
                ever_synchronized_pages.Mark(manager->cpu_addr + page_offset, copy_amount);
                // EDEN_NX2_SYNC_SKIP: no call when no covered word can hold CPU or Untracked bits.
                if (manager->MayHaveCpuDirtyWords(page_offset, copy_amount)) {
                    manager->ForEachModifiedRange(Type::CPU, true, manager->cpu_addr + page_offset,
                                                  copy_amount, func);
                    if (manager->AllCpuClean()) {
                        ClearDirtyManager(page_index);
                    }
                }
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
    }

    /// Call 'func' for each GPU modified range and unmark those pages as GPU modified
    template <typename Func>
    void ForEachDownloadRange(VAddr query_cpu_range, u64 query_size, bool clear, Func&& func) {
        IteratePages<false>(query_cpu_range, query_size, [&func, clear](Manager* manager, u64 offset, size_t size) {
            manager->ForEachModifiedRange(Type::GPU, clear, manager->cpu_addr + offset, size, func);
        });
    }

    template <typename Func>
    void ForEachDownloadRangeAndClear(VAddr query_cpu_range, u64 query_size, Func&& func) {
        IteratePages<false>(query_cpu_range, query_size, [&func](Manager* manager, u64 offset, size_t size) {
            manager->ForEachModifiedRange(Type::GPU, true, manager->cpu_addr + offset, size, func);
        });
    }

private:
    void MarkDirtyManager(size_t page_index) noexcept {
        dirty_managers[page_index >> 6] |= u64{1} << (page_index & 63);
    }

    void ClearDirtyManager(size_t page_index) noexcept {
        dirty_managers[page_index >> 6] &= ~(u64{1} << (page_index & 63));
    }

    [[nodiscard]] bool IsDirtyManager(size_t page_index) const noexcept {
        return (dirty_managers[page_index >> 6] & (u64{1} << (page_index & 63))) != 0;
    }

    template <bool create_region_on_fail, typename Func>
    bool IteratePages(VAddr cpu_address, size_t size, Func&& func) {
        using FuncReturn = typename std::invoke_result<Func, Manager*, u64, size_t>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & HIGHER_PAGE_MASK};
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                (std::min<std::size_t>)(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            auto* manager{top_tier[page_index]};
            if (manager) {
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            } else if constexpr (create_region_on_fail) {
                CreateRegion(page_index);
                manager = top_tier[page_index];
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        return false;
    }

    template <bool create_region_on_fail, typename Func>
    std::pair<u64, u64> IteratePairs(VAddr cpu_address, size_t size, Func&& func) {
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & HIGHER_PAGE_MASK};
        u64 begin = (std::numeric_limits<u64>::max)();
        u64 end = 0;
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                (std::min<std::size_t>)(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            auto* manager{top_tier[page_index]};
            const auto execute = [&] {
                auto [new_begin, new_end] = func(manager, page_offset, copy_amount);
                if (new_begin != 0 || new_end != 0) {
                    const u64 base_address = page_index << HIGHER_PAGE_BITS;
                    begin = (std::min)(new_begin + base_address, begin);
                    end = (std::max)(new_end + base_address, end);
                }
            };
            if (manager) {
                execute();
            } else if constexpr (create_region_on_fail) {
                CreateRegion(page_index);
                manager = top_tier[page_index];
                execute();
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        if (begin < end) {
            return std::make_pair(begin, end);
        } else {
            return std::make_pair(0ULL, 0ULL);
        }
    }

    void CreateRegion(std::size_t page_index) {
        const VAddr base_cpu_addr = page_index << HIGHER_PAGE_BITS;
        top_tier[page_index] = GetNewManager(base_cpu_addr);
        top_tier[page_index]->cpu_set_stamp = ++cpu_set_epoch;
        top_tier[page_index]->external_cpu_stamp = ++external_cpu_epoch;
        MarkDirtyManager(page_index);
    }

    Manager* GetNewManager(VAddr base_cpu_address) {
        if (free_managers.empty()) {
            manager_pool.emplace_back();
            auto& last_pool = manager_pool.back();
            for (size_t i = 0; i < MANAGER_POOL_SIZE; i++) {
                new (&last_pool[i]) Manager(0, *device_tracker);
                free_managers.push_back(&last_pool[i]);
            }
        }
        Manager* new_manager = free_managers.front();
        new_manager->cpu_addr = base_cpu_address;
        free_managers.pop_front();
        return new_manager;
    }

    std::array<Manager*, NUM_HIGH_PAGES> top_tier{};
    std::array<u64, NUM_HIGH_PAGES / 64> dirty_managers{};
    std::deque<std::array<Manager, MANAGER_POOL_SIZE>> manager_pool;
    std::deque<Manager*> free_managers;
    ::Common::unordered_set<u32> cached_pages;
    PageFilter ever_synchronized_pages;
    DeviceTracker* device_tracker = nullptr;
    /// See CpuSetEpoch; starts at 1 so that 0 never matches.
    u64 cpu_set_epoch = 1;
    /// See ExternalCpuEpoch; starts at 1 so that 0 never matches.
    u64 external_cpu_epoch = 1;
};

} // namespace VideoCommon
