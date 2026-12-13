// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <deque>
#include <limits>
#include <type_traits>
#include "common/container/unordered_set.h"
#include <utility>

#include "common/alignment.h"
#include "common/common_types.h"
#include "video_core/buffer_cache/word_manager.h"

namespace VideoCommon {

template <typename DeviceTracker>
class MemoryTrackerBase {
    static constexpr size_t MAX_CPU_PAGE_BITS = 36; // device addresses (MaxwellDeviceTraits)
    static constexpr size_t HIGHER_PAGE_BITS = 22;
    static constexpr size_t HIGHER_PAGE_SIZE = 1ULL << HIGHER_PAGE_BITS;
    static constexpr size_t HIGHER_PAGE_MASK = HIGHER_PAGE_SIZE - 1ULL;
    static constexpr size_t NUM_HIGH_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - HIGHER_PAGE_BITS);
    static constexpr size_t MANAGER_POOL_SIZE = 32;
    /// UnsetSince's summary: regions in groups of 64 (256 MiB).
    static constexpr size_t GROUP_BITS = 6;
    static constexpr size_t NUM_GROUPS = NUM_HIGH_PAGES >> GROUP_BITS;
    static constexpr size_t WORDS_STACK_NEEDED = HIGHER_PAGE_SIZE / BYTES_PER_WORD;
    using Manager = WordManager<DeviceTracker, WORDS_STACK_NEEDED, HIGHER_PAGE_SIZE>;

public:
    MemoryTrackerBase(DeviceTracker& device_tracker_) : device_tracker{&device_tracker_} {
        maybe_cpu_dirty.fill(~u64{0});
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

    /// EDEN_NX2_SYNC_MEMO: the CPU-set epoch. Every call that may set a CPU, CachedCPU or
    /// Untracked bit (MarkRegionAsCpuModified, CachedCpuWrite, FlushCachedWrites) takes a new one
    /// before it runs and stamps the regions it visits with the latest, and so does making a
    /// region (it starts with all of them set). A new such call must do the same.
    [[nodiscard]] u64 CpuSetEpoch() const noexcept {
        return cpu_set_epoch;
    }

    /// EDEN_NX2_SYNC_MEMO: for a range whose pages held no CPU or Untracked bit when the epoch
    /// was 'epoch' (its regions existed then): true when no call could set one there since, as
    /// the epoch is unchanged (one compare) or no region of the range was stamped later. Its
    /// pages then still hold none, and ForEachUploadRange over it would pass nothing and change
    /// nothing. A group of 64 regions none of which was stamped later and all of whose regions
    /// in the range exist takes one load; other groups one per 4 MiB region (a storage binding
    /// on a pointer table spans ~70 regions, and draws check several such bindings each).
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
        size_t page_index = first;
        while (page_index <= last) {
            const size_t group = page_index >> GROUP_BITS;
            const size_t group_last = (std::min)(last, ((group + 1) << GROUP_BITS) - 1);
            const size_t low = page_index & ((size_t{1} << GROUP_BITS) - 1);
            const size_t count = group_last - page_index + 1;
            const u64 wanted = (count == 64 ? ~u64{0} : ((u64{1} << count) - 1)) << low;
            if (group_stamp[group] <= epoch && (group_regions[group] & wanted) == wanted) {
                page_index = group_last + 1;
                continue;
            }
            for (; page_index <= group_last; ++page_index) {
                const Manager* const manager = top_tier[page_index];
                if (manager == nullptr || manager->cpu_set_stamp > epoch) {
                    return false;
                }
            }
        }
        return true;
    }

    /// Mark region as CPU modified, notifying the device_tracker about this change
    void MarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        ++cpu_set_epoch;
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            Stamp(manager);
            manager->ChangeRegionState(Type::CPU, true, manager->cpu_addr + offset, size);
        });
    }

    /// As MarkRegionAsCpuModified, for data the GPU's own engines wrote to guest memory (inline
    /// constant buffer data): the pages stay tracked, as no guest CPU write needs to be let
    /// through, and the next upload has nothing to track again.
    void MarkRegionAsWrittenTracked(VAddr dirty_cpu_addr, u64 query_size) {
        ++cpu_set_epoch;
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            Stamp(manager);
            manager->MarkWrittenTracked(manager->cpu_addr + offset, size);
        });
    }

    /// Unmark region as CPU modified, notifying the device_tracker about this change
    void UnmarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::CPU, false, manager->cpu_addr + offset, size);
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
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            const VAddr cpu_address = manager->cpu_addr + offset;
            Stamp(manager);
            manager->ChangeRegionState(Type::CachedCPU, true, cpu_address, size);
            cached_pages.insert(u32(cpu_address >> HIGHER_PAGE_BITS));
        });
    }

    /// Flushes cached CPU writes, and notify the device_tracker about the deltas
    void FlushCachedWrites(VAddr query_cpu_addr, u64 query_size) noexcept {
        ++cpu_set_epoch;
        IteratePages<false>(query_cpu_addr, query_size, [this](Manager* manager, [[maybe_unused]] u64 offset, [[maybe_unused]] size_t size) {
            Stamp(manager);
            manager->FlushCachedWrites();
        });
    }

    void FlushCachedWrites() noexcept {
        ++cpu_set_epoch;
        for (auto id : cached_pages) {
            Stamp(top_tier[id]);
            top_tier[id]->FlushCachedWrites();
        }
        cached_pages.clear();
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified
    template <typename Func>
    void ForEachUploadRange(VAddr query_cpu_range, u64 query_size, Func&& func) {
        const auto visit = [this, &func](Manager* manager, u64 offset, size_t size) {
            // EDEN_NX2_SYNC_SKIP: no call when no covered word can hold CPU or Untracked bits.
            if (manager->MayHaveCpuDirtyWords(offset, size)) {
                manager->ForEachModifiedRange(Type::CPU, true, manager->cpu_addr + offset, size,
                                              func);
            }
            if (Manager::num_words <= 64 && manager->cpu_dirty_words == 0) {
                const size_t index = static_cast<size_t>(manager->cpu_addr >> HIGHER_PAGE_BITS);
                maybe_cpu_dirty[index / 64] &= ~(u64{1} << (index % 64));
            }
        };
        const u64 query_end = query_cpu_range + query_size;
        const size_t last = static_cast<size_t>((query_end - 1) >> HIGHER_PAGE_BITS);
        if (!g_nx2_sync_regions || query_size == 0 || last >= NUM_HIGH_PAGES) {
            IteratePages<true>(query_cpu_range, query_size, visit);
            return;
        }
        // EDEN_NX2_SYNC_REGIONS: only the regions that may hold CPU or Untracked bits. A table
        // binding spans ~256 of them, and a synchronization the memo could not skip walked them
        // all for the one or two written since.
        size_t index = static_cast<size_t>(query_cpu_range >> HIGHER_PAGE_BITS);
        while (index <= last) {
            const u64 bits = maybe_cpu_dirty[index / 64] >> (index % 64);
            if (bits == 0) {
                index = (index / 64 + 1) * 64;
                continue;
            }
            index += static_cast<size_t>(std::countr_zero(bits));
            if (index > last) {
                break;
            }
            const VAddr begin = (std::max)(query_cpu_range, VAddr{index} << HIGHER_PAGE_BITS);
            const VAddr end = (std::min)(query_end, VAddr{index + 1} << HIGHER_PAGE_BITS);
            IteratePages<true>(begin, end - begin, visit);
            ++index;
        }
    }

    /// ForEachUploadRange over a range whose pages held no CPU or Untracked bit as of 'epoch' (as
    /// UnsetSince): only its regions stamped later (or not made) can hold one now, so only those
    /// are walked, with the same result.
    template <typename Func>
    void ForEachUploadRangeSince(VAddr query_cpu_range, u64 query_size, u64 epoch, Func&& func) {
        if (query_size == 0 || epoch == cpu_set_epoch) {
            return;
        }
        const VAddr query_end = query_cpu_range + query_size;
        const size_t first = static_cast<size_t>(query_cpu_range >> HIGHER_PAGE_BITS);
        const size_t last = static_cast<size_t>((query_end - 1) >> HIGHER_PAGE_BITS);
        if (last >= NUM_HIGH_PAGES) {
            ForEachUploadRange(query_cpu_range, query_size, func);
            return;
        }
        size_t page_index = first;
        while (page_index <= last) {
            const size_t group = page_index >> GROUP_BITS;
            const size_t group_last = (std::min)(last, ((group + 1) << GROUP_BITS) - 1);
            const size_t low = page_index & ((size_t{1} << GROUP_BITS) - 1);
            const size_t count = group_last - page_index + 1;
            const u64 wanted = (count == 64 ? ~u64{0} : ((u64{1} << count) - 1)) << low;
            if (group_stamp[group] <= epoch && (group_regions[group] & wanted) == wanted) {
                page_index = group_last + 1;
                continue;
            }
            for (; page_index <= group_last; ++page_index) {
                const Manager* const manager = top_tier[page_index];
                if (manager != nullptr && manager->cpu_set_stamp <= epoch) {
                    continue;
                }
                const VAddr begin = (std::max)(query_cpu_range, VAddr{page_index} << HIGHER_PAGE_BITS);
                const VAddr end = (std::min)(query_end, VAddr{page_index + 1} << HIGHER_PAGE_BITS);
                ForEachUploadRange(begin, end - begin, func);
            }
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
    template <bool create_region_on_fail, typename Func>
    bool IteratePages(VAddr cpu_address, size_t size, Func&& func) {
        using FuncReturn = typename std::invoke_result<Func, Manager*, u64, size_t>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & HIGHER_PAGE_MASK};
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                std::min<std::size_t>(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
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
                std::min<std::size_t>(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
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
        ++cpu_set_epoch;
        Stamp(top_tier[page_index]);
        group_regions[page_index >> GROUP_BITS] |= u64{1}
                                                   << (page_index & ((size_t{1} << GROUP_BITS) - 1));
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

    /// Stamps a region a call that may set CPU, CachedCPU or Untracked bits visits (CpuSetEpoch),
    /// and its group: epochs only grow, so a group's stamp is its regions' latest.
    void Stamp(Manager* manager) noexcept {
        manager->cpu_set_stamp = cpu_set_epoch;
        const size_t index = static_cast<size_t>(manager->cpu_addr >> HIGHER_PAGE_BITS);
        maybe_cpu_dirty[index / 64] |= u64{1} << (index % 64);
        group_stamp[index >> GROUP_BITS] = cpu_set_epoch;
    }

    std::array<Manager*, NUM_HIGH_PAGES> top_tier{};
    /// EDEN_NX2_SYNC_REGIONS: bit i is clear only while region i exists and holds no CPU or
    /// Untracked bit (Stamp sets it, ForEachUploadRange clears it on a clean region).
    std::array<u64, NUM_HIGH_PAGES / 64> maybe_cpu_dirty{};
    std::array<u64, NUM_GROUPS> group_stamp{};   ///< Latest stamp of a region in the group
    std::array<u64, NUM_GROUPS> group_regions{}; ///< Bit per region of the group made
    std::deque<std::array<Manager, MANAGER_POOL_SIZE>> manager_pool;
    std::deque<Manager*> free_managers;
    ::Common::unordered_set<u32> cached_pages;
    DeviceTracker* device_tracker = nullptr;
    /// See CpuSetEpoch; starts at 1 so that 0 never matches.
    u64 cpu_set_epoch = 1;
};

} // namespace VideoCommon
