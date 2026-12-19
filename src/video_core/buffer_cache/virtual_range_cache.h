// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/container/unordered_map.h"
#include "video_core/memory_manager.h"

namespace VideoCommon {

struct VirtualSegment {
    GPUVAddr gpu_addr;
    DAddr device_addr;
    u32 size;
};

using VirtualSegments = boost::container::small_vector<VirtualSegment, 8>;

/// EDEN_NX2_SSBO_MEMO=0: storage buffer bindings and their virtual ranges are resolved again for
/// every draw, as before. Read once at startup (per-draw paths test it).
inline const bool g_nx2_ssbo_memo = [] {
    const char* value = std::getenv("EDEN_NX2_SSBO_MEMO");
    return value == nullptr || value[0] != '0';
}();

class VirtualRangeCache {
public:
    // Bananza's heavy areas bind more than 8192 distinct storage ranges a frame; with that
    // limit the cache cleared itself about 11 times a second and nearly every query missed.
    static constexpr size_t MAX_ENTRIES = 65536;
    static constexpr size_t MAX_DEFERRED = 4096;

    const VirtualSegments* Query(Tegra::MemoryManager& memory, GPUVAddr gpu_addr, u32 size) {
        if (has_deferred.load(std::memory_order_acquire)) {
            ApplyDeferred();
        }
        if (entries.size() > MAX_ENTRIES) {
            entries.clear();
            ++changes;
        }
        const size_t as_id = memory.GetID();
        const u64 key = MakeKey(as_id, gpu_addr);
        const auto it = entries.find(key);
        if (it != entries.end() && it->second.as_id == as_id && it->second.gpu_addr == gpu_addr) {
            const Entry& cached = it->second;
            // Titles bind one address with several sizes. Keep the page table walk of the
            // longest: its prefixes are contiguous too (one segment may then cover more than asked).
            if (cached.size == size || (cached.segments.size() == 1 && size < cached.size)) {
                return &cached.segments;
            }
        }
        Entry entry{};
        entry.as_id = as_id;
        entry.gpu_addr = gpu_addr;
        entry.size = size;
        const auto ranges = memory.GetSubmappedRange(gpu_addr, size);
        GPUVAddr expected = gpu_addr;
        bool contiguous = true;
        for (const auto& [range_addr, range_size] : ranges) {
            if (range_addr != expected || range_size == 0) {
                contiguous = false;
                break;
            }
            const std::optional<DAddr> device_addr = memory.GpuToCpuAddress(range_addr);
            if (!device_addr || *device_addr == 0) {
                contiguous = false;
                break;
            }
            if (range_size > static_cast<size_t>((std::numeric_limits<u32>::max)())) {
                contiguous = false;
                break;
            }
            entry.segments.push_back(VirtualSegment{
                .gpu_addr = range_addr,
                .device_addr = *device_addr,
                .size = static_cast<u32>(range_size),
            });
            expected += range_size;
        }
        if (!contiguous || expected != gpu_addr + size) {
            entry.segments.clear();
        }
        const auto result = entries.insert_or_assign(key, std::move(entry));
        ++changes;
        return &result.first->second.segments;
    }

    /// Query's segments when the range has two or more of them, else null.
    /// EDEN_NX2_SSBO_MEMO: each draw queried every storage buffer of every stage again, nearly
    /// always to find one segment (~1.3% of the split back on the wide view, in the map lookup).
    /// The answers are remembered, direct-mapped by address, with the change count of entries:
    /// while no entry was added, replaced or dropped, the map is untouched, so Query's lookup
    /// would find the same entry at the same place and return the same segments.
    const VirtualSegments* QueryMultiRange(Tegra::MemoryManager& memory, GPUVAddr gpu_addr,
                                           u32 size) {
        if (!g_nx2_ssbo_memo) {
            const VirtualSegments* const found = Query(memory, gpu_addr, size);
            return found != nullptr && found->size() >= 2 ? found : nullptr;
        }
        // Query's own upkeep first, in its order; the remembered answer stands for its lookup.
        if (has_deferred.load(std::memory_order_acquire)) {
            ApplyDeferred();
        }
        if (entries.size() > MAX_ENTRIES) {
            entries.clear();
            ++changes;
        }
        const size_t as_id = memory.GetID();
        FrontEntry& front =
            front_entries[static_cast<size_t>((gpu_addr >> 8) ^ (gpu_addr >> 20)) &
                          (FRONT_SIZE - 1)];
        CountQuery();
        // A run's answer holds only while the page table does: no entry stands for it, so an
        // unmap over it doesn't move the change count.
        if (front.changes == changes && front.gpu_addr == gpu_addr && front.as_id == as_id &&
            front.size == size &&
            (front.run_epoch == NO_RUN || front.run_epoch == memory.MappingEpoch())) {
            ++stats.front_hits;
            return front.multi;
        }
        // A range inside a run an earlier walk found (one GPU range mapped to one device range, the
        // page table unchanged since) is one segment: Query would walk it to find that again.
        // EDEN_NX2_RANGE_RUNS=0 walks every range the memo missed, as before the runs.
        static const bool use_runs = [] {
            const char* value = std::getenv("EDEN_NX2_RANGE_RUNS");
            return value == nullptr || value[0] != '0';
        }();
        const u64 epoch = memory.MappingEpoch();
        if (use_runs && InRun(as_id, epoch, gpu_addr, size)) {
            ++stats.run_hits;
            // Remembered too: a range bound every draw would otherwise search the runs each time.
            front = FrontEntry{
                .gpu_addr = gpu_addr,
                .changes = changes,
                .as_id = as_id,
                .multi = nullptr,
                .size = size,
                .run_epoch = epoch,
            };
            return nullptr;
        }
        const u64 changes_before = changes;
        const VirtualSegments* const found = Query(memory, gpu_addr, size);
        const VirtualSegments* const multi =
            found != nullptr && found->size() >= 2 ? found : nullptr;
        if (changes != changes_before) {
            ++stats.walks;
            stats.walked_bytes += size;
            stats.multi += multi != nullptr;
            if (found != nullptr) {
                for (const VirtualSegment& segment : *found) {
                    AddRun(as_id, epoch, segment);
                }
            }
        }
        // The count after Query: the entry it returned stays where it is until the count moves.
        front = FrontEntry{
            .gpu_addr = gpu_addr,
            .changes = changes,
            .as_id = as_id,
            .multi = multi,
            .size = size,
        };
        return multi;
    }

    void Unmap(size_t as_id, GPUVAddr gpu_addr, u64 size) {
        if (size == 0) {
            return;
        }
        {
            std::scoped_lock lock{deferred_mutex};
            if (!deferred.empty()) {
                DeferredUnmap& last = deferred.back();
                if (last.as_id == as_id && last.gpu_addr + last.size == gpu_addr) {
                    last.size += size;
                    has_deferred.store(true, std::memory_order_release);
                    return;
                }
            }
            if (deferred.size() >= MAX_DEFERRED) {
                deferred.clear();
                deferred_overflow = true;
            } else {
                deferred.push_back(DeferredUnmap{
                    .as_id = as_id,
                    .gpu_addr = gpu_addr,
                    .size = size,
                });
            }
        }
        has_deferred.store(true, std::memory_order_release);
    }

private:
    struct Entry {
        VirtualSegments segments;
        size_t as_id{};
        GPUVAddr gpu_addr{};
        u32 size{};
    };

    struct DeferredUnmap {
        size_t as_id;
        GPUVAddr gpu_addr;
        u64 size;
    };

    static u64 MakeKey(size_t as_id, GPUVAddr gpu_addr) {
        return (static_cast<u64>(as_id) << 48) ^ gpu_addr;
    }

    void ApplyDeferred() {
        std::vector<DeferredUnmap> pending;
        bool overflow = false;
        {
            std::scoped_lock lock{deferred_mutex};
            has_deferred.store(false, std::memory_order_release);
            pending.swap(deferred);
            overflow = deferred_overflow;
            deferred_overflow = false;
        }
        if (overflow) {
            entries.clear();
            ++changes;
            return;
        }
        if (pending.empty() || entries.empty()) {
            return;
        }
        for (auto it = entries.begin(); it != entries.end();) {
            const Entry& entry = it->second;
            const GPUVAddr entry_end = entry.gpu_addr + entry.size;
            bool overlaps = false;
            for (const DeferredUnmap& unmap : pending) {
                if (unmap.as_id != entry.as_id) {
                    continue;
                }
                if (entry.gpu_addr < unmap.gpu_addr + unmap.size && unmap.gpu_addr < entry_end) {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps) {
                it = entries.erase(it);
                ++changes;
            } else {
                ++it;
            }
        }
    }

    /// A GPU range mapped to one device range (device = gpu + delta), while the page table of
    /// as_id is at epoch.
    struct Run {
        GPUVAddr begin{};
        GPUVAddr end{};
        u64 delta{};
        u64 epoch{};
        size_t as_id{};
    };
    static constexpr size_t RUN_COUNT = 64;

    bool InRun(size_t as_id, u64 epoch, GPUVAddr gpu_addr, u32 size) const {
        const GPUVAddr end = gpu_addr + size;
        for (const Run& run : runs) {
            if (run.end != 0 && run.epoch == epoch && run.as_id == as_id &&
                run.begin <= gpu_addr && end <= run.end) {
                return true;
            }
        }
        return false;
    }

    /// Runs that overlap or touch with the same delta are one run: objects at rising addresses
    /// of one pool then come to be inside a single run.
    void AddRun(size_t as_id, u64 epoch, const VirtualSegment& segment) {
        if (segment.size == 0) {
            return;
        }
        const u64 delta = segment.device_addr - segment.gpu_addr;
        const GPUVAddr end = segment.gpu_addr + segment.size;
        for (Run& run : runs) {
            if (run.end != 0 && run.epoch == epoch && run.as_id == as_id && run.delta == delta &&
                segment.gpu_addr <= run.end && run.begin <= end) {
                run.begin = (std::min)(run.begin, segment.gpu_addr);
                run.end = (std::max)(run.end, end);
                return;
            }
        }
        runs[next_run] = Run{
            .begin = segment.gpu_addr,
            .end = end,
            .delta = delta,
            .epoch = epoch,
            .as_id = as_id,
        };
        next_run = (next_run + 1) % RUN_COUNT;
    }

    /// How QueryMultiRange answered, logged every 2^18 queries.
    struct Stats {
        u64 queries{};
        u64 front_hits{};
        u64 run_hits{};
        u64 walks{};
        u64 walked_bytes{};
        u64 multi{};
    };

    void CountQuery() {
        if ((++stats.queries & ((u64{1} << 18) - 1)) != 0) {
            return;
        }
        LOG_INFO(HW_GPU,
                 "Storage range queries: {} | memo {} | inside a run {} | walked {} ({} MiB, {} "
                 "with several segments) | other lookups {}",
                 stats.queries, stats.front_hits, stats.run_hits, stats.walks,
                 stats.walked_bytes >> 20, stats.multi,
                 stats.queries - 1 - stats.front_hits - stats.run_hits - stats.walks);
        stats = Stats{};
    }

    std::array<Run, RUN_COUNT> runs{};
    size_t next_run{};
    Stats stats{};

    /// A QueryMultiRange answer (EDEN_NX2_SSBO_MEMO), valid while changes holds.
    struct FrontEntry {
        GPUVAddr gpu_addr{};
        u64 changes{};
        size_t as_id{};
        const VirtualSegments* multi{};
        u32 size{};
        /// The mapping epoch of a run's answer, NO_RUN for Query's.
        u64 run_epoch = NO_RUN;
    };
    static constexpr u64 NO_RUN = ~u64{0};
    static constexpr size_t FRONT_SIZE = 128;

    ::Common::unordered_map<u64, Entry> entries;
    /// Bumped whenever entries gains, replaces or loses an entry (clear included). Starts above
    /// the zero of unused front entries.
    u64 changes = 1;
    std::array<FrontEntry, FRONT_SIZE> front_entries{};
    std::vector<DeferredUnmap> deferred;
    std::mutex deferred_mutex;
    std::atomic<bool> has_deferred{false};
    bool deferred_overflow{};
};

} // namespace VideoCommon
