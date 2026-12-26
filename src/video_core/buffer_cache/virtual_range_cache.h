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
#include "common/nx2_switch.h"
#include "video_core/buffer_cache/storage_descriptor.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_profile.h"

namespace VideoCommon {

struct VirtualSegment {
    GPUVAddr gpu_addr;
    DAddr device_addr;
    u32 size;
};

/// Nearly every range has one segment, and the cache keeps up to 65,536 of these.
using VirtualSegments = boost::container::small_vector<VirtualSegment, 1>;

/// EDEN_NX2_SSBO_MEMO=0: storage buffer bindings and their virtual ranges are resolved again for
/// every draw, as before.
[[nodiscard]] inline bool Nx2SsboMemo() noexcept {
    static Common::Nx2Switch::Cache<bool> cache;
    return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_SSBO_MEMO");
}

/// A range inside a mapping run an earlier page table walk found is answered without walking it
/// again. EDEN_NX2_RANGE_RUNS=1, on for The Duskbloods network test (core/nx2_game_defaults.h): in
/// Donkey Kong Bananza a run answers only 1-2% of the queries, and the others search the runs too.
[[nodiscard]] inline bool Nx2RangeRuns() noexcept {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_RANGE_RUNS");
        return value != nullptr && value[0] != '0';
    });
}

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
            Clear();
        }
        const size_t as_id = memory.GetID();
        const u64 key = MakeKey(as_id, gpu_addr);
        const auto it = entries.find(key);
        if (it != entries.end() && it->second.as_id == as_id && it->second.gpu_addr == gpu_addr &&
            StillMapped(it->second)) {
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
        entry.unmaps_seen = static_cast<u32>(applied.size());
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
                                           u32 size, bool reuse_single = false) {
        if (!Nx2SsboMemo()) {
            const VirtualSegments* const found = Query(memory, gpu_addr, size);
            return found != nullptr && found->size() >= 2 ? found : nullptr;
        }
        // Query's own upkeep first, in its order; the remembered answer stands for its lookup.
        if (has_deferred.load(std::memory_order_acquire)) {
            ApplyDeferred();
        }
        if (entries.size() > MAX_ENTRIES) {
            Clear();
        }
        const size_t as_id = memory.GetID();
        // Like Lichii, retain single-range results across unrelated map insertions.
        // Only store values here. Pointers into entries still require the changes check.
        SingleStorageRange* single = nullptr;
        const bool use_runs = Nx2RangeRuns();
        // Read before resolving: a change meanwhile leaves an answer no later call matches.
        const u64 epoch = reuse_single || use_runs ? memory.MappingEpoch() : 0;
        const u64 serial = unmaps;
        if (reuse_single) {
            single = &single_ranges[(gpu_addr * 0x9e3779b97f4a7c15ULL) >> 55];
            if (single->Covers(gpu_addr, as_id, epoch, serial, size)) {
                Nx2Profile::Add(Nx2Profile::Counter::SingleStorageHits, 1);
                return nullptr;
            }
        }
        FrontEntry& front =
            front_entries[static_cast<size_t>((gpu_addr >> 8) ^ (gpu_addr >> 20)) &
                          (FRONT_SIZE - 1)];
        if (use_runs) {
            CountQuery();
        }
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
        if (use_runs && InRun(as_id, epoch, gpu_addr, size)) {
            ++stats.run_hits;
            // Query is what else fills this: without it a run's range missed it on every bind.
            if (single) {
                *single = {gpu_addr, as_id, epoch, serial, size};
            }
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
        if (single && found && found->size() == 1) {
            *single = {gpu_addr, as_id, epoch, serial, size};
        }
        const VirtualSegments* const multi =
            found != nullptr && found->size() >= 2 ? found : nullptr;
        if (use_runs && changes != changes_before) {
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
        u32 unmaps_seen{}; ///< How many of `applied` this entry is known to survive
    };

    struct DeferredUnmap {
        size_t as_id;
        GPUVAddr gpu_addr;
        u64 size;
    };

    static u64 MakeKey(size_t as_id, GPUVAddr gpu_addr) {
        return (static_cast<u64>(as_id) << 48) ^ gpu_addr;
    }

    void Clear() {
        entries.clear();
        applied.clear();
        ++changes;
    }

    /// Entries are checked against new unmaps when they are next looked up: walking all of them
    /// for each unmap stalled the frame it came in.
    void ApplyDeferred() {
        ++unmaps;
        ++changes;
        std::scoped_lock lock{deferred_mutex};
        has_deferred.store(false, std::memory_order_release);
        if (deferred_overflow || applied.size() + deferred.size() > MAX_DEFERRED) {
            Clear();
        } else if (!entries.empty()) {
            applied.insert(applied.end(), deferred.begin(), deferred.end());
        }
        deferred.clear();
        deferred_overflow = false;
    }

    /// Whether no unmap since the entry was made or last checked touches it.
    bool StillMapped(Entry& entry) const {
        const GPUVAddr entry_end = entry.gpu_addr + entry.size;
        for (; entry.unmaps_seen < applied.size(); ++entry.unmaps_seen) {
            const DeferredUnmap& unmap = applied[entry.unmaps_seen];
            if (unmap.as_id == entry.as_id && entry.gpu_addr < unmap.gpu_addr + unmap.size &&
                unmap.gpu_addr < entry_end) {
                return false;
            }
        }
        return true;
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
                 stats.queries - stats.front_hits - stats.run_hits - stats.walks);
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
    /// Bumped whenever entries gains, replaces or loses an entry (clear included) or an unmap may
    /// have outdated one. Starts above the zero of unused front entries.
    u64 changes = 1;
    u64 unmaps{};
    std::array<SingleStorageRange, 512> single_ranges{};
    std::array<FrontEntry, FRONT_SIZE> front_entries{};
    std::vector<DeferredUnmap> applied; ///< Unmaps since entries was last cleared
    std::vector<DeferredUnmap> deferred;
    std::mutex deferred_mutex;
    std::atomic<bool> has_deferred{false};
    bool deferred_overflow{};
};

} // namespace VideoCommon
