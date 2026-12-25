// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include "common/container/unordered_map.h"
#include <utility>

#include "common/assert.h"
#include "common/bit_field.h"
#include "common/common_types.h"
#include "common/nx2_switch.h"
#include "video_core/control/channel_state_cache.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/query_cache/query_base.h"
#include "video_core/query_cache/types.h"

namespace VideoCore {
class RasterizerInterface;
}

namespace Tegra {
class GPU;
}

namespace VideoCommon {

struct LookupData {
    VAddr address;
    QueryBase* found_query;
};

template <typename Traits>
class QueryCacheBase : public VideoCommon::ChannelSetupCaches<VideoCommon::ChannelInfo> {
    using RuntimeType = typename Traits::RuntimeType;

public:
    union QueryLocation {
        BitField<27, 5, u32> stream_id;
        BitField<0, 27, u32> query_id;
        u32 raw;

        std::pair<size_t, size_t> unpack() const {
            return {static_cast<size_t>(stream_id.Value()), static_cast<size_t>(query_id.Value())};
        }
    };

    explicit QueryCacheBase(Tegra::GPU& gpu, VideoCore::RasterizerInterface& rasterizer_,
                            Tegra::MaxwellDeviceMemoryManager& device_memory_,
                            RuntimeType& runtime_);

    ~QueryCacheBase();

    void InvalidateRegion(VAddr addr, std::size_t size) {
        IterateCache<true>(addr, size,
                           [this](QueryLocation location) { InvalidateQuery(location); });
    }

    void FlushRegion(VAddr addr, std::size_t size) {
        bool result = false;
        // Visits every query in the range: each final value not written yet is written here.
        IterateCache<false>(addr, size, [this, &result](QueryLocation location) {
            result |= SemiFlushQueryDirty(location);
        });
        if (result) {
            RequestGuestHostSync();
            // The read that got here disarmed the page: its next read must flush again.
            ArmReadTrap(addr, size);
        }
    }

    static u64 BuildMask(std::span<const QueryType> types) {
        u64 mask = 0;
        for (auto query_type : types) {
            mask |= 1ULL << (static_cast<u64>(query_type));
        }
        return mask;
    }

    /// Whether a query result is cached for any byte of the region (InvalidateRegion would
    /// cancel its write).
    [[nodiscard]] bool HoldsQueries(VAddr addr, std::size_t size) {
        bool result = false;
        IterateCache<false>(addr, size, [&result](QueryLocation) { result = true; });
        return result;
    }

    /// Return true when a CPU region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(VAddr addr, size_t size) {
        bool result = false;
        IterateCache<false>(addr, size, [this, &result](QueryLocation location) {
            result |= IsQueryDirty(location);
            return result;
        });
        return result;
    }

    void CounterEnable(QueryType counter_type, bool is_enabled);

    void CounterReset(QueryType counter_type);

    void CounterClose(QueryType counter_type);

    void CounterReport(GPUVAddr addr, QueryType counter_type, QueryPropertiesFlags flags,
                       u32 payload, u32 subreport);

    /// A semaphore release's value (and timestamp, which it returns) to guest memory, now. With
    /// EDEN_NX2_FENCES_TO_C the rasterizer calls it instead of CounterReport and syncs the value
    /// to the GPU's copy itself.
    u64 WritePayload(DAddr cpu_addr, bool has_timestamp, u32 payload, bool is_fence);

    void NotifyWFI();

    bool AccelerateHostConditionalRendering();
    /// AccelerateHostConditionalRendering for an override or mode that reads no memory.
    void EndHostConditionalRendering();

    /// The payload of the newest semaphore release to cpu_addr that the GPU processed but whose
    /// guest write still waits for the host GPU to finish the work before it (fences, and every
    /// release in accurate GPU mode).
    std::optional<u32> PendingRelease(DAddr cpu_addr);

    /// EDEN_NX2_REPORT_WAIT: counts `write`, a read-modify-write of the word, among the releases
    /// still pending there. False when none is: the word is up to date and `write` can run now.
    [[nodiscard]] bool OrderAfterPending(DAddr cpu_addr, std::function<void()>& write);

    // Async downloads
    void CommitAsyncFlushes();

    bool HasUncommittedFlushes() const;

    /// Whether a new fence has queries to flush or host writes to sync for this cache.
    bool HasPendingFenceWork() const;

    bool ShouldWaitAsyncFlushes();

    void PopAsyncFlushes();

    void NotifySegment(bool resume);

    void BindToChannel(s32 id) override;

protected:
    template <bool remove_from_cache, typename Func>
    void IterateCache(VAddr addr, std::size_t size, Func&& func) {
        // invoke_result_t: with invoke_result (the trait, never bool) the early stop of
        // IsRegionGpuModified never happened and every query of the range was visited.
        static constexpr bool RETURNS_BOOL =
            std::is_same_v<std::invoke_result_t<Func, QueryLocation>, bool>;
        const u64 addr_begin = addr;
        const u64 addr_end = addr_begin + size;

        const u64 page_end = addr_end >> Core::DEVICE_PAGEBITS;
        // EDEN_NX2_QUERY_BOUNDS: pages outside the lowest and highest page that ever held a
        // query have none (every pre-draw invalidation range and inline write comes here):
        // nothing to visit, so no lock. =0 always takes the lock and looks.
        static Common::Nx2Switch::Cache<bool> skip_outside_cache;
        const bool skip_outside =
            Common::Nx2Switch::DefaultOnCached(skip_outside_cache, "EDEN_NX2_QUERY_BOUNDS");
        if (skip_outside &&
            (page_end < lowest_query_page.load(std::memory_order_acquire) ||
             (addr_begin >> Core::DEVICE_PAGEBITS) >
                 highest_query_page.load(std::memory_order_acquire))) {
            return;
        }
        std::scoped_lock lock(cache_mutex);
        for (u64 page = addr_begin >> Core::DEVICE_PAGEBITS; page <= page_end; ++page) {
            const u64 page_start = page << Core::DEVICE_PAGEBITS;
            const auto in_range = [page_start, addr_begin, addr_end](const u32 query_location) {
                const u64 cache_begin = page_start + query_location;
                const u64 cache_end = cache_begin + sizeof(u32);
                return cache_begin < addr_end && addr_begin < cache_end;
            };
            const auto& it = cached_queries.find(page);
            if (it == std::end(cached_queries)) {
                continue;
            }
            auto& contents = it->second;
            for (auto& query : contents) {
                if (!in_range(query.first)) {
                    continue;
                }
                if constexpr (RETURNS_BOOL) {
                    if (func(query.second)) {
                        return;
                    }
                } else {
                    func(query.second);
                }
            }
            if constexpr (remove_from_cache) {
                const auto in_range2 = [&](const std::pair<u32, QueryLocation>& pair) {
                    return in_range(pair.first);
                };
                erase_if(contents, in_range2);
            }
        }
    }

    using ContentCache = ::Common::unordered_map<u64, ::Common::unordered_map<u32, QueryLocation>>;

    void InvalidateQuery(QueryLocation location);
    bool IsQueryDirty(QueryLocation location);
    bool SemiFlushQueryDirty(QueryLocation location);
    void RequestGuestHostSync();
    void ArmReadTrap(VAddr addr, std::size_t size);
    void UnregisterPending();
    void FinishPendingWrite(DAddr cpu_addr);

    ::Common::unordered_map<u64, ::Common::unordered_map<u32, QueryLocation>> cached_queries;
    std::mutex cache_mutex;
    /// EDEN_NX2_QUERY_FENCE_HOLD (unset: on for The Duskbloods network test): a fence-flagged
    /// report stays registered until its fence runs, and that fence is never skipped or run at
    /// once, as at Balanced. Decided per emulation session, when the cache is made.
    const bool hold_fence_reports;
    /// Lowest and highest page ever added to cached_queries (never shrink; written under
    /// cache_mutex, read without it by IterateCache).
    std::atomic<u64> lowest_query_page{~u64{}};
    std::atomic<u64> highest_query_page{};

    /// Releases not written to guest memory yet (PendingRelease). Written on the GPU thread,
    /// erased by the fence that writes them.
    struct PendingWrites {
        u32 payload{}; ///< The newest release's
        u32 writes{};  ///< Not landed yet
    };
    ::Common::unordered_map<DAddr, PendingWrites> pending_releases;
    std::mutex pending_releases_mutex;

    struct QueryCacheBaseImpl;
    friend struct QueryCacheBaseImpl;
    friend RuntimeType;

    std::unique_ptr<QueryCacheBaseImpl> impl;
};

} // namespace VideoCommon
