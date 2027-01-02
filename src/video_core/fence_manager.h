// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>
#include <queue>

#include "common/common_types.h"
#include "common/nx2_reactive.h"
#include "common/nx2_sync_diag.h"
#include "common/settings.h"
#include "common/thread.h"
#include "video_core/delayed_destruction_ring.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/gpu.h"
#include "video_core/host1x/host1x.h"
#include "video_core/host1x/syncpoint_manager.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_reactive_flush.h"
#include "video_core/nx2_stages.h"
#include "video_core/query_cache/fence_operations.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

class FenceBase {
public:
    explicit FenceBase(bool is_stubbed_) : is_stubbed{is_stubbed_} {}

    bool IsStubbed() const {
        return is_stubbed;
    }

protected:
    bool is_stubbed;
};

template <typename Traits>
class FenceManager {
    using TFence = typename Traits::FenceType;
    using TTextureCache = typename Traits::TextureCacheType;
    using TBufferCache = typename Traits::BufferCacheType;
    using TQueryCache = typename Traits::QueryCacheType;
    static constexpr bool can_async_check = Traits::HAS_ASYNC_CHECK;

public:
    /// Notify the fence manager about a new frame
    void TickFrame() {
        std::unique_lock lock(ring_guard);
        delayed_destruction_ring.Tick();
        // EDEN_NX2_RX_COALESCE: copy backs left uncommitted go with the frame's next fence.
        if (coalesce_on) {
            coalesce_force.store(true, std::memory_order_relaxed);
        }
    }

    // Unlike other fences, this one doesn't
    void SignalOrdering() {
        if constexpr (!can_async_check) {
            TryReleasePendingFences<false>();
        }
        std::scoped_lock lock{buffer_cache.mutex};
        buffer_cache.AccumulateFlushes();
    }

    void SignalReference() {
        std::function<void()> do_nothing([] {});
        SignalFence(std::move(do_nothing));
    }

    void SyncOperation(std::function<void()>&& func, FenceOperation op = FenceOperation::Other) {
        // Not only the GPU thread queues these (query cache work runs elsewhere too), while
        // SignalFence moves the list into pending_operations: unguarded, the list was corrupted
        // and the fencing thread crashed walking it. Its own lock, held for no callbacks.
        std::scoped_lock lock{uncommitted_guard};
        uncommitted_operations.emplace_back(std::move(func));
        operation_kinds.Add(op);
    }

    /// `buffer_committed` (EDEN_NX2_FENCES_TO_C, C): B made the buffer cache's part, committed or
    /// not (CommitBufferStaged), and invalidates its caches itself; no query sync is pending. The
    /// buffer cache is left alone, its mutex is B's.
    void SignalFence(std::function<void()>&& func,
                     std::optional<bool> buffer_committed = std::nullopt) {
        Nx2Profile::Scope profile_scope{Nx2Profile::Zone::Fence};
        // EDEN_NX2_REACTIVE_STATS: the fence's count and time, by part (common/nx2_reactive.h).
        const bool stats = Common::Nx2Reactive::StatsEnabled();
        const s64 start_ns = stats ? Common::Nx2Reactive::NowNs() : 0;
        // A fence that writes a fence-flagged query report runs its write in fence order, after
        // the downloads committed before it, as at high GPU accuracy: run at once, Orbitals' split
        // screen draws with older or newer data. With nothing to download the fence stays stubbed.
        const bool delay_fence =
            VideoCore::g_signaling_query_report_fence ||
            (!buffer_committed &&
             (Settings::IsGPUFenceBehaviorDefault()
                  ? Settings::IsGPULevelHigh()
                  : Settings::IsGPUFenceBehaviorBalanced() || Settings::IsGPUFenceBehaviorAccurate()));
        if constexpr (!can_async_check) {
            TryReleasePendingFences<false>();
        }
        auto [should_flush, committed_flushes, state_deferred] =
            CommitCacheFlushes(delay_fence, buffer_committed);
        if (stats) [[unlikely]] {
            CountCommit(start_ns, committed_flushes);
        }
        if (!delay_fence && committed_flushes == 0 && SkipEmptyFence()) {
            Nx2Profile::Scope skipped_scope{Nx2Profile::Zone::FenceSkipped};
            func();
            if (!buffer_committed) {
                rasterizer.InvalidateGPUCache();
            }
            if (stats) [[unlikely]] {
                Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::FencesSkipped, 1);
                CountFence(start_ns);
            }
            return;
        }
        skipped_fences = 0;
        should_flush |= query_cache.HasUncommittedFlushes();
        query_cache.CommitAsyncFlushes();
        // Freeze the callback batch before finalizing a stub. Another producer may
        // have appended a guest write since the buffer decision. Never take the
        // buffer mutex while holding the operation queue or fence thread lock.
        bool restore_commit = false;
        auto operations = [&] {
            std::scoped_lock lock{uncommitted_guard};
            restore_commit = state_deferred && (should_flush || !operation_kinds.CanReleaseState());
            if (delay_fence) {
                uncommitted_operations.emplace_back(std::move(func));
            }
            operation_kinds = {};
            auto batch = std::move(uncommitted_operations);
            uncommitted_operations.clear();
            return batch;
        }();
        if (restore_commit) {
            Nx2Stages::CheckBufferLock("FenceManager::SignalFence");
            std::scoped_lock lock{buffer_cache.mutex};
            buffer_cache.CommitAsyncFlushes();
            deferred_fences = 0;
            committed_flushes |= BufferFlushes;
            should_flush = true;
            if (stats) {
                using C = Common::Nx2Reactive::Counter;
                Common::Nx2Reactive::Add(C::QueryStateRestored, 1);
                Common::Nx2Reactive::Add(C::FencesBufferCommit, 1);
                Common::Nx2Reactive::Add(C::CommitOperation, 1);
            }
        } else if (state_deferred && stats) {
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::QueryStateDeferred, 1);
        }
        TFence new_fence = CreateFence(!should_flush);
        if constexpr (can_async_check) {
            guard.lock();
        }
        pending_operations.emplace_back(std::move(operations));
        pending_flushes.push_back(committed_flushes);
        const s64 submit_ns = stats ? Common::Nx2Reactive::NowNs() : 0;
        const bool real_fence = !new_fence->IsStubbed();
        QueueFence(new_fence);
        if (!delay_fence) {
            func();
        }
        outstanding_fences.fetch_add(1, std::memory_order_relaxed);
        fences.push(std::move(new_fence));
        // A real fence's Queue submitted already (EDEN_NX2_RX_ONE_SUBMIT, nx2_reactive_flush.h).
        if (should_flush && !(real_fence && one_submit)) {
            rasterizer.FlushCommands();
            if (stats) [[unlikely]] {
                Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::FenceExtraFlushes,
                                         real_fence ? 1 : 0);
            }
        }
        if (stats) [[unlikely]] {
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::FencesReal, real_fence ? 1 : 0);
            Common::Nx2Reactive::Add(
                Common::Nx2Reactive::Counter::FenceSubmitNs,
                static_cast<u64>((std::max)(s64{0}, Common::Nx2Reactive::NowNs() - submit_ns)));
        }
        if constexpr (can_async_check) {
            // The fencing thread waits for the host GPU while it has fences: it needs waking (a
            // system call) only when it waits for fences to be made.
            const bool wake = fence_thread_waiting;
            guard.unlock();
            if (wake) {
                cv.notify_all();
            }
        }
        if (!buffer_committed) {
            rasterizer.InvalidateGPUCache();
        }
        if (stats) [[unlikely]] {
            CountFence(start_ns);
        }
    }

    void SignalSyncPoint(u32 value, std::optional<bool> buffer_committed = std::nullopt) {
        if (Common::Nx2SyncDiag::On()) {
            Common::Nx2SyncDiag::Syncpoints::Get().NoteIncrement(
                value, syncpoint_manager.GetGuestSyncpointValue(value) + 1,
                Common::Nx2SyncDiag::NowNs());
        }
        syncpoint_manager.IncrementGuest(value);
        std::function<void()> func([this, value] { syncpoint_manager.IncrementHost(value); });
        SignalFence(std::move(func), buffer_committed);
    }

    /// B with the buffer cache locked: its part of a fence C signals. `reports`: the fence follows
    /// a semaphore release and takes the copy backs along. Returns whether it committed them.
    [[nodiscard]] bool CommitBufferStaged(bool reports) {
        if (VideoCommon::Nx2AsyncReadback::EarlyDownloads()) {
            buffer_cache.NoteReadBackPoint();
        }
        if (!buffer_cache.HasUncommittedFlushes() ||
            (coalesce_on &&
             !BufferCommitDue(false, reports, Common::Nx2Reactive::Counter::CommitPendingQuery))) {
            return false;
        }
        buffer_cache.CommitAsyncFlushes();
        return true;
    }

    /// C: whether a write in fence order may run now, without a fence: none made before is still to
    /// run, and this one would carry nothing. `buffer_committed` as in SignalFence.
    [[nodiscard]] bool NothingAhead(bool buffer_committed) {
        if (buffer_committed || outstanding_fences.load(std::memory_order_acquire) != 0) {
            return false;
        }
        {
            std::scoped_lock lock{texture_cache.mutex};
            if (texture_cache.HasUncommittedFlushes() || texture_cache.HasAsyncFlushWork()) {
                return false;
            }
        }
        return SkipEmptyFence();
    }

    /// The next fence follows a semaphore release whose value was already synced.
    void NoteReports() {
        reports_synced = true;
    }

    void WaitPendingFences([[maybe_unused]] bool force) {
        if constexpr (!can_async_check) {
            TryReleasePendingFences<true>();
        } else {
            if (!force) {
                return;
            }
            std::mutex wait_mutex;
            std::condition_variable wait_cv;
            std::atomic<bool> wait_finished{};
            std::function<void()> func([&] {
                std::scoped_lock lk(wait_mutex);
                wait_finished.store(true, std::memory_order_relaxed);
                wait_cv.notify_all();
            });
            SignalFence(std::move(func));
            std::unique_lock lk(wait_mutex);
            wait_cv.wait(
                lk, [&wait_finished] { return wait_finished.load(std::memory_order_relaxed); });
        }
    }

protected:
    explicit FenceManager(VideoCore::RasterizerInterface& rasterizer_, Tegra::GPU& gpu_,
                          TTextureCache& texture_cache_, TBufferCache& buffer_cache_,
                          TQueryCache& query_cache_)
        : rasterizer{rasterizer_}, gpu{gpu_}, syncpoint_manager{gpu.Host1x().GetSyncpointManager()},
          texture_cache{texture_cache_}, buffer_cache{buffer_cache_}, query_cache{query_cache_} {
        if constexpr (can_async_check) {
            fence_thread =
                std::jthread([this](std::stop_token token) { ReleaseThreadFunc(token); });
        }
    }

    virtual ~FenceManager() {
        if constexpr (can_async_check) {
            {
                std::scoped_lock lock{guard};
                fence_thread.request_stop();
            }
            cv.notify_all();
            fence_thread.join();
        }
    }

    /// Creates a Fence Interface, does not create a backend fence if 'is_stubbed' is
    /// true
    virtual TFence CreateFence(bool is_stubbed) = 0;
    /// Queues a fence into the backend if the fence isn't stubbed.
    virtual void QueueFence(TFence& fence) = 0;
    /// Notifies that the backend fence has been signaled/reached in host GPU.
    virtual bool IsFenceSignaled(TFence& fence) const = 0;
    /// Waits until a fence has been signalled by the host GPU.
    virtual void WaitFence(TFence& fence) = 0;

    VideoCore::RasterizerInterface& rasterizer;
    Tegra::GPU& gpu;
    Tegra::Host1x::SyncpointManager& syncpoint_manager;
    TTextureCache& texture_cache;
    TBufferCache& buffer_cache;
    TQueryCache& query_cache;

private:
    template <bool force_wait>
    void TryReleasePendingFences() {
        while (!fences.empty()) {
            TFence& current_fence = fences.front();
            if (ShouldWait() && !IsFenceSignaled(current_fence)) {
                if constexpr (force_wait) {
                    WaitFence(current_fence);
                } else {
                    return;
                }
            }
            PopAsyncFlushes(pending_flushes.front());
            pending_flushes.pop_front();
            auto operations = std::move(pending_operations.front());
            pending_operations.pop_front();
            for (auto& operation : operations) {
                operation();
            }
            {
                std::unique_lock lock(ring_guard);
                delayed_destruction_ring.Push(std::move(current_fence));
            }
            fences.pop();
            outstanding_fences.fetch_sub(1, std::memory_order_release);
        }
    }

    void ReleaseThreadFunc(std::stop_token stop_token) {
        Common::SetCurrentThreadName("GPUFencingThread");
        Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
        Common::SetCurrentThreadToPerformanceCores();

        // Every fence the host GPU has already passed is released together: Switch 2 titles
        // signal thousands a second and the host GPU completes them in bursts, so each cache's
        // lock is taken once per burst instead of once per fence (the GPU thread, which holds
        // them for nearly every command, spun, slept and woke this thread for each one).
        // EDEN_NX2_FENCE_BATCH=0: one fence at a time (for comparisons).
        static const size_t MaxBatch = [] {
            const char* value = std::getenv("EDEN_NX2_FENCE_BATCH");
            return value != nullptr && value[0] == '0' ? size_t{1} : size_t{64};
        }();
        struct Released {
            TFence fence;
            std::deque<std::function<void()>> operations;
            u8 flushes;
        };
        std::vector<Released> batch;
        batch.reserve(MaxBatch);
        const auto take_front = [&] {
            batch.push_back({std::move(fences.front()), std::move(pending_operations.front()),
                             pending_flushes.front()});
            fences.pop();
            pending_operations.pop_front();
            pending_flushes.pop_front();
        };
        while (!stop_token.stop_requested()) {
            {
                std::unique_lock lock(guard);
                cv.wait(lock, [&] {
                    fence_thread_waiting = !stop_token.stop_requested() && fences.empty();
                    return !fence_thread_waiting;
                });
                fence_thread_waiting = false;
                if (stop_token.stop_requested()) [[unlikely]] {
                    return;
                }
                take_front();
            }
            if (!batch.front().fence->IsStubbed()) {
                WaitFence(batch.front().fence);
            }
            {
                std::unique_lock lock(guard);
                while (batch.size() < MaxBatch && !fences.empty() &&
                       (fences.front()->IsStubbed() || IsFenceSignaled(fences.front()))) {
                    take_front();
                }
            }
            size_t texture_pops = 0;
            size_t buffer_pops = 0;
            for (const Released& released : batch) {
                texture_pops += (released.flushes & TextureFlushes) != 0 ? 1 : 0;
                buffer_pops += (released.flushes & BufferFlushes) != 0 ? 1 : 0;
            }
            VideoCommon::Nx2AsyncReadback::t_finished_reads_only = true;
            if (texture_pops != 0) {
                std::scoped_lock lock{texture_cache.mutex};
                for (size_t i = 0; i < texture_pops; ++i) {
                    texture_cache.PopAsyncFlushes();
                }
            }
            if (buffer_pops != 0) {
                const bool stats = Common::Nx2Reactive::StatsEnabled();
                const s64 wait_ns = stats ? Common::Nx2Reactive::NowNs() : 0;
                bool notify_copy_back = false;
                {
                    std::scoped_lock lock{buffer_cache.mutex};
                    const s64 held_ns = stats ? Common::Nx2Reactive::NowNs() : 0;
                    notify_copy_back = buffer_cache.PopAsyncFlushesBatch(buffer_pops);
                    if (stats) {
                        using Common::Nx2Reactive::Counter;
                        Common::Nx2Reactive::Add(
                            Counter::PopBufferWaitNs,
                            static_cast<u64>((std::max)(s64{0}, held_ns - wait_ns)));
                        Common::Nx2Reactive::Add(
                            Counter::PopBufferNs,
                            static_cast<u64>(
                                (std::max)(s64{0}, Common::Nx2Reactive::NowNs() - held_ns)));
                    }
                }
                if (notify_copy_back) {
                    buffer_cache.NotifyCopyBackWaiters();
                }
            }
            VideoCommon::Nx2AsyncReadback::t_finished_reads_only = false;
            // Queries and operations keep their per-fence order.
            for (Released& released : batch) {
                query_cache.PopAsyncFlushes();
                for (auto& operation : released.operations) {
                    operation();
                }
            }
            outstanding_fences.fetch_sub(batch.size(), std::memory_order_release);
            {
                std::unique_lock lock(ring_guard);
                for (Released& released : batch) {
                    delayed_destruction_ring.Push(std::move(released.fence));
                }
            }
            batch.clear();
        }
    }

    bool ShouldWait() const {
        std::scoped_lock lock{buffer_cache.mutex, texture_cache.mutex};
        return texture_cache.ShouldWaitAsyncFlushes() || buffer_cache.ShouldWaitAsyncFlushes() ||
               query_cache.ShouldWaitAsyncFlushes();
    }

    static constexpr u8 TextureFlushes = 1;
    static constexpr u8 BufferFlushes = 2;

    /// committed: what CommitAsyncFlushes returned for this fence.
    void PopAsyncFlushes(u8 committed) {
        if (committed & TextureFlushes) {
            std::scoped_lock lock{texture_cache.mutex};
            texture_cache.PopAsyncFlushes();
        }
        if (committed & BufferFlushes) {
            bool notify_copy_back = false;
            {
                std::scoped_lock lock{buffer_cache.mutex};
                notify_copy_back = buffer_cache.PopAsyncFlushesBatch(1);
            }
            if (notify_copy_back) {
                buffer_cache.NotifyCopyBackWaiters();
            }
        }
        query_cache.PopAsyncFlushes();
    }

    struct CacheFlushes {
        bool should_flush;  ///< Downloads to wait for: the fence must reach the host GPU
        u8 committed;       ///< TextureFlushes, BufferFlushes: the caches that committed downloads
        bool state_deferred; ///< Host-only callbacks kept their fence without forcing a copy
    };

    /// Commits the texture and buffer caches' downloads for a new fence (the query cache's are
    /// committed once a fence is made). Switch 2 titles signal a fence per compute dispatch
    /// (thousands a second), mostly with nothing or only buffer data to download: each cache's
    /// lock is taken once, alone, and the fencing thread later takes only the lock of the cache
    /// with work, instead of holding both while it copies (the GPU thread's draws and uploads
    /// waited for it).
    CacheFlushes CommitCacheFlushes(bool delay_fence, std::optional<bool> buffer_committed) {
        CacheFlushes flushes{};
        {
            std::scoped_lock lock{texture_cache.mutex};
            flushes.should_flush = texture_cache.HasUncommittedFlushes();
            if (texture_cache.HasAsyncFlushWork()) {
                texture_cache.CommitAsyncFlushes();
                flushes.committed |= TextureFlushes;
            }
        }
        if (buffer_committed) {
            if (*buffer_committed) {
                flushes.should_flush = true;
                flushes.committed |= BufferFlushes;
            }
            return flushes;
        }
        const bool reports = std::exchange(reports_synced, false);
        {
            // Back stages, cut c: B's mutex (K3); C may commit only inside a ParkB.
            Nx2Stages::CheckBufferLock("FenceManager::CommitCacheFlushes");
            std::scoped_lock lock{buffer_cache.mutex};
            if (VideoCommon::Nx2AsyncReadback::EarlyDownloads()) {
                // EDEN_NX2_EARLY_DOWNLOADS: the writes since the last dispatch, before this fence.
                buffer_cache.NoteReadBackPoint();
            }
            if (buffer_cache.HasUncommittedFlushes()) {
                if (coalesce_on) {
                    if (!CommitBufferNow(delay_fence, reports, flushes)) {
                        return flushes;
                    }
                } else if (Common::Nx2Reactive::StatsEnabled()) {
                    Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::CommitUncoalesced, 1);
                }
                buffer_cache.CommitAsyncFlushes();
                flushes.should_flush = true;
                flushes.committed |= BufferFlushes;
            }
        }
        return flushes;
    }

    /// EDEN_NX2_RX_COALESCE: whether this fence commits the buffer cache's copy backs, else it
    /// leaves them for a later one (nx2_reactive_flush.h). A fence made anyway takes them along:
    /// real for another cache's downloads or query flushes, or stubbed for query fence work,
    /// queued operations or the skip limit.
    bool CommitBufferNow(bool delay_fence, bool reports, CacheFlushes& flushes) {
        // A fence real without the copy back, or one made stubbed.
        using Counter = Common::Nx2Reactive::Counter;
        const bool texture = flushes.should_flush || flushes.committed != 0;
        const bool real_work = texture || query_cache.HasUncommittedFlushes();
        Counter reason = texture ? Counter::CommitTexture : Counter::CommitQueryFlush;
        bool state_only = false;
        const bool made_anyway = Nx2Reactive::CoalesceMadeAnyway(
            real_work, [&] { return MadeStubbedAnyway(reports, reason, state_only); });
        const bool commit = BufferCommitDue(delay_fence, made_anyway, reason);
        flushes.state_deferred = !commit && state_only;
        return commit;
    }

    /// CommitBufferNow's decision once it is known whether the fence is made anyway.
    bool BufferCommitDue(bool delay_fence, bool made_anyway,
                         Common::Nx2Reactive::Counter reason) {
        using Counter = Common::Nx2Reactive::Counter;
        const bool force = coalesce_force.exchange(false, std::memory_order_relaxed);
        u64 limit = coalesce_fences;
        if (coalesce_auto) {
            if (force) {
                coalesce_tuner.EndFrame(buffer_cache.TakeDeferredReads());
                Common::Nx2Reactive::SetGauge(Common::Nx2Reactive::Gauge::CoalesceLimit,
                                              coalesce_tuner.Limit());
            }
            // Only where a read catches a copy back not landed yet.
            limit = buffer_cache.ReadTrapsActive() ||
                            Settings::values.use_reactive_flushing.GetValue()
                        ? coalesce_tuner.Limit()
                        : 1;
        }
        if (Nx2Reactive::CommitBufferCopyBack(limit, delay_fence, made_anyway, force,
                                              deferred_fences)) {
            // Attribute once, using the same decisions and locks as the actual fence.
            if (Common::Nx2Reactive::StatsEnabled()) {
                if (limit <= 1) {
                    reason = Counter::CommitUncoalesced;
                } else if (delay_fence) {
                    reason = Counter::CommitDelayed;
                } else if (!made_anyway) {
                    reason = force ? Counter::CommitFrame : Counter::CommitLimit;
                }
                Common::Nx2Reactive::Add(reason, 1);
                if (deferred_fences != 0) {
                    Common::Nx2Reactive::Add(Counter::CommitAfterDeferral, 1);
                }
            }
            deferred_fences = 0;
            return true;
        }
        ++deferred_fences;
        buffer_cache.DeferCopyBacks();
        coalesce_tuner.NoteDeferred();
        if (Common::Nx2Reactive::StatsEnabled()) [[unlikely]] {
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::FencesBufferDeferred, 1);
        }
        return false;
    }

    /// Whether a fence with nothing to download is made anyway (stubbed), as SkipEmptyFence
    /// decides: the skip limit, query fence work or queued operations.
    bool MadeStubbedAnyway(bool reports, Common::Nx2Reactive::Counter& reason, bool& state_only) {
        using Counter = Common::Nx2Reactive::Counter;
        if (skipped_fences >= 64) {
            reason = Counter::CommitSkipLimit;
            return true;
        }
        if (reports) {
            reason = Counter::CommitPendingQuery;
            return true;
        }
        if constexpr (requires { query_cache.HasPendingFenceWork(); }) {
            if (query_cache.HasPendingFenceWork()) {
                reason = Counter::CommitPendingQuery;
                return true;
            }
        }
        reason = Counter::CommitOperation;
        std::scoped_lock lock{uncommitted_guard};
        if (uncommitted_operations.empty()) {
            return false;
        }
        if (Common::Nx2Reactive::StatsEnabled()) {
            const auto source = operation_kinds.other     ? Counter::QueryOther
                                : operation_kinds.report  ? Counter::QueryReport
                                : operation_kinds.replica ? Counter::QueryReplica
                                : operation_kinds.cleanup ? Counter::QueryCleanup
                                : operation_kinds.amend   ? Counter::QueryAmend
                                                         : Counter::QueryReset;
            Common::Nx2Reactive::Add(source, 1);
        }
        // SkipEmptyFence still sees the callbacks, so they keep their position
        // behind older query results even when the buffer copy stays deferred.
        static const bool enabled = Nx2Stages::PipelineOption(
            true, Common::Nx2Reactive::GetEnv("EDEN_NX2_RX_QUERY_STATE"));
        state_only = enabled && operation_kinds.StateOnly() && Nx2Stages::Active() &&
                     Nx2Stages::Get().fused && Settings::values.use_reactive_flushing.GetValue();
        return !state_only;
    }

    /// EDEN_NX2_REACTIVE_STATS: CommitCacheFlushes' time and what it committed.
    static void CountCommit(s64 start_ns, u8 committed) {
        using Common::Nx2Reactive::Counter;
        Common::Nx2Reactive::Add(
            Counter::FenceCommitNs,
            static_cast<u64>((std::max)(s64{0}, Common::Nx2Reactive::NowNs() - start_ns)));
        Common::Nx2Reactive::Add(Counter::FencesBufferCommit, (committed & BufferFlushes) ? 1 : 0);
        Common::Nx2Reactive::Add(Counter::FencesTextureCommit,
                                 (committed & TextureFlushes) ? 1 : 0);
    }

    /// EDEN_NX2_REACTIVE_STATS: a fence signaled, its whole time.
    static void CountFence(s64 start_ns) {
        using Common::Nx2Reactive::Counter;
        Common::Nx2Reactive::Add(Counter::Fences, 1);
        Common::Nx2Reactive::Add(
            Counter::FenceNs,
            static_cast<u64>((std::max)(s64{0}, Common::Nx2Reactive::NowNs() - start_ns)));
    }

    /// Whether a fence with no downloads would do nothing, so need not be made: with fast GPU
    /// fences its callback runs at once anyway, and most of the per-dispatch fences of Switch 2
    /// titles have no queries or queued operations either. Making, queueing and retiring them
    /// cost the GPU thread ~5% and woke the fencing thread for each. One in 64 is still made, so
    /// the operations fences carry along (query slot cleanup) keep running.
    bool SkipEmptyFence() {
        if constexpr (requires { query_cache.HasPendingFenceWork(); }) {
            if (skipped_fences >= 64 || query_cache.HasPendingFenceWork()) {
                return false;
            }
            {
                std::scoped_lock lock{uncommitted_guard};
                if (!uncommitted_operations.empty()) {
                    return false;
                }
            }
            ++skipped_fences;
            return true;
        } else {
            return false;
        }
    }

    std::queue<TFence> fences;
    FenceOperations operation_kinds; ///< Protected by uncommitted_guard
    std::deque<std::function<void()>> uncommitted_operations;
    std::deque<std::deque<std::function<void()>>> pending_operations;
    std::deque<u8> pending_flushes; ///< Per fence: the caches that committed downloads
    std::atomic<u64> outstanding_fences{}; ///< Made, and their operations not all run yet
    u32 skipped_fences{}; ///< Empty fences skipped since the last one made (GPU thread only)
    /// EDEN_NX2_RX_ONE_SUBMIT: no FlushCommands after a real fence's own submission
    const bool one_submit = Nx2Reactive::OneSubmit();
    /// EDEN_NX2_RX_COALESCE (<= 1: off): fences that may leave the buffer copy backs uncommitted
    const u64 coalesce_fences = Nx2Reactive::CoalesceFences();
    /// EDEN_NX2_RX_COALESCE unset or =auto: the number adapts (CoalesceTuner)
    const bool coalesce_auto = Nx2Reactive::CoalesceAuto();
    const bool coalesce_on = coalesce_auto || coalesce_fences > 1;
    Nx2Reactive::CoalesceTuner coalesce_tuner;
    u64 deferred_fences{}; ///< Fences that left them since the last commit (GPU thread only)
    bool reports_synced{}; ///< NoteReports (GPU thread only)
    std::atomic<bool> coalesce_force{}; ///< A frame ended since (TickFrame): the next one commits

    std::mutex guard;
    std::mutex ring_guard;
    std::mutex uncommitted_guard; ///< Guards uncommitted_operations
    std::condition_variable cv;
    bool fence_thread_waiting{}; ///< The fencing thread waits on cv for fences (guarded by guard)

    std::jthread fence_thread;

    DelayedDestructionRing<TFence, 8> delayed_destruction_ring;
};

} // namespace VideoCommon
