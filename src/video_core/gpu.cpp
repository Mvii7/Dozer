// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <list>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/assert.h"
#include "common/nx2_page_trail.h"
#include "common/nx2_reactive.h"
#include "common/nx2_slow_frame.h"
#include "common/nx2_test_fixes.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/nx2_sync_serial.h"
#include "common/settings_enums.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/device_memory_manager.h"
#include "core/frontend/emu_window.h"
#include "core/gpu_dirty_memory_manager.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/service/nvdrv/nvdata.h"
#include "core/perf_stats.h"
#include "video_core/cdma_pusher.h"
#include "video_core/control/channel_state.h"
#include "video_core/control/scheduler.h"
#include "video_core/dma_pusher.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/kepler_memory.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/gpu.h"
#include "video_core/gpu_thread.h"
#include "video_core/host1x/host1x.h"
#include "video_core/host1x/syncpoint_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/rasterizer_download_area.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_read_budget.h"
#include "video_core/nx2_busy_clock.h"
#include "video_core/nx2_mode_gov.h"
#include "video_core/nx2_stage_proxy.h"
#include "video_core/nx2_stages.h"
#include "video_core/renderer_base.h"
#include "video_core/shader_notify.h"

namespace Tegra {

namespace {
constexpr u64 GpuClockMultiplier(Settings::GpuClock clock) {
    switch (clock) {
    case Settings::GpuClock::Boost:
        return 256;
    case Settings::GpuClock::Overclock:
        return 512;
    default:
        return 1;
    }
}
} // Anonymous namespace

struct GPU::Impl {
    explicit Impl(Core::System& system_, bool is_async_, bool use_nvdec_)
        : system{system_}
        , gpu_thread{system_}
        , use_nvdec{use_nvdec_}
        , shader_notify()
        , is_async{is_async_}
    {
        VideoCore::g_pending_cpu_writes_context = this;
        VideoCore::g_pending_cpu_writes = &PendingCpuWrites;
        LOG_INFO(HW_GPU, "Test fixes on (EDEN_NX2_*): {}; MEMBAR {}; PAGE_TRAIL {}",
                 Common::Nx2TestFixes::Enabled(), Nx2MembarEnabled() ? "on" : "off",
                 Common::Nx2PageTrail::Enabled() ? "on" : "off");
    }

    ~Impl() {
        VideoCore::g_pending_cpu_writes = nullptr;
        VideoCore::g_pending_cpu_writes_context = nullptr;
    }

    std::shared_ptr<Control::ChannelState> CreateChannel(s32 channel_id) {
        auto channel_state = std::make_shared<Tegra::Control::ChannelState>(channel_id);
        channels.emplace(channel_id, channel_state);
        scheduler.DeclareChannel(channel_state);
        return channel_state;
    }

    void BindChannel(s32 channel_id) {
        if (bound_channel != channel_id) {
            auto it = channels.find(channel_id);
            ASSERT(it != channels.end());
            bound_channel = channel_id;
            current_channel = it->second.get();
            renderer->ReadRasterizer()->BindChannel(*current_channel);
        }
    }

    std::shared_ptr<Control::ChannelState> AllocateChannel() {
        return CreateChannel(new_channel_id++);
    }

    void InitChannel(Control::ChannelState& to_init, u64 program_id) {
        // The GPU thread split takes over a channel that exists when it starts unreliably (the
        // front ran macros it never saw uploaded, or the game's first list never ran): start it
        // first.
        if (g_nx2_ampere.load(std::memory_order_relaxed)) {
            gpu_thread.StartSplit();
        }
        to_init.Init(system, program_id);
        VideoCommon::Nx2Stages::BindNewChannel(to_init, *renderer->ReadRasterizer());
        renderer->ReadRasterizer()->InitializeChannel(to_init);
    }

    void InitAddressSpace(Tegra::MemoryManager& memory_manager) {
        VideoCommon::Nx2Stages::BindNewAddressSpace(memory_manager, *renderer->ReadRasterizer());
    }

    void ReleaseChannel(Control::ChannelState& to_release) {
        UNIMPLEMENTED();
    }

    /// Binds a renderer to the GPU.
    void BindRenderer(std::unique_ptr<VideoCore::RendererBase> renderer_) {
        renderer = std::move(renderer_);
        system.Host1x().memory_manager.BindInterface(renderer->ReadRasterizer());
        system.Host1x().gmmu_manager.BindRasterizer(renderer->ReadRasterizer());
    }

    /// Flush all current written commands into the host GPU for execution.
    void FlushCommands() {
        renderer->ReadRasterizer()->FlushCommands();
    }

    /// Synchronizes CPU writes with Host GPU memory.
    void InvalidateGPUCache() {
        // ~900 calls a frame, most with nothing collected: gather (a lock per core's manager)
        // only when a manager shows a write. One collected after this check is gathered by the
        // next call, as one collected just after the gather would be. EDEN_NX2_GATHER_SKIP=0:
        // always gather.
        static const bool skip_empty = [] {
            const char* value = std::getenv("EDEN_NX2_GATHER_SKIP");
            return value == nullptr || value[0] != '0';
        }();
        if (skip_empty &&
            std::ranges::none_of(system.GetGPUDirtyMemoryManager(),
                                 &Core::GPUDirtyMemoryManager::MayHavePending)) {
            return;
        }
        if (!VideoCommon::Nx2AsyncReadback::ReaderLanding() &&
            !Common::Nx2TestFixes::CopybackGuard() && !Common::Nx2TestFixes::ImageGuard()) {
            std::function<void(PAddr, size_t)> callback_writes([this](PAddr address, size_t size) {
                renderer->ReadRasterizer()->OnCachedWrite(address, size);
            });
            system.GatherGPUDirtyMemory(callback_writes);
            return;
        }
        // Gathered writes stay visible (PendingCpuWrites) until they are applied, so a download
        // landing meanwhile on another thread keeps their bytes. No gather lock is held while
        // they are applied: landings look at them under the buffer cache's lock.
        std::vector<std::pair<DAddr, u64>> writes;
        {
            std::scoped_lock lock{applying_writes_mutex};
            std::function<void(PAddr, size_t)> callback_writes(
                [&writes](PAddr address, size_t size) { writes.emplace_back(address, size); });
            system.GatherGPUDirtyMemory(callback_writes);
            if (writes.empty()) {
                return;
            }
            applying_writes.push_back(&writes);
        }
        SCOPE_EXIT {
            std::scoped_lock lock{applying_writes_mutex};
            std::erase(applying_writes, &writes);
        };
        for (const auto& [address, size] : writes) {
            renderer->ReadRasterizer()->OnCachedWrite(address, size);
        }
    }

    /// VideoCore::g_pending_cpu_writes: the writes collected or being applied.
    static void PendingCpuWrites(void* context, const std::function<void(DAddr, u64)>& func) {
        auto* const impl = static_cast<Impl*>(context);
        std::scoped_lock lock{impl->applying_writes_mutex};
        for (const auto* writes : impl->applying_writes) {
            for (const auto& [address, size] : *writes) {
                func(address, size);
            }
        }
        const std::function<void(PAddr, size_t)> callback(
            [&func](PAddr address, size_t size) { func(address, size); });
        for (auto& manager : impl->system.GetGPUDirtyMemoryManager()) {
            manager.ForEachPending(callback);
        }
    }

    std::mutex applying_writes_mutex;
    std::vector<const std::vector<std::pair<DAddr, u64>>*> applying_writes;

    /// Signal the ending of command list.
    void OnCommandListEnd() {
        renderer->ReadRasterizer()->ReleaseFences(false);
        Settings::UpdateGPUAccuracy();
    }

    /// Request a host GPU memory flush from the CPU.
    template <typename Func>
    [[nodiscard]] u64 RequestSyncOperation(Func&& action) {
        std::unique_lock lck{sync_request_mutex};
        const u64 fence = ++last_sync_fence;
        sync_requests.emplace_back(std::forward<Func>(action));
        requested_sync_fence.store(fence, std::memory_order_release);
        return fence;
    }

    /// Obtains current flush request fence id.
    [[nodiscard]] u64 CurrentSyncRequestFence() const {
        return current_sync_fence.load(std::memory_order_relaxed);
    }

    /// Returns once the request of `fence` ran, or once the GPU threads stopped for good
    /// (NotifyShutdown): then it never runs.
    void WaitForSyncOperation(const u64 fence) {
        std::unique_lock lck{sync_request_mutex};
        const auto done = [this, fence] {
            return CurrentSyncRequestFence() >= fence || sync_requests_dropped;
        };
        // A wait stuck for seconds names itself: the GPU thread never ran this request.
        for (u32 stalls = 0; !sync_request_cv.wait_for(lck, std::chrono::seconds{5}, done);) {
            if (++stalls <= 4) {
                LOG_WARNING(HW_GPU, "sync operation {} not run after {} s (current {}{})", fence,
                            stalls * 5, CurrentSyncRequestFence(),
                            Tegra::g_nx2_sparse_backing_busy.load(std::memory_order_relaxed)
                                ? ", a sparse block is being backed"
                                : "");
            }
        }
    }

    void WaitForIdle() {
        const u64 fence = RequestSyncOperation([] {});
        gpu_thread.TickGPU(is_async);
        WaitForSyncOperation(fence);
    }

    /// Tick pending requests within the GPU.
    void TickWork() {
        // EDEN_NX2_TICK_SKIP=0: the queue is looked at under its lock every time. This runs after
        // every draw (~300,000 a second) and nearly always finds it empty. Every request queued so
        // far has run when the two counts are equal (one is counted as queued before its lock is
        // released, as run after it ran); then the lock would find nothing. A request queued
        // meanwhile runs at the next tick, as one queued just after the lock was taken does.
        if (tick_skip && requested_sync_fence.load(std::memory_order_acquire) ==
                             current_sync_fence.load(std::memory_order_acquire)) {
            return;
        }
        if (VideoCommon::Nx2Stages::Active()) [[unlikely]] {
            // Back stages, cut c: on C at a record boundary in a ParkB, else left for one (R2 F4);
            // nothing for an empty queue, whatever EDEN_NX2_TICK_SKIP says (no ParkB per draw).
            const bool idle = requested_sync_fence.load(std::memory_order_acquire) ==
                              current_sync_fence.load(std::memory_order_acquire);
            if (VideoCommon::Nx2Stages::StageTickWork(idle, [this] { RunSyncRequests(); })) {
                return;
            }
        }
        std::unique_lock lck{sync_request_mutex};
        while (!sync_requests.empty()) {
            auto request = std::move(sync_requests.front());
            sync_requests.pop_front();
            sync_request_mutex.unlock();
            request();
            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::TickWorkRequests, 1);
            current_sync_fence.fetch_add(1, std::memory_order_release);
            sync_request_mutex.lock();
            sync_request_cv.notify_all();
        }
    }

    /// TickWork's requests, for the back stages (StageTickWork: cut c runs them on C at a record
    /// boundary, B parked and C caught up with it, so they see B's buffer cache and C's caches
    /// and scheduler at one point of the stream).
    void RunSyncRequests() {
        std::unique_lock lck{sync_request_mutex};
        while (!sync_requests.empty()) {
            auto request = std::move(sync_requests.front());
            sync_requests.pop_front();
            sync_request_mutex.unlock();
            request();
            VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::TickWorkRequests, 1);
            current_sync_fence.fetch_add(1, std::memory_order_release);
            sync_request_mutex.lock();
            sync_request_cv.notify_all();
        }
    }

    [[nodiscard]] u64 GetTicks() const {
        if (VideoCommon::Nx2ModeGov::Enabled()) [[unlikely]] {
            return VideoCommon::Nx2ModeGov::Ticks();
        }
        if (VideoCommon::Nx2BusyClock::Enabled()) [[unlikely]] {
            return GetBusyTicks();
        }
        const u64 gpu_tick = system.CoreTiming().GetGPUTicks();
        // EDEN_NX2_GPU_TICK_DIV=<d> (decimal, 1-512): divide the GPU timer by d instead of the
        // fast_gpu_time setting's 1, 256 or 512. Donkey Kong Bananza picks its 60 / 30 / 20 fps
        // mode from GPU timestamps: with 256 it sees almost no GPU time and goes back to 60 where
        // the emulator can't hold it (slow motion until it drops to 30 again); with 1 it sees the
        // emulator's whole frame time and stays at 20 fps at its lowest resolution.
        static const double tick_div = [] {
            const char* text = std::getenv("EDEN_NX2_GPU_TICK_DIV");
            const double value = text != nullptr ? std::strtod(text, nullptr) : 0.0;
            if (value < 1.0 || value > 512.0) {
                return 0.0;
            }
            LOG_INFO(HW_GPU, "GPU timer divided by {} (EDEN_NX2_GPU_TICK_DIV)", value);
            return value;
        }();
        if (tick_div != 0.0) {
            return static_cast<u64>(static_cast<double>(gpu_tick) / tick_div);
        }
        return gpu_tick / GpuClockMultiplier(Settings::values.gpu_clock.GetValue());
    }

    /// EDEN_NX2_GPU_BUSY_CLOCK (nx2_busy_clock.h): the GPU ticks the pipeline worked, divided by
    /// EDEN_NX2_GPU_TICK_DIV if set, else by 1 (fast_gpu_time's 256 would hide the work again).
    /// Monotonic: Nx2BusyClock::Ticks never goes back, and the division keeps the order.
    [[nodiscard]] u64 GetBusyTicks() const {
        static const double tick_div = [] {
            const char* text = std::getenv("EDEN_NX2_GPU_TICK_DIV");
            const double value = text != nullptr ? std::strtod(text, nullptr) : 0.0;
            const double div = value >= 1.0 && value <= 512.0 ? value : 1.0;
            LOG_INFO(HW_GPU,
                     "GPU timer counts busy time only (EDEN_NX2_GPU_BUSY_CLOCK), divided by {}",
                     div);
            return div;
        }();
        const u64 busy = VideoCommon::Nx2BusyClock::Ticks();
        return tick_div == 1.0 ? busy : static_cast<u64>(static_cast<double>(busy) / tick_div);
    }

    void RendererFrameEndNotify() {
        system.GetPerfStats().EndGameFrame();
    }

    /// Performs any additional setup necessary in order to begin GPU emulation.
    /// This can be used to launch any necessary threads and register any necessary
    /// core timing events.
    void Start() {
        Settings::UpdateGPUAccuracy();
        gpu_thread.StartThread(*renderer, renderer->Context(), scheduler);
    }

    void NotifyShutdown() {
        gpu_thread.NotifyShutdown();
        {
            // The GPU threads stopped: no sync operation runs anymore. Guest threads still run
            // until the kernel suspends them, and one waiting for a read's flush (OnCPURead)
            // would wait forever, in host code where the kernel cannot suspend it
            // (KernelCore::SuspendEmulation then waits for it forever). Drop the requests, which
            // may refer to their waiters' frames, and release the waiters.
            std::scoped_lock requests_lock{sync_request_mutex};
            sync_requests.clear();
            sync_requests_dropped = true;
        }
        sync_request_cv.notify_all();
        std::unique_lock lk{sync_mutex};
        shutting_down.store(true, std::memory_order::relaxed);
        sync_cv.notify_all();
    }

    /// Obtain the CPU Context
    void ObtainContext() {
        if (!cpu_context) {
            cpu_context = renderer->GetRenderWindow().CreateSharedContext();
        }
        cpu_context->MakeCurrent();
    }

    /// Release the CPU Context
    void ReleaseContext() {
        cpu_context->DoneCurrent();
    }

    void RecordNx2VideoFrame() {
        last_video_frame.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                               std::memory_order_relaxed);
    }

    bool IsNx2VideoPlaying() const {
        const auto last_frame = last_video_frame.load(std::memory_order_relaxed);
        return last_frame != 0 &&
               std::chrono::steady_clock::now().time_since_epoch() -
                       std::chrono::steady_clock::duration{last_frame} <
                   std::chrono::milliseconds{500};
    }

    /// Push GPU command entries to be processed
    void PushGPUEntries(s32 channel, Tegra::CommandList&& entries) {
        Common::Nx2SyncSerial::Bump();
        // Yoshi's first movie color pass can read invalid TICs for the textures bound at cbuf 3
        // offsets 0x0 and 0x8 when submissions run ahead (port of Eglantine 0e46e498a).
        // EDEN_NX2_SYNC_MOVIE_SUBMITS=0: off.
        static const bool sync_movie_submits = [] {
            const char* value = std::getenv("EDEN_NX2_SYNC_MOVIE_SUBMITS");
            return value == nullptr || value[0] != '0';
        }();
        const bool sync_movie =
            is_async && sync_movie_submits && IsNx2VideoPlaying() &&
            system.GetApplicationProcessProgramID() == Settings::YoshiMysteriousBookProgramID;
        gpu_thread.SubmitList(channel, std::move(entries), is_async && !sync_movie);
    }

    void RunInOrder(std::function<void()>&& func, bool front_waits) {
        gpu_thread.Run(std::move(func), is_async, front_waits);
    }

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    void FlushRegion(DAddr addr, u64 size) {
        gpu_thread.FlushRegion(addr, size, is_async);
    }

    /// Preemptive areas are written back at fences, but the GPU thread may not have run the
    /// commands that write them yet, and report and semaphore values stay in the query cache
    /// until it is flushed. Yoshi and the Mysterious Book read such stale values, corrupted its
    /// own heap and drew with garbage state. Reads run behind the queued work (port from
    /// Eglantine). Only for Yoshi: every such read waits for the GPU thread, which cost Ocarina of
    /// Time about a fifth of its frame time in Eglantine. EDEN_NX2_ORDERED_READS=0 turns it off,
    /// any other value on for every game.
    bool OrderedReads() const {
        static const int forced = [] {
            const char* value = std::getenv("EDEN_NX2_ORDERED_READS");
            return value == nullptr ? -1 : value[0] != '0' ? 1 : 0;
        }();
        if (forced >= 0) {
            return forced == 1;
        }
        int ordered = ordered_reads.load(std::memory_order_relaxed);
        if (ordered < 0) {
            const u64 program_id = system.GetApplicationProcessProgramID();
            ordered = program_id == Settings::YoshiMysteriousBookProgramID ? 1 : 0;
            if (program_id != 0) {
                ordered_reads.store(ordered, std::memory_order_relaxed);
            }
        }
        return ordered == 1;
    }

    /// Runs a read's flush on the GPU thread and waits for it. Ordered, it runs after every
    /// command queued before the read: a sync operation runs at the next TickWork, which draws
    /// reach in the middle of a command list.
    void RunReadFlush(std::function<void()>&& flush) {
        if (OrderedReads()) {
            gpu_thread.RunOrdered(std::move(flush), is_async);
            return;
        }
        const u64 fence = RequestSyncOperation(std::move(flush));
        gpu_thread.TickGPU(is_async);
        WaitForSyncOperation(fence);
    }

    u64 ReadAreaEpoch() const {
        return OrderedReads() ? gpu_thread.WorkPushed() : 0;
    }

    VideoCore::RasterizerDownloadArea OnCPURead(DAddr addr, u64 size) {
        // EDEN_NX2_REACTIVE_STATS (common/nx2_reactive.h)
        const bool stats = Common::Nx2Reactive::StatsEnabled();
        const s64 start_ns = stats ? Common::Nx2Reactive::NowNs() : 0;
        auto raster_area = renderer->ReadRasterizer()->GetFlushArea(addr, size);
        if (stats) [[unlikely]] {
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::CpuReads, 1);
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::FlushAreaUs,
                                     Common::Nx2Reactive::MicrosecondsSince(start_ns));
            // No frame for 20 s (a hang, a loading screen): the line comes from here.
            if (Common::Nx2Reactive::TakeReportDue(Common::Nx2Reactive::GetState(), start_ns,
                                                   Common::Nx2Reactive::REPORT_PERIOD_NS)) {
                Common::Nx2Reactive::Report(start_ns);
            }
        }
        if (raster_area.preemtive) {
            if (OrderedReads()) {
                // READ_ORDER_FULL: images too. A forced_flushed one is only copied back when bound
                // as a render target, so what a dispatch, a blit or a copy wrote to it would not
                // reach guest memory.
                const auto caches =
                    Common::Nx2TestFixes::ReadOrderFull()
                        ? VideoCommon::CacheType::TextureCache |
                              VideoCommon::CacheType::BufferCache |
                              VideoCommon::CacheType::QueryCache
                        : VideoCommon::CacheType::BufferCache | VideoCommon::CacheType::QueryCache;
                RunReadFlush([this, raster_area, caches]() {
                    InvalidateGPUCache();
                    renderer->ReadRasterizer()->FlushRegion(
                        raster_area.start_address,
                        raster_area.end_address - raster_area.start_address, caches);
                });
            }
            return raster_area;
        }
        raster_area.preemtive = true;
        // A guest CPU read of GPU-written memory (reactive flushing): count them, they decide
        // whether buffer data must be copied back at every fence (EDEN_NX2_BUFFER_DOWNLOADS).
        if (static std::atomic<u64> reads{}; (reads.fetch_add(1, std::memory_order_relaxed) & 63) == 0) {
            LOG_INFO(HW_GPU, "CPU read of GPU-written memory [{:#x}, {:#x}) ({} so far)",
                     raster_area.start_address, raster_area.end_address,
                     reads.load(std::memory_order_relaxed));
        }
        const s64 flush_ns = stats ? Common::Nx2Reactive::NowNs() : 0;
        namespace Slow = Common::Nx2SlowFrame;
        const s64 slow_ns = Slow::Enabled() ? Slow::NowNs() : 0;
        // Only a read-trapped buffer flush counts against the read trap budget.
        const s64 budget_ns = raster_area.read_trap && VideoCommon::Nx2ReadBudget::Enabled()
                                  ? VideoCommon::Nx2ReadBudget::NowNs()
                                  : 0;
        const u64 area_size = raster_area.end_address - raster_area.start_address;
        // EDEN_NX2_ASYNC_READBACK: the GPU thread submits buffer downloads without waiting for
        // the host GPU; this thread waits for them, then writes them (EDEN_NX2_READER_LANDING;
        // =0: the GPU thread does, in a second request).
        namespace AsyncReadback = VideoCommon::Nx2AsyncReadback;
        std::optional<VideoCore::ReadPoint> read_point;
        // READ_ORDER_FULL: the read still runs behind the queued work and flushes the page's
        // queries; the download on its way brings neither.
        const bool order_full = OrderedReads() && Common::Nx2TestFixes::ReadOrderFull();
        if (raster_area.in_flight && !order_full) {
            read_point = raster_area.read_point;
        } else {
            RunReadFlush([this, &raster_area, area_size, &read_point, order_full]() {
                VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::TickWorkFlushes, 1);
                if (order_full) {
                    // Collected guest writes first: a flushed image would land over them.
                    InvalidateGPUCache();
                }
                if (AsyncReadback::Enabled()) {
                    read_point = renderer->ReadRasterizer()->FlushRegionForRead(
                        raster_area.start_address, area_size);
                } else {
                    renderer->ReadRasterizer()->FlushRegion(raster_area.start_address, area_size);
                }
            });
        }
        if (read_point) {
            const s64 wait_ns = Common::Nx2Reactive::NowNs();
            LOG_DEBUG(HW_GPU, "CPU read waits for host GPU tick {:#x}", read_point->tick);
            renderer->ReadRasterizer()->WaitForRead(read_point->tick);
            if (const u64 us = Common::Nx2Reactive::MicrosecondsSince(wait_ns); us > 1'000'000) {
                LOG_WARNING(HW_GPU, "CPU read waited {} ms for host GPU tick {:#x}", us / 1000,
                            read_point->tick);
            }
            if (const u64 waited = Common::Nx2Reactive::MicrosecondsSince(wait_ns); waited != 0) {
                AsyncReadback::NoteWait(waited);
            }
            if (AsyncReadback::ReaderLanding()) {
                renderer->ReadRasterizer()->FinishRead(raster_area.start_address, area_size,
                                                       read_point->seq, false);
            } else {
                const u64 landing =
                    RequestSyncOperation([this, &raster_area, area_size, &read_point]() {
                        // Collected guest writes first: a landing skips the bytes they wrote.
                        InvalidateGPUCache();
                        renderer->ReadRasterizer()->FinishRead(raster_area.start_address,
                                                               area_size, read_point->seq, true);
                    });
                gpu_thread.TickGPU(is_async);
                WaitForSyncOperation(landing);
            }
            AsyncReadback::NoteRead();
        }
        VideoCommon::Nx2ReadBudget::AddSince(budget_ns, true);
        Slow::AddWait(Slow::Counter::ReadFlushes, Slow::Counter::ReadFlushNs,
                      Slow::Counter::ReadFlushMaxNs, slow_ns);
        if (stats) [[unlikely]] {
            const u64 wait_us = Common::Nx2Reactive::MicrosecondsSince(flush_ns);
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::SyncFlushes, 1);
            Common::Nx2Reactive::Add(Common::Nx2Reactive::Counter::SyncFlushUs, wait_us);
            Common::Nx2Reactive::Max(Common::Nx2Reactive::Counter::SyncFlushMaxUs, wait_us);
        }
        return raster_area;
    }

    /// Notify rasterizer that any caches of the specified region should be invalidated
    void InvalidateRegion(DAddr addr, u64 size, bool preserve_gpu_writes) {
        if (preserve_gpu_writes) {
            VideoCore::RasterizerInterface* rasterizer = renderer->ReadRasterizer();
            if (!rasterizer->TryCacheInvalidation(addr, size)) {
                const u64 fence = RequestSyncOperation([rasterizer, addr, size] {
                    VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::TickWorkFlushes, 1);
                    rasterizer->FlushRegion(addr, size, VideoCommon::CacheType::BufferCache);
                    rasterizer->OnCacheInvalidation(addr, size);
                });
                gpu_thread.TickGPU(is_async);
                WaitForSyncOperation(fence);
            }
            return;
        }
        gpu_thread.InvalidateRegion(addr, size);
    }

    bool OnCPUWrite(DAddr addr, u64 size) {
        return renderer->ReadRasterizer()->OnCPUWrite(addr, size);
    }

    /// Notify rasterizer that any caches of the specified region should be flushed and invalidated
    void FlushAndInvalidateRegion(DAddr addr, u64 size) {
        gpu_thread.FlushAndInvalidateRegion(addr, size, is_async);
    }

    void RequestComposite(std::vector<Tegra::FramebufferConfig>&& layers, std::vector<Service::Nvidia::NvFence>&& fences,
                          std::function<void()> on_composited) {
        const size_t num_fences{fences.size()};
        size_t current_request_counter{};
        if (num_fences != 0) {
            std::unique_lock<std::mutex> lk(request_swap_mutex);
            if (free_swap_counters.empty()) {
                current_request_counter = request_swap_counters.size();
                request_swap_counters.emplace_back(num_fences);
            } else {
                current_request_counter = free_swap_counters.front();
                request_swap_counters[current_request_counter] = num_fences;
                free_swap_counters.pop_front();
            }
        }
        pending_composite_fence = RequestSyncOperation(
            [this, current_request_counter, num_fences, composite_layers = std::move(layers),
             composite_fences = std::move(fences), done = std::move(on_composited)] {
                VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::TickWorkComposites, 1);
                if (num_fences == 0) {
                    renderer->Composite(composite_layers);
                    if (done) {
                        done();
                    }
                    return;
                }
                auto& syncpoint_manager = system.Host1x().GetSyncpointManager();
                const auto executer = [this, current_request_counter, composite_layers, done]() {
                    {
                        std::unique_lock<std::mutex> lk(request_swap_mutex);
                        if (--request_swap_counters[current_request_counter] != 0) {
                            return;
                        }
                        free_swap_counters.push_back(current_request_counter);
                    }
                    renderer->Composite(composite_layers);
                    if (done) {
                        done();
                    }
                };
                for (size_t i = 0; i < num_fences; i++) {
                    syncpoint_manager.RegisterGuestAction(composite_fences[i].id,
                                                          composite_fences[i].value, executer);
                }
            });
        gpu_thread.TickGPU(is_async);
    }

    void WaitForComposite() {
        const u64 fence = pending_composite_fence;
        if (fence == 0) {
            return;
        }
        pending_composite_fence = 0;
        if (shutting_down.load(std::memory_order_relaxed)) {
            return;
        }
        WaitForSyncOperation(fence);
    }

    std::vector<u8> GetAppletCaptureBuffer() {
        std::vector<u8> out;

        const auto wait_fence =
            RequestSyncOperation([&] { out = renderer->GetAppletCaptureBuffer(); });
        gpu_thread.TickGPU(is_async);
        WaitForSyncOperation(wait_fence);

        return out;
    }

    Core::System& system;
    std::atomic<std::chrono::steady_clock::rep> last_video_frame{};
    /// OrderedReads for the running title: -1 until known.
    mutable std::atomic<int> ordered_reads{-1};

    // Destruction of thread must be done before all (non trivial)
    // previous members has been destroyed
    VideoCommon::GPUThread::ThreadManager gpu_thread;

    std::unique_ptr<VideoCore::RendererBase> renderer;
    const bool use_nvdec;

    s32 new_channel_id{1};
    /// Shader build notifier
    VideoCore::ShaderNotify shader_notify;
    /// When true, we are about to shut down emulation session, so terminate outstanding tasks
    std::atomic_bool shutting_down{};

    std::array<std::atomic<u32>, Service::Nvidia::MaxSyncPoints> syncpoints{};

    std::array<std::list<u32>, Service::Nvidia::MaxSyncPoints> syncpt_interrupts;

    std::mutex sync_mutex;
    std::mutex device_mutex;

    std::condition_variable sync_cv;

    std::list<std::function<void()>> sync_requests;
    std::atomic<u64> current_sync_fence{};
    u64 last_sync_fence{};
    /// last_sync_fence, for TickWork to read without the lock (EDEN_NX2_TICK_SKIP).
    std::atomic<u64> requested_sync_fence{};
    /// EDEN_NX2_TICK_SKIP (default on), read once per session: no guarded static per TickWork.
    const bool tick_skip = [] {
        const char* value = std::getenv("EDEN_NX2_TICK_SKIP");
        return value == nullptr || value[0] != '0';
    }();
    std::mutex sync_request_mutex;
    std::condition_variable sync_request_cv;
    /// The GPU threads stopped and the requests were dropped (NotifyShutdown, under the mutex).
    bool sync_requests_dropped{};

    const bool is_async;

    std::unique_ptr<Core::Frontend::GraphicsContext> cpu_context;

    Tegra::Control::Scheduler scheduler;
    ::Common::unordered_map<s32, std::shared_ptr<Tegra::Control::ChannelState>> channels;
    Tegra::Control::ChannelState* current_channel;
    s32 bound_channel{-1};

    std::deque<size_t> free_swap_counters;
    std::deque<size_t> request_swap_counters;
    std::mutex request_swap_mutex;
    u64 pending_composite_fence{};
};

GPU::GPU(Core::System& system, bool is_async, bool use_nvdec)
    : impl{std::make_unique<Impl>(system, is_async, use_nvdec)}
{}

GPU::~GPU() = default;

std::shared_ptr<Control::ChannelState> GPU::AllocateChannel() {
    return impl->AllocateChannel();
}

void GPU::InitChannel(Control::ChannelState& to_init, u64 program_id) {
    impl->InitChannel(to_init, program_id);
}

void GPU::BindChannel(s32 channel_id) {
    impl->BindChannel(channel_id);
}

void GPU::ReleaseChannel(Control::ChannelState& to_release) {
    impl->ReleaseChannel(to_release);
}

void GPU::InitAddressSpace(Tegra::MemoryManager& memory_manager) {
    impl->InitAddressSpace(memory_manager);
}

void GPU::BindRenderer(std::unique_ptr<VideoCore::RendererBase> renderer) {
    impl->BindRenderer(std::move(renderer));
}

void GPU::FlushCommands() {
    impl->FlushCommands();
}

void GPU::InvalidateGPUCache() {
    impl->InvalidateGPUCache();
}

void GPU::OnCommandListEnd() {
    impl->OnCommandListEnd();
}

u64 GPU::RequestFlush(DAddr addr, std::size_t size) {
    return impl->RequestSyncOperation([this, addr, size]() {
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::TickWorkFlushes, 1);
        impl->renderer->ReadRasterizer()->FlushRegion(addr, size);
    });
}

u64 GPU::RunOnGpuThread(std::function<void()>&& action) {
    return impl->RequestSyncOperation(std::move(action));
}

u64 GPU::CurrentSyncRequestFence() const {
    return impl->CurrentSyncRequestFence();
}

void GPU::WaitForSyncOperation(u64 fence) {
    return impl->WaitForSyncOperation(fence);
}

void GPU::TickWork() {
    impl->TickWork();
}

/// Gets a mutable reference to the Host1x interface
Host1x::Host1x& GPU::Host1x() {
    return impl->system.Host1x();
}

/// Gets an immutable reference to the Host1x interface.
const Host1x::Host1x& GPU::Host1x() const {
    return impl->system.Host1x();
}

Engines::Maxwell3D& GPU::Maxwell3D() {
    return impl->current_channel->payload->maxwell_3d;
}

const Engines::Maxwell3D& GPU::Maxwell3D() const {
    return impl->current_channel->payload->maxwell_3d;
}

Engines::KeplerCompute& GPU::KeplerCompute() {
    return impl->current_channel->payload->kepler_compute;
}

const Engines::KeplerCompute& GPU::KeplerCompute() const {
    return impl->current_channel->payload->kepler_compute;
}

Tegra::DmaPusher& GPU::DmaPusher() {
    return impl->current_channel->payload->dma_pusher;
}

const Tegra::DmaPusher& GPU::DmaPusher() const {
    return impl->current_channel->payload->dma_pusher;
}

VideoCore::RendererBase& GPU::Renderer() {
    return *impl->renderer;
}

const VideoCore::RendererBase& GPU::Renderer() const {
    return *impl->renderer;
}

VideoCore::ShaderNotify& GPU::ShaderNotify() {
    return impl->shader_notify;
}

const VideoCore::ShaderNotify& GPU::ShaderNotify() const {
    return impl->shader_notify;
}

void GPU::RequestComposite(std::vector<Tegra::FramebufferConfig>&& layers,
                           std::vector<Service::Nvidia::NvFence>&& fences,
                           std::function<void()> on_composited) {
    impl->RequestComposite(std::move(layers), std::move(fences), std::move(on_composited));
}

void GPU::WaitForComposite() {
    impl->WaitForComposite();
}

std::vector<u8> GPU::GetAppletCaptureBuffer() {
    return impl->GetAppletCaptureBuffer();
}

u64 GPU::GetTicks() const {
    return impl->GetTicks();
}

bool GPU::IsAsync() const {
    return impl->is_async;
}

bool GPU::UseNvdec() const {
    return impl->use_nvdec;
}

void GPU::RendererFrameEndNotify() {
    impl->RendererFrameEndNotify();
}

void GPU::RecordNx2VideoFrame() {
    impl->RecordNx2VideoFrame();
}

bool GPU::IsNx2VideoPlaying() const {
    return impl->IsNx2VideoPlaying();
}

void GPU::Start() {
    impl->Start();
}

void GPU::NotifyShutdown() {
    impl->NotifyShutdown();
}

void GPU::WaitForIdle() {
    impl->WaitForIdle();
}

void GPU::ObtainContext() {
    impl->ObtainContext();
}

void GPU::ReleaseContext() {
    impl->ReleaseContext();
}

void GPU::PushGPUEntries(s32 channel, Tegra::CommandList&& entries) {
    impl->PushGPUEntries(channel, std::move(entries));
}

u64 GPU::ReadAreaEpoch() const {
    return impl->ReadAreaEpoch();
}

void GPU::NoteResumedWork() {
    if (Common::Nx2TestFixes::ReadOrderFull()) {
        impl->gpu_thread.NoteResumedWork();
    }
}

bool GPU::OrderedReads() const {
    return impl->OrderedReads();
}

VideoCore::RasterizerDownloadArea GPU::OnCPURead(PAddr addr, u64 size) {
    return impl->OnCPURead(addr, size);
}

bool GPU::Nx2MayHoldNewerData(DAddr addr, u64 size) {
    return impl->renderer->ReadRasterizer()->MayHoldNewerData(addr, size);
}

u32 GPU::Nx2NewerDataHeld(DAddr addr, u64 size) {
    auto* const rasterizer = impl->renderer->ReadRasterizer();
    u32 held = 0;
    if (rasterizer->MustFlushRegion(addr, size, VideoCommon::CacheType::BufferCache)) {
        held |= 1;
    }
    if (rasterizer->HoldsGpuWrittenData(addr, size)) {
        held |= 2;
        const DAddr page = Common::AlignDown(addr, Core::DEVICE_PAGESIZE);
        const u64 span = Common::AlignUp(addr + size, Core::DEVICE_PAGESIZE) - page;
        if (rasterizer->MustFlushRegion(page, span, VideoCommon::CacheType::BufferCache)) {
            held |= 4;
        }
    }
    return held;
}

void GPU::FlushRegion(DAddr addr, u64 size) {
    impl->FlushRegion(addr, size);
}

void GPU::RunInOrder(std::function<void()>&& func, bool front_waits) {
    impl->RunInOrder(std::move(func), front_waits);
}

void GPU::InvalidateRegion(DAddr addr, u64 size, bool preserve_gpu_writes) {
    impl->InvalidateRegion(addr, size, preserve_gpu_writes);
}

bool GPU::OnCPUWrite(DAddr addr, u64 size) {
    return impl->OnCPUWrite(addr, size);
}

void GPU::FlushAndInvalidateRegion(DAddr addr, u64 size) {
    impl->FlushAndInvalidateRegion(addr, size);
}

} // namespace Tegra
