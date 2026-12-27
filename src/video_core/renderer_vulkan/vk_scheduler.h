// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/nx2_slow_frame.h"
#include "common/polyfill_thread.h"
#include "common/settings.h"
#include "video_core/gpu_split.h"
#include "video_core/renderer_vulkan/nx2_record_list.h"
#include "video_core/renderer_vulkan/recording_queue.h"
#include "video_core/renderer_vulkan/nx2_submission_queue.h"
#include "video_core/renderer_vulkan/vk_master_semaphore.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCommon {
template <typename Trait>
class QueryCacheBase;
}

namespace Vulkan {

using Common::Nx2SlowFrame::GpuWaitSource;

class CommandPool;
class Device;
class Framebuffer;
class GraphicsPipeline;
class StateTracker;

struct QueryCacheParams;

/// What B's recorded commands run with on the Vulkan worker (Scheduler::Replay).
struct RecordContext {
    vk::CommandBuffer cmdbuf;
    vk::CommandBuffer upload_cmdbuf;
};

/// Cut c (Kesim-2): B's Vulkan commands for one packet to C (DrawToC::records), in order, with
/// the outside render pass requests between them; it lives in B's arena until the worker ran it.
class RecordList final : public Nx2Record::List<RecordContext> {
public:
    using List::List;
};

/// The scheduler abstracts command buffer and fence management with an interface that's able to do
/// OpenGL-like operations on Vulkan command buffers.
class Scheduler {
public:
    explicit Scheduler(const Device& device, StateTracker& state_tracker);
    ~Scheduler();

    /// Sends the current execution context to the GPU.
    u64 Flush(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {});

    /// Sends the current execution context to the GPU and waits for it to complete.
    void Finish(VkSemaphore signal_semaphore = {}, VkSemaphore wait_semaphore = {},
                GpuWaitSource source = GpuWaitSource::Finish);

    /// Waits for the worker thread to finish executing everything. After this function returns it's
    /// safe to touch worker resources.
    void WaitWorker();

    /// Wait only for the recorder to finish consuming CPU-side descriptor payloads.
    void WaitForRecording();

    /// Sends currently recorded work to the worker thread.
    void DispatchWork();

    /// Requests to begin a renderpass.
    void RequestRenderpass(const Framebuffer* framebuffer);

    /// Defers a full-attachment color clear so it becomes the next render pass.
    bool DeferColorClear(const Framebuffer* framebuffer, u32 rt_slot, const VkClearValue& value);

    /// Defers a full depth/stencil clear so it becomes the next render pass.
    bool DeferDepthStencilClear(const Framebuffer* framebuffer, const VkClearValue& value);

    /// Realizes any pending deferred clear before its framebuffer can be moved or freed.
    void FlushDeferredClear();

    /// Requests the current execution context to be able to execute operations only allowed outside
    /// of a renderpass.
    void RequestOutsideRenderPassOperationContext();

    /// A dispatch was recorded: the next render pass must see what it wrote.
    void NoteComputeWrites() {
        compute_writes_pending = true;
    }

    /// EDEN_NX2_KEEP_PASS: a guest barrier inside the active render pass, which stays open: a later
    /// draw that needs the barrier ends the pass first (EndPassForBarrier). `full_barrier`: the
    /// pass's end also records the wait for idle left out here.
    void KeepPassForBarrier(bool full_barrier) {
        pass_barrier_pending = true;
        full_barrier_owed |= full_barrier;
        // Light draws must not follow a draw from before the barrier.
        ++record_count;
    }

    /// A guest barrier came since the active render pass began, and the pass was kept open.
    [[nodiscard]] bool PassBarrierPending() const noexcept {
        return pass_barrier_pending;
    }

    /// Ends the render pass if a guest barrier is pending in it.
    void EndPassForBarrier() {
        if (pass_barrier_pending) {
            ++barrier_pass_ends;
            EndRenderPass();
        }
    }

    /// Kept render passes a draw ended after all (EndPassForBarrier).
    [[nodiscard]] u64 BarrierPassEnds() const noexcept {
        return barrier_pass_ends;
    }

    /// A draw that writes memory from its shaders or with transform feedback was recorded. Ending
    /// its render pass does not order those writes: only the next wait for idle does.
    void NoteGraphicsWrites() noexcept {
        graphics_writes_pending = true;
    }

    [[nodiscard]] bool GraphicsWritesPending() const noexcept {
        return graphics_writes_pending;
    }

    void ClearGraphicsWrites() noexcept {
        graphics_writes_pending = false;
    }

    /// Returns true when a render pass is currently active in the scheduler state.
    bool IsRenderPassActive() const {
        return state.renderpass != VK_NULL_HANDLE;
    }

    /// No render pass and no deferred clear waiting to open the next one.
    bool IsBetweenRenderPasses() const {
        return state.renderpass == VK_NULL_HANDLE && deferred_clear.framebuffer == nullptr;
    }

    /// The last submit is old enough, the GPU has completed it, and commands are waiting
    /// outside a render pass. The recording thread asks before a draw or a dispatch.
    bool IdleGpuAwaitsWork();

    /// Update the pipeline to the current execution context.
    bool UpdateGraphicsPipeline(GraphicsPipeline* pipeline);

    /// Update the rescaling state. Returns true if the state has to be updated.
    bool UpdateRescaling(bool is_rescaling);

    /// Returns true when the descriptor buffer chunk has to be bound into the command buffer.
    bool UpdateDescriptorBufferChunk(u32 descriptor_chunk);

    /// Invalidates current command buffer state except for render passes
    void InvalidateState();

    /// Assigns the query cache.
    void SetQueryCache(VideoCommon::QueryCacheBase<QueryCacheParams>& query_cache_) {
        // addressof: the query cache's type may be incomplete here (vk_query_cache.h includes
        // vk_buffer_cache.h, which includes this, before it defines QueryCacheParams).
        query_cache = std::addressof(query_cache_);
    }

    // Registers a callback to perform on queue submission.
    void RegisterOnSubmit(std::function<void()>&& func) {
        std::scoped_lock lock{callback_mutex};
        on_submit = std::move(func);
    }

    [[nodiscard]] bool SeparateSubmission() const noexcept {
        return submission_queue != nullptr;
    }

    // Presentation and latency markers must stay ordered with queue submissions.
    void RecordSubmissionEvent(std::function<void()> event);

    void WaitSubmittedFence(u64 tick) {
        namespace Slow = Common::Nx2SlowFrame;
        if (tick == 0) {
            return;
        }
        const s64 start = Slow::Enabled() && !master_semaphore->IsFree(tick) ? Slow::NowNs() : 0;
        master_semaphore->Wait(tick);
        Slow::AddGpuWait(GpuWaitSource::Fence, start);
    }

    /// Send work to a separate thread.
    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer>
    void RecordWithUploadBuffer(T&& command) {
        if (VideoCommon::GpuSplit::check_owner) [[unlikely]] {
            VideoCommon::GpuSplit::CheckOwner("Scheduler::Record");
        }
        ++record_count;
        ++commands_recorded;
        if (chunk->Record(command)) {
            return;
        }
        DispatchWork();
        (void)chunk->Record(command);
    }

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void Record(T&& c) {
        this->RecordWithUploadBuffer(
            [command = std::move(c)](vk::CommandBuffer cmdbuf, vk::CommandBuffer) {
                command(cmdbuf);
            });
    }

    /// Whether the recording thread submitted `tick` within 20 ms.
    [[nodiscard]] bool WaitForSubmission(u64 tick) const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds{20};
        while (tick >= master_semaphore->CurrentTick()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds{100});
        }
        return true;
    }

    /// EDEN_NX2_LIGHT_DRAW: changes with every command recorded and every state invalidation:
    /// while it stays the same, the command buffer's state is what the last recording left.
    [[nodiscard]] u64 RecordCount() const noexcept {
        return record_count;
    }

    /// State invalidations so far (a new command buffer): bound pipelines, descriptors and
    /// dynamic state are gone when this changes.
    [[nodiscard]] u64 StateInvalidations() const noexcept {
        return state_invalidations;
    }

    /// Render passes begun so far (EDEN_NX2_LIGHT_UNIFORM=2 checks a full setup began none).
    [[nodiscard]] u64 RenderPassBegins() const noexcept {
        return render_pass_begins;
    }

    /// Returns the current command buffer tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return master_semaphore->CurrentTick();
    }

    /// Returns true when a tick has been triggered by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) const noexcept {
        return master_semaphore->IsFree(tick);
    }

    /// Waits for the given GPU tick, optionally pacing frames. Threads other than the one that
    /// records (the async present thread) pass may_flush = false: flushing from there records
    /// into the current chunk while that thread does (corrupt command buffers, crashes). They
    /// wait for the recording thread to submit the tick instead, and give up after 20 ms (it may
    /// be waiting for them).
    void Wait(u64 tick, GpuWaitSource source, double target_fps = 0.0, bool may_flush = true) {
        if (tick > 0 && (may_flush || WaitForSubmission(tick))) {
            namespace Slow = Common::Nx2SlowFrame;
            const s64 slow_start =
                Slow::Enabled() && !master_semaphore->IsFree(tick) ? Slow::NowNs() : 0;
            if (tick >= master_semaphore->CurrentTick()) {
                Flush();
            }
            master_semaphore->Wait(tick);
            Slow::AddGpuWait(source, slow_start);
        }
        if (Settings::values.use_speed_limit.GetValue() && target_fps > 0.0) {
            auto now = std::chrono::steady_clock::now();
            if (last_target_fps != target_fps) {
                frame_interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(1.0 / target_fps));
                max_frame_count = static_cast<int>(0.1 * target_fps);
                last_target_fps = target_fps;
                frame_counter = 0;
                start_time = now;
            }
            frame_counter++;
            auto target_time = start_time + frame_interval * frame_counter;
            if (target_time >= now) {
                constexpr auto spin_tail = std::chrono::milliseconds(1);
                auto sleep_time = target_time - now;
                if (sleep_time > spin_tail * 2) {
                    std::this_thread::sleep_for(sleep_time - spin_tail);
                }
                while (std::chrono::steady_clock::now() < target_time) {
                    std::this_thread::yield();
                }
            } else if (frame_counter > max_frame_count) {
                frame_counter = 0;
                start_time = now;
            }
        }
    }

    /// Returns the master timeline semaphore.
    [[nodiscard]] MasterSemaphore& GetMasterSemaphore() const noexcept {
        return *master_semaphore;
    }

    /// Cut c, C: records B's list for the packet of `seq` (DrawToC::seq and records) where the
    /// packet sits in the stream: each outside render pass mark as
    /// RequestOutsideRenderPassOperationContext, each run of commands between marks as one
    /// RecordWithUploadBuffer (the upload command buffer's order kept). The worker frees the
    /// list's arena memory once it ran the last run. It notes no tick: NoteSeqTick does.
    void Replay(RecordList& list, u64 seq);

    /// Cut c, C: everything B stamped with `seq` (and the seqs before it) went into the current
    /// tick. Once per packet, after its last command (the draw): noting it before a submit that
    /// comes ahead of the draw would let B reuse what the draw reads too early. Seqs are u64 and
    /// never wrap (DrawToC::seq, K5).
    void NoteSeqTick(u64 seq);

    /// The last seq C noted (0: none): C is done with `seq` once CDoneSeq() >= seq. Any thread.
    [[nodiscard]] u64 CDoneSeq() const noexcept {
        return seq_ticks.DoneSeq();
    }

    /// The tick `seq` (at most CDoneSeq) went into, or a later one. Any thread.
    [[nodiscard]] u64 TickOfSeq(u64 seq) const noexcept {
        return seq_ticks.TickOf(seq);
    }

    /// Whether what B stamped with `seq` is done: C recorded it, the GPU passed its tick.
    [[nodiscard]] bool IsSeqFree(u64 seq) const noexcept {
        return seq_ticks.IsFree(seq, master_semaphore->KnownGpuTick());
    }

    [[nodiscard]] Nx2Record::SeqTicks& TickHandover() noexcept {
        return seq_ticks;
    }

    std::mutex submit_mutex;

private:
    class Command {
    public:
        virtual ~Command() = default;

        virtual void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const = 0;

        Command* GetNext() const {
            return next;
        }

        void SetNext(Command* next_) {
            next = next_;
        }

    private:
        Command* next = nullptr;
    };

    template <typename T>
    class TypedCommand final : public Command {
    public:
        explicit TypedCommand(T&& command_) : command{std::move(command_)} {}
        ~TypedCommand() override = default;

        TypedCommand(TypedCommand&&) = delete;
        TypedCommand& operator=(TypedCommand&&) = delete;

        void Execute(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf) const override {

            command(cmdbuf, upload_cmdbuf);
        }

    private:
        T command;
    };

    class CommandChunk final {
    public:
        void ExecuteAll(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf);

        template <typename T>
        bool Record(T& command) {
            using FuncType = TypedCommand<T>;
            static_assert(sizeof(FuncType) < sizeof(data), "Lambda is too large");

            command_offset = Common::AlignUp(command_offset, alignof(FuncType));
            if (command_offset > sizeof(data) - sizeof(FuncType)) {
                return false;
            }
            Command* const current_last = last;
            last = new (data.data() + command_offset) FuncType(std::move(command));

            if (current_last) {
                current_last->SetNext(last);
            } else {
                first = last;
            }
            command_offset += sizeof(FuncType);
            return true;
        }

        void MarkSubmit() {
            submit = true;
        }

        bool Empty() const {
            return command_offset == 0;
        }

        bool HasSubmit() const {
            return submit;
        }

    private:
        Command* first = nullptr;
        Command* last = nullptr;

        size_t command_offset = 0;
        bool submit = false;
        alignas(std::max_align_t) std::array<u8, 0x8000> data{};
    };

    struct State {
        VkRenderPass renderpass{};
        VkFramebuffer framebuffer{};
        VkExtent2D render_area = {0, 0};
        GraphicsPipeline* graphics_pipeline = nullptr;
        bool is_rescaling = false;
        bool rescaling_defined = false;
        bool needs_state_enable_refresh = false;
        u32 descriptor_buffer_chunk = 0;
        bool descriptor_buffer_bound = false;
    };

    struct DeferredClear {
        const Framebuffer* framebuffer = nullptr;
        u32 color_clear_mask = 0;
        std::array<VkClearValue, 8> color_values{};
        bool depth_stencil = false;
        VkClearValue depth_stencil_value{};
    };

    /// Begins a render pass for the given framebuffer, optionally with clear values.
    void BeginRenderPassImpl(const Framebuffer* framebuffer, VkRenderPass renderpass,
                             const VkClearValue* clear_values, u32 clear_value_count);

    /// If a deferred clear is pending.
    void RealizeDeferredClear();

    void WorkerThread(std::stop_token stop_token);
    void MonitorProgress(std::stop_token stop_token);
    void SubmitRecorded(vk::CommandBuffer cmdbuf, vk::CommandBuffer upload_cmdbuf,
                        VkSemaphore signal, VkSemaphore wait, u64 tick);

    void AllocateWorkerCommandBuffer();

    u64 SubmitExecution(VkSemaphore signal_semaphore, VkSemaphore wait_semaphore);

    void AllocateNewContext();

    void EndPendingOperations();

    void EndRenderPass();

    void DrainWorker(bool wait_for_submission);

    const Device& device;
    StateTracker& state_tracker;

    std::unique_ptr<MasterSemaphore> master_semaphore;
    std::unique_ptr<CommandPool> command_pool;

    VideoCommon::QueryCacheBase<QueryCacheParams>* query_cache = nullptr;

    vk::CommandBuffer current_cmdbuf;
    vk::CommandBuffer current_upload_cmdbuf;

    DeferredClear deferred_clear;

    std::unique_ptr<CommandChunk> chunk;
    u64 record_count{}; ///< See RecordCount
    u64 state_invalidations{}; ///< See StateInvalidations
    u64 commands_recorded{};  ///< Record calls
    u64 commands_submitted{}; ///< commands_recorded at the last SubmitExecution
    u64 render_pass_begins{}; ///< See RenderPassBegins
    std::chrono::steady_clock::time_point last_flush{std::chrono::steady_clock::now()};
    std::chrono::steady_clock::time_point next_idle_gpu_check{};
    std::mutex callback_mutex;
    std::function<void()> on_submit;

    State state;

    u32 num_renderpass_images = 0;
    std::array<VkImage, 9> renderpass_images{};
    std::array<VkImageSubresourceRange, 9> renderpass_image_ranges{};

    RecordingQueue<CommandChunk> recording_queue;
    bool compute_writes_pending{};
    bool graphics_writes_pending{}; ///< See NoteGraphicsWrites
    bool pass_barrier_pending{};    ///< See KeepPassForBarrier
    bool full_barrier_owed{};       ///< See KeepPassForBarrier
    bool pass_began_with_clear{};   ///< The active pass is a deferred clear's, with nothing discarded
    u64 barrier_pass_ends{};        ///< See BarrierPassEnds
    bool wake_next_dispatch{}; ///< The last dispatched chunk was a submission (recording thread)
    u32 dispatch_count{};      ///< Dispatched chunks (recording thread, for the wake log)
    u32 wake_count{};          ///< Worker wakes since the last wake log (recording thread)
    // GPURender only. Includes backpressure when the submit queue is full.
    u64 submit_enqueue_ns{};
    SubmissionQueue::FullWaits submit_full{};
    size_t peak_submit_depth{};
    std::unique_ptr<SubmissionQueue> submission_queue;
    std::jthread worker_thread;
    std::atomic<u64> recorded_tick{};
    std::atomic<u64> submitted_tick{};
    std::jthread progress_monitor;

    std::chrono::steady_clock::duration frame_interval{};
    std::chrono::steady_clock::time_point start_time{};
    double last_target_fps{};
    u64 max_frame_count{};
    u64 frame_counter{};

    Nx2Record::SeqTicks seq_ticks; ///< Cut c's tick handover (C notes, B reads)
};

/// Where the buffer runtime's commands go (§3.6/1): the scheduler, or with cut c on B, B's record
/// list for C to replay. With the stages off the list is null and nothing else changes.
struct RecordTarget {
    Scheduler* scheduler;
    RecordList* list; ///< Null: straight to the scheduler (stages off, cut a, joins)

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer>
    void Record(T&& command);

    template <typename T>
        requires std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer>
    void RecordWithUploadBuffer(T&& command);

    void RequestOutsideRenderPassOperationContext();
};

template <typename T>
    requires std::is_invocable_v<T, vk::CommandBuffer>
void RecordTarget::Record(T&& command) {
    if (list == nullptr) {
        scheduler->Record(std::forward<T>(command));
        return;
    }
    list->Record([command = std::forward<T>(command)](RecordContext& context) {
        command(context.cmdbuf);
    });
}

template <typename T>
    requires std::is_invocable_v<T, vk::CommandBuffer, vk::CommandBuffer>
void RecordTarget::RecordWithUploadBuffer(T&& command) {
    if (list == nullptr) {
        scheduler->RecordWithUploadBuffer(std::forward<T>(command));
        return;
    }
    list->Record([command = std::forward<T>(command)](RecordContext& context) {
        command(context.cmdbuf, context.upload_cmdbuf);
    });
}

inline void RecordTarget::RequestOutsideRenderPassOperationContext() {
    if (list == nullptr) {
        scheduler->RequestOutsideRenderPassOperationContext();
        return;
    }
    list->MarkOutsideRenderPass();
}

} // namespace Vulkan
