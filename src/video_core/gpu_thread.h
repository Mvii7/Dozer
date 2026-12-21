// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <functional>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <variant>

#include "common/bounded_threadsafe_queue.h"
#include "common/polyfill_thread.h"
#include "video_core/dma_pusher.h"
#include "video_core/framebuffer_config.h"

namespace Tegra {
struct FramebufferConfig;
namespace Control {
class Scheduler;
}
} // namespace Tegra

namespace Core {
namespace Frontend {
class GraphicsContext;
}
class System;
} // namespace Core

namespace VideoCore {
class RasterizerInterface;
class RendererBase;
} // namespace VideoCore

namespace VideoCommon::GPUThread {

/// Command to signal to the GPU thread that a command list is ready for processing
struct SubmitListCommand final {
    explicit SubmitListCommand(s32 channel_, Tegra::CommandList&& entries_)
        : channel{channel_}, entries{std::move(entries_)} {}

    s32 channel;
    Tegra::CommandList entries;
};

/// Command to signal to the GPU thread to flush a region
struct FlushRegionCommand final {
    explicit constexpr FlushRegionCommand(DAddr addr_, u64 size_) : addr{addr_}, size{size_} {}

    DAddr addr;
    u64 size;
};

/// Command to signal to the GPU thread to invalidate a region
struct InvalidateRegionCommand final {
    explicit constexpr InvalidateRegionCommand(DAddr addr_, u64 size_) : addr{addr_}, size{size_} {}

    DAddr addr;
    u64 size;
};

/// Command to signal to the GPU thread to flush and invalidate a region
struct FlushAndInvalidateRegionCommand final {
    explicit constexpr FlushAndInvalidateRegionCommand(DAddr addr_, u64 size_)
        : addr{addr_}, size{size_} {}

    DAddr addr;
    u64 size;
};

/// Command to make the gpu look into pending requests
struct GPUTickCommand final {};

/// Command to run a function on the GPU thread after the commands queued before it
struct RunCommand final {
    std::function<void()> func;
    /// With the split on, the front parses no further command list until func ran.
    bool front_waits{};
};

using CommandData =
    std::variant<std::monostate, SubmitListCommand, FlushRegionCommand, InvalidateRegionCommand,
                 FlushAndInvalidateRegionCommand, GPUTickCommand, RunCommand>;

struct CommandDataContainer {
    CommandDataContainer() = default;

    explicit CommandDataContainer(CommandData&& data_, u64 next_fence_, bool block_)
        : data{std::move(data_)}, fence{next_fence_}, block(block_) {}

    CommandData data;
    u64 fence{};
    bool block{};
};

/// Struct used to synchronize the GPU thread
struct SynchState final {
    using CommandQueue = Common::SPSCQueue<CommandDataContainer>;
    std::mutex write_lock;
    CommandQueue queue;
    u64 last_fence{};
    std::atomic<u64> signaled_fence{};
    /// Moves with each command pushed other than ticks and reads, and with each suspended channel
    /// resumed: work that may write guest memory.
    std::atomic<u64> work_pushed{};
    std::condition_variable_any cv;
};

/// Class used to manage the GPU thread
class ThreadManager final {
public:
    explicit ThreadManager(Core::System& system_);
    ~ThreadManager();

    /// Creates and starts the GPU thread.
    void StartThread(VideoCore::RendererBase& renderer, Core::Frontend::GraphicsContext& context,
                     Tegra::Control::Scheduler& scheduler);

    /// Push GPU command entries to be processed
    void SubmitList(s32 channel, Tegra::CommandList&& entries, bool is_async);

    /// Notify rasterizer that any caches of the specified region should be flushed to Switch memory
    void FlushRegion(DAddr addr, u64 size, bool is_async);

    /// Notify rasterizer that any caches of the specified region should be invalidated
    void InvalidateRegion(DAddr addr, u64 size);

    /// Notify rasterizer that any caches of the specified region should be flushed and invalidated
    void FlushAndInvalidateRegion(DAddr addr, u64 size, bool is_async);

    void TickGPU(bool is_async);

    /// Runs func on the GPU thread once the commands queued before it have been processed.
    void Run(std::function<void()>&& func, bool is_async, bool front_waits = false);

    /// Runs `func` on the GPU thread after every command queued before it, and waits for it.
    /// It doesn't count as work (WorkPushed): reads only write back what queued work wrote.
    void RunOrdered(std::function<void()>&& func, bool is_async) {
        const u64 epoch = WorkPushed();
        PushCommand(RunCommand{std::move(func)}, true, is_async, false);
        u64 drained = work_drained.load(std::memory_order_relaxed);
        while (drained < epoch && !work_drained.compare_exchange_weak(
                                      drained, epoch, std::memory_order_release,
                                      std::memory_order_relaxed)) {
        }
    }

    /// Whether work was queued that no RunOrdered has waited for yet.
    [[nodiscard]] bool MayHaveUndrainedWork() const {
        return work_drained.load(std::memory_order_acquire) < WorkPushed();
    }

    /// Counts a suspended channel about to go on as work queued now: a RunOrdered before it did
    /// not wait for the rest of its commands. On the GPU thread, before they run.
    void NoteResumedWork() {
        state.work_pushed.fetch_add(1, std::memory_order_acq_rel);
    }

    [[nodiscard]] u64 WorkPushed() const {
        return state.work_pushed.load(std::memory_order_acquire);
    }

    /// Starts the GPU thread split if it may run and waits for it (a guest CPU thread, before
    /// the first Switch 2 channel exists).
    void StartSplit();

    void NotifyShutdown();

private:
    /// Pushes a command to be executed by the GPU thread
    u64 PushCommand(CommandData&& command_data, bool block, bool is_async, bool is_work = true);

    Core::System& system;
    VideoCore::RasterizerInterface* rasterizer = nullptr;
    SynchState state;
    /// The newest WorkPushed() a RunOrdered waited for.
    std::atomic<u64> work_drained{};
    std::jthread thread;
};

} // namespace VideoCommon::GPUThread
