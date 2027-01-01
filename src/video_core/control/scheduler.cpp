// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/assert.h"
#include "common/logging.h"
#include "core/core.h"
#include "video_core/control/channel_state.h"
#include "video_core/control/scheduler.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_stage_api.h"
#include "video_core/nx2_stage_proxy.h"
#include "video_core/nx2_stages.h"

namespace Tegra::Control {

namespace {
Scheduler* g_current{};

bool StageJoinDiagEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_STAGE_JOIN_DIAG");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

void RecordChannelJoin(s32 from_bind, s32 to_bind, size_t from_as, size_t to_as, u64 ns) {
    struct Entry {
        s32 from_bind{};
        s32 to_bind{};
        bool same_as{};
        u64 count{};
        u64 total_ns{};
    };
    using Clock = std::chrono::steady_clock;
    thread_local std::array<Entry, 32> entries{};
    thread_local size_t used = 0;
    thread_local Clock::time_point window_start = Clock::now();
    const bool same_as = from_as == to_as;
    for (size_t i = 0; i < used; ++i) {
        if (entries[i].from_bind == from_bind && entries[i].to_bind == to_bind &&
            entries[i].same_as == same_as) {
            ++entries[i].count;
            entries[i].total_ns += ns;
            break;
        }
        if (i + 1 == used && used < entries.size()) {
            entries[used++] = {from_bind, to_bind, same_as, 1, ns};
            break;
        }
    }
    if (used == 0) {
        entries[used++] = {from_bind, to_bind, same_as, 1, ns};
    }
    const auto now = Clock::now();
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now - window_start);
    if (elapsed >= std::chrono::seconds{2}) {
        const double secs = static_cast<double>(elapsed.count()) / 1e9;
        std::string line;
        for (size_t i = 0; i < used; ++i) {
            const auto& e = entries[i];
            line += fmt::format("{}{}->{} ({}) {} ({:.2f} ms/s)", i == 0 ? "" : " | ",
                                e.from_bind, e.to_bind, e.same_as ? "same_as" : "diff_as",
                                e.count, static_cast<double>(e.total_ns) / (secs * 1e6));
        }
        LOG_INFO(HW_GPU, "nx2 channel join diag ({:.2f} s): {}", secs, line);
        used = 0;
        window_start = now;
    }
}
} // Anonymous namespace

Scheduler::Scheduler() {
    g_current = this;
}

Scheduler::~Scheduler() {
    if (g_current == this) {
        g_current = nullptr;
    }
}

Scheduler* Scheduler::Current() {
    return g_current;
}

std::vector<std::shared_ptr<ChannelState>> Scheduler::Channels() {
    std::scoped_lock lk{scheduling_guard};
    std::vector<std::shared_ptr<ChannelState>> result;
    result.reserve(channels.size());
    for (const auto& [id, channel] : channels) {
        result.push_back(channel);
    }
    return result;
}

void Scheduler::BindChannelStaged(GPU& gpu, s32 bind_id) {
    namespace Stages = VideoCommon::Nx2Stages;
    auto& split = VideoCommon::GpuSplit::Get();
    ChannelState* channel;
    {
        std::scoped_lock lk{scheduling_guard};
        const auto it = channels.find(bind_id);
        ASSERT(it != channels.end());
        channel = it->second.get();
    }
    if (!staged_bind.Join(split.Session(), bind_id, channel->memory_manager,
                          Stages::ChannelStaged(*channel))) {
        split.Defer([this, gpu_ptr = &gpu, bind_id] {
            std::scoped_lock lk{scheduling_guard};
            gpu_ptr->BindChannel(bind_id);
        });
        return;
    }
    // Tagged OnA to join with its own reason (DeferTarget::Join counts as Tagged). Where ring 1
    // runs elsewhere (=3), it binds as before.
    split.DeferTo<VideoCommon::DeferTarget::OnA>([this, gpu_ptr = &gpu, channel, bind_id] {
        const auto bind = [&] {
            Stages::StageBoundChannel(*channel);
            std::scoped_lock lk{scheduling_guard};
            gpu_ptr->BindChannel(bind_id);
        };
        if (Stages::Forwarding()) {
            static const bool async_channel = [] {
                const char* value = std::getenv("EDEN_NX2_ASYNC_CHANNEL");
                return value != nullptr && value[0] != '\0' && value[0] != '0';
            }();
            thread_local s32 last_bind{-1};
            thread_local size_t last_as{};
            const size_t as_id =
                channel->memory_manager != nullptr ? channel->memory_manager->GetID() : 0;
            const bool can_async = async_channel && Stages::Get().ab_primary &&
                                   Stages::ChannelStaged(*channel) && last_bind != -1 &&
                                   last_as == as_id;
            if (can_async) {
                bind();
            } else if (StageJoinDiagEnabled()) {
                const auto start = std::chrono::steady_clock::now();
                std::chrono::steady_clock::time_point joined_at{};
                Stages::JoinFromA(Stages::JoinReason::Channel, [&] {
                    joined_at = std::chrono::steady_clock::now();
                    bind();
                });
                const u64 ns = static_cast<u64>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(joined_at - start)
                        .count());
                RecordChannelJoin(last_bind, bind_id, last_as, as_id, ns);
            } else {
                Stages::JoinFromA(Stages::JoinReason::Channel, bind);
            }
            last_bind = bind_id;
            last_as = as_id;
        } else {
            bind();
        }
    });
}

void Scheduler::BindChannel(GPU& gpu, s32 bind_id) {
    // Back stages at =1 and =2 only: with the stages off or at =3 there is no proxy (K1).
    if (VideoCommon::Nx2Stages::Proxy() != nullptr) [[unlikely]] {
        BindChannelStaged(gpu, bind_id);
        return;
    }
    // With the GPU thread split the rasterizer's channel switches with the methods around it, on
    // the back thread (deferred outside the lock: the back takes it to bind).
    if (auto& split = VideoCommon::GpuSplit::Get(); split.Active()) {
        split.Defer([this, gpu_ptr = &gpu, bind_id] {
            std::scoped_lock lk{scheduling_guard};
            gpu_ptr->BindChannel(bind_id);
        });
        return;
    }
    std::scoped_lock lk{scheduling_guard};
    gpu.BindChannel(bind_id);
}

void Scheduler::Push(GPU& gpu, s32 channel, CommandList&& entries) {
    std::shared_ptr<ChannelState> channel_state;
    {
        std::unique_lock lk(scheduling_guard);
        auto it = channels.find(channel);
        ASSERT(it != channels.end());
        channel_state = it->second;
    }
    BindChannel(gpu, channel_state->bind_id);
    // Process commands outside the lock to reduce contention.
    // Multiple channels can prepare their commands in parallel.
    channel_state->payload->dma_pusher.Push(std::move(entries));
    channel_state->payload->dma_pusher.DispatchCalls();
    if (channel_state->payload->dma_pusher.HasPendingWork() &&
        std::find(pending_channels.begin(), pending_channels.end(), channel_state) ==
            pending_channels.end()) {
        pending_channels.push_back(channel_state);
    }
    if (!pending_channels.empty()) {
        ResumePending(gpu);
    }
}

bool Scheduler::WantsListPoll(u64 now_ns) const {
    return std::any_of(pending_channels.begin(), pending_channels.end(), [now_ns](const auto& state) {
        return state->payload->dma_pusher.WantsListPoll(now_ns);
    });
}

bool Scheduler::ResumePending(GPU& gpu) {
    bool resumed = false;
    // Running one channel can release the semaphore another waits for: retry until none moves.
    for (bool progress = true; progress;) {
        progress = false;
        for (const auto& state : pending_channels) {
            auto& dma_pusher = state->payload->dma_pusher;
            // Powered off (shutting down), DispatchCalls returns at once and the acquire stays
            // pending: resuming it again counted as progress forever and the GPU thread never
            // reached its stop request (closing the game hung).
            if (!dma_pusher.system.IsPoweredOn()) {
                return resumed;
            }
            if (!dma_pusher.HasPendingWork() || !dma_pusher.CanResume()) {
                continue;
            }
            BindChannel(gpu, state->bind_id);
            dma_pusher.DispatchCalls();
            progress = true;
            resumed = true;
        }
    }
    std::erase_if(pending_channels, [](const auto& state) {
        return !state->payload->dma_pusher.HasPendingWork();
    });
    return resumed;
}

void Scheduler::DeclareChannel(std::shared_ptr<ChannelState> new_channel) {
    s32 channel = new_channel->bind_id;
    std::unique_lock lk(scheduling_guard);
    channels.emplace(channel, new_channel);
}

} // namespace Tegra::Control
