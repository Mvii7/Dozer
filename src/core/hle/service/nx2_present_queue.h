// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>

#include "common/common_types.h"
#include "core/core_timing.h"
#include "video_core/host1x/syncpoint_manager.h"

namespace Service {

/**
 * Release fences of presented Switch 2 buffers: each present takes the next value of one syncpoint,
 * reached in present order once the buffer's deadline has passed and the renderer composited it.
 *
 * Only the CoreTiming thread increments the syncpoint. A composite can run inside another
 * syncpoint's increment, under the SyncpointManager's lock, so Composited only marks the buffer.
 */
class Nx2PresentReleaseQueue : public std::enable_shared_from_this<Nx2PresentReleaseQueue> {
public:
    static constexpr size_t Capacity = 15; // the buffer slots the service advertises

    Nx2PresentReleaseQueue(Core::Timing::CoreTiming& timing_,
                           Tegra::Host1x::SyncpointManager& syncpoints_, u32 syncpoint_id_)
        : timing{timing_}, syncpoints{syncpoints_}, syncpoint_id{syncpoint_id_},
          last_value{syncpoints.GetGuestSyncpointValue(syncpoint_id)},
          timer{Core::Timing::CreateEvent(
              "nx2:vi2:BufferRelease",
              [this](s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
                  ReleaseDue();
                  return std::nullopt;
              })} {}

    ~Nx2PresentReleaseQueue() {
        Stop();
    }

    /// Reaches every outstanding value. The syncpoint is not incremented after this returns.
    void Stop() {
        size_t outstanding{};
        {
            std::scoped_lock lk{mutex};
            if (std::exchange(stopped, true)) {
                return;
            }
            outstanding = pending.size();
            pending.clear();
        }
        timing.UnscheduleEvent(timer); // waits for a running ReleaseDue
        Increment(outstanding);
    }

    /// Queues a release at the CoreTiming time `deadline`, not before the ones queued earlier.
    /// Returns its syncpoint value, or nothing when every slot is pending.
    std::optional<u32> Queue(std::chrono::nanoseconds deadline) {
        std::scoped_lock lk{mutex};
        if (stopped || pending.size() >= Capacity) {
            return std::nullopt;
        }
        pending.push_back({deadline, ++last_value, false});
        return last_value;
    }

    /// Marks the buffer composited. May outlive the queue.
    std::function<void()> OnComposited(u32 value) {
        return [weak = weak_from_this(), value] {
            if (const auto queue = weak.lock()) {
                queue->Composited(value);
            }
        };
    }

private:
    struct Release {
        std::chrono::nanoseconds deadline;
        u32 value;
        bool composited;
    };

    void Composited(u32 value) {
        std::scoped_lock lk{mutex};
        const auto it = std::ranges::find(pending, value, &Release::value);
        if (it != pending.end()) {
            it->composited = true;
            Arm();
        }
    }

    void ReleaseDue() {
        size_t due{};
        {
            std::scoped_lock lk{mutex};
            armed = false;
            const auto now = timing.GetGlobalTimeNs();
            while (!pending.empty() && pending.front().composited && pending.front().deadline <= now) {
                pending.pop_front();
                ++due;
            }
            Arm();
        }
        Increment(due);
    }

    /// Under the mutex: schedules the oldest release once its buffer is composited.
    void Arm() {
        if (!stopped && !armed && !pending.empty() && pending.front().composited) {
            armed = true;
            timing.ScheduleEvent(pending.front().deadline, timer, true);
        }
    }

    /// Never under the mutex: it takes the SyncpointManager's lock.
    void Increment(size_t count) {
        for (size_t i = 0; i < count; ++i) {
            syncpoints.IncrementGuest(syncpoint_id);
        }
    }

    Core::Timing::CoreTiming& timing;
    Tegra::Host1x::SyncpointManager& syncpoints;
    const u32 syncpoint_id;
    std::mutex mutex;
    std::deque<Release> pending;
    u32 last_value;
    bool armed{};
    bool stopped{};
    std::shared_ptr<Core::Timing::EventType> timer;
};

} // namespace Service
