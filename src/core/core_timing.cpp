// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <tuple>
#include <boost/container/small_vector.hpp>
#include "common/cpu_features.h"

#ifdef _WIN32
#include "common/windows/timer_resolution.h"
#endif

#include "common/logging.h"
#include "common/settings.h"
#include "common/uint128.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hardware_properties.h"

namespace Core::Timing {

constexpr s64 MAX_SLICE_LENGTH = 10000;

constexpr u32 CPU_CLOCK_BASE_MHZ = 1020;
constexpr u32 CPU_CLOCK_BOOST_MHZ = 1734;
constexpr u32 CPU_CLOCK_OVERCLOCK_MHZ = 2040;

constexpr u32 CpuClockTargetMhz(Settings::CpuClock clock) {
    switch (clock) {
    case Settings::CpuClock::Boost:
        return CPU_CLOCK_BOOST_MHZ;
    case Settings::CpuClock::Overclock:
        return CPU_CLOCK_OVERCLOCK_MHZ;
    default:
        return CPU_CLOCK_BASE_MHZ;
    }
}

std::shared_ptr<EventType> CreateEvent(std::string name, TimedCallback&& callback) {
    return std::make_shared<EventType>(std::move(callback), std::move(name));
}

struct CoreTiming::Event {
    s64 time;
    u64 fifo_order;
    std::weak_ptr<EventType> type;
    s64 reschedule_time;
    const EventType* type_ptr{};
    heap_t::handle_type handle{};

    // Sort by time, unless the times are the same, in which case sort by
    // the order added to the queue
    friend bool operator>(const Event& left, const Event& right) {
        return std::tie(left.time, left.fifo_order) > std::tie(right.time, right.fifo_order);
    }

    friend bool operator<(const Event& left, const Event& right) {
        return std::tie(left.time, left.fifo_order) < std::tie(right.time, right.fifo_order);
    }
};

CoreTiming::CoreTiming() = default;
CoreTiming::~CoreTiming() {
    Reset();
}

void CoreTiming::Initialize(std::function<void()>&& on_thread_init_) {
    Reset();
    on_thread_init = std::move(on_thread_init_);
    event_fifo_id = 0;
    cpu_ticks = 0;
    if (is_multicore) {
        timer_thread = std::jthread([this](std::stop_token stop_token) {
            Common::SetCurrentThreadName("HostTiming");
            Common::SetCurrentThreadPriority(Common::ThreadPriority::VeryHigh);
            Common::SetCurrentThreadToPerformanceCores();
            on_thread_init();
            has_started = true;

            // base frequency in MHz: 1ns (10^-9) = 1GHz (10^9)
            while (!stop_token.stop_requested()) {
                while (!paused && !stop_token.stop_requested()) {
                    paused_set = false;
                    if (auto const next_time = Advance(); next_time) {
                        // There are more events left in the queue, wait until the next event.
                        auto const wait_time = *next_time - GetGlobalTimeNs().count();
                        if (wait_time > 0) {
                            WaitForNextEvent(wait_time);
                        }
                    } else {
                        // Queue is empty, wait until another event is scheduled and signals us to
                        // continue.
                        wait_set = true;
                        event.Wait();
                    }
                    wait_set = false;
                }
                paused_set = true;
                pause_event.Wait();
            }
        });
    }
}

void CoreTiming::WaitForNextEvent(s64 wait_ns) {
#ifdef _WIN32
    // Sleep in the OS until shortly before the event: Event::WaitFor would occupy a logical
    // processor all the time (EDEN_NX2_TIMER_SLEEP=0: it does). Only one-shot events (the guest's
    // timers) get an exact wait at the end (HostWaitMargin); looping ones (polls every 0.5 and
    // 1 ms among them) come up to about a timer tick late.
    static const bool sleeps = [] {
        const char* value = std::getenv("EDEN_NX2_TIMER_SLEEP");
        const bool on = value == nullptr || value[0] != '0';
        LOG_INFO(Core_Timing, "HostTiming {} between events (EDEN_NX2_TIMER_SLEEP)",
                 on ? "sleeps" : "does not sleep");
        return on;
    }();
#else
    constexpr bool sleeps = false;
#endif
    if (!sleeps) {
        event.WaitFor(std::chrono::nanoseconds{wait_ns});
        return;
    }
    const s64 start = GetGlobalTimeNs().count();
    const s64 margin = wait_margin.Get(start);
    s64 until_exact = (std::numeric_limits<s64>::max)();
    s64 sleep_ns = wait_ns;
    {
        std::scoped_lock lock{basic_lock};
        for (const Event& e : event_queue) {
            if (e.reschedule_time == 0) {
                until_exact = (std::min)(until_exact, e.time - margin - start);
            }
        }
        // The caller looks at the queue again after the sleep, then waits here for the rest.
        sleep_ns = (std::min)(wait_ns, until_exact);
        wake_before_ns = start + sleep_ns + margin;
    }
    if (until_exact <= 0) {
        event.WaitFor(std::chrono::nanoseconds{wait_ns});
        wait_margin.OnPreciseWait(GetGlobalTimeNs().count() - start);
        return;
    }
    if (!event.SleepFor(std::chrono::nanoseconds{sleep_ns})) {
        wait_margin.OnOversleep(GetGlobalTimeNs().count() - start - sleep_ns);
    }
}

void CoreTiming::ClearPendingEvents() {
    std::scoped_lock lock{advance_lock, basic_lock};
    event_queue.clear();
    event.Set();
}

void CoreTiming::Pause(bool is_paused) {
    paused = is_paused;
    pause_event.Set();

    if (!is_paused) {
        pause_end_time = GetGlobalTimeNs().count();
    }
}

void CoreTiming::SyncPause(bool is_paused) {
    if (is_paused == paused && paused_set == paused) {
        return;
    }

    Pause(is_paused);
    if (timer_thread.joinable()) {
        if (!is_paused) {
            pause_event.Set();
        }
        event.Set();
        while (paused_set != is_paused)
            ;
    }

    if (!is_paused) {
        pause_end_time = GetGlobalTimeNs().count();
    }
}

bool CoreTiming::IsRunning() const {
    return !paused_set;
}

bool CoreTiming::HasPendingEvents() const {
    std::scoped_lock lock{basic_lock};
    return !(wait_set && event_queue.empty());
}

void CoreTiming::ScheduleEvent(std::chrono::nanoseconds ns_into_future,
                               const std::shared_ptr<EventType>& event_type, bool absolute_time) {
    {
        std::scoped_lock scope{basic_lock};
        const auto next_time{absolute_time ? ns_into_future : GetGlobalTimeNs() + ns_into_future};

        auto h{event_queue.emplace(
            Event{next_time.count(), event_fifo_id++, event_type, 0, event_type.get()})};
        (*h).handle = h;
    }

    event.Set();
}

void CoreTiming::RescheduleEvent(std::chrono::nanoseconds ns_into_future,
                                 const std::shared_ptr<EventType>& event_type, bool absolute_time) {
    bool should_wake = true;
    {
        std::scoped_lock scope{basic_lock};
        const auto next_time{absolute_time ? ns_into_future : GetGlobalTimeNs() + ns_into_future};
        const s64 target_ns = next_time.count();
        const EventType* const target_ptr = event_type.get();

        event_type->sequence_number++;

        bool updated = false;
        s64 previous_time = (std::numeric_limits<s64>::max)();
        std::optional<heap_t::handle_type> existing_handle;
        boost::container::small_vector<heap_t::handle_type, 4> duplicates;
        for (auto itr = event_queue.begin(); itr != event_queue.end(); ++itr) {
            if (itr->type_ptr == target_ptr) {
                if (!existing_handle) {
                    existing_handle = itr->handle;
                    previous_time = itr->time;
                } else {
                    previous_time = (std::min)(previous_time, itr->time);
                    duplicates.push_back(itr->handle);
                }
            }
        }
        if (existing_handle) {
            for (const auto& handle : duplicates) {
                event_queue.erase(handle);
            }
            const s64 prev_top = event_queue.top().time;
            event_queue.update(
                *existing_handle,
                Event{target_ns, event_fifo_id++, event_type, 0, target_ptr, *existing_handle});
            updated = true;
            should_wake = wait_set.load(std::memory_order_relaxed) || target_ns < prev_top ||
                          target_ns < previous_time || target_ns < wake_before_ns;
        }
        if (!updated) {
            const bool was_empty = event_queue.empty();
            const s64 prev_top =
                was_empty ? (std::numeric_limits<s64>::max)() : event_queue.top().time;
            auto h{event_queue.emplace(
                Event{target_ns, event_fifo_id++, event_type, 0, target_ptr})};
            (*h).handle = h;
            should_wake =
                was_empty || wait_set.load(std::memory_order_relaxed) || target_ns < prev_top ||
                target_ns < wake_before_ns;
        }
    }

    if (should_wake) {
        event.Set();
    }
}

void CoreTiming::ScheduleLoopingEvent(std::chrono::nanoseconds start_time,
                                      std::chrono::nanoseconds resched_time,
                                      const std::shared_ptr<EventType>& event_type,
                                      bool absolute_time) {
    {
        std::scoped_lock scope{basic_lock};
        const auto next_time{absolute_time ? start_time : GetGlobalTimeNs() + start_time};

        auto h{event_queue.emplace(Event{next_time.count(), event_fifo_id++, event_type,
                                         resched_time.count(), event_type.get()})};
        (*h).handle = h;
    }

    event.Set();
}

void CoreTiming::UnscheduleEvent(const std::shared_ptr<EventType>& event_type,
                                 UnscheduleEventType type) {
    {
        std::scoped_lock lk{basic_lock};

        const EventType* const target_ptr = event_type.get();
        boost::container::small_vector<heap_t::handle_type, 8> to_remove;
        for (auto itr = event_queue.begin(); itr != event_queue.end(); ++itr) {
            if (itr->type_ptr == target_ptr) {
                to_remove.push_back(itr->handle);
            }
        }

        for (auto& h : to_remove) {
            event_queue.erase(h);
        }

        event_type->sequence_number++;
    }

    // Force any in-progress events to finish
    if (type == UnscheduleEventType::Wait) {
        std::scoped_lock lk{advance_lock};
    }
}

static u64 GetNextTickCount(u64 next_ticks) {
    if (Settings::values.use_custom_cpu_ticks.GetValue()) {
        return Settings::values.cpu_ticks.GetValue();
    }
    return next_ticks;
}

void CoreTiming::AddTicks(u64 ticks_to_add) {
    const u64 ticks = GetNextTickCount(ticks_to_add);
    cpu_ticks += ticks;
    downcount -= static_cast<s64>(ticks);
}

void CoreTiming::Idle() {
    AddTicks(1000U);
}

void CoreTiming::ResetTicks() {
    downcount = MAX_SLICE_LENGTH;
}

u64 CoreTiming::GetClockTicks() const {
    return GetClockTicksIn(std::chrono::nanoseconds{0});
}

u64 CoreTiming::GetClockTicksIn(std::chrono::nanoseconds ahead) const {
    u64 fres = is_multicore ? Common::g_wall_clock.GetCNTPCT() : Common::g_wall_clock.CPUTickToGuestCNTPCT(cpu_ticks);
    if (ahead.count() > 0) {
        fres += Common::MultiplyAndDivide64(static_cast<u64>(ahead.count()),
                                            Common::g_wall_clock.GetGuestCNTFRQ(), 1'000'000'000ULL);
    }
    const u32 target = CpuClockTargetMhz(Settings::values.cpu_clock.GetValue());
    const bool sync_core_speed = ::Settings::values.sync_core_speed.GetValue();
    // Ocarina of Time's frame rate patch and Mario Kart World's minimum fps code take their speed
    // from this counter: real time only.
    if ((target != CPU_CLOCK_BASE_MHZ || sync_core_speed) &&
        (g_nx2_oot_dyn_applied.load(std::memory_order_relaxed) ||
         g_nx2_mkw_dyn_counts.load(std::memory_order_relaxed) != 0)) {
        return fres;
    }
    if (target != CPU_CLOCK_BASE_MHZ) {
        fres = fres * target / CPU_CLOCK_BASE_MHZ;
    }
    if (sync_core_speed) {
        auto const ticks = f64(fres);
        auto const speed_limit = f64(Settings::SpeedLimit()) * 0.01;
        return u64(ticks / speed_limit);
    }
    return fres;
}

u64 CoreTiming::GetGPUTicks() const {
    return is_multicore
        ? Common::g_wall_clock.GetGPUTick()
        : Common::WallClock::CPUTickToGPUTick(cpu_ticks);
}

std::optional<s64> CoreTiming::Advance() {
    std::scoped_lock lock{advance_lock, basic_lock};
    global_timer = GetGlobalTimeNs().count();

    while (!event_queue.empty() && event_queue.top().time <= global_timer) {
        const Event& evt = event_queue.top();

        if (const auto event_type{evt.type.lock()}) {
            const auto evt_time = evt.time;
            const auto evt_sequence_num = event_type->sequence_number;

            if (evt.reschedule_time == 0) {
                event_queue.pop();

                basic_lock.unlock();

                event_type->callback(
                    evt_time, std::chrono::nanoseconds{GetGlobalTimeNs().count() - evt_time});

                basic_lock.lock();
            } else {
                basic_lock.unlock();

                const auto new_schedule_time{event_type->callback(
                    evt_time, std::chrono::nanoseconds{GetGlobalTimeNs().count() - evt_time})};

                basic_lock.lock();

                if (evt_sequence_num != event_type->sequence_number) {
                    // Heap handle is invalidated after external modification.
                    continue;
                }

                const auto next_schedule_time{new_schedule_time.has_value()
                                                  ? new_schedule_time.value().count()
                                                  : evt.reschedule_time};

                // If this event was scheduled into a pause, its time now is going to be way
                // behind. Re-set this event to continue from the end of the pause.
                auto next_time{evt.time + next_schedule_time};
                if (evt.time < pause_end_time) {
                    next_time = pause_end_time + next_schedule_time;
                }

                event_queue.update(evt.handle, Event{next_time, event_fifo_id++, evt.type,
                                                     next_schedule_time, evt.type_ptr, evt.handle});
            }
        }

        global_timer = GetGlobalTimeNs().count();
    }

    if (!event_queue.empty()) {
        return event_queue.top().time;
    } else {
        return std::nullopt;
    }
}

void CoreTiming::Reset() {
    paused = true;
    // Request the stop before waking the thread: woken first, it could take the wake-up, see no
    // stop request yet, and go back to waiting on pause_event for good (the join below then hung
    // the frontend at boot).
    if (timer_thread.joinable()) {
        timer_thread.request_stop();
    }
    pause_event.Set();
    event.Set();
    if (timer_thread.joinable()) {
        timer_thread.join();
    }
    has_started = false;
}

/// @brief Returns current time in nanoseconds.
std::chrono::nanoseconds CoreTiming::GetGlobalTimeNs() const noexcept {
    return is_multicore
        ? Common::g_wall_clock.GetTimeNS()
        : std::chrono::nanoseconds{Common::WallClock::CPUTickToNS(cpu_ticks)};
}

/// @brief Returns current time in microseconds.
std::chrono::microseconds CoreTiming::GetGlobalTimeUs() const noexcept {
    return is_multicore
        ? Common::g_wall_clock.GetTimeUS()
        : std::chrono::microseconds{Common::WallClock::CPUTickToUS(cpu_ticks)};
}

#ifdef _WIN32
void CoreTiming::SetTimerResolutionNs(std::chrono::nanoseconds ns) {
    timer_resolution_ns = ns.count();
}
#endif

} // namespace Core::Timing
