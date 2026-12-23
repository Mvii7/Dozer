// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/nx2_slow_frame.h"

/// EDEN_NX2_SLOW_FRAME_MS: the longest time of each frame the split GPU back had nothing to run,
/// and what the game was given before it sent the command list that ended it.
namespace Common::Nx2BackGap {

/// What the game may have waited for.
enum class Event : size_t {
    Syncpoint,    ///< The back incremented a guest syncpoint
    SlotEvent,    ///< An nx2:syncpt event the game waits on was signalled
    HostFence,    ///< The fence thread finished a wait for the host GPU
    PresentReply, ///< The game's present call returned
    Count,
};
inline constexpr std::array event_names{"syncpoint", "syncpoint event", "host fence",
                                        "present reply"};
static_assert(event_names.size() == static_cast<size_t>(Event::Count));

using Times = std::array<s64, event_names.size()>;

struct Gap {
    s64 start{};
    s64 length{};
    u32 lists{};  ///< Command lists the game sent in it
    s64 list{};   ///< When it sent the last of them
    Times events{}; ///< The last of each event before that list
};

inline std::array<std::atomic<s64>, event_names.size()> g_event_ns{};
inline std::mutex g_mutex;
inline Gap g_open;    ///< start 0: the back is working
inline Gap g_longest; ///< Since the last Take

inline void Note(Event event) {
    if (Nx2SlowFrame::Enabled()) {
        g_event_ns[static_cast<size_t>(event)].store(Nx2SlowFrame::NowNs(),
                                                     std::memory_order_relaxed);
    }
}

/// The game sent a command list.
inline void NoteList() {
    if (!Nx2SlowFrame::Enabled()) {
        return;
    }
    std::scoped_lock lock{g_mutex};
    if (g_open.start == 0) {
        return;
    }
    ++g_open.lists;
    g_open.list = Nx2SlowFrame::NowNs();
    for (size_t i = 0; i < g_event_ns.size(); ++i) {
        g_open.events[i] = g_event_ns[i].load(std::memory_order_relaxed);
    }
}

/// The back sleeps from the construction to the destruction.
class Sleep {
public:
    Sleep() : enabled{Nx2SlowFrame::Enabled()} {
        if (enabled) {
            std::scoped_lock lock{g_mutex};
            g_open = Gap{.start = Nx2SlowFrame::NowNs()};
        }
    }
    ~Sleep() {
        if (enabled) {
            std::scoped_lock lock{g_mutex};
            g_open.length = Nx2SlowFrame::NowNs() - g_open.start;
            if (g_open.length > g_longest.length) {
                g_longest = g_open;
            }
            g_open = {};
        }
    }
    Sleep(const Sleep&) = delete;
    Sleep& operator=(const Sleep&) = delete;

private:
    bool enabled;
};

/// The longest gap since the last call.
[[nodiscard]] inline Gap Take() {
    std::scoped_lock lock{g_mutex};
    return std::exchange(g_longest, {});
}

/// Times in ms from the gap's start: negative before it.
[[nodiscard]] inline std::string Describe(const Gap& gap) {
    const auto ms = [](s64 ns) { return static_cast<double>(ns) / 1e6; };
    std::string text = fmt::format("{:.2f} ms", ms(gap.length));
    if (gap.lists == 0) {
        return text + ", no list sent in it";
    }
    text += fmt::format(", {} lists sent, the last at {:+.2f}; before it", gap.lists,
                        ms(gap.list - gap.start));
    for (size_t i = 0; i < event_names.size(); ++i) {
        text += gap.events[i] == 0 ? fmt::format(" {} never", event_names[i])
                                   : fmt::format(" {} {:+.2f}", event_names[i],
                                                 ms(gap.events[i] - gap.start));
        text += i + 1 < event_names.size() ? "," : "";
    }
    return text;
}

} // namespace Common::Nx2BackGap
