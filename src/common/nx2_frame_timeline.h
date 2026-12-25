// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"

/// EDEN_NX2_FRAME_TIMELINE=1 (off, with EDEN_NX2_SLOW_FRAME_MS): each slow frame's line gets one
/// more that tells when the game, the front and the back waited, so it shows who waited for whom.
namespace Common::Nx2FrameTimeline {

enum class Kind : size_t { GamePaced, GameWaits, FrontIdle, FrontHeld, BackIdle, GpuWait, Count };
inline constexpr std::array names{
    "game paced", "game waits", "front idle", "front held", "back idle", "GPU wait",
};
static_assert(names.size() == static_cast<size_t>(Kind::Count));

inline constexpr s64 MinNs = 300'000;    ///< Shorter waits are left out.
inline constexpr s64 JoinNs = 100'000;   ///< Waits closer together than this count as one.
inline constexpr size_t MaxSpans = 256; ///< Of a kind, between two frames.

struct Span {
    s64 start{};
    s64 end{};
};

/// One kind's waits.
class Track {
public:
    void Add(s64 start, s64 end) {
        std::scoped_lock lock{mutex};
        if (open.end != 0 && start - open.end < JoinNs) {
            open.start = (std::min)(open.start, start);
            open.end = (std::max)(open.end, end);
            return;
        }
        Close();
        open = {start, end};
    }

    /// The waits that began before `until`; the others stay for the next call.
    std::vector<Span> Take(s64 until) {
        std::scoped_lock lock{mutex};
        if (open.end != 0 && open.start < until) {
            Close();
            open = {};
        }
        const auto rest = std::ranges::find_if(
            spans, [until](const Span& span) { return span.start >= until; });
        std::vector<Span> taken(spans.begin(), rest);
        spans.erase(spans.begin(), rest);
        return taken;
    }

private:
    void Close() {
        if (open.end - open.start >= MinNs && spans.size() < MaxSpans) {
            spans.push_back(open);
        }
    }

    std::mutex mutex;
    Span open{};
    std::vector<Span> spans;
};

inline std::array<Track, static_cast<size_t>(Kind::Count)> g_tracks;

[[nodiscard]] inline bool On() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_FRAME_TIMELINE");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

/// A wait of the calling thread, in steady clock nanoseconds.
inline void Add(Kind kind, s64 start, s64 end) {
    if (On()) {
        g_tracks[static_cast<size_t>(kind)].Add(start, end);
    }
}

/// The waits of the frame, in ms after `frame_start`. A wait that goes on now is not in it.
[[nodiscard]] inline std::string Take(s64 frame_start, s64 frame_end) {
    std::string text;
    for (size_t i = 0; i < g_tracks.size(); ++i) {
        const auto spans = g_tracks[i].Take(frame_end);
        if (spans.empty()) {
            continue;
        }
        text += fmt::format("{}{}", text.empty() ? "" : " | ", names[i]);
        for (const Span& span : spans) {
            text += fmt::format(" {:.1f}-{:.1f}", static_cast<double>(span.start - frame_start) / 1e6,
                                static_cast<double>(span.end - frame_start) / 1e6);
        }
    }
    return text;
}

} // namespace Common::Nx2FrameTimeline
