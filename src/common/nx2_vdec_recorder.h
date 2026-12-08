// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "common/common_types.h"
#include "common/logging.h"

// A flight recorder for the Switch 2 video decoder (nx2:vdecsvc, nx2_gsv.h) and the nx2:syncpt
// waits on its frames. The last events are kept in memory at all times and logged only when the
// guest breaks (svcBreak): Mario Kart World's abort (2162-0001) in
// movie::detail::VideoDecoderEventManager::Loop is too rare to catch with EDEN_NX2_VDEC_TRACE.
// EDEN_NX2_VDEC_RECORDER=0 turns it off.
namespace Common::Nx2VdecRecorder {

class Ring {
public:
    struct Entry {
        s64 first_ns{};
        s64 last_ns{};
        u32 repeats{}; ///< Identical events folded into this one (polling)
        std::string text;
    };

    explicit Ring(std::size_t capacity) : m_entries(capacity) {}

    // An event identical to one of the last two is folded into it: a poll records its call and
    // its reply, which alternate. A folded entry keeps its first and last time.
    void Add(s64 now_ns, std::string text) {
        std::scoped_lock lk{m_mutex};
        const u64 recent = std::min<u64>({m_count, m_entries.size(), 2});
        for (u64 back = 1; back <= recent; ++back) {
            Entry& entry = m_entries[(m_count - back) % m_entries.size()];
            if (entry.text == text) {
                ++entry.repeats;
                entry.last_ns = now_ns;
                return;
            }
        }
        m_entries[m_count % m_entries.size()] = {now_ns, now_ns, 0, std::move(text)};
        ++m_count;
    }

    // The kept entries, oldest first, and how many older ones were overwritten. Empties the ring.
    std::pair<std::vector<Entry>, u64> Take() {
        std::scoped_lock lk{m_mutex};
        const u64 kept = std::min<u64>(m_count, m_entries.size());
        std::vector<Entry> entries;
        entries.reserve(kept);
        for (u64 i = m_count - kept; i < m_count; ++i) {
            entries.push_back(std::move(m_entries[i % m_entries.size()]));
        }
        const u64 overwritten = m_count - kept;
        m_count = 0;
        return {std::move(entries), overwritten};
    }

private:
    std::mutex m_mutex;
    std::vector<Entry> m_entries;
    u64 m_count{}; ///< Entries added since the last Take
};

// About 6 s of a playing movie (a submit, a release, a 213 and a decoded frame per frame).
constexpr std::size_t Capacity = 2048;
constexpr u32 MaxSyncpoints = 192; // Tegra::Host1x::SyncpointManager

inline Ring& GetRing() {
    static Ring ring{Capacity};
    return ring;
}

inline std::atomic<bool>& Recorded() {
    static std::atomic<bool> recorded{};
    return recorded;
}

inline s64 NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_VDEC_RECORDER");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

template <typename... Args>
void Record(fmt::format_string<Args...> format, Args&&... args) {
    if (!Enabled()) {
        return;
    }
    GetRing().Add(NowNs(), fmt::format(format, std::forward<Args>(args)...));
    Recorded().store(true, std::memory_order_relaxed);
}

// The syncpoints that count a decoder's frames: nx2:syncpt records the waits on them.
inline std::array<std::atomic<bool>, MaxSyncpoints>& WatchedSyncpoints() {
    static std::array<std::atomic<bool>, MaxSyncpoints> watched{};
    return watched;
}

inline void Watch(u32 syncpoint, bool watch) {
    if (Enabled() && syncpoint < MaxSyncpoints) {
        WatchedSyncpoints()[syncpoint].store(watch, std::memory_order_relaxed);
    }
}

inline bool Watches(u32 syncpoint) {
    return syncpoint < MaxSyncpoints &&
           WatchedSyncpoints()[syncpoint].load(std::memory_order_relaxed);
}

// The entries as log text, times relative to now_ns.
inline std::vector<std::string> Format(const std::vector<Ring::Entry>& entries, s64 now_ns) {
    std::vector<std::string> lines;
    lines.reserve(entries.size());
    for (const auto& entry : entries) {
        std::string line =
            fmt::format("[{:9.3f} ms] {}", (entry.first_ns - now_ns) / 1e6, entry.text);
        if (entry.repeats != 0) {
            line += fmt::format(" (x{}, last at {:.3f} ms)", entry.repeats + 1,
                                (entry.last_ns - now_ns) / 1e6);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

// Logs what was recorded since the last dump, if anything.
inline void Dump(std::string_view reason) {
    if (!Recorded().exchange(false, std::memory_order_relaxed)) {
        return;
    }
    const s64 now = NowNs();
    auto [entries, overwritten] = GetRing().Take();
    const auto lines = Format(entries, now);
    LOG_ERROR(Service, "nx2:vdec recorder ({}): the last {} video decoder events{}, times before now",
              reason, lines.size(),
              overwritten != 0 ? fmt::format(" ({} older ones not kept)", overwritten) : "");
    constexpr std::size_t LinesPerMessage = 32;
    for (std::size_t i = 0; i < lines.size(); i += LinesPerMessage) {
        const auto end = lines.begin() + std::min(i + LinesPerMessage, lines.size());
        LOG_INFO(Service, "nx2:vdec recorder:\n{}", fmt::join(lines.begin() + i, end, "\n"));
    }
}

} // namespace Common::Nx2VdecRecorder
