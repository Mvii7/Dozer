// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstdlib>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"

namespace Vulkan {

/// The last draws and dispatches the rasterizer recorded, printed when a GPU tick stalls: the
/// work of the stuck submission is among them. EDEN_NX2_WORK_RING=1 records them (off by
/// default: a write on every draw and dispatch, and 12 MiB).
class GpuWorkRing {
public:
    static bool Enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_WORK_RING");
            return value != nullptr && value[0] == '1';
        }();
        return enabled;
    }

    static GpuWorkRing& Get() {
        static GpuWorkRing ring;
        return ring;
    }

    /// What a stall or device loss report shows of the recorded work.
    static std::string DumpTickIfEnabled(u64 tick) {
        return Enabled() ? Get().DumpTick(tick) : std::string{" (EDEN_NX2_WORK_RING=1 records it)"};
    }

    static std::string DumpRecentIfEnabled() {
        return Enabled() ? Get().DumpRecent() : std::string{" (EDEN_NX2_WORK_RING=1 records it)"};
    }

    void Reset() noexcept {
        next.store(0, std::memory_order_relaxed);
    }

    void Push(char kind, u64 tick, u64 a, u64 b, u32 c, u32 d, u32 e) noexcept {
        Entry& entry = entries[next.fetch_add(1, std::memory_order_relaxed) % entries.size()];
        entry = {kind, tick, a, b, c, d, e};
    }

    /// The distinct work recorded on `tick` (a stuck submission), with repeat counts (racy: a
    /// diagnostic).
    std::string DumpTick(u64 tick) const {
        std::string text;
        const u64 end = next.load(std::memory_order_relaxed);
        const u64 first = end > entries.size() ? end - entries.size() : 0;
        const Entry* last = nullptr;
        u32 repeats = 0;
        size_t lines = 0;
        const auto flush = [&] {
            if (last != nullptr && lines++ < 200) {
                text += fmt::format("\n  {} {:#x} {:#x} {} {} {} x{}", last->kind, last->a, last->b,
                                    last->c, last->d, last->e, repeats);
            }
        };
        for (u64 i = first; i < end; ++i) {
            const Entry& e = entries[i % entries.size()];
            if (e.tick != tick) {
                continue;
            }
            if (last != nullptr && last->kind == e.kind && last->a == e.a && last->b == e.b &&
                last->c == e.c && last->d == e.d && last->e == e.e) {
                ++repeats;
                continue;
            }
            flush();
            last = &e;
            repeats = 1;
        }
        flush();
        return text.empty() ? std::string{" (none left in the ring)"} : text;
    }

    /// The most recent distinct work recorded across ticks, with repeat counts (racy: a
    /// diagnostic for VK_ERROR_DEVICE_LOST).
    std::string DumpRecent(size_t max_lines = 80) const {
        const u64 end = next.load(std::memory_order_relaxed);
        const u64 first = end > entries.size() ? end - entries.size() : 0;
        std::array<Entry, 80> recent{};
        std::array<u32, 80> counts{};
        size_t count = 0;
        const size_t limit = max_lines < recent.size() ? max_lines : recent.size();
        for (u64 i = end; i-- > first && count < limit;) {
            const Entry& e = entries[i % entries.size()];
            if (count > 0 && recent[count - 1].tick == e.tick && recent[count - 1].kind == e.kind &&
                recent[count - 1].a == e.a && recent[count - 1].b == e.b &&
                recent[count - 1].c == e.c && recent[count - 1].d == e.d &&
                recent[count - 1].e == e.e) {
                ++counts[count - 1];
                continue;
            }
            recent[count] = e;
            counts[count] = 1;
            ++count;
        }
        if (count == 0) {
            return " (ring empty)";
        }
        std::string text;
        for (size_t i = count; i-- > 0;) {
            const Entry& e = recent[i];
            text += fmt::format("\n  t={} {} {:#x} {:#x} {} {} {} x{}", e.tick, e.kind, e.a, e.b,
                                e.c, e.d, e.e, counts[i]);
        }
        return text;
    }

private:
    struct Entry {
        char kind{};
        u64 tick{};
        u64 a{};
        u64 b{};
        u32 c{};
        u32 d{};
        u32 e{};
    };
    std::array<Entry, 1 << 18> entries{};
    std::atomic<u64> next{};
};

} // namespace Vulkan
