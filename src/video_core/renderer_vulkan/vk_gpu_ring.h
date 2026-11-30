// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"

namespace Vulkan {

/// The last draws and dispatches the rasterizer recorded, printed when a GPU tick stalls: the
/// work of the stuck submission is among them.
class GpuWorkRing {
public:
    static GpuWorkRing& Get() {
        static GpuWorkRing ring;
        return ring;
    }

    void Push(char kind, u64 tick, u64 a, u64 b, u32 c, u32 d, u32 e) noexcept {
        Entry& entry = entries[next.fetch_add(1, std::memory_order_relaxed) % entries.size()];
        entry = {kind, tick, a, b, c, d, e};
    }

    /// The newest `count` entries, oldest first (racy: a diagnostic).
    std::string Dump(size_t count) const {
        std::string text;
        const u64 end = next.load(std::memory_order_relaxed);
        const u64 first = end > count ? end - count : 0;
        for (u64 i = first; i < end; ++i) {
            const Entry& e = entries[i % entries.size()];
            text += fmt::format("\n  {} tick {} {:#x} {:#x} {} {} {}", e.kind, e.tick, e.a, e.b,
                                e.c, e.d, e.e);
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
    std::array<Entry, 256> entries{};
    std::atomic<u64> next{};
};

} // namespace Vulkan
