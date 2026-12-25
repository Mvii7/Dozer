// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <deque>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"

namespace Tegra::ListRead {

constexpr size_t SnapshotBytes = 256;
constexpr size_t PageBytes = 4096;

enum class Path { Drain, Snapshot, Owner };

/// A GPU snapshot uses one device address and a fixed-size verification buffer.
/// The direct cache owner can instead walk the guest mapping page by page.
[[nodiscard]] constexpr Path Select(u64 address, size_t bytes, bool first, bool extended) {
    if (!bytes || bytes % sizeof(u32) != 0 || address + bytes < address) {
        return Path::Drain;
    }
    const bool single_page = bytes <= PageBytes - (address % PageBytes);
    if (single_page && bytes <= SnapshotBytes) {
        return Path::Snapshot;
    }
    if (single_page && first && bytes <= 1024) {
        return Path::Owner;
    }
    // Bound the per-channel allocation. Large first touches are less frequent than replays.
    const size_t limit = first ? 256 * 1024 : 32 * 1024;
    return extended && bytes <= limit ? Path::Owner : Path::Drain;
}

/// Consecutive GPU pages can map to unrelated device addresses.
template <typename Predicate>
[[nodiscard]] constexpr bool AnyPage(u64 address, size_t bytes, Predicate check) {
    while (bytes) {
        const size_t room = PageBytes - (address % PageBytes);
        const size_t part = (std::min)(room, bytes);
        if (check(address, part)) {
            return true;
        }
        address += part;
        bytes -= part;
    }
    return false;
}

/// Front only. A second channel can visit the same page while the first is suspended.
/// Do not treat it as seen until AB has executed the preceding launch.
class FirstReadPages {
public:
    void Retire(u64 consumed) {
        while (!pending.empty() && pending.front().position <= consumed) {
            const auto [page, position] = pending.front();
            pending.pop_front();
            const auto it = latest.find(page);
            if (it->second == position) {
                seen[page >> 6] |= u64{1} << (page & 63);
                latest.erase(it);
            }
        }
    }

    [[nodiscard]] bool NeedsCapture(u64 page, u64 launch) {
        // Limit the bitmap to 64 GiB of device memory. Order untracked pages conservatively.
        if (page >= (1ULL << 24)) {
            return true;
        }
        const size_t index = static_cast<size_t>(page >> 6);
        if (index >= seen.size()) {
            seen.resize(index + 1);
        }
        if (seen[index] & (u64{1} << (page & 63))) {
            return false;
        }
        auto [it, inserted] = latest.try_emplace(page, launch);
        if (inserted || it->second != launch) {
            it->second = launch;
            pending.push_back({page, launch});
        }
        return true;
    }

    void Reset() {
        pending.clear();
        latest.clear();
        seen.clear();
    }

private:
    struct Visit {
        u64 page;
        u64 position;
    };
    std::deque<Visit> pending;
    std::unordered_map<u64, u64> latest;
    std::vector<u64> seen;
};

} // namespace Tegra::ListRead
