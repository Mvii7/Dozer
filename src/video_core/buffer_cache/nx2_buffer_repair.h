// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/container/unordered_map.h"
#include "core/device_memory_manager.h"

namespace VideoCommon {

/// EDEN_NX2_BUFFER_REPAIR=1: the bytes of guest memory each clean page of the buffer cache was last
/// uploaded from. A page whose guest memory differs while the tracker has it as clean missed a
/// write (BufferCache::RepairPage). Pages the GPU writes are not kept.
class Nx2BufferRepair {
public:
    static constexpr u64 PageSize = Core::DEVICE_PAGESIZE;
    static constexpr size_t MaxPages = size_t{1} << 17; ///< 512 MiB
    static constexpr u64 Slices = 32; ///< Frames until every kept page was refreshed
    static constexpr u32 MaxChecksPerFrame = 8192; ///< At use: 32 MiB compared

    using Bytes = std::array<u8, PageSize>;
    struct Entry {
        DAddr page{};
        u64 checked_frame{~u64{0}};
        std::unique_ptr<Bytes> bytes;
    };

    /// The bytes to fill for `page`; null when too many pages are kept.
    [[nodiscard]] Bytes* Take(DAddr page) {
        if (Entry* const entry = Find(page)) {
            return entry->bytes.get();
        }
        if (entries.size() >= MaxPages) {
            return nullptr;
        }
        index.emplace(page, static_cast<u32>(entries.size()));
        entries.push_back(Entry{page, ~u64{0}, std::make_unique<Bytes>()});
        return entries.back().bytes.get();
    }

    [[nodiscard]] Entry* Find(DAddr page) {
        const auto it = index.find(page);
        return it == index.end() ? nullptr : &entries[it->second];
    }

    /// The buffer's bytes there no longer come from guest memory alone.
    void Forget(DAddr addr, u64 size) {
        if (entries.empty() || size == 0) {
            return;
        }
        const DAddr end = Common::AlignUp(addr + size, PageSize);
        for (DAddr page = Common::AlignDown(addr, PageSize); page < end; page += PageSize) {
            const auto it = index.find(page);
            if (it == index.end()) {
                continue;
            }
            const u32 slot = it->second;
            index.erase(it);
            if (slot + 1 != entries.size()) {
                entries[slot] = std::move(entries.back());
                index[entries[slot].page] = slot;
            }
            entries.pop_back();
        }
    }

    /// Whether [begin, end) still has to be checked this frame.
    [[nodiscard]] bool WantsCheck(DAddr begin, DAddr end, u64 frame) {
        Range& range = ranges[((begin / PageSize) ^ (end / PageSize << 5)) % ranges.size()];
        if (range.begin == begin && range.end == end && range.frame == frame) {
            return false;
        }
        range = {begin, end, frame};
        return true;
    }

    [[nodiscard]] std::span<Entry> Entries() {
        return entries;
    }

    struct Stats {
        u64 checked{};   ///< Pages compared
        u64 missed{};    ///< Of them changed without a notice
        u64 late{};      ///< Of them changed, the notice still queued
        u64 refreshed{}; ///< Pages marked for upload although they matched
    };
    Stats stats{};
    u32 checks_this_frame{};

private:
    struct Range {
        DAddr begin{};
        DAddr end{};
        u64 frame{~u64{0}};
    };

    std::vector<Entry> entries;
    Common::unordered_map<DAddr, u32> index;
    std::array<Range, 1024> ranges{};
};

} // namespace VideoCommon
