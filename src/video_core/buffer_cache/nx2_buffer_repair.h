// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/container/unordered_map.h"
#include "core/device_memory_manager.h"

namespace VideoCommon {

/// EDEN_NX2_BUFFER_REPAIR=1: the bytes of guest memory each clean page of the buffer cache was last
/// uploaded from. A page whose guest memory differs while the tracker has it as clean missed a
/// write (BufferCache::RepairPage). Pages the GPU writes are not kept. Besides, every buffer page is
/// read back from the host GPU in turn and compared with guest memory (RecordGpuPageCheck).
class Nx2BufferRepair {
public:
    static constexpr u64 PageSize = Core::DEVICE_PAGESIZE;
    static constexpr size_t MaxPages = size_t{1} << 17; ///< 512 MiB
    static constexpr size_t GpuPagesPerFrame = 1024; ///< Read back from the host GPU: 4 MiB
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

    [[nodiscard]] size_t KeptPages() const {
        return entries.size();
    }

    /// GPU reports are written there past guest memory: such pages are not read back.
    void NoteReports(DAddr addr, u64 size) {
        for (DAddr page = Common::AlignDown(addr, PageSize); page < addr + size; page += PageSize) {
            report_pages.insert(page);
        }
    }

    [[nodiscard]] bool HoldsReports(DAddr page) const {
        return report_pages.contains(page);
    }

    /// Whether a page that differs now also did in the last frames. The first time it is only
    /// looked at again: a write's notice may just not have been handed on yet.
    [[nodiscard]] bool ConfirmDifference(DAddr page, u64 frame) {
        const auto [it, added] = differences.try_emplace(page, frame);
        if (!added && it->second == frame) {
            return false;
        }
        const bool confirmed = !added && frame - it->second <= 30;
        if (confirmed) {
            differences.erase(it);
        } else {
            it->second = frame;
            second_looks.push_back(page);
        }
        return confirmed;
    }

    /// Pages that are left as they are would be reported in every round.
    [[nodiscard]] bool FirstReport(DAddr page) {
        return left_pages.insert(page).second;
    }

    /// At most four lines every 60 frames.
    [[nodiscard]] bool TakeLine(u64 frame) {
        if (frame - window_frame >= 60) {
            window_frame = frame;
            lines = 0;
        }
        return lines++ < 4;
    }

    struct Stats {
        u64 checked{};   ///< Pages compared
        u64 missed{};    ///< Of them changed without a notice
        u64 late{};      ///< Of them changed, the notice still queued
        u64 gpu_checked{}; ///< Pages read back from the host GPU
        u64 gpu_first{};   ///< Of them different at the first look
        u64 gpu_lost{};    ///< Twice, though the upload had the right bytes
        u64 gpu_missed{};  ///< Twice, guest memory having changed since the upload
        u64 gpu_other{};   ///< Twice, in a page not kept (GPU data was there before)
        u64 gpu_rounds{};  ///< Times every buffer was gone through
    };
    Stats stats{};
    u32 checks_this_frame{};
    std::vector<DAddr> second_looks;
    /// The buffers left to read back in this round, the last one next.
    std::vector<std::pair<DAddr, DAddr>> round;

private:
    struct Range {
        DAddr begin{};
        DAddr end{};
        u64 frame{~u64{0}};
    };

    std::vector<Entry> entries;
    Common::unordered_map<DAddr, u32> index;
    std::array<Range, 1024> ranges{};
    Common::unordered_map<DAddr, u64> differences;
    std::unordered_set<DAddr> report_pages;
    std::unordered_set<DAddr> left_pages;
    u64 window_frame{};
    u32 lines{};
};

} // namespace VideoCommon
