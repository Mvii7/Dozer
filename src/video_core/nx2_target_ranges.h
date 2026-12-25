// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon::Nx2Stages {

/// The device ranges behind recent sets of render targets. A set is found by its GPU ranges and
/// stands while its memory manager's page table does, so a frame that cycles through many targets
/// does not translate their pages again.
class TargetRanges {
public:
    static constexpr size_t MaxTargets = 9; ///< Eight colour targets and depth
    static constexpr size_t NumSets = 256;
    static constexpr u64 PageSize = 0x1000;

    using Key = std::array<std::pair<u64, u64>, MaxTargets>; ///< GPU address and size

    struct Set {
        Key key{};
        size_t memory_id{};
        u64 mapping_epoch{};
        bool valid{};
        std::vector<std::pair<u64, u64>> ranges; ///< Device address and size

        [[nodiscard]] bool Stands(size_t id, u64 epoch) const noexcept {
            return valid && memory_id == id && mapping_epoch == epoch;
        }
    };

    /// `epoch` is read before the call, so a mapping changed meanwhile is walked again next time.
    /// `translate` maps a GPU page to its device page (nullopt: not mapped). The set stays as it
    /// is until the next Get or Clear.
    template <typename Translate>
    const Set& Get(const Key& key, size_t memory_id, u64 epoch, Translate&& translate,
                   bool& walked) {
        Set& set = sets[Slot(key)];
        walked = !set.Stands(memory_id, epoch) || set.key != key;
        if (walked) {
            Walk(key, set.ranges, translate);
            set.key = key;
            set.memory_id = memory_id;
            set.mapping_epoch = epoch;
            set.valid = true;
        }
        return set;
    }

    void Clear() noexcept {
        for (Set& set : sets) {
            set.valid = false;
        }
    }

private:
    [[nodiscard]] static size_t Slot(const Key& key) noexcept {
        u64 hash = 0;
        for (const auto& [address, size] : key) {
            hash = (hash ^ address ^ (size << 40)) * 0x9e3779b97f4a7c15ULL;
            hash ^= hash >> 32;
        }
        return static_cast<size_t>(hash % NumSets);
    }

    /// Page by page, contiguous device pages as one range.
    template <typename Translate>
    static void Walk(const Key& key, std::vector<std::pair<u64, u64>>& ranges,
                     Translate&& translate) {
        ranges.clear();
        for (const auto& [address, size] : key) {
            u64 run_begin = 0;
            u64 run_end = 0;
            for (u64 page = address & ~(PageSize - 1); size != 0 && page < address + size;
                 page += PageSize) {
                const std::optional<u64> device_page = translate(page);
                if (device_page && *device_page == run_end && run_end != run_begin) {
                    run_end += PageSize;
                    continue;
                }
                if (run_end != run_begin) {
                    ranges.emplace_back(run_begin, run_end - run_begin);
                }
                run_begin = device_page ? *device_page : 0;
                run_end = device_page ? *device_page + PageSize : 0;
            }
            if (run_end != run_begin) {
                ranges.emplace_back(run_begin, run_end - run_begin);
            }
        }
    }

    std::array<Set, NumSets> sets{};
};

} // namespace VideoCommon::Nx2Stages
