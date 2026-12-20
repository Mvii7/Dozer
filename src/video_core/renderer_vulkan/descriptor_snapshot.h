// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstring>
#include <vector>

#include "common/common_types.h"

namespace Vulkan {

// A queue generation identifies a non-overwriting run of descriptor entries.
// Generation zero requests an owned copy. The pipeline fixes the entry count.
template <class Entry>
class DescriptorSnapshot {
public:
    bool Matches(const Entry* entries, size_t count, u64 generation) const {
        if (generation != saved_generation || count == 0) {
            return false;
        }
        const Entry* previous = generation ? retained : owned.data();
        return (generation ? retained_count : owned.size()) == count &&
               std::memcmp(previous, entries, count * sizeof(Entry)) == 0;
    }

    void Remember(const Entry* entries, size_t count, u64 generation) {
        saved_generation = generation;
        if (generation) {
            retained = entries;
            retained_count = count;
        } else {
            owned.assign(entries, entries + count);
        }
    }

private:
    std::vector<Entry> owned;
    const Entry* retained{};
    size_t retained_count{};
    u64 saved_generation{};
};

} // namespace Vulkan
