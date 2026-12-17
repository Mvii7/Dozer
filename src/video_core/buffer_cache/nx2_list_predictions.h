// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <utility>

#include "common/common_types.h"

namespace VideoCommon {

// The fused buffer owner learns the device addresses of recently read grid triples.
// A ticket names one speculative copy, valid only until the next overlapping write.
// All operations are under the buffer cache lock.
class GridPredictions {
public:
    static constexpr u32 Bytes = 3 * sizeof(u32);

    [[nodiscard]] bool Empty() const {
        return count == 0;
    }

    void Reset() {
        // Staging slots can outlive the split. Never reuse their ticket numbers.
        count = 0;
        next = 0;
    }

    u64 Read(u64 addr) {
        for (u32 i = 0; i < count; ++i) {
            if (entries[i].addr == addr) {
                auto& entry = entries[i];
                const u64 ticket = entry.ticket;
                entry = Entry{addr};
                return ticket;
            }
        }
        if (count < entries.size()) {
            entries[count++] = Entry{addr};
        } else {
            entries[next] = Entry{addr};
            next = (next + 1) % entries.size();
        }
        return 0;
    }

    void Write(u64 addr, u64 size, bool gpu) {
        for (u32 i = 0; i < count; ++i) {
            auto& entry = entries[i];
            const bool overlaps = addr <= entry.addr ? entry.addr - addr < size
                                                     : addr - entry.addr < Bytes;
            if (size && overlaps) {
                entry.ticket = 0;
                entry.pending = gpu && entry.attempts < 4;
            }
        }
    }

    template <typename Record>
    void AfterDispatch(Record record) {
        for (u32 i = 0; i < count; ++i) {
            auto& entry = entries[i];
            if (std::exchange(entry.pending, false)) {
                ++entry.attempts;
                const u64 ticket = ++serial;
                if (record(entry.addr, ticket)) {
                    entry.ticket = ticket;
                }
            }
        }
    }

private:
    struct Entry {
        u64 addr{};
        u64 ticket{};
        u32 attempts{};
        bool pending{};
    };
    std::array<Entry, 16> entries{};
    u32 count{};
    std::size_t next{};
    u64 serial{};
};

} // namespace VideoCommon
