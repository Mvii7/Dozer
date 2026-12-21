// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <utility>

#include "common/common_types.h"

namespace VideoCommon {

// The fused buffer owner learns the device addresses of recently read grid triples.
// A ticket names one speculative copy, valid only until the next overlapping write.
// All operations are under the buffer cache lock except MayOverlap (relaxed atomic read).
class GridPredictions {
public:
    static constexpr u32 Bytes = 3 * sizeof(u32);

    static constexpr u32 Normal = 16;
    static constexpr u32 Wide = 64;

    explicit GridPredictions(bool wide = false) : capacity{wide ? Wide : Normal} {}

    [[nodiscard]] bool Empty() const {
        return count == 0;
    }

    [[nodiscard]] bool MayOverlap(u64 addr, u64 size) const noexcept {
        if (size == 0) {
            return false;
        }
        const u64 mask = pages.load(std::memory_order_relaxed);
        if (mask == 0) {
            return false;
        }
        if (size > 4096 - (addr & 4095)) {
            return true;
        }
        return (mask & PageBit(addr)) != 0;
    }

    void Reset() {
        // Staging slots can outlive the split. Never reuse their ticket numbers.
        count = 0;
        next = 0;
        pending = 0;
        pages.store(0, std::memory_order_relaxed);
    }

    u64 Read(u64 addr) {
        for (u32 i = 0; i < count; ++i) {
            if (entries[i].addr == addr) {
                auto& entry = entries[i];
                const u64 ticket = entry.ticket;
                pending &= ~(u64{1} << i);
                entry = Entry{addr};
                return ticket;
            }
        }
        const u64 bits = PageBit(addr) | PageBit(addr + Bytes - 1);
        pages.store(pages.load(std::memory_order_relaxed) | bits, std::memory_order_relaxed);
        if (count < capacity) {
            entries[count++] = Entry{addr};
        } else {
            pending &= ~(u64{1} << next);
            entries[next] = Entry{addr};
            next = (next + 1) % capacity;
        }
        return 0;
    }

    void Write(u64 addr, u64 size, bool gpu) {
        // A stale page bit after eviction only costs a scan. Check both pages of a
        // straddling triple, and always scan writes that cross a page boundary.
        const u64 mask = pages.load(std::memory_order_relaxed);
        if (!size || (size <= 4096 - (addr & 4095) && !(mask & PageBit(addr)))) {
            return;
        }
        for (u32 i = 0; i < count; ++i) {
            auto& entry = entries[i];
            const bool overlaps = addr <= entry.addr ? entry.addr - addr < size
                                                     : addr - entry.addr < Bytes;
            if (overlaps) {
                entry.ticket = 0;
                const u64 bit = u64{1} << i;
                pending &= ~bit;
                if (gpu && entry.attempts < 4) {
                    pending |= bit;
                }
            }
        }
    }

    template <typename Record>
    void AfterDispatch(Record record) {
        u32 copied = 0;
        for (u64 mask = std::exchange(pending, u64{0}); mask; mask &= mask - 1) {
            auto& entry = entries[std::countr_zero(mask)];
            if (capacity == Normal || copied < 4) {
                ++entry.attempts;
                const u64 ticket = ++serial;
                if (record(entry.addr, ticket)) {
                    entry.ticket = ticket;
                    ++copied;
                }
            }
        }
    }

private:
    struct Entry {
        u64 addr{};
        u64 ticket{};
        u32 attempts{};
    };
    static constexpr u64 PageBit(u64 addr) {
        return u64{1} << ((addr >> 12) & 63);
    }
    std::array<Entry, Wide> entries{};
    u32 capacity;
    u64 pending{};
    std::atomic<u64> pages{};
    u32 count{};
    std::size_t next{};
    u64 serial{};
};

} // namespace VideoCommon
