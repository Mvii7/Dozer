// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <utility>

#include "common/common_types.h"

namespace VideoCommon {

// The caller holds the buffer lock throughout. Only defer predictions, never
// recorded copies. A successful record must have a submitted tick before exit.
template <typename Record, typename Submit>
bool SubmitDispatchReads(bool grid_due, bool shared_only, Record record, Submit submit) {
    if (!shared_only && grid_due) {
        submit();
    }
    const bool recorded = (grid_due || !shared_only) && record();
    if (recorded || (shared_only && grid_due)) {
        submit();
    }
    return recorded;
}

// Only predict after CPU demand on two different GPU writes to the same page.
// This table is advisory. Collisions discard predictions, never actual downloads.
// The buffer lock serializes access, including the reader's feedback.
class StageReadPredictions {
public:
    static constexpr u64 PageSize = 4096;
    static constexpr u32 FrameLimit = 4;
    enum class Result { None, Ready, Pending, Miss };

    Result Read(DAddr page, bool dirty, bool covered) {
        auto& slot = Lookup(page);
        if (!slot.valid || slot.page != page) {
            if (dirty && !covered) {
                slot = Entry{page, frame, true};
                active = true;
            }
            return Result::None;
        }
        if (!slot.written) {
            return Result::None;
        }
        Result result = Result::None;
        if (slot.sent) {
            result = !dirty && slot.landed ? Result::Ready
                     : dirty && covered    ? Result::Pending
                                           : Result::Miss;
        }
        const bool trained = slot.trained || (dirty && !covered);
        slot = Entry{page, frame, true, trained};
        return result;
    }

    void Write(DAddr addr, u64 size, bool gpu) {
        if (!active || !size) {
            return;
        }
        const auto touch = [&](Entry& slot) {
            slot.sent = slot.landed = false;
            if (!gpu) {
                slot.written = slot.queued = false;
            } else if (!slot.written) {
                slot.written = true;
                if (slot.trained) {
                    queued = slot.queued = true;
                }
            }
        };
        const DAddr first = addr / PageSize;
        const DAddr last = (addr + size - 1) / PageSize;
        if (last - first >= slots.size()) {
            for (auto& slot : slots) {
                if (slot.valid && slot.page / PageSize >= first && slot.page / PageSize <= last) {
                    touch(slot);
                }
            }
            return;
        }
        for (DAddr i = first; i <= last; ++i) {
            auto& slot = Lookup(i * PageSize);
            if (slot.valid && slot.page == i * PageSize) {
                touch(slot);
            }
        }
    }

    bool Due() const {
        return queued && submits < FrameLimit;
    }

    template <typename Visit>
    void Drain(Visit visit) {
        queued = false;
        for (auto& slot : slots) {
            if (slot.queued) {
                slot.queued = false;
                visit(slot.page);
            }
        }
    }

    void Submitted() {
        ++submits;
    }

    void Sent(DAddr page) {
        auto& slot = Lookup(page);
        if (slot.valid && slot.page == page) {
            slot.sent = true;
        }
    }

    void Landed(DAddr addr) {
        auto& slot = Lookup(addr);
        if (slot.sent && slot.page == addr / PageSize * PageSize) {
            slot.landed = true;
        }
    }

    void Tick() {
        submits = 0;
        if (active && ++frame % 60 == 0) {
            active = false;
            for (auto& slot : slots) {
                if (frame - slot.frame >= 120) {
                    slot = {};
                }
                active |= slot.valid;
            }
        }
    }

private:
    struct Entry {
        DAddr page{};
        u32 frame{};
        bool valid{};
        bool trained{};
        bool written{};
        bool queued{};
        bool sent{};
        bool landed{};
    };

    Entry& Lookup(DAddr addr) {
        return slots[(addr / PageSize) % slots.size()];
    }

    std::array<Entry, 256> slots{};
    u32 frame{};
    u32 submits{};
    bool active{};
    bool queued{};
};

// The fused buffer owner learns the device addresses of recently read grid triples.
// A ticket names one speculative copy, valid only until the next overlapping write.
// All operations are under the buffer cache lock.
class GridPredictions {
public:
    static constexpr u32 Bytes = 3 * sizeof(u32);

    static constexpr u32 Normal = 16;
    static constexpr u32 Wide = 64;

    explicit GridPredictions(bool wide = false) : capacity{wide ? Wide : Normal} {}

    [[nodiscard]] bool Empty() const {
        return count == 0;
    }

    void Reset() {
        // Staging slots can outlive the split. Never reuse their ticket numbers.
        count = 0;
        next = 0;
        pending = 0;
        pages = 0;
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
        pages |= PageBit(addr) | PageBit(addr + Bytes - 1);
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
        if (!size || (size <= 4096 - (addr & 4095) && !(pages & PageBit(addr)))) {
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
    u64 pages{};
    u32 count{};
    std::size_t next{};
    u64 serial{};
};

} // namespace VideoCommon
