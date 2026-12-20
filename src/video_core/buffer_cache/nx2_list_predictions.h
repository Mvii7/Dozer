// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <span>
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

// Keep staging offsets and landing order intact. Each run has one source
// buffer and writes disjoint pieces of the same download allocation.
template <typename Copies, typename Visit>
size_t ForEachReadCopyRun(const Copies& copies, Visit visit) {
    size_t runs = 0;
    for (size_t first = 0; first < copies.size();) {
        size_t end = first + 1;
        while (end < copies.size() && copies[end].buffer_id == copies[first].buffer_id) {
            ++end;
        }
        visit(first, end);
        ++runs;
        first = end;
    }
    return runs;
}

// Exclude already scheduled bytes before charging the demand budget.
// Coverage is visited in address order and clipped to [begin, end).
template <typename Covered, typename Visit>
void VisitReadGaps(DAddr begin, DAddr end, Covered covered, Visit visit) {
    DAddr next = begin;
    covered([&](DAddr lower, DAddr upper) {
        if (next < lower) {
            visit(next, lower);
        }
        next = (std::max)(next, upper);
    });
    if (next < end) {
        visit(next, end);
    }
}

// Rotate the first address examined on the next miss. The demand range always
// goes first and never consumes this speculative budget.
class ReadBatchBudget {
public:
    static constexpr size_t MaxExtras = 255;
    static constexpr u64 MaxBytes = 2ULL << 20;

    bool Full() const {
        return count == MaxExtras || bytes == MaxBytes;
    }

    u64 Take(DAddr start, DAddr end) {
        if (Full() || end <= start) {
            return 0;
        }
        const u64 length = (std::min<u64>)(end - start, MaxBytes - bytes);
        ++count;
        bytes += length;
        next = start + length;
        return length;
    }

    // The visitor supplies sorted, non-overlapping dirty intersections.
    template <typename Scan, typename Add>
    void Collect(DAddr cursor, DAddr primary, DAddr primary_end, Scan scan, Add add) {
        const auto pass = [&](DAddr low, DAddr high) {
            const auto select = [&](DAddr start, DAddr end) {
                start = (std::max)(low, start);
                end = (std::min)(high, end);
                if (Full() || start >= end) {
                    return;
                }
                end = start + (std::min<u64>)(end - start, MaxBytes - bytes);
                if (add(start, end - start)) {
                    Take(start, end);
                }
            };
            scan([&](DAddr start, DAddr end) {
                select(start, (std::min)(end, primary));
                select((std::max)(start, primary_end), end);
            });
        };
        pass(cursor, ~DAddr{0});
        if (cursor && !Full()) {
            pass(0, cursor);
        }
    }

    size_t count{};
    u64 bytes{};
    DAddr next{};
};

// Only predict after CPU demand on two different GPU writes to the same page.
// This table is advisory. Collisions discard predictions, never actual downloads.
// The buffer lock serializes access, including the reader's feedback.
class StageReadPredictions {
public:
    static constexpr u64 PageSize = 4096;
    static constexpr u32 FrameLimit = 4;
    enum class Result { None, Ready, Pending, Miss };

    void Configure(bool associative_, bool adaptive_) {
        associative = associative_;
        adaptive = adaptive_;
    }

    bool AtLimit() const {
        return submits >= limit;
    }

    u32 Limit() const {
        return limit;
    }

    u32 TakeOverwrites() {
        return std::exchange(overwrites, 0u);
    }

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
        if (adaptive && (result == Result::Ready || result == Result::Pending)) {
            ++useful;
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
            if (slot.sent && !slot.landed) {
                ++overwrites;
            }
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
        if (last - first >= Capacity()) {
            for (auto& slot : std::span{slots}.first(Capacity())) {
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

    // A submission already required for a grid or demand read can carry
    // more work without spending the standalone submission budget.
    bool Due(bool piggyback = false) const {
        return queued && (piggyback ? combined < 16 : submits < limit);
    }

    template <typename Visit>
    void Drain(Visit visit) {
        queued = false;
        for (auto& slot : std::span{slots}.first(Capacity())) {
            if (slot.queued) {
                slot.queued = false;
                visit(slot.page);
            }
        }
    }

    // A full batch leaves excess predictions queued until another dispatch.
    template <typename Visit>
    void DrainBounded(Visit visit) {
        queued = false;
        const size_t capacity = Capacity();
        for (size_t i = 0; i < capacity; ++i) {
            auto& slot = slots[cursor];
            cursor = (cursor + 1) % capacity;
            if (slot.queued) {
                slot.queued = false;
                if (!visit(slot.page)) {
                    queued = true;
                    return;
                }
            }
        }
    }

    void Submitted(bool piggyback = false) {
        if (piggyback) {
            ++combined;
        } else {
            ++submits;
        }
    }

    void Sent(DAddr page) {
        auto& slot = Lookup(page);
        if (slot.valid && slot.page == page) {
            slot.sent = true;
            if (adaptive) {
                ++sent_pages;
            }
        }
    }

    void Landed(DAddr addr) {
        auto& slot = Lookup(addr);
        if (slot.sent && slot.page == addr / PageSize * PageSize) {
            slot.landed = true;
        }
    }

    // Adjacent copies can land as one interval. Only give a prediction
    // credit once the entire page has no outstanding GPU modifications.
    template <typename FinishPage>
    void FinishPages(DAddr begin, DAddr end, bool early, FinishPage finish_page) {
        if (begin >= end) {
            return;
        }
        const DAddr last = (end - 1) / PageSize;
        for (DAddr index = begin / PageSize; index <= last; ++index) {
            const DAddr page = index * PageSize;
            if (finish_page(page) && early) {
                Landed(page);
            }
        }
    }

    void Tick() {
        // Learn over multiple frames because readers can arrive after Tick.
        if (adaptive) {
            saturated += submits >= limit;
            if (++window == 16) {
                if (saturated >= 8 && useful && useful * 8 >= sent_pages && limit < 16) {
                    limit += 2;
                } else if (limit > 2 && (!sent_pages || useful * 16 < sent_pages)) {
                    limit -= 2;
                }
                saturated = window = useful = sent_pages = 0;
            }
        }
        combined = submits = 0;
        if (active && ++frame % 60 == 0) {
            active = false;
            for (auto& slot : std::span{slots}.first(Capacity())) {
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

    size_t Capacity() const {
        return associative ? slots.size() : 256;
    }

    Entry& Lookup(DAddr addr) {
        const u64 page = addr / PageSize;
        if (!associative) {
            return slots[page % 256];
        }
        constexpr size_t Ways = 4;
        const size_t base = ((page ^ (page >> 7)) % (slots.size() / Ways)) * Ways;
        Entry* victim = &slots[base];
        for (size_t i = 0; i < Ways; ++i) {
            auto& entry = slots[base + i];
            if (entry.valid && entry.page / PageSize == page) {
                return entry;
            }
            if (!entry.valid || (victim->valid && frame - entry.frame > frame - victim->frame)) {
                victim = &entry;
            }
        }
        return *victim;
    }

    std::array<Entry, 512> slots{};
    bool associative{};
    bool adaptive{};
    size_t cursor{};
    u32 limit{FrameLimit};
    u32 saturated{};
    u32 window{};
    u32 useful{};
    u32 sent_pages{};
    u32 overwrites{};
    u32 frame{};
    u32 submits{};
    u32 combined{};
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
