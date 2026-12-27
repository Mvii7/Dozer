// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <map>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/nx2_switch.h"
#include "common/range_sets.h"
#include "video_core/buffer_cache/nx2_page_ranges.h"

namespace VideoCommon {

/// EDEN_NX2_SYNC_SETS (BufferCache::SynchronizeBuffer): ranges left synchronized, kept in 4 KiB
/// pages, four to a set of one cache line, the set picked by the 64 KiB block of the start.
/// ForEachUploadRange clears the CPU and untracked bits of every page the range touches (its
/// masks are whole pages), so after a synchronization the range's pages are clean, not only its
/// bytes: neighbours on the same page (storage buffers of one object after another, index ranges
/// of meshes packed back to back) then find the same entry. A set holds four ranges, so ranges
/// whose blocks share a set no longer evict each other at once.
class SyncMemoSets {
public:
    static constexpr u32 PAGE_BITS = 12;
    static constexpr size_t NUM_SETS = 2048;
    static constexpr size_t NUM_WAYS = 4;

    struct Way {
        u32 begin_page;
        u32 end_page;
        u64 epoch; ///< 0: empty (the tracker's epoch starts at 1)
    };
    struct alignas(64) Set {
        std::array<Way, NUM_WAYS> ways;
    };

    /// Pages [first, end) of [addr, addr + size); false when they do not fit 32 bits.
    static bool Pages(u64 addr, u64 size, u32& first, u32& end) noexcept {
        const u64 last_page = (addr + size + (u64{1} << PAGE_BITS) - 1) >> PAGE_BITS;
        if (size == 0 || last_page > 0xFFFF'FFFFULL) {
            return false;
        }
        first = static_cast<u32>(addr >> PAGE_BITS);
        end = static_cast<u32>(last_page);
        return true;
    }

    Set& SetOf(u64 addr) {
        if (!sets) {
            sets = std::make_unique<Set[]>(NUM_SETS);
        }
        return sets[((addr >> 16) ^ (addr >> 26)) & (NUM_SETS - 1)];
    }

    /// A way of `set` covering pages [first, end) for which holds(begin, size, epoch) (the range
    /// still clean since: MemoryTracker::UnsetSince over the query), else null.
    template <typename Holds>
    static const Way* Find(const Set& set, u32 first, u32 end, Holds&& holds) {
        for (const Way& way : set.ways) {
            if (way.epoch != 0 && way.begin_page <= first && end <= way.end_page &&
                holds(way.epoch)) {
                return &way;
            }
        }
        return nullptr;
    }

    /// Why Find found nothing (profiling): 0 the set is empty, 1 a way covers the pages (but no
    /// longer holds), 2 one overlaps or touches them, 3 none does.
    static int MissKind(const Set& set, u32 first, u32 end) {
        bool any = false;
        bool touching = false;
        for (const Way& way : set.ways) {
            if (way.epoch == 0) {
                continue;
            }
            if (way.begin_page <= first && end <= way.end_page) {
                return 1;
            }
            any = true;
            touching |= way.begin_page <= end && first <= way.end_page;
        }
        return !any ? 0 : touching ? 2 : 3;
    }

    /// Pages [first, end) are clean as of `epoch`. A way overlapping or touching them that still
    /// holds (holds(begin_byte, size_bytes, way_epoch)) takes their union; one that no longer
    /// holds is replaced by them; else an empty way, else the oldest.
    template <typename Holds>
    static void Store(Set& set, u32 first, u32 end, u64 epoch, Holds&& holds) {
        Way* target = nullptr;
        for (Way& way : set.ways) {
            if (way.epoch != 0 && way.begin_page <= end && first <= way.end_page) {
                if (holds(u64{way.begin_page} << PAGE_BITS,
                          u64{way.end_page - way.begin_page} << PAGE_BITS, way.epoch)) {
                    way.begin_page = (std::min)(way.begin_page, first);
                    way.end_page = (std::max)(way.end_page, end);
                    way.epoch = epoch;
                    return;
                }
                target = &way;
                break;
            }
        }
        if (target == nullptr) {
            target = &set.ways[0];
            for (Way& way : set.ways) {
                if (way.epoch < target->epoch) {
                    target = &way;
                }
            }
        }
        *target = Way{.begin_page = first, .end_page = end, .epoch = epoch};
    }

private:
    std::unique_ptr<Set[]> sets;
};

/// EDEN_NX2_SSBO_FAST (BufferCache::StorageBufferBindingAt): MemoryManager::GetMemoryLayoutSize
/// takes a lock and walks kind_map, a range map whose neighbours of one kind are joined, to
/// answer the end of the run holding the address minus the address. An answer s at q is then the
/// run [q, q + s): any address a in it gets q + s - a, while the manager (owner) and its mapping
/// epoch (bumped after every kind_map change) are the same. Unmapped answers (0) are not kept.
/// A slot per 64 KiB of the address: a frame's buffers lie in more runs than a short list holds.
class LayoutRunMemo {
public:
    static constexpr size_t NUM_RUNS = 256;

    /// The size for `addr` from a remembered run.
    bool Find(size_t owner, u64 epoch, u64 addr, u64& size) const noexcept {
        const Run& run = runs[SlotOf(addr)];
        if (run.begin <= addr && addr < run.end && run.owner == owner && run.epoch == epoch) {
            size = run.end - addr;
            return true;
        }
        return false;
    }

    /// GetMemoryLayoutSize(addr) returned `size`, with `epoch` read before it.
    void Store(size_t owner, u64 epoch, u64 addr, u64 size) noexcept {
        if (size == 0 || size > ~u64{0} - addr) {
            return;
        }
        runs[SlotOf(addr)] = Run{
            .owner = owner,
            .epoch = epoch,
            .begin = addr,
            .end = addr + size,
        };
    }

private:
    struct Run {
        size_t owner;
        u64 epoch;
        u64 begin;
        u64 end; ///< Equal to begin: empty
    };

    static size_t SlotOf(u64 addr) noexcept {
        return ((addr >> 16) ^ (addr >> 24)) % NUM_RUNS;
    }

    std::array<Run, NUM_RUNS> runs{};
};

/// MemoryManager::MaxContinuousRange walks the page table page by page: up to ~1 GiB for a sized
/// native or table storage binding, again for each new start in it. The Duskbloods binds about
/// 300,000 storage buffers a second from object pools; with an answer kept for only 8 starts the
/// walks took ~300 ms a second of the memory stage. Kept here: disjoint runs [begin, end)
/// contiguous in device space, `gap` when a discontinuity or an unmapped page is known to follow,
/// while the manager (owner) and its mapping epoch are the same. A start inside a run needs no
/// walk; a new start walks only up to the next known run, and joins it when the two continue.
class ContinuousRunIndex {
public:
    static constexpr size_t MAX_RUNS = 4096;

    /// MaxContinuousRange(addr, size): `walk(a, s)` is MaxContinuousRange itself and
    /// `translate(a)` the device address of a mapped `a`.
    template <typename Walk, typename Translate>
    u64 Query(size_t owner, u64 epoch, u64 addr, u64 size, Walk&& walk, Translate&& translate) {
        if (size == 0 || size > ~u64{0} - addr) {
            return walk(addr, size);
        }
        if (owner != current_owner || epoch != current_epoch || runs.size() > MAX_RUNS) {
            runs.clear();
            current_owner = owner;
            current_epoch = epoch;
        }
        auto next = runs.upper_bound(addr);
        if (next != runs.begin()) {
            const auto run = std::prev(next);
            if (addr < run->second.end) {
                const u64 available = run->second.end - addr;
                if (size <= available) {
                    return size;
                }
                if (run->second.gap) {
                    return available;
                }
                // Known contiguous but not far enough: walk the run again, further
                return Extend(run, addr, addr + size, walk);
            }
        }
        // A new start: walk up to the next known run, and join it if they continue
        const bool reaches_next = next != runs.end() && next->first < addr + size;
        const u64 limit = reaches_next ? next->first - addr : size;
        const u64 walked = walk(addr, limit);
        if (walked == limit && reaches_next) {
            const auto here = translate(addr);
            const auto there = translate(next->first);
            if (here && there && *here + limit == *there) {
                const Run joined = next->second;
                runs.erase(next);
                const auto run = runs.emplace(addr, joined).first;
                const u64 available = joined.end - addr;
                if (size <= available) {
                    return size;
                }
                if (joined.gap) {
                    return available;
                }
                return Extend(run, addr, addr + size, walk);
            }
        }
        if (walked != 0) {
            runs.emplace(addr, Run{
                                   .end = addr + walked,
                                   .gap = walked < limit || reaches_next,
                               });
        }
        return walked;
    }

private:
    struct Run {
        u64 end;
        bool gap;
    };
    using Runs = std::map<u64, Run>;

    /// Walks `run` from its start to `want_end` and answers for `addr` inside it; runs it now
    /// covers become part of it.
    template <typename Walk>
    u64 Extend(typename Runs::iterator run, u64 addr, u64 want_end, Walk&& walk) {
        const u64 begin = run->first;
        const u64 walked = walk(begin, want_end - begin);
        run->second.end = begin + walked;
        run->second.gap = walked < want_end - begin;
        for (auto it = std::next(run); it != runs.end() && it->first < run->second.end;) {
            if (it->second.end > run->second.end) {
                run->second.end = it->second.end;
                run->second.gap = it->second.gap;
            }
            it = runs.erase(it);
        }
        return (std::min)(run->second.end, want_end) - addr;
    }

    Runs runs;
    size_t current_owner{~size_t{0}};
    u64 current_epoch{~u64{0}};
};

/// EDEN_NX2_PAGE_RANGES (on unless =0): a PageRangeSet in place of a Common::RangeSet. The
/// GPU-written set holds about 20000 ranges in Donkey Kong Bananza, and each draw's written
/// storage bindings and inline writes add and subtract some, a tree walk each.
class PageOrTreeRangeSet {
public:
    [[nodiscard]] static bool UsePages() {
        static Common::Nx2Switch::Cache<bool> cache;
        return Common::Nx2Switch::DefaultOnCached(cache, "EDEN_NX2_PAGE_RANGES");
    }

    void Add(u64 addr, size_t size) {
        pages_used ? pages.Add(addr, size) : tree.Add(addr, size);
    }
    void Subtract(u64 addr, size_t size) {
        pages_used ? pages.Subtract(addr, size) : tree.Subtract(addr, size);
    }
    [[nodiscard]] bool Intersects(u64 addr, size_t size) const {
        return pages_used ? pages.Intersects(addr, size) : tree.Intersects(addr, size);
    }
    template <typename Func>
    void ForEachInRange(u64 addr, size_t size, Func&& func) const {
        if (pages_used) {
            pages.ForEachInRange(addr, size, std::forward<Func>(func));
        } else {
            tree.ForEachInRange(addr, size, std::forward<Func>(func));
        }
    }
    template <typename Func>
    void ForEach(Func&& func) const {
        if (pages_used) {
            pages.ForEach(std::forward<Func>(func));
        } else {
            tree.ForEach(std::forward<Func>(func));
        }
    }
    void Clear() {
        pages_used ? pages.Clear() : tree.Clear();
    }
    [[nodiscard]] bool Empty() const {
        return pages_used ? pages.Empty() : tree.Empty();
    }

private:
    bool pages_used = UsePages();
    PageRangeSet pages;
    Common::RangeSet<u64> tree;
};

/// EDEN_NX2_GPU_WRITTEN_FILTER: a Common::RangeSet (boost::icl, a tree under a pool allocator
/// with a global lock) with a summary of where its ranges may lie, so that queries far from all
/// of them answer without the tree: the hull of every range added since the last Clear or
/// Rebuild and, with PageBits, a bit per 4 KiB page of the 64 GiB device space any added range
/// touched (2 MiB, allocated at the first Add; a bit per 4 MiB region marks the regions with
/// any). The summary only grows on Add; Subtract clears the bits of the pages it covers whole
/// (no range can keep bytes there) and Rebuild makes it exact again. A query whose range lies
/// outside the summary meets no range: Intersects is false, ForEachInRange calls nothing and
/// Subtract changes nothing, as the tree would. Mode 0 (the default) passes everything through;
/// mode 2 also asks the tree when the summary answered and counts any disagreement.
template <bool PageBits>
class SummarizedRangeSet {
public:
    static constexpr u32 PAGE_BITS = 12;
    static constexpr u32 REGION_BITS = 22;
    static constexpr u32 SPACE_BITS = 36;
    static constexpr size_t PAGE_WORDS = size_t{1} << (SPACE_BITS - PAGE_BITS - 6);
    static constexpr size_t REGION_WORDS = size_t{1} << (SPACE_BITS - REGION_BITS - 6);
    static constexpr size_t WORDS_PER_REGION = size_t{1} << (REGION_BITS - PAGE_BITS - 6);

    struct Stats {
        u64 queries;         ///< Intersects calls
        u64 query_misses;    ///< Of them answered false by the summary
        u64 false_positives; ///< Of the others the tree answered false
        u64 adds;
        u64 subtracts;
        u64 subtract_misses; ///< Subtract calls the summary left without the tree
        u64 mismatches;      ///< Mode 2: the summary said none, the tree found one
    };

    SummarizedRangeSet() = default;
    SummarizedRangeSet(SummarizedRangeSet&& other) noexcept
        : set{std::move(other.set)}, mode{other.mode}, low{other.low}, high{other.high},
          stats{other.stats}, added{other.added}, next_added{other.next_added} {
        static_assert(!PageBits, "moving the page summary is not supported");
        other.low = ~u64{0};
        other.high = 0;
        other.added.fill({});
    }
    SummarizedRangeSet& operator=(SummarizedRangeSet&&) = delete;

    void SetMode(int mode_) {
        mode = mode_;
        if constexpr (PageBits) {
            atomic_state.mode.store(mode_, std::memory_order_release);
        }
        Rebuild();
    }

    void Add(u64 addr, size_t size) {
        // EDEN_NX2_ADD_MEMO (on unless =0): a range inside one added earlier, with no Subtract
        // or Clear reaching it since, is in the set already (each written storage binding adds
        // the same window every draw).
        static Common::Nx2Switch::Cache<bool> add_memo_cache;
        const bool add_memo =
            Common::Nx2Switch::DefaultOnCached(add_memo_cache, "EDEN_NX2_ADD_MEMO");
        if (add_memo && size != 0) {
            const u64 end = addr + size;
            for (const Added& range : added) {
                if (range.begin <= addr && end <= range.end && addr < end) {
                    return;
                }
            }
            if (addr < end) {
                added[next_added++ % added.size()] = Added{addr, end};
            }
        }
        if (mode != 0 && size != 0) {
            ++stats.adds;
            low = (std::min)(low, addr);
            high = (std::max)(high, addr + size);
            if constexpr (PageBits) {
                MarkPages(addr, size);
            }
        }
        set.Add(addr, size);
    }

    void Subtract(u64 addr, size_t size) {
        ForgetAdded(addr, size);
        if (mode != 0) {
            ++stats.subtracts;
            if (Missed(addr, size)) {
                ++stats.subtract_misses;
                return;
            }
            if constexpr (PageBits) {
                ClearWholePages(addr, size);
            }
        }
        set.Subtract(addr, size);
    }

    [[nodiscard]] bool Intersects(u64 addr, size_t size) {
        if (mode == 0) {
            return set.Intersects(addr, size);
        }
        ++stats.queries;
        if (Missed(addr, size)) {
            ++stats.query_misses;
            return false;
        }
        const bool result = set.Intersects(addr, size);
        stats.false_positives += result ? 0 : 1;
        return result;
    }

    template <typename Func>
    void ForEachInRange(u64 addr, size_t size, Func&& func) const {
        if (mode != 0 && Missed(addr, size)) {
            return;
        }
        set.ForEachInRange(addr, size, std::forward<Func>(func));
    }

    template <typename Func>
    void ForEach(Func&& func) const {
        set.ForEach(std::forward<Func>(func));
    }

    void Clear() {
        set.Clear();
        added.fill({});
        Reset();
    }

    [[nodiscard]] bool Empty() const {
        return set.Empty();
    }

    /// Makes the summary exact again (the ranges as they are now).
    void Rebuild() {
        if constexpr (PageBits) {
            atomic_state.rebuild_seq.fetch_add(1, std::memory_order_seq_cst);
        }
        Reset();
        if (mode != 0) {
            set.ForEach([this](u64 begin, u64 end) {
                low = (std::min)(low, begin);
                high = (std::max)(high, end);
                if constexpr (PageBits) {
                    MarkPages(begin, end - begin);
                }
            });
            rebuild_false_positives = stats.false_positives;
        }
        if constexpr (PageBits) {
            atomic_state.rebuild_seq.fetch_add(1, std::memory_order_release);
        }
    }

    /// Lock-free check (safe without BufferCache::mutex): returns true only when every 4 KiB page
    /// in [addr, addr + size) is definitely absent from the summary and no Rebuild is in flight.
    [[nodiscard]] bool IsDefinitelyCleanLockFree(u64 addr, size_t size) const noexcept {
        if constexpr (!PageBits) {
            return false;
        } else {
            if (size == 0 || atomic_state.mode.load(std::memory_order_acquire) == 0) {
                return false;
            }
            const u64 end = addr + size;
            if (end <= addr || end > (u64{1} << SPACE_BITS)) {
                return false;
            }
            const u64 seq = atomic_state.rebuild_seq.load(std::memory_order_acquire);
            if ((seq & 1) != 0) {
                return false;
            }
            const std::atomic<u64>* const p =
                atomic_state.pages_ptr.load(std::memory_order_acquire);
            if (p == nullptr) {
                return atomic_state.rebuild_seq.load(std::memory_order_acquire) == seq;
            }
            const u64 last = (end - 1) >> PAGE_BITS;
            for (u64 page = addr >> PAGE_BITS; page <= last;) {
                const u64 word_end = (std::min)(last + 1, (page | 63) + 1);
                if ((p[page >> 6].load(std::memory_order_seq_cst) &
                     WordMask(page, word_end - page)) != 0) {
                    return false;
                }
                page = word_end;
            }
            return atomic_state.rebuild_seq.load(std::memory_order_acquire) == seq;
        }
    }

    /// Whether Rebuild is worth it: many queries the summary let through found nothing.
    [[nodiscard]] bool WantsRebuild() const noexcept {
        return mode != 0 && stats.false_positives - rebuild_false_positives >= 4096;
    }

    [[nodiscard]] size_t Count() const {
        size_t count = 0;
        set.ForEach([&count](u64, u64) { ++count; });
        return count;
    }

    [[nodiscard]] const Stats& GetStats() const noexcept {
        return stats;
    }

    [[nodiscard]] int Mode() const noexcept {
        return mode;
    }

    /// Whether a range may intersect [addr, addr + size) by the summary (false: none does).
    [[nodiscard]] bool MayIntersect(u64 addr, size_t size) const noexcept {
        if (size == 0) {
            return true; // Left to the tree
        }
        const u64 end = addr + size;
        if (end <= low || addr >= high) {
            return false;
        }
        if constexpr (PageBits) {
            if (end > (u64{1} << SPACE_BITS) || end < addr || !pages) {
                return true;
            }
            constexpr u32 REGION_SHIFT = REGION_BITS - PAGE_BITS;
            const u64 first = addr >> PAGE_BITS;
            const u64 last = (end - 1) >> PAGE_BITS;
            for (u64 region = first >> REGION_SHIFT; region <= last >> REGION_SHIFT; ++region) {
                if (((regions[region >> 6] >> (region & 63)) & 1) == 0) {
                    continue;
                }
                const u64 begin_page = (std::max)(first, region << REGION_SHIFT);
                const u64 end_page = (std::min)(last + 1, (region + 1) << REGION_SHIFT);
                if (AnyPage(begin_page, end_page)) {
                    return true;
                }
            }
            return false;
        }
        return true;
    }

private:
    struct Added {
        u64 begin;
        u64 end; ///< Equal to begin: empty
    };

    void ForgetAdded(u64 addr, size_t size) noexcept {
        const u64 end = addr + size < addr ? ~u64{0} : addr + size;
        for (Added& range : added) {
            if (range.begin < end && addr < range.end) {
                range = {};
            }
        }
    }

    static u64 WordMask(u64 page, u64 count) noexcept {
        return (count == 64 ? ~u64{0} : ((u64{1} << count) - 1)) << (page & 63);
    }

    void Reset() {
        low = ~u64{0};
        high = 0;
        if constexpr (PageBits) {
            if (!pages) {
                return;
            }
            for (size_t word = 0; word < REGION_WORDS; ++word) {
                for (u64 bits = regions[word]; bits != 0; bits &= bits - 1) {
                    const size_t region = word * 64 + static_cast<size_t>(std::countr_zero(bits));
                    std::atomic<u64>* const base = pages.get() + region * WORDS_PER_REGION;
                    for (size_t i = 0; i < WORDS_PER_REGION; ++i) {
                        base[i].store(0, std::memory_order_release);
                    }
                }
                regions[word] = 0;
            }
        }
    }

    /// The summary answers for the tree (mode 2: only where the tree agrees).
    bool Missed(u64 addr, size_t size) const {
        if (MayIntersect(addr, size)) {
            return false;
        }
        if (mode == 2 && set.Intersects(addr, size)) {
            ++stats.mismatches;
            return false;
        }
        return true;
    }

    void MarkPages(u64 addr, size_t size) {
        // The part in the space: queries reaching past it are never answered by the bits.
        const u64 end = (std::min)(addr + size < addr ? ~u64{0} : addr + size, u64{1} << SPACE_BITS);
        if (addr >= end) {
            return;
        }
        if (!pages) {
            pages = std::make_unique<std::atomic<u64>[]>(PAGE_WORDS);
            atomic_state.pages_ptr.store(pages.get(), std::memory_order_release);
        }
        const u64 last = (end - 1) >> PAGE_BITS;
        for (u64 page = addr >> PAGE_BITS; page <= last;) {
            const u64 word_end = (std::min)(last + 1, (page | 63) + 1);
            const u64 mask = WordMask(page, word_end - page);
            const u64 cur = pages[page >> 6].load(std::memory_order_relaxed);
            if ((cur & mask) != mask) {
                pages[page >> 6].store(cur | mask, std::memory_order_seq_cst);
            }
            const u64 region = page >> (REGION_BITS - PAGE_BITS);
            regions[region >> 6] |= u64{1} << (region & 63);
            page = word_end;
        }
    }

    /// Clears the bits of the pages [addr, addr + size) covers whole.
    void ClearWholePages(u64 addr, size_t size) {
        const u64 end = (std::min)(addr + size < addr ? ~u64{0} : addr + size, u64{1} << SPACE_BITS);
        if (!pages || addr >= end) {
            return;
        }
        const u64 end_page = end >> PAGE_BITS;
        for (u64 page = (addr + (u64{1} << PAGE_BITS) - 1) >> PAGE_BITS; page < end_page;) {
            const u64 word_end = (std::min)(end_page, (page | 63) + 1);
            const u64 mask = WordMask(page, word_end - page);
            const u64 cur = pages[page >> 6].load(std::memory_order_relaxed);
            if ((cur & mask) != 0) {
                pages[page >> 6].store(cur & ~mask, std::memory_order_release);
            }
            page = word_end;
        }
    }

    bool AnyPage(u64 begin, u64 end) const noexcept {
        for (u64 page = begin; page < end;) {
            const u64 word_end = (std::min)(end, (page | 63) + 1);
            if ((pages[page >> 6].load(std::memory_order_relaxed) &
                 WordMask(page, word_end - page)) != 0) {
                return true;
            }
            page = word_end;
        }
        return false;
    }

    struct NoPages {};
    struct AtomicSummaryState {
        std::atomic<const std::atomic<u64>*> pages_ptr{nullptr};
        std::atomic<u64> rebuild_seq{0};
        std::atomic<int> mode{0};
    };

    std::conditional_t<PageBits, PageOrTreeRangeSet, Common::RangeSet<u64>> set;
    int mode = 0;
    u64 low = ~u64{0};
    u64 high = 0;
    mutable Stats stats{};
    u64 rebuild_false_positives = 0;
    std::array<Added, 4> added{}; ///< EDEN_NX2_ADD_MEMO: ranges the set holds whole
    u32 next_added = 0;
    [[no_unique_address]] std::conditional_t<PageBits, std::unique_ptr<std::atomic<u64>[]>, NoPages>
        pages{};
    [[no_unique_address]] std::conditional_t<PageBits, std::array<u64, REGION_WORDS>, NoPages>
        regions{};
    [[no_unique_address]] std::conditional_t<PageBits, AtomicSummaryState, NoPages> atomic_state{};
};

/// Compact 2-level atomic page bitmap (4 KiB pages over 36-bit device address space = 64 GiB)
/// updated under BufferCache::mutex and queried lock-free from GetFlushArea.
class AtomicPageBitmap {
public:
    static constexpr u32 PAGE_BITS = 12;
    static constexpr u32 SPACE_BITS = 36;
    static constexpr u32 L2_WORDS = 512; // 512 * 64 = 32768 pages = 128 MiB per block
    static constexpr u32 L2_SHIFT = 15;
    static constexpr size_t L1_COUNT = size_t{1} << (SPACE_BITS - PAGE_BITS - L2_SHIFT); // 512

    void SetPages(u64 addr, size_t size) {
        const u64 end = (std::min)(addr + size < addr ? ~u64{0} : addr + size, u64{1} << SPACE_BITS);
        if (size == 0 || addr >= end) {
            return;
        }
        const u64 last = (end - 1) >> PAGE_BITS;
        for (u64 page = addr >> PAGE_BITS; page <= last;) {
            const size_t l1_idx = static_cast<size_t>(page >> L2_SHIFT);
            Block* block = l1[l1_idx].load(std::memory_order_relaxed);
            if (block == nullptr) {
                auto owned = std::make_unique<Block>();
                block = owned.get();
                blocks.push_back(std::move(owned));
                l1[l1_idx].store(block, std::memory_order_release);
            }
            const u64 word_idx = (page >> 6) & (L2_WORDS - 1);
            const u64 word_end = (std::min)(last + 1, (page | 63) + 1);
            const u64 count = word_end - page;
            const u64 mask = (count == 64 ? ~u64{0} : ((u64{1} << count) - 1)) << (page & 63);
            const u64 cur = block->words[word_idx].load(std::memory_order_relaxed);
            if ((cur & mask) != mask) {
                block->words[word_idx].store(cur | mask, std::memory_order_release);
            }
            page = word_end;
        }
    }

    void ClearPages(u64 addr, size_t size) {
        const u64 end = (std::min)(addr + size < addr ? ~u64{0} : addr + size, u64{1} << SPACE_BITS);
        if (size == 0 || addr >= end) {
            return;
        }
        const u64 last = (end - 1) >> PAGE_BITS;
        for (u64 page = addr >> PAGE_BITS; page <= last;) {
            const size_t l1_idx = static_cast<size_t>(page >> L2_SHIFT);
            Block* const block = l1[l1_idx].load(std::memory_order_relaxed);
            const u64 word_end = (std::min)(last + 1, (page | 63) + 1);
            if (block != nullptr) {
                const u64 word_idx = (page >> 6) & (L2_WORDS - 1);
                const u64 count = word_end - page;
                const u64 mask = (count == 64 ? ~u64{0} : ((u64{1} << count) - 1)) << (page & 63);
                const u64 cur = block->words[word_idx].load(std::memory_order_relaxed);
                if ((cur & mask) != 0) {
                    block->words[word_idx].store(cur & ~mask, std::memory_order_release);
                }
            }
            page = word_end;
        }
    }

    [[nodiscard]] bool ContainsAllLockFree(u64 page_start, u64 page_end) const noexcept {
        if (page_end <= page_start || page_end > (u64{1} << SPACE_BITS)) {
            return false;
        }
        const u64 last = (page_end - 1) >> PAGE_BITS;
        for (u64 page = page_start >> PAGE_BITS; page <= last;) {
            const size_t l1_idx = static_cast<size_t>(page >> L2_SHIFT);
            const Block* const block = l1[l1_idx].load(std::memory_order_acquire);
            if (block == nullptr) {
                return false;
            }
            const u64 word_idx = (page >> 6) & (L2_WORDS - 1);
            const u64 word_end = (std::min)(last + 1, (page | 63) + 1);
            const u64 count = word_end - page;
            const u64 mask = (count == 64 ? ~u64{0} : ((u64{1} << count) - 1)) << (page & 63);
            if ((block->words[word_idx].load(std::memory_order_acquire) & mask) != mask) {
                return false;
            }
            page = word_end;
        }
        return true;
    }

    /// Marks set pages as used; any thread.
    void TouchLockFree(u64 page_start, u64 page_end) noexcept {
        page_end = (std::min)(page_end, u64{1} << SPACE_BITS);
        for (u64 page = page_start >> PAGE_BITS; (page << PAGE_BITS) < page_end; ++page) {
            Block* const block = l1[page >> L2_SHIFT].load(std::memory_order_acquire);
            if (block == nullptr) {
                continue;
            }
            auto& word = block->touched[(page >> 6) & (L2_WORDS - 1)];
            const u64 mask = u64{1} << (page & 63);
            if ((word.load(std::memory_order_relaxed) & mask) == 0) {
                word.fetch_or(mask, std::memory_order_relaxed);
            }
        }
    }

    /// Whether the page was used since the last call for it.
    bool TakeTouched(u64 addr) noexcept {
        const u64 page = addr >> PAGE_BITS;
        if (page >= u64{1} << (SPACE_BITS - PAGE_BITS)) {
            return false;
        }
        Block* const block = l1[page >> L2_SHIFT].load(std::memory_order_acquire);
        if (block == nullptr) {
            return false;
        }
        auto& word = block->touched[(page >> 6) & (L2_WORDS - 1)];
        const u64 mask = u64{1} << (page & 63);
        return (word.load(std::memory_order_relaxed) & mask) != 0 &&
               (word.fetch_and(~mask, std::memory_order_relaxed) & mask) != 0;
    }

private:
    struct Block {
        std::array<std::atomic<u64>, L2_WORDS> words{};
        std::array<std::atomic<u64>, L2_WORDS> touched{};
    };
    std::array<std::atomic<Block*>, L1_COUNT> l1{};
    std::vector<std::unique_ptr<Block>> blocks;
};

/// EDEN_NX2_DESC_HULL (Vulkan::GraphicsPipeline::CheckDescriptorWords): a run of consecutive
/// descriptor words read from one constant buffer slot of one stage, with the hull of their
/// offsets. A run whose slot was not bound elsewhere and whose hull no written range overlaps has
/// no word the check would read: each of them would be skipped as not rewritten.
struct DescriptorWordRun {
    u32 first;
    u32 count;
    u32 begin_offset;
    u32 end_offset; ///< Past the last word's 4 bytes
    u8 stage;
    u8 slot;
};

/// The runs of `words` (each with stage, slot and offset members), in order.
template <typename Word>
std::vector<DescriptorWordRun> MakeDescriptorWordRuns(std::span<const Word> words) {
    std::vector<DescriptorWordRun> runs;
    for (u32 index = 0; index < static_cast<u32>(words.size()); ++index) {
        const Word& word = words[index];
        if (runs.empty() || runs.back().stage != word.stage || runs.back().slot != word.slot) {
            runs.push_back(DescriptorWordRun{
                .first = index,
                .count = 0,
                .begin_offset = word.offset,
                .end_offset = word.offset + 4,
                .stage = static_cast<u8>(word.stage),
                .slot = static_cast<u8>(word.slot),
            });
        }
        DescriptorWordRun& run = runs.back();
        ++run.count;
        run.begin_offset = (std::min)(run.begin_offset, static_cast<u32>(word.offset));
        run.end_offset = (std::max)(run.end_offset, static_cast<u32>(word.offset) + 4);
    }
    return runs;
}

/// Calls visit(index) in order for the words of each run whose slot moved (moved(stage, slot))
/// or whose hull at its slot's address (address_of(stage, slot)) a written range (address, size)
/// overlaps; stops when visit returns true.
template <typename AddressOf, typename Moved, typename Visit>
void ForEachCandidateWord(std::span<const DescriptorWordRun> runs,
                          std::span<const std::pair<u64, u32>> written, AddressOf&& address_of,
                          Moved&& moved, Visit&& visit) {
    for (const DescriptorWordRun& run : runs) {
        if (!moved(run.stage, run.slot)) {
            const u64 base = address_of(run.stage, run.slot);
            const u64 begin = base + run.begin_offset;
            const u64 end = base + run.end_offset;
            bool overlapped = false;
            for (const auto& [range_begin, range_size] : written) {
                overlapped |= begin < range_begin + range_size && range_begin < end;
            }
            if (!overlapped) {
                continue;
            }
        }
        for (u32 index = run.first; index < run.first + run.count; ++index) {
            if (visit(index)) {
                return;
            }
        }
    }
}

} // namespace VideoCommon
