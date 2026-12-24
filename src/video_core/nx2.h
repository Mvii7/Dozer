// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_switch.h"
#include "common/nx2_sync_serial.h"
#include "common/thread.h"

namespace Tegra {

// Set once a Switch 2 (Ampere, NVN2) driver is talking to the GPU. Its command streams use
// Ampere classes and the Turing+ macro ISA, which Eden's Maxwell engines don't implement.
inline std::atomic<bool> g_nx2_ampere{false};

// EDEN_NX2_MEMBAR=1 (off by default, any vendor): the Ampere puller's MEM_OP_D MEMBAR (operation 5)
// records a real memory barrier (RasterizerInterface::Nx2Membar) and WaitForIdle waits with every
// stage it waited for as the destination, plus a memory barrier, instead of TOP_OF_PIPE without
// one (57ffa55a8 does both on AMD's Windows driver only). An experiment against the black core and
// white halo (H1): draws after a barrier must see GPU-written vertex, index and indirect data.
inline bool Nx2MembarEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("EDEN_NX2_MEMBAR");
        return text != nullptr && text[0] != '0';
    }();
    return enabled;
}

// The running title, for the few places that must behave differently per game.
inline std::atomic<u64> g_nx2_program_id{0};

// Whether a texture header's load_store_hint is taken as "this texture is in the Switch 1 GOB order".
// The Zelda Switch 2 Editions upload their Switch 1 textures that way. EDEN_NX2_GOB_HINT: 0 never,
// 1 in every Switch 2 title.
inline bool Nx2HonorsGobHint() {
    static const int setting = [] {
        const char* text = std::getenv("EDEN_NX2_GOB_HINT");
        return text == nullptr || text[0] == '\0' ? -1 : text[0] != '0' ? 1 : 0;
    }();
    if (setting >= 0) {
        return setting != 0;
    }
    switch (g_nx2_program_id.load(std::memory_order_relaxed)) {
    case 0x0400F2C0115B6001ULL: // Tears of the Kingdom
    case 0x04007EF00011E001ULL: // Breath of the Wild
        return true;
    default:
        return false;
    }
}

// Whether what the GPU drew without the hint is still used for a hinted texture after it was read
// back to guest memory, which then holds it in the Switch 2 order (EDEN_NX2_GOB_READBACK=0: not).
inline bool Nx2KeepsReadBackGobs() {
    static const bool enabled = [] {
        const char* text = std::getenv("EDEN_NX2_GOB_READBACK");
        return text == nullptr || text[0] != '0';
    }();
    return enabled;
}

// Whether a hinted texture with mip levels shares its first level with a render target at the same
// address whose layer stride differs (EDEN_NX2_MIP_ALIAS=0: not).
inline bool Nx2AliasesFirstMip() {
    static const bool enabled = [] {
        const char* text = std::getenv("EDEN_NX2_MIP_ALIAS");
        return text == nullptr || text[0] != '0';
    }();
    return enabled;
}

// Titles whose guest side reads GPU-written buffer data through a path the buffer cache does not
// see, so their buffers must be copied back to guest memory at every fence
// (BufferCache::AsyncBufferDownloads, EDEN_NX2_BUFFER_DOWNLOADS). 0400A3A01EE4C000 is Pokemon
// Pokopia: with the copy-back off its sky is black or flickers. Open work: find what reads it,
// then the list goes.
inline bool Nx2NeedsBufferDownloads() {
    switch (g_nx2_program_id.load(std::memory_order_relaxed)) {
    case 0x0400A3A01EE4C000ULL:
        return true;
    default:
        return false;
    }
}

// Device pages the GPU has written through the buffer cache (shader stores, copies), ever. Title 1
// runs command lists the GPU writes each frame (20-byte entries its culling fills in); read
// without a flush they are stale and the draws behind them (trees) go missing. The bits never
// clear: the dispatch that rewrites a page may still be queued on the split's back when its front
// reads the command list. One bit per 4 KiB of the 36-bit device address space (2 MiB).
inline constexpr u64 Nx2WrittenPageBits = 12;
inline std::array<std::atomic<u64>, (u64{1} << (36 - Nx2WrittenPageBits)) / 64> g_nx2_gpu_written_pages{};

// The same pages by when the GPU last wrote them, in two sets: the current one and the one before
// it. Every EDEN_NX2_WRITTEN_AGE frames (default 600; 0: off, the bits above alone) the previous
// set is cleared and becomes current. DmaPusher drains the split's back only for blocks on pages
// of either set: after other worlds, Bananza's command lists and macro parameters landed on pages
// their buffers wrote minutes before, and each such block drained it.
inline std::array<std::array<std::atomic<u64>, (u64{1} << (36 - Nx2WrittenPageBits)) / 64>, 2>
    g_nx2_recent_written_pages{};
inline std::atomic<u32> g_nx2_recent_set{};
inline std::atomic<u32> g_nx2_recent_frames{}; ///< Frames since the last change of set

// EDEN_NX2_WRITTEN_AGE with EDEN_NX2_REACTIVE_STATS: pages DmaPusher found written by the GPU
// once but not lately, so it did not drain. A write still queued on the split's back is what the
// session's bits guarded against; one such page written again within a few frames points to a
// block read with older words.
struct Nx2AgedSkip {
    u64 page;
    u32 frame;
};
inline constexpr u32 Nx2AgedSkipFrames = 4;
inline std::mutex g_nx2_aged_skips_mutex;
inline std::vector<Nx2AgedSkip> g_nx2_aged_skips;
inline std::atomic<u32> g_nx2_aged_frame{};
inline std::atomic<u64> g_nx2_aged_skip_pages{};
inline std::atomic<u64> g_nx2_aged_rewrites{};

/// EDEN_NX2_WRITTEN_AGE, refreshed on generation change.
inline u32 Nx2WrittenAge() {
    static Common::Nx2Switch::Cache<u32> cache;
    return cache.Get([] {
        const char* env = std::getenv("EDEN_NX2_WRITTEN_AGE");
        s64 value = env == nullptr || env[0] == '\0' ? 600 : std::strtoll(env, nullptr, 10);
        value = std::clamp<s64>(value, 0, 1 << 20);
        return static_cast<u32>(value);
    });
}

/// EDEN_NX2_MARK_WORDS=2 (Nx2MarkGpuWritten): `mask` is the bits word `index` gets 64 pages at a
/// time, `pages` the bits worked out page by page. Logs the first 16 words where they differ and,
/// at each power of two from 1024 on, how many words were checked and how many differed
/// (dma_pusher.cpp).
void Nx2CheckMarkWord(u64 index, u64 mask, u64 pages);

inline void Nx2MarkGpuWritten(u64 device_address, u64 size) {
    if (size == 0) {
        return;
    }
    // EDEN_NX2_MARK_WORDS=0: the bits are set a page at a time. A written storage buffer is marked
    // whole on every draw that binds it (BufferCache::MarkWrittenBuffer; a native binding is a
    // window of up to 8 MiB, 2,048 pages): a word of 64 pages at a time sets the same bits, each
    // word written only if one of them is still clear, as each page was. =2: each word's bits are
    // also worked out page by page as =0 sets them, those are set, and the two are compared
    // (Nx2CheckMarkWord: the log names the first words that differ; none should).
    static Common::Nx2Switch::Cache<s8> mark_mode_cache;
    const s8 mode = Common::Nx2Switch::Mode012Cached(mark_mode_cache, "EDEN_NX2_MARK_WORDS");
    const u64 first = device_address >> Nx2WrittenPageBits;
    const u64 last = std::min<u64>((device_address + size - 1) >> Nx2WrittenPageBits,
                                   g_nx2_gpu_written_pages.size() * 64 - 1);
    auto& recent = g_nx2_recent_written_pages[g_nx2_recent_set.load(std::memory_order_acquire) % 2];
    if (mode != 0) {
        for (u64 index = first / 64; first <= last && index <= last / 64; ++index) {
            const u64 low = index == first / 64 ? first % 64 : 0;
            const u64 high = index == last / 64 ? last % 64 : 63;
            u64 mask = (~u64{0} >> (63 - high)) & (~u64{0} << low);
            if (mode == 2) [[unlikely]] {
                u64 pages = 0;
                for (u64 page = (std::max)(first, index * 64);
                     page <= (std::min)(last, index * 64 + 63); ++page) {
                    pages |= u64{1} << (page % 64);
                }
                Nx2CheckMarkWord(index, mask, pages);
                mask = pages;
            }
            for (auto* const word : {&g_nx2_gpu_written_pages[index], &recent[index]}) {
                if ((word->load(std::memory_order_relaxed) & mask) != mask) {
                    word->fetch_or(mask, std::memory_order_relaxed);
                }
            }
        }
        return;
    }
    for (u64 page = first; page <= last; ++page) {
        const u64 bit = u64{1} << (page % 64);
        for (auto* const word : {&g_nx2_gpu_written_pages[page / 64], &recent[page / 64]}) {
            if ((word->load(std::memory_order_relaxed) & bit) == 0) {
                word->fetch_or(bit, std::memory_order_relaxed);
            }
        }
    }
}

// Device pages written around the caches: semaphore and query results, unsafe block writes
// (cache downloads, DMA fills), DMA copies through the buffer cache, in-place texture swizzles. A
// cache may hold older bytes there, which an invalidation of the page brings up to date. The
// light path counts no constant buffer write there as a same write (Maxwell3D::IsLightSameWrite),
// and EDEN_NX2_SAME_SKIP invalidates a skipped one if its page gets written so before the next
// FlushCaching (MemoryManager::ReviewSkippedWrites). Same layout as the GPU-written bits; the
// bits never clear within a session.
inline std::array<std::atomic<u64>, (u64{1} << (36 - Nx2WrittenPageBits)) / 64>
    g_nx2_untracked_pages{};

inline void Nx2MarkUntrackedWritePages(u64 device_address, u64 size) {
    if (size == 0) {
        return;
    }
    const u64 first = device_address >> Nx2WrittenPageBits;
    const u64 last_raw = (device_address + size - 1) >> Nx2WrittenPageBits;
    const u64 max_page = u64{g_nx2_untracked_pages.size() * 64 - 1};
    if (first == last_raw && first <= max_page) {
        auto& word = g_nx2_untracked_pages[first >> 6];
        const u64 bit = u64{1} << (first & 63);
        if ((word.load(std::memory_order_relaxed) & bit) == 0) {
            word.fetch_or(bit, std::memory_order_relaxed);
        }
        return;
    }
    const u64 last = (std::min)(last_raw, max_page);
    for (u64 page = first; page <= last; ++page) {
        auto& word = g_nx2_untracked_pages[page >> 6];
        const u64 bit = u64{1} << (page & 63);
        if ((word.load(std::memory_order_relaxed) & bit) == 0) {
            word.fetch_or(bit, std::memory_order_relaxed);
        }
    }
}

inline void Nx2MarkUntrackedWrite(u64 device_address, u64 size) {
    if (size == 0) {
        return;
    }
    Common::Nx2SyncSerial::Bump();
    Nx2MarkUntrackedWritePages(device_address, size);
}

[[nodiscard]] inline bool Nx2UntrackedWritten(u64 device_address, u64 size) {
    const u64 first = device_address >> Nx2WrittenPageBits;
    const u64 last = (device_address + (std::max)(size, u64{1}) - 1) >> Nx2WrittenPageBits;
    for (u64 page = first; page <= last; ++page) {
        if (page >= g_nx2_untracked_pages.size() * 64) {
            return true;
        }
        if ((g_nx2_untracked_pages[page / 64].load(std::memory_order_relaxed) >> (page % 64)) & 1) {
            return true;
        }
    }
    return false;
}

// FlushCaching calls so far, of every GPU address space (EDEN_NX2_SAME_SKIP).
inline std::atomic<u64> g_nx2_flushes{};

/// A new emulation session starts: no page has been written by its GPU yet.
inline void Nx2ClearGpuWrittenPages() {
    for (auto& word : g_nx2_gpu_written_pages) {
        word.store(0, std::memory_order_relaxed);
    }
    for (auto& word : g_nx2_untracked_pages) {
        word.store(0, std::memory_order_relaxed);
    }
    for (auto& set : g_nx2_recent_written_pages) {
        for (auto& word : set) {
            word.store(0, std::memory_order_relaxed);
        }
    }
    g_nx2_recent_frames.store(0, std::memory_order_relaxed);
    std::scoped_lock lock{g_nx2_aged_skips_mutex};
    g_nx2_aged_skips.clear();
}

[[nodiscard]] inline bool Nx2IsGpuWritten(u64 device_address) {
    const u64 page = device_address >> Nx2WrittenPageBits;
    if (page >= g_nx2_gpu_written_pages.size() * 64) {
        return false;
    }
    return (g_nx2_gpu_written_pages[page / 64].load(std::memory_order_relaxed) >> (page % 64)) & 1;
}

[[nodiscard]] inline bool Nx2MayBeGpuWritten(u64 device_address, u64 size) noexcept {
    if (size == 0) {
        return false;
    }
    const u64 first = device_address >> Nx2WrittenPageBits;
    const u64 last = (device_address + size - 1) >> Nx2WrittenPageBits;
    for (u64 page = first; page <= last; ++page) {
        if (page >= g_nx2_gpu_written_pages.size() * 64) {
            return true;
        }
        if ((g_nx2_gpu_written_pages[page / 64].load(std::memory_order_relaxed) >> (page % 64)) & 1) {
            return true;
        }
    }
    return false;
}

/// Whether the GPU wrote the page within the last EDEN_NX2_WRITTEN_AGE to twice that many frames
/// (ever, with the age 0).
[[nodiscard]] inline bool Nx2RecentlyGpuWritten(u64 device_address) {
    if (Nx2WrittenAge() == 0) {
        return Nx2IsGpuWritten(device_address);
    }
    const u64 page = device_address >> Nx2WrittenPageBits;
    if (page >= g_nx2_gpu_written_pages.size() * 64) {
        return false;
    }
    const u64 bits = g_nx2_recent_written_pages[0][page / 64].load(std::memory_order_relaxed) |
                     g_nx2_recent_written_pages[1][page / 64].load(std::memory_order_relaxed);
    return (bits >> (page % 64)) & 1;
}

/// DmaPusher, with the stats on: a block on the page went without a drain.
inline void Nx2NoteAgedSkip(u64 device_address) {
    if (Nx2WrittenAge() == 0 || !Nx2IsGpuWritten(device_address)) {
        return;
    }
    const u64 page = device_address >> Nx2WrittenPageBits;
    std::scoped_lock lock{g_nx2_aged_skips_mutex};
    for (const Nx2AgedSkip& skip : g_nx2_aged_skips) {
        if (skip.page == page) {
            return;
        }
    }
    if (g_nx2_aged_skips.size() < 64) {
        g_nx2_aged_skips.push_back({page, g_nx2_aged_frame.load(std::memory_order_relaxed)});
        g_nx2_aged_skip_pages.fetch_add(1, std::memory_order_relaxed);
    }
}

/// Once a frame, from one thread (BufferCache::TickFrame): every EDEN_NX2_WRITTEN_AGE frames the
/// previous set is cleared and becomes current. A mark that loaded the old index still lands in
/// the set that is now previous; a check that sees the clearing half done misses only pages that
/// were about to drop out anyway.
inline void Nx2AgeGpuWrittenPages(bool stats) {
    const u32 age = Nx2WrittenAge();
    if (age == 0) {
        return;
    }
    if (stats) {
        const u32 frame = g_nx2_aged_frame.fetch_add(1, std::memory_order_relaxed) + 1;
        {
            std::scoped_lock lock{g_nx2_aged_skips_mutex};
            std::erase_if(g_nx2_aged_skips, [frame](const Nx2AgedSkip& skip) {
                if (Nx2RecentlyGpuWritten(skip.page << Nx2WrittenPageBits)) {
                    g_nx2_aged_rewrites.fetch_add(1, std::memory_order_relaxed);
                    return true;
                }
                return frame - skip.frame > Nx2AgedSkipFrames;
            });
        }
        if (frame % 600 == 0) {
            LOG_INFO(HW_GPU,
                     "GPU-written pages, last 600 frames: {} aged out pages read without a drain, "
                     "{} of them written again within {} frames",
                     g_nx2_aged_skip_pages.exchange(0, std::memory_order_relaxed),
                     g_nx2_aged_rewrites.exchange(0, std::memory_order_relaxed), Nx2AgedSkipFrames);
        }
    }
    if (g_nx2_recent_frames.fetch_add(1, std::memory_order_relaxed) + 1 < age) {
        return;
    }
    g_nx2_recent_frames.store(0, std::memory_order_relaxed);
    const u32 set = g_nx2_recent_set.load(std::memory_order_relaxed);
    for (auto& word : g_nx2_recent_written_pages[(set + 1) % 2]) {
        word.store(0, std::memory_order_relaxed);
    }
    g_nx2_recent_set.store(set + 1, std::memory_order_release);
}

// NVN2 queues release their progress values into the second page of a two-page GPU-accessible
// region and GPU acquires read the same offsets in the first page (the CPU polls the second).
// Something on the console copies one into the other; until that is known, the puller mirrors
// releases that land in a second page. Every queue has such a region, so keep a small table.
inline constexpr size_t Nx2MaxSemaphoreRegions = 32;
inline std::array<std::atomic<u64>, Nx2MaxSemaphoreRegions> g_nx2_semaphore_regions{}; // starts

inline void Nx2AddSemaphoreRegion(u64 start) {
    for (auto& region : g_nx2_semaphore_regions) {
        if (region.load() == start) {
            return;
        }
    }
    for (auto& region : g_nx2_semaphore_regions) {
        u64 expected = 0;
        if (region.compare_exchange_strong(expected, start)) {
            return;
        }
    }
}

/// The region's memory was destroyed: stop mirroring into it.
inline void Nx2RemoveSemaphoreRegion(u64 start) {
    for (auto& region : g_nx2_semaphore_regions) {
        u64 expected = start;
        region.compare_exchange_strong(expected, 0);
    }
}

/// A new emulation session starts: no queue has a region yet.
inline void Nx2ClearSemaphoreRegions() {
    for (auto& region : g_nx2_semaphore_regions) {
        region.store(0);
    }
}

// Switch 2 sparse regions (nx2:gpu 214, word 7 bit 0x200: title 1's terrain texture arrays and
// layer pools, 170 MB-5.8 GB each, of which the game fills a little) get memory per block when the
// GPU first writes there, not in full. nx2:gpu installs the handler and the span its regions cover;
// the GPU memory manager calls Nx2BackSparseWrite before each write.
using Nx2SparseBackingHandler = std::function<void(u64 gpu_address, u64 size)>;
inline std::recursive_mutex g_nx2_sparse_backing_mutex;
inline Nx2SparseBackingHandler g_nx2_sparse_backing;
/// The handler is running, for the warning about a GPU thread that is stuck.
inline std::atomic<bool> g_nx2_sparse_backing_busy{};
inline std::atomic<u64> g_nx2_sparse_low{~u64{0}};
inline std::atomic<u64> g_nx2_sparse_high{0};
/// Bumped each time a sparse block gets backing memory (or the backing handler is replaced).
inline std::atomic<u64> g_nx2_sparse_backing_epoch{0};
struct Nx2SparsePubTable;
inline std::atomic<const Nx2SparsePubTable*> g_nx2_sparse_pub{nullptr};

[[nodiscard]] inline u64 Nx2SparseBackingEpoch() noexcept {
    return g_nx2_sparse_backing_epoch.load(std::memory_order_acquire);
}

/// Widens the span that writes are checked against (a new lazily backed region).
inline void Nx2AddSparseSpan(u64 gpu_address, u64 size) {
    u64 low = g_nx2_sparse_low.load();
    while (gpu_address < low && !g_nx2_sparse_low.compare_exchange_weak(low, gpu_address)) {
    }
    u64 high = g_nx2_sparse_high.load();
    while (gpu_address + size > high &&
           !g_nx2_sparse_high.compare_exchange_weak(high, gpu_address + size)) {
    }
}

// Which blocks of each sparse region have been written (got memory), for the texture cache: an
// image over blocks nobody wrote is all zeros and needs no device memory. Its own lock, taken last:
// the texture cache asks with its lock held, and nx2:gpu updates it holding only its region mutex.
struct Nx2SparseRegionState {
    u64 size;
    u64 block_size;
    std::vector<bool> written;
    bool gpu_only{};
};
inline std::mutex g_nx2_sparse_state_mutex;
inline std::map<u64, Nx2SparseRegionState> g_nx2_sparse_state;

// EDEN_NX2_SPARSE_FAST (on unless =0): a published copy of the regions, with one bit per block
// that already has memory (or failed to get any). Writes into those blocks are the common case
// once a course has backed its terrain, and they would otherwise take the backing lock to find
// there is nothing to do. The bits are the only part that changes after a table is published.
struct Nx2SparsePubRegion {
    u64 start;
    u64 size;
    u64 block_size;
    u64 block_count;
    std::atomic<u64>* settled;
};
struct Nx2SparsePubTable {
    std::vector<Nx2SparsePubRegion> regions;
    ~Nx2SparsePubTable() {
        for (const Nx2SparsePubRegion& region : regions) {
            delete[] region.settled;
        }
    }
};
/// Tables replaced while a write may still read them (g_nx2_sparse_state_mutex). Freed by
/// Nx2ClearSparseRegions, when no GPU thread of the previous session is left.
inline std::vector<std::unique_ptr<const Nx2SparsePubTable>> g_nx2_sparse_retired;

inline void Nx2SetSparseBacking(Nx2SparseBackingHandler handler) {
    {
        std::scoped_lock lk{g_nx2_sparse_backing_mutex};
        g_nx2_sparse_backing = std::move(handler);
        g_nx2_sparse_low.store(~u64{0});
        g_nx2_sparse_high.store(0);
        g_nx2_sparse_backing_epoch.fetch_add(1, std::memory_order_release);
    }
    std::scoped_lock state_lk{g_nx2_sparse_state_mutex};
    const Nx2SparsePubTable* const old =
        g_nx2_sparse_pub.exchange(nullptr, std::memory_order_acq_rel);
    if (old != nullptr) {
        g_nx2_sparse_retired.emplace_back(old);
    }
}

inline bool Nx2SparseFastEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_SPARSE_FAST");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

/// Caller holds g_nx2_sparse_state_mutex. The old table is retired, not freed: a write may still
/// be reading it.
inline void Nx2PublishSparseRegions() {
    const Nx2SparsePubTable* const old = g_nx2_sparse_pub.load(std::memory_order_acquire);
    auto* fresh = new Nx2SparsePubTable;
    fresh->regions.reserve(g_nx2_sparse_state.size());
    for (const auto& [start, region] : g_nx2_sparse_state) {
        Nx2SparsePubRegion pub{};
        pub.start = start;
        pub.size = region.size;
        pub.block_size = region.block_size;
        pub.block_count = region.written.size();
        const u64 words = (pub.block_count + 63) / 64;
        pub.settled = new std::atomic<u64>[words]();
        if (old != nullptr) {
            for (const Nx2SparsePubRegion& previous : old->regions) {
                if (previous.start != start || previous.block_count != pub.block_count ||
                    previous.settled == nullptr) {
                    continue;
                }
                const u64 copy = (std::min)(words, (previous.block_count + 63) / 64);
                for (u64 word = 0; word < copy; ++word) {
                    pub.settled[word].store(previous.settled[word].load(std::memory_order_acquire),
                                            std::memory_order_relaxed);
                }
                break;
            }
        }
        fresh->regions.push_back(pub);
    }
    g_nx2_sparse_pub.store(fresh, std::memory_order_release);
    if (old != nullptr) {
        g_nx2_sparse_retired.emplace_back(old);
    }
}

inline void Nx2SparseRegionCreated(u64 gpu_address, u64 size, u64 block_size,
                                   bool gpu_only = false) {
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    g_nx2_sparse_state[gpu_address] = {size, block_size,
                                       std::vector<bool>((size + block_size - 1) / block_size),
                                       gpu_only};
    Nx2PublishSparseRegions();
}

inline void Nx2SparseRegionDestroyed(u64 gpu_address) {
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    g_nx2_sparse_state.erase(gpu_address);
    Nx2PublishSparseRegions();
}

/// A new emulation session: the previous game's regions are gone (nvdrv's Module clears them).
inline void Nx2ClearSparseRegions() {
    {
        std::scoped_lock lk{g_nx2_sparse_backing_mutex};
        g_nx2_sparse_backing = {};
        g_nx2_sparse_low.store(~u64{0}, std::memory_order_relaxed);
        g_nx2_sparse_high.store(0, std::memory_order_relaxed);
        g_nx2_sparse_backing_epoch.fetch_add(1, std::memory_order_release);
    }
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    g_nx2_sparse_state.clear();
    // Called between sessions (nvdrv's Module), with no GPU thread reading a table.
    const Nx2SparsePubTable* const current =
        g_nx2_sparse_pub.exchange(nullptr, std::memory_order_acq_rel);
    if (current != nullptr) {
        g_nx2_sparse_retired.emplace_back(current);
    }
    g_nx2_sparse_retired.clear();
}

/// Block `block` of the region at `region_address` has memory, or gave up getting any.
inline void Nx2SparseMarkSettled(u64 region_address, u64 block) noexcept {
    const Nx2SparsePubTable* const table = g_nx2_sparse_pub.load(std::memory_order_acquire);
    if (table == nullptr) {
        return;
    }
    for (const Nx2SparsePubRegion& region : table->regions) {
        if (region.start != region_address || region.settled == nullptr) {
            continue;
        }
        if (block >= region.block_count) {
            return;
        }
        region.settled[block >> 6].fetch_or(u64{1} << (block & 63), std::memory_order_release);
        return;
    }
}

/// True when the write needs no backing. That is every sparse block it touches already having
/// memory, or it touching none: fully backed GPU-only regions sit in the holes of the span, and
/// a write there used to take both locks to find no region. A table published during the check
/// still needs the locks, so a region created in a hole is not skipped from the table it replaced.
inline bool Nx2SparseWriteSettled(u64 gpu_address, u64 size) noexcept {
    if (size == 0 || gpu_address + size < gpu_address) {
        return false;
    }
    const Nx2SparsePubTable* const table = g_nx2_sparse_pub.load(std::memory_order_acquire);
    if (table == nullptr) {
        return false;
    }
    const u64 end = gpu_address + size;
    for (const Nx2SparsePubRegion& region : table->regions) {
        if (region.start >= end) {
            break;
        }
        if (region.start + region.size <= gpu_address) {
            continue;
        }
        if (region.block_size == 0 || region.settled == nullptr) {
            return false;
        }
        const u64 from = (std::max)(gpu_address, region.start);
        const u64 to = (std::min)(end, region.start + region.size);
        const u64 first = (from - region.start) / region.block_size;
        const u64 last = (to - 1 - region.start) / region.block_size;
        if (last >= region.block_count) {
            return false;
        }
        for (u64 block = first; block <= last; ++block) {
            const u64 word = region.settled[block >> 6].load(std::memory_order_acquire);
            if (((word >> (block & 63)) & 1) == 0) {
                return false;
            }
        }
    }
    return g_nx2_sparse_pub.load(std::memory_order_acquire) == table;
}

inline void Nx2BackSparseWrite(u64 gpu_address, u64 size) {
    if (gpu_address + size <= g_nx2_sparse_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_sparse_high.load(std::memory_order_relaxed)) [[likely]] {
        return;
    }
    // Inside the span, but nothing to allocate: the blocks already have memory, or no sparse
    // region covers the write.
    if (Nx2SparseFastEnabled() && Nx2SparseWriteSettled(gpu_address, size)) {
        return;
    }
    std::scoped_lock lk{g_nx2_sparse_backing_mutex};
    if (g_nx2_sparse_backing) {
        g_nx2_sparse_backing_busy.store(true, std::memory_order_relaxed);
        g_nx2_sparse_backing(gpu_address, size);
        g_nx2_sparse_backing_busy.store(false, std::memory_order_relaxed);
    }
}

inline void Nx2SparseBlockWritten(u64 region_address, u64 block) {
    g_nx2_sparse_backing_epoch.fetch_add(1, std::memory_order_release);
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    if (const auto it = g_nx2_sparse_state.find(region_address); it != g_nx2_sparse_state.end()) {
        it->second.written[block] = true;
    }
}

/// True when [gpu_address, +size) lies in one sparse region.
inline bool Nx2InSparseRegion(u64 gpu_address, u64 size) {
    if (size == 0 || gpu_address + size <= g_nx2_sparse_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_sparse_high.load(std::memory_order_relaxed)) [[likely]] {
        return false;
    }
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    auto it = g_nx2_sparse_state.upper_bound(gpu_address);
    if (it == g_nx2_sparse_state.begin()) {
        return false;
    }
    --it;
    return !it->second.gpu_only && gpu_address + size <= it->first + it->second.size;
}

/// The GPU renders into [gpu_address, +size): count its blocks as written, so images made there
/// later get memory (their contents live in the host image, not in guest memory).
inline void Nx2SparseMarkWritten(u64 gpu_address, u64 size) {
    if (size == 0 || gpu_address + size <= g_nx2_sparse_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_sparse_high.load(std::memory_order_relaxed)) [[likely]] {
        return;
    }
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    for (auto& [start, region] : g_nx2_sparse_state) {
        const u64 end = start + region.size;
        if (gpu_address >= end || gpu_address + size <= start) {
            continue;
        }
        const u64 first = ((std::max)(gpu_address, start) - start) / region.block_size;
        const u64 last = ((std::min)(gpu_address + size, end) - 1 - start) / region.block_size;
        for (u64 block = first; block <= last; ++block) {
            region.written[block] = true;
        }
    }
}

/// True when [gpu_address, +size) lies in one sparse region and none of it has been written.
inline bool Nx2SparseUnwritten(u64 gpu_address, u64 size) {
    if (size == 0 || gpu_address + size <= g_nx2_sparse_low.load(std::memory_order_relaxed) ||
        gpu_address >= g_nx2_sparse_high.load(std::memory_order_relaxed)) [[likely]] {
        return false;
    }
    std::scoped_lock lk{g_nx2_sparse_state_mutex};
    auto it = g_nx2_sparse_state.upper_bound(gpu_address);
    if (it == g_nx2_sparse_state.begin()) {
        return false;
    }
    --it;
    const auto& [start, region] = *it;
    if (region.gpu_only || gpu_address + size > start + region.size) {
        return false;
    }
    const u64 last = (gpu_address + size - 1 - start) / region.block_size;
    for (u64 block = (gpu_address - start) / region.block_size; block <= last; ++block) {
        if (region.written[block]) {
            return false;
        }
    }
    return true;
}

/// Wakes the GPU thread while it waits for suspended channels (gpu_thread.cpp) on what lets a
/// channel go on: a new command (ThreadManager::PushCommand) and a GPU write that latches a waiter
/// (Nx2SemaphoreWaiters::OnWrite). A guest CPU store to a semaphore goes to memory through fastmem
/// and sends nothing: the waiting thread watches the words instead (Nx2SemaphoreWaiters::WordStored).
/// EDEN_NX2_PENDING_WAKE=0: the thread polls in a yield loop, then sleeps, as before.
class Nx2PendingWake {
public:
    static Nx2PendingWake& Get() {
        static Nx2PendingWake wake;
        return wake;
    }

    static bool Enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_PENDING_WAKE");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    void Notify() {
        if (!woken.exchange(true, std::memory_order_seq_cst) &&
            sleeping.load(std::memory_order_seq_cst)) {
            event.Set();
        }
    }

    /// Called before the waiter checks its channels: a Notify after it ends the next wait.
    void Arm() {
        woken.exchange(false, std::memory_order_acq_rel);
    }

    /// Waits in hardware (Common::WaitForFlag) until a Notify or the deadline; true if notified.
    bool Poll(std::chrono::steady_clock::time_point deadline) {
        return Common::WaitForFlag(woken, deadline);
    }

    /// Blocks in the OS until a Notify, for at most `time`; true if notified.
    bool Sleep(std::chrono::nanoseconds time) {
        sleeping.store(true, std::memory_order_seq_cst);
        if (!woken.load(std::memory_order_seq_cst)) {
            event.WaitFor(time);
        }
        sleeping.store(false, std::memory_order_relaxed);
        return woken.load(std::memory_order_acquire);
    }

private:
    alignas(64) std::atomic<bool> woken{};
    std::atomic<bool> sleeping{};
    Common::Event event;
};

/// What wrote the value that latched a waiter (Nx2SemaphoreWaiters::OnWrite; EDEN_NX2_GPU_PROFILE's
/// acquire wait line).
enum class Nx2LatchSource : u8 { Other, QmdAdd, QmdMax, QueryFence, Query, Count };

/// Channels suspended on a semaphore acquire. A console channel polls and sees every release;
/// Eden writes releases in bursts when fences signal and resumes waiters only between command
/// lists, so an acquire-equal could miss its value. Writes latch the waiters they satisfy.
class Nx2SemaphoreWaiters {
public:
    // Puller GpuSemaphoreOperation values.
    static constexpr u32 AcquireEqual = 0x1;
    static constexpr u32 AcquireGequal = 0x4;
    static constexpr u32 AcquireMask = 0x8;

    static Nx2SemaphoreWaiters& Get() {
        static Nx2SemaphoreWaiters waiters;
        return waiters;
    }

    /// `word`, if set, is the semaphore in host memory (4-byte aligned), for WordStored.
    void Add(const void* owner, u64 device_address, u32 value, u32 operation,
             u32* word = nullptr) {
        std::scoped_lock lk{mutex};
        EraseOwner(owner);
        const u32 seen =
            word != nullptr ? std::atomic_ref<u32>{*word}.load(std::memory_order_relaxed) : 0;
        waiters.push_back({owner, device_address, value, operation, false, word, seen,
                           Nx2LatchSource::Other});
        count.store(waiters.size(), std::memory_order_release);
    }

    void Remove(const void* owner) {
        if (count.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::scoped_lock lk{mutex};
        EraseOwner(owner);
        count.store(waiters.size(), std::memory_order_release);
    }

    void Clear() {
        std::scoped_lock lk{mutex};
        waiters.clear();
        count.store(0, std::memory_order_release);
        latched_count.store(0, std::memory_order_release);
    }

    /// The source of owner's latch (Other when it has none).
    [[nodiscard]] Nx2LatchSource LatchSource(const void* owner) {
        std::scoped_lock lk{mutex};
        for (const Waiter& w : waiters) {
            if (w.owner == owner && w.latched) {
                return w.source;
            }
        }
        return Nx2LatchSource::Other;
    }

    [[nodiscard]] bool Latched(const void* owner) {
        // Polled for every suspended channel while OnWrite takes the lock for every release: no
        // lock while no waiter is latched. A latch missed here is seen at the next poll.
        if (latched_count.load(std::memory_order_acquire) == 0) {
            return false;
        }
        std::scoped_lock lk{mutex};
        return std::ranges::any_of(waiters,
                                   [owner](const Waiter& w) { return w.owner == owner && w.latched; });
    }

    /// Whether a watched word changed in memory since it was added or since the last call. Guest
    /// CPU stores to a semaphore notify nothing; the GPU thread checks this while it waits.
    [[nodiscard]] bool WordStored() {
        if (count.load(std::memory_order_acquire) == 0) {
            return false;
        }
        std::scoped_lock lk{mutex};
        bool stored = false;
        for (auto& w : waiters) {
            if (w.word == nullptr) {
                continue;
            }
            const u32 current = std::atomic_ref<u32>{*w.word}.load(std::memory_order_relaxed);
            if (current != w.seen) {
                w.seen = current;
                stored = true;
            }
        }
        return stored;
    }

    /// A GPU write of `value` to the u32 at `device_address`.
    void OnWrite(u64 device_address, u32 value, Nx2LatchSource source = Nx2LatchSource::Other) {
        if (count.load(std::memory_order_acquire) == 0) {
            return;
        }
        bool latched = false;
        {
            std::scoped_lock lk{mutex};
            for (auto& w : waiters) {
                if (w.address == device_address && !w.latched && Matches(w, value)) {
                    w.latched = true;
                    w.source = source;
                    latched = true;
                    latched_count.fetch_add(1, std::memory_order_release);
                }
            }
        }
        if (latched) {
            Nx2PendingWake::Get().Notify();
        }
    }

private:
    struct Waiter;

    /// Removes owner's waiter (the lock held).
    void EraseOwner(const void* owner) {
        std::erase_if(waiters, [this, owner](const Waiter& w) {
            if (w.owner != owner) {
                return false;
            }
            if (w.latched) {
                latched_count.fetch_sub(1, std::memory_order_relaxed);
            }
            return true;
        });
    }

    struct Waiter {
        const void* owner;
        u64 address;
        u32 value;
        u32 operation;
        bool latched;
        u32* word;
        u32 seen;
        Nx2LatchSource source;
    };

    static bool Matches(const Waiter& w, u32 current) {
        switch (w.operation) {
        case AcquireEqual:
            return current == w.value;
        case AcquireGequal:
            return current >= w.value;
        case AcquireMask:
            return (current & w.value) != 0;
        default:
            return false;
        }
    }

    std::mutex mutex;
    std::vector<Waiter> waiters;
    std::atomic<size_t> count{};
    std::atomic<size_t> latched_count{}; ///< Waiters latched (OnWrite) and not removed yet
};

} // namespace Tegra
