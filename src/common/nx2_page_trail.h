// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <fmt/format.h>

#include "common/common_types.h"
#include "common/nx2_switch.h"
#include "common/nx2_zero_check.h"

// EDEN_NX2_PAGE_TRAIL=1 (diagnostic): the last writers of each 4 KiB page of guest memory, by its
// host address in the backing, for reports about pages that hold the wrong bytes. Stores the JIT
// makes straight to memory are not seen.
namespace Common::Nx2PageTrail {

enum class Kind : u64 {
    Unknown,
    GuestStore,  ///< Single store that left the JIT (a page the GPU caches)
    GuestBlock,  ///< SDK memcpy/memmove/memset as host code, or a service (file reads)
    ReadBack,    ///< Buffer cache data landing
    DeviceWrite, ///< Other writes at a device address (GPU copies, queries)
    EngineWrite, ///< Writes at a GPU address (GPU engines, image downloads)
    KernelClear, ///< Pages cleared when the kernel hands them out
};
constexpr std::array<const char*, 7> KindNames{
    "?",           "guest store",  "guest block write", "GPU read-back",
    "device write", "engine write", "kernel clear"};

inline bool Enabled() {
    static const bool enabled = Common::Nx2SwitchMode("EDEN_NX2_PAGE_TRAIL", 0) != 0;
    return enabled;
}

namespace Detail {
constexpr size_t PageBits = 12;
constexpr size_t PageSize = size_t{1} << PageBits;
constexpr size_t NumSlots = size_t{1} << 22;
constexpr size_t NumEvents = 4;
// An event: ms since start (36 bits), last byte (12), first byte (12), all zero (1), kind (3).
constexpr u64 TimeShift = 28;

struct Slot {
    std::atomic<u64> page;
    std::array<std::atomic<u64>, NumEvents> events; ///< Newest first
};

inline Slot& SlotOf(u64 page) {
    static const std::unique_ptr<Slot[]> slots = std::make_unique<Slot[]>(NumSlots);
    return slots[page & (NumSlots - 1)];
}

inline u64 NowMs() {
    static const auto start = std::chrono::steady_clock::now();
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - start)
                                .count());
}

/// The kind a write at a device address counts as on this thread.
inline thread_local Kind t_device_kind = Kind::DeviceWrite;
} // namespace Detail

/// Device writes made in this scope are data landing from the buffer cache.
struct ReadBackScope {
    ReadBackScope() : previous{Detail::t_device_kind} {
        Detail::t_device_kind = Kind::ReadBack;
    }
    ~ReadBackScope() {
        Detail::t_device_kind = previous;
    }
    ReadBackScope(const ReadBackScope&) = delete;
    ReadBackScope& operator=(const ReadBackScope&) = delete;

    Kind previous;
};

/// Notes the write of [host, +size), already made. Racing notes of one page may lose one.
inline void NoteSlow(Kind kind, const void* host, size_t size) {
    using namespace Detail;
    const u64 now = NowMs();
    auto address = reinterpret_cast<uintptr_t>(host);
    const uintptr_t end = address + size;
    while (address < end) {
        const u64 page = address >> PageBits;
        const size_t offset = address & (PageSize - 1);
        const size_t length = (std::min)(PageSize - offset, static_cast<size_t>(end - address));
        const u64 zero = IsAllZero(reinterpret_cast<const u8*>(address), length) ? 1 : 0;
        u64 first = offset;
        u64 last = offset + length - 1;
        Slot& slot = SlotOf(page);
        if (slot.page.exchange(page, std::memory_order_relaxed) != page) {
            for (auto& event : slot.events) {
                event.store(0, std::memory_order_relaxed);
            }
        }
        const u64 newest = slot.events[0].load(std::memory_order_relaxed);
        const u64 tag = (zero << 3) | static_cast<u64>(kind);
        if ((newest & 0xF) == tag && now - (newest >> TimeShift) <= 20) {
            // One event for a run of small writes.
            first = (std::min)(first, (newest >> 4) & 0xFFF);
            last = (std::max)(last, (newest >> 16) & 0xFFF);
        } else {
            for (size_t i = NumEvents - 1; i > 0; --i) {
                slot.events[i].store(slot.events[i - 1].load(std::memory_order_relaxed),
                                     std::memory_order_relaxed);
            }
        }
        slot.events[0].store((now << TimeShift) | (last << 16) | (first << 4) | tag,
                             std::memory_order_relaxed);
        address += length;
    }
}

inline void Note(Kind kind, const void* host, size_t size) {
    if (Enabled()) [[unlikely]] {
        NoteSlow(kind, host, size);
    }
}

inline void NoteDevice(const void* host, size_t size) {
    if (Enabled()) [[unlikely]] {
        NoteSlow(Detail::t_device_kind, host, size);
    }
}

/// The last writes of the page holding `host`, newest first.
inline std::string Describe(const void* host) {
    using namespace Detail;
    if (!Enabled()) {
        return "writers not tracked (EDEN_NX2_PAGE_TRAIL)";
    }
    const u64 page = reinterpret_cast<uintptr_t>(host) >> PageBits;
    const Slot& slot = SlotOf(page);
    const u64 now = NowMs();
    std::string text;
    if (slot.page.load(std::memory_order_relaxed) == page) {
        for (const auto& entry : slot.events) {
            const u64 event = entry.load(std::memory_order_relaxed);
            const u64 kind = event & 7;
            if (kind == 0 || kind >= KindNames.size()) {
                break;
            }
            text += fmt::format("{}{} of {} at +{:#x}..{:#x} {} ms ago", text.empty() ? "" : ", ",
                                KindNames[kind], (event & 8) != 0 ? "zeros" : "data",
                                (event >> 4) & 0xFFF, ((event >> 16) & 0xFFF) + 1,
                                now - (std::min)(now, event >> TimeShift));
        }
    }
    return text.empty() ? "no write seen" : text;
}

} // namespace Common::Nx2PageTrail
