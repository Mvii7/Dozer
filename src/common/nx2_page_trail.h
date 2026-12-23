// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <fmt/format.h>

#include "common/common_types.h"
#include "common/nx2_switch.h"
#include "common/nx2_zero_check.h"

// EDEN_NX2_PAGE_TRAIL=1 (diagnostic): the last writers of each 4 KiB page of guest memory, by its
// host address in the backing, for reports about pages that hold the wrong bytes, and buffer data
// landing over bytes the guest wrote after the GPU did. Stores the JIT makes straight to memory are
// not seen.
namespace Common::Nx2PageTrail {

enum class Kind : u64 {
    Unknown,
    GuestStore,  ///< Single store that left the JIT (a page the GPU caches)
    GuestBlock,  ///< SDK memcpy/memmove/memset as host code, or a service (file reads)
    ReadBack,    ///< Buffer cache data landing
    DeviceWrite, ///< Other writes at a device address (GPU copies, queries)
    EngineWrite, ///< Writes at a GPU address (GPU engines, image downloads)
    KernelClear, ///< Pages cleared when the kernel hands them out
    GuestBlockUnwatched, ///< As GuestBlock, on a page the GPU does not cache
};
constexpr std::array<const char*, 8> KindNames{
    "?",           "guest store",  "guest block write", "GPU read-back",
    "device write", "engine write", "kernel clear",      "guest block write to an unwatched page"};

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
    // Microseconds since start (40 bits), last byte (12), first byte (12).
    std::atomic<u64> guest;                        ///< Last write from the guest CPU
    std::array<std::atomic<u64>, NumEvents> marks; ///< Ranges marked GPU-written
};

inline Slot& SlotOf(u64 page) {
    static const std::unique_ptr<Slot[]> slots = std::make_unique<Slot[]>(NumSlots);
    return slots[page & (NumSlots - 1)];
}

inline u64 NowUs() {
    static const auto start = std::chrono::steady_clock::now();
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - start)
                                .count());
}

/// The slot of a page, emptied when it held another one.
inline Slot& TakeSlot(u64 page) {
    Slot& slot = SlotOf(page);
    if (slot.page.exchange(page, std::memory_order_relaxed) != page) {
        slot.guest.store(0, std::memory_order_relaxed);
        for (size_t i = 0; i < NumEvents; ++i) {
            slot.events[i].store(0, std::memory_order_relaxed);
            slot.marks[i].store(0, std::memory_order_relaxed);
        }
    }
    return slot;
}

constexpr u64 RangeMask = 0xFFFFFF;

constexpr u64 PackRange(u64 now_us, u64 first, u64 last) {
    return (now_us << 24) | (last << 12) | first;
}

/// The kind a write at a device address counts as on this thread.
inline thread_local Kind t_device_kind = Kind::DeviceWrite;
inline thread_local const char* t_read_back = "?";
} // namespace Detail

/// Device writes made in this scope are data landing from the buffer cache.
struct ReadBackScope {
    explicit ReadBackScope(const char* name)
        : previous{Detail::t_device_kind}, previous_name{Detail::t_read_back} {
        Detail::t_device_kind = Kind::ReadBack;
        Detail::t_read_back = name;
    }
    ~ReadBackScope() {
        Detail::t_device_kind = previous;
        Detail::t_read_back = previous_name;
    }
    ReadBackScope(const ReadBackScope&) = delete;
    ReadBackScope& operator=(const ReadBackScope&) = delete;

    Kind previous;
    const char* previous_name;
};

/// Notes the write of [host, +size), already made. Racing notes of one page may lose one.
inline void NoteSlow(Kind kind, const void* host, size_t size) {
    using namespace Detail;
    const u64 now_us = NowUs();
    const u64 now = now_us / 1000;
    auto address = reinterpret_cast<uintptr_t>(host);
    const uintptr_t end = address + size;
    while (address < end) {
        const u64 page = address >> PageBits;
        const size_t offset = address & (PageSize - 1);
        const size_t length = (std::min)(PageSize - offset, static_cast<size_t>(end - address));
        const u64 zero = IsAllZero(reinterpret_cast<const u8*>(address), length) ? 1 : 0;
        u64 first = offset;
        u64 last = offset + length - 1;
        Slot& slot = TakeSlot(page);
        if (kind == Kind::GuestStore || kind == Kind::GuestBlock ||
            kind == Kind::GuestBlockUnwatched) {
            slot.guest.store(PackRange(now_us, first, last), std::memory_order_relaxed);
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

/// Notes that the GPU thread marked [host, +size), inside one page, as written by the GPU.
inline void NoteMark(const void* host, size_t size) {
    using namespace Detail;
    const auto address = reinterpret_cast<uintptr_t>(host);
    const u64 first = address & (PageSize - 1);
    const u64 mark = PackRange(NowUs(), first, first + size - 1);
    Slot& slot = TakeSlot(address >> PageBits);
    std::atomic<u64>* target = &slot.marks[0];
    for (auto& entry : slot.marks) {
        const u64 value = entry.load(std::memory_order_relaxed);
        if (((value ^ mark) & RangeMask) == 0) {
            target = &entry;
            break;
        }
        if (value < target->load(std::memory_order_relaxed)) {
            target = &entry;
        }
    }
    target->store(mark, std::memory_order_relaxed);
}

struct Overwrite {
    const char* name;            ///< The read-back's
    size_t first;                ///< First byte in the page
    size_t size;
    u64 guest_us;                ///< How long ago the guest wrote them
    std::optional<u64> mark_us;  ///< How long ago the GPU did, if still known
    bool zeros;                  ///< The landing bytes are all zero
};

/// Buffer data about to land on [host, +size), inside one page: whether it changes bytes the guest
/// wrote after they were last marked GPU-written.
inline std::optional<Overwrite> FindOverwrite(const void* host, const void* bytes, size_t size) {
    using namespace Detail;
    const auto address = reinterpret_cast<uintptr_t>(host);
    const u64 page = address >> PageBits;
    const Slot& slot = SlotOf(page);
    const u64 guest = slot.guest.load(std::memory_order_relaxed);
    if (slot.page.load(std::memory_order_relaxed) != page || guest == 0) {
        return std::nullopt;
    }
    const size_t offset = address & (PageSize - 1);
    const size_t first = (std::max)(offset, static_cast<size_t>(guest & 0xFFF));
    const size_t end =
        (std::min)(offset + size, static_cast<size_t>((guest >> 12) & 0xFFF) + 1);
    if (first >= end) {
        return std::nullopt;
    }
    u64 marked = 0;
    for (const auto& entry : slot.marks) {
        const u64 mark = entry.load(std::memory_order_relaxed);
        if (mark != 0 && (mark & 0xFFF) < end && ((mark >> 12) & 0xFFF) >= first) {
            marked = (std::max)(marked, mark >> 24);
        }
    }
    const u8* const landing = static_cast<const u8*>(bytes) + (first - offset);
    if (marked >= (guest >> 24) ||
        std::memcmp(static_cast<const u8*>(host) + (first - offset), landing, end - first) == 0) {
        return std::nullopt;
    }
    const u64 now = NowUs();
    return Overwrite{
        .name = t_read_back,
        .first = first,
        .size = end - first,
        .guest_us = now - (guest >> 24),
        .mark_us = marked != 0 ? std::optional<u64>{now - marked} : std::nullopt,
        .zeros = IsAllZero(landing, end - first),
    };
}

/// The last writes of the page holding `host`, newest first.
inline std::string Describe(const void* host) {
    using namespace Detail;
    if (!Enabled()) {
        return "writers not tracked (EDEN_NX2_PAGE_TRAIL)";
    }
    const u64 page = reinterpret_cast<uintptr_t>(host) >> PageBits;
    const Slot& slot = SlotOf(page);
    const u64 now_us = NowUs();
    const u64 now = now_us / 1000;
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
        for (const auto& entry : slot.marks) {
            if (const u64 mark = entry.load(std::memory_order_relaxed); mark != 0) {
                text += fmt::format("{}marked GPU-written at +{:#x}..{:#x} {} ms ago",
                                    text.empty() ? "" : ", ", mark & 0xFFF,
                                    ((mark >> 12) & 0xFFF) + 1,
                                    (now_us - (std::min)(now_us, mark >> 24)) / 1000);
            }
        }
    }
    return text.empty() ? "no write seen" : text;
}

} // namespace Common::Nx2PageTrail
