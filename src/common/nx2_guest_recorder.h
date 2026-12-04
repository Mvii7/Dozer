// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "common/common_types.h"
#include "common/logging.h"

// A flight recorder of each guest thread's last SVCs and service requests, logged only when that
// thread breaks (svcBreak): what it was waiting on and what it was told before it gave up. For the
// aborts (2162-0001) Mario Kart World and Donkey Kong Bananza hit as a cutscene video starts, too
// rare to catch with a trace on. EDEN_NX2_GUEST_RECORDER=0 turns it off.
namespace Common::Nx2GuestRecorder {

struct Entry {
    enum class Kind : u8 { Svc, Ipc };
    s64 start_ns{};
    s64 end_ns{};  ///< 0 while it runs
    Kind kind{};
    u32 code{};    ///< SVC number or request command
    std::array<u64, 4> args{}; ///< SVC: X0-X3 in. Request: command buffer words 0-7
    std::array<u64, 2> out{};  ///< SVC: X0 (the result), X1 out. Request: result word, type
    std::array<char, 24> service{}; ///< Request: the service name, cut short
};

// Rings of the last Size entries for threads by id. Guest thread ids are handed out in order,
// so threads alive together rarely share a ring; a thread that finds another one's takes it over.
class Rings {
public:
    static constexpr std::size_t Size = 64;
    static constexpr std::size_t Count = 512;

    // Starts an entry in the thread's ring; returns its ticket for End.
    u64 Begin(u64 thread_id, const Entry& entry) {
        Ring& ring = m_rings[thread_id % Count];
        Lock lk{ring};
        if (ring.owner != thread_id) {
            ring.owner = thread_id;
            ring.count = 0;
        }
        ring.entries[ring.count % Size] = entry;
        return ring.count++;
    }

    // Completes a started entry, if the ring still holds it.
    void End(u64 thread_id, u64 ticket, s64 end_ns, std::span<const u64, 2> out) {
        Ring& ring = m_rings[thread_id % Count];
        Lock lk{ring};
        if (ring.owner != thread_id || ticket >= ring.count || ring.count - ticket > Size) {
            return;
        }
        Entry& entry = ring.entries[ticket % Size];
        entry.end_ns = end_ns;
        entry.out = {out[0], out[1]};
    }

    // The thread's entries, oldest first.
    std::vector<Entry> Snapshot(u64 thread_id) {
        Ring& ring = m_rings[thread_id % Count];
        Lock lk{ring};
        std::vector<Entry> entries;
        if (ring.owner != thread_id) {
            return entries;
        }
        const u64 kept = std::min<u64>(ring.count, Size);
        for (u64 i = ring.count - kept; i < ring.count; ++i) {
            entries.push_back(ring.entries[i % Size]);
        }
        return entries;
    }

private:
    struct Ring {
        std::atomic_flag busy{};
        u64 owner{~u64{}};
        u64 count{};
        std::array<Entry, Size> entries{};
    };

    // Held for a few stores: the owning thread and a service thread answering its request. A
    // waiter yields, in case the holder was preempted.
    struct Lock {
        explicit Lock(Ring& ring_) : ring{ring_} {
            while (ring.busy.test_and_set(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        ~Lock() {
            ring.busy.clear(std::memory_order_release);
        }
        Ring& ring;
    };

    std::array<Ring, Count> m_rings{};
};

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_GUEST_RECORDER");
        return value == nullptr || value[0] != '0';
    }();
    return enabled;
}

inline Rings& Get() {
    static const auto rings = std::make_unique<Rings>(); // about 3 MiB
    return *rings;
}

inline s64 NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline u64 BeginSvc(u64 thread_id, u32 svc, std::span<const u64> args) {
    Entry entry{.start_ns = NowNs(), .kind = Entry::Kind::Svc, .code = svc};
    std::copy_n(args.begin(), std::min(args.size(), entry.args.size()), entry.args.begin());
    return Get().Begin(thread_id, entry);
}

inline void EndSvc(u64 thread_id, u64 ticket, std::span<const u64> args) {
    const std::array<u64, 2> out{args.size() > 0 ? args[0] : 0, args.size() > 1 ? args[1] : 0};
    Get().End(thread_id, ticket, NowNs(), out);
}

// A service request: the start of its command buffer (from the request) and the result word
// and command type (after the reply was built).
inline void AddRequest(u64 thread_id, std::string_view service, u32 command, u32 type, u32 result,
                       std::span<const u32> words, s64 start_ns) {
    Entry entry{.start_ns = start_ns, .kind = Entry::Kind::Ipc, .code = command};
    for (std::size_t i = 0; i < std::min<std::size_t>(words.size(), 8); ++i) {
        entry.args[i / 2] |= u64{words[i]} << (32 * (i % 2));
    }
    entry.out = {result, type};
    const std::size_t length = std::min(service.size(), entry.service.size() - 1);
    std::memcpy(entry.service.data(), service.data(), length);
    const u64 ticket = Get().Begin(thread_id, entry);
    Get().End(thread_id, ticket, NowNs(), entry.out);
}

inline std::string_view SvcName(u32 svc) {
    switch (svc) {
    case 0x01: return "SetHeapSize";
    case 0x0B: return "SleepThread";
    case 0x0C: return "GetThreadPriority";
    case 0x11: return "SignalEvent";
    case 0x12: return "ClearEvent";
    case 0x13: return "MapSharedMemory";
    case 0x16: return "CloseHandle";
    case 0x17: return "ResetSignal";
    case 0x18: return "WaitSynchronization";
    case 0x19: return "CancelSynchronization";
    case 0x1A: return "ArbitrateLock";
    case 0x1B: return "ArbitrateUnlock";
    case 0x1C: return "WaitProcessWideKeyAtomic";
    case 0x1D: return "SignalProcessWideKey";
    case 0x1E: return "GetSystemTick";
    case 0x1F: return "ConnectToNamedPort";
    case 0x21: return "SendSyncRequest";
    case 0x22: return "SendSyncRequestWithUserBuffer";
    case 0x25: return "GetThreadId";
    case 0x26: return "Break";
    case 0x27: return "OutputDebugString";
    case 0x29: return "GetInfo";
    case 0x34: return "WaitForAddress";
    case 0x35: return "SignalToAddress";
    case 0x80: return "SetGpuMemoryAttribute";
    default: return "";
    }
}

// The entries as log text, times relative to now_ns.
inline std::vector<std::string> Format(const std::vector<Entry>& entries, s64 now_ns) {
    std::vector<std::string> lines;
    lines.reserve(entries.size());
    for (const auto& entry : entries) {
        std::string line = fmt::format("[{:9.3f} ms] ", (entry.start_ns - now_ns) / 1e6);
        if (entry.kind == Entry::Kind::Svc) {
            const auto name = SvcName(entry.code);
            line += fmt::format("svc {:#04x}{}{} [0]={:#x} [1]={:#x} [2]={:#x} [3]={:#x}",
                                entry.code, name.empty() ? "" : " ", name, entry.args[0],
                                entry.args[1], entry.args[2], entry.args[3]);
            if (entry.end_ns == 0) {
                line += " (still in it)";
            } else {
                line += fmt::format(" -> {:#x} [1]={:#x} ({:.3f} ms)",
                                    static_cast<u32>(entry.out[0]), entry.out[1],
                                    (entry.end_ns - entry.start_ns) / 1e6);
            }
        } else {
            std::array<u32, 8> words{};
            for (std::size_t i = 0; i < words.size(); ++i) {
                words[i] = static_cast<u32>(entry.args[i / 2] >> (32 * (i % 2)));
            }
            const std::string_view service{entry.service.data(),
                                           strnlen(entry.service.data(), entry.service.size())};
            line += fmt::format("request {} {}{} words {:08x} -> {:#x} ({:.3f} ms)", service,
                                entry.code, entry.out[1] >= 16 ? " (tipc)" : "",
                                fmt::join(words, " "), static_cast<u32>(entry.out[0]),
                                (entry.end_ns - entry.start_ns) / 1e6);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

// Logs the thread's last SVCs and requests.
inline void Dump(u64 thread_id, std::string_view thread_name, std::string_view reason) {
    if (!Enabled()) {
        return;
    }
    const auto lines = Format(Get().Snapshot(thread_id), NowNs());
    if (lines.empty()) {
        LOG_ERROR(Kernel, "nx2 guest recorder ({}): thread {} ({}): nothing recorded, another "
                  "thread {} ids apart took its ring over",
                  reason, thread_id, thread_name, Rings::Count);
        return;
    }
    LOG_ERROR(Kernel, "nx2 guest recorder ({}): thread {} ({}), its last {} SVCs and service "
              "requests, times before now",
              reason, thread_id, thread_name, lines.size());
    constexpr std::size_t LinesPerMessage = 32;
    for (std::size_t i = 0; i < lines.size(); i += LinesPerMessage) {
        const auto end = lines.begin() + std::min(i + LinesPerMessage, lines.size());
        LOG_INFO(Kernel, "nx2 guest recorder:\n{}", fmt::join(lines.begin() + i, end, "\n"));
    }
}

} // namespace Common::Nx2GuestRecorder
