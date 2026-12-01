// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

// EDEN_NX2_SYNC_DIAG=1 (logging only): what the game and the GPU threads wait on each other for.
// This part: the guest threads' time in SVCs, by kind (svc.cpp), against the time they spend
// outside them (running guest code, or ready without a core), and nvhost event waits. Logged
// every 10 s. The GPU side is video_core/nx2_sync_diag.h.
namespace Common::Nx2SyncDiag {

inline bool On() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_SYNC_DIAG");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

inline s64 NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

enum class SvcKind : u8 {
    Sleep,   ///< svcSleepThread with a time
    Yield,   ///< svcSleepThread 0 / -1 / -2
    Sync,    ///< svcWaitSynchronization
    Lock,    ///< svcArbitrateLock
    CondVar, ///< svcWaitProcessWideKeyAtomic
    Address, ///< svcWaitForAddress
    Ipc,     ///< svcSendSyncRequest(WithUserBuffer), svcReplyAndReceive
    Other,
    Count,
};
constexpr std::array<const char*, static_cast<size_t>(SvcKind::Count)> svc_kind_names{
    "sleep", "yield", "sync", "lock", "cv", "addr", "ipc", "other"};

inline SvcKind ClassifySvc(u32 imm, s64 arg0) {
    switch (imm) {
    case 0x0B:
        return arg0 <= 0 ? SvcKind::Yield : SvcKind::Sleep;
    case 0x18:
        return SvcKind::Sync;
    case 0x1A:
        return SvcKind::Lock;
    case 0x1C:
        return SvcKind::CondVar;
    case 0x34:
        return SvcKind::Address;
    case 0x21:
    case 0x22:
    case 0x43:
        return SvcKind::Ipc;
    default:
        return SvcKind::Other;
    }
}

/// Host time each emulated core spent in PhysicalCore::Idle (no guest thread to run).
inline std::array<std::atomic<s64>, 8> g_core_idle_ns{};

inline void NoteCoreIdle(std::size_t core, s64 ns) {
    if (core < g_core_idle_ns.size()) {
        g_core_idle_ns[core].fetch_add(ns, std::memory_order_relaxed);
    }
}

/// nvhost_ctrl event waits (IocCtrlEventWait) by result: done, not yet (the guest waits on the
/// event or polls again), an error.
enum class EventWait : u8 { Signalled, NotYet, Error, Count };

class GuestThreads {
public:
    static GuestThreads& Get() {
        static GuestThreads threads;
        return threads;
    }

    /// An SVC of the guest thread `id` took `ns` (wall). `cpu_ticks`: the thread's CPU time
    /// (KThread::GetCpuTime, CNTPCT ticks). `name` is called once per thread.
    /// `core`, `priority`: the thread's emulated core and priority as the SVC returned.
    template <typename NameFunc>
    void NoteSvc(u64 id, u32 imm, s64 arg0, s64 arg1, s64 start_ns, s64 ns, s64 cpu_ticks,
                 s32 core, s32 priority, u64 affinity, const NameFunc& name) {
        const SvcKind kind = ClassifySvc(imm, arg0);
        std::scoped_lock lk{mutex};
        NoteHandoff(id, imm, arg0, arg1, start_ns, start_ns + ns, core, priority, affinity);
        if (imm == 0x34) {
            NoteAddressWait(id, arg0, arg1, start_ns, start_ns + ns);
        }
        if (imm == 0x1B && ns >= SlowUnlockNs) {
            // The unlock handed the lock to a waiter; the unlocker came back late.
            NoteOccupants(slow_unlocks, id, core, priority, affinity, start_ns, start_ns + ns);
        }
        if (core >= 0 && static_cast<size_t>(core) < cores.size()) {
            Core& ring = cores[core];
            ring.exits[ring.next % ring.exits.size()] = {start_ns + ns, id, priority};
            ++ring.next;
        }
        if (kind == SvcKind::Other) {
            auto& other = others[imm & 0xff];
            ++other.calls;
            other.ns += ns;
        }
        Thread* thread = Find(id);
        if (thread == nullptr) {
            threads.push_back(Thread{.id = id, .name = name(), .cpu_start = cpu_ticks});
            thread = &threads.back();
        }
        if (thread->cpu_start < 0) {
            thread->cpu_start = cpu_ticks;
        }
        thread->cpu_end = cpu_ticks;
        auto& entry = thread->kinds[static_cast<size_t>(kind)];
        ++entry.calls;
        entry.ns += ns;
        const s64 end_ns = start_ns + ns;
        if (window_start == 0) {
            window_start = end_ns;
        } else if (end_ns - window_start >= 10'000'000'000LL) {
            Log(end_ns);
            window_start = end_ns;
        }
    }

    /// Before a waking SVC runs (svcArbitrateUnlock, svcSignalProcessWideKey,
    /// svcSignalToAddress): when the wake of a thread waiting on that key started.
    void NoteSignal(u64 id, u32 imm, s64 arg0, s64 now_ns) {
        const size_t index = imm == 0x1B ? 0 : imm == 0x1D ? 1 : imm == 0x35 ? 2 : 3;
        if (index == 3) {
            return;
        }
        std::scoped_lock lk{mutex};
        signals[index][static_cast<u64>(arg0)] = {now_ns, id};
        if (index == 2) {
            ++addresses[static_cast<u64>(arg0)].signals;
        }
    }

    void NoteEventWait(EventWait outcome) {
        event_waits[static_cast<size_t>(outcome)].fetch_add(1, std::memory_order_relaxed);
    }

private:
    struct Kind {
        u64 calls{};
        s64 ns{};
    };
    struct Thread {
        u64 id{};
        std::string name;
        std::array<Kind, static_cast<size_t>(SvcKind::Count)> kinds{};
        s64 cpu_start{-1};
        s64 cpu_end{};
    };

    /// Waits on a lock, a condition variable or an address that a signal ended: how long the
    /// thread waited for the signal (the holder's work) and from it to its return (the wake).
    struct Handoff {
        u64 count{};
        s64 held_ns{};
        s64 wake_ns{};
        s64 wake_max_ns{};
        std::array<u64, 5> buckets{}; ///< Wakes under 20/100/500/2000 us and over
    };
    static constexpr std::array<const char*, 3> handoff_names{"lock", "cv", "addr"};

    void NoteHandoff(u64 id, u32 imm, s64 arg0, s64 arg1, s64 start_ns, s64 end_ns, s32 core,
                     s32 priority, u64 affinity) {
        // svcArbitrateLock(handle, address, tag), svcWaitProcessWideKeyAtomic(address, key,
        // tag, timeout), svcWaitForAddress(address, type, value, timeout).
        const size_t index = imm == 0x1A ? 0 : imm == 0x1C ? 1 : imm == 0x34 ? 2 : 3;
        if (index == 3) {
            return;
        }
        const u64 key = static_cast<u64>(index == 2 ? arg0 : arg1);
        const auto it = signals[index].find(key);
        if (it == signals[index].end() || it->second.ns < start_ns || it->second.ns > end_ns) {
            return;
        }
        Handoff& handoff = handoffs[index];
        const s64 signal_ns = it->second.ns;
        const s64 wake = end_ns - signal_ns;
        ++handoff.count;
        handoff.held_ns += signal_ns - start_ns;
        handoff.wake_ns += wake;
        handoff.wake_max_ns = (std::max)(handoff.wake_max_ns, wake);
        ++handoff.buckets[wake < 20'000      ? 0
                          : wake < 100'000   ? 1
                          : wake < 500'000   ? 2
                          : wake < 2'000'000 ? 3
                                             : 4];
        if (index == 0 && wake >= LongWakeNs) {
            NoteOccupants(long_wakes, id, core, priority, affinity, signal_ns, end_ns);
        }
    }

    /// svcWaitForAddress by address: who waited how long, and whose svcSignalToAddress ended
    /// the waits (a wait with no signal in it timed out or found the value already changed).
    struct Address {
        u64 waits{};
        s64 ns{};
        u64 signals{};   ///< svcSignalToAddress calls on it
        u64 unsignalled{}; ///< Waits that no signal ended
        std::array<u64, 4> types{}; ///< ArbitrationType: less than, decrement, equal, equal 64
        std::vector<std::pair<u64, s64>> waiters;   ///< Thread id, ns waited
        std::vector<std::pair<u64, u64>> signallers; ///< Thread id, waits ended
    };

    template <typename T>
    static void Add(std::vector<std::pair<u64, T>>& list, u64 id, T value) {
        for (auto& [entry_id, total] : list) {
            if (entry_id == id) {
                total += value;
                return;
            }
        }
        list.emplace_back(id, value);
    }

    void NoteAddressWait(u64 id, s64 arg0, s64 arg1, s64 start_ns, s64 end_ns) {
        Address& address = addresses[static_cast<u64>(arg0)];
        ++address.waits;
        address.ns += end_ns - start_ns;
        ++address.types[static_cast<u64>(arg1) & 3];
        Add<s64>(address.waiters, id, end_ns - start_ns);
        const auto it = signals[2].find(static_cast<u64>(arg0));
        if (it == signals[2].end() || it->second.ns < start_ns || it->second.ns > end_ns) {
            ++address.unsignalled;
        } else {
            Add<u64>(address.signallers, it->second.id, 1);
        }
    }

    /// For the busiest threads (window less SVC time), the addresses they wait on most.
    std::string BusyAddressLine(double seconds, s64 window_ns) {
        std::vector<std::pair<s64, u64>> busy; ///< Run ns, thread id
        for (const Thread& thread : threads) {
            s64 svc_ns = 0;
            u64 calls = 0;
            for (const Kind& kind : thread.kinds) {
                svc_ns += kind.ns;
                calls += kind.calls;
            }
            const bool address_waiter = std::ranges::any_of(addresses, [&](const auto& entry) {
                return std::ranges::any_of(entry.second.waiters,
                                           [&](const auto& w) { return w.first == thread.id; });
            });
            if (calls != 0 && address_waiter) {
                busy.emplace_back(window_ns - svc_ns, thread.id);
            }
        }
        std::ranges::sort(busy, [](const auto& a, const auto& b) { return a.first > b.first; });
        std::string line;
        for (size_t t = 0; t < busy.size() && t < 6; ++t) {
            const u64 id = busy[t].second;
            std::vector<std::tuple<s64, u64, const Address*>> mine; ///< ns, address, info
            for (const auto& [key, address] : addresses) {
                for (const auto& [waiter, ns] : address.waiters) {
                    if (waiter == id) {
                        mine.emplace_back(ns, key, &address);
                    }
                }
            }
            std::ranges::sort(mine, [](const auto& a, const auto& b) {
                return std::get<0>(a) > std::get<0>(b);
            });
            const Thread* thread = Find(id);
            std::string parts;
            for (size_t i = 0; i < mine.size() && i < 3; ++i) {
                const auto& [ns, key, a] = mine[i];
                auto signallers = a->signallers;
                std::ranges::sort(signallers,
                                  [](const auto& x, const auto& y) { return x.second > y.second; });
                std::string by;
                for (size_t w = 0; w < signallers.size() && w < 4; ++w) {
                    const Thread* signaller = Find(signallers[w].first);
                    by += fmt::format("{}{} t{} {}", w == 0 ? "" : ", ",
                                      signaller != nullptr ? signaller->name : "?",
                                      signallers[w].first, signallers[w].second);
                }
                parts += fmt::format("{}{:#x} {:.0f} ms/s (all waiters {} waits, no signal in {}; "
                                     "ended by {})",
                                     i == 0 ? "" : ", ", key,
                                     static_cast<double>(ns) / seconds / 1e6, a->waits,
                                     a->unsignalled, by.empty() ? "-" : by);
            }
            line += fmt::format("{}{} t{} (runs {:.0f} ms/s): {}", t == 0 ? "" : " || ",
                                thread != nullptr ? thread->name : "?", id,
                                static_cast<double>(busy[t].first) / seconds / 1e6,
                                parts.empty() ? "no address waits" : parts);
        }
        return line.empty() ? "none" : line;
    }

    std::string AddressLine(double seconds) {
        std::vector<std::pair<u64, const Address*>> top;
        for (const auto& [key, address] : addresses) {
            if (address.waits != 0) {
                top.emplace_back(key, &address);
            }
        }
        std::ranges::sort(top, [](const auto& a, const auto& b) { return a.second->ns > b.second->ns; });
        const auto name = [this](u64 id) {
            const Thread* thread = Find(id);
            return fmt::format("{} t{}", thread != nullptr ? thread->name : "?", id);
        };
        std::string line;
        for (size_t i = 0; i < top.size() && i < 6; ++i) {
            const Address& a = *top[i].second;
            auto waiters = a.waiters;
            std::ranges::sort(waiters, [](const auto& x, const auto& y) { return x.second > y.second; });
            auto signallers = a.signallers;
            std::ranges::sort(signallers,
                              [](const auto& x, const auto& y) { return x.second > y.second; });
            std::string who;
            for (size_t w = 0; w < waiters.size() && w < 4; ++w) {
                who += fmt::format("{}{} {:.0f}", w == 0 ? "" : ", ", name(waiters[w].first),
                                   static_cast<double>(waiters[w].second) / seconds / 1e6);
            }
            std::string by;
            for (size_t w = 0; w < signallers.size() && w < 4; ++w) {
                by += fmt::format("{}{} {}", w == 0 ? "" : ", ", name(signallers[w].first),
                                  signallers[w].second);
            }
            line += fmt::format("{}{:#x}: {:.0f} ms/s in {} waits (types {}/{}/{}/{}) by {}; "
                                "ended by a signal from {}; no signal in {}; signals {}",
                                i == 0 ? "" : " || ", top[i].first,
                                static_cast<double>(a.ns) / seconds / 1e6, a.waits, a.types[0],
                                a.types[1], a.types[2], a.types[3], who, by.empty() ? "-" : by,
                                a.unsignalled, a.signals);
        }
        return line.empty() ? "none" : line;
    }

    /// A thread that came back from an SVC late (a lock owner woken >= LongWakeNs after the
    /// unlock, an unlocker after >= SlowUnlockNs): the other threads seen leaving SVCs on its core
    /// meanwhile, by their priority against its own (lower value = higher priority). None seen:
    /// the core ran one thread without SVCs, sat idle, or the thread came back on another core.
    static constexpr s64 LongWakeNs = 500'000;
    static constexpr s64 SlowUnlockNs = 100'000;
    struct Late {
        u64 count{};
        s64 ns{};
        u64 higher{}; ///< A thread of higher priority used its core meanwhile
        u64 equal{};
        u64 lower{};
        u64 none{};
        std::array<u64, 8> by_core{};
        std::vector<std::pair<u64, u64>> occupants; ///< Thread id, times seen as the main one
        u64 one_core{}; ///< Late threads whose affinity mask allows a single core
        std::vector<std::pair<u64, u64>> late_threads; ///< Late thread id, times
        std::vector<std::pair<u64, u64>> masks;        ///< Late thread id, its affinity mask
    };
    struct Exit {
        s64 end_ns;
        u64 id;
        s32 priority;
    };
    struct Core {
        std::array<Exit, 256> exits{};
        u64 next{};
    };

    void NoteOccupants(Late& late, u64 id, s32 core, s32 priority, u64 affinity, s64 from_ns,
                       s64 to_ns) {
        ++late.count;
        late.ns += to_ns - from_ns;
        late.one_core += (affinity & (affinity - 1)) == 0 ? 1 : 0;
        bool known = false;
        for (auto& [late_id, times] : late.late_threads) {
            if (late_id == id) {
                ++times;
                known = true;
                break;
            }
        }
        if (!known) {
            late.late_threads.emplace_back(id, 1);
            late.masks.emplace_back(id, affinity);
        }
        if (core < 0 || static_cast<size_t>(core) >= cores.size()) {
            ++late.none;
            return;
        }
        ++late.by_core[core];
        const Core& ring = cores[core];
        u64 main_id = 0;
        u64 main_count = 0;
        s32 best = 0x7fffffff; ///< Highest priority (lowest value) seen
        std::array<std::pair<u64, u64>, 8> seen{};
        const u64 count = (std::min<u64>)(ring.next, ring.exits.size());
        for (u64 i = 0; i < count; ++i) {
            const Exit& exit = ring.exits[(ring.next - 1 - i) % ring.exits.size()];
            if (exit.end_ns < from_ns) {
                break;
            }
            if (exit.end_ns > to_ns || exit.id == id) {
                continue;
            }
            best = (std::min)(best, exit.priority);
            for (auto& [seen_id, times] : seen) {
                if (seen_id == exit.id || seen_id == 0) {
                    seen_id = exit.id;
                    if (++times > main_count) {
                        main_count = times;
                        main_id = exit.id;
                    }
                    break;
                }
            }
        }
        if (main_id == 0) {
            ++late.none;
            return;
        }
        if (best < priority) {
            ++late.higher;
        } else if (best == priority) {
            ++late.equal;
        } else {
            ++late.lower;
        }
        for (auto& [occupant, times] : late.occupants) {
            if (occupant == main_id) {
                ++times;
                return;
            }
        }
        late.occupants.emplace_back(main_id, 1);
    }

    std::string LateLine(const Late& late, const char* what) {
        if (late.count == 0) {
            return fmt::format("{}: none", what);
        }
        std::vector<std::pair<u64, u64>> occupants = late.occupants;
        std::ranges::sort(occupants, [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string top;
        for (size_t i = 0; i < occupants.size() && i < 4; ++i) {
            const Thread* thread = Find(occupants[i].first);
            top += fmt::format("{}{} t{} {}", i == 0 ? "" : ", ",
                               thread != nullptr ? thread->name : "?", occupants[i].first,
                               occupants[i].second);
        }
        std::string per_core;
        for (size_t c = 0; c < late.by_core.size(); ++c) {
            if (late.by_core[c] != 0) {
                per_core += fmt::format("{}{}:{}", per_core.empty() ? "" : " ", c, late.by_core[c]);
            }
        }
        std::vector<std::pair<u64, u64>> late_threads = late.late_threads;
        std::ranges::sort(late_threads,
                          [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string late_top;
        for (size_t i = 0; i < late_threads.size() && i < 6; ++i) {
            const Thread* thread = Find(late_threads[i].first);
            u64 mask = 0;
            for (const auto& [mask_id, value] : late.masks) {
                if (mask_id == late_threads[i].first) {
                    mask = value;
                }
            }
            late_top += fmt::format("{}{} t{} {} (cores {:#x})", i == 0 ? "" : ", ",
                                    thread != nullptr ? thread->name : "?", late_threads[i].first,
                                    late_threads[i].second, mask);
        }
        return fmt::format("{}: {} ({:.1f} ms; cores {}; one-core masks {}), on their core "
                           "meanwhile a thread of higher priority {}, equal {}, lower {}, none "
                           "seen {}; seen most: {}; late most: {}",
                           what, late.count, static_cast<double>(late.ns) / 1e6, per_core,
                           late.one_core, late.higher, late.equal, late.lower, late.none,
                           top.empty() ? "-" : top, late_top.empty() ? "-" : late_top);
    }

    Thread* Find(u64 id) {
        for (Thread& thread : threads) {
            if (thread.id == id) {
                return &thread;
            }
        }
        return nullptr;
    }

    // Per second of the window: a thread's run time is the window less its time in SVCs (it
    // includes being ready without a core); cpu is the kernel's count (updated at context
    // switches only, so a thread that never left its core shows less).
    void Log(s64 now_ns) {
        const double seconds = static_cast<double>(now_ns - window_start) / 1e9;
        const auto per_s = [seconds](double value) { return value / seconds; };
        struct Row {
            const Thread* thread;
            s64 svc_ns;
        };
        std::vector<Row> rows;
        for (const Thread& thread : threads) {
            s64 svc_ns = 0;
            u64 calls = 0;
            for (const Kind& kind : thread.kinds) {
                svc_ns += kind.ns;
                calls += kind.calls;
            }
            if (calls != 0) {
                rows.push_back({&thread, svc_ns});
            }
        }
        std::ranges::sort(rows, [](const Row& a, const Row& b) { return a.svc_ns < b.svc_ns; });
        std::string line;
        for (size_t i = 0; i < rows.size() && i < 8; ++i) {
            const Thread& thread = *rows[i].thread;
            const double run_ms =
                (std::max)(0.0, per_s(static_cast<double>((now_ns - window_start) - rows[i].svc_ns)) / 1e6);
            const double cpu_ms = per_s(static_cast<double>(thread.cpu_end - thread.cpu_start)) *
                                  1000.0 / 19'200'000.0;
            std::string kinds;
            for (size_t k = 0; k < thread.kinds.size(); ++k) {
                const Kind& kind = thread.kinds[k];
                if (kind.calls == 0) {
                    continue;
                }
                kinds += fmt::format(" {} {:.0f} ({:.0f}/s)", svc_kind_names[k],
                                     per_s(static_cast<double>(kind.ns)) / 1e6,
                                     per_s(static_cast<double>(kind.calls)));
            }
            line += fmt::format("{}{} t{}: run {:.0f} cpu {:.0f} |{}", i == 0 ? "" : "; ",
                                thread.name, thread.id, run_ms, cpu_ms, kinds);
        }
        const auto waits = [this](EventWait outcome) {
            return event_waits[static_cast<size_t>(outcome)].exchange(0, std::memory_order_relaxed);
        };
        const u64 signalled = waits(EventWait::Signalled);
        const u64 not_yet = waits(EventWait::NotYet);
        const u64 error = waits(EventWait::Error);
        std::string handoff_line;
        for (size_t i = 0; i < handoffs.size(); ++i) {
            const Handoff& h = handoffs[i];
            if (h.count == 0) {
                continue;
            }
            const double count = static_cast<double>(h.count);
            handoff_line += fmt::format(
                "{}{} {} (waited for the signal avg {:.0f} us, signal to return avg {:.0f} max "
                "{:.0f} us; {}/{}/{}/{}/{})",
                handoff_line.empty() ? "" : ", ", handoff_names[i], h.count,
                static_cast<double>(h.held_ns) / count / 1000.0,
                static_cast<double>(h.wake_ns) / count / 1000.0,
                static_cast<double>(h.wake_max_ns) / 1000.0, h.buckets[0], h.buckets[1],
                h.buckets[2], h.buckets[3], h.buckets[4]);
        }
        std::array<u32, 5> top_other{};
        std::array<u64, 5> top_other_calls{};
        for (u32 imm = 0; imm < others.size(); ++imm) {
            const u64 calls = others[imm].calls;
            for (size_t i = 0; i < top_other.size(); ++i) {
                if (calls > top_other_calls[i]) {
                    for (size_t j = top_other.size() - 1; j > i; --j) {
                        top_other[j] = top_other[j - 1];
                        top_other_calls[j] = top_other_calls[j - 1];
                    }
                    top_other[i] = imm;
                    top_other_calls[i] = calls;
                    break;
                }
            }
        }
        std::string other_line;
        for (size_t i = 0; i < top_other.size() && top_other_calls[i] != 0; ++i) {
            other_line += fmt::format("{}{:#04x} {:.0f}/s {:.1f} ms/s", i == 0 ? "" : ", ",
                                      top_other[i], per_s(static_cast<double>(top_other_calls[i])),
                                      per_s(static_cast<double>(others[top_other[i]].ns)) / 1e6);
        }
        LOG_INFO(Kernel_SVC, "Late SVC returns in {:.1f} s (EDEN_NX2_SYNC_DIAG): {} | {}", seconds,
                 LateLine(long_wakes, "lock owners woken over 0.5 ms after the unlock"),
                 LateLine(slow_unlocks, "unlocks over 0.1 ms"));
        LOG_INFO(Kernel_SVC,
                 "Address waits in {:.1f} s, most waited first (EDEN_NX2_SYNC_DIAG; ms/s by "
                 "thread, waits ended by thread, wait types less/decrement/equal/equal64): {}",
                 seconds, AddressLine(seconds));
        LOG_INFO(Kernel_SVC,
                 "Address waits of the threads running most (of those with address waits) in {:.1f} s (EDEN_NX2_SYNC_DIAG): {}",
                 seconds, BusyAddressLine(seconds, now_ns - window_start));
        addresses.clear();
        long_wakes = {};
        slow_unlocks = {};
        std::string idle_line;
        for (size_t c = 0; c < g_core_idle_ns.size(); ++c) {
            const s64 idle = g_core_idle_ns[c].exchange(0, std::memory_order_relaxed);
            if (c < 6 || idle != 0) {
                idle_line += fmt::format("{}{}:{:.0f}", idle_line.empty() ? "" : " ", c,
                                         per_s(static_cast<double>(idle)) / 1e6);
            }
        }
        LOG_INFO(Kernel_SVC, "Emulated cores idle in {:.1f} s, ms/s (EDEN_NX2_SYNC_DIAG): {}",
                 seconds, idle_line);
        LOG_INFO(Kernel_SVC,
                 "Guest threads in {:.1f} s, most running first, ms/s (EDEN_NX2_SYNC_DIAG): {} | "
                 "waits a signal ended (wakes under 20/100/500/2000 us and over): {} | other SVCs: "
                 "{} | nvhost event waits: done {}, not yet {}, error {}",
                 seconds, line.empty() ? "none" : line, handoff_line.empty() ? "none" : handoff_line,
                 other_line.empty() ? "none" : other_line, signalled, not_yet, error);
        handoffs = {};
        others = {};
        for (auto& map : signals) {
            map.clear();
        }
        // Threads that made no SVC in the window drop out (they may have exited).
        std::erase_if(threads, [](const Thread& thread) {
            return std::ranges::all_of(thread.kinds, [](const Kind& kind) { return kind.calls == 0; });
        });
        for (Thread& thread : threads) {
            thread.kinds = {};
            thread.cpu_start = -1;
        }
    }

    std::mutex mutex;
    std::vector<Thread> threads;
    struct Signal {
        s64 ns{};
        u64 id{};
    };
    std::array<std::unordered_map<u64, Signal>, 3> signals; ///< Last signal by key: lock, cv, addr
    std::unordered_map<u64, Address> addresses;
    std::array<Handoff, 3> handoffs{};
    std::array<Kind, 0x100> others{};
    std::array<Core, 8> cores{};
    Late long_wakes;
    Late slow_unlocks;
    s64 window_start{};
    std::array<std::atomic<u64>, static_cast<size_t>(EventWait::Count)> event_waits{};
};

/// The guest's syncpoint waits (nx2:syncpt slot events) and the increments that end them: when
/// the command list holding the increment reached the split front, when the front parsed it, when
/// the back ran it. Logged every 10 s.
class Syncpoints {
public:
    static Syncpoints& Get() {
        static Syncpoints syncpoints;
        return syncpoints;
    }

    /// Front: a command list for `channel` arrived (taken from the GPU thread's queue).
    void NoteListArrived(s32 channel, s64 ns) {
        if (channel >= 0 && static_cast<size_t>(channel) < arrived.size()) {
            arrived[channel].store(ns, std::memory_order_relaxed);
        }
    }
    [[nodiscard]] s64 ListArrived(s32 channel) const {
        return channel >= 0 && static_cast<size_t>(channel) < arrived.size()
                   ? arrived[channel].load(std::memory_order_relaxed)
                   : 0;
    }

    /// Back, before it runs an increment the front parsed at `parsed_ns`.
    void SetPending(s64 arrived_ns, s64 parsed_ns) {
        std::scoped_lock lk{mutex};
        pending = {0, arrived_ns, parsed_ns, 0};
    }
    /// Back, just before syncpoint `id` is incremented to `value`.
    void NoteIncrement(u32 id, u32 value, s64 now_ns) {
        std::scoped_lock lk{mutex};
        if (id >= rings.size()) {
            pending = {};
            return;
        }
        rings[id][value % RingSize] = {value, pending.arrived_ns, pending.parsed_ns, now_ns};
        pending = {};
    }

    /// nx2:syncpt: a wait for (`id`, `target`) asked at `request_ns` with the syncpoint at
    /// `current`, signalled at `end_ns`.
    void NoteWait(u32 id, u32 target, u32 current, s64 request_ns, s64 end_ns) {
        std::scoped_lock lk{mutex};
        ++stats.waits;
        const s64 wait = end_ns - request_ns;
        stats.wait_ns += wait;
        stats.wait_max_ns = (std::max)(stats.wait_max_ns, wait);
        ++stats.buckets[wait < 100'000     ? 0
                        : wait < 1'000'000 ? 1
                        : wait < 4'000'000 ? 2
                        : wait < 8'000'000 ? 3
                                           : 4];
        if (static_cast<s32>(target - current) <= 0) {
            ++stats.met_at_once;
        } else {
            stats.behind += target - current;
        }
        const Entry* entry =
            id < rings.size() && rings[id][target % RingSize].value == target &&
                    rings[id][target % RingSize].parsed_ns != 0
                ? &rings[id][target % RingSize]
                : nullptr;
        if (entry == nullptr) {
            ++stats.untracked;
        } else if (entry->parsed_ns <= request_ns) {
            ++stats.parsed_before;
            stats.before_parse_to_run_ns += entry->ran_ns - entry->parsed_ns;
            stats.before_wait_ns += wait;
        } else {
            ++stats.parsed_after;
            stats.after_wait_ns += wait;
            stats.after_parse_to_run_ns += entry->ran_ns - entry->parsed_ns;
            if (entry->arrived_ns > request_ns) {
                ++stats.arrived_after;
                stats.request_to_arrive_ns += entry->arrived_ns - request_ns;
                stats.arrive_to_parse_ns += entry->parsed_ns - entry->arrived_ns;
            } else {
                stats.held_ns += entry->parsed_ns - request_ns;
            }
        }
        if (window_start == 0) {
            window_start = end_ns;
        } else if (end_ns - window_start >= 10'000'000'000LL) {
            Log(static_cast<double>(end_ns - window_start) / 1e9);
            window_start = end_ns;
        }
    }

private:
    static constexpr u32 RingSize = 256;
    struct Entry {
        u32 value;
        s64 arrived_ns;
        s64 parsed_ns;
        s64 ran_ns;
    };
    struct Stats {
        u64 waits{};
        s64 wait_ns{};
        s64 wait_max_ns{};
        std::array<u64, 5> buckets{}; ///< Under 0.1/1/4/8 ms and over
        u64 met_at_once{};
        u64 behind{};
        u64 untracked{};
        u64 parsed_before{};
        s64 before_wait_ns{};
        s64 before_parse_to_run_ns{};
        u64 parsed_after{};
        s64 after_wait_ns{};
        s64 after_parse_to_run_ns{};
        u64 arrived_after{};
        s64 request_to_arrive_ns{};
        s64 arrive_to_parse_ns{};
        s64 held_ns{}; ///< Arrived before the request, parsed after it: request to parse
    };

    void Log(double seconds) {
        const auto ms = [](s64 total, u64 count) {
            return count == 0 ? 0.0 : static_cast<double>(total) / static_cast<double>(count) / 1e6;
        };
        const Stats& t = stats;
        const u64 arrived_before = t.parsed_after - t.arrived_after;
        LOG_INFO(Service,
                 "Syncpoint waits (nx2:syncpt) in {:.1f} s (EDEN_NX2_SYNC_DIAG): {} ({:.1f} ms, "
                 "avg {:.2f} max {:.2f}; under 0.1/1/4/8 ms and over {}/{}/{}/{}/{}), met at once "
                 "{}, else behind by avg {:.1f} | increment parsed before the request {} (wait avg "
                 "{:.2f} ms; parse to run {:.2f}) | parsed after it {} (wait avg {:.2f}; parse to "
                 "run {:.2f}): list arrived after the request {} (request to arrival {:.2f}, "
                 "arrival to parse {:.2f}), before it {} (request to parse {:.2f}) | untracked {}",
                 seconds, t.waits, static_cast<double>(t.wait_ns) / 1e6, ms(t.wait_ns, t.waits),
                 static_cast<double>(t.wait_max_ns) / 1e6, t.buckets[0], t.buckets[1],
                 t.buckets[2], t.buckets[3], t.buckets[4], t.met_at_once,
                 t.waits == t.met_at_once
                     ? 0.0
                     : static_cast<double>(t.behind) / static_cast<double>(t.waits - t.met_at_once),
                 t.parsed_before, ms(t.before_wait_ns, t.parsed_before),
                 ms(t.before_parse_to_run_ns, t.parsed_before), t.parsed_after,
                 ms(t.after_wait_ns, t.parsed_after), ms(t.after_parse_to_run_ns, t.parsed_after),
                 t.arrived_after, ms(t.request_to_arrive_ns, t.arrived_after),
                 ms(t.arrive_to_parse_ns, t.arrived_after), arrived_before,
                 ms(t.held_ns, arrived_before), t.untracked);
        stats = {};
    }

    std::mutex mutex;
    std::array<std::atomic<s64>, 64> arrived{};
    Entry pending{};
    std::array<std::array<Entry, RingSize>, 8> rings{};
    Stats stats;
    s64 window_start{};
};

} // namespace Common::Nx2SyncDiag
