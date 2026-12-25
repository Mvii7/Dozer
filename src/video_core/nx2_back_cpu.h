// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_cpu_load.h"
#include "common/nx2_slow_frame.h"
#include "video_core/nx2_quiet_core.h"

// EDEN_NX2_BACK_CPU: a physical core of its own for the split GPU thread's back (gpu_split.h).
namespace VideoCommon::Nx2BackCpu {

// The back is the one thread a frame waits on (~98% busy in the wide areas of title 4). Windows
// runs it on either logical processor of any core (SetCurrentThreadToPerformanceCores does nothing
// there), and the other logical processor of that core may run another busy thread of the process
// meanwhile (the front spinning in Drain, HostTiming, a guest CPU core): the two then share one
// core's execution units. Unset (the default): the back runs on one core (both of its logical
// processors, CPU Sets) and the process's other threads are kept off that core (the process's
// default CPU Sets; threads of other processes may still use it). With the back stages the front
// gets the core before it the same way. Unset, only with at least 8 cores (AutoMinCores): fewer
// leave the six guest cores sharing what is left. =1 pins from 4 cores (the front from 6). =0 leaves
// every thread where Windows puts it. EDEN_NX2_BACK_CORE
// and EDEN_NX2_FRONT_CORE pick the cores by Windows' CoreIndex, as the log line names them
// (default: the back takes the third core of processor group 0, the front the second: other
// programs use the second one more; the other way around if the third is a slower core).
// 2: pinned, and where the back and the front run is logged (verify). 3: not pinned, logged.
// Read at the first call (the back's StartBack or the front's NoteFront), as the other split
// switches are, so a front end that sets it in main() is seen.
/// Unset EDEN_NX2_BACK_CPU pins only with this many physical cores (group 0).
constexpr size_t AutoMinCores = 8;

/// Whether EDEN_NX2_BACK_CPU is unset (the default), not set to a mode.
inline bool Automatic() {
    static const bool automatic = [] {
        const char* env = std::getenv("EDEN_NX2_BACK_CPU");
        return env == nullptr || env[0] == '\0';
    }();
    return automatic;
}

inline int Mode() {
    static std::atomic<s8> mode{-1};
    s8 value = mode.load(std::memory_order_relaxed);
    if (value < 0) [[unlikely]] {
        const char* env = std::getenv("EDEN_NX2_BACK_CPU");
        value = static_cast<s8>(env == nullptr || env[0] == '\0' || env[0] == '1' ? 1
                                : env[0] == '2'                                    ? 2
                                : env[0] == '3'                                    ? 3
                                                                                   : 0);
        mode.store(value, std::memory_order_relaxed);
    }
    return value;
}

/// Whether the back and the front note where they run (EDEN_NX2_BACK_CPU=2 or 3).
inline bool Logging() {
    return Mode() >= 2;
}

#ifdef _WIN32

struct CpuSet {
    ULONG id;
    WORD group;
    BYTE logical;
    BYTE core;
    BYTE cache;
    BYTE efficiency; ///< EfficiencyClass: higher is a faster core
};

/// The system's CPU Sets (one per logical processor).
inline std::vector<CpuSet> ReadCpuSets() {
    std::vector<CpuSet> sets;
    const HANDLE process = GetCurrentProcess();
    ULONG length = 0;
    GetSystemCpuSetInformation(nullptr, 0, &length, process, 0);
    if (length == 0) {
        return sets;
    }
    std::vector<u8> buffer(length);
    if (!GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()),
                                    length, &length, process, 0)) {
        return sets;
    }
    for (ULONG offset = 0; offset + 2 * sizeof(DWORD) <= length;) {
        const auto* const info =
            reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
        if (info->Size == 0) {
            break;
        }
        if (info->Type == CpuSetInformation) {
            sets.push_back(CpuSet{
                .id = info->CpuSet.Id,
                .group = info->CpuSet.Group,
                .logical = info->CpuSet.LogicalProcessorIndex,
                .core = info->CpuSet.CoreIndex,
                .cache = info->CpuSet.LastLevelCacheIndex,
                .efficiency = info->CpuSet.EfficiencyClass,
            });
        }
        offset += info->Size;
    }
    return sets;
}

/// Logical processor of group 0 -> its core (CoreIndex), for the log; 0xff: unknown.
inline std::array<u8, 64> g_core_of = [] {
    std::array<u8, 64> cores;
    cores.fill(0xff);
    return cores;
}();
/// Where the front last waited for the back (GetCurrentProcessorNumber), for the log.
inline std::atomic<u32> g_front_cpu{~0U};
/// Set by the back once pinned; read by the front after the back thread ended (Stop).
inline bool g_pinned{};
/// Back stages (StartFront): the core (CoreIndex, group 0) the front has to itself, 0xff: none;
/// set before the back (stage B) starts and pins, which keeps the process's threads off it too.
inline u8 g_front_core{0xff};
inline DWORD g_front_thread{};
/// The core the back has to itself, 0xff: none. Once it is pinned, both cores and g_pinned change
/// with g_core_mutex held (CoreMover).
inline u8 g_back_core{0xff};
inline DWORD g_back_thread{};
inline std::mutex g_core_mutex;
/// A core a CoreMover looks at, kept free of the process's threads meanwhile; 0xff: none.
inline u8 g_tried_core{0xff};

/// The back's core without EDEN_NX2_BACK_CORE, of group 0's `cores` (sorted, at least 3): the
/// third, or the second where the third is a slower one (hybrid CPUs with two fast cores).
inline BYTE DefaultBackCore(const std::vector<CpuSet>& sets, const std::vector<BYTE>& cores) {
    const auto efficiency = [&sets](BYTE core) {
        return std::find_if(sets.begin(), sets.end(), [core](const CpuSet& set) {
                   return set.group == 0 && set.core == core;
               })->efficiency;
    };
    return efficiency(cores[2]) < efficiency(cores[1]) ? cores[1] : cores[2];
}

struct Placement {
    std::array<u32, 64> back{};
    std::array<u32, 64> front{};
    u32 samples{};
    u32 shared{};
    u32 moves{};
    u32 last{~0U};
};
inline Placement g_placement; ///< Back thread only

/// The CPU Sets of a core, which its thread runs on.
inline std::vector<ULONG> TakeCore(const std::vector<CpuSet>& core,
                                   Common::Nx2CpuLoad::Thread thread) {
    std::vector<ULONG> ids;
    u64 logicals{};
    for (const CpuSet& set : core) {
        ids.push_back(set.id);
        logicals |= u64{1} << (set.logical & 63);
    }
    Common::Nx2CpuLoad::SetCore(thread, logicals);
    return ids;
}

/// EDEN_NX2_QUIET_CORE=1: moves the back and the front (each its own object, called on its thread)
/// off a core other programs use. CPU Sets keep only this process's threads off the two cores, and
/// that makes the second logical processors there the idlest ones: Windows puts other programs on
/// them, and the thread then shares its core. Another core is first kept free of this process's
/// threads and watched, and taken only if others use it less.
class CoreMover {
public:
    explicit CoreMover(Common::Nx2CpuLoad::Thread thread_) : thread{thread_} {}

    void Check() {
        static const bool enabled = [] {
            const char* env = std::getenv("EDEN_NX2_QUIET_CORE");
            return env != nullptr && env[0] == '1';
        }();
        if (!enabled) {
            return;
        }
        const u64 now = static_cast<u64>(Common::Nx2SlowFrame::NowNs()) / 1000;
        if (now < next_us) {
            return;
        }
        next_us = now + WatchUs;
        const bool back = thread == Common::Nx2CpuLoad::Thread::Back;
        const std::scoped_lock lock{g_core_mutex};
        u8& own = back ? g_back_core : g_front_core;
        if (!g_pinned || own == 0xff ||
            GetCurrentThreadId() != (back ? g_back_thread : g_front_thread)) {
            started = false;
            tried = 0xff;
            return;
        }
        Common::Nx2CpuLoad::CoreTimes times;
        if (!Common::Nx2CpuLoad::ReadCoreTimes(times)) {
            return;
        }
        if (tried != g_tried_core && tried != 0xff) {
            // The split stopped meanwhile (StopBack).
            tried = 0xff;
            started = false;
        }
        if (tried == 0xff) {
            Watch(own, times, now);
        } else if (settling) {
            // The process's threads had the time to leave the core: what runs there now is others'.
            settling = false;
            start = times;
            next_us = now + TryUs;
        } else {
            Decide(own, times, now);
        }
    }

private:
    static constexpr u64 WatchUs = 100'000;
    static constexpr u64 SettleUs = 30'000;
    static constexpr u64 TryUs = 50'000;
    /// After a core that was no better: trying one takes it from the game's threads.
    static constexpr u64 RetryUs = 1'000'000;
    static constexpr u64 LogUs = 10'000'000;

    static const std::vector<CpuSet>& Sets() {
        static const std::vector<CpuSet> sets = ReadCpuSets();
        return sets;
    }

    static u64 Logicals(u8 core) {
        u64 logicals{};
        for (const CpuSet& set : Sets()) {
            if (set.group == 0 && set.core == core) {
                logicals |= u64{1} << (set.logical & 63);
            }
        }
        return logicals;
    }

    /// The process's threads run on every core but the back's, the front's and the one tried.
    static void KeepOthersOff() {
        std::vector<ULONG> ids;
        for (const CpuSet& set : Sets()) {
            if (set.group != 0 || (set.core != g_back_core && set.core != g_front_core &&
                                   set.core != g_tried_core)) {
                ids.push_back(set.id);
            }
        }
        SetProcessDefaultCpuSets(GetCurrentProcess(), ids.data(), static_cast<ULONG>(ids.size()));
    }

    /// Idle time of a core's logical processors since `start`, 1.0: one of them all the time.
    double Idle(u8 core, const Common::Nx2CpuLoad::CoreTimes& times) const {
        u64 idle{};
        for (u64 left = Logicals(core); left != 0; left &= left - 1) {
            const size_t logical = static_cast<size_t>(std::countr_zero(left));
            idle += times.idle[logical] - start.idle[logical];
        }
        return static_cast<double>(idle) / static_cast<double>(times.stamp - start.stamp);
    }

    /// What ran on a core besides this thread, which used `own_cycles` of it.
    double Load(u8 core, const Common::Nx2CpuLoad::CoreTimes& times, u64 own_cycles) const {
        const double own =
            static_cast<double>(own_cycles) / static_cast<double>(times.stamp - start.stamp);
        return (std::max)(std::popcount(Logicals(core)) - Idle(core, times) - own, 0.0);
    }

    void Watch(u8 own, const Common::Nx2CpuLoad::CoreTimes& times, u64 now) {
        if (std::exchange(started, true) && times.stamp > start.stamp) {
            own_load = Load(own, times, times.thread - start.thread);
            picker.Note(own, own_load, now);
            if (g_tried_core == 0xff && now >= retry_us) {
                if (const auto core = picker.Pick(own_load, Candidates(own, times), now)) {
                    g_tried_core = tried = *core;
                    KeepOthersOff();
                    settling = true;
                    next_us = now + SettleUs;
                    return;
                }
            }
        }
        start = times;
    }

    /// Cores of the same kind and cache as `own`, without the first one (interrupts).
    std::vector<QuietCorePicker::Candidate> Candidates(
        u8 own, const Common::Nx2CpuLoad::CoreTimes& times) const {
        std::vector<QuietCorePicker::Candidate> candidates;
        const auto current = std::ranges::find_if(
            Sets(), [own](const CpuSet& set) { return set.group == 0 && set.core == own; });
        u8 first = 0xff;
        for (const CpuSet& set : Sets()) {
            if (set.group == 0) {
                first = (std::min)(first, u8{set.core});
            }
        }
        u64 added{};
        for (const CpuSet& set : Sets()) {
            if (set.group != 0 || set.core == first || set.core == g_back_core ||
                set.core == g_front_core || set.cache != current->cache ||
                set.efficiency != current->efficiency || ((added >> (set.core & 63)) & 1) != 0) {
                continue;
            }
            added |= u64{1} << (set.core & 63);
            candidates.push_back({.core = set.core, .idle = Idle(set.core, times)});
        }
        return candidates;
    }

    void Decide(u8& own, const Common::Nx2CpuLoad::CoreTimes& times, u64 now) {
        const u8 core = std::exchange(tried, u8{0xff});
        g_tried_core = 0xff;
        const double load = Load(core, times, 0);
        picker.Note(core, load, now);
        bool moved = false;
        if (QuietCorePicker::Better(own_load, load)) {
            std::vector<ULONG> ids;
            for (const CpuSet& set : Sets()) {
                if (set.group == 0 && set.core == core) {
                    ids.push_back(set.id);
                }
            }
            moved = SetThreadSelectedCpuSets(GetCurrentThread(), ids.data(),
                                             static_cast<ULONG>(ids.size())) != 0;
        }
        if (moved) {
            own = core;
            Common::Nx2CpuLoad::SetCore(thread, Logicals(core));
            ++moves;
        } else {
            retry_us = now + RetryUs;
        }
        KeepOthersOff();
        started = false;
        if (moved && now >= log_us) {
            log_us = now + LogUs;
            LOG_INFO(HW_GPU,
                     "nx2 quiet core: the {} moved to core {} ({} moves so far), other programs "
                     "used {:.0f}% of a logical processor there and {:.0f}% on its last core",
                     thread == Common::Nx2CpuLoad::Thread::Back ? "back" : "front", u32{core},
                     moves, load * 100.0, own_load * 100.0);
        }
    }

    const Common::Nx2CpuLoad::Thread thread;
    QuietCorePicker picker;
    Common::Nx2CpuLoad::CoreTimes start{};
    double own_load{};
    u64 next_us{};
    u64 retry_us{};
    u64 log_us{};
    u64 moves{};
    u8 tried{0xff};
    bool settling{};
    bool started{};
};
inline CoreMover g_back_mover{Common::Nx2CpuLoad::Thread::Back};
inline CoreMover g_front_mover{Common::Nx2CpuLoad::Thread::Front};

/// Back thread, before it runs anything: pins it (modes 1 and 2), reads the cores for the log.
inline void StartBack() {
    if (Mode() == 0) {
        return;
    }
    const std::vector<CpuSet> sets = ReadCpuSets();
    for (const CpuSet& set : sets) {
        if (set.group == 0 && size_t{set.logical} < g_core_of.size()) {
            g_core_of[set.logical] = set.core;
        }
    }
    if (Mode() == 3) {
        LOG_INFO(HW_GPU, "GPU thread split: the back runs where Windows puts it, placement logged "
                         "(EDEN_NX2_BACK_CPU=3)");
        return;
    }
    std::vector<BYTE> cores;
    for (const CpuSet& set : sets) {
        if (set.group == 0 && std::find(cores.begin(), cores.end(), set.core) == cores.end()) {
            cores.push_back(set.core);
        }
    }
    std::sort(cores.begin(), cores.end());
    if (cores.size() < (Automatic() ? AutoMinCores : 4)) {
        LOG_INFO(HW_GPU, "GPU thread split: the back is not pinned ({} cores)", cores.size());
        return;
    }
    BYTE core = DefaultBackCore(sets, cores);
    if (const char* value = std::getenv("EDEN_NX2_BACK_CORE"); value != nullptr) {
        char* end = nullptr;
        const unsigned long wanted = std::strtoul(value, &end, 10);
        auto it = cores.end();
        if (end != value) {
            it = std::find_if(cores.begin(), cores.end(), [wanted](BYTE index) {
                return static_cast<unsigned long>(index) == wanted;
            });
        }
        if (it != cores.end()) {
            core = *it;
        } else {
            LOG_WARNING(HW_GPU, "EDEN_NX2_BACK_CORE={}: no such core, the back takes core {}",
                        value, u32{core});
        }
    }
    std::vector<CpuSet> back_sets;
    std::vector<ULONG> other_ids;
    std::string logicals;
    for (const CpuSet& set : sets) {
        if (set.group == 0 && set.core == core) {
            back_sets.push_back(set);
            if (!logicals.empty()) {
                logicals += ' ';
            }
            logicals += std::to_string(u32{set.logical});
        } else if (set.group != 0 || set.core != g_front_core) {
            other_ids.push_back(set.id);
        }
    }
    const std::vector<ULONG> back_ids = TakeCore(back_sets, Common::Nx2CpuLoad::Thread::Back);
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), back_ids.data(),
                                  static_cast<ULONG>(back_ids.size()))) {
        LOG_WARNING(HW_GPU, "GPU thread split: the back's CPU Sets were refused (error {})",
                    GetLastError());
        return;
    }
    if (!SetProcessDefaultCpuSets(GetCurrentProcess(), other_ids.data(),
                                  static_cast<ULONG>(other_ids.size()))) {
        LOG_WARNING(HW_GPU, "GPU thread split: the process's CPU Sets were refused (error {})",
                    GetLastError());
        SetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0);
        return;
    }
    {
        const std::scoped_lock lock{g_core_mutex};
        g_back_core = core;
        g_back_thread = GetCurrentThreadId();
        g_pinned = true;
    }
    LOG_INFO(HW_GPU,
             "GPU thread split: the back runs on core {} (logical processors {}), the process's "
             "other threads on the other {} (EDEN_NX2_BACK_CPU=0: anywhere)",
             u32{core}, logicals, other_ids.size());
}

/// Back stages (EDEN_NX2_BACK_STAGES), the front, before stage B starts (Nx2Stages::Start),
/// modes 1 and 2: the front (the GPU thread, which waits for the stages in Drain) runs on a core
/// of its own as well (S19), the one before the back's (EDEN_NX2_FRONT_CORE=<n> picks it by
/// CoreIndex); StartBack then keeps the process's other threads off both.
inline void StartFront() {
    if (Mode() != 1 && Mode() != 2) {
        return;
    }
    const std::vector<CpuSet> sets = ReadCpuSets();
    std::vector<BYTE> cores;
    for (const CpuSet& set : sets) {
        if (set.group == 0 && std::find(cores.begin(), cores.end(), set.core) == cores.end()) {
            cores.push_back(set.core);
        }
    }
    std::sort(cores.begin(), cores.end());
    if (cores.size() < (Automatic() ? AutoMinCores : 6)) {
        LOG_INFO(HW_GPU, "GPU back stages: the front is not pinned ({} cores)", cores.size());
        return;
    }
    // The back's core as StartBack picks it.
    BYTE back = DefaultBackCore(sets, cores);
    if (const char* value = std::getenv("EDEN_NX2_BACK_CORE"); value != nullptr) {
        char* end = nullptr;
        const unsigned long wanted = std::strtoul(value, &end, 10);
        if (end != value &&
            std::find(cores.begin(), cores.end(), static_cast<BYTE>(wanted)) != cores.end()) {
            back = static_cast<BYTE>(wanted);
        }
    }
    BYTE front = cores[1] != back ? cores[1] : cores[2];
    if (const char* value = std::getenv("EDEN_NX2_FRONT_CORE"); value != nullptr) {
        char* end = nullptr;
        const unsigned long wanted = std::strtoul(value, &end, 10);
        if (end != value && wanted != back &&
            std::find(cores.begin(), cores.end(), static_cast<BYTE>(wanted)) != cores.end()) {
            front = static_cast<BYTE>(wanted);
        } else {
            LOG_WARNING(HW_GPU,
                        "EDEN_NX2_FRONT_CORE={}: no such core or the back's, the front "
                        "takes core {}",
                        value, u32{front});
        }
    }
    std::vector<CpuSet> front_sets;
    for (const CpuSet& set : sets) {
        if (set.group == 0 && set.core == front) {
            front_sets.push_back(set);
        }
    }
    const std::vector<ULONG> front_ids = TakeCore(front_sets, Common::Nx2CpuLoad::Thread::Front);
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), front_ids.data(),
                                  static_cast<ULONG>(front_ids.size()))) {
        LOG_WARNING(HW_GPU, "GPU back stages: the front's CPU Sets were refused (error {})",
                    GetLastError());
        return;
    }
    g_front_core = front;
    g_front_thread = GetCurrentThreadId();
    LOG_INFO(HW_GPU, "GPU back stages: the front runs on core {}", u32{front});
}

/// Front, once the back thread ended (GpuSplit::Stop): every core is the process's again.
inline void StopBack() {
    const std::scoped_lock lock{g_core_mutex};
    g_back_core = 0xff;
    g_tried_core = 0xff;
    if (g_pinned) {
        SetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0);
        g_pinned = false;
    }
    if (g_front_core != 0xff) {
        // At shutdown the front thread already ended.
        if (GetCurrentThreadId() == g_front_thread) {
            SetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0);
        }
        g_front_core = 0xff;
    }
}

/// Front, when it starts waiting for the back (Drain, WaitForSpace).
inline void NoteFront() {
    if (Logging()) [[unlikely]] {
        g_front_cpu.store(static_cast<u32>(GetCurrentProcessorNumber()),
                          std::memory_order_relaxed);
    }
}

/// Front, now and then.
inline void MoveFront() {
    g_front_mover.Check();
}

/// Back, at each wake and every 4096 words it runs: where it runs, where the front last waited,
/// and every 32768 samples (~10 s) a log line.
inline void NoteBack() {
    g_back_mover.Check();
    if (!Logging()) [[likely]] {
        return;
    }
    Placement& placement = g_placement;
    const u32 cpu = static_cast<u32>(GetCurrentProcessorNumber());
    const u32 front = g_front_cpu.load(std::memory_order_relaxed);
    if (cpu < placement.back.size()) {
        ++placement.back[cpu];
    }
    if (front < placement.front.size()) {
        ++placement.front[front];
        if (cpu < g_core_of.size() && g_core_of[cpu] != 0xff &&
            g_core_of[cpu] == g_core_of[front]) {
            ++placement.shared;
        }
    }
    if (placement.last != ~0U && placement.last != cpu) {
        ++placement.moves;
    }
    placement.last = cpu;
    if (++placement.samples < 32768) {
        return;
    }
    const double samples = static_cast<double>(placement.samples);
    const auto list = [samples](const std::array<u32, 64>& counts) {
        std::string text;
        for (size_t index = 0; index < counts.size(); ++index) {
            if (counts[index] != 0) {
                if (!text.empty()) {
                    text += ", ";
                }
                text += fmt::format("{}: {:.0f}%", index, 100.0 * counts[index] / samples);
            }
        }
        return text.empty() ? std::string("-") : text;
    };
    LOG_INFO(HW_GPU,
             "GPU thread split placement ({} samples{}): back on logical processors {} ({} moves); "
             "front last waiting on {}; back on the front's core {:.1f}% of samples",
             placement.samples, g_pinned ? ", back pinned" : "", list(placement.back),
             placement.moves, list(placement.front), 100.0 * placement.shared / samples);
    placement = {};
}

#else

inline void StartBack() {}
inline void StartFront() {}
inline void StopBack() {}
inline void NoteFront() {}
inline void MoveFront() {}
inline void NoteBack() {}

#endif

} // namespace VideoCommon::Nx2BackCpu
