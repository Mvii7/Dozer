// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#if defined(_WIN32) && defined(ARCHITECTURE_x86_64)
#define NX2_CPU_LOAD_CYCLES
#include <condition_variable>
#include <mutex>
#include <stop_token>
#include <windows.h>
#endif

#include "common/logging.h"
#include "common/nx2_cpu_load.h"
#include "common/nx2_slow_frame.h"
#include "common/polyfill_thread.h"

namespace Common::Nx2CpuLoad {

namespace {

std::atomic<u64> g_clock_ns{};
std::atomic<u64> g_cache_ns{};

#ifdef NX2_CPU_LOAD_CYCLES
std::array<std::atomic<HANDLE>, static_cast<size_t>(Thread::Count)> g_threads{};
std::array<std::atomic<u64>, 2> g_cores{}; ///< SetCore, by Thread::Front and Thread::Back
std::atomic<u64> g_takes{};

struct Cycles {
    s64 wall_ns{};
    u64 stamp{};
    u64 process{};
    u64 idle{};
    u64 front{};
    u64 back{};
    std::array<u64, 2> cores{};
    std::array<u64, 2> core_idle{};
    u32 processors{};
};

u64 ThreadCycles(Thread thread) {
    const HANDLE handle = g_threads[static_cast<size_t>(thread)].load(std::memory_order_acquire);
    ULONG64 cycles{};
    return handle != nullptr && QueryThreadCycleTime(handle, &cycles) ? cycles : 0;
}

Cycles Read() {
    Cycles now{};
    std::array<ULONG64, 64> idle{};
    ULONG bytes = static_cast<ULONG>(sizeof(idle));
    if (QueryIdleProcessorCycleTime(&bytes, idle.data())) {
        now.processors = static_cast<u32>(bytes / sizeof(ULONG64));
        for (size_t core = 0; core < now.cores.size(); ++core) {
            now.cores[core] = g_cores[core].load(std::memory_order_relaxed);
        }
        for (u32 i = 0; i < now.processors; ++i) {
            now.idle += idle[i];
            for (size_t core = 0; core < now.cores.size(); ++core) {
                if ((now.cores[core] >> i) & 1) {
                    now.core_idle[core] += idle[i];
                }
            }
        }
    }
    ULONG64 process{};
    if (QueryProcessCycleTime(GetCurrentProcess(), &process)) {
        now.process = process;
    }
    now.front = ThreadCycles(Thread::Front);
    now.back = ThreadCycles(Thread::Back);
    now.stamp = ReadTimeStampCounter();
    now.wall_ns = Nx2SlowFrame::NowNs();
    return now;
}

struct Process {
    std::string name;
    u64 cycles;
};

/// Every process by its id, with the CPU time (cycles) it used so far.
std::unordered_map<u64, Process> ReadProcesses() {
    using Query = LONG(NTAPI*)(ULONG, PVOID, ULONG, PULONG);
    static const auto query = reinterpret_cast<Query>(reinterpret_cast<void*>(
        GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation")));
    constexpr ULONG SystemProcessInformation = 5;
    static std::vector<u8> buffer(size_t{1} << 20);
    std::unordered_map<u64, Process> processes;
    if (query == nullptr) {
        return processes;
    }
    ULONG needed{};
    LONG status = -1;
    for (int attempt = 0; attempt < 4; ++attempt) {
        status = query(SystemProcessInformation, buffer.data(), static_cast<ULONG>(buffer.size()),
                       &needed);
        if (status >= 0 || needed <= buffer.size()) {
            break;
        }
        buffer.resize(size_t{needed} + (size_t{256} << 10));
    }
    if (status < 0) {
        return processes;
    }
    // SYSTEM_PROCESS_INFORMATION on 64-bit Windows; winternl.h leaves the cycle time unnamed.
    struct Entry {
        u32 next;
        u32 threads;
        u64 working_set;
        u32 hard_faults;
        u32 threads_peak;
        u64 cycles;
        std::array<u64, 3> times;
        u16 name_bytes;
        u16 name_capacity;
        u32 padding;
        const wchar_t* name;
        u64 priority;
        u64 id;
    };
    static_assert(sizeof(Entry) == 88);
    for (size_t offset = 0; offset + sizeof(Entry) <= buffer.size();) {
        Entry entry;
        std::memcpy(&entry, buffer.data() + offset, sizeof(entry));
        if (entry.id != 0) { // 0 is the idle time
            std::string name;
            for (size_t i = 0; entry.name != nullptr && i < entry.name_bytes / sizeof(wchar_t);
                 ++i) {
                const wchar_t letter = entry.name[i];
                name += letter >= 0x20 && letter < 0x7F ? static_cast<char>(letter) : '?';
            }
            processes.emplace(entry.id, Process{std::move(name), entry.cycles});
        }
        if (entry.next == 0) {
            break;
        }
        offset += entry.next;
    }
    return processes;
}

/// Once a second while a game presents: which other processes used the CPU.
void LogProcesses(std::stop_token stop_token) {
    std::mutex mutex;
    std::condition_variable_any wake;
    std::unordered_map<u64, Process> last;
    Cycles last_total{};
    u64 last_takes{};
    const u64 own_id = GetCurrentProcessId();
    while (!stop_token.stop_requested()) {
        {
            std::unique_lock lock{mutex};
            wake.wait_for(lock, stop_token, std::chrono::seconds{1}, [] { return false; });
        }
        const u64 takes = g_takes.load(std::memory_order_relaxed);
        if (stop_token.stop_requested() || std::exchange(last_takes, takes) == takes) {
            last.clear();
            continue;
        }
        const Cycles total = Read();
        std::unordered_map<u64, Process> now = ReadProcesses();
        const double capacity =
            static_cast<double>(total.stamp - last_total.stamp) * total.processors / 100.0;
        if (!last.empty() && capacity > 0.0) {
            std::unordered_map<std::string, u64> by_name;
            u64 own{};
            u64 others{};
            for (const auto& [id, process] : now) {
                const auto before = last.find(id);
                const u64 begin = before != last.end() ? before->second.cycles : 0;
                const u64 used = process.cycles > begin ? process.cycles - begin : 0;
                if (id == own_id) {
                    own = used;
                } else {
                    others += used;
                    by_name[process.name] += used;
                }
            }
            std::vector<std::pair<std::string, u64>> top(by_name.begin(), by_name.end());
            std::sort(top.begin(), top.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            std::string text;
            for (size_t i = 0; i < (std::min)(top.size(), size_t{8}); ++i) {
                const double percent = static_cast<double>(top[i].second) / capacity;
                if (percent < 0.1) {
                    break;
                }
                text += fmt::format("{}{} {:.1f}%", text.empty() ? "" : ", ", top[i].first, percent);
            }
            const double idle = static_cast<double>(total.idle - last_total.idle) / capacity;
            const double own_percent = static_cast<double>(own) / capacity;
            const double other_percent = static_cast<double>(others) / capacity;
            LOG_INFO(Common,
                     "nx2 CPU use: Dozer {:.1f}%, idle {:.1f}%, other processes {:.1f}% ({}), "
                     "interrupts and ended processes {:.1f}%",
                     own_percent, idle, other_percent, text,
                     100.0 - own_percent - idle - other_percent);
        }
        last = std::move(now);
        last_total = total;
    }
}
#endif

} // Anonymous namespace

void Register([[maybe_unused]] Thread thread) {
#ifdef NX2_CPU_LOAD_CYCLES
    if (!Nx2SlowFrame::Enabled()) {
        return;
    }
    HANDLE handle{};
    if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &handle,
                        THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0)) {
        // One per GPU thread and game: a replaced handle is left open, Take may be reading it.
        g_threads[static_cast<size_t>(thread)].store(handle, std::memory_order_release);
    }
    static const std::jthread process_log{LogProcesses};
#endif
}

void SetCore([[maybe_unused]] Thread thread, [[maybe_unused]] u64 logicals) {
#ifdef NX2_CPU_LOAD_CYCLES
    if (const size_t core = static_cast<size_t>(thread); core < g_cores.size()) {
        g_cores[core].store(logicals, std::memory_order_relaxed);
    }
#endif
}

void Probe() {
    g_probe_due.store(false, std::memory_order_relaxed);
    const s64 start = Nx2SlowFrame::NowNs();
    u64 value = static_cast<u64>(start);
    for (u32 i = 0; i < 6000; ++i) {
        value = value * 0x5851F42D4C957F2DULL + 0x14057B7EF767814FULL;
    }
    static std::atomic<u64> sink{};
    sink.store(value, std::memory_order_relaxed);
    const s64 clock_end = Nx2SlowFrame::NowNs();
    // Each line holds the index of the next, in an order the prefetchers do not follow.
    struct alignas(64) Line {
        u32 next;
    };
    static constexpr u32 NumLines = 512;
    static const auto lines = [] {
        std::array<Line, NumLines> result{};
        for (u32 i = 0; i < NumLines; ++i) {
            result[i].next = (i * 253 + 91) % NumLines;
        }
        return result;
    }();
    u32 line = 0;
    for (u32 i = 0; i < NumLines; ++i) {
        line = lines[line].next;
    }
    sink.store(line, std::memory_order_relaxed);
    const s64 cache_end = Nx2SlowFrame::NowNs();
    g_clock_ns.store(static_cast<u64>(clock_end - start), std::memory_order_relaxed);
    g_cache_ns.store(static_cast<u64>(cache_end - clock_end), std::memory_order_relaxed);
}

bool ReadCoreTimes([[maybe_unused]] CoreTimes& times) {
#ifdef NX2_CPU_LOAD_CYCLES
    std::array<ULONG64, 64> idle{};
    ULONG bytes = static_cast<ULONG>(sizeof(idle));
    ULONG64 thread{};
    if (!QueryIdleProcessorCycleTime(&bytes, idle.data()) ||
        !QueryThreadCycleTime(GetCurrentThread(), &thread)) {
        return false;
    }
    for (size_t i = 0; i < idle.size(); ++i) {
        times.idle[i] = idle[i];
    }
    times.thread = thread;
    times.stamp = ReadTimeStampCounter();
    return true;
#else
    return false;
#endif
}

Frame Take() {
    Frame frame{};
#ifdef NX2_CPU_LOAD_CYCLES
    static Cycles last{};
    g_takes.fetch_add(1, std::memory_order_relaxed);
    const Cycles now = Read();
    if (last.wall_ns != 0 && now.wall_ns > last.wall_ns && now.stamp > last.stamp) {
        frame.wall_ms = static_cast<double>(now.wall_ns - last.wall_ns) / 1e6;
        // Windows counts these in time stamp counter cycles.
        const double cycles_per_ms = static_cast<double>(now.stamp - last.stamp) / frame.wall_ms;
        const auto ms = [cycles_per_ms](u64 end, u64 begin) {
            return end > begin && begin != 0 ? static_cast<double>(end - begin) / cycles_per_ms
                                             : 0.0;
        };
        frame.process_ms = ms(now.process, last.process);
        frame.capacity_ms = frame.wall_ms * now.processors;
        const double other = frame.capacity_ms - ms(now.idle, last.idle) - frame.process_ms;
        frame.other_ms = other > 0.0 ? other : 0.0;
        frame.front_ms = ms(now.front, last.front);
        frame.back_ms = ms(now.back, last.back);
        const auto core_other = [&](size_t core, double thread_ms) {
            if (now.cores[core] == 0 || now.cores[core] != last.cores[core]) {
                return 0.0;
            }
            const double busy = frame.wall_ms * std::popcount(now.cores[core]) -
                                ms(now.core_idle[core], last.core_idle[core]);
            return (std::max)(busy - thread_ms, 0.0);
        };
        frame.front_core_other_ms = core_other(0, frame.front_ms);
        frame.back_core_other_ms = core_other(1, frame.back_ms);
    }
    last = now;
#endif
    frame.clock_us = static_cast<double>(g_clock_ns.load(std::memory_order_relaxed)) / 1e3;
    frame.cache_us = static_cast<double>(g_cache_ns.load(std::memory_order_relaxed)) / 1e3;
    g_probe_due.store(true, std::memory_order_relaxed);
    return frame;
}

} // namespace Common::Nx2CpuLoad
