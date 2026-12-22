// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>

#if defined(_WIN32) && defined(ARCHITECTURE_x86_64)
#define NX2_CPU_LOAD_CYCLES
#include <windows.h>
#endif

#include "common/nx2_cpu_load.h"
#include "common/nx2_slow_frame.h"

namespace Common::Nx2CpuLoad {

namespace {

std::atomic<u64> g_clock_ns{};
std::atomic<u64> g_cache_ns{};

#ifdef NX2_CPU_LOAD_CYCLES
std::array<std::atomic<HANDLE>, static_cast<size_t>(Thread::Count)> g_threads{};

struct Cycles {
    s64 wall_ns{};
    u64 stamp{};
    u64 process{};
    u64 idle{};
    u64 front{};
    u64 back{};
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
        for (u32 i = 0; i < now.processors; ++i) {
            now.idle += idle[i];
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

Frame Take() {
    Frame frame{};
#ifdef NX2_CPU_LOAD_CYCLES
    static Cycles last{};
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
    }
    last = now;
#endif
    frame.clock_us = static_cast<double>(g_clock_ns.load(std::memory_order_relaxed)) / 1e3;
    frame.cache_us = static_cast<double>(g_cache_ns.load(std::memory_order_relaxed)) / 1e3;
    g_probe_due.store(true, std::memory_order_relaxed);
    return frame;
}

} // namespace Common::Nx2CpuLoad
