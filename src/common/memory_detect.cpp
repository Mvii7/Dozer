// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#ifdef _WIN32
// clang-format off
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#include <sysinfoapi.h>
// clang-format on
#else
#include <sys/types.h>
#if defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#else
#include <unistd.h>
#endif
#endif

#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/thread.h"

namespace Common {

// Detects the RAM and Swapfile sizes
static MemoryInfo Detect() {
    MemoryInfo mem_info{};

#ifdef _WIN32
    MEMORYSTATUSEX memorystatus;
    memorystatus.dwLength = sizeof(memorystatus);
    GlobalMemoryStatusEx(&memorystatus);
    mem_info.TotalPhysicalMemory = memorystatus.ullTotalPhys;
    mem_info.TotalSwapMemory = memorystatus.ullTotalPageFile - mem_info.TotalPhysicalMemory;
#elif defined(__APPLE__)
    u64 ramsize;
    struct xsw_usage vmusage;
    std::size_t sizeof_ramsize = sizeof(ramsize);
    std::size_t sizeof_vmusage = sizeof(vmusage);
    // hw and vm are defined in sysctl.h
    // https://github.com/apple/darwin-xnu/blob/master/bsd/sys/sysctl.h#L471
    // sysctlbyname(const char *, void *, size_t *, void *, size_t);
    sysctlbyname("hw.memsize", &ramsize, &sizeof_ramsize, nullptr, 0);
    sysctlbyname("vm.swapusage", &vmusage, &sizeof_vmusage, nullptr, 0);
    mem_info.TotalPhysicalMemory = ramsize;
    mem_info.TotalSwapMemory = vmusage.xsu_total;
#elif defined(__FreeBSD__)
    u_long physmem, swap_total;
    std::size_t sizeof_u_long = sizeof(u_long);
    // sysctlbyname(const char *, void *, size_t *, const void *, size_t);
    sysctlbyname("hw.physmem", &physmem, &sizeof_u_long, nullptr, 0);
    sysctlbyname("vm.swap_total", &swap_total, &sizeof_u_long, nullptr, 0);
    mem_info.TotalPhysicalMemory = physmem;
    mem_info.TotalSwapMemory = swap_total;
#elif defined(__linux__)
    struct sysinfo meminfo;
    sysinfo(&meminfo);
    mem_info.TotalPhysicalMemory = meminfo.totalram;
    mem_info.TotalSwapMemory = meminfo.totalswap;
#else
    mem_info.TotalPhysicalMemory = sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGE_SIZE);
    mem_info.TotalSwapMemory = 0;
#endif

    return mem_info;
}

const MemoryInfo& GetMemInfo() {
    static MemoryInfo mem_info = Detect();
    return mem_info;
}

ProcessMemoryUsage GetProcessMemoryUsage() {
    ProcessMemoryUsage usage{};
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(),
                                reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                                sizeof(counters))) {
        usage.working_set = counters.WorkingSetSize;
        usage.private_bytes = counters.PrivateUsage;
    }
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        usage.available_physical = status.ullAvailPhys;
        usage.system_commit = status.ullTotalPageFile - status.ullAvailPageFile;
        usage.system_commit_limit = status.ullTotalPageFile;
    }
#elif defined(__linux__)
    if (std::FILE* file = std::fopen("/proc/self/statm", "r")) {
        unsigned long long size = 0, resident = 0, shared = 0;
        if (std::fscanf(file, "%llu %llu %llu", &size, &resident, &shared) == 3) {
            const u64 page = static_cast<u64>(sysconf(_SC_PAGE_SIZE));
            usage.working_set = resident * page;
            usage.private_bytes = (resident - (std::min)(resident, shared)) * page;
        }
        std::fclose(file);
    }
    struct sysinfo info {};
    if (sysinfo(&info) == 0) {
        usage.available_physical = static_cast<u64>(info.freeram) * info.mem_unit;
    }
#endif
    return usage;
}

void StartMemoryWatch() {
    const char* enabled = std::getenv("EDEN_NX2_MEMORY_WATCH");
    if (enabled == nullptr || enabled[0] != '1') {
        return;
    }
    static std::atomic_bool started{false};
    if (started.exchange(true)) {
        return;
    }
    // Detached: the thread only reads counters, and dies with the process.
    std::thread{[] {
        using namespace std::chrono_literals;
        Common::SetCurrentThreadName("MemoryWatch");
        constexpr u64 Step = u64{128} << 20;
        u64 logged_working_set = 0;
        auto last_log = std::chrono::steady_clock::time_point{};
        while (true) {
            std::this_thread::sleep_for(1s);
            const ProcessMemoryUsage usage = GetProcessMemoryUsage();
            const auto now = std::chrono::steady_clock::now();
            const bool grew = usage.working_set >= logged_working_set + Step;
            if (!grew && now - last_log < 10s) {
                continue;
            }
            logged_working_set = usage.working_set;
            last_log = now;
            LOG_INFO(HW_Memory,
                     "Process memory: resident {} MiB, private {} MiB; host free {} MiB, "
                     "commit {} of {} MiB",
                     usage.working_set >> 20, usage.private_bytes >> 20,
                     usage.available_physical >> 20, usage.system_commit >> 20,
                     usage.system_commit_limit >> 20);
        }
    }}.detach();
}

} // namespace Common
