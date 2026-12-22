// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#if defined(_WIN32) && defined(_M_X64)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/thread.h"
#endif

// EDEN_NX2_SAMPLE_LOG=1: samples where the GPU front and back threads run, about once a millisecond,
// and logs the code addresses every two seconds. Unlike EDEN_NX2_GPU_PROFILE nothing is timed on
// the threads themselves. Addresses are relative to the executable: resolve them with its PDB
// (llvm-symbolizer --relative-address). Windows x64 only. dozer-cli has EDEN_NX2_SAMPLE too, which
// writes totals per function to a file.
namespace VideoCommon::Nx2ThreadSampler {

#if defined(_WIN32) && defined(_M_X64)

/// Samples the thread that made it, until destroyed there.
class ThreadSampler {
public:
    explicit ThreadSampler(const char* name_) : name{name_} {
        const char* const value = std::getenv("EDEN_NX2_SAMPLE_LOG");
        if (value == nullptr || value[0] != '1' || !FindCode()) {
            return;
        }
        target = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, GetCurrentThreadId());
        if (target == nullptr) {
            return;
        }
        ULONG_PTR stack_low{};
        GetCurrentThreadStackLimits(&stack_low, &stack_high);
        LOG_INFO(HW_GPU, "GPU samples: {} sampled (EDEN_NX2_SAMPLE_LOG=1)", name);
        worker = std::jthread([this](std::stop_token stop_token) { Run(stop_token); });
    }

    ~ThreadSampler() {
        if (worker.joinable()) {
            worker.request_stop();
            worker.join();
        }
        if (target != nullptr) {
            CloseHandle(target);
        }
    }

    ThreadSampler(const ThreadSampler&) = delete;
    ThreadSampler& operator=(const ThreadSampler&) = delete;

private:
    static constexpr std::chrono::seconds Window{2};
    static constexpr size_t StackWords = 128;
    static constexpr u64 CallerBit = u64{1} << 63;

    bool FindCode() {
        base = reinterpret_cast<u64>(GetModuleHandleW(nullptr));
        const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* const nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        const auto* const sections = IMAGE_FIRST_SECTION(nt);
        for (u32 i = 0; i < nt->FileHeader.NumberOfSections; ++i) {
            if ((sections[i].Characteristics & IMAGE_SCN_MEM_EXECUTE) != 0) {
                code_begin = base + sections[i].VirtualAddress;
                code_end = code_begin + sections[i].Misc.VirtualSize;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool InCode(u64 address) const {
        return address >= code_begin && address < code_end;
    }

    void Run(std::stop_token stop_token) {
        Common::SetCurrentThreadName("GPUSampler");
        Common::SetCurrentThreadPriority(Common::ThreadPriority::VeryHigh);
        auto next_report = std::chrono::steady_clock::now() + Window;
        while (!stop_token.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
            Sample();
            if (std::chrono::steady_clock::now() >= next_report) {
                Report();
                next_report += Window;
            }
        }
    }

    void Sample() {
        CONTEXT context{};
        context.ContextFlags = CONTEXT_CONTROL;
        std::array<u64, StackWords> stack;
        size_t words = 0;
        if (SuspendThread(target) == static_cast<DWORD>(-1)) {
            return;
        }
        // The suspended thread may hold any lock: no allocation and no log until it resumes.
        const bool valid = GetThreadContext(target, &context) != 0;
        if (valid && !InCode(context.Rip) && context.Rsp < stack_high) {
            words = (std::min)(StackWords, static_cast<size_t>((stack_high - context.Rsp) / 8));
            const u64* const source = reinterpret_cast<const u64*>(context.Rsp);
            for (size_t i = 0; i < words; ++i) {
                stack[i] = source[i];
            }
        }
        ResumeThread(target);
        if (!valid) {
            return;
        }
        ++samples;
        if (InCode(context.Rip)) {
            ++counts[context.Rip - base];
            return;
        }
        // In a system library or the driver: the nearest stack word that points into our code,
        // most likely the caller.
        const auto end = stack.begin() + words;
        const auto caller =
            std::find_if(stack.begin(), end, [this](u64 word) { return InCode(word); });
        ++counts[(caller != end ? *caller - base : 0) | CallerBit];
    }

    void Report() {
        std::string line;
        u32 entries = 0;
        const auto flush = [&] {
            if (entries != 0) {
                LOG_INFO(HW_GPU, "GPU samples {} ({} in 2 s):{}", name, samples, line);
            }
            line.clear();
            entries = 0;
        };
        for (const auto& [address, count] : counts) {
            fmt::format_to(std::back_inserter(line), " {}{:x}", (address & CallerBit) != 0 ? "c" : "",
                           address & ~CallerBit);
            if (count != 1) {
                fmt::format_to(std::back_inserter(line), ":{}", count);
            }
            if (++entries == 128) {
                flush();
            }
        }
        flush();
        counts.clear();
        samples = 0;
    }

    const char* name;
    HANDLE target{};
    ULONG_PTR stack_high{};
    u64 base{};
    u64 code_begin{};
    u64 code_end{};
    u32 samples{};
    std::unordered_map<u64, u32> counts;
    std::jthread worker;
};

#else

class ThreadSampler {
public:
    explicit ThreadSampler(const char*) {}
    ~ThreadSampler() {}
};

#endif

} // namespace VideoCommon::Nx2ThreadSampler
