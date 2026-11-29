// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// EDEN_NX2_GUEST_PROFILE=1: every emulated core is halted about once per
// EDEN_NX2_GUEST_PROFILE_US (default 1000) while it runs guest code, and the guest PC, LR and
// frame-pointer chain are recorded. Every 10 s: the threads sampled most, their hottest code
// (self) and the functions they spend most time under (callers), and the instruction words of the
// hottest code. Logging only.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

namespace Kernel::Nx2GuestProfile {

inline bool On() {
    static const bool on = [] {
        const char* v = std::getenv("EDEN_NX2_GUEST_PROFILE");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

inline std::chrono::microseconds Interval() {
    static const long long us = [] {
        const char* v = std::getenv("EDEN_NX2_GUEST_PROFILE_US");
        const long long value = v != nullptr ? std::strtoll(v, nullptr, 10) : 0;
        return value >= 100 ? value : 1000LL;
    }();
    return std::chrono::microseconds{us};
}

inline constexpr size_t MaxFrames = 10;

class Profile {
public:
    static Profile& Get() {
        static Profile profile;
        return profile;
    }

    /// `frames`: return addresses, innermost first. `name` is called once per thread. `modules`
    /// (base -> name) and `read32` are used only when the window is logged.
    /// `host_code(pc)`: this core's compiled host code for the block at pc (used when logging).
    template <typename NameFunc, typename ModulesFunc, typename ReadFunc, typename HostFunc>
    void Note(u64 id, u64 pc, const std::array<u64, MaxFrames>& frames, size_t depth,
              const NameFunc& name, const ModulesFunc& modules, const ReadFunc& read32,
              const HostFunc& host_code) {
        std::scoped_lock lk{mutex};
        Thread& thread = threads[id];
        if (thread.name.empty()) {
            thread.name = name();
        }
        ++thread.samples;
        ++total;
        ++thread.self[pc];
        ++self_all[pc];
        std::array<u64, MaxFrames + 1> seen{};
        size_t seen_count = 0;
        seen[seen_count++] = pc;
        for (size_t i = 0; i < depth; ++i) {
            const u64 address = frames[i];
            if (std::find(seen.begin(), seen.begin() + seen_count, address) !=
                seen.begin() + seen_count) {
                continue;
            }
            seen[seen_count++] = address;
            ++thread.callers[address];
        }
        const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
        if (window_start == 0) {
            window_start = now;
        } else if (now - window_start >= 10'000'000'000LL) {
            Log(static_cast<double>(now - window_start) / 1e9, modules(), read32, host_code);
            window_start = now;
        }
    }

private:
    struct Thread {
        std::string name;
        u64 samples{};
        std::unordered_map<u64, u32> self;
        std::unordered_map<u64, u32> callers;
    };

    static std::string Where(const std::map<u64, std::string>& modules, u64 address) {
        auto it = modules.upper_bound(address);
        if (it == modules.begin()) {
            return fmt::format("{:#x}", address);
        }
        --it;
        return fmt::format("{}+{:#x}", it->second, address - it->first);
    }

    static std::vector<std::pair<u64, u32>> Top(const std::unordered_map<u64, u32>& counts,
                                                size_t count) {
        std::vector<std::pair<u64, u32>> top(counts.begin(), counts.end());
        const size_t keep = (std::min)(count, top.size());
        std::partial_sort(top.begin(), top.begin() + keep, top.end(),
                          [](const auto& a, const auto& b) { return a.second > b.second; });
        top.resize(keep);
        return top;
    }

    template <typename ReadFunc, typename HostFunc>
    void Log(double seconds, const std::map<u64, std::string>& modules, const ReadFunc& read32,
             const HostFunc& host_code) {
        std::vector<std::pair<u64, const Thread*>> order;
        for (const auto& [id, thread] : threads) {
            order.emplace_back(id, &thread);
        }
        std::ranges::sort(order, [](const auto& a, const auto& b) {
            return a.second->samples > b.second->samples;
        });
        const double all = static_cast<double>((std::max<u64>)(total, 1));
        std::string by_thread;
        for (size_t i = 0; i < order.size() && i < 10; ++i) {
            by_thread += fmt::format("{}{} t{} {:.1f}%", i == 0 ? "" : ", ", order[i].second->name,
                                     order[i].first,
                                     100.0 * static_cast<double>(order[i].second->samples) / all);
        }
        LOG_INFO(Kernel, "Guest profile in {:.1f} s (EDEN_NX2_GUEST_PROFILE): {} samples ({:.0f}/s) "
                 "| by thread: {}",
                 seconds, total, static_cast<double>(total) / seconds,
                 by_thread.empty() ? "none" : by_thread);
        for (size_t i = 0; i < order.size() && i < 6; ++i) {
            const Thread& thread = *order[i].second;
            const double samples = static_cast<double>((std::max<u64>)(thread.samples, 1));
            std::string self;
            for (const auto& [address, count] : Top(thread.self, 12)) {
                self += fmt::format("{}{} {:.1f}%", self.empty() ? "" : ", ",
                                    Where(modules, address),
                                    100.0 * static_cast<double>(count) / samples);
            }
            std::string callers;
            for (const auto& [address, count] : Top(thread.callers, 12)) {
                callers += fmt::format("{}{} {:.1f}%", callers.empty() ? "" : ", ",
                                       Where(modules, address),
                                       100.0 * static_cast<double>(count) / samples);
            }
            LOG_INFO(Kernel,
                     "Guest profile of {} t{} ({} samples; % of the thread): self: {} | under "
                     "(return addresses on the stack): {}",
                     thread.name, order[i].first, thread.samples, self.empty() ? "-" : self,
                     callers.empty() ? "-" : callers);
        }
        for (const auto& [address, count] : Top(self_all, 10)) {
            std::string words;
            for (u64 offset = 0; offset < 32 * 4; offset += 4) {
                words += fmt::format("{}{:08x}", offset == 0 ? "" : " ", read32(address + offset));
            }
            const std::vector<u8> host = host_code(address);
            LOG_INFO(Kernel,
                     "Guest code at {} ({:#x}, {:.1f}% of all samples; host block {} bytes), 32 "
                     "words: {}",
                     Where(modules, address), address, 100.0 * static_cast<double>(count) / all,
                     host.size(), words);
            // Each block's host code once per run, up to MaxHostDumps blocks.
            if (host.empty() || dumped.size() >= MaxHostDumps || !dumped.insert(address).second) {
                continue;
            }
            const size_t bytes = (std::min<size_t>)(host.size(), 4096);
            std::string hex;
            hex.reserve(bytes * 2);
            for (size_t i = 0; i < bytes; ++i) {
                hex += fmt::format("{:02x}", host[i]);
            }
            std::string guest;
            for (u64 offset = 0; offset < 128 * 4; offset += 4) {
                guest += fmt::format("{:08x}", read32(address + offset));
            }
            LOG_INFO(Kernel, "Host code for {} ({} of {} bytes): {} | guest words from there: {}",
                     Where(modules, address), bytes, host.size(), hex, guest);
        }
        threads.clear();
        self_all.clear();
        total = 0;
    }

    static constexpr size_t MaxHostDumps = 40;

    std::mutex mutex;
    std::unordered_set<u64> dumped;
    std::unordered_map<u64, Thread> threads;
    std::unordered_map<u64, u32> self_all;
    u64 total{};
    s64 window_start{};
};

} // namespace Kernel::Nx2GuestProfile
