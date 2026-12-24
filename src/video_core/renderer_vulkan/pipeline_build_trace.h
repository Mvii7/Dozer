// SPDX-FileCopyrightText: Copyright 2026 Dozer Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>

#include <fmt/format.h>

#include "common/common_types.h"

namespace Vulkan {

/// EDEN_NX2_PIPELINE_NO_OPT=<shader hash>,...: pipelines using one of these shaders are built with
/// driver optimisation off, to get past a driver compiler crash. Hashes are 16 hex digits.
inline bool IsDriverOptimizationDisabled(std::span<const u64> stage_hashes) {
    static const std::string list = [] {
        const char* const value = std::getenv("EDEN_NX2_PIPELINE_NO_OPT");
        return std::string{value != nullptr ? value : ""};
    }();
    return !list.empty() && std::ranges::any_of(stage_hashes, [](u64 hash) {
        return hash != 0 && list.find(fmt::format("{:016x}", hash)) != std::string::npos;
    });
}

/// EDEN_NX2_PIPELINE_BUILD_TRACE=<file>: a flushed line before and after each driver build of a
/// guest pipeline, so a BEGIN without an END names shaders the driver was building when it died.
/// EDEN_NX2_PIPELINE_BUILD_SERIAL=1: these builds run one at a time, so only one can be unfinished.
class PipelineBuildTrace {
public:
    explicit PipelineBuildTrace(const char* kind_, u64 hash_, std::span<const u64> stages_ = {})
        : kind{kind_}, hash{hash_}, stages{stages_} {
        static const bool serial = [] {
            const char* const value = std::getenv("EDEN_NX2_PIPELINE_BUILD_SERIAL");
            return value != nullptr && value[0] == '1';
        }();
        if (serial) {
            static std::mutex build_mutex;
            serial_lock = std::unique_lock{build_mutex};
        }
        begin = std::chrono::steady_clock::now();
        Write("BEGIN");
    }

    ~PipelineBuildTrace() {
        Write("END");
    }

    PipelineBuildTrace(const PipelineBuildTrace&) = delete;
    PipelineBuildTrace& operator=(const PipelineBuildTrace&) = delete;

private:
    void Write(const char* phase) const {
        static std::FILE* const file = [] {
            const char* const path = std::getenv("EDEN_NX2_PIPELINE_BUILD_TRACE");
            return path != nullptr && *path != '\0' ? std::fopen(path, "a") : nullptr;
        }();
        if (file == nullptr) {
            return;
        }
        static std::mutex mutex;
        std::scoped_lock lock{mutex};
        const std::chrono::duration<double, std::milli> elapsed{std::chrono::steady_clock::now() -
                                                               begin};
        std::fprintf(file, "%s %s pipeline=%016llx thread=%zu ms=%.1f", phase, kind,
                     static_cast<unsigned long long>(hash),
                     std::hash<std::thread::id>{}(std::this_thread::get_id()), elapsed.count());
        for (size_t stage = 0; stage < stages.size(); ++stage) {
            if (stages[stage] != 0) {
                std::fprintf(file, " s%zu:%016llx", stage,
                             static_cast<unsigned long long>(stages[stage]));
            }
        }
        std::fputc('\n', file);
        std::fflush(file);
    }

    const char* kind;
    u64 hash;
    std::span<const u64> stages;
    std::chrono::steady_clock::time_point begin;
    std::unique_lock<std::mutex> serial_lock;
};

} // namespace Vulkan
