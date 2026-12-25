// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <cstdlib>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>

#include <fmt/format.h>

#include "common/common_types.h"

// EDEN_NX2_RECORD_DIAG=1 (logging only): for an indirect draw record the front read as garbage,
// where it is, what a second read finds once the back is idle, and when it was last reset.
namespace VideoCommon::Nx2RecordDiag {

inline bool On() {
    static const bool on = [] {
        const char* value = std::getenv("EDEN_NX2_RECORD_DIAG");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

class Resets {
public:
    /// The back: a reset draw cleared these records.
    void Note(std::span<const u64> records) {
        const auto now = std::chrono::steady_clock::now();
        std::scoped_lock lock{mutex};
        ++count;
        for (const u64 record : records) {
            last[record] = {count, now};
        }
    }

    std::string Describe(u64 record) {
        std::scoped_lock lock{mutex};
        const auto it = last.find(record);
        if (it == last.end()) {
            return fmt::format("never reset ({} resets so far)", count);
        }
        const auto age = std::chrono::steady_clock::now() - it->second.time;
        return fmt::format("last reset by #{} of {}, {} ms ago", it->second.number, count,
                           std::chrono::duration_cast<std::chrono::milliseconds>(age).count());
    }

private:
    struct Entry {
        u64 number{};
        std::chrono::steady_clock::time_point time{};
    };
    std::mutex mutex;
    std::unordered_map<u64, Entry> last;
    u64 count{};
};

inline Resets& GetResets() {
    static Resets resets;
    return resets;
}

} // namespace VideoCommon::Nx2RecordDiag
