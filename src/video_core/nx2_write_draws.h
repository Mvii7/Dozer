// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <iterator>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_switch.h"

namespace VideoCommon {

/// EDEN_NX2_WRITE_DRAWS=1 (diagnostic, off): the draws whose shaders write storage buffers, by
/// pipeline, and how many indirect draws read their record or indices from what those wrote.
/// Every 10 s the busiest pipelines are logged, each program's code once. The thread that sets
/// draws up only.
class Nx2WriteDraws {
public:
    static constexpr size_t MaxProgramBytes = 4096;

    [[nodiscard]] static bool Enabled() {
        static Common::Nx2Switch::Cache<bool> cache;
        return cache.Get([] { return Common::Nx2SwitchMode("EDEN_NX2_WRITE_DRAWS", 0) != 0; });
    }

    struct Draw {
        u64 vertex_hash;
        u64 fragment_hash;
        u64 vertex_program; ///< GPU addresses
        u64 fragment_program;
        u32 vertices; ///< 0 for an indirect draw
        u32 instances;
        u8 topology;
        bool indexed;
        bool indirect;
        bool rasterizes;
        bool writes_color;
        bool writes_depth;
        bool tests_depth;
    };

    void NoteWritten(u64 begin, u64 size) {
        ranges.push_back({begin, size});
    }

    /// The draw whose ranges NoteWritten was given.
    void NoteDraw(const void* pipeline, const Draw& draw) {
        if (ranges.empty()) {
            return;
        }
        Kind& kind = kinds[pipeline];
        kind.last = draw;
        ++kind.draws;
        kind.vertices += u64{draw.vertices} * draw.instances;
        for (size_t i = 0; i < ranges.size(); ++i) {
            const Range range = ranges[i];
            if (written.size() >= MaxRanges) {
                written.clear();
            }
            u64& end = written[range.begin];
            end = (std::max)(end, range.begin + range.size);
            if (i < kind.sizes.size()) {
                Sizes& sizes = kind.sizes[i];
                sizes.lowest = (std::min)(sizes.lowest, range.size);
                sizes.highest = (std::max)(sizes.highest, range.size);
                sizes.same_page += (range.begin >> 12) == (sizes.last_begin >> 12);
                sizes.last_begin = range.begin;
                sizes.used = true;
            }
        }
        ranges.clear();
    }

    void NoteIndirect(u64 record, u64 indices) {
        ++indirect_draws;
        records_written += IsWritten(record);
        indices_written += IsWritten(indices);
    }

    /// Logs when 10 s have passed. read(address, bytes) reads guest GPU memory.
    template <typename Read>
    void MaybeReport(Read&& read) {
        if ((++calls & 1023) != 0) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - since).count();
        const auto rate = [seconds](u64 count) { return static_cast<double>(count) / seconds; };
        if (seconds < 10.0) {
            return;
        }
        since = now;
        LOG_INFO(HW_GPU,
                 "nx2 write draws: {:.0f} indirect draws/s, record written by such a draw {:.0f}/s, "
                 "indices {:.0f}/s; {} pipelines",
                 rate(indirect_draws), rate(records_written), rate(indices_written),
                 kinds.size());
        std::vector<const Kind*> busiest;
        for (const auto& [pipeline, kind] : kinds) {
            busiest.push_back(&kind);
        }
        std::ranges::sort(busiest, [](const Kind* a, const Kind* b) { return a->draws > b->draws; });
        busiest.resize((std::min)(busiest.size(), size_t{4}));
        for (const Kind* const kind : busiest) {
            const Draw& last = kind->last;
            std::string sizes;
            for (const Sizes& size : kind->sizes) {
                if (size.used) {
                    sizes += fmt::format(" [{:#x}..{:#x} bytes, {:.0f}% on the last one's page]",
                                         size.lowest, size.highest,
                                         100.0 * static_cast<double>(size.same_page) /
                                             static_cast<double>(kind->draws));
                }
            }
            LOG_INFO(HW_GPU,
                     "nx2 write draws: {:.0f}/s vs {:016x} fs {:016x}, {:.1f} vertices a draw, "
                     "last: topology {} indexed {} indirect {} vertices {} instances {} rasterizes "
                     "{} color {} depth write {} test {}; writes{}",
                     rate(kind->draws), last.vertex_hash, last.fragment_hash,
                     static_cast<double>(kind->vertices) / static_cast<double>(kind->draws),
                     last.topology, last.indexed, last.indirect, last.vertices, last.instances,
                     last.rasterizes, last.writes_color, last.writes_depth, last.tests_depth, sizes);
            LogProgram("vs", last.vertex_hash, last.vertex_program, read);
            LogProgram("fs", last.fragment_hash, last.fragment_program, read);
        }
        kinds.clear();
        written.clear();
        indirect_draws = records_written = indices_written = 0;
    }

    /// Bytes of a native program (16 to an instruction) up to two NOPs or empty ones in a row.
    [[nodiscard]] static size_t ProgramSize(std::span<const u32> words) {
        constexpr size_t Step = 4;
        const auto idle = [&](size_t at) {
            return (words[at] & 0xfff) == 0x918 || (words[at] == 0 && words[at + 1] == 0);
        };
        size_t at = 0;
        for (; at + 2 * Step <= words.size(); at += Step) {
            if (idle(at) && idle(at + Step)) {
                return at * sizeof(u32);
            }
        }
        return words.size_bytes();
    }

private:
    static constexpr size_t MaxRanges = 65536;
    static constexpr size_t MaxPrograms = 16;

    struct Range {
        u64 begin;
        u64 size;
    };
    struct Sizes {
        u64 lowest{~u64{0}};
        u64 highest{};
        u64 last_begin{};
        u64 same_page{};
        bool used{};
    };
    struct Kind {
        Draw last{};
        u64 draws{};
        u64 vertices{};
        std::array<Sizes, 4> sizes{};
    };

    [[nodiscard]] bool IsWritten(u64 address) const {
        const auto next = written.upper_bound(address);
        return address != 0 && next != written.begin() && address < std::prev(next)->second;
    }

    template <typename Read>
    void LogProgram(const char* stage, u64 hash, u64 address, Read&& read) {
        if (hash == 0 || address == 0 || logged_programs.size() >= MaxPrograms ||
            std::ranges::find(logged_programs, hash) != logged_programs.end()) {
            return;
        }
        logged_programs.push_back(hash);
        std::array<u32, MaxProgramBytes / sizeof(u32)> words{};
        read(address, std::span<u32>{words});
        const size_t count = ProgramSize(words) / sizeof(u32);
        for (size_t line = 0; line < count; line += 32) {
            std::string text;
            for (size_t i = line; i < (std::min)(count, line + 32); ++i) {
                text += fmt::format("{:08x} ", words[i]);
            }
            LOG_INFO(HW_GPU, "nx2 write draws: code {} {:016x} +{:#x}: {}", stage, hash,
                     line * sizeof(u32), text);
        }
    }

    std::vector<Range> ranges;
    std::unordered_map<const void*, Kind> kinds;
    std::map<u64, u64> written; ///< Begin and end of what the draws since the last report wrote
    std::vector<u64> logged_programs;
    u64 indirect_draws{};
    u64 records_written{};
    u64 indices_written{};
    u64 calls{};
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
};

} // namespace VideoCommon
