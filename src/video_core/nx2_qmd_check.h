// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "common/nx2_page_trail.h"
#include "common/nx2_switch.h"
#include "video_core/memory_manager.h"

// EDEN_NX2_QMD_CHECK=1 (diagnostic): whether the 256 bytes that describe a compute job (its QMD) or
// its constants change in guest memory while the job is read, while it is run or shortly after.
// Only logs.
namespace Tegra::Nx2QmdCheck {

using Words = std::array<u32, 64>;

[[nodiscard]] inline bool Enabled() {
    static const bool enabled = Common::Nx2SwitchMode("EDEN_NX2_QMD_CHECK", 0) != 0;
    return enabled;
}

/// A few lines a second, not a total: the lines from when the picture breaks must not be lost.
class LineLimit {
public:
    [[nodiscard]] bool Take(u64 now_us) {
        if (now_us - window_us >= 1'000'000) {
            window_us = now_us;
            lines = 0;
        }
        return lines++ < 4;
    }

private:
    u64 window_us{};
    u32 lines{};
};

/// The words that differ, the first six of them as "[24] 0x0 -> 0xd0".
[[nodiscard]] inline std::string Differences(const u8* before, const u8* after, size_t size) {
    std::string text;
    u32 found = 0;
    for (size_t offset = 0; offset + sizeof(u32) <= size; offset += sizeof(u32)) {
        u32 old_word;
        u32 new_word;
        std::memcpy(&old_word, before + offset, sizeof(u32));
        std::memcpy(&new_word, after + offset, sizeof(u32));
        if (old_word != new_word && ++found <= 6) {
            text += fmt::format("{}[{}] {:#x} -> {:#x}", text.empty() ? "" : ", ",
                                offset / sizeof(u32), old_word, new_word);
        }
    }
    return fmt::format("{} words, {}", found, text);
}

/// The front's read of a QMD. It runs nothing from it, it only learns which semaphores the job
/// will release.
inline void CheckFrontRead(const MemoryManager& memory, GPUVAddr address, const Words& read) {
    Words again;
    memory.ReadBlockUnsafe(address, again.data(), sizeof(again));
    if (again == read) {
        return;
    }
    static thread_local LineLimit limit;
    static thread_local u64 changed{};
    ++changed;
    if (limit.Take(Common::Nx2PageTrail::Detail::NowUs())) {
        LOG_WARNING(HW_GPU, "Compute job check: front read {:#x} while it changed ({} so far): {}",
                    address, changed,
                    Differences(reinterpret_cast<const u8*>(read.data()),
                                reinterpret_cast<const u8*>(again.data()), sizeof(Words)));
    }
}

/// The jobs of the thread that runs the compute engine's commands.
class JobChecker {
public:
    [[nodiscard]] static JobChecker& Get() {
        static thread_local JobChecker checker;
        return checker;
    }

    /// `read` was just read from guest memory, or is an inline QMD's (`from_memory` false).
    void NoteRead(const MemoryManager& memory, GPUVAddr address, const Words& read,
                  bool from_memory) {
        const u64 now = Common::Nx2PageTrail::Detail::NowUs();
        CheckRecent(now, address);
        job.address = address;
        job.pieces = 0;
        torn = false;
        if (!AddPiece(memory, address, sizeof(Words), -1) || !from_memory) {
            return;
        }
        const Piece& piece = job.piece[0];
        if (std::memcmp(piece.bytes.data(), read.data(), sizeof(Words)) == 0) {
            return;
        }
        torn = true;
        ++stats.torn;
        if (limits[0].Take(now)) {
            LOG_WARNING(HW_GPU,
                        "Compute job check: {:#x} changed while it was read: {}; last writers: {}",
                        address,
                        Differences(reinterpret_cast<const u8*>(read.data()), piece.bytes.data(),
                                    sizeof(Words)),
                        Common::Nx2PageTrail::Describe(piece.host));
        }
    }

    /// The job read last is about to be run from `qmd`.
    void BeginRun(const MemoryManager& memory, const Words& qmd) {
        job.program = (u64{qmd[49] & 0x1ffff} << 32) | qmd[48];
        job.grid = {qmd[12], qmd[13] & 0xffff, qmd[14] & 0xffff};
        for (u32 slot = 0; slot < 8; ++slot) {
            if (((qmd[20] >> slot) & 1) != 0) {
                const u32 high = qmd[33 + slot * 2];
                AddPiece(memory, (GPUVAddr{high & 0xff} << 32) | qmd[32 + slot * 2],
                         size_t{(high >> 19) & 0x1fff} << 4, static_cast<s32>(slot));
            }
        }
        ++stats.run;
        if (torn) {
            ++stats.torn_run;
            if (limits[1].Take(Common::Nx2PageTrail::Detail::NowUs())) {
                LOG_WARNING(HW_GPU,
                            "Compute job check: {:#x} is run from words that were changing, "
                            "program {:#x}, grid {}x{}x{}",
                            job.address, job.program, job.grid[0], job.grid[1], job.grid[2]);
            }
        }
    }

    void EndRun() {
        const u64 now = Common::Nx2PageTrail::Detail::NowUs();
        stats.during += Compare(job, now, "while it was run", limits[2]);
        job.run_us = now;
        if (recent.size() < MaxRecent) {
            recent.push_back(job);
        } else {
            recent[next_recent] = job;
            next_recent = (next_recent + 1) % MaxRecent;
        }
        if (now - summary_us >= 30'000'000) {
            summary_us = now;
            LOG_INFO(HW_GPU,
                     "Compute job check: {} jobs run; {} read while changing, {} of them run; {} "
                     "changed while run, {} in the {}-{} ms after; {} times by the GPU engines",
                     stats.run, stats.torn, stats.torn_run, stats.during, stats.after,
                     MinAgeUs / 1000, MaxAgeUs / 1000, stats.engine);
        }
    }

private:
    static constexpr size_t MaxPieceBytes = 512;
    static constexpr size_t MaxRecent = 256;
    static constexpr size_t PageBytes = 0x1000;
    /// A game reuses a job's memory once the job is done, a frame later or more.
    static constexpr u64 MinAgeUs = 1'000;
    static constexpr u64 MaxAgeUs = 4'000;

    struct Piece {
        const u8* host{};
        GPUVAddr address{};
        size_t size{};
        s32 slot{}; ///< Constant buffer slot, -1: the QMD
        std::array<u8, MaxPieceBytes> bytes{};
    };

    struct Job {
        GPUVAddr address{};
        u64 program{};
        std::array<u32, 3> grid{};
        u64 run_us{}; ///< 0: checked already
        size_t pieces{};
        std::array<Piece, 9> piece{};
    };

    bool AddPiece(const MemoryManager& memory, GPUVAddr address, size_t size, s32 slot) {
        size = (std::min)({size, MaxPieceBytes, PageBytes - static_cast<size_t>(address % PageBytes)});
        if (size == 0 || job.pieces == job.piece.size() ||
            !memory.IsFullyMappedRange(address, size)) {
            return false;
        }
        const u8* const host = memory.GetPointer(address);
        if (host == nullptr) {
            return false;
        }
        Piece& piece = job.piece[job.pieces++];
        piece.host = host;
        piece.address = address;
        piece.size = size;
        piece.slot = slot;
        std::memcpy(piece.bytes.data(), host, size);
        return true;
    }

    /// Returns whether a piece of the job changed since it was copied.
    bool Compare(const Job& checked, u64 now, const char* when, LineLimit& limit) {
        bool changed = false;
        for (size_t i = 0; i < checked.pieces; ++i) {
            const Piece& piece = checked.piece[i];
            std::array<u8, MaxPieceBytes> bytes;
            std::memcpy(bytes.data(), piece.host, piece.size);
            if (std::memcmp(bytes.data(), piece.bytes.data(), piece.size) == 0) {
                continue;
            }
            const std::string writers = Common::Nx2PageTrail::Describe(piece.host);
            if (writers.starts_with("engine write")) {
                // In order with the job: the command list's own upload for a later one.
                ++stats.engine;
                continue;
            }
            changed = true;
            if (limit.Take(now)) {
                LOG_WARNING(HW_GPU,
                            "Compute job check: {:#x} (program {:#x}, grid {}x{}x{}): {} at {:#x} "
                            "changed {}: {}; last writers: {}",
                            checked.address, checked.program, checked.grid[0], checked.grid[1],
                            checked.grid[2],
                            piece.slot < 0 ? std::string{"the job itself"}
                                           : fmt::format("constant buffer {}", piece.slot),
                            piece.address, when,
                            Differences(piece.bytes.data(), bytes.data(), piece.size), writers);
            }
        }
        return changed;
    }

    /// Looks again at the jobs run a moment ago, but not at one whose memory `reused` is.
    void CheckRecent(u64 now, GPUVAddr reused) {
        for (Job& old : recent) {
            if (old.run_us == 0) {
                continue;
            }
            const u64 age = now - old.run_us;
            if (old.address != reused && age < MinAgeUs) {
                continue;
            }
            if (old.address != reused && age <= MaxAgeUs) {
                stats.after += Compare(old, now, "shortly after it was run", limits[3]);
            }
            old.run_us = 0;
        }
    }

    Job job;
    bool torn{};
    std::vector<Job> recent;
    size_t next_recent{};
    std::array<LineLimit, 4> limits;
    u64 summary_us{};
    struct {
        u64 run{};
        u64 torn{};
        u64 torn_run{};
        u64 during{};
        u64 after{};
        u64 engine{};
    } stats;
};

} // namespace Tegra::Nx2QmdCheck
