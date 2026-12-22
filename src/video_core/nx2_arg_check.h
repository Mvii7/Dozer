// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <bit>
#include <cstdlib>
#include <mutex>
#include <span>

#include <fmt/ranges.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/cache_types.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"

/// EDEN_NX2_ARG_CHECK=1 (diagnostic): logs dispatch grids and draw records used before the queued
/// work that writes them ran. Nothing waits or flushes for it, so it does not hide such a race.
namespace VideoCommon::Nx2ArgCheck {

inline constexpr std::size_t MaxWords = 64;
inline constexpr u32 MaxLogs = 64;

[[nodiscard]] inline bool Enabled() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_ARG_CHECK");
        const bool on = value != nullptr && value[0] == '1';
        if (on) {
            LOG_INFO(HW_GPU, "nx2 arg check: on");
        }
        return on;
    }();
    return enabled;
}

[[nodiscard]] inline u64 Hash(std::span<const u32> words) noexcept {
    u64 hash = 0xcbf29ce484222325ULL;
    for (const u32 word : words) {
        hash = (hash ^ word) * 0x100000001b3ULL;
    }
    return hash;
}

/// The compute argument blocks the front read last, to find where a dropped dispatch's grid came
/// from.
class ComputeBlocks {
public:
    static ComputeBlocks& Get() {
        static ComputeBlocks instance;
        return instance;
    }

    void Note(GPUVAddr address, u32 method, bool submitted, bool pending,
              std::span<const u32> words) {
        std::scoped_lock lock{mutex};
        Block& block = blocks[count++ % blocks.size()];
        block = Block{.address = address, .method = method, .submitted = submitted,
                      .pending = pending};
        block.used = static_cast<u32>((std::min)(words.size(), block.words.size()));
        std::copy_n(words.begin(), block.used, block.words.begin());
    }

    void ReportGrid(u32 grid_x) {
        std::scoped_lock lock{mutex};
        const u64 held = (std::min)(count, static_cast<u64>(blocks.size()));
        for (u64 back = 1; back <= held; ++back) {
            const Block& block = blocks[(count - back) % blocks.size()];
            const auto end = block.words.begin() + block.used;
            if (std::find(block.words.begin(), end, grid_x) == end) {
                continue;
            }
            LOG_WARNING(HW_GPU,
                        "nx2 arg check: that grid was read at {:#x} for compute method {:#x}, {} "
                        "blocks ago, from {}, work still queued then: {}",
                        block.address, block.method, back,
                        block.submitted ? "the words as submitted" : "memory", block.pending);
            return;
        }
        LOG_WARNING(HW_GPU, "nx2 arg check: that grid is in none of the last {} compute blocks",
                    held);
    }

private:
    struct Block {
        GPUVAddr address{};
        u32 method{};
        u32 used{};
        bool submitted{};
        bool pending{};
        std::array<u32, 16> words{};
    };
    std::mutex mutex;
    std::array<Block, 4096> blocks{};
    u64 count{};
};

/// Back only: whether the buffer cache holds newer bytes there than guest memory.
[[nodiscard]] inline bool HoldsNewerGpuData(const Tegra::MemoryManager& memory, GPUVAddr address,
                                            std::size_t size) {
    for (GPUVAddr page = address & ~GPUVAddr{0xfff}; page < address + size; page += 0x1000) {
        if (const auto device = memory.GpuToCpuAddress(page);
            device && Tegra::Nx2IsGpuWritten(*device)) {
            return memory.IsMemoryDirty(address, size, CacheType::BufferCache);
        }
    }
    return false;
}

/// Back, at the point of the stream where the front used `count` words at `address` without
/// waiting: whether the work queued before them wrote them.
inline void CheckArguments(const Tegra::MemoryManager& memory, GPUVAddr address, u32 count,
                           u64 used_hash, u32 method, bool compute) {
    static std::atomic<u64> checked{};
    static std::atomic<u64> gpu_newer{};
    static std::atomic<u64> memory_newer{};
    const u64 number = checked.fetch_add(1, std::memory_order_relaxed) + 1;

    std::array<u32, MaxWords> words{};
    const std::size_t used = (std::min)(static_cast<std::size_t>(count), MaxWords);
    memory.ReadBlockUnsafe(address, words.data(), used * sizeof(u32));
    const std::span<const u32> now{words.data(), used};
    const bool gpu = HoldsNewerGpuData(memory, address, used * sizeof(u32));
    const bool changed = Hash(now) != used_hash;
    if (gpu || changed) {
        const u64 found = (gpu ? gpu_newer : memory_newer).fetch_add(1, std::memory_order_relaxed);
        if (found < MaxLogs) {
            LOG_WARNING(HW_GPU,
                        "nx2 arg check: {} arguments at {:#x} ({} words, method {:#x}) used too "
                        "early: {}; "
                        "memory now {:08x}",
                        compute ? "compute" : "draw", address, count, method,
                        gpu ? "the GPU's newer ones are not in memory" : "memory changed since",
                        fmt::join(now.first((std::min)(used, std::size_t{8})), " "));
        }
    }
    if ((number & 0xffff) == 0 || std::has_single_bit(number)) {
        LOG_INFO(HW_GPU,
                 "nx2 arg check: {} blocks read without waiting, {} had newer GPU data, {} "
                 "changed in memory",
                 number, gpu_newer.load(std::memory_order_relaxed),
                 memory_newer.load(std::memory_order_relaxed));
    }
}

/// Back: a launch descriptor read from guest memory while the GPU holds newer words of it.
inline void CheckDescriptor(const Tegra::MemoryManager& memory, GPUVAddr address,
                            std::span<const u32, 64> descriptor) {
    if (!HoldsNewerGpuData(memory, address, descriptor.size_bytes())) {
        return;
    }
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < MaxLogs) {
        LOG_WARNING(HW_GPU,
                    "nx2 arg check: descriptor {:#x} read while the GPU holds newer words, grid "
                    "in memory {}x{}x{}",
                    address, descriptor[12], descriptor[13] & 0xffff, descriptor[14] & 0xffff);
    }
}

} // namespace VideoCommon::Nx2ArgCheck
