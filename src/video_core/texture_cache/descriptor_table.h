// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/assert.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

template <typename T, typename Id = u32>
class DescriptorTable {
public:
    [[nodiscard]] static bool DirectPointerEnabled() noexcept {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_DESC_PTR");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    [[nodiscard]] bool Synchronize(GPUVAddr gpu_addr, u32 limit) noexcept {
        bool ret = !(current_gpu_addr == gpu_addr && current_limit == limit);
        if (ret) {
            Refresh(gpu_addr, limit);
        }
        return ret;
    }

    void Invalidate() noexcept {
        std::ranges::fill(read_descriptors, 0);
    }

    /// Validates cached per-page host pointers for one read batch. Returns true when
    /// ReadIfChanged can compare directly in-place without calling ReadBlockUnsafe.
    [[nodiscard]] bool BeginRead(const Tegra::MemoryManager& gpu_memory) noexcept {
        if (!DirectPointerEnabled() || !gpu_memory.HasSmallPagePointers()) {
            return false;
        }
        const u64 map_epoch = gpu_memory.MappingEpoch();
        const u64 dev_gen = gpu_memory.TranslationGeneration();
        if (cached_memory != &gpu_memory || cached_map_epoch != map_epoch ||
            cached_dev_gen != dev_gen) {
            cached_memory = &gpu_memory;
            cached_map_epoch = map_epoch;
            cached_dev_gen = dev_gen;
            std::ranges::fill(page_ptrs, nullptr);
        }
        return true;
    }

    /// Returns pointer to descriptors[index] if the descriptor is new or changed, else nullptr.
    /// When `fast_ptrs` is true, BeginRead(gpu_memory) must have been called for this batch.
    [[nodiscard]] const T* ReadIfChanged(const Tegra::MemoryManager& gpu_memory, u32 index,
                                         bool fast_ptrs) noexcept {
        DEBUG_ASSERT(index <= current_limit);
        const GPUVAddr gpu_addr = current_gpu_addr + index * sizeof(T);
        const size_t word_idx = index / 64;
        const u64 bit = 1ULL << (index % 64);
        const bool was_read = (read_descriptors[word_idx] & bit) != 0;
        if (fast_ptrs && ((gpu_addr & 0xFFFULL) + sizeof(T) <= 0x1000ULL)) {
            const size_t page_idx =
                static_cast<size_t>((gpu_addr >> 12) - (current_gpu_addr >> 12));
            if (page_idx < page_ptrs.size()) {
                const u8* page_ptr = page_ptrs[page_idx];
                if (page_ptr == nullptr) {
                    page_ptr = gpu_memory.GetPointer(gpu_addr & ~GPUVAddr{0xFFF});
                    page_ptrs[page_idx] = page_ptr;
                }
                if (page_ptr != nullptr) {
                    const u8* const entry_ptr = page_ptr + (gpu_addr & 0xFFFULL);
                    if (was_read && std::memcmp(entry_ptr, &descriptors[index], sizeof(T)) == 0) {
                        return nullptr;
                    }
                    std::memcpy(&descriptors[index], entry_ptr, sizeof(T));
                    read_descriptors[word_idx] |= bit;
                    return &descriptors[index];
                }
            }
        }
        T current;
        gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(current), sizeof(T));
        if (was_read && current == descriptors[index]) {
            return nullptr;
        }
        read_descriptors[word_idx] |= bit;
        descriptors[index] = current;
        return &descriptors[index];
    }

    [[nodiscard]] std::pair<T, bool> Read(Tegra::MemoryManager const& gpu_memory, u32 index) noexcept {
        DEBUG_ASSERT(index <= current_limit);
        const GPUVAddr gpu_addr = current_gpu_addr + index * sizeof(T);
        std::pair<T, bool> result;
        // An entry within one 4 KiB page (always, at 32 bytes) is one translation and a copy,
        // through this thread's remembered page pointers (MemoryManager::SmallReadPointer,
        // EDEN_NX2_DESC_XLAT; =2 checks each against the page walk).
        gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(result.first), sizeof(T));
        if ((read_descriptors[index / 64] & (1ULL << (index % 64))) != 0) {
            result.second = result.first != descriptors[index];
        } else {
            read_descriptors[index / 64] |= 1ULL << (index % 64);
            result.second = true;
        }
        if (result.second) {
            descriptors[index] = result.first;
        }
        return result;
    }

    void Refresh(GPUVAddr gpu_addr, u32 limit) noexcept {
        current_gpu_addr = gpu_addr;
        current_limit = limit;
        // Mario Brothership reallocates a lot of times, so use aggressive pre-alloc sizes
        // std::vector<T> by default uses quadratic growth, but that isn't even enough to satisfy brothership
        const size_t num_descriptors = ((limit + 0x80000) & (~0x7ffff)) + 1;
        size_t old_size = read_descriptors.size();
        read_descriptors.resize(Common::DivCeil(num_descriptors, 64U));
        old_size = (std::min)(old_size, read_descriptors.size());
        std::fill(read_descriptors.begin(), read_descriptors.begin() + old_size, 0);
        //
        descriptors.resize(num_descriptors);
        // The id last bound at this index. A changed descriptor is written again before it is
        // read (Refresh and Invalidate clear the read bits).
        bound_ids.resize(num_descriptors);
        const GPUVAddr end_addr = current_gpu_addr + static_cast<u64>(num_descriptors) * sizeof(T);
        const size_t num_pages =
            static_cast<size_t>(((end_addr - 1) >> 12) - (current_gpu_addr >> 12) + 1);
        page_ptrs.assign(num_pages, nullptr);
        cached_memory = nullptr;
    }

    std::vector<u64> read_descriptors;
    std::vector<T> descriptors;
    std::vector<Id> bound_ids;
    std::vector<const u8*> page_ptrs;
    const Tegra::MemoryManager* cached_memory{};
    u64 cached_map_epoch{};
    u64 cached_dev_gen{};
    GPUVAddr current_gpu_addr{};
    u32 current_limit{};
};

} // namespace VideoCommon
