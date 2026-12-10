// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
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
    static constexpr u64 PageBits = 12;
    static constexpr u64 PageSize = u64{1} << PageBits;
    static constexpr u64 PageMask = PageSize - 1;

public:
    [[nodiscard]] bool Synchronize(GPUVAddr gpu_addr, u32 limit) noexcept {
        bool ret = !(current_gpu_addr == gpu_addr && current_limit == limit);
        if (ret) {
            Refresh(gpu_addr, limit);
        }
        return ret;
    }

    void Invalidate() noexcept {
        std::ranges::fill(read_descriptors, 0);
        ++changes;
    }

    [[nodiscard]] bool ContainsIndex(u32 index) const noexcept {
        return index <= current_limit && index < descriptors.size();
    }

    void PrepareRead(Tegra::MemoryManager const& gpu_memory) const noexcept {
        if (!gpu_memory.CanCacheHostPages()) {
            cached_memory = nullptr;
            return;
        }
        const auto serial = gpu_memory.HostPointerSerial();
        const void* const mem_id = static_cast<const void*>(&gpu_memory);
        if (serial != cached_host_serial || mem_id != cached_memory) {
            std::fill(host_pages.begin(), host_pages.end(), UnresolvedPage());
            cached_memory = mem_id;
            cached_host_serial = serial;
        }
    }

    [[nodiscard]] const T* ReadIfChangedPrepared(Tegra::MemoryManager const& gpu_memory,
                                                 u32 index) noexcept {
        DEBUG_ASSERT(index <= current_limit);
        const GPUVAddr gpu_addr = current_gpu_addr + index * sizeof(T);
        gpu_memory.WaitPendingWrites(gpu_addr, sizeof(T));

        const u8* host = nullptr;
        const u64 page_offset = gpu_addr & PageMask;
        if (cached_memory == static_cast<const void*>(&gpu_memory) &&
            page_offset + sizeof(T) <= PageSize) {
            const size_t page_index = static_cast<size_t>((gpu_addr >> PageBits) - base_page);
            if (page_index < host_pages.size()) {
                const u8* page_ptr = host_pages[page_index];
                if (page_ptr == UnresolvedPage()) {
                    page_ptr = gpu_memory.GetPointer(gpu_addr & ~PageMask);
                    host_pages[page_index] = page_ptr;
                }
                if (page_ptr != nullptr) {
                    host = page_ptr + page_offset;
                }
            } else {
                host = gpu_memory.GetPointer(gpu_addr);
            }
        }

        const u64 bit = u64{1} << (index & 63U);
        u64& word = read_descriptors[index >> 6];
        if (host != nullptr) {
            if ((word & bit) != 0) {
                if (std::memcmp(host, std::addressof(descriptors[index]), sizeof(T)) == 0) {
                    return nullptr;
                }
            } else {
                word |= bit;
            }
            static_assert(std::is_trivially_copyable_v<T>);
            std::memcpy(static_cast<void*>(std::addressof(descriptors[index])), host, sizeof(T));
            return std::addressof(descriptors[index]);
        }

        T value;
        gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(value), sizeof(T));
        if ((word & bit) != 0) {
            if (value == descriptors[index]) {
                return nullptr;
            }
        } else {
            word |= bit;
        }
        descriptors[index] = value;
        return std::addressof(descriptors[index]);
    }

    [[nodiscard]] const T* ReadIfChanged(Tegra::MemoryManager const& gpu_memory,
                                         u32 index) noexcept {
        PrepareRead(gpu_memory);
        return ReadIfChangedPrepared(gpu_memory, index);
    }

    [[nodiscard]] std::pair<T, bool> Read(Tegra::MemoryManager const& gpu_memory, u32 index) noexcept {
        if (const T* updated = ReadIfChanged(gpu_memory, index); updated != nullptr) {
            return {*updated, true};
        }
        return {descriptors[index], false};
    }

    void Refresh(GPUVAddr gpu_addr, u32 limit) noexcept {
        current_gpu_addr = gpu_addr;
        current_limit = limit;
        ++changes;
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
        base_page = gpu_addr >> PageBits;
        const u64 byte_span = static_cast<u64>(limit) * sizeof(T) + sizeof(T) - 1;
        if (gpu_addr <= ~u64{0} - byte_span) {
            const u64 last_page = (gpu_addr + byte_span) >> PageBits;
            const u64 num_pages = last_page - base_page + 1;
            if (num_pages <= 65536) {
                host_pages.assign(static_cast<size_t>(num_pages), UnresolvedPage());
            } else {
                host_pages.clear();
            }
        } else {
            host_pages.clear();
        }
        cached_memory = nullptr;
        cached_host_serial = {};
    }

    std::vector<u64> read_descriptors;
    std::vector<T> descriptors;
    std::vector<Id> bound_ids;
    GPUVAddr current_gpu_addr{};
    u32 current_limit{};
    u64 changes{};

private:
    static const u8* UnresolvedPage() noexcept {
        return reinterpret_cast<const u8*>(std::uintptr_t{1});
    }

    mutable std::vector<const u8*> host_pages;
    u64 base_page{};
    mutable const void* cached_memory{};
    mutable std::pair<u64, u64> cached_host_serial{};
};

} // namespace VideoCommon
