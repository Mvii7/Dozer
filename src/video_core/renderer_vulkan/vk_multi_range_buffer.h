// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <span>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "common/common_funcs.h"
#include "common/common_types.h"
#include "common/container/unordered_map.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

using SparseBuffer = vk::Handle<VkBuffer, VkDevice, vk::DeviceDispatch>;

class Device;
class Scheduler;

struct MultiRangeSource {
    VkBuffer handle{};
    VkDeviceMemory memory{};
    VkDeviceSize memory_offset{};
    VkDeviceSize offset{};
    VkDeviceSize size{};
    u64 write_tick{};
    u32 memory_type{};
};

struct MultiRangeRef {
    VkBuffer handle{};
    VkDeviceAddress address{};
    VkDeviceSize size{};
    bool sparse{};
    bool needs_gather{};
};

class MultiRangeBufferCache final {
public:
    static constexpr VkDeviceSize DEFAULT_BLOCK_SIZE = 64 * 1024;
    static constexpr size_t MAX_RETIRED = 256;
    /// Gathered copies kept for reuse; older ones are retired past this.
    static constexpr VkDeviceSize GATHER_BUDGET = 2ULL << 30;
    /// Gathered copies alive or waiting on the GPU; no new copy is made past this.
    static constexpr VkDeviceSize GATHER_LIMIT = 4ULL << 30;
    /// Sparse buffers kept at once: a binding whose start moves gets one per start.
    static constexpr size_t SPARSE_LIMIT = 256;

    explicit MultiRangeBufferCache(const Device& device);

    YUZU_NON_COPYABLE(MultiRangeBufferCache);

    [[nodiscard]] MultiRangeRef Get(const Device& device, Scheduler& scheduler,
                                    MemoryAllocator& memory_allocator, u64 key,
                                    std::span<const MultiRangeSource> sources,
                                    VkDeviceSize total, bool allow_gather);

    void MarkGathered(u64 key);

    void Invalidate(u64 key);

    void DropOwner(Scheduler& scheduler, VkBuffer owner);

    void TickFrame(Scheduler& scheduler);

    VkDeviceSize block_size{DEFAULT_BLOCK_SIZE};
    bool use_sparse{};
    /// The memory types a sparse buffer can bind; a source in another type is gathered.
    u32 sparse_memory_type_bits{};

private:
    struct Retired {
        SparseBuffer handle;
        vk::Buffer gathered;
        VkDeviceSize gathered_size{};
        u64 tick{};
    };

    struct Entry {
        vk::Buffer gathered;
        SparseBuffer sparse_handle;
        std::vector<VkBuffer> owners;
        VkDeviceAddress address{};
        VkDeviceSize size{};
        u64 last_use{};
        u64 geometry{};
        u64 content{};
        bool dirty{true};
    };

    [[nodiscard]] u64 HashSources(std::span<const MultiRangeSource> sources) const;

    [[nodiscard]] u64 HashContent(std::span<const MultiRangeSource> sources) const;

    [[nodiscard]] bool CanBindSparse(std::span<const MultiRangeSource> sources) const;

    [[nodiscard]] SparseBuffer CreateSparse(const Device& device, Scheduler& scheduler,
                                            std::span<const MultiRangeSource> sources,
                                            VkDeviceSize total);

    [[nodiscard]] VkDeviceSize QueryBlockSize(const Device& device, u32& memory_type_bits) const;

    void RetireEntry(Scheduler& scheduler, Entry& entry);

    void DrainRetired(Scheduler& scheduler);

    /// Retires the least recently used gathered copies until `wanted` more bytes fit the budget.
    void EvictGathered(Scheduler& scheduler, VkDeviceSize wanted);
    void EvictSparse(Scheduler& scheduler);

    /// Counts binds and sparse buffer creations, logged every 10 s.
    void ReportStats();

    struct Stats {
        std::chrono::steady_clock::time_point since{std::chrono::steady_clock::now()};
        u64 gets{};
        u64 sparse_created{};
        u64 sparse_ns{};
        u64 gathered{};
    };
    Stats stats{};

    ::Common::unordered_map<u64, Entry> entries;
    boost::container::static_vector<Retired, MAX_RETIRED> retired;
    VkDeviceSize gathered_bytes{};
    VkDeviceSize retired_gathered_bytes{};
    u64 use_counter{};
    VkBufferUsageFlags sparse_usage{};
};

} // namespace Vulkan
