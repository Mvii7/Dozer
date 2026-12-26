// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <cstring>

#include "common/common_types.h"

namespace VideoCommon {

struct StorageDescriptor {
    GPUVAddr address;
    u64 next_qword;
};

/// Share ordinary memory reads with light draw tracking. The syncpoint shim affects
/// 32-bit tracking reads only, so keep the raw 64-bit binding reads for that range.
template <typename Memory>
StorageDescriptor ReadStorageDescriptor(Memory& memory, GPUVAddr address, u32* capture,
                                        bool single_page = false) {
    if (!capture && single_page) {
        if (const u8* bytes = memory.TryReadPage(address, sizeof(StorageDescriptor))) {
            StorageDescriptor result{};
            std::memcpy(&result.address, bytes, sizeof(result.address));
            if (result.address) {
                std::memcpy(&result.next_qword, bytes + sizeof(result.address), sizeof(u64));
            }
            return result;
        }
    }
    if (capture && memory.ReadWordsUnsafe(address, capture, 4)) {
        StorageDescriptor result;
        static_assert(sizeof(result) == 4 * sizeof(u32));
        std::memcpy(&result, capture, sizeof(result));
        return result;
    }
    const GPUVAddr gpu_addr = memory.template Read<u64>(address);
    return {gpu_addr, gpu_addr ? memory.template Read<u64>(address + 8) : 0};
}

/// Slot masks belong to the shader. Addresses and descriptor contents belong to each launch.
struct ComputeStorageLayout {
    u32 enabled{};
    u32 written{};
    u32 required_cbufs{};
    bool valid{};

    template <typename Descriptors>
    static constexpr ComputeStorageLayout Build(const Descriptors& descriptors) {
        if (descriptors.size() > 32) {
            return {};
        }
        ComputeStorageLayout layout{};
        u32 slot = 1;
        for (const auto& desc : descriptors) {
            if (desc.count != 1 || desc.cbuf_index >= 8) {
                return {};
            }
            layout.enabled |= slot;
            if (desc.is_written) {
                layout.written |= slot;
            }
            layout.required_cbufs |= 1U << desc.cbuf_index;
            slot <<= 1;
        }
        layout.valid = true;
        return layout;
    }

    bool CanBind(u32 available, bool driver_limited) const {
        return valid && !driver_limited && (available & required_cbufs) == required_cbufs;
    }
};

/// A contiguous mapped range proves the same for a prefix. A gap proves nothing.
struct SingleStorageRange {
    GPUVAddr address{};
    size_t owner{};
    u64 mapping{};
    u64 unmaps{};
    u32 bytes{};

    bool Covers(GPUVAddr start, size_t id, u64 epoch, u64 serial, u32 size) const {
        return size && size <= bytes && start == address && id == owner && epoch == mapping &&
               serial == unmaps;
    }
};

/// FindBuffer depends on the device range and current buffer page table. Keep
/// address space and GPU mapping identity as well, independently of descriptor reuse.
struct StorageBufferKey {
    DAddr device;
    GPUVAddr gpu;
    u32 size;
    size_t owner;
    u64 mapping;
    u64 layout;

    bool operator==(const StorageBufferKey&) const = default;
};

inline u64 GatherContentKey(const auto& sources) {
    u64 hash = 0xcbf29ce484222325ULL;
    for (const auto& source : sources) {
        hash ^= source.write_tick;
        hash *= 0x100000001b3ULL;
        // Another binding can upload the same source before this gather checks it.
        hash ^= source.content_serial;
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

struct UniformTranslation {
    GPUVAddr address{};
    size_t owner{};
    u64 mapping{};
    DAddr device{};

    bool Matches(GPUVAddr gpu, size_t id, u64 epoch) const {
        return device != 0 && address == gpu && owner == id && mapping == epoch;
    }
};

struct StorageBindingKey {
    GPUVAddr address;
    u64 next_qword;
    u64 map_epoch;
    size_t owner;
    bool written;
    u32 rules{}; ///< BufferCache::StorageRules: 0 but for The Duskbloods network test's switches

    bool operator==(const StorageBindingKey&) const = default;
};

/// Two ways let a range alternate between input and output without losing either binding.
/// Keep the original one-way index for the control path.
template <typename Value>
class StorageBindingCache {
public:
    static constexpr size_t Index(GPUVAddr address, bool two_way) {
        if (!two_way) {
            return ((address >> 8) ^ (address >> 20)) & 255;
        }
        // Include the sub-256-byte offset and mix page-aligned buffer addresses.
        return (address * 0x9e3779b97f4a7c15ULL) >> 56;
    }

    const Value* Find(const StorageBindingKey& key, bool two_way) const {
        const auto& set = sets[Index(key.address, two_way)];
        if (set[0].key == key) {
            return &set[0].value;
        }
        return two_way && set[1].key == key ? &set[1].value : nullptr;
    }

    void Insert(const StorageBindingKey& key, const Value& value, bool two_way) {
        const size_t index = Index(key.address, two_way);
        auto& set = sets[index];
        const size_t way = two_way ? next[index] : 0;
        set[way] = {key, value};
        if (two_way) {
            next[index] ^= 1;
        }
    }

private:
    struct Entry {
        StorageBindingKey key;
        Value value;
    };
    std::array<std::array<Entry, 2>, 256> sets{};
    std::array<u8, 256> next{};
};

} // namespace VideoCommon
