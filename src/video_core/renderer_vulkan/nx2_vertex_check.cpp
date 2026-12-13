// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "common/logging.h"
#include "video_core/renderer_vulkan/nx2_vertex_check.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::Nx2VertexCheck {
namespace {
constexpr size_t MaxRecords = 16384;
// Largest |component| bits, then how many vertices went past the floor.
constexpr size_t RecordSize = 2 * sizeof(u32);

struct Record {
    u64 unique_hash{};
    size_t program_index{};
    u64 vs{};
    u64 ps{};
    bool named{};
    u32 logged_bits{};
};

struct State {
    std::mutex mutex;
    vk::Buffer buffer;
    u64 base{};
    std::map<std::pair<u64, size_t>, u32> record_of;
    std::vector<Record> records;
};

State& GetState() {
    static State state;
    return state;
}

float Floor() {
    static const float floor = [] {
        const char* text = std::getenv("EDEN_NX2_VERTEX_CHECK");
        const float value = text ? std::strtof(text, nullptr) : 0.0f;
        return value >= 1000.0f ? value : 100000.0f;
    }();
    return floor;
}
} // Anonymous namespace

bool Enabled() {
    static const bool enabled = std::getenv("EDEN_NX2_VERTEX_CHECK") != nullptr;
    return enabled;
}

u32 FloorBits() {
    return std::bit_cast<u32>(Floor());
}

void Init(const Device& device, MemoryAllocator& allocator) {
    if (!Enabled()) {
        return;
    }
    if (!device.IsBufferDeviceAddressSupported()) {
        LOG_WARNING(Render_Vulkan, "Vertex check: needs buffer device addresses, disabled");
        return;
    }
    State& state = GetState();
    const VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = MaxRecords * RecordSize,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    state.buffer = allocator.CreateBuffer(ci, MemoryUsage::Download);
    if (!state.buffer.IsHostVisible()) {
        LOG_WARNING(Render_Vulkan, "Vertex check: record buffer isn't host visible, disabled");
        state.buffer = vk::Buffer{};
        return;
    }
    std::memset(state.buffer.Mapped().data(), 0, state.buffer.Mapped().size());
    state.buffer.Flush();
    state.base = device.GetLogical().GetBufferDeviceAddress(*state.buffer);
    LOG_INFO(Render_Vulkan, "Vertex check: on, floor {}", Floor());
}

u64 RecordAddress(u64 unique_hash, size_t program_index) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.base == 0) {
        return 0;
    }
    const auto [it, inserted] =
        state.record_of.try_emplace({unique_hash, program_index}, static_cast<u32>(state.records.size()));
    if (inserted) {
        if (state.records.size() == MaxRecords) {
            state.record_of.erase(it);
            return 0;
        }
        state.records.push_back(Record{.unique_hash = unique_hash, .program_index = program_index});
    }
    return state.base + u64{it->second} * RecordSize;
}

void NoteDraw(const std::array<u64, 6>& unique_hashes, u64 vs, u64 ps) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    for (const size_t index : {size_t{1}, size_t{3}, size_t{4}}) {
        if (unique_hashes[index] == 0) {
            continue;
        }
        const auto it = state.record_of.find({unique_hashes[index], index});
        if (it == state.record_of.end() || state.records[it->second].named) {
            continue;
        }
        Record& record = state.records[it->second];
        record.vs = vs;
        record.ps = ps;
        record.named = true;
    }
}

void Check() {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.base == 0 || state.records.empty()) {
        return;
    }
    state.buffer.Invalidate();
    const u8* const data = state.buffer.Mapped().data();
    static constexpr std::array stage_names{"va", "vs", "tcs", "tes", "gs", "ps"};
    for (size_t i = 0; i < state.records.size(); ++i) {
        std::array<u32, 2> words;
        std::memcpy(words.data(), data + i * RecordSize, sizeof(words));
        Record& record = state.records[i];
        const u32 bits = words[0];
        if (bits <= record.logged_bits) {
            continue;
        }
        const float value = std::bit_cast<float>(bits);
        const float before = std::bit_cast<float>(record.logged_bits);
        if (record.logged_bits != 0 && std::isfinite(value) && value < before * 4.0f) {
            continue;
        }
        record.logged_bits = bits;
        LOG_WARNING(Render_Vulkan,
                    "Vertex check: {} of vs={:#x} ps={:#x} (program {:016x}) reached |position| {} "
                    "(before {}), {} vertices past the floor so far",
                    stage_names[record.program_index], record.vs, record.ps, record.unique_hash,
                    value, before, words[1]);
    }
}

} // namespace Vulkan::Nx2VertexCheck
