// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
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
// Largest |component| bits, how many vertices went past the floor, then the vertex and instance
// index of the vertex with the largest (vertex shaders only).
constexpr size_t RecordSize = 4 * sizeof(u32);

struct Record {
    u64 unique_hash{};
    size_t program_index{};
    u64 vs{};
    u64 ps{};
    u64 native_key{};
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

bool ChecksPixels() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_VERTEX_CHECK_PIXELS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

u32 FloorBits(size_t program_index) {
    // Colors past the largest half float become Inf in 16-bit float render targets.
    return std::bit_cast<u32>(program_index == 5 ? 65504.0f : Floor());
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
    LOG_INFO(Render_Vulkan, "Vertex check: on, floor {} (pixel colors 65504)", Floor());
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

void NoteDraw(const std::array<u64, 6>& unique_hashes, const std::array<u64, 6>& native_keys,
              u64 vs, u64 ps) {
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    for (const size_t index : {size_t{1}, size_t{3}, size_t{4}, size_t{5}}) {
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
        record.native_key = native_keys[index];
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
        std::array<u32, 4> words;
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
        const bool pixel = record.program_index == 5;
        std::string where;
        if (record.program_index == 1) {
            where = fmt::format(", largest at vertex index {} instance {}", words[2], words[3]);
        } else if (pixel) {
            where = fmt::format(", largest at pixel ({}, {})", words[2], words[3]);
        }
        LOG_WARNING(Render_Vulkan,
                    "Vertex check: {} of vs={:#x} ps={:#x} (native {:016x}, program {:016x}) "
                    "reached |{}| {} (before {}), {} {} past the floor so far{}",
                    stage_names[record.program_index], record.vs, record.ps, record.native_key,
                    record.unique_hash, pixel ? "color" : "position", value, before, words[1],
                    pixel ? "pixels" : "vertices", where);
    }
}

} // namespace Vulkan::Nx2VertexCheck
