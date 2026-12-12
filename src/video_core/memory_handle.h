// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>

#include "common/common_types.h"

namespace VideoCommon {

/// The raw handle of a descriptor whose handle the shader reads from GPU memory (memory_offset not
/// ~0U): the word memory_offset past the 64-bit pointer at pointer_address, or'ed with its
/// separate sampler word at secondary_address. Nothing for other descriptors.
template <typename Descriptor, typename ReadU32, typename ReadU64>
std::optional<u32> MemoryHandle(const Descriptor& desc, GPUVAddr pointer_address,
                                GPUVAddr secondary_address, u32 index_offset, ReadU32&& read_u32,
                                ReadU64&& read_u64) {
    if constexpr (requires { desc.memory_offset; }) {
        if (desc.memory_offset == ~0U) {
            return std::nullopt;
        }
        const GPUVAddr pointer{read_u64(pointer_address)};
        u32 raw{read_u32(pointer + desc.memory_offset + index_offset)};
        if constexpr (requires { desc.has_secondary; }) {
            if (desc.has_secondary) {
                raw = (raw << desc.shift_left) |
                      (read_u32(secondary_address) << desc.secondary_shift_left);
            }
        }
        return raw;
    } else {
        return std::nullopt;
    }
}

/// Whether a shader's descriptors read any handle from GPU memory.
template <typename Info>
bool ReadsMemoryHandles(const Info& info) {
    for (const auto& desc : info.texture_descriptors) {
        if (desc.memory_offset != ~0U) {
            return true;
        }
    }
    for (const auto& desc : info.image_descriptors) {
        if (desc.memory_offset != ~0U) {
            return true;
        }
    }
    return false;
}

} // namespace VideoCommon
