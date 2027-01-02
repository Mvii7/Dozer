// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <bitset>

#include "common/common_types.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/memory_manager.h"

namespace VideoCommon {

/// Where storage buffer `binding` of a shader is bound, 0 when nowhere: storage offsets count from
/// the buffer's address aligned down. cbuf_address(index) is the bound constant buffer's address, 0
/// when none is bound.
template <typename CbufAddress>
GPUVAddr HandleStorageBase(const Shader::Info& info, u32 binding,
                           Tegra::MemoryManager& gpu_memory, CbufAddress& cbuf_address) {
    if (binding >= info.storage_buffers_descriptors.size()) {
        return 0;
    }
    const auto& descriptor{info.storage_buffers_descriptors[binding]};
    const GPUVAddr cbuf{cbuf_address(descriptor.cbuf_index)};
    if (cbuf == 0) {
        return 0;
    }
    GPUVAddr address{gpu_memory.Read<u64>(cbuf + descriptor.cbuf_offset)};
    if (address != 0 && descriptor.indirect_offset != ~0U) {
        address = gpu_memory.Read<u64>(address + descriptor.indirect_offset);
    }
    return address & ~GPUVAddr{info.handle_program_ssbo_alignment - 1};
}

/// The texture handle a shader reads from a storage buffer, computed from the current constant
/// buffer and storage buffer words (Shader::Info::handle_programs).
template <typename CbufAddress>
u32 EvaluateTextureHandle(const Shader::Info& info, u32 program, Tegra::MemoryManager& gpu_memory,
                          CbufAddress&& cbuf_address) {
    return Shader::EvaluateHandleProgram(
               info.handle_programs[program],
               [&](u32 index, u32 offset) -> u32 {
                   const GPUVAddr base{cbuf_address(index)};
                   return base != 0 ? gpu_memory.Read<u32>(base + offset) : 0U;
               },
               [&](u32 binding, u32 offset) -> u32 {
                   const GPUVAddr base{HandleStorageBase(info, binding, gpu_memory, cbuf_address)};
                   return base != 0 ? gpu_memory.Read<u32>(base + offset) : 0U;
               })
        .value_or(0U);
}

/// The handles of the descriptors that have a handle program, whose elements are asked for in
/// order. A table's (size_shift 0) are all computed with its first, reading each constant buffer
/// word and storage buffer address once.
class ComputedHandles {
public:
    template <typename CbufAddress>
    u32 Get(const Shader::Info& info, const Shader::TextureDescriptor& desc, u32 index,
            Tegra::MemoryManager& gpu_memory, CbufAddress&& cbuf_address) {
        if (desc.size_shift != 0) {
            return EvaluateTextureHandle(info, desc.handle_program + index, gpu_memory,
                                         cbuf_address);
        }
        if (index == 0) {
            EvaluateTable(info, desc, gpu_memory, cbuf_address);
        }
        return index < table.size() ? table[index] : 0U;
    }

private:
    struct CbufWord {
        u32 index;
        u32 offset;
        u32 value;
    };

    template <typename CbufAddress>
    void EvaluateTable(const Shader::Info& info, const Shader::TextureDescriptor& desc,
                       Tegra::MemoryManager& gpu_memory, CbufAddress& cbuf_address) {
        std::array<CbufWord, 16> words;
        size_t num_words{};
        std::array<GPUVAddr, Shader::Info::MAX_SSBOS> bases;
        std::bitset<Shader::Info::MAX_SSBOS> known;
        const auto read_cbuf = [&](u32 index, u32 offset) -> u32 {
            for (size_t word = 0; word < num_words; ++word) {
                if (words[word].index == index && words[word].offset == offset) {
                    return words[word].value;
                }
            }
            const GPUVAddr base{cbuf_address(index)};
            const u32 value{base != 0 ? gpu_memory.Read<u32>(base + offset) : 0U};
            if (num_words < words.size()) {
                words[num_words++] = {index, offset, value};
            }
            return value;
        };
        const auto read_storage = [&](u32 binding, u32 offset) -> u32 {
            if (binding >= bases.size()) {
                return 0U;
            }
            if (!known[binding]) {
                bases[binding] = HandleStorageBase(info, binding, gpu_memory, cbuf_address);
                known[binding] = true;
            }
            return bases[binding] != 0 ? gpu_memory.Read<u32>(bases[binding] + offset) : 0U;
        };
        for (u32 element = 0; element < desc.count && element < table.size(); ++element) {
            table[element] = Shader::EvaluateHandleProgram(info.handle_programs[desc.handle_program],
                                                           read_cbuf, read_storage, element)
                                 .value_or(0U);
        }
    }

    std::array<u32, Shader::COMPUTE_HANDLE_TABLE_SIZE> table;
};

} // namespace VideoCommon
