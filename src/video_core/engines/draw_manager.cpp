// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2022 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <array>

#include <fmt/ranges.h>

#include "common/settings.h"
#include "video_core/dirty_flags.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_cond_diag.h"
#include "video_core/nx2_profile.h"
#include "video_core/rasterizer_interface.h"

namespace Tegra::Engines {

void Maxwell3D::DrawManager::ProcessMethodCall(Maxwell3D& maxwell3d, u32 method, u32 argument) {
    switch (method) {
    case MAXWELL3D_REG_INDEX(clear_surface):
        return Clear(maxwell3d, 1);
    case MAXWELL3D_REG_INDEX(draw.begin):
        return DrawBegin(maxwell3d);
    case MAXWELL3D_REG_INDEX(draw.end):
        return DrawEnd(maxwell3d);
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
        break;
    case MAXWELL3D_REG_INDEX(index_buffer.count):
        draw_state.draw_indexed = true;
        break;
    case MAXWELL3D_REG_INDEX(index_buffer32_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer16_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer8_subsequent):
        draw_state.instance_count++;
        [[fallthrough]];
    case MAXWELL3D_REG_INDEX(index_buffer32_first):
    case MAXWELL3D_REG_INDEX(index_buffer16_first):
    case MAXWELL3D_REG_INDEX(index_buffer8_first):
        return DrawIndexSmall(maxwell3d, argument);
    case MAXWELL3D_REG_INDEX(draw_inline_index):
        SetInlineIndexBuffer(maxwell3d, argument);
        break;
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_2x16.even);
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_2x16.odd);
        break;
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_4x8.index0);
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_4x8.index1);
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_4x8.index2);
        SetInlineIndexBuffer(maxwell3d, maxwell3d.regs.inline_index_4x8.index3);
        break;
    case MAXWELL3D_REG_INDEX(vertex_array_instance_first):
        DrawArrayInstanced(maxwell3d, maxwell3d.regs.vertex_array_instance_first.topology.Value(), maxwell3d.regs.vertex_array_instance_first.start.Value(), maxwell3d.regs.vertex_array_instance_first.count.Value(), false);
        break;
    case MAXWELL3D_REG_INDEX(vertex_array_instance_subsequent): {
        DrawArrayInstanced(maxwell3d, maxwell3d.regs.vertex_array_instance_subsequent.topology.Value(), maxwell3d.regs.vertex_array_instance_subsequent.start.Value(), maxwell3d.regs.vertex_array_instance_subsequent.count.Value(), true);
        break;
    }
    case MAXWELL3D_REG_INDEX(draw_texture.src_y0): {
        DrawTexture(maxwell3d);
        break;
    }
    default:
        break;
    }
}

void Maxwell3D::DrawManager::Clear(Maxwell3D& maxwell3d, u32 layer_count) {
    if (maxwell3d.ShouldExecute()) {
        maxwell3d.rasterizer->Clear(layer_count);
    } else {
        VideoCommon::Nx2CondDiag::NoteSkippedClear();
    }
}

void Maxwell3D::DrawManager::DrawDeferred(Maxwell3D& maxwell3d) {
    if (draw_state.draw_mode != DrawMode::Instance || draw_state.instance_count == 0) {
        return;
    }
    DrawEnd(maxwell3d, draw_state.instance_count + 1, true);
    draw_state.instance_count = 0;
}

bool Maxwell3D::DrawManager::IsInstanceLoopMethod(u32 method) noexcept {
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw.begin):
    case MAXWELL3D_REG_INDEX(draw.end):
    case MAXWELL3D_REG_INDEX(vertex_buffer.first):
    case MAXWELL3D_REG_INDEX(vertex_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer.first):
    case MAXWELL3D_REG_INDEX(index_buffer.count):
    case MAXWELL3D_REG_INDEX(index_buffer32_first):
    case MAXWELL3D_REG_INDEX(index_buffer16_first):
    case MAXWELL3D_REG_INDEX(index_buffer8_first):
    case MAXWELL3D_REG_INDEX(index_buffer32_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer16_subsequent):
    case MAXWELL3D_REG_INDEX(index_buffer8_subsequent):
    case MAXWELL3D_REG_INDEX(draw_inline_index):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.count):
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.count):
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_first):
    case MAXWELL3D_REG_INDEX(vertex_array_instance_subsequent):
        return true;
    default:
        return false;
    }
}

void Maxwell3D::DrawManager::DrawArray(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology, u32 vertex_first, u32 vertex_count, u32 base_instance, u32 num_instances) {
    draw_state.topology = topology;
    draw_state.vertex_buffer.first = vertex_first;
    draw_state.vertex_buffer.count = vertex_count;
    draw_state.base_instance = base_instance;
    ProcessDraw(maxwell3d, false, num_instances);
}

void Maxwell3D::DrawManager::DrawArrayInstanced(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology, u32 vertex_first, u32 vertex_count, bool subsequent) {
    draw_state.topology = topology;
    draw_state.vertex_buffer.first = vertex_first;
    draw_state.vertex_buffer.count = vertex_count;
    if (!subsequent) {
        draw_state.instance_count = 1;
    }
    draw_state.base_instance = draw_state.instance_count - 1;
    draw_state.draw_mode = DrawMode::Instance;
    draw_state.instance_count++;
    ProcessDraw(maxwell3d, false, 1);
}

void Maxwell3D::DrawManager::DrawIndex(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology, u32 index_first, u32 index_count, u32 base_index, u32 base_instance, u32 num_instances) {
    draw_state.topology = topology;
    draw_state.index_buffer = maxwell3d.regs.index_buffer;
    draw_state.index_buffer.first = index_first;
    draw_state.index_buffer.count = index_count;
    draw_state.base_index = base_index;
    draw_state.base_instance = base_instance;
    ProcessDraw(maxwell3d, true, num_instances);
}

void Maxwell3D::DrawManager::DrawArrayIndirect(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology) {
    draw_state.topology = topology;
    ProcessDrawIndirect(maxwell3d);
}

void Maxwell3D::DrawManager::DrawIndexedIndirect(Maxwell3D& maxwell3d, Maxwell3D::Regs::PrimitiveTopology topology, u32 index_first, u32 index_count) {
    draw_state.topology = topology;
    draw_state.index_buffer = maxwell3d.regs.index_buffer;
    draw_state.index_buffer.first = index_first;
    draw_state.index_buffer.count = index_count;
    ProcessDrawIndirect(maxwell3d);
}

void Maxwell3D::DrawManager::SetInlineIndexBuffer(Maxwell3D& maxwell3d, u32 index) {
    draw_state.inline_index_draw_indexes.push_back(u8(index & 0x000000ff));
    draw_state.inline_index_draw_indexes.push_back(u8((index & 0x0000ff00) >> 8));
    draw_state.inline_index_draw_indexes.push_back(u8((index & 0x00ff0000) >> 16));
    draw_state.inline_index_draw_indexes.push_back(u8((index & 0xff000000) >> 24));
    draw_state.draw_mode = DrawMode::InlineIndex;
}

void Maxwell3D::DrawManager::SetInlineIndexBuffer(Maxwell3D& maxwell3d, u32 method,
                                                  const u32* base_start, u32 amount) {
    auto& index_buffer = draw_state.inline_index_draw_indexes;
    switch (method) {
    case MAXWELL3D_REG_INDEX(draw_inline_index): {
        const auto* const bytes = reinterpret_cast<const u8*>(base_start);
        index_buffer.insert(index_buffer.end(), bytes, bytes + size_t(amount) * sizeof(u32));
        break;
    }
    case MAXWELL3D_REG_INDEX(inline_index_2x16.even): {
        const size_t offset = index_buffer.size();
        index_buffer.resize(offset + size_t(amount) * 2 * sizeof(u32));
        u8* dst = index_buffer.data() + offset;
        for (u32 i = 0; i < amount; ++i) {
            const u32 word = base_start[i];
            const u32 indexes[2]{word & 0xFFFF, word >> 16};
            std::memcpy(dst, indexes, sizeof(indexes));
            dst += sizeof(indexes);
        }
        break;
    }
    case MAXWELL3D_REG_INDEX(inline_index_4x8.index0): {
        const size_t offset = index_buffer.size();
        index_buffer.resize(offset + size_t(amount) * 4 * sizeof(u32));
        u8* dst = index_buffer.data() + offset;
        for (u32 i = 0; i < amount; ++i) {
            const u32 word = base_start[i];
            const u32 indexes[4]{word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF,
                                 word >> 24};
            std::memcpy(dst, indexes, sizeof(indexes));
            dst += sizeof(indexes);
        }
        break;
    }
    }
    draw_state.draw_mode = DrawMode::InlineIndex;
}

void Maxwell3D::DrawManager::DrawBegin(Maxwell3D& maxwell3d) {
    auto reset_instance_count = maxwell3d.regs.draw.instance_id == Maxwell3D::Regs::Draw::InstanceId::First;
    auto increment_instance_count = maxwell3d.regs.draw.instance_id == Maxwell3D::Regs::Draw::InstanceId::Subsequent;
    if (reset_instance_count) {
        DrawDeferred(maxwell3d);
        draw_state.instance_count = 0;
        draw_state.draw_mode = DrawMode::General;
    } else if (increment_instance_count) {
        draw_state.instance_count++;
        draw_state.draw_mode = DrawMode::Instance;
    }
    draw_state.topology = maxwell3d.regs.draw.topology;
}

void Maxwell3D::DrawManager::DrawEnd(Maxwell3D& maxwell3d, u32 instance_count, bool force_draw) {
    switch (draw_state.draw_mode) {
    case DrawMode::Instance:
        if (!force_draw) {
            break;
        }
        [[fallthrough]];
    case DrawMode::General:
        draw_state.base_instance = maxwell3d.regs.global_base_instance_index;
        draw_state.base_index = maxwell3d.regs.global_base_vertex_index;
        if (draw_state.draw_indexed) {
            draw_state.index_buffer = maxwell3d.regs.index_buffer;
            ProcessDraw(maxwell3d, true, instance_count);
        } else {
            draw_state.vertex_buffer = maxwell3d.regs.vertex_buffer;
            ProcessDraw(maxwell3d, false, instance_count);
        }
        draw_state.draw_indexed = false;
        break;
    case DrawMode::InlineIndex:
        draw_state.base_instance = maxwell3d.regs.global_base_instance_index;
        draw_state.base_index = maxwell3d.regs.global_base_vertex_index;
        draw_state.index_buffer = maxwell3d.regs.index_buffer;
        draw_state.index_buffer.count = u32(draw_state.inline_index_draw_indexes.size() / 4);
        draw_state.index_buffer.format = Maxwell3D::Regs::IndexFormat::UnsignedInt;
        maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
        ProcessDraw(maxwell3d, true, instance_count);
        draw_state.inline_index_draw_indexes.clear();
        break;
    }
}

void Maxwell3D::DrawManager::DrawIndexSmall(Maxwell3D& maxwell3d, u32 argument) {
    Maxwell3D::Regs::IndexBufferSmall index_small_params{argument};
    draw_state.base_instance = maxwell3d.regs.global_base_instance_index;
    draw_state.base_index = maxwell3d.regs.global_base_vertex_index;
    draw_state.index_buffer = maxwell3d.regs.index_buffer;
    draw_state.index_buffer.first = index_small_params.first;
    draw_state.index_buffer.count = index_small_params.count;
    draw_state.topology = index_small_params.topology;
    maxwell3d.dirty.flags[VideoCommon::Dirty::IndexBuffer] = true;
    ProcessDraw(maxwell3d, true, 1);
}

void Maxwell3D::DrawManager::DrawTexture(Maxwell3D& maxwell3d) {
    draw_texture_state.dst_x0 = f32(maxwell3d.regs.draw_texture.dst_x0) / 4096.f;
    draw_texture_state.dst_y0 = f32(maxwell3d.regs.draw_texture.dst_y0) / 4096.f;
    const auto dst_width = f32(maxwell3d.regs.draw_texture.dst_width) / 4096.f;
    const auto dst_height = f32(maxwell3d.regs.draw_texture.dst_height) / 4096.f;
    const bool lower_left{maxwell3d.regs.window_origin.mode != Maxwell3D::Regs::WindowOrigin::Mode::UpperLeft};
    if (lower_left) {
        draw_texture_state.dst_y0 = f32(maxwell3d.regs.surface_clip.height) - draw_texture_state.dst_y0;
    }
    draw_texture_state.dst_x1 = draw_texture_state.dst_x0 + dst_width;
    draw_texture_state.dst_y1 = draw_texture_state.dst_y0 + dst_height;
    draw_texture_state.src_x0 = f32(maxwell3d.regs.draw_texture.src_x0) / 4096.f;
    draw_texture_state.src_y0 = f32(maxwell3d.regs.draw_texture.src_y0) / 4096.f;
    draw_texture_state.src_x1 = (f32(maxwell3d.regs.draw_texture.dx_du) / 4294967296.f) * dst_width + draw_texture_state.src_x0;
    draw_texture_state.src_y1 = (f32(maxwell3d.regs.draw_texture.dy_dv) / 4294967296.f) * dst_height + draw_texture_state.src_y0;
    draw_texture_state.src_sampler = maxwell3d.regs.draw_texture.src_sampler;
    draw_texture_state.src_texture = maxwell3d.regs.draw_texture.src_texture;
    maxwell3d.rasterizer->DrawTexture();
}

void Maxwell3D::DrawManager::UpdateTopology(Maxwell3D& maxwell3d) {
    switch (maxwell3d.regs.primitive_topology_control) {
    case Maxwell3D::Regs::PrimitiveTopologyControl::UseInBeginMethods:
        break;
    case Maxwell3D::Regs::PrimitiveTopologyControl::UseSeparateState:
        switch (maxwell3d.regs.topology_override) {
        case Maxwell3D::Regs::PrimitiveTopologyOverride::None:
            break;
        case Maxwell3D::Regs::PrimitiveTopologyOverride::Points:
            draw_state.topology = Maxwell3D::Regs::PrimitiveTopology::Points;
            break;
        case Maxwell3D::Regs::PrimitiveTopologyOverride::Lines:
            draw_state.topology = Maxwell3D::Regs::PrimitiveTopology::Lines;
            break;
        case Maxwell3D::Regs::PrimitiveTopologyOverride::LineStrip:
            draw_state.topology = Maxwell3D::Regs::PrimitiveTopology::LineStrip;
            break;
        default:
            draw_state.topology = Maxwell3D::Regs::PrimitiveTopology(maxwell3d.regs.topology_override);
            break;
        }
        break;
    }
}

namespace {
std::vector<u32> TracePattern(const char* name) {
    std::vector<u32> words;
    if (const char* value = std::getenv(name)) {
        for (const char* cursor = value; *cursor != '\0';) {
            char* end{};
            words.push_back(static_cast<u32>(std::strtoul(cursor, &end, 16)));
            if (end == cursor) {
                break;
            }
            cursor = *end == ',' ? end + 1 : end;
        }
    }
    if (!words.empty()) {
        LOG_INFO(HW_GPU, "{}: tracing draws of programs containing {:08x}", name,
                 fmt::join(words, " "));
    }
    return words;
}

/// Whether the program at an address contains a pattern (in its first 4 KiB). Shaders are loaded
/// into memory that held others before, so an address is scanned again whenever its first
/// instruction changes.
class TraceMatcher {
public:
    explicit TraceMatcher(const char* name_) : name{name_}, pattern{TracePattern(name_)} {}

    bool Enabled() const {
        return !pattern.empty();
    }

    bool Match(MemoryManager& memory, u64 address) {
        if (pattern.empty() || address == 0) {
            return false;
        }
        std::array<u32, 4> head{};
        if (memory.IsFullyMappedRange(address, sizeof(head))) {
            memory.ReadBlockUnsafe(address, head.data(), sizeof(head));
        }
        auto [it, inserted] = scans.try_emplace(address);
        if (inserted || it->second.head != head) {
            it->second = Scan{.head = head, .match = false};
            std::vector<u32> code(0x1000 / sizeof(u32));
            if (memory.IsFullyMappedRange(address, 0x1000)) {
                memory.ReadBlockUnsafe(address, code.data(), 0x1000);
                it->second.match = std::ranges::search(code, pattern).begin() != code.end();
                if (it->second.match) {
                    LOG_INFO(HW_GPU, "{}: tracing draws of the program at {:#x}", name, address);
                }
            }
        }
        return it->second.match;
    }

    size_t Scanned() const {
        return scans.size();
    }

private:
    struct Scan {
        std::array<u32, 4> head{};
        bool match{};
    };
    const char* name;
    std::vector<u32> pattern;
    std::unordered_map<u64, Scan> scans;
};

// EDEN_NX2_TRACE_VS=<hex words>, EDEN_NX2_TRACE_GS=<hex words>: for draws whose vertex or
// geometry program contains these consecutive 32-bit words (in its first 4 KiB), indirect ones
// included, check every page of the index, vertex, vertex-stage constant and indirect record
// buffers: that the GPU page table maps it, that it has memory behind it and that this is still
// the memory its CPU page has. Direct indexed draws also check that their indices (as CPU memory
// holds them) stay within the vertex buffers.
// NVN's culling geometry shader appends the indices of the triangles it keeps to the list at
// c0[0x420] (counted at c0[0x410]), and a later indexed indirect draw draws them with the same
// vertex buffer. Each traced geometry pass is remembered by its list, and a traced vertex draw
// reading a list is compared with the pass that wrote it: a different vertex buffer means indices
// of another mesh.
// Logs the first draws and failures in full and the counts every 10 s.
void TraceDraw(Maxwell3D& maxwell3d, const Maxwell3D::DrawManager::State& draw_state,
               const Maxwell3D::DrawManager::IndirectParams& indirect_state, bool draw_indexed,
               u32 instance_count, bool indirect) {
    static TraceMatcher vs_matcher{"EDEN_NX2_TRACE_VS"};
    static TraceMatcher gs_matcher{"EDEN_NX2_TRACE_GS"};
    if (!vs_matcher.Enabled() && !gs_matcher.Enabled()) {
        return;
    }
    struct Counts {
        u64 draws, passes, indirect, failed, unmapped, missing, stale, index_past, vertex_past,
            logged, shown, shown_passes, from_pass, no_pass, other_vertices, failed_pass,
            record_elsewhere;
    };
    static Counts counts{};
    static auto last_report = std::chrono::steady_clock::now();
    const auto& regs = maxwell3d.regs;
    using ShaderType = Maxwell3D::Regs::ShaderType;
    const auto program = [&](ShaderType type) -> u64 {
        const auto index = static_cast<size_t>(type);
        if (!regs.IsShaderConfigEnabled(index)) {
            return 0;
        }
        return (u64{regs.pipelines[index].reserved[0] & 0xff} << 32) |
               regs.pipelines[index].reserved[1];
    };
    const u64 vs = program(ShaderType::VertexB);
    const u64 gs = program(ShaderType::Geometry);
    auto& memory = maxwell3d.GetMemoryManager();
    const bool vs_match = vs_matcher.Match(memory, vs);
    const bool gs_match = gs_matcher.Match(memory, gs);
    const auto report = [&] {
        if (const auto now = std::chrono::steady_clock::now();
            now - last_report > std::chrono::seconds{10}) {
            last_report = now;
            LOG_INFO(HW_GPU,
                     "Traced draws: {}/{} programs scanned, {} draws ({} indirect) and {} geometry "
                     "passes, {} with problems: {} pages unmapped, {} without memory, {} stale, {} "
                     "with indices past the index buffer, {} with indices past a vertex buffer. "
                     "Draws reading a pass's list: {} ({} with another vertex buffer, {} after a "
                     "pass with problems, {} with the record away from its counter), {} reading "
                     "no traced pass's list",
                     vs_matcher.Scanned(), gs_matcher.Scanned(), counts.draws, counts.indirect,
                     counts.passes, counts.failed, counts.unmapped, counts.missing, counts.stale,
                     counts.index_past, counts.vertex_past, counts.from_pass,
                     counts.other_vertices, counts.failed_pass, counts.record_elsewhere,
                     counts.no_pass);
        }
    };
    if (!vs_match && !gs_match) {
        report();
        return;
    }
    if (vs_match) {
        ++counts.draws;
    }
    if (gs_match) {
        ++counts.passes;
    }
    if (indirect) {
        ++counts.indirect;
    }
    const bool native = maxwell3d.GetNativeMacroEngine().native_turing;
    const bool indexed = indirect ? indirect_state.is_indexed : draw_indexed;
    std::string failures;
    std::string ranges;
    const auto check = [&](std::string_view what, u32 index, GPUVAddr address, u64 size) {
        ranges += fmt::format(" {}{} {:#x}+{:#x}", what, index, address, size);
        if (size == 0) {
            return;
        }
        // A range found good is checked again once a translation changed, or after 100 ms (the
        // CPU pages under it may have changed). The rest of a huge buffer is not checked.
        struct Checked {
            std::pair<u64, u64> generations;
            std::chrono::steady_clock::time_point time;
        };
        static std::unordered_map<u64, Checked> checked;
        const auto now = std::chrono::steady_clock::now();
        const auto generations = memory.MapGenerations();
        const u64 key = address ^ (size << 40) ^ (size >> 24);
        if (const auto found = checked.find(key);
            found != checked.end() && found->second.generations == generations &&
            now - found->second.time < std::chrono::milliseconds{100}) {
            return;
        }
        const auto result = memory.CheckBacking(address, (std::min<u64>)(size, u64{64} << 20));
        if (result.unmapped + result.missing + result.stale == 0) {
            if (checked.size() > 4096) {
                checked.clear();
            }
            checked[key] = Checked{generations, now};
            return;
        }
        counts.unmapped += result.unmapped;
        counts.missing += result.missing;
        counts.stale += result.stale;
        failures += fmt::format(" {}{} {:#x}+{:#x}: of {} pages {} unmapped, {} without memory, {} "
                                "stale (first at {:#x})",
                                what, index, address, size, result.pages, result.unmapped,
                                result.missing, result.stale, result.first_bad);
    };
    u64 index_size = 0;
    const auto& index = draw_state.index_buffer;
    if (indexed) {
        index_size = native && Maxwell3D::NativeIndexSizeEnabled()
                         ? regs.NativeIndexBufferSize()
                         : index.EndAddress() - index.StartAddress();
        // Donkey Kong Bananza leaves the size at its maximum: only what the draw reads is checked
        // (for an indirect draw, the estimate it binds).
        check("index", 0, index.StartAddress(),
              (std::min<u64>)(index_size,
                              u64{index.first + index.count} * index.FormatSizeInBytes()));
    }
    std::array<u64, Maxwell3D::Regs::NumVertexArrays> vertex_sizes{};
    for (u32 i = 0; i < Maxwell3D::Regs::NumVertexArrays; ++i) {
        const auto& stream = regs.vertex_streams[i];
        if (!stream.IsEnabled()) {
            continue;
        }
        const GPUVAddr limit = regs.vertex_stream_limits[i].Address();
        vertex_sizes[i] = native ? regs.NativeVertexStreamSize(i)
                                 : (limit >= stream.Address() ? limit - stream.Address() + 1 : 0);
        check("vertex", i, stream.Address(), vertex_sizes[i]);
    }
    for (u32 i = 0; i < Maxwell3D::Regs::MaxConstBuffers; ++i) {
        const auto& buffer = maxwell3d.state.shader_stages[0].const_buffers[i];
        if (buffer.enabled) {
            check("cbuf", i, buffer.address, buffer.size);
        }
    }
    if (indirect) {
        check("record", 0, indirect_state.indirect_start_address, indirect_state.buffer_size);
    } else if (indexed && index.count != 0) {
        const u32 format_size = index.FormatSizeInBytes();
        const u64 end = u64{index.first + index.count} * format_size;
        if (end > index_size) {
            ++counts.index_past;
            failures += fmt::format(" indices {}+{} end at {:#x}, past the index buffer", index.first,
                                    index.count, end);
        } else if (index.count <= (1U << 20) &&
                   memory.IsFullyMappedRange(index.StartAddress() + u64{index.first} * format_size,
                                             u64{index.count} * format_size)) {
            std::vector<u8> bytes(u64{index.count} * format_size);
            memory.ReadBlockUnsafe(index.StartAddress() + u64{index.first} * format_size,
                                   bytes.data(), bytes.size());
            u32 highest = 0;
            for (u32 i = 0; i < index.count; ++i) {
                u32 value = 0;
                std::memcpy(&value, bytes.data() + u64{i} * format_size, format_size);
                highest = (std::max)(highest, value);
            }
            const u64 vertex = u64{highest} + draw_state.base_index;
            bool past = false;
            for (u32 i = 0; i < Maxwell3D::Regs::NumVertexArrays; ++i) {
                const u32 stride = regs.vertex_streams[i].stride;
                if (vertex_sizes[i] == 0 || stride == 0 ||
                    regs.vertex_stream_instances.IsInstancingEnabled(i) ||
                    (vertex + 1) * stride <= vertex_sizes[i]) {
                    continue;
                }
                past = true;
                failures += fmt::format(" vertex{}: index {} + base {} past its {} vertices", i,
                                        highest, draw_state.base_index, vertex_sizes[i] / stride);
            }
            if (past) {
                // Read from CPU memory: a list the GPU wrote may not be there yet.
                failures += " (indices as CPU memory holds them)";
                ++counts.vertex_past;
            }
        }
    }
    // The geometry pass's counter and list pointers (c0[0x410], c0[0x420]).
    struct Pass {
        GPUVAddr counter{};
        GPUVAddr vertices{};
        u64 vertex_size{};
        u64 draw{};
        bool failed{};
    };
    static std::unordered_map<GPUVAddr, Pass> passes;
    std::array<u64, 4> pointers{};
    if (gs_match) {
        const auto& cbuf0 = maxwell3d.state.shader_stages[3].const_buffers[0];
        if (cbuf0.enabled && cbuf0.size >= 0x430 &&
            memory.IsFullyMappedRange(cbuf0.address + 0x410, sizeof(pointers))) {
            memory.ReadBlockUnsafe(cbuf0.address + 0x410, pointers.data(), sizeof(pointers));
        }
        check("counter", 0, pointers[0], 0x40);
        // Its size is not known here: the draws reading it check all of it.
        check("list", 0, pointers[2], 0x1000);
    }
    const std::string_view kind = indirect ? "indirect" : indexed ? "indexed" : "arrays";
    const std::string_view role = gs_match ? (vs_match ? "pass+draw" : "pass") : "draw";
    if (gs_match ? counts.shown_passes < 4 : counts.shown < 4) {
        ++(gs_match ? counts.shown_passes : counts.shown);
        LOG_INFO(HW_GPU,
                 "Traced {} {} (vs {:#x}, gs {:#x}, {}, {} instances, {} indices from {}, base {}, "
                 "c0[0x410..0x42f] {:#x}):{}",
                 role, gs_match ? counts.passes : counts.draws, vs, gs, kind, instance_count,
                 index.count, index.first, draw_state.base_index, fmt::join(pointers, " "), ranges);
    }
    if (gs_match && pointers[2] != 0) {
        if (passes.size() > 4096) {
            passes.clear();
        }
        passes[pointers[2]] = Pass{
            .counter = pointers[0],
            .vertices = regs.vertex_streams[0].IsEnabled() ? regs.vertex_streams[0].Address() : 0,
            .vertex_size = vertex_sizes[0],
            .draw = counts.passes,
            .failed = !failures.empty(),
        };
    }
    if (vs_match && indexed) {
        if (const auto it = passes.find(index.StartAddress()); it == passes.end()) {
            ++counts.no_pass;
        } else {
            ++counts.from_pass;
            const Pass& pass = it->second;
            const GPUVAddr vertices =
                regs.vertex_streams[0].IsEnabled() ? regs.vertex_streams[0].Address() : 0;
            if (pass.vertices != vertices || pass.vertex_size != vertex_sizes[0]) {
                ++counts.other_vertices;
                failures += fmt::format(
                    " list {:#x} written by pass {} from vertex0 {:#x}+{:#x}, drawn with {:#x}+{:#x}",
                    index.StartAddress(), pass.draw, pass.vertices, pass.vertex_size, vertices,
                    vertex_sizes[0]);
            }
            if (pass.failed) {
                ++counts.failed_pass;
                failures += fmt::format(" list {:#x} written by pass {}, which had problems",
                                        index.StartAddress(), pass.draw);
            }
            // Not a failure: where the record is kept relative to the counter is not known.
            if (indirect && (indirect_state.indirect_start_address < pass.counter ||
                             indirect_state.indirect_start_address >= pass.counter + 0x40)) {
                ++counts.record_elsewhere;
            }
        }
    }
    if (vs_match && indirect && indexed && Tegra::Nx2GooGpuTraceEnabled() &&
        indirect_state.buffer_size >= 5 * sizeof(u32) &&
        memory.IsFullyMappedRange(indirect_state.indirect_start_address, 5 * sizeof(u32))) {
        static u64 gpu_nonempty{}, gpu_bad_rec{}, gpu_bad_idx{}, gpu_bad_vtx{}, gpu_stretched{},
            gpu_zero_vtx{}, gpu_bad_f16{}, gpu_shown{};
        memory.FlushRegion(indirect_state.indirect_start_address, 5 * sizeof(u32),
                           VideoCommon::CacheType::BufferCache);
        std::array<u32, 5> rec{};
        memory.ReadBlockUnsafe(indirect_state.indirect_start_address, rec.data(), sizeof(rec));
        const u32 idx_count = rec[0];
        const u32 inst_count = rec[1];
        const u32 first_idx = rec[2];
        const s32 base_vtx = static_cast<s32>(rec[3]);
        const u32 base_inst = rec[4];
        if (idx_count > 0 && inst_count > 0) {
            ++gpu_nonempty;
            const auto describe_writer = [&](std::string_view label, GPUVAddr addr, u64 sz) {
                const auto dev = memory.GpuToCpuAddress(addr);
                if (!dev) {
                    return fmt::format("{}=unmapped", label);
                }
                Tegra::Nx2GpuWriter w{};
                if (!Tegra::Nx2FindLastGpuWriter(*dev, sz, w)) {
                    return fmt::format("{}=none(dev {:#x})", label, *dev);
                }
                if (w.kind == 1) {
                    return fmt::format("{}=compute(key {:#x} start {:#x} dev {:#x}+{:#x})", label,
                                       w.program, w.extra, w.address, w.size);
                }
                if (w.kind == 2) {
                    return fmt::format("{}=draw(vs {:#x} gs {:#x} dev {:#x}+{:#x})", label,
                                       w.program, w.extra, w.address, w.size);
                }
                return fmt::format("{}=other/dma(dev {:#x}+{:#x})", label, w.address, w.size);
            };
            const GPUVAddr vtx0_addr =
                regs.vertex_streams[0].IsEnabled() ? regs.vertex_streams[0].Address() : 0;
            const u32 vtx0_stride = regs.vertex_streams[0].stride;
            const u64 vtx0_count = vtx0_stride > 0 ? vertex_sizes[0] / vtx0_stride : 0;
            const auto writers_str = [&] {
                return fmt::format("{} | {} | {}",
                                   describe_writer("rec", indirect_state.indirect_start_address, 20),
                                   describe_writer("idx", index.StartAddress(),
                                                   (std::min<u64>)(index_size, 0x10000)),
                                   describe_writer("vtx0", vtx0_addr, vertex_sizes[0]));
            };
            if (gpu_shown < 8) {
                ++gpu_shown;
                LOG_INFO(HW_GPU,
                         "Goo GPU draw #{}: rec=[count={} inst={} first={} base_vtx={} base_inst={}] "
                         "vtx0_count={} | {}",
                         gpu_nonempty, idx_count, inst_count, first_idx, base_vtx, base_inst,
                         vtx0_count, writers_str());
            }
            const u32 fmt_sz = index.FormatSizeInBytes();
            const u64 idx_end = (u64{first_idx} + idx_count) * fmt_sz;
            if (idx_end > index_size || idx_count > (1U << 20)) {
                ++gpu_bad_rec;
                failures += fmt::format(
                    " GPU rec out of bounds: count={} inst={} first={} base_vtx={} base_inst={} "
                    "(end {:#x} > {:#x}) [{}]",
                    idx_count, inst_count, first_idx, base_vtx, base_inst, idx_end, index_size,
                    writers_str());
            } else {
                const GPUVAddr idx_addr = index.StartAddress() + u64{first_idx} * fmt_sz;
                const u64 idx_bytes = u64{idx_count} * fmt_sz;
                if (memory.IsFullyMappedRange(idx_addr, idx_bytes)) {
                    memory.FlushRegion(idx_addr, idx_bytes, VideoCommon::CacheType::BufferCache);
                    std::vector<u8> idx_buf(idx_bytes);
                    memory.ReadBlockUnsafe(idx_addr, idx_buf.data(), idx_bytes);
                    u32 min_i = ~0U;
                    u32 max_i = 0;
                    for (u32 i = 0; i < idx_count; ++i) {
                        u32 v = 0;
                        std::memcpy(&v, idx_buf.data() + u64{i} * fmt_sz, fmt_sz);
                        min_i = (std::min)(min_i, v);
                        max_i = (std::max)(max_i, v);
                    }
                    const s64 lo = static_cast<s64>(min_i) + base_vtx;
                    const s64 hi = static_cast<s64>(max_i) + base_vtx;
                    if (vtx0_count > 0 && (lo < 0 || hi >= static_cast<s64>(vtx0_count))) {
                        ++gpu_bad_idx;
                        failures += fmt::format(
                            " GPU index out of range: min={} max={} base_vtx={} (vtx0_count={}) "
                            "rec=[{},{},{},{},{}] [{}]",
                            min_i, max_i, base_vtx, vtx0_count, idx_count, inst_count, first_idx,
                            base_vtx, base_inst, writers_str());
                    } else if (vtx0_addr != 0 && vtx0_stride >= 12 && vertex_sizes[0] <= (256U << 10) &&
                               memory.IsFullyMappedRange(vtx0_addr, vertex_sizes[0])) {
                        memory.FlushRegion(vtx0_addr, vertex_sizes[0],
                                           VideoCommon::CacheType::BufferCache);
                        std::vector<u8> vtx_buf(vertex_sizes[0]);
                        memory.ReadBlockUnsafe(vtx0_addr, vtx_buf.data(), vertex_sizes[0]);
                        static bool dumped_vtx0 = false;
                        if (!dumped_vtx0 && vtx0_stride == 24 && vtx0_count >= 4) {
                            dumped_vtx0 = true;
                            for (u32 vi = 0; vi < 4; ++vi) {
                                std::array<u32, 6> w{};
                                std::array<float, 6> f{};
                                std::memcpy(w.data(), vtx_buf.data() + u64{vi} * 24, 24);
                                std::memcpy(f.data(), vtx_buf.data() + u64{vi} * 24, 24);
                                LOG_INFO(HW_GPU,
                                         "Goo vtx0[{}]: {:08x} {:08x} {:08x} {:08x} {:08x} {:08x} "
                                         "| f=({:.3f}, {:.3f}, {:.3f})",
                                         vi, w[0], w[1], w[2], w[3], w[4], w[5], f[0], f[1], f[2]);
                            }
                        }
                        bool flagged_vtx = false;
                        bool flagged_zero = false;
                        bool flagged_f16 = false;
                        bool flagged_stretch = false;
                        const auto read_index = [&](u32 idx_i) -> s64 {
                            u32 v = 0;
                            std::memcpy(&v, idx_buf.data() + u64{idx_i} * fmt_sz, fmt_sz);
                            return static_cast<s64>(v) + base_vtx;
                        };
                        const auto read_pos = [&](s64 vi) {
                            std::array<float, 3> pos{};
                            std::memcpy(pos.data(),
                                        vtx_buf.data() + static_cast<u64>(vi) * vtx0_stride,
                                        sizeof(pos));
                            return pos;
                        };
                        for (u32 i = 0; i < idx_count; ++i) {
                            const s64 vi = read_index(i);
                            if (vi < 0 || static_cast<u64>(vi) >= vtx0_count) {
                                continue;
                            }
                            const auto pos = read_pos(vi);
                            if (!flagged_vtx &&
                                (!std::isfinite(pos[0]) || !std::isfinite(pos[1]) ||
                                 !std::isfinite(pos[2]) || std::fabs(pos[0]) > 1e5f ||
                                 std::fabs(pos[1]) > 1e5f || std::fabs(pos[2]) > 1e5f)) {
                                flagged_vtx = true;
                                ++gpu_bad_vtx;
                                failures += fmt::format(
                                    " GPU bad vertex0[{}]: ({}, {}, {}) rec=[{},{},{},{},{}]", vi,
                                    pos[0], pos[1], pos[2], idx_count, inst_count, first_idx,
                                    base_vtx, base_inst);
                            }
                            if (!flagged_zero && pos[0] == 0.0f && pos[1] == 0.0f && pos[2] == 0.0f) {
                                flagged_zero = true;
                                ++gpu_zero_vtx;
                                failures += fmt::format(
                                    " GPU zero vertex0[{}] at idx[{}] rec=[{},{},{},{},{}]", vi, i,
                                    idx_count, inst_count, first_idx, base_vtx, base_inst);
                            }
                            if (!flagged_f16 && vtx0_stride >= 24) {
                                std::array<u16, 4> h{};
                                std::memcpy(h.data(),
                                            vtx_buf.data() + static_cast<u64>(vi) * vtx0_stride + 16,
                                            sizeof(h));
                                if ((h[0] & 0x7c00) == 0x7c00 || (h[1] & 0x7c00) == 0x7c00 ||
                                    (h[2] & 0x7c00) == 0x7c00 || (h[3] & 0x7c00) == 0x7c00) {
                                    flagged_f16 = true;
                                    ++gpu_bad_f16;
                                    failures += fmt::format(
                                        " GPU bad f16x2 vertex0[{}]: {:04x} {:04x} {:04x} {:04x} "
                                        "pos=({:.3f},{:.3f},{:.3f})",
                                        vi, h[0], h[1], h[2], h[3], pos[0], pos[1], pos[2]);
                                }
                            }
                        }
                        for (u32 i = 0; !flagged_stretch && i + 2 < idx_count; i += 3) {
                            const s64 v0 = read_index(i);
                            const s64 v1 = read_index(i + 1);
                            const s64 v2 = read_index(i + 2);
                            if (v0 < 0 || v1 < 0 || v2 < 0 ||
                                static_cast<u64>(v0) >= vtx0_count ||
                                static_cast<u64>(v1) >= vtx0_count ||
                                static_cast<u64>(v2) >= vtx0_count) {
                                continue;
                            }
                            const auto p0 = read_pos(v0);
                            const auto p1 = read_pos(v1);
                            const auto p2 = read_pos(v2);
                            const auto dist2 = [](const std::array<float, 3>& a,
                                                  const std::array<float, 3>& b) {
                                const float dx = a[0] - b[0];
                                const float dy = a[1] - b[1];
                                const float dz = a[2] - b[2];
                                return dx * dx + dy * dy + dz * dz;
                            };
                            const float max_d2 =
                                (std::max)({dist2(p0, p1), dist2(p1, p2), dist2(p2, p0)});
                            if (max_d2 > 100.0f) {
                                flagged_stretch = true;
                                ++gpu_stretched;
                                failures += fmt::format(
                                    " GPU stretched tri ({},{},{}) max_edge={:.2f} "
                                    "p0=({:.2f},{:.2f},{:.2f}) p1=({:.2f},{:.2f},{:.2f}) "
                                    "p2=({:.2f},{:.2f},{:.2f})",
                                    v0, v1, v2, std::sqrt(max_d2), p0[0], p0[1], p0[2], p1[0],
                                    p1[1], p1[2], p2[0], p2[1], p2[2]);
                            }
                        }
                    }
                }
            }
            if ((gpu_nonempty % 500) == 0) {
                LOG_INFO(HW_GPU,
                         "Goo GPU trace totals: {} non-empty draws, {} bad records, {} bad indices, "
                         "{} bad vertices, {} stretched tris, {} zero vtx, {} bad f16x2",
                         gpu_nonempty, gpu_bad_rec, gpu_bad_idx, gpu_bad_vtx, gpu_stretched,
                         gpu_zero_vtx, gpu_bad_f16);
            }
        }
    }
    if (!failures.empty()) {
        ++counts.failed;
        if (counts.logged < 64) {
            ++counts.logged;
            LOG_WARNING(HW_GPU,
                        "Traced {} {} (vs {:#x}, gs {:#x}, {}, {} instances, {} indices from {}):{}",
                        role, gs_match ? counts.passes : counts.draws, vs, gs, kind,
                        instance_count, index.count, index.first, failures);
        }
    }
    report();
}
} // namespace

void Maxwell3D::DrawManager::ProcessDraw(Maxwell3D& maxwell3d, bool draw_indexed, u32 instance_count) {
    TraceDraw(maxwell3d, draw_state, indirect_state, draw_indexed, instance_count, false);
    LOG_TRACE(HW_GPU, "called, topology={}, count={}", draw_state.topology, draw_indexed ? draw_state.index_buffer.count : draw_state.vertex_buffer.count);
    // A draw without indices, vertices or instances changes nothing on the GPU, but the
    // rasterizer still binds its buffers, textures and pipeline. EDEN_NX2_SKIP_EMPTY_DRAWS=1
    // skips them (off by default for now: counted first).
    if ((draw_indexed ? draw_state.index_buffer.count : draw_state.vertex_buffer.count) == 0 ||
        instance_count == 0) {
        VideoCommon::Nx2Profile::Add(VideoCommon::Nx2Profile::Counter::EmptyDraws, 1);
        static const bool skip_empty = [] {
            const char* value = std::getenv("EDEN_NX2_SKIP_EMPTY_DRAWS");
            return value != nullptr && value[0] == '1';
        }();
        if (skip_empty) {
            return;
        }
    }
    UpdateTopology(maxwell3d);
    if (maxwell3d.ShouldExecute()) {
        maxwell3d.rasterizer->Draw(draw_indexed, instance_count);
    } else {
        VideoCommon::Nx2CondDiag::NoteSkippedDraw();
    }
}

void Maxwell3D::DrawManager::ProcessDrawIndirect(Maxwell3D& maxwell3d) {
    TraceDraw(maxwell3d, draw_state, indirect_state, false, 0, true);
    LOG_TRACE(HW_GPU, "called, topology={}, is_indexed={}, includes_count={}, buffer_size={}, max_draw_count={}", draw_state.topology, indirect_state.is_indexed, indirect_state.include_count, indirect_state.buffer_size, indirect_state.max_draw_counts);
    UpdateTopology(maxwell3d);
    if (maxwell3d.ShouldExecute()) {
        maxwell3d.rasterizer->DrawIndirect();
    } else {
        VideoCommon::Nx2CondDiag::NoteSkippedDraw();
    }
}
} // namespace Tegra::Engines
