// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <bit>
#include <optional>
#include "common/container/unordered_map.h"
#include <tuple>
#include <limits>
#include <boost/container/small_vector.hpp>

#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/breadth_first_search.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/carried_value.h"
#include "shader_recompiler/ir_opt/describe_value.h"
#include "shader_recompiler/ir_opt/table_tracking.h"
#include "shader_recompiler/ir_opt/available_at.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Optimization {
namespace {
struct TextureInst {
    ConstBufferAddr cbuf;
    IR::Inst* inst;
    IR::Block* block;
};

using TextureInstVector = boost::container::small_vector<TextureInst, 24>;

const IR::Block* ConditionalHeader(const IR::Block* body) {
    const auto predecessors{body->ImmPredecessors()};
    const auto successors{body->ImmSuccessors()};
    if (predecessors.size() != 1 || successors.size() != 1) return nullptr;
    const IR::Block* const header{predecessors[0]};
    const auto targets{header->ImmSuccessors()};
    if (targets.size() != 2 || targets[0] != body || targets[1] != successors[0] ||
        targets[1]->ImmPredecessors().size() != 2 || header->empty() ||
        header->back().GetOpcode() != IR::Opcode::ConditionRef) {
        return nullptr;
    }
    return header;
}

std::pair<IR::Value, bool> Condition(IR::Value value) {
    bool negated{};
    while (const IR::Inst* inst = value.TryInstRecursive()) {
        if (inst->GetOpcode() == IR::Opcode::LogicalNot) negated = !negated;
        else if (inst->GetOpcode() != IR::Opcode::ConditionRef) break;
        value = inst->Arg(0);
    }
    return {value.Resolve(), negated};
}

IR::Value ResolveConditionalPhi(IR::Value value, const IR::Block* block) {
    if (!value.Resolve().IsPhi() || !(block = ConditionalHeader(block))) return value;
    const auto [condition, negated]{Condition(block->back().Arg(0))};
    boost::container::small_vector<const IR::Block*, 16> visited;
    while (value.Resolve().IsPhi() && std::ranges::find(visited, block) == visited.end()) {
        visited.push_back(block);
        const IR::Inst* const phi{value.InstRecursive()};
        const auto predecessors{block->ImmPredecessors()};
        if (predecessors.size() == 1) {
            block = predecessors[0];
            continue;
        }
        if (predecessors.size() != 2 || phi->NumArgs() != 2) break;
        const IR::Block* body{predecessors[0]};
        const IR::Block* header{ConditionalHeader(body)};
        if (header != predecessors[1]) {
            body = predecessors[1];
            header = ConditionalHeader(body);
            if (header != predecessors[0]) break;
        }
        const auto [other_condition, other_negated]{Condition(header->back().Arg(0))};
        if (condition == other_condition && (phi->PhiBlock(0) == header || phi->PhiBlock(0) == body)) {
            const IR::Block* const incoming{negated == other_negated ? body : header};
            value = phi->Arg(phi->PhiBlock(0) == incoming ? 0 : 1);
        }
        block = header;
    }
    return value;
}

constexpr u32 DESCRIPTOR_SIZE = 8;
constexpr u32 DESCRIPTOR_SIZE_SHIFT = u32(std::countr_zero(DESCRIPTOR_SIZE));
constexpr u32 DESCRIPTOR_MAX_COUNT = 1024;

u32 DynamicDescriptorSizeShift(const IR::U32& dynamic_offset) {
    const IR::Inst* const inst = dynamic_offset.InstRecursive();
    if (!inst || inst->GetOpcode() != IR::Opcode::ShiftLeftLogical32)
        return DESCRIPTOR_SIZE_SHIFT;
    const IR::Value shift = inst->Arg(1);
    if (!shift.IsImmediate())
        return DESCRIPTOR_SIZE_SHIFT;
    const u32 size_shift = shift.U32();
    return size_shift >= DESCRIPTOR_SIZE_SHIFT && size_shift < 31 ? size_shift : DESCRIPTOR_SIZE_SHIFT;
}

u32 DynamicDescriptorCount(u32 base_offset, u32 size_shift, u32 max_descriptors) {
    auto const descriptor_limit = (std::max)(1U, max_descriptors);
    auto const max_cbuf_bytes = 16 * descriptor_limit;
    if (size_shift >= 31 || base_offset >= max_cbuf_bytes)
        return 1;
    auto const stride = 1U << size_shift;
    auto const available = max_cbuf_bytes - base_offset;
    if (available < DESCRIPTOR_SIZE)
        return 1;
    auto const available_count = 1U + (available - DESCRIPTOR_SIZE) / stride;
    return std::min(descriptor_limit, available_count);
}

// The elements a dynamic offset can select below the clamp to the last one: a bit index found by
// FLO (FindUMsb, or 31 minus it for FLO.SH) takes one of 32. Its -1 for no bit set is past any
// count, so it takes the last element as it does in a longer array.
u32 DynamicDescriptorIndexLimit(const IR::U32& dynamic_offset, u32 size_shift) {
    const IR::Inst* const offset = dynamic_offset.InstRecursive();
    if (!offset || offset->GetOpcode() != IR::Opcode::ShiftLeftLogical32 ||
        !offset->Arg(1).IsImmediate() || offset->Arg(1).U32() != size_shift) {
        return ~0U;
    }
    const auto is_bit_index = [](const IR::Value& value) {
        const IR::Inst* inst = value.IsImmediate() ? nullptr : value.InstRecursive();
        if (inst && inst->GetOpcode() == IR::Opcode::BitwiseXor32 && inst->Arg(1).IsImmediate() &&
            inst->Arg(1).U32() == 31) {
            inst = inst->Arg(0).IsImmediate() ? nullptr : inst->Arg(0).InstRecursive();
        }
        return inst && (inst->GetOpcode() == IR::Opcode::FindUMsb32 ||
                        inst->GetOpcode() == IR::Opcode::FindSMsb32);
    };
    const IR::Value index = offset->Arg(0);
    const IR::Inst* const select = index.IsImmediate() ? nullptr : index.InstRecursive();
    if (select && select->GetOpcode() == IR::Opcode::SelectU32) {
        return is_bit_index(select->Arg(1)) && is_bit_index(select->Arg(2)) ? 32U : ~0U;
    }
    return is_bit_index(index) ? 32U : ~0U;
}

u32 SaturatingSub(u32 lhs, u32 rhs) {
    return lhs > rhs ? lhs - rhs : 0;
}

template <typename T>
[[nodiscard]] u32 StaticDescriptorCount(T const& descriptors) noexcept {
    return std::accumulate(descriptors.cbegin(), descriptors.cend(), 0U, [](auto const& acc, auto const& e) {
        return acc + (e.count <= 1 ? e.count : 0);
    });
}

u32 DynamicSampledTextureCap(const Info& info, const HostTranslateInfo& host_info, u32 dynamic_arrays) {
    auto const sampled_limit = (std::max)(1U, std::min(host_info.max_per_stage_descriptor_sampled_images,
                                                       host_info.max_descriptor_set_sampled_images));
    auto const resource_limit = (std::max)(1U, host_info.max_per_stage_resources);
    if (dynamic_arrays > 0) {
        auto const sampled_static_count = StaticDescriptorCount(info.texture_buffer_descriptors) + StaticDescriptorCount(info.texture_descriptors);
        auto const resource_static_count =
            NumDescriptors(info.constant_buffer_descriptors)
            + NumDescriptors(info.storage_buffers_descriptors)
            + sampled_static_count + NumDescriptors(info.image_buffer_descriptors)
            + NumDescriptors(info.image_descriptors);
        auto const sampled_budget = SaturatingSub(sampled_limit, sampled_static_count);
        auto const resource_budget = SaturatingSub(resource_limit, resource_static_count);
        auto const sampled_cap = sampled_budget / dynamic_arrays;
        auto const resource_cap = resource_budget / dynamic_arrays;
        return (std::max)(1U, (std::min)(sampled_cap, resource_cap));
    }
    return (std::min)({DESCRIPTOR_MAX_COUNT, sampled_limit, resource_limit});
}

IR::Opcode IndexedInstruction(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod:
    case IR::Opcode::BoundImageSampleImplicitLod:
        return IR::Opcode::ImageSampleImplicitLod;
    case IR::Opcode::BoundImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleExplicitLod:
        return IR::Opcode::ImageSampleExplicitLod;
    case IR::Opcode::BoundImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
        return IR::Opcode::ImageSampleDrefImplicitLod;
    case IR::Opcode::BoundImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
        return IR::Opcode::ImageSampleDrefExplicitLod;
    case IR::Opcode::BindlessImageGather:
    case IR::Opcode::BoundImageGather:
        return IR::Opcode::ImageGather;
    case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BoundImageGatherDref:
        return IR::Opcode::ImageGatherDref;
    case IR::Opcode::BindlessImageFetch:
    case IR::Opcode::BoundImageFetch:
        return IR::Opcode::ImageFetch;
    case IR::Opcode::BoundImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryDimensions:
        return IR::Opcode::ImageQueryDimensions;
    case IR::Opcode::BoundImageQueryLod:
    case IR::Opcode::BindlessImageQueryLod:
        return IR::Opcode::ImageQueryLod;
    case IR::Opcode::BoundImageGradient:
    case IR::Opcode::BindlessImageGradient:
        return IR::Opcode::ImageGradient;
    case IR::Opcode::BoundImageRead:
    case IR::Opcode::BindlessImageRead:
        return IR::Opcode::ImageRead;
    case IR::Opcode::BoundImageWrite:
    case IR::Opcode::BindlessImageWrite:
        return IR::Opcode::ImageWrite;
    case IR::Opcode::BoundImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicIAdd32:
        return IR::Opcode::ImageAtomicIAdd32;
    case IR::Opcode::BoundImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicSMin32:
        return IR::Opcode::ImageAtomicSMin32;
    case IR::Opcode::BoundImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
        return IR::Opcode::ImageAtomicUMin32;
    case IR::Opcode::BoundImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicSMax32:
        return IR::Opcode::ImageAtomicSMax32;
    case IR::Opcode::BoundImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
        return IR::Opcode::ImageAtomicUMax32;
    case IR::Opcode::BoundImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicInc32:
        return IR::Opcode::ImageAtomicInc32;
    case IR::Opcode::BoundImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicDec32:
        return IR::Opcode::ImageAtomicDec32;
    case IR::Opcode::BoundImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicAnd32:
        return IR::Opcode::ImageAtomicAnd32;
    case IR::Opcode::BoundImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicOr32:
        return IR::Opcode::ImageAtomicOr32;
    case IR::Opcode::BoundImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicXor32:
        return IR::Opcode::ImageAtomicXor32;
    case IR::Opcode::BoundImageAtomicExchange32:
    case IR::Opcode::BindlessImageAtomicExchange32:
        return IR::Opcode::ImageAtomicExchange32;
    default:
        return IR::Opcode::Void;
    }
}

bool IsStorageImageOpcode(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::ImageRead:
    case IR::Opcode::ImageAtomicIAdd32:
    case IR::Opcode::ImageAtomicSMin32:
    case IR::Opcode::ImageAtomicUMin32:
    case IR::Opcode::ImageAtomicSMax32:
    case IR::Opcode::ImageAtomicUMax32:
    case IR::Opcode::ImageAtomicInc32:
    case IR::Opcode::ImageAtomicDec32:
    case IR::Opcode::ImageAtomicAnd32:
    case IR::Opcode::ImageAtomicOr32:
    case IR::Opcode::ImageAtomicXor32:
    case IR::Opcode::ImageAtomicExchange32:
    case IR::Opcode::ImageWrite:
        return true;
    default:
        return false;
    }
}

u32 DynamicSampledTextureArrayCount(const TextureInstVector& to_replace) {
    u32 count{};
    for (const TextureInst& inst : to_replace) {
        const auto flags{inst.inst->Flags<IR::TextureInstInfo>()};
        if (inst.cbuf.count > 1 && !IsStorageImageOpcode(IndexedInstruction(*inst.inst)) &&
            flags.type != TextureType::Buffer) {
            ++count;
        }
    }
    return count;
}

bool IsBindless(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod:
    case IR::Opcode::BindlessImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageGather:
    case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BindlessImageFetch:
    case IR::Opcode::BindlessImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryLod:
    case IR::Opcode::BindlessImageGradient:
    case IR::Opcode::BindlessImageRead:
    case IR::Opcode::BindlessImageWrite:
    case IR::Opcode::BindlessImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicExchange32:
        return true;
    case IR::Opcode::BoundImageSampleImplicitLod:
    case IR::Opcode::BoundImageSampleExplicitLod:
    case IR::Opcode::BoundImageSampleDrefImplicitLod:
    case IR::Opcode::BoundImageSampleDrefExplicitLod:
    case IR::Opcode::BoundImageGather:
    case IR::Opcode::BoundImageGatherDref:
    case IR::Opcode::BoundImageFetch:
    case IR::Opcode::BoundImageQueryDimensions:
    case IR::Opcode::BoundImageQueryLod:
    case IR::Opcode::BoundImageGradient:
    case IR::Opcode::BoundImageRead:
    case IR::Opcode::BoundImageWrite:
    case IR::Opcode::BoundImageAtomicIAdd32:
    case IR::Opcode::BoundImageAtomicSMin32:
    case IR::Opcode::BoundImageAtomicUMin32:
    case IR::Opcode::BoundImageAtomicSMax32:
    case IR::Opcode::BoundImageAtomicUMax32:
    case IR::Opcode::BoundImageAtomicInc32:
    case IR::Opcode::BoundImageAtomicDec32:
    case IR::Opcode::BoundImageAtomicAnd32:
    case IR::Opcode::BoundImageAtomicOr32:
    case IR::Opcode::BoundImageAtomicXor32:
    case IR::Opcode::BoundImageAtomicExchange32:
        return false;
    default:
        throw InvalidArgument("Invalid opcode {}", inst.GetOpcode());
    }
}

bool IsTextureInstruction(const IR::Inst& inst) {
    return IndexedInstruction(inst) != IR::Opcode::Void;
}
// Per-pass caches

static inline u32 ReadCbufCached(Environment& env, u32 index, u32 offset) {
    const CbufWordKey k{index, offset};
    if (auto it = env.cbuf_word_cache.find(k); it != env.cbuf_word_cache.end())
        return it->second;
    const u32 v = env.ReadCbufValue(index, offset);
    env.cbuf_word_cache.emplace(k, v);
    return v;
}

static inline u32 GetTextureHandleCached(Environment& env, const ConstBufferAddr& cbuf) {
    // Must all be uniquely different variables
    // If has secondary, then it will be cbuf.secondary_{index|offset}, else its 0.
    // So we can just hand it out the raw variable without using sec_idx or sec_off
    // because comparing 0 against 0 will yield true.
    const HandleKey hk{cbuf.index, cbuf.offset, cbuf.shift_left, cbuf.secondary_index, cbuf.secondary_offset, cbuf.secondary_shift_left, cbuf.count, cbuf.has_secondary};
    if (auto it = env.handle_cache.find(hk); it != env.handle_cache.end())
        return it->second;
    const u32 sec_idx = cbuf.has_secondary ? cbuf.secondary_index  : cbuf.index;
    const u32 sec_off = cbuf.has_secondary ? cbuf.secondary_offset : cbuf.offset;
    const u32 lhs = ReadCbufCached(env, cbuf.index, cbuf.offset) << cbuf.shift_left;
    const u32 rhs = ReadCbufCached(env, sec_idx, sec_off) << cbuf.secondary_shift_left;
    const u32 handle = lhs | rhs;
    env.handle_cache.emplace(hk, handle);
    return handle;
}

// The shader info of the pass running on this thread, for the handle programs' storage buffers.
thread_local const Info* g_handle_info{};

// The handle a program computes with the environment's words: the texture translation sees.
// Nothing when a word it needs is unknown (a disk cache entry from before it was recorded).
std::optional<u32> EvaluateHandleAtTranslation(Environment& env, u32 program) {
    if (!g_handle_info || program >= g_handle_info->handle_programs.size()) {
        return std::nullopt;
    }
    const Info& info{*g_handle_info};
    bool known{true};
    std::optional<u32> handle;
    try {
        handle = EvaluateHandleProgram(
            info.handle_programs[program],
            [&](u32 index, u32 offset) { return env.ReadCbufValue(index, offset); },
            [&](u32 binding, u32 offset) -> u32 {
                if (binding >= info.storage_buffers_descriptors.size()) {
                    known = false;
                    return 0U;
                }
                const auto& descriptor{info.storage_buffers_descriptors[binding]};
                u64 address{static_cast<u64>(env.ReadCbufValue(descriptor.cbuf_index,
                                                               descriptor.cbuf_offset + 4))
                                << 32 |
                            env.ReadCbufValue(descriptor.cbuf_index, descriptor.cbuf_offset)};
                if (descriptor.indirect_offset != ~0U) {
                    const u64 entry{address + descriptor.indirect_offset};
                    const std::optional<u32> lo{address != 0 ? env.ReadGpuWord(entry)
                                                             : std::nullopt};
                    const std::optional<u32> hi{address != 0 ? env.ReadGpuWord(entry + 4)
                                                             : std::nullopt};
                    if (!lo || !hi) {
                        known = false;
                        return 0U;
                    }
                    address = static_cast<u64>(*hi) << 32 | *lo;
                }
                const u64 base{address & ~u64{info.handle_program_ssbo_alignment - 1}};
                const std::optional<u32> word{base != 0 ? env.ReadGpuWord(base + offset)
                                                        : std::nullopt};
                known = known && word.has_value();
                return word.value_or(0U);
            });
    } catch (const LogicError&) {
        // A disk cache environment without a word this needs.
        return std::nullopt;
    }
    if (!handle || !known) {
        return std::nullopt;
    }
    return handle;
}

// The handle behind a constant buffer's pointer, as the memory holds it now. Nothing when unknown.
std::optional<u32> ReadMemoryHandle(Environment& env, const ConstBufferAddr& cbuf) {
    try {
        const u64 pointer{u64{env.ReadCbufValue(cbuf.index, cbuf.offset + 4)} << 32 |
                          env.ReadCbufValue(cbuf.index, cbuf.offset)};
        const std::optional<u32> word{
            pointer != 0 ? env.ReadGpuWord(pointer + cbuf.memory_offset) : std::nullopt};
        if (!word || *word == 0) {
            return std::nullopt;
        }
        if (!cbuf.has_secondary) {
            return word;
        }
        return *word << cbuf.shift_left |
               env.ReadCbufValue(cbuf.secondary_index, cbuf.secondary_offset)
                   << cbuf.secondary_shift_left;
    } catch (const LogicError&) {
        // A disk cache environment without a word this needs.
        return std::nullopt;
    }
}

static inline std::optional<u32> HandleOf(Environment& env, const ConstBufferAddr& cbuf) {
    if (cbuf.memory_offset != ~0U) {
        return ReadMemoryHandle(env, cbuf);
    }
    if (cbuf.handle_program == ~0U) {
        return GetTextureHandleCached(env, cbuf);
    }
    return EvaluateHandleAtTranslation(env, cbuf.handle_program);
}

// Cached variants of existing helpers
// A handle computed per draw or read from memory whose words are unknown at translation: assume an ordinary
// floating-point 2D texture, the instruction's own type deciding the rest.
static inline TextureType ReadTextureTypeCached(Environment& env, const ConstBufferAddr& cbuf) {
    const std::optional<u32> handle{HandleOf(env, cbuf)};
    if (!handle) {
        return TextureType::Color2D;
    }
    const TextureType type{env.ReadTextureType(*handle)};
    if (cbuf.handle_program == ~0U && cbuf.memory_offset == ~0U) {
        return type;
    }
    // An empty descriptor reads as 1D; keep the 2D assumption for it.
    const TextureType result{type == TextureType::Color1D ? TextureType::Color2D : type};
    static std::atomic<u32> reports{};
    if (result != TextureType::Color2D && reports.fetch_add(1, std::memory_order_relaxed) < 64) {
        LOG_WARNING(Shader,
                    "nx2 handle: shader {:#x} handle program {} reads texture {:#x} of type {}",
                    env.ProgramAddress(), cbuf.handle_program, *handle, static_cast<u32>(result));
    }
    return result;
}
static inline TexturePixelFormat ReadTexturePixelFormatCached(Environment& env,
                                                              const ConstBufferAddr& cbuf) {
    const std::optional<u32> handle{HandleOf(env, cbuf)};
    return handle ? env.ReadTexturePixelFormat(*handle) : TexturePixelFormat::A8B8G8R8_UNORM;
}
static inline bool IsTexturePixelFormatIntegerCached(Environment& env,
                                                     const ConstBufferAddr& cbuf) {
    const std::optional<u32> handle{HandleOf(env, cbuf)};
    const bool is_integer{handle && env.IsTexturePixelFormatInteger(*handle)};
    static std::atomic<u32> reports{};
    if (is_integer && cbuf.handle_program != ~0U &&
        reports.fetch_add(1, std::memory_order_relaxed) < 64) {
        LOG_WARNING(Shader,
                    "nx2 handle: shader {:#x} handle program {} reads integer texture {:#x}",
                    env.ProgramAddress(), cbuf.handle_program, *handle);
    }
    return is_integer;
}

std::optional<ConstBufferAddr> Track(const IR::Value& value, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block);
static inline std::optional<ConstBufferAddr> TrackCached(const IR::Value& v, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    if (const IR::Inst* key = v.TryInstRecursive()) {
        if (auto it = env.track_cache.find(key); it != env.track_cache.end()) return it->second;
        auto found = Track(v, env, host_info, block);
        if (found) env.track_cache.emplace(key, *found);
        return found;
    }
    return Track(v, env, host_info, block);
}

std::optional<ConstBufferAddr> TryGetConstBuffer(const IR::Inst* inst, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block);

bool IsMemoryLoad(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::LoadGlobalU8: case IR::Opcode::LoadGlobalS8: case IR::Opcode::LoadGlobalU16:
    case IR::Opcode::LoadGlobalS16: case IR::Opcode::LoadGlobal32: case IR::Opcode::LoadGlobal64:
    case IR::Opcode::LoadGlobal128: case IR::Opcode::LoadStorageU8: case IR::Opcode::LoadStorageS8:
    case IR::Opcode::LoadStorageU16: case IR::Opcode::LoadStorageS16: case IR::Opcode::LoadStorage32:
    case IR::Opcode::LoadStorage64: case IR::Opcode::LoadStorage128: case IR::Opcode::LoadLocal:
    case IR::Opcode::LoadSharedU8: case IR::Opcode::LoadSharedS8: case IR::Opcode::LoadSharedU16:
    case IR::Opcode::LoadSharedS16: case IR::Opcode::LoadSharedU32: case IR::Opcode::LoadSharedU64:
    case IR::Opcode::LoadSharedU128:
        return true;
    default:
        return false;
    }
}

bool IsFloatValue(const IR::Inst& inst) {
    constexpr IR::Type floats{IR::Type::F16 | IR::Type::F32 | IR::Type::F64 | IR::Type::F16x2 |
                              IR::Type::F16x3 | IR::Type::F16x4 | IR::Type::F32x2 |
                              IR::Type::F32x3 | IR::Type::F32x4 | IR::Type::F64x2 |
                              IR::Type::F64x3 | IR::Type::F64x4};
    return (inst.Type() & floats) != IR::Type::Void;
}

bool ReadsCbufAtDynamicOffset(const IR::Value& value) {
    const IR::Value resolved{value.Resolve()};
    if (resolved.IsImmediate()) {
        return false;
    }
    const IR::Inst* const inst{resolved.InstRecursive()};
    return inst->GetOpcode() == IR::Opcode::GetCbufU32 && !inst->Arg(1).Resolve().IsImmediate();
}

std::optional<ConstBufferAddr> Track(const IR::Value& value, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    // A value loaded from memory is not a constant buffer word, whatever its address is built
    // from: the search does not look into a load's operands (a handle read from a storage buffer
    // would otherwise be taken from the buffer's address in the constant buffer). With
    // EDEN_NX2_TABLE_TRACKING, nor into a texture instruction or floating-point math, from which no
    // handle is made (from Lichii).
    const bool table_tracking{TableTrackingEnabled()};
    const IR::Value start{ResolveConditionalPhi(value, block)};
    if (start.IsImmediate()) {
        return std::nullopt;
    }
    std::unordered_set<const IR::Inst*> visited;
    std::queue<const IR::Inst*> queue;
    queue.push(start.InstRecursive());
    visited.insert(start.InstRecursive());
    while (!queue.empty()) {
        const IR::Inst* const inst{queue.front()};
        queue.pop();
        if (const std::optional result = TryGetConstBuffer(inst, env, host_info, block)) {
            return result;
        }
        // table[dynamic] | word: the word alone is not the handle.
        if (table_tracking && inst->GetOpcode() == IR::Opcode::BitwiseOr32 &&
            (ReadsCbufAtDynamicOffset(inst->Arg(0)) || ReadsCbufAtDynamicOffset(inst->Arg(1)))) {
            return std::nullopt;
        }
        if (IsMemoryLoad(inst->GetOpcode()) ||
            (table_tracking && (IsTextureInstruction(*inst) || IsFloatValue(*inst)))) {
            continue;
        }
        for (size_t arg = inst->NumArgs(); arg--;) {
            const IR::Value arg_value{ResolveConditionalPhi(inst->Arg(arg), block)};
            if (arg_value.IsImmediate()) {
                continue;
            }
            const IR::Inst* const arg_inst{arg_value.InstRecursive()};
            if (visited.insert(arg_inst).second) {
                queue.push(arg_inst);
            }
        }
    }
    return std::nullopt;
}

// Builds a handle program (shader_info.h) for a value computed from constant buffer and storage
// buffer words; false when the value depends on anything else.
thread_local IR::Opcode g_handle_failure{IR::Opcode::Void}; // the first operation not supported

bool IsUndefined(IR::Opcode opcode) {
    return opcode == IR::Opcode::UndefU1 || opcode == IR::Opcode::UndefU8 ||
           opcode == IR::Opcode::UndefU16 || opcode == IR::Opcode::UndefU32 ||
           opcode == IR::Opcode::UndefU64;
}

// Values already emitted by the program being built, by the slot that keeps them.
thread_local std::unordered_map<const IR::Inst*, u32>* g_handle_slots{};
thread_local u32 g_handle_slot_count{};

// Booleans the handle depends on that no program can compute (a float comparison of the pixel's
// depth picking a shadow cascade): each is a leaf, and the handle a descriptor array with one
// element per combination of their values, indexed in the shader. Null when not allowed.
constexpr u32 MAX_HANDLE_LEAVES = 6;
constexpr u32 HANDLE_LEAF_OP = 0x4c454146; // in programs being built only, operand: leaf index
thread_local std::vector<const IR::Inst*>* g_handle_leaves{};
thread_local const IR::Inst* g_handle_use{};

// A handle read from a table at an index each invocation has for itself (Ocarina of Time's lights:
// the index comes from the pixel's light list, the handle from the light's table entry). Not null:
// the value scaled to the table offset may be what no program can compute. It becomes the element
// index of a descriptor array of the table's handles (HandleOp::Index). Idea from Lichii.
thread_local IR::Value* g_handle_index{};
thread_local int g_handle_load_depth{}; // the memory reads whose address is being built

// The blocks of the program the pass runs on, entry first (for AvailableAt).
thread_local const IR::BlockList* g_handle_blocks{};
// Why the last leaf was refused (diagnostics).
thread_local std::string_view g_handle_leaf_refusal;

// Diagnostics: the instructions being built, outermost first, and the chain that last reached
// an instruction already being built (a loop-carried value).
thread_local std::vector<const IR::Inst*> g_handle_path;
thread_local std::string g_handle_cycle;

std::string DescribeHandleInst(const IR::Inst* inst) {
    std::string text{fmt::format("{}", inst->GetOpcode())};
    if (inst->GetOpcode() != IR::Opcode::Phi) {
        return text;
    }
    text += '(';
    for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
        const IR::Value value{inst->Arg(arg)};
        text += arg > 0 ? ", " : "";
        text += value.IsImmediate() ? fmt::format("{:#x}", value.U32())
                                    : fmt::format("{}", value.InstRecursive()->GetOpcode());
    }
    return text + ')';
}

// A boolean the handle depends on, two operands deep: what decides the per-pixel choice.
std::string DescribeHandleLeaf(const IR::Value& value, int depth = 0) {
    if (value.IsImmediate()) {
        switch (value.Type()) {
        case IR::Type::Attribute:
            return fmt::format("{}", value.Attribute());
        case IR::Type::U1:
            return value.U1() ? "true" : "false";
        case IR::Type::F32:
            return fmt::format("{}", value.F32());
        default:
            return fmt::format("{:#x}", value.U32());
        }
    }
    const IR::Inst* const inst{value.InstRecursive()};
    std::string text{fmt::format("{}", inst->GetOpcode())};
    if (depth >= 2 || inst->NumArgs() == 0) {
        return text;
    }
    text += '(';
    for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
        text += arg > 0 ? ", " : "";
        text += DescribeHandleLeaf(inst->Arg(arg), depth + 1);
    }
    return text + ')';
}

bool BuildHandleNode(const IR::Value& value, std::vector<u32>& code, int& budget,
                     const IR::Block* block);
std::optional<IR::Value> SpilledWord(const IR::Inst& load);

bool BuildHandleProgram(const IR::Value& value, std::vector<u32>& code, int& budget,
                        const IR::Block* block) {
    using Op = HandleOp;
    if (value.IsImmediate()) {
        return BuildHandleNode(value, code, budget, block);
    }
    std::unordered_map<const IR::Inst*, u32> local_slots;
    const bool outermost = g_handle_slots == nullptr;
    if (outermost) {
        g_handle_slots = &local_slots;
        g_handle_slot_count = 0;
    }
    const IR::Inst* const inst{value.InstRecursive()};
    bool result;
    if (const auto it = g_handle_slots->find(inst); it != g_handle_slots->end()) {
        if (it->second == ~0U) {
            // Reached again while building it: a loop carries the value, which no single
            // evaluation can give.
            g_handle_failure = IR::Opcode::Phi;
            if (g_handle_cycle.empty()) {
                const auto first{std::ranges::find(g_handle_path, inst)};
                for (auto path_it = first; path_it != g_handle_path.end(); ++path_it) {
                    g_handle_cycle += DescribeHandleInst(*path_it) + " <- ";
                }
                g_handle_cycle += DescribeHandleInst(inst);
                if (g_handle_cycle.size() > 1024) {
                    g_handle_cycle = "... " + g_handle_cycle.substr(g_handle_cycle.size() - 1024);
                }
            }
            result = false;
        } else {
            code.push_back(static_cast<u32>(Op::Load));
            code.push_back(it->second);
            result = true;
        }
    } else {
        g_handle_slots->emplace(inst, ~0U);
        g_handle_path.push_back(inst);
        const size_t start = code.size();
        const u32 first_slot = g_handle_slot_count;
        const IR::Value index_before{g_handle_index ? *g_handle_index : IR::Value{}};
        result = BuildHandleNode(value, code, budget, block);
        g_handle_path.pop_back();
        g_handle_slots->erase(inst);
        if (!result) {
            // The slots the dropped code wrote and the index it took go with it.
            code.resize(start);
            std::erase_if(*g_handle_slots, [first_slot](const auto& entry) {
                return entry.second != ~0U && entry.second >= first_slot;
            });
            g_handle_slot_count = first_slot;
            if (g_handle_index) {
                *g_handle_index = index_before;
            }
        }
        if (result && inst->UseCount() > 1 && g_handle_slots->size() < 256) {
            const u32 slot = g_handle_slot_count++;
            g_handle_slots->emplace(inst, slot);
            code.push_back(static_cast<u32>(Op::Tee));
            code.push_back(slot);
        }
    }
    if (outermost) {
        g_handle_slots = nullptr;
    }
    return result;
}

bool BuildHandleNode(const IR::Value& value, std::vector<u32>& code, int& budget,
                     const IR::Block* block) {
    if (--budget < 0) {
        return false;
    }
    using Op = HandleOp;
    const auto emit = [&](Op op) { code.push_back(static_cast<u32>(op)); };
    if (value.IsImmediate()) {
        emit(Op::Immediate);
        code.push_back(value.Type() == IR::Type::U1 ? (value.U1() ? 1U : 0U) : value.U32());
        return true;
    }
    const IR::Inst* const inst{value.InstRecursive()};
    const auto build = [&](size_t arg) { return BuildHandleProgram(inst->Arg(arg), code, budget, block); };
    const auto binary = [&](Op op) {
        if (!build(0) || !build(1)) return false;
        emit(op);
        return true;
    };
    const auto unary = [&](Op op) {
        if (!build(0)) return false;
        emit(op);
        return true;
    };
    // A word of a constant buffer read or of a storage buffer load, at byte offset +extra.
    const auto load_word = [&](const IR::Inst* source, u32 extra) {
        const auto add_extra = [&] {
            if (extra != 0) {
                emit(Op::Immediate);
                code.push_back(extra);
                emit(Op::Add);
            }
        };
        const auto build_address = [&](const IR::Value& offset) {
            ++g_handle_load_depth;
            const bool built{BuildHandleProgram(offset, code, budget, block)};
            --g_handle_load_depth;
            return built;
        };
        switch (source->GetOpcode()) {
        case IR::Opcode::GetCbufU32:
        case IR::Opcode::GetCbufU32x2: {
            const IR::Value index{source->Arg(0)};
            const IR::Value offset{source->Arg(1)};
            if (!index.IsImmediate()) return false;
            if (offset.IsImmediate()) {
                emit(Op::Cbuf);
                code.push_back(index.U32());
                code.push_back(offset.U32() + extra);
                return true;
            }
            if (!build_address(offset)) return false;
            add_extra();
            emit(Op::CbufDynamic);
            code.push_back(index.U32());
            return true;
        }
        case IR::Opcode::LoadStorage32:
        case IR::Opcode::LoadStorage64:
        case IR::Opcode::LoadStorage128: {
            const IR::Value binding{source->Arg(0)};
            if (!binding.IsImmediate()) return false;
            if (!build_address(source->Arg(1))) return false;
            add_extra();
            emit(Op::Storage);
            code.push_back(binding.U32());
            return true;
        }
        default:
            return false;
        }
    };
    // An operand scaled to a byte offset, which may be the index of a handle table: only in the
    // address of the read that gives the handle, and one value for the whole program.
    const auto build_scaled = [&](size_t arg) {
        if (build(arg)) {
            return true;
        }
        const IR::Value operand{inst->Arg(arg)};
        if (!g_handle_index || g_handle_load_depth != 1 || operand.IsImmediate() ||
            operand.Type() != IR::Type::U32) {
            return false;
        }
        IR::Inst* const index{operand.InstRecursive()};
        if (!g_handle_index->IsEmpty()) {
            if (g_handle_index->InstRecursive() != index) {
                return false;
            }
        } else if (!g_handle_blocks ||
                   !AvailableAt(*g_handle_blocks, index, g_handle_use, block)) {
            g_handle_leaf_refusal = "a table index not available at the texture instruction";
            return false;
        } else {
            *g_handle_index = IR::Value{index};
        }
        emit(Op::Index);
        return true;
    };
    switch (inst->GetOpcode()) {
    case IR::Opcode::Identity:
    case IR::Opcode::ConditionRef:
    case IR::Opcode::ShuffleIndex: // a value made uniform (R2UR): the same in every lane
    case IR::Opcode::VoteAny:      // of a condition on per-draw words only, the same in every lane
    case IR::Opcode::VoteAll:
        return build(0);
    case IR::Opcode::GetCbufU32:
    case IR::Opcode::LoadStorage32:
        return load_word(inst, 0);
    case IR::Opcode::CompositeExtractU32x2: {
        const IR::Value element{inst->Arg(1)};
        if (!element.IsImmediate() || inst->Arg(0).IsImmediate()) return false;
        return load_word(inst->Arg(0).InstRecursive(), element.U32() * 4);
    }
    case IR::Opcode::CompositeExtractU32x4: {
        // A word of a 16-byte load (Ocarina of Time's shadow map handles)
        const IR::Value element{inst->Arg(1)};
        if (!element.IsImmediate() || inst->Arg(0).IsImmediate() ||
            inst->Arg(0).InstRecursive()->GetOpcode() != IR::Opcode::LoadStorage128) {
            g_handle_failure = inst->GetOpcode();
            return false;
        }
        return load_word(inst->Arg(0).InstRecursive(), element.U32() * 4);
    }
    case IR::Opcode::Phi: {
        // Keep the incoming value that is defined; of two, the one made uniform (the
        // register-to-uniform move a conditional block makes for the handle).
        const IR::Value resolved{ResolveConditionalPhi(value, block)};
        if (resolved.IsImmediate() || resolved.InstRecursive() != inst) {
            return BuildHandleProgram(resolved, code, budget, block);
        }
        // An incoming value that is the Phi itself (a loop leaving it unchanged) adds nothing,
        // and neither does an undefined one.
        const auto adds_nothing = [&](size_t arg) {
            const IR::Value incoming{inst->Arg(arg)};
            return !incoming.IsImmediate() && (incoming.InstRecursive() == inst ||
                                               IsUndefined(incoming.InstRecursive()->GetOpcode()));
        };
        std::optional<size_t> chosen;
        for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
            const IR::Value incoming{inst->Arg(arg)};
            if (adds_nothing(arg)) {
                continue;
            }
            IR::Value probe{incoming};
            bool shuffled = false;
            for (int depth = 0; depth < 8 && !probe.IsImmediate(); ++depth) {
                const IR::Inst* const probe_inst{probe.InstRecursive()};
                if (probe_inst->GetOpcode() == IR::Opcode::ShuffleIndex) {
                    shuffled = true;
                    break;
                }
                if (probe_inst->GetOpcode() != IR::Opcode::Identity) break;
                probe = probe_inst->Arg(0);
            }
            if (!chosen || shuffled) chosen = arg;
        }
        if (chosen && build(*chosen)) {
            return true;
        }
        for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
            if (arg == chosen || adds_nothing(arg)) {
                continue;
            }
            if (build(arg)) {
                return true;
            }
        }
        if (!chosen) {
            // Only undefined values and itself: undefined, taken as zero like UndefU32.
            emit(Op::Immediate);
            code.push_back(0);
            return true;
        }
        return false;
    }
    case IR::Opcode::IAdd32: return binary(Op::Add);
    case IR::Opcode::ISub32: return binary(Op::Sub);
    case IR::Opcode::IMul32:
        if (!build_scaled(0) || !build_scaled(1)) return false;
        emit(Op::Mul);
        return true;
    case IR::Opcode::BitwiseAnd32: return binary(Op::And);
    case IR::Opcode::BitwiseOr32: return binary(Op::Or);
    case IR::Opcode::BitwiseXor32: return binary(Op::Xor);
    case IR::Opcode::ShiftLeftLogical32:
        if (!build_scaled(0) || !build(1)) return false;
        emit(Op::Shl);
        return true;
    case IR::Opcode::ShiftRightLogical32: return binary(Op::Shr);
    case IR::Opcode::ShiftRightArithmetic32: return binary(Op::Sar);
    case IR::Opcode::INeg32: return unary(Op::Neg);
    case IR::Opcode::BitwiseNot32: return unary(Op::Not);
    case IR::Opcode::UMin32: return binary(Op::UMin);
    case IR::Opcode::UMax32: return binary(Op::UMax);
    case IR::Opcode::SMin32: return binary(Op::SMin);
    case IR::Opcode::SMax32: return binary(Op::SMax);
    case IR::Opcode::SLessThan: return binary(Op::SLt);
    case IR::Opcode::SLessThanEqual: return binary(Op::SLe);
    case IR::Opcode::SGreaterThan: return binary(Op::SGt);
    case IR::Opcode::SGreaterThanEqual: return binary(Op::SGe);
    case IR::Opcode::ULessThan: return binary(Op::ULt);
    case IR::Opcode::ULessThanEqual: return binary(Op::ULe);
    case IR::Opcode::UGreaterThan: return binary(Op::UGt);
    case IR::Opcode::UGreaterThanEqual: return binary(Op::UGe);
    case IR::Opcode::IEqual: return binary(Op::Eq);
    case IR::Opcode::INotEqual: return binary(Op::Ne);
    case IR::Opcode::LogicalAnd: return binary(Op::LAnd);
    case IR::Opcode::LogicalOr: return binary(Op::LOr);
    case IR::Opcode::LogicalXor: return binary(Op::LXor);
    case IR::Opcode::LogicalNot: return unary(Op::LNot);
    case IR::Opcode::GetZeroFromOp: // the flag a producing operation sets on its result
        if (!build(0)) return false;
        emit(Op::Immediate);
        code.push_back(0);
        emit(Op::Eq);
        return true;
    case IR::Opcode::GetSignFromOp:
        if (!build(0)) return false;
        emit(Op::Immediate);
        code.push_back(0);
        emit(Op::SLt);
        return true;
    case IR::Opcode::GetCarryFromOp: {
        // The carry of a 32-bit addition: the sum below an operand.
        const IR::Value op{inst->Arg(0)};
        if (op.IsImmediate() || op.InstRecursive()->GetOpcode() != IR::Opcode::IAdd32) {
            g_handle_failure = inst->GetOpcode();
            return false;
        }
        const IR::Inst* const add{op.InstRecursive()};
        if (!BuildHandleProgram(op, code, budget, block) ||
            !BuildHandleProgram(add->Arg(0), code, budget, block)) {
            return false;
        }
        emit(Op::ULt);
        return true;
    }
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastF32U32:
        return build(0);
    case IR::Opcode::UndefU1:
    case IR::Opcode::UndefU32:
        // Read before any write on some path: no value to compute, take zero.
        emit(Op::Immediate);
        code.push_back(0);
        return true;
    case IR::Opcode::BitFieldUExtract: {
        // (base >> offset) & ((1 << count) - 1), the shift by 32 giving the all-ones mask.
        const auto mask = [&] {
            emit(Op::Immediate);
            code.push_back(1);
            if (!build(2)) return false;
            emit(Op::Shl);
            emit(Op::Immediate);
            code.push_back(1);
            emit(Op::Sub);
            return true;
        };
        if (!build(0) || !build(1)) return false;
        emit(Op::Shr);
        if (!mask()) return false;
        emit(Op::And);
        return true;
    }
    case IR::Opcode::BitFieldSExtract: {
        // (base << (32 - offset - count)) >> (32 - count), arithmetic.
        if (!build(0)) return false;
        emit(Op::Immediate);
        code.push_back(32);
        if (!build(1)) return false;
        emit(Op::Sub);
        if (!build(2)) return false;
        emit(Op::Sub);
        emit(Op::Shl);
        emit(Op::Immediate);
        code.push_back(32);
        if (!build(2)) return false;
        emit(Op::Sub);
        emit(Op::Sar);
        return true;
    }
    case IR::Opcode::BitFieldInsert: {
        // (base & ~mask) | ((insert << offset) & mask), mask = ((1 << count) - 1) << offset.
        const auto mask = [&] {
            emit(Op::Immediate);
            code.push_back(1);
            if (!build(3)) return false;
            emit(Op::Shl);
            emit(Op::Immediate);
            code.push_back(1);
            emit(Op::Sub);
            if (!build(2)) return false;
            emit(Op::Shl);
            return true;
        };
        if (!build(0) || !mask()) return false;
        emit(Op::Not);
        emit(Op::And);
        if (!build(1) || !build(2)) return false;
        emit(Op::Shl);
        if (!mask()) return false;
        emit(Op::And);
        emit(Op::Or);
        return true;
    }
    case IR::Opcode::UClamp32:
    case IR::Opcode::SClamp32: {
        const bool is_signed = inst->GetOpcode() == IR::Opcode::SClamp32;
        if (!build(0) || !build(1)) return false;
        emit(is_signed ? Op::SMax : Op::UMax);
        if (!build(2)) return false;
        emit(is_signed ? Op::SMin : Op::UMin);
        return true;
    }
    case IR::Opcode::SelectU1:
    case IR::Opcode::SelectU32:
        if (!build(0) || !build(1) || !build(2)) return false;
        emit(Op::Select);
        return true;
    default:
        if (g_handle_leaves && inst->Type() == IR::Type::U1) {
            if (!g_handle_blocks || !AvailableAt(*g_handle_blocks, inst, g_handle_use, block)) {
                g_handle_leaf_refusal = "a boolean not available at the texture instruction";
                g_handle_failure = inst->GetOpcode();
                return false;
            }
            auto& leaves{*g_handle_leaves};
            auto it{std::ranges::find(leaves, inst)};
            if (it == leaves.end()) {
                if (leaves.size() >= 16) {
                    g_handle_leaf_refusal = "more than 16 booleans";
                    g_handle_failure = inst->GetOpcode();
                    return false;
                }
                leaves.push_back(inst);
                it = leaves.end() - 1;
            }
            code.push_back(HANDLE_LEAF_OP);
            code.push_back(static_cast<u32>(it - leaves.begin()));
            return true;
        }
        g_handle_failure = inst->GetOpcode();
        return false;
    case IR::Opcode::LoadSharedU32:
        if (g_handle_load_depth > 0) {
            if (const std::optional word{SpilledWord(*inst)}) {
                return BuildHandleProgram(*word, code, budget, block);
            }
        }
        g_handle_failure = inst->GetOpcode();
        return false;
    }
}

// The words of the operation `op` of a program, operands included.
size_t HandleOpWords(u32 op) {
    using Op = HandleOp;
    switch (static_cast<Op>(op)) {
    case Op::Cbuf:
        return 3;
    case Op::Immediate:
    case Op::CbufDynamic:
    case Op::Storage:
    case Op::Tee:
    case Op::Load:
        return 2;
    default:
        return op == HANDLE_LEAF_OP ? 2 : 1;
    }
}

// Drops the Tees ending a program, which keep its result for nothing: samples reaching one handle
// in different ways then share the program and the descriptor.
void TrimTrailingTees(std::vector<u32>& code) {
    size_t end{};
    for (size_t pc = 0; pc < code.size();) {
        const u32 op{code[pc]};
        pc += HandleOpWords(op);
        if (op != static_cast<u32>(HandleOp::Tee)) {
            end = pc;
        }
    }
    code.resize(end);
}

// The program with its leaves set to the bits of `values`.
std::vector<u32> FixHandleLeaves(std::vector<u32> code, u32 values) {
    using Op = HandleOp;
    for (size_t pc = 0; pc < code.size();) {
        const u32 op{code[pc]};
        if (op == HANDLE_LEAF_OP) {
            code[pc] = static_cast<u32>(Op::Immediate);
            code[pc + 1] = (values >> code[pc + 1]) & 1;
        }
        pc += HandleOpWords(op);
    }
    return code;
}

// Programs built while making the texture instructions of the pass running on this thread.
thread_local std::vector<std::vector<u32>>* g_handle_programs{};

// The block of each instruction and the immediate dominator of each block of the program the
// pass on this thread runs on, built when a handle program first needs them (Cooper, Harvey and
// Kennedy, over post order numbers).
class Dominance {
public:
    explicit Dominance(const IR::Program& program) : order{program.post_order_blocks} {
        for (size_t number = 0; number < order.size(); ++number) {
            numbers.emplace(order[number], number);
            for (const IR::Inst& inst : order[number]->Instructions()) {
                blocks.emplace(&inst, order[number]);
            }
        }
        idom.assign(order.size(), NONE);
        if (order.empty()) {
            return;
        }
        const size_t entry{order.size() - 1};
        idom[entry] = entry;
        const auto intersect = [this](size_t lhs, size_t rhs) {
            while (lhs != rhs) {
                while (lhs < rhs) lhs = idom[lhs];
                while (rhs < lhs) rhs = idom[rhs];
            }
            return lhs;
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t number = entry; number-- > 0;) {
                size_t dominator{NONE};
                for (const IR::Block* const predecessor : order[number]->ImmPredecessors()) {
                    const auto it{numbers.find(predecessor)};
                    if (it == numbers.end() || idom[it->second] == NONE) {
                        continue;
                    }
                    dominator = dominator == NONE ? it->second : intersect(it->second, dominator);
                }
                if (dominator != idom[number]) {
                    idom[number] = dominator;
                    changed = true;
                }
            }
        }
    }

    /// Whether def runs before use on every path to use.
    [[nodiscard]] bool Dominates(const IR::Inst* def, const IR::Inst* use) const {
        const auto def_block{blocks.find(def)};
        const auto use_block{blocks.find(use)};
        if (def_block == blocks.end() || use_block == blocks.end()) {
            return false;
        }
        if (def_block->second == use_block->second) {
            for (const IR::Inst& inst : def_block->second->Instructions()) {
                if (&inst == def) return true;
                if (&inst == use) return false;
            }
            return false;
        }
        const size_t target{numbers.at(def_block->second)};
        for (size_t number = numbers.at(use_block->second); idom[number] != NONE;) {
            if (idom[number] == number) {
                return false; // the entry
            }
            number = idom[number];
            if (number == target) {
                return true;
            }
        }
        return false;
    }

private:
    static constexpr size_t NONE{~size_t{0}};
    const IR::BlockList& order;
    std::unordered_map<const IR::Block*, size_t> numbers;
    std::unordered_map<const IR::Inst*, const IR::Block*> blocks;
    std::vector<size_t> idom;
};

thread_local const IR::Program* g_program{};
thread_local std::optional<Dominance> g_dominance;

// The one value a web of Phis carries (a stack pointer through loops), else the value itself.
IR::Value ThroughPhis(const IR::Value& value) {
    const IR::Value start{value.Resolve()};
    std::optional<IR::Value> leaf;
    std::unordered_set<const IR::Inst*> visited;
    std::vector<IR::Value> pending{start};
    while (!pending.empty()) {
        const IR::Value current{pending.back().Resolve()};
        pending.pop_back();
        if (!current.IsImmediate() && current.InstRecursive()->GetOpcode() == IR::Opcode::Phi) {
            const IR::Inst* const phi{current.InstRecursive()};
            if (visited.insert(phi).second) {
                for (size_t arg = 0; arg < phi->NumArgs(); ++arg) {
                    pending.push_back(phi->Arg(arg));
                }
            }
            continue;
        }
        if (leaf && !(*leaf == current)) {
            return start;
        }
        leaf = current;
    }
    return leaf ? *leaf : start;
}

std::pair<const IR::Inst*, u32> SharedAddress(const IR::Value& address) {
    const IR::Value value{ThroughPhis(address)};
    if (value.IsImmediate()) {
        return {nullptr, value.U32()};
    }
    const IR::Inst* const inst{value.InstRecursive()};
    if (inst->GetOpcode() == IR::Opcode::IAdd32) {
        const IR::Value lhs{ThroughPhis(inst->Arg(0))};
        const IR::Value rhs{ThroughPhis(inst->Arg(1))};
        if (rhs.IsImmediate() && !lhs.IsImmediate()) {
            return {lhs.InstRecursive(), rhs.U32()};
        }
        if (lhs.IsImmediate() && !rhs.IsImmediate()) {
            return {rhs.InstRecursive(), lhs.U32()};
        }
    }
    return {inst, 0};
}

// The value of the only store a shared memory load can read: one 32-bit store to its address
// that runs before it, with every other shared memory write provably elsewhere.
std::optional<IR::Value> SpilledWord(const IR::Inst& load) {
    if (g_program == nullptr) {
        return std::nullopt;
    }
    const auto [base, offset]{SharedAddress(load.Arg(0))};
    const IR::Inst* store{};
    bool has_other_offset{};
    bool has_barrier{};
    for (const IR::Block* const block : g_program->post_order_blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::Barrier:
            case IR::Opcode::WorkgroupMemoryBarrier:
                has_barrier = true;
                break;
            case IR::Opcode::WriteSharedU32: {
                const auto [write_base, write_offset]{SharedAddress(inst.Arg(0))};
                if (write_base != base) {
                    return std::nullopt;
                }
                if (write_offset == offset) {
                    if (store != nullptr) {
                        return std::nullopt;
                    }
                    store = &inst;
                } else if (write_offset - offset + 3 < 7) {
                    return std::nullopt; // a partial overlap
                } else {
                    has_other_offset = true;
                }
                break;
            }
            case IR::Opcode::WriteSharedU8:
            case IR::Opcode::WriteSharedU16:
            case IR::Opcode::WriteSharedU64:
            case IR::Opcode::WriteSharedU128:
            case IR::Opcode::SharedAtomicIAdd32:
            case IR::Opcode::SharedAtomicSMin32:
            case IR::Opcode::SharedAtomicUMin32:
            case IR::Opcode::SharedAtomicSMax32:
            case IR::Opcode::SharedAtomicUMax32:
            case IR::Opcode::SharedAtomicInc32:
            case IR::Opcode::SharedAtomicDec32:
            case IR::Opcode::SharedAtomicAnd32:
            case IR::Opcode::SharedAtomicOr32:
            case IR::Opcode::SharedAtomicXor32:
            case IR::Opcode::SharedAtomicExchange32:
            case IR::Opcode::SharedAtomicExchange64:
            case IR::Opcode::SharedAtomicExchange32x2:
                return std::nullopt;
            default:
                break;
            }
        }
    }
    if (store == nullptr || (base != nullptr && has_barrier && has_other_offset)) {
        return std::nullopt;
    }
    if (!g_dominance) {
        g_dominance.emplace(*g_program);
    }
    if (!g_dominance->Dominates(store, &load)) {
        return std::nullopt;
    }
    return store->Arg(1);
}

std::optional<u32> TryGetConstant(IR::Value& value, Environment& env) {
    const IR::Inst* inst = value.InstRecursive();
    if (inst->GetOpcode() != IR::Opcode::GetCbufU32) {
        return std::nullopt;
    }
    const IR::Value index{inst->Arg(0)};
    const IR::Value offset{inst->Arg(1)};
    if (!index.IsImmediate()) {
        return std::nullopt;
    }
    if (!offset.IsImmediate()) {
        return std::nullopt;
    }
    const auto index_number = index.U32();
    if (index_number != 1) {
        return std::nullopt;
    }
    const auto offset_number = offset.U32();
    return ReadCbufCached(env, index_number, offset_number);
}

std::optional<ConstBufferAddr> TryGetConstBuffer(const IR::Inst* inst, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    switch (inst->GetOpcode()) {
    default:
        return std::nullopt;
    case IR::Opcode::BitwiseOr32: {
        std::optional lhs{TrackCached(inst->Arg(0), env, host_info, block)};
        std::optional rhs{TrackCached(inst->Arg(1), env, host_info, block)};
        if (!lhs || !rhs) {
            return std::nullopt;
        }
        if (lhs->has_secondary || rhs->has_secondary) {
            return std::nullopt;
        }
        if (lhs->count > 1 || rhs->count > 1) {
            return std::nullopt;
        }
        if (lhs->shift_left > 0 || lhs->index > rhs->index || lhs->offset > rhs->offset) {
            std::swap(lhs, rhs);
        }
        return ConstBufferAddr{
            .index = lhs->index,
            .offset = lhs->offset,
            .shift_left = lhs->shift_left,
            .secondary_index = rhs->index,
            .secondary_offset = rhs->offset,
            .secondary_shift_left = rhs->shift_left,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = true,
        };
    }
    case IR::Opcode::ShiftLeftLogical32: {
        const IR::Value shift{inst->Arg(1)};
        if (!shift.IsImmediate()) {
            return std::nullopt;
        }
        std::optional lhs{TrackCached(inst->Arg(0), env, host_info, block)};
        if (lhs) {
            lhs->shift_left = shift.U32();
        }
        return lhs;
    }
    case IR::Opcode::BitwiseAnd32: {
        IR::Value op1{inst->Arg(0)};
        IR::Value op2{inst->Arg(1)};
        if (op1.IsImmediate()) {
            std::swap(op1, op2);
        }
        if (!op2.IsImmediate() && !op1.IsImmediate()) {
            do {
                auto try_index = TryGetConstant(op1, env);
                if (try_index) {
                    op1 = op2;
                    op2 = IR::Value{*try_index};
                    break;
                }
                auto try_index_2 = TryGetConstant(op2, env);
                if (try_index_2) {
                    op2 = IR::Value{*try_index_2};
                    break;
                }
                return std::nullopt;
            } while (false);
        }
        std::optional lhs{TrackCached(op1, env, host_info, block)};
        if (lhs) {
            lhs->shift_left = static_cast<u32>(std::countr_zero(op2.U32()));
        }
        return lhs;
        break;
    }
    case IR::Opcode::GetCbufU32x2:
    case IR::Opcode::GetCbufU32:
        break;
    }
    const IR::Value index{inst->Arg(0)};
    const IR::Value offset{inst->Arg(1)};
    if (!index.IsImmediate()) {
        // Reading a bindless texture from variable indices is valid
        // but not supported here at the moment
        return std::nullopt;
    }
    if (offset.IsImmediate()) {
        return ConstBufferAddr{
            .index = index.U32(),
            .offset = offset.U32(),
            .shift_left = 0,
            .secondary_index = 0,
            .secondary_offset = 0,
            .secondary_shift_left = 0,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = false,
        };
    }
    IR::Inst* const offset_inst{offset.InstRecursive()};
    if (offset_inst->GetOpcode() != IR::Opcode::IAdd32) {
        return std::nullopt;
    }
    u32 base_offset{};
    IR::U32 dynamic_offset;
    if (offset_inst->Arg(0).IsImmediate()) {
        base_offset = offset_inst->Arg(0).U32();
        dynamic_offset = IR::U32{offset_inst->Arg(1)};
    } else if (offset_inst->Arg(1).IsImmediate()) {
        base_offset = offset_inst->Arg(1).U32();
        dynamic_offset = IR::U32{offset_inst->Arg(0)};
    } else {
        return std::nullopt;
    }
    auto const size_shift = DynamicDescriptorSizeShift(dynamic_offset);
    auto const sampled_limit = (std::max)(1U, (std::min)(host_info.max_per_stage_descriptor_sampled_images,
                                                         host_info.max_descriptor_set_sampled_images));
    auto const resource_limit = (std::max)(1U, host_info.max_per_stage_resources);
    return ConstBufferAddr{
        .index = index.U32(),
        .offset = base_offset,
        .shift_left = 0,
        .secondary_index = 0,
        .secondary_offset = 0,
        .secondary_shift_left = 0,
        .dynamic_offset = dynamic_offset,
        .count = (std::min)(DynamicDescriptorCount(base_offset, size_shift,
                                                   (std::min)({DESCRIPTOR_MAX_COUNT, sampled_limit,
                                                               resource_limit})),
                            DynamicDescriptorIndexLimit(dynamic_offset, size_shift)),
        .has_secondary = false,
    };
}

// The constant buffer word a value reads, by index and byte offset.
std::optional<std::pair<u32, u32>> CbufWord(const IR::Value& value) {
    const IR::Value resolved{value.Resolve()};
    if (resolved.IsImmediate()) {
        return std::nullopt;
    }
    const IR::Inst* const inst{resolved.InstRecursive()};
    const auto read_at = [](const IR::Inst* read, u32 extra) -> std::optional<std::pair<u32, u32>> {
        const IR::Value index{read->Arg(0).Resolve()};
        const IR::Value offset{read->Arg(1).Resolve()};
        if (!index.IsImmediate() || !offset.IsImmediate()) {
            return std::nullopt;
        }
        return std::pair{index.U32(), offset.U32() + extra};
    };
    if (inst->GetOpcode() == IR::Opcode::GetCbufU32) {
        return read_at(inst, 0);
    }
    if (inst->GetOpcode() == IR::Opcode::CompositeExtractU32x2) {
        const IR::Value vector{inst->Arg(0).Resolve()};
        const IR::Value element{inst->Arg(1).Resolve()};
        if (vector.IsImmediate() || !element.IsImmediate() ||
            vector.InstRecursive()->GetOpcode() != IR::Opcode::GetCbufU32x2) {
            return std::nullopt;
        }
        return read_at(vector.InstRecursive(), element.U32() * 4);
    }
    return std::nullopt;
}

// A word plus a constant: the word and the constant.
std::optional<std::pair<IR::Value, u32>> SplitConstantAdd(const IR::Value& value) {
    const IR::Value resolved{value.Resolve()};
    if (!resolved.IsImmediate()) {
        const IR::Inst* const inst{resolved.InstRecursive()};
        if (inst->GetOpcode() == IR::Opcode::IAdd32) {
            const IR::Value lhs{inst->Arg(0).Resolve()};
            const IR::Value rhs{inst->Arg(1).Resolve()};
            if (rhs.IsImmediate() && !lhs.IsImmediate()) {
                return std::pair{lhs, rhs.U32()};
            }
            if (lhs.IsImmediate() && !rhs.IsImmediate()) {
                return std::pair{rhs, lhs.U32()};
            }
        }
    }
    return std::pair{resolved, 0U};
}

// A handle read from GPU memory at a pointer in a constant buffer plus a constant, as a storage
// buffer word (what GlobalMemoryToStorageBufferPass makes of the load) or a global load.
std::optional<ConstBufferAddr> TrackMemoryHandle(const IR::Value& handle) {
    const IR::Value resolved{ResolveCarriedValue(handle)};
    if (resolved.IsImmediate()) {
        return std::nullopt;
    }
    const IR::Inst* const load{resolved.InstRecursive()};
    std::optional<std::pair<u32, u32>> pointer;
    u32 memory_offset{};
    if (load->GetOpcode() == IR::Opcode::LoadStorage32) {
        // offset = low pointer word + constant - (low pointer word & alignment mask)
        const IR::Value offset{load->Arg(1).Resolve()};
        if (offset.IsImmediate() || offset.InstRecursive()->GetOpcode() != IR::Opcode::ISub32) {
            return std::nullopt;
        }
        const IR::Inst* const sub{offset.InstRecursive()};
        const auto split{SplitConstantAdd(sub->Arg(0))};
        const IR::Value base{sub->Arg(1).Resolve()};
        if (!split || base.IsImmediate() ||
            base.InstRecursive()->GetOpcode() != IR::Opcode::BitwiseAnd32) {
            return std::nullopt;
        }
        const IR::Inst* const mask{base.InstRecursive()};
        std::optional<std::pair<u32, u32>> base_word{CbufWord(mask->Arg(0))};
        if (!base_word) {
            base_word = CbufWord(mask->Arg(1));
        }
        pointer = CbufWord(split->first);
        if (!pointer || pointer != base_word) {
            return std::nullopt;
        }
        memory_offset = split->second;
    } else if (load->GetOpcode() == IR::Opcode::LoadGlobal32) {
        IR::Value address{load->Arg(0).Resolve()};
        if (address.IsImmediate()) {
            return std::nullopt;
        }
        if (address.InstRecursive()->GetOpcode() == IR::Opcode::IAdd64) {
            const IR::Value added{address.InstRecursive()->Arg(1).Resolve()};
            if (!added.IsImmediate()) {
                return std::nullopt;
            }
            memory_offset = static_cast<u32>(added.U64());
            address = address.InstRecursive()->Arg(0).Resolve();
            if (address.IsImmediate()) {
                return std::nullopt;
            }
        }
        if (address.InstRecursive()->GetOpcode() == IR::Opcode::PackUint2x32) {
            address = address.InstRecursive()->Arg(0).Resolve();
            if (address.IsImmediate()) {
                return std::nullopt;
            }
        }
        const IR::Inst* const vector{address.InstRecursive()};
        if (vector->GetOpcode() != IR::Opcode::CompositeConstructU32x2) {
            return std::nullopt;
        }
        pointer = CbufWord(vector->Arg(0));
        const std::optional<std::pair<u32, u32>> high{CbufWord(vector->Arg(1))};
        if (!pointer || !high || high->first != pointer->first ||
            high->second != pointer->second + 4) {
            return std::nullopt;
        }
    } else {
        return std::nullopt;
    }
    return ConstBufferAddr{
        .index = pointer->first,
        .offset = pointer->second,
        .shift_left = 0,
        .secondary_index = 0,
        .secondary_offset = 0,
        .secondary_shift_left = 0,
        .dynamic_offset = {},
        .count = 1,
        .has_secondary = false,
        .memory_offset = memory_offset,
    };
}

// Logs, a limited number of times, how bindless handles that could not be traced to a constant
// buffer word are given (diagnostics).
bool IsStorageImage(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::BindlessImageRead:
    case IR::Opcode::BindlessImageWrite:
    case IR::Opcode::BindlessImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicExchange32:
        return true;
    default:
        return false;
    }
}

template <typename... Args>
void ReportHandle(std::atomic<u32>& reports, fmt::format_string<Args...> format, Args&&... args) {
    if (reports.fetch_add(1, std::memory_order_relaxed) < 128) {
        LOG_WARNING(Shader, "nx2 handle: {}", fmt::format(format, std::forward<Args>(args)...));
    }
}

TextureInst MakeInst(Environment& env, IR::Block* block, IR::Inst& inst, const HostTranslateInfo& host_info) {
    ConstBufferAddr addr;
    if (IsBindless(inst) && inst.Flags<IR::TextureInstInfo>().type != TextureType::Buffer &&
        TableTrackingEnabled()) {
        // A handle the program reads from GPU memory (The Duskbloods' grading table and lighting
        // inputs): read at each draw and dispatch, through the pointer.
        // A word read from memory or'ed with a constant buffer word is the constant buffer word's
        // sampler bits: Track takes the constant buffer word alone.
        if (const std::optional<ConstBufferAddr> memory{TrackMemoryHandle(inst.Arg(0))}) {
            return TextureInst{
                .cbuf = *memory,
                .inst = &inst,
                .block = block,
            };
        }
    }
    if (IsBindless(inst)) {
        const std::optional<ConstBufferAddr> track_addr{TrackCached(inst.Arg(0), env, host_info, block)};

        if (track_addr) {
            addr = *track_addr;
        } else {
            // Read from a storage buffer (a handle table): computed for each draw.
            std::vector<u32> code;
            int budget = 4096;
            g_handle_failure = IR::Opcode::Void;
            g_handle_cycle.clear();
            g_handle_leaf_refusal = {};
            std::vector<const IR::Inst*> leaves;
            g_handle_leaves = &leaves;
            g_handle_use = &inst;
            SCOPE_EXIT {
                g_handle_leaves = nullptr;
                g_handle_use = nullptr;
            };
            // Only sampled textures take a computed handle: image descriptors have no field for it.
            const bool storage_image{IsStorageImage(inst.GetOpcode())};
            const bool computable{g_handle_programs && !storage_image};
            bool built{computable && BuildHandleProgram(inst.Arg(0), code, budget, block)};
            IR::Value table_index{};
            if (!built && computable && host_info.support_handle_table_arrays) {
                code.clear();
                leaves.clear();
                budget = 4096;
                g_handle_leaves = nullptr;
                g_handle_index = &table_index;
                built = BuildHandleProgram(inst.Arg(0), code, budget, block);
                g_handle_index = nullptr;
            }
            if (!built) {
                // Not computable for a whole draw (a handle that changes in a loop): keep the
                // earlier search through loads, which at least gives the shader a texture.
                const std::optional<ConstBufferAddr> legacy{IR::BreadthFirstSearch(inst.Arg(0),
                    [&env, &host_info, block](const IR::Inst* candidate) {
                        return TryGetConstBuffer(candidate, env, host_info, block);
                    }, [&](IR::Value operand) { return ResolveConditionalPhi(operand, block); })};
                if (!legacy) {
                    throw NotImplementedException("Failed to track bindless texture constant buffer (stopped at {}, budget {})",
                                                  g_handle_failure, budget);
                }
                static std::atomic<u32> legacy_reports{};
                std::string handle;
                if (legacy_reports.load(std::memory_order_relaxed) < 128) {
                    DescribeValue(handle, inst.Arg(0), 9);
                }
                ReportHandle(legacy_reports,
                             "shader {:#x} {} reads a bindless texture handle not computable per "
                             "draw (stopped at {}{}{}); using cbuf{}[{:#x}] as before{}{}; handle: {}",
                             env.ProgramAddress(), inst.GetOpcode(),
                             storage_image ? IR::Opcode::BindlessImageRead : g_handle_failure,
                             g_handle_leaf_refusal.empty() ? "" : ": ", g_handle_leaf_refusal,
                             legacy->index, legacy->offset,
                             g_handle_cycle.empty() ? "" : "; loop: ", g_handle_cycle, handle);
                return TextureInst{.cbuf = *legacy, .inst = &inst, .block = block};
            }
            // One descriptor per combination of the leaves, within the host's limits.
            const u32 sampled_limit{(std::max)(1U, (std::min)(host_info.max_per_stage_descriptor_sampled_images,
                                                             host_info.max_descriptor_set_sampled_images))};
            if (leaves.size() > MAX_HANDLE_LEAVES || (1U << leaves.size()) > sampled_limit) {
                const std::optional<ConstBufferAddr> legacy{IR::BreadthFirstSearch(inst.Arg(0),
                    [&env, &host_info, block](const IR::Inst* candidate) {
                        return TryGetConstBuffer(candidate, env, host_info, block);
                    }, [&](IR::Value operand) { return ResolveConditionalPhi(operand, block); })};
                if (!legacy) {
                    throw NotImplementedException("Failed to track bindless texture constant buffer ({} booleans)",
                                                  leaves.size());
                }
                static std::atomic<u32> leaf_reports{};
                ReportHandle(leaf_reports,
                             "shader {:#x} {} reads a bindless texture handle picked by {} booleans "
                             "(at most {}); using cbuf{}[{:#x}] as before",
                             env.ProgramAddress(), inst.GetOpcode(), leaves.size(),
                             MAX_HANDLE_LEAVES, legacy->index, legacy->offset);
                return TextureInst{.cbuf = *legacy, .inst = &inst, .block = block};
            }
            auto& programs{*g_handle_programs};
            static std::atomic<u32> program_reports{};
            if (leaves.empty()) {
                const bool table{!table_index.IsEmpty()};
                TrimTrailingTees(code);
                auto it{std::ranges::find(programs, code)};
                if (it == programs.end()) {
                    ReportHandle(program_reports,
                                 "shader {:#x} {} computes {} per draw ({} words)",
                                 env.ProgramAddress(), inst.GetOpcode(),
                                 table ? "a table of bindless texture handles"
                                       : "a bindless texture handle",
                                 code.size());
                    programs.push_back(std::move(code));
                    it = programs.end() - 1;
                }
                addr = ConstBufferAddr{
                    .index = 0,
                    .offset = 0,
                    .shift_left = 0,
                    .secondary_index = 0,
                    .secondary_offset = 0,
                    .secondary_shift_left = 0,
                    .dynamic_offset = table ? IR::U32{table_index} : IR::U32{},
                    .count = table ? (env.ShaderStage() == Stage::Compute ? COMPUTE_HANDLE_TABLE_SIZE
                                                                            : HANDLE_TABLE_SIZE)
                                   : 1U,
                    .has_secondary = false,
                    .handle_program = static_cast<u32>(it - programs.begin()),
                    .handle_table = table,
                };
            } else {
                // One program per combination of the leaves, consecutive; the shader indexes them
                // with the leaves' values (leaf n is bit n).
                const u32 count{1U << leaves.size()};
                const u32 first{static_cast<u32>(programs.size())};
                for (u32 values = 0; values < count; ++values) {
                    programs.push_back(FixHandleLeaves(code, values));
                }
                std::string described;
                for (const IR::Inst* const leaf : leaves) {
                    described += described.empty() ? "" : "; ";
                    described += DescribeHandleLeaf(IR::Value{const_cast<IR::Inst*>(leaf)});
                }
                static std::atomic<u32> leaf_program_reports{};
                ReportHandle(leaf_program_reports,
                             "shader {:#x} {} computes {} bindless texture handles per draw, "
                             "picked by {} booleans in the shader ({} words): {}",
                             env.ProgramAddress(), inst.GetOpcode(), count, leaves.size(),
                             code.size(), described);
                IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
                IR::U32 index{ir.Imm32(0)};
                for (size_t leaf = 0; leaf < leaves.size(); ++leaf) {
                    const IR::U1 value{IR::Value{const_cast<IR::Inst*>(leaves[leaf])}};
                    index = ir.BitwiseOr(index, IR::U32{ir.Select(value, ir.Imm32(1U << leaf),
                                                                  ir.Imm32(0U))});
                }
                addr = ConstBufferAddr{
                    .index = 0,
                    .offset = 0,
                    .shift_left = 0,
                    .secondary_index = 0,
                    .secondary_offset = 0,
                    .secondary_shift_left = 0,
                    .dynamic_offset = ir.ShiftLeftLogical(index, ir.Imm32(DESCRIPTOR_SIZE_SHIFT)),
                    .count = count,
                    .has_secondary = false,
                    .handle_program = first,
                };
            }
        }
    } else {
        addr = ConstBufferAddr{
            .index = env.TextureBoundBuffer(),
            .offset = inst.Arg(0).U32(),
            .shift_left = 0,
            .secondary_index = 0,
            .secondary_offset = 0,
            .secondary_shift_left = 0,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = false,
        };
    }
    return TextureInst{
        .cbuf = addr,
        .inst = &inst,
        .block = block,
    };
}

u32 GetTextureHandle(Environment& env, const ConstBufferAddr& cbuf) {
    const u32 secondary_index{cbuf.has_secondary ? cbuf.secondary_index : cbuf.index};
    const u32 secondary_offset{cbuf.has_secondary ? cbuf.secondary_offset : cbuf.offset};
    const u32 lhs_raw{env.ReadCbufValue(cbuf.index, cbuf.offset) << cbuf.shift_left};
    const u32 rhs_raw{env.ReadCbufValue(secondary_index, secondary_offset)
                      << cbuf.secondary_shift_left};
    return lhs_raw | rhs_raw;
}

[[maybe_unused]] TextureType ReadTextureType(Environment& env, const ConstBufferAddr& cbuf) {
    return env.ReadTextureType(GetTextureHandle(env, cbuf));
}

[[maybe_unused]] TexturePixelFormat ReadTexturePixelFormat(Environment& env, const ConstBufferAddr& cbuf) {
    return env.ReadTexturePixelFormat(GetTextureHandle(env, cbuf));
}

[[maybe_unused]] bool IsTexturePixelFormatInteger(Environment& env, const ConstBufferAddr& cbuf) {
    return env.IsTexturePixelFormatInteger(GetTextureHandle(env, cbuf));
}

class Descriptors {
public:
    explicit Descriptors(TextureBufferDescriptors& texture_buffer_descriptors_,
                         ImageBufferDescriptors& image_buffer_descriptors_,
                         TextureDescriptors& texture_descriptors_,
                         ImageDescriptors& image_descriptors_)
        : texture_buffer_descriptors{texture_buffer_descriptors_},
          image_buffer_descriptors{image_buffer_descriptors_},
          texture_descriptors{texture_descriptors_}, image_descriptors{image_descriptors_} {}

    u32 Add(const TextureBufferDescriptor& desc) {
        return Add(texture_buffer_descriptors, desc, [&desc](const auto& existing) {
            return desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset &&
                   desc.shift_left == existing.shift_left &&
                   desc.secondary_cbuf_index == existing.secondary_cbuf_index &&
                   desc.secondary_cbuf_offset == existing.secondary_cbuf_offset &&
                   desc.secondary_shift_left == existing.secondary_shift_left &&
                   desc.count == existing.count && desc.size_shift == existing.size_shift &&
                   desc.has_secondary == existing.has_secondary;
        });
    }

    u32 Add(const ImageBufferDescriptor& desc) {
        const u32 index{Add(image_buffer_descriptors, desc, [&desc](const auto& existing) {
            return desc.format == existing.format && desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.size_shift == existing.size_shift;
        })};
        image_buffer_descriptors[index].is_written |= desc.is_written;
        image_buffer_descriptors[index].is_read |= desc.is_read;
        image_buffer_descriptors[index].is_integer |= desc.is_integer;
        return index;
    }

    u32 Add(const TextureDescriptor& desc) {
        const u32 index{Add(texture_descriptors, desc, [&desc](const auto& existing) {
            return desc.type == existing.type && desc.is_depth == existing.is_depth &&
                   desc.has_secondary == existing.has_secondary &&
                   desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset &&
                   desc.shift_left == existing.shift_left &&
                   desc.secondary_cbuf_index == existing.secondary_cbuf_index &&
                   desc.secondary_cbuf_offset == existing.secondary_cbuf_offset &&
                   desc.secondary_shift_left == existing.secondary_shift_left &&
                   desc.count == existing.count && desc.size_shift == existing.size_shift &&
                   desc.memory_offset == existing.memory_offset &&
                   desc.handle_program == existing.handle_program;
        })};
        // TODO: Read this from TIC
        texture_descriptors[index].is_multisample |= desc.is_multisample;
        texture_descriptors[index].is_integer |= desc.is_integer;
        return index;
    }

    u32 Add(const ImageDescriptor& desc) {
        const u32 index{Add(image_descriptors, desc, [&desc](const auto& existing) {
            return desc.type == existing.type && desc.format == existing.format &&
                   desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.size_shift == existing.size_shift &&
                   desc.memory_offset == existing.memory_offset;
        })};
        image_descriptors[index].is_written |= desc.is_written;
        image_descriptors[index].is_read |= desc.is_read;
        image_descriptors[index].is_integer |= desc.is_integer;
        return index;
    }

private:
    template <typename Descriptors, typename Descriptor, typename Func>
    static u32 Add(Descriptors& descriptors, const Descriptor& desc, Func&& pred) {
        // TODO: Handle arrays
        const auto it{std::ranges::find_if(descriptors, pred)};
        if (it != descriptors.end()) {
            return static_cast<u32>(std::distance(descriptors.begin(), it));
        }
        descriptors.push_back(desc);
        return static_cast<u32>(descriptors.size()) - 1;
    }

    TextureBufferDescriptors& texture_buffer_descriptors;
    ImageBufferDescriptors& image_buffer_descriptors;
    TextureDescriptors& texture_descriptors;
    ImageDescriptors& image_descriptors;
};

// Expects the sample's descriptor to be assigned so the size query reads the same texture.
void PatchImageSampleImplicitLod(IR::Block& block, IR::Inst& inst) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    const auto info{inst.Flags<IR::TextureInstInfo>()};
    const IR::Value coord(inst.Arg(1));
    const IR::Value handle(inst.Arg(0).IsEmpty() ? IR::Value{ir.Imm32(0)} : inst.Arg(0));
    const IR::U32 lod{ir.Imm32(0)};
    const IR::U1 skip_mips{ir.Imm1(true)};
    const IR::Value texture_size = ir.ImageQueryDimension(handle, lod, skip_mips, info);
    inst.SetArg(
        1, ir.CompositeConstruct(
               ir.FPMul(IR::F32(ir.CompositeExtract(coord, 0)),
                        ir.FPRecip(ir.ConvertUToF(32, 32, ir.CompositeExtract(texture_size, 0)))),
               ir.FPMul(IR::F32(ir.CompositeExtract(coord, 1)),
                        ir.FPRecip(ir.ConvertUToF(32, 32, ir.CompositeExtract(texture_size, 1))))));
}

bool IsPixelFormatSNorm(TexturePixelFormat pixel_format) {
    switch (pixel_format) {
    case TexturePixelFormat::A8B8G8R8_SNORM:
    case TexturePixelFormat::R8G8_SNORM:
    case TexturePixelFormat::R8_SNORM:
    case TexturePixelFormat::R16G16B16A16_SNORM:
    case TexturePixelFormat::R16G16_SNORM:
    case TexturePixelFormat::R16_SNORM:
        return true;
    default:
        return false;
    }
}

void PatchTexelFetch(IR::Block& block, IR::Inst& inst, TexturePixelFormat pixel_format) {
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    auto get_max_value = [pixel_format]() -> float {
        switch (pixel_format) {
        case TexturePixelFormat::A8B8G8R8_SNORM:
        case TexturePixelFormat::R8G8_SNORM:
        case TexturePixelFormat::R8_SNORM:
            return 1.f / (std::numeric_limits<char>::max)();
        case TexturePixelFormat::R16G16B16A16_SNORM:
        case TexturePixelFormat::R16G16_SNORM:
        case TexturePixelFormat::R16_SNORM:
            return 1.f / (std::numeric_limits<short>::max)();
        default:
            throw InvalidArgument("Invalid texture pixel format");
        }
    };

    const IR::Value new_inst{&*block.PrependNewInst(it, inst)};
    const IR::F32 x(ir.CompositeExtract(new_inst, 0));
    const IR::F32 y(ir.CompositeExtract(new_inst, 1));
    const IR::F32 z(ir.CompositeExtract(new_inst, 2));
    const IR::F32 w(ir.CompositeExtract(new_inst, 3));
    const IR::F16F32F64 max_value(ir.Imm32(get_max_value()));
    const IR::Value converted =
        ir.CompositeConstruct(ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(x)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(y)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(z)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(w)), max_value));
    inst.ReplaceUsesWith(converted);
}
} // Anonymous namespace

void TexturePass(Environment& env, IR::Program& program, const HostTranslateInfo& host_info) {
    // reset per-pass caches
    env.cbuf_word_cache.clear();
    env.handle_cache.clear();
    env.track_cache.clear();
    TextureInstVector to_replace;
    g_handle_programs = &program.info.handle_programs;
    g_handle_blocks = &program.blocks;
    g_handle_info = &program.info;
    g_program = &program;
    g_dominance.reset();
    SCOPE_EXIT {
        g_program = nullptr;
        g_dominance.reset();
    };
    program.info.handle_program_ssbo_alignment =
        static_cast<u32>((std::max)(u64{host_info.min_ssbo_alignment}, u64{1}));
    for (IR::Block* const block : program.post_order_blocks) {
        env.track_cache.clear();
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsTextureInstruction(inst)) {
                continue;
            }
            to_replace.push_back(MakeInst(env, block, inst, host_info));
        }
    }
    // Sort instructions to visit textures by constant buffer index, then by offset
    std::ranges::sort(to_replace, [](const auto& a, const auto& b) {
        if (a.cbuf.index != b.cbuf.index) return a.cbuf.index < b.cbuf.index;
        return a.cbuf.offset < b.cbuf.offset;
    });
    Descriptors descriptors{
        program.info.texture_buffer_descriptors,
        program.info.image_buffer_descriptors,
        program.info.texture_descriptors,
        program.info.image_descriptors,
    };
    const u32 sampled_dynamic_cap = DynamicSampledTextureCap(program.info, host_info, DynamicSampledTextureArrayCount(to_replace));
    bool has_last_is_integer{false};
    u32 last_cbuf_index{};
    u32 last_cbuf_offset{};
    u32 last_handle_program{~0U};
    u32 last_memory_offset{~0U};
    bool last_is_integer{false};
    const auto is_texture_pixel_format_integer{[&](const ConstBufferAddr& cbuf_addr) {
        if (has_last_is_integer && last_cbuf_index == cbuf_addr.index &&
            last_cbuf_offset == cbuf_addr.offset && last_handle_program == cbuf_addr.handle_program &&
            last_memory_offset == cbuf_addr.memory_offset) {
            return last_is_integer;
        }
        last_is_integer = IsTexturePixelFormatIntegerCached(env, cbuf_addr);
        last_cbuf_index = cbuf_addr.index;
        last_cbuf_offset = cbuf_addr.offset;
        last_handle_program = cbuf_addr.handle_program;
        last_memory_offset = cbuf_addr.memory_offset;
        has_last_is_integer = true;
        return last_is_integer;
    }};
    for (TextureInst& texture_inst : to_replace) {
        // TODO: Handle arrays
        IR::Inst* const inst{texture_inst.inst};
        inst->ReplaceOpcode(IndexedInstruction(*inst));

        const auto& cbuf{texture_inst.cbuf};
        // The handle is in GPU memory and may change: what it names at translation is used only
        // where the instruction itself does not tell the type or format.
        const bool from_memory{cbuf.memory_offset != ~0U};
        auto flags{inst->Flags<IR::TextureInstInfo>()};
        bool is_multisample{false};
        bool is_rect_sample{false};
        switch (inst->GetOpcode()) {
        case IR::Opcode::ImageQueryDimensions:
            flags.type.Assign(ReadTextureTypeCached(env, cbuf));
            if (from_memory && flags.type == TextureType::Buffer) {
                throw NotImplementedException("Texture buffer handle read from memory");
            }
            inst->SetFlags(flags);
            break;
        case IR::Opcode::ImageSampleImplicitLod:
            if (flags.type != TextureType::Color2D || from_memory) {
                break;
            }
            is_rect_sample = ReadTextureTypeCached(env, cbuf) == TextureType::Color2DRect;
            break;
        case IR::Opcode::ImageFetch:
            if (flags.type == TextureType::Color2D || flags.type == TextureType::Color2DRect ||
                flags.type == TextureType::ColorArray2D) {
                is_multisample = !inst->Arg(4).IsEmpty();
            } else {
                inst->SetArg(4, IR::U32{});
            }
            if (flags.type != TextureType::Color1D || from_memory) {
                break;
            }
            if (ReadTextureTypeCached(env, cbuf) == TextureType::Buffer) {
                // Replace with the bound texture type only when it's a texture buffer
                // If the instruction is 1D and the bound type is 2D, don't change the code and let
                // the rasterizer robustness handle it
                // This happens on Fire Emblem: Three Houses
                flags.type.Assign(TextureType::Buffer);
            }
            break;
        default:
            break;
        }
        u32 index;
        u32 size_shift = cbuf.handle_table ? 0U
                         : cbuf.count > 1  ? DynamicDescriptorSizeShift(cbuf.dynamic_offset)
                                           : DESCRIPTOR_SIZE_SHIFT;
        u32 count = cbuf.count;
        switch (inst->GetOpcode()) {
        case IR::Opcode::ImageRead:
        case IR::Opcode::ImageAtomicIAdd32:
        case IR::Opcode::ImageAtomicSMin32:
        case IR::Opcode::ImageAtomicUMin32:
        case IR::Opcode::ImageAtomicSMax32:
        case IR::Opcode::ImageAtomicUMax32:
        case IR::Opcode::ImageAtomicInc32:
        case IR::Opcode::ImageAtomicDec32:
        case IR::Opcode::ImageAtomicAnd32:
        case IR::Opcode::ImageAtomicOr32:
        case IR::Opcode::ImageAtomicXor32:
        case IR::Opcode::ImageAtomicExchange32:
        case IR::Opcode::ImageWrite: {
            if (cbuf.has_secondary) {
                throw NotImplementedException("Unexpected separate sampler");
            }
            const bool is_written{inst->GetOpcode() != IR::Opcode::ImageRead};
            const bool is_read{inst->GetOpcode() != IR::Opcode::ImageWrite};
            // Every typed image format is an integer one
            const bool is_integer{from_memory && flags.image_format != ImageFormat::Typeless
                                      ? true
                                      : is_texture_pixel_format_integer(cbuf)};
            if (from_memory && flags.type == TextureType::Buffer) {
                throw NotImplementedException("Image buffer handle read from memory");
            }
            if (flags.type == TextureType::Buffer) {
                index = descriptors.Add(ImageBufferDescriptor{
                    .format = flags.image_format,
                    .is_written = is_written,
                    .is_read = is_read,
                    .is_integer = is_integer,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .count = count,
                    .size_shift = size_shift,
                });
            } else {
                index = descriptors.Add(ImageDescriptor{
                    .type = flags.type,
                    .format = flags.image_format,
                    .is_written = is_written,
                    .is_read = is_read,
                    .is_integer = is_integer,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .count = count,
                    .size_shift = size_shift,
                    .memory_offset = cbuf.memory_offset,
                });
            }
            break;
        }
        default:
            if (flags.type == TextureType::Buffer) {
                index = descriptors.Add(TextureBufferDescriptor{
                    .has_secondary = cbuf.has_secondary,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .shift_left = cbuf.shift_left,
                    .secondary_cbuf_index = cbuf.secondary_index,
                    .secondary_cbuf_offset = cbuf.secondary_offset,
                    .secondary_shift_left = cbuf.secondary_shift_left,
                    .count = count,
                    .size_shift = size_shift,
                });
            } else {
                count = std::min(count, sampled_dynamic_cap);
                // Depth-compare sampling returns a float in Vulkan, so its image must be float
                // even when a garbage or unknown descriptor reads as an integer format.
                // Behind a memory handle only a fetch can read an integer image: others filter.
                const bool is_integer{flags.is_depth == 0 &&
                                      (!from_memory ||
                                       inst->GetOpcode() == IR::Opcode::ImageFetch) &&
                                      is_texture_pixel_format_integer(cbuf)};
                index = descriptors.Add(TextureDescriptor{
                    .type = flags.type,
                    .is_depth = flags.is_depth != 0,
                    .is_multisample = is_multisample,
                    .is_integer = is_integer,
                    .has_secondary = cbuf.has_secondary,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .shift_left = cbuf.shift_left,
                    .secondary_cbuf_index = cbuf.secondary_index,
                    .secondary_cbuf_offset = cbuf.secondary_offset,
                    .secondary_shift_left = cbuf.secondary_shift_left,
                    .count = count,
                    .size_shift = size_shift,
                    .memory_offset = cbuf.memory_offset,
                    .handle_program = cbuf.handle_program,
                });
                flags.is_integer.Assign(is_integer ? 1 : 0);
            }
            break;
        }
        flags.descriptor_index.Assign(index);
        inst->SetFlags(flags);

        if (count > 1) {
            const auto insert_point{IR::Block::InstructionList::s_iterator_to(*inst)};
            IR::IREmitter ir{*texture_inst.block, insert_point};
            const IR::U32 shift{ir.Imm32(size_shift)};
            inst->SetArg(0, ir.UMin(ir.ShiftRightLogical(cbuf.dynamic_offset, shift), ir.Imm32(count - 1)));
        } else {
            inst->SetArg(0, IR::Value{});
        }
        if (is_rect_sample) {
            PatchImageSampleImplicitLod(*texture_inst.block, *texture_inst.inst);
        }

        if (!host_info.support_snorm_render_buffer && inst->GetOpcode() == IR::Opcode::ImageFetch &&
            flags.type == TextureType::Buffer && !from_memory) {
            const auto pixel_format = ReadTexturePixelFormatCached(env, cbuf);
            if (IsPixelFormatSNorm(pixel_format)) {
                PatchTexelFetch(*texture_inst.block, *texture_inst.inst, pixel_format);
            }
        }
    }
}

void JoinTextureInfo(Info& base, Info& source) {
    Descriptors descriptors{
        base.texture_buffer_descriptors,
        base.image_buffer_descriptors,
        base.texture_descriptors,
        base.image_descriptors,
    };
    for (auto& desc : source.texture_buffer_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.image_buffer_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.texture_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.image_descriptors) {
        descriptors.Add(desc);
    }
}

} // namespace Shader::Optimization
