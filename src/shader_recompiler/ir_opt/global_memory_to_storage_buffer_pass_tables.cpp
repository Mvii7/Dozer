// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// GlobalMemoryToStorageBufferPass as The Duskbloods network test needs it (EDEN_NX2_TABLE_TRACKING,
// ported from Lichii): storage buffers behind two levels of tables, and loads routed between
// pointers summed into one address. Other games keep global_memory_to_storage_buffer_pass.cpp.

#include <algorithm>
#include <array>
#include <deque>
#include <map>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <boost/container/flat_set.hpp>
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "common/container/unordered_map.h"
#include "common/container/unordered_set.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/breadth_first_search.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/carried_value.h"
#include "shader_recompiler/ir_opt/describe_value.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/storage_write_extent.h"

namespace Shader::Optimization {
namespace {
/// Address in constant buffers to the storage buffer descriptor
struct StorageBufferAddr {
    auto operator<=>(const StorageBufferAddr&) const noexcept = default;

    u32 index;
    u32 offset;
    /// Not ~0U: the buffer's address is loaded from this far into the buffer at index/offset
    u32 indirect{~0U};
    /// Not ~0U: that address is itself a table, and the buffer's address is this far into it
    u32 indirect2{~0U};
};

/// Block iterator to a global memory instruction and the storage buffer it uses
struct StorageInst {
    StorageBufferAddr storage_buffer;
    IR::Inst* inst;
    IR::Block* block;
    /// Low word of the loaded address of an indirect storage buffer
    IR::Value indirect_base{};
    /// Other pointers summed into the address: a load reads the buffer whose base is the
    /// closest one at or below the address
    boost::container::small_vector<StorageBufferAddr, 2> alternatives{};
};

/// Bias towards a certain range of constant buffers when looking for storage buffers
struct Bias {
    u32 index;
    u32 offset_begin;
    u32 offset_end;
    u32 alignment;
};

using boost::container::flat_set;
using boost::container::small_vector;
using StorageBufferSet =
    flat_set<StorageBufferAddr, std::less<StorageBufferAddr>, small_vector<StorageBufferAddr, 16>>;
using StorageInstVector = small_vector<StorageInst, 24>;
using StorageWritesSet =
    flat_set<StorageBufferAddr, std::less<StorageBufferAddr>, small_vector<StorageBufferAddr, 16>>;

struct StorageInfo {
    StorageBufferSet set;
    StorageInstVector to_replace;
    StorageWritesSet writes;
    /// Track results by the instruction the search starts from, with and without the NVN bias:
    /// accesses through the same address share them, and a search can walk thousands of
    /// instructions (the IR does not change while storage buffers are collected).
    Common::unordered_map<const IR::Inst*, std::optional<StorageBufferAddr>> biased_tracks;
    Common::unordered_map<const IR::Inst*, std::optional<StorageBufferAddr>> unbiased_tracks;
    /// Instructions from which a search with (or without) the bias cannot succeed. Each search
    /// from a new address otherwise walked again what failed searches had walked: 725 failing
    /// biased searches of ~5,600 instructions each in a 28,000 instruction compute shader.
    std::unordered_set<const IR::Inst*> biased_exhausted;
    std::unordered_set<const IR::Inst*> unbiased_exhausted;
    std::unordered_set<const IR::Inst*> indirect_base_exhausted;
};

/// Returns true when the instruction is a global memory instruction
bool IsGlobalMemory(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadGlobalS8:
    case IR::Opcode::LoadGlobalU8:
    case IR::Opcode::LoadGlobalS16:
    case IR::Opcode::LoadGlobalU16:
    case IR::Opcode::LoadGlobal32:
    case IR::Opcode::LoadGlobal64:
    case IR::Opcode::LoadGlobal128:
    case IR::Opcode::WriteGlobalS8:
    case IR::Opcode::WriteGlobalU8:
    case IR::Opcode::WriteGlobalS16:
    case IR::Opcode::WriteGlobalU16:
    case IR::Opcode::WriteGlobal32:
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::WriteGlobal128:
    case IR::Opcode::GlobalAtomicIAdd32:
    case IR::Opcode::GlobalAtomicSMin32:
    case IR::Opcode::GlobalAtomicUMin32:
    case IR::Opcode::GlobalAtomicSMax32:
    case IR::Opcode::GlobalAtomicUMax32:
    case IR::Opcode::GlobalAtomicInc32:
    case IR::Opcode::GlobalAtomicDec32:
    case IR::Opcode::GlobalAtomicAnd32:
    case IR::Opcode::GlobalAtomicOr32:
    case IR::Opcode::GlobalAtomicXor32:
    case IR::Opcode::GlobalAtomicExchange32:
    case IR::Opcode::GlobalAtomicIAdd64:
    case IR::Opcode::GlobalAtomicSMin64:
    case IR::Opcode::GlobalAtomicUMin64:
    case IR::Opcode::GlobalAtomicSMax64:
    case IR::Opcode::GlobalAtomicUMax64:
    case IR::Opcode::GlobalAtomicAnd64:
    case IR::Opcode::GlobalAtomicOr64:
    case IR::Opcode::GlobalAtomicXor64:
    case IR::Opcode::GlobalAtomicExchange64:
    case IR::Opcode::GlobalAtomicIAdd32x2:
    case IR::Opcode::GlobalAtomicSMin32x2:
    case IR::Opcode::GlobalAtomicUMin32x2:
    case IR::Opcode::GlobalAtomicSMax32x2:
    case IR::Opcode::GlobalAtomicUMax32x2:
    case IR::Opcode::GlobalAtomicAnd32x2:
    case IR::Opcode::GlobalAtomicOr32x2:
    case IR::Opcode::GlobalAtomicXor32x2:
    case IR::Opcode::GlobalAtomicExchange32x2:
    case IR::Opcode::GlobalAtomicAddF32:
    case IR::Opcode::GlobalAtomicAddF16x2:
    case IR::Opcode::GlobalAtomicAddF32x2:
    case IR::Opcode::GlobalAtomicMinF16x2:
    case IR::Opcode::GlobalAtomicMinF32x2:
    case IR::Opcode::GlobalAtomicMaxF16x2:
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return true;
    default:
        return false;
    }
}

/// Returns true when the instruction is a global memory instruction
bool IsGlobalMemoryWrite(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::WriteGlobalS8:
    case IR::Opcode::WriteGlobalU8:
    case IR::Opcode::WriteGlobalS16:
    case IR::Opcode::WriteGlobalU16:
    case IR::Opcode::WriteGlobal32:
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::WriteGlobal128:
    case IR::Opcode::GlobalAtomicIAdd32:
    case IR::Opcode::GlobalAtomicSMin32:
    case IR::Opcode::GlobalAtomicUMin32:
    case IR::Opcode::GlobalAtomicSMax32:
    case IR::Opcode::GlobalAtomicUMax32:
    case IR::Opcode::GlobalAtomicInc32:
    case IR::Opcode::GlobalAtomicDec32:
    case IR::Opcode::GlobalAtomicAnd32:
    case IR::Opcode::GlobalAtomicOr32:
    case IR::Opcode::GlobalAtomicXor32:
    case IR::Opcode::GlobalAtomicExchange32:
    case IR::Opcode::GlobalAtomicIAdd64:
    case IR::Opcode::GlobalAtomicSMin64:
    case IR::Opcode::GlobalAtomicUMin64:
    case IR::Opcode::GlobalAtomicSMax64:
    case IR::Opcode::GlobalAtomicUMax64:
    case IR::Opcode::GlobalAtomicAnd64:
    case IR::Opcode::GlobalAtomicOr64:
    case IR::Opcode::GlobalAtomicXor64:
    case IR::Opcode::GlobalAtomicExchange64:
    case IR::Opcode::GlobalAtomicIAdd32x2:
    case IR::Opcode::GlobalAtomicSMin32x2:
    case IR::Opcode::GlobalAtomicUMin32x2:
    case IR::Opcode::GlobalAtomicSMax32x2:
    case IR::Opcode::GlobalAtomicUMax32x2:
    case IR::Opcode::GlobalAtomicAnd32x2:
    case IR::Opcode::GlobalAtomicOr32x2:
    case IR::Opcode::GlobalAtomicXor32x2:
    case IR::Opcode::GlobalAtomicExchange32x2:
    case IR::Opcode::GlobalAtomicAddF32:
    case IR::Opcode::GlobalAtomicAddF16x2:
    case IR::Opcode::GlobalAtomicAddF32x2:
    case IR::Opcode::GlobalAtomicMinF16x2:
    case IR::Opcode::GlobalAtomicMinF32x2:
    case IR::Opcode::GlobalAtomicMaxF16x2:
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return true;
    default:
        return false;
    }
}

/// Returns true when the instruction is a global memory load
bool IsGlobalLoad(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadGlobalS8:
    case IR::Opcode::LoadGlobalU8:
    case IR::Opcode::LoadGlobalS16:
    case IR::Opcode::LoadGlobalU16:
    case IR::Opcode::LoadGlobal32:
    case IR::Opcode::LoadGlobal64:
    case IR::Opcode::LoadGlobal128:
        return true;
    default:
        return false;
    }
}

/// Converts a global memory opcode to its storage buffer equivalent
IR::Opcode GlobalToStorage(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::LoadGlobalS8:
        return IR::Opcode::LoadStorageS8;
    case IR::Opcode::LoadGlobalU8:
        return IR::Opcode::LoadStorageU8;
    case IR::Opcode::LoadGlobalS16:
        return IR::Opcode::LoadStorageS16;
    case IR::Opcode::LoadGlobalU16:
        return IR::Opcode::LoadStorageU16;
    case IR::Opcode::LoadGlobal32:
        return IR::Opcode::LoadStorage32;
    case IR::Opcode::LoadGlobal64:
        return IR::Opcode::LoadStorage64;
    case IR::Opcode::LoadGlobal128:
        return IR::Opcode::LoadStorage128;
    case IR::Opcode::WriteGlobalS8:
        return IR::Opcode::WriteStorageS8;
    case IR::Opcode::WriteGlobalU8:
        return IR::Opcode::WriteStorageU8;
    case IR::Opcode::WriteGlobalS16:
        return IR::Opcode::WriteStorageS16;
    case IR::Opcode::WriteGlobalU16:
        return IR::Opcode::WriteStorageU16;
    case IR::Opcode::WriteGlobal32:
        return IR::Opcode::WriteStorage32;
    case IR::Opcode::WriteGlobal64:
        return IR::Opcode::WriteStorage64;
    case IR::Opcode::WriteGlobal128:
        return IR::Opcode::WriteStorage128;
    case IR::Opcode::GlobalAtomicIAdd32:
        return IR::Opcode::StorageAtomicIAdd32;
    case IR::Opcode::GlobalAtomicSMin32:
        return IR::Opcode::StorageAtomicSMin32;
    case IR::Opcode::GlobalAtomicUMin32:
        return IR::Opcode::StorageAtomicUMin32;
    case IR::Opcode::GlobalAtomicSMax32:
        return IR::Opcode::StorageAtomicSMax32;
    case IR::Opcode::GlobalAtomicUMax32:
        return IR::Opcode::StorageAtomicUMax32;
    case IR::Opcode::GlobalAtomicInc32:
        return IR::Opcode::StorageAtomicInc32;
    case IR::Opcode::GlobalAtomicDec32:
        return IR::Opcode::StorageAtomicDec32;
    case IR::Opcode::GlobalAtomicAnd32:
        return IR::Opcode::StorageAtomicAnd32;
    case IR::Opcode::GlobalAtomicOr32:
        return IR::Opcode::StorageAtomicOr32;
    case IR::Opcode::GlobalAtomicXor32:
        return IR::Opcode::StorageAtomicXor32;
    case IR::Opcode::GlobalAtomicExchange32:
        return IR::Opcode::StorageAtomicExchange32;
    case IR::Opcode::GlobalAtomicIAdd64:
        return IR::Opcode::StorageAtomicIAdd64;
    case IR::Opcode::GlobalAtomicSMin64:
        return IR::Opcode::StorageAtomicSMin64;
    case IR::Opcode::GlobalAtomicUMin64:
        return IR::Opcode::StorageAtomicUMin64;
    case IR::Opcode::GlobalAtomicSMax64:
        return IR::Opcode::StorageAtomicSMax64;
    case IR::Opcode::GlobalAtomicUMax64:
        return IR::Opcode::StorageAtomicUMax64;
    case IR::Opcode::GlobalAtomicAnd64:
        return IR::Opcode::StorageAtomicAnd64;
    case IR::Opcode::GlobalAtomicOr64:
        return IR::Opcode::StorageAtomicOr64;
    case IR::Opcode::GlobalAtomicXor64:
        return IR::Opcode::StorageAtomicXor64;
    case IR::Opcode::GlobalAtomicExchange64:
        return IR::Opcode::StorageAtomicExchange64;
    case IR::Opcode::GlobalAtomicIAdd32x2:
        return IR::Opcode::StorageAtomicIAdd32x2;
    case IR::Opcode::GlobalAtomicSMin32x2:
        return IR::Opcode::StorageAtomicSMin32x2;
    case IR::Opcode::GlobalAtomicUMin32x2:
        return IR::Opcode::StorageAtomicUMin32x2;
    case IR::Opcode::GlobalAtomicSMax32x2:
        return IR::Opcode::StorageAtomicSMax32x2;
    case IR::Opcode::GlobalAtomicUMax32x2:
        return IR::Opcode::StorageAtomicUMax32x2;
    case IR::Opcode::GlobalAtomicAnd32x2:
        return IR::Opcode::StorageAtomicAnd32x2;
    case IR::Opcode::GlobalAtomicOr32x2:
        return IR::Opcode::StorageAtomicOr32x2;
    case IR::Opcode::GlobalAtomicXor32x2:
        return IR::Opcode::StorageAtomicXor32x2;
    case IR::Opcode::GlobalAtomicExchange32x2:
        return IR::Opcode::StorageAtomicExchange32x2;
    case IR::Opcode::GlobalAtomicAddF32:
        return IR::Opcode::StorageAtomicAddF32;
    case IR::Opcode::GlobalAtomicAddF16x2:
        return IR::Opcode::StorageAtomicAddF16x2;
    case IR::Opcode::GlobalAtomicMinF16x2:
        return IR::Opcode::StorageAtomicMinF16x2;
    case IR::Opcode::GlobalAtomicMaxF16x2:
        return IR::Opcode::StorageAtomicMaxF16x2;
    case IR::Opcode::GlobalAtomicAddF32x2:
        return IR::Opcode::StorageAtomicAddF32x2;
    case IR::Opcode::GlobalAtomicMinF32x2:
        return IR::Opcode::StorageAtomicMinF32x2;
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return IR::Opcode::StorageAtomicMaxF32x2;
    default:
        throw InvalidArgument("Invalid global memory opcode {}", opcode);
    }
}

/// Returns true when a storage buffer address satisfies a bias
bool MeetsBias(const StorageBufferAddr& storage_buffer, const Bias& bias) noexcept {
    return storage_buffer.index == bias.index && storage_buffer.offset >= bias.offset_begin &&
           storage_buffer.offset < bias.offset_end;
}

struct LowAddrInfo {
    IR::U32 value;
    s32 imm_offset;
};

/// Tries to track the first 32-bits of a global memory instruction
std::optional<LowAddrInfo> TrackLowAddress(IR::Inst* inst) {
    // The first argument is the low level GPU pointer to the global memory instruction
    const IR::Value addr{inst->Arg(0)};
    if (addr.IsImmediate()) {
        // Not much we can do if it's an immediate
        return std::nullopt;
    }
    // This address is expected to either be a PackUint2x32, a IAdd64, or a CompositeConstructU32x2
    IR::Inst* addr_inst{addr.InstRecursive()};
    s32 imm_offset{0};
    if (addr_inst->GetOpcode() == IR::Opcode::IAdd64) {
        // If it's an IAdd64, get the immediate offset it is applying and grab the address
        // instruction. This expects for the instruction to be canonicalized having the address on
        // the first argument and the immediate offset on the second one.
        const IR::U64 imm_offset_value{addr_inst->Arg(1)};
        if (!imm_offset_value.IsImmediate()) {
            return std::nullopt;
        }
        imm_offset = static_cast<s32>(static_cast<s64>(imm_offset_value.U64()));
        const IR::U64 iadd_addr{addr_inst->Arg(0)};
        if (iadd_addr.IsImmediate()) {
            return std::nullopt;
        }
        addr_inst = iadd_addr.InstRecursive();
    }
    // With IAdd64 handled, now PackUint2x32 is expected
    if (addr_inst->GetOpcode() == IR::Opcode::PackUint2x32) {
        // PackUint2x32 is expected to be generated from a vector
        const IR::Value vector{addr_inst->Arg(0)};
        if (vector.IsImmediate()) {
            return std::nullopt;
        }
        addr_inst = vector.InstRecursive();
    }
    // The vector is expected to be a CompositeConstructU32x2
    if (addr_inst->GetOpcode() != IR::Opcode::CompositeConstructU32x2) {
        return std::nullopt;
    }
    // Grab the first argument from the CompositeConstructU32x2, this is the low address.
    return LowAddrInfo{
        .value{IR::U32{addr_inst->Arg(0)}},
        .imm_offset = imm_offset,
    };
}

/// Tries to track the storage buffer address used by a global memory instruction
std::optional<StorageBufferAddr> Track(const IR::Value& value, const Bias* bias,
                                       std::unordered_set<const IR::Inst*>& exhausted) {
    const auto pred{[bias](const IR::Inst* inst) -> std::optional<StorageBufferAddr> {
        if (inst->GetOpcode() != IR::Opcode::GetCbufU32 &&
            inst->GetOpcode() != IR::Opcode::GetCbufU32x2) {
            return std::nullopt;
        }
        const IR::Value index{inst->Arg(0)};
        const IR::Value offset{inst->Arg(1)};
        if (!index.IsImmediate()) {
            // Definitely not a storage buffer if it's read from a
            // non-immediate index
            return std::nullopt;
        }
        if (!offset.IsImmediate()) {
            // TODO: Support SSBO arrays
            return std::nullopt;
        }
        const StorageBufferAddr storage_buffer{
            .index = index.U32(),
            .offset = offset.U32(),
        };
        const u32 alignment{bias ? bias->alignment : 8U};
        if (!Common::IsAligned(storage_buffer.offset, alignment)) {
            // The SSBO pointer has to be aligned
            return std::nullopt;
        }
        if (bias && !MeetsBias(storage_buffer, *bias)) {
            // We have to blacklist some addresses in case we wrongly
            // point to them
            return std::nullopt;
        }
        return storage_buffer;
    }};
    // A pointer loaded from memory is a new address, not an offset into the buffer that supplied
    // it: do not follow that load back to its own constant-buffer descriptor. From Lichii.
    const auto expand = [](const IR::Inst& inst) { return !IsGlobalMemory(inst); };
    return BreadthFirstSearchPruned(value, pred, exhausted, expand);
}

struct IndirectAddr {
    StorageBufferAddr storage_buffer;
    IR::Value base;
};

/// Returns the 64-bit global load and word index a value extracts, if it does
std::optional<std::pair<IR::Inst*, u32>> LoadedWord(const IR::Inst& inst) {
    if (inst.GetOpcode() != IR::Opcode::CompositeExtractU32x2 &&
        inst.GetOpcode() != IR::Opcode::CompositeExtractU32x4) {
        return std::nullopt;
    }
    const IR::Value vector{inst.Arg(0)};
    const IR::Value element{inst.Arg(1)};
    if (vector.IsImmediate() || !element.IsImmediate()) {
        return std::nullopt;
    }
    IR::Inst* const load{vector.InstRecursive()};
    if (load->GetOpcode() != IR::Opcode::LoadGlobal64 &&
        load->GetOpcode() != IR::Opcode::LoadGlobal128) {
        return std::nullopt;
    }
    return std::pair{load, element.U32()};
}

/// Tracks an address whose base is a pointer the program loads from a fixed offset of a buffer
/// whose own address is in a constant buffer (a table of pointers), or one table further
std::optional<IndirectAddr> TrackIndirect(
    IR::Inst& inst, const LowAddrInfo& low_addr, bool nested = false,
    std::unordered_set<const IR::Inst*>* base_exhausted = nullptr) {
    const IR::Inst* const addr_inst{inst.Arg(0).IsImmediate() ? nullptr
                                                              : inst.Arg(0).InstRecursive()};
    if (low_addr.value.IsImmediate() || !addr_inst) {
        return std::nullopt;
    }
    // The base pointer's low word, among the terms of the low address
    const auto base_pred{[](const IR::Inst* candidate) -> std::optional<const IR::Inst*> {
        if (const auto word{LoadedWord(*candidate)}; word && word->second % 2 == 0) {
            return candidate;
        }
        return std::nullopt;
    }};
    const auto base{base_exhausted
                        ? BreadthFirstSearchPruned(low_addr.value, base_pred, *base_exhausted)
                        : BreadthFirstSearch(low_addr.value, base_pred)};
    if (!base) {
        return std::nullopt;
    }
    const auto loaded{*LoadedWord(**base)};
    IR::Inst* const load{loaded.first};
    const u32 element{loaded.second};
    // The high word must come from the same pointer
    const IR::Inst* high_inst{addr_inst};
    if (high_inst->GetOpcode() == IR::Opcode::IAdd64 && !high_inst->Arg(0).IsImmediate()) {
        high_inst = high_inst->Arg(0).InstRecursive();
    }
    if (high_inst->GetOpcode() == IR::Opcode::PackUint2x32 && !high_inst->Arg(0).IsImmediate()) {
        high_inst = high_inst->Arg(0).InstRecursive();
    }
    if (high_inst->GetOpcode() != IR::Opcode::CompositeConstructU32x2) {
        return std::nullopt;
    }
    const bool same_high{BreadthFirstSearch(
                             high_inst->Arg(1),
                             [&](const IR::Inst* candidate) -> std::optional<bool> {
                                 const auto word{LoadedWord(*candidate)};
                                 if (word && word->first == load && word->second == element + 1) {
                                     return true;
                                 }
                                 return std::nullopt;
                             })
                             .has_value()};
    if (!same_high) {
        return std::nullopt;
    }
    // The pointer is read at a constant offset from a constant buffer address
    const std::optional<LowAddrInfo> load_addr{TrackLowAddress(load)};
    if (!load_addr || load_addr->value.IsImmediate()) {
        return std::nullopt;
    }
    // A loop can keep the table's address in a register
    IR::Value table_addr{ResolveCarriedValue(load_addr->value)};
    if (table_addr.IsImmediate()) {
        return std::nullopt;
    }
    // The entry's offset can be added to the low word before the loop that carries it: The
    // Duskbloods' light tiling reads its tiles per row through c0[0x60] + 0x20, and untracked the
    // read came back zero, so every tile row was culled into the first.
    s64 carried_offset{0};
    if (const IR::Inst* const add{table_addr.InstRecursive()};
        add->GetOpcode() == IR::Opcode::IAdd32 && add->Arg(1).IsImmediate() &&
        !add->Arg(0).IsImmediate()) {
        carried_offset = static_cast<s32>(add->Arg(1).U32());
        table_addr = add->Arg(0).Resolve();
        if (table_addr.IsImmediate()) {
            return std::nullopt;
        }
    }
    const IR::Inst* cbuf{table_addr.InstRecursive()};
    u32 element_index{0};
    if (cbuf->GetOpcode() == IR::Opcode::CompositeExtractU32x2 && cbuf->Arg(1).IsImmediate() &&
        !cbuf->Arg(0).IsImmediate()) {
        element_index = cbuf->Arg(1).U32();
        cbuf = cbuf->Arg(0).InstRecursive();
    }
    const s64 imm_offset{load_addr->imm_offset + carried_offset};
    if (imm_offset < 0) {
        return std::nullopt;
    }
    const u32 entry_offset{static_cast<u32>(imm_offset) + element * 4};
    if ((cbuf->GetOpcode() != IR::Opcode::GetCbufU32 &&
         cbuf->GetOpcode() != IR::Opcode::GetCbufU32x2) ||
        element_index != 0 || !cbuf->Arg(0).IsImmediate() || !cbuf->Arg(1).IsImmediate() ||
        !Common::IsAligned(cbuf->Arg(1).U32(), 8)) {
        if (nested) {
            return std::nullopt;
        }
        // The table's address is itself loaded from a table
        IR::Inst* const table_load{load};
        const std::optional<IndirectAddr> table{
            TrackIndirect(*table_load, *load_addr, true, base_exhausted)};
        if (!table || table_addr.InstRecursive() != table->base.InstRecursive()) {
            return std::nullopt;
        }
        IndirectAddr result{*table};
        result.storage_buffer.indirect2 = entry_offset;
        result.base = IR::Value{const_cast<IR::Inst*>(*base)};
        return result;
    }
    return IndirectAddr{
        .storage_buffer{
            .index = cbuf->Arg(0).U32(),
            .offset = cbuf->Arg(1).U32(),
            .indirect = entry_offset,
        },
        .base{IR::Value{const_cast<IR::Inst*>(*base)}},
    };
}

struct SummedPointer {
    StorageBufferAddr word;
    /// Additions, phis and selects between the word and the address
    u32 depth;
};

/// Returns the constant buffer words that are pointers summed into the address, nearest first:
/// words whose low half is added into the low half of the address and whose high half into the
/// high half
small_vector<SummedPointer, 2> SummedPointers(const IR::Inst& inst, const LowAddrInfo& low_addr) {
    const IR::Inst* high_inst{inst.Arg(0).IsImmediate() ? nullptr : inst.Arg(0).InstRecursive()};
    if (high_inst && high_inst->GetOpcode() == IR::Opcode::IAdd64 &&
        !high_inst->Arg(0).IsImmediate()) {
        high_inst = high_inst->Arg(0).InstRecursive();
    }
    if (high_inst && high_inst->GetOpcode() == IR::Opcode::PackUint2x32 &&
        !high_inst->Arg(0).IsImmediate()) {
        high_inst = high_inst->Arg(0).InstRecursive();
    }
    if (!high_inst || high_inst->GetOpcode() != IR::Opcode::CompositeConstructU32x2) {
        return {};
    }
    // Looks through additions, phis and the values of selects only, breadth first: a word that
    // reaches the address through other arithmetic (a count compared or converted) is not its base
    const auto summed_words{[](const IR::Value& value) {
        small_vector<SummedPointer, 4> words;
        std::deque<std::pair<IR::Value, u32>> pending{{value, 0}};
        Common::unordered_set<const IR::Inst*> visited;
        while (!pending.empty()) {
            const auto [term, depth] = pending.front();
            pending.pop_front();
            if (term.IsImmediate()) {
                continue;
            }
            const IR::Inst* const term_inst{term.InstRecursive()};
            if (!visited.insert(term_inst).second) {
                continue;
            }
            const IR::Inst* cbuf{term_inst};
            u32 offset{0};
            if (term_inst->GetOpcode() == IR::Opcode::CompositeExtractU32x2 &&
                !term_inst->Arg(0).IsImmediate() && term_inst->Arg(1).IsImmediate()) {
                cbuf = term_inst->Arg(0).InstRecursive();
                offset = term_inst->Arg(1).U32() * 4;
            }
            if ((cbuf->GetOpcode() == IR::Opcode::GetCbufU32 ||
                 cbuf->GetOpcode() == IR::Opcode::GetCbufU32x2) &&
                cbuf->Arg(0).IsImmediate() && cbuf->Arg(1).IsImmediate()) {
                const StorageBufferAddr word{.index = cbuf->Arg(0).U32(),
                                             .offset = cbuf->Arg(1).U32() + offset};
                if (std::ranges::find(words, word, &SummedPointer::word) == words.end()) {
                    words.push_back({word, depth});
                }
                continue;
            }
            switch (term_inst->GetOpcode()) {
            case IR::Opcode::IAdd32:
            case IR::Opcode::Phi:
                for (size_t arg = 0; arg < term_inst->NumArgs(); ++arg) {
                    pending.emplace_back(term_inst->Arg(arg), depth + 1);
                }
                break;
            case IR::Opcode::SelectU32:
                pending.emplace_back(term_inst->Arg(1), depth + 1);
                pending.emplace_back(term_inst->Arg(2), depth + 1);
                break;
            default:
                break;
            }
        }
        return words;
    }};
    const auto high_words{summed_words(high_inst->Arg(1))};
    small_vector<SummedPointer, 2> pointers;
    for (const SummedPointer& low : summed_words(low_addr.value)) {
        StorageBufferAddr high_word{low.word};
        high_word.offset += 4;
        if (Common::IsAligned(low.word.offset, 8) &&
            std::ranges::find(high_words, high_word, &SummedPointer::word) != high_words.end()) {
            pointers.push_back(low);
        }
    }
    return pointers;
}

/// Collects the storage buffer used by a global memory instruction and the instruction itself
void CollectStorageBuffers(IR::Block& block, IR::Inst& inst, StorageInfo& info) {
    // NVN puts storage buffers in a specific range, we have to bias towards these addresses to
    // avoid getting false positives
    static constexpr Bias nvn_bias{
        .index = 0,
        .offset_begin = 0x100,
        .offset_end = 0x700,
        .alignment = 16,
    };
    // Track the low address of the instruction
    const std::optional<LowAddrInfo> low_addr_info{TrackLowAddress(&inst)};
    if (!low_addr_info) {
        // Failed to track the low address, use NVN fallbacks
        return;
    }
    // First try to find storage buffers in the NVN address
    const IR::U32 low_addr{low_addr_info->value};
    const auto cached_track = [&](const Bias* bias, auto& cache, auto& exhausted) {
        if (low_addr.IsImmediate()) {
            return Track(low_addr, bias, exhausted);
        }
        const IR::Inst* const start{low_addr.InstRecursive()};
        if (const auto it = cache.find(start); it != cache.end()) {
            return it->second;
        }
        const std::optional<StorageBufferAddr> result{Track(low_addr, bias, exhausted)};
        cache.emplace(start, result);
        return result;
    };
    std::optional<StorageBufferAddr> storage_buffer{cached_track(&nvn_bias, info.biased_tracks, info.biased_exhausted)};
    if (!storage_buffer) {
        // If it fails, track without a bias
        storage_buffer = cached_track(nullptr, info.unbiased_tracks, info.unbiased_exhausted);
        // The search without a bias takes the nearest constant buffer word, which can be a count
        // the offset is computed from (The Duskbloods' tessellated effects compare c3[0x280] while
        // their base is a pointer read from a table): a table pointer summed into the address wins
        const auto pointers{SummedPointers(inst, *low_addr_info)};
        const bool summed{storage_buffer &&
                          std::ranges::find(pointers, *storage_buffer, &SummedPointer::word) !=
                              pointers.end()};
        if (!summed) {
            if (const std::optional<IndirectAddr> indirect{
                    TrackIndirect(inst, *low_addr_info, false, &info.indirect_base_exhausted)}) {
                if (IsGlobalMemoryWrite(inst)) {
                    info.writes.insert(indirect->storage_buffer);
                }
                info.set.insert(indirect->storage_buffer);
                info.to_replace.push_back(StorageInst{
                    .storage_buffer{indirect->storage_buffer},
                    .inst = &inst,
                    .block = &block,
                    .indirect_base{indirect->base},
                });
                return;
            }
        }
        if (!storage_buffer) {
            // If that also fails, use NVN fallbacks
            ReportUntrackedStorage(inst);
            return;
        }
        LOG_DEBUG(Shader, "Storage buffer tracked without bias, index {} offset {}",
                    storage_buffer->index, storage_buffer->offset);
        // The pointer summed nearest to the address is its base. Pointers tied for nearest (The
        // Duskbloods' c1[0] + c3[0x18]) are a base and an offset that only their values tell
        // apart: loads read the buffer whose base is the closest one at or below the address
        // (from Lichii).
        if (summed) {
            small_vector<StorageBufferAddr, 2> nearest;
            for (const SummedPointer& pointer : pointers) {
                if (pointer.depth == pointers.front().depth) {
                    nearest.push_back(pointer.word);
                }
            }
            if (std::ranges::find(nearest, *storage_buffer) == nearest.end()) {
                storage_buffer = nearest.front();
            }
            if (nearest.size() > 1 && IsGlobalLoad(inst)) {
                StorageInst routed{
                    .storage_buffer{*storage_buffer},
                    .inst = &inst,
                    .block = &block,
                };
                info.set.insert(*storage_buffer);
                for (const StorageBufferAddr& pointer : nearest) {
                    if (pointer != *storage_buffer) {
                        info.set.insert(pointer);
                        routed.alternatives.push_back(pointer);
                    }
                }
                info.to_replace.push_back(routed);
                return;
            }
        }
    }
    // Collect storage buffer and the instruction
    if (IsGlobalMemoryWrite(inst)) {
        info.writes.insert(*storage_buffer);
    }
    info.set.insert(*storage_buffer);
    info.to_replace.push_back(StorageInst{
        .storage_buffer{*storage_buffer},
        .inst = &inst,
        .block = &block,
    });
}

/// Returns the constant buffer word an instruction reads, including one half of a 64-bit read
std::optional<StorageBufferAddr> CbufWord(const IR::Inst* inst) {
    if (inst->GetOpcode() == IR::Opcode::CompositeExtractU32x2 && !inst->Arg(0).IsImmediate()) {
        const IR::Inst* const vector{inst->Arg(0).InstRecursive()};
        if (vector->GetOpcode() != IR::Opcode::GetCbufU32x2 || !vector->Arg(0).IsImmediate() ||
            !vector->Arg(1).IsImmediate()) {
            return std::nullopt;
        }
        return StorageBufferAddr{
            .index = vector->Arg(0).U32(),
            .offset = vector->Arg(1).U32() + inst->Arg(1).U32() * 4,
        };
    }
    if (inst->GetOpcode() != IR::Opcode::GetCbufU32 || !inst->Arg(0).IsImmediate() ||
        !inst->Arg(1).IsImmediate()) {
        return std::nullopt;
    }
    return StorageBufferAddr{.index = inst->Arg(0).U32(), .offset = inst->Arg(1).U32()};
}

/// Bytes a global store or atomic writes
u32 StoreSize(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::WriteGlobalS8:
    case IR::Opcode::WriteGlobalU8:
        return 1;
    case IR::Opcode::WriteGlobalS16:
    case IR::Opcode::WriteGlobalU16:
        return 2;
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::GlobalAtomicIAdd64:
    case IR::Opcode::GlobalAtomicSMin64:
    case IR::Opcode::GlobalAtomicUMin64:
    case IR::Opcode::GlobalAtomicSMax64:
    case IR::Opcode::GlobalAtomicUMax64:
    case IR::Opcode::GlobalAtomicAnd64:
    case IR::Opcode::GlobalAtomicOr64:
    case IR::Opcode::GlobalAtomicXor64:
    case IR::Opcode::GlobalAtomicExchange64:
    case IR::Opcode::GlobalAtomicIAdd32x2:
    case IR::Opcode::GlobalAtomicSMin32x2:
    case IR::Opcode::GlobalAtomicUMin32x2:
    case IR::Opcode::GlobalAtomicSMax32x2:
    case IR::Opcode::GlobalAtomicUMax32x2:
    case IR::Opcode::GlobalAtomicAnd32x2:
    case IR::Opcode::GlobalAtomicOr32x2:
    case IR::Opcode::GlobalAtomicXor32x2:
    case IR::Opcode::GlobalAtomicExchange32x2:
    case IR::Opcode::GlobalAtomicAddF32x2:
    case IR::Opcode::GlobalAtomicMinF32x2:
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return 8;
    case IR::Opcode::WriteGlobal128:
        return 16;
    default:
        return 4;
    }
}

/// An upper bound of an unsigned 32-bit value for every invocation of a dispatch:
/// c + sum(coef[i] * id[i]) over gl_LocalInvocationID.xyz (0-2) and gl_WorkGroupID.xyz (3-5),
/// plus `base` times the low word of the storage buffer's pointer. All coefficients are non-negative, so the
/// bound is largest at the largest ids.
/// An exact bound is the value itself modulo 2^32, so a negative c means the value can wrap below
/// zero and is no bound for an unsigned operation. An inexact bound (a select, mask, shift or field
/// extract) is only an upper bound, with c >= 0: subtracting from it or scaling a value that can
/// wrap by it can wrap too, so those leave the value unknown.
struct IdBound {
    s64 c{};
    std::array<u64, 6> coef{};
    u32 base{};
    bool exact{true};

    bool IsConstant() const {
        return base == 0 && std::ranges::all_of(coef, [](u64 value) { return value == 0; });
    }
    bool HasGroupTerms() const {
        return coef[3] != 0 || coef[4] != 0 || coef[5] != 0;
    }
};

/// Proves where a program's stores to one storage buffer can land relative to its pointer (from
/// Lichii, extended to pointers read from tables).
/// Anything not provably affine in the invocation and workgroup ids with constant non-negative
/// strides (a value loaded from memory or read from another constant buffer word, a loop-carried
/// index, a signed or 64-bit computation) leaves the extent unknown.
class StoreExtentAnalysis {
public:
    explicit StoreExtentAnalysis(StorageBufferAddr buffer_, const std::array<u32, 3>& workgroup_)
        : buffer{buffer_}, workgroup{workgroup_} {}

    /// Extent of one store, merged into `extent`. `pointer`: the low word of a pointer read from a
    /// table, null for one in a constant buffer.
    void AddStore(IR::Inst& inst, const IR::Inst* pointer, StorageWriteExtent& extent) {
        if (pointer != loaded_pointer) {
            loaded_pointer = pointer;
            memo.clear();
        }
        const std::optional<StorageWriteExtent> store{StoreExtent(inst)};
        if (!store) {
            extent = StorageWriteExtent{};
            return;
        }
        MergeStorageWriteExtent(extent, *store);
    }

private:
    static constexpr s64 CONST_LIMIT = s64{1} << 40;
    static constexpr u64 COEF_LIMIT = u64{1} << 32;
    static constexpr u32 MAX_DEPTH = 256;

    std::optional<StorageWriteExtent> StoreExtent(IR::Inst& inst) {
        const std::optional<LowAddrInfo> addr{TrackLowAddress(&inst)};
        if (!addr) {
            return std::nullopt;
        }
        const std::optional<IdBound> low{Evaluate(addr->value, 0)};
        if (!low || low->base != 1 || guard_failed) {
            return std::nullopt;
        }
        // Below zero, invocation 0's offset wraps modulo 2^32 (see IdBound).
        const s64 start{low->c + addr->imm_offset};
        const s64 end{start + StoreSize(inst.GetOpcode())};
        if (start < 0 || end > s64{0xffffffff}) {
            return std::nullopt;
        }
        StorageWriteExtent result{
            .bounded = true,
            .const_end = static_cast<u32>(end),
        };
        for (size_t i = 0; i < 3; ++i) {
            if (low->coef[i] >= COEF_LIMIT || low->coef[i + 3] >= COEF_LIMIT) {
                return std::nullopt;
            }
            result.local_stride[i] = static_cast<u32>(low->coef[i]);
            result.group_stride[i] = static_cast<u32>(low->coef[i + 3]);
        }
        if (guard) {
            if (guard->c > s64{0xffff}) {
                return std::nullopt;
            }
            result.guarded = true;
            result.guard_const = static_cast<u32>((std::max)(guard->c, s64{0}));
            for (size_t i = 0; i < 3; ++i) {
                if (guard->coef[i] > 0xffff || guard->coef[i + 3] > 0xffff) {
                    return std::nullopt;
                }
                result.guard_local_stride[i] = static_cast<u32>(guard->coef[i]);
                result.guard_group_stride[i] = static_cast<u32>(guard->coef[i + 3]);
            }
        }
        return result;
    }

    static std::optional<IdBound> Checked(IdBound value) {
        if (value.c > CONST_LIMIT || value.c < -CONST_LIMIT || value.base > 1) {
            return std::nullopt;
        }
        for (const u64 coef : value.coef) {
            if (coef >= COEF_LIMIT) {
                return std::nullopt;
            }
        }
        return value;
    }

    static std::optional<IdBound> Constant(s64 value) {
        return IdBound{.c = value};
    }

    static std::optional<IdBound> Inexact(IdBound value) {
        value.exact = false;
        return value;
    }

    static std::optional<IdBound> Sum(const IdBound& lhs, const IdBound& rhs) {
        // An upper bound minus a constant: the value itself can be below the constant
        if ((!lhs.exact && rhs.c < 0) || (!rhs.exact && lhs.c < 0)) {
            return std::nullopt;
        }
        IdBound result{
            .c = lhs.c + rhs.c, .base = lhs.base + rhs.base, .exact = lhs.exact && rhs.exact};
        for (size_t i = 0; i < result.coef.size(); ++i) {
            result.coef[i] = lhs.coef[i] + rhs.coef[i];
        }
        return Checked(result);
    }

    /// Component-wise maximum: a bound of either value (ids are non-negative). A value that can
    /// wrap below zero is larger than any bound of the other.
    static std::optional<IdBound> Max(const IdBound& lhs, const IdBound& rhs) {
        if (lhs.base != rhs.base || lhs.c < 0 || rhs.c < 0) {
            return std::nullopt;
        }
        IdBound result{.c = (std::max)(lhs.c, rhs.c), .base = lhs.base, .exact = false};
        for (size_t i = 0; i < result.coef.size(); ++i) {
            result.coef[i] = (std::max)(lhs.coef[i], rhs.coef[i]);
        }
        return result;
    }

    /// value * factor, where an inexact factor only bounds the multiplier: then the value must not
    /// wrap below zero
    static std::optional<IdBound> Scale(const IdBound& value, u64 factor,
                                        bool exact_factor = true) {
        if (value.base != 0 || factor >= COEF_LIMIT || (!exact_factor && value.c < 0)) {
            return std::nullopt;
        }
        // Before multiplying: |c| is at most 2^40 and the factor below 2^32, so the product can
        // overflow 64 bits (either sign)
        const u64 magnitude{static_cast<u64>(value.c < 0 ? -value.c : value.c)};
        if (magnitude != 0 && factor > static_cast<u64>(CONST_LIMIT) / magnitude) {
            return std::nullopt;
        }
        IdBound result{.c = value.c * static_cast<s64>(factor),
                       .exact = value.exact && exact_factor};
        for (size_t i = 0; i < result.coef.size(); ++i) {
            if (value.coef[i] != 0 && factor > (COEF_LIMIT - 1) / value.coef[i]) {
                return std::nullopt;
            }
            result.coef[i] = value.coef[i] * factor;
        }
        return Checked(result);
    }

    /// value >> shift, rounded up term by term (the sum of the rounded terms bounds the shifted sum)
    static std::optional<IdBound> ShiftDown(const IdBound& value, u32 shift) {
        if (value.base != 0 || value.c < 0 || shift >= 32) {
            return std::nullopt;
        }
        const auto up = [shift](u64 x) { return (x + (u64{1} << shift) - 1) >> shift; };
        IdBound result{.c = static_cast<s64>(up(static_cast<u64>(value.c))), .exact = false};
        for (size_t i = 0; i < result.coef.size(); ++i) {
            result.coef[i] = up(value.coef[i]);
        }
        return result;
    }

    /// The value's bound when only its local-id terms vary (the workgroup size is fixed), or
    /// nullopt when it has workgroup terms or the pointer
    std::optional<u64> StaticMax(const IdBound& value) const {
        if (value.base != 0 || value.HasGroupTerms() || value.c < 0) {
            return std::nullopt;
        }
        u64 total{static_cast<u64>(value.c)};
        for (size_t i = 0; i < 3; ++i) {
            if (workgroup[i] == 0) {
                return std::nullopt;
            }
            total += value.coef[i] * (workgroup[i] - 1);
        }
        return total;
    }

    /// Requires a value to stay below 2^16 for the bound to hold
    void Guard(const IdBound& value) {
        if (value.base != 0 || value.c < 0) {
            guard_failed = true;
            return;
        }
        if (!guard) {
            guard = value;
            return;
        }
        const std::optional<IdBound> merged{Max(*guard, value)};
        if (!merged) {
            guard_failed = true;
            return;
        }
        guard = *merged;
    }

    std::optional<IdBound> BitFieldExtract(const IR::Inst& inst, u32 depth) {
        if (!inst.Arg(1).IsImmediate() || !inst.Arg(2).IsImmediate()) {
            return std::nullopt;
        }
        const u32 offset{inst.Arg(1).U32()};
        const u32 count{inst.Arg(2).U32()};
        if (offset >= 32 || count == 0 || count > 32) {
            return std::nullopt;
        }
        if (inst.Arg(0).IsImmediate()) {
            const u64 field{(u64{inst.Arg(0).U32()} >> offset) & ((u64{1} << count) - 1)};
            return Constant(static_cast<s64>(field));
        }
        const std::optional<IdBound> source{Evaluate(inst.Arg(0), depth + 1)};
        const std::optional<IdBound> field_max{
            count <= 24 ? Inexact(IdBound{.c = (s64{1} << count) - 1}) : std::nullopt};
        if (!source || source->base != 0 || source->c < 0) {
            return field_max;
        }
        if (const std::optional<u64> static_max{StaticMax(*source)}) {
            if (offset < 64 && (*static_max >> offset) == 0) {
                return Constant(0);
            }
        }
        if (offset == 0) {
            // A low field is at most the whole value
            return count == 32 ? source : Inexact(*source);
        }
        if (offset >= 16) {
            // The high half of a lowered 32-bit multiplication's operand: zero while the operand
            // stays below 2^16, which the dispatch checks
            Guard(*source);
            return Constant(0);
        }
        return ShiftDown(*source, offset);
    }

    std::optional<IdBound> Evaluate(const IR::Value& value, u32 depth) {
        if (value.IsImmediate()) {
            if (value.Type() != IR::Type::U32) {
                return std::nullopt;
            }
            return Constant(static_cast<s64>(static_cast<s32>(value.U32())));
        }
        if (depth > MAX_DEPTH) {
            return std::nullopt;
        }
        const IR::Inst* const inst{value.InstRecursive()};
        if (const auto it{memo.find(inst)}; it != memo.end()) {
            return it->second;
        }
        if (!active.insert(inst).second) {
            // A cycle: a loop-carried value
            return std::nullopt;
        }
        const std::optional<IdBound> result{EvaluateInst(*inst, depth)};
        active.erase(inst);
        memo.emplace(inst, result);
        return result;
    }

    std::optional<IdBound> EvaluateInst(const IR::Inst& inst, u32 depth) {
        if (loaded_pointer == &inst) {
            return IdBound{.base = 1};
        }
        if (const std::optional<StorageBufferAddr> word{CbufWord(&inst)}) {
            if (*word == buffer) {
                return IdBound{.base = 1};
            }
            return std::nullopt;
        }
        const auto arg{[&](size_t index) { return Evaluate(inst.Arg(index), depth + 1); }};
        switch (inst.GetOpcode()) {
        case IR::Opcode::CompositeExtractU32x3: {
            if (inst.Arg(0).IsImmediate() || !inst.Arg(1).IsImmediate() || inst.Arg(1).U32() > 2) {
                return std::nullopt;
            }
            const IR::Opcode vector{inst.Arg(0).InstRecursive()->GetOpcode()};
            const u32 element{inst.Arg(1).U32()};
            IdBound result;
            if (vector == IR::Opcode::LocalInvocationId) {
                result.coef[element] = 1;
            } else if (vector == IR::Opcode::WorkgroupId) {
                result.coef[3 + element] = 1;
            } else {
                return std::nullopt;
            }
            return result;
        }
        case IR::Opcode::IAdd32: {
            const auto lhs{arg(0)};
            const auto rhs{lhs ? arg(1) : std::nullopt};
            return lhs && rhs ? Sum(*lhs, *rhs) : std::nullopt;
        }
        case IR::Opcode::ISub32: {
            const auto lhs{arg(0)};
            const auto rhs{lhs ? arg(1) : std::nullopt};
            // Subtracting a bound of the subtrahend bounds nothing
            if (!lhs || !rhs || !rhs->IsConstant() || !rhs->exact) {
                return std::nullopt;
            }
            return Sum(*lhs, IdBound{.c = -rhs->c});
        }
        case IR::Opcode::IMul32: {
            const auto lhs{arg(0)};
            const auto rhs{lhs ? arg(1) : std::nullopt};
            if (!lhs || !rhs) {
                return std::nullopt;
            }
            if (rhs->IsConstant() && rhs->c >= 0) {
                return Scale(*lhs, static_cast<u64>(rhs->c), rhs->exact);
            }
            if (lhs->IsConstant() && lhs->c >= 0) {
                return Scale(*rhs, static_cast<u64>(lhs->c), lhs->exact);
            }
            return std::nullopt;
        }
        case IR::Opcode::ShiftLeftLogical32: {
            if (!inst.Arg(1).IsImmediate() || inst.Arg(1).U32() >= 32) {
                return std::nullopt;
            }
            const auto lhs{arg(0)};
            return lhs ? Scale(*lhs, u64{1} << inst.Arg(1).U32()) : std::nullopt;
        }
        case IR::Opcode::ShiftRightLogical32: {
            if (!inst.Arg(1).IsImmediate()) {
                return std::nullopt;
            }
            const auto lhs{arg(0)};
            return lhs ? ShiftDown(*lhs, inst.Arg(1).U32()) : std::nullopt;
        }
        case IR::Opcode::BitwiseAnd32: {
            // x & y <= min(x, y) for unsigned values
            const auto lhs{arg(0)};
            const auto rhs{arg(1)};
            const auto usable{[](const std::optional<IdBound>& bound) {
                return bound && bound->base == 0 && bound->c >= 0;
            }};
            for (const auto* side : {&rhs, &lhs}) {
                if (usable(*side) && (*side)->IsConstant() && (*side)->c <= 0xffffff) {
                    return Inexact(**side);
                }
            }
            for (const auto* side : {&lhs, &rhs}) {
                if (usable(*side)) {
                    return Inexact(**side);
                }
            }
            return std::nullopt;
        }
        case IR::Opcode::BitwiseOr32:
        case IR::Opcode::BitwiseXor32:
        case IR::Opcode::UMax32: {
            // x | y, x ^ y and max(x, y) are at most x + y for unsigned values
            const auto lhs{arg(0)};
            const auto rhs{lhs ? arg(1) : std::nullopt};
            if (!lhs || !rhs || lhs->base != 0 || rhs->base != 0 || lhs->c < 0 || rhs->c < 0) {
                return std::nullopt;
            }
            const auto sum{Sum(*lhs, *rhs)};
            return sum ? Inexact(*sum) : std::nullopt;
        }
        case IR::Opcode::UMin32: {
            const auto lhs{arg(0)};
            const auto rhs{arg(1)};
            for (const auto* side : {&rhs, &lhs}) {
                if (*side && (*side)->base == 0 && (*side)->c >= 0) {
                    return Inexact(**side);
                }
            }
            return std::nullopt;
        }
        case IR::Opcode::BitFieldUExtract:
            return BitFieldExtract(inst, depth);
        case IR::Opcode::BitFieldInsert: {
            // (base & ~mask) | ((insert << offset) & mask) <= base + (insert << offset)
            if (!inst.Arg(2).IsImmediate() || !inst.Arg(3).IsImmediate() ||
                inst.Arg(2).U32() >= 32) {
                return std::nullopt;
            }
            const auto base_value{arg(0)};
            const auto insert{base_value ? arg(1) : std::nullopt};
            if (!base_value || !insert || base_value->base != 0 || insert->base != 0 ||
                base_value->c < 0 || insert->c < 0) {
                return std::nullopt;
            }
            const auto shifted{Scale(*insert, u64{1} << inst.Arg(2).U32())};
            const auto sum{shifted ? Sum(*base_value, *shifted) : std::nullopt};
            return sum ? Inexact(*sum) : std::nullopt;
        }
        case IR::Opcode::SelectU32: {
            const auto lhs{arg(1)};
            const auto rhs{lhs ? arg(2) : std::nullopt};
            return lhs && rhs ? Max(*lhs, *rhs) : std::nullopt;
        }
        case IR::Opcode::Phi: {
            std::optional<IdBound> result;
            for (size_t index = 0; index < inst.NumArgs(); ++index) {
                const auto incoming{arg(index)};
                if (!incoming) {
                    return std::nullopt;
                }
                result = result ? Max(*result, *incoming) : incoming;
                if (!result) {
                    return std::nullopt;
                }
            }
            return result;
        }
        default:
            return std::nullopt;
        }
    }

    StorageBufferAddr buffer;
    const IR::Inst* loaded_pointer{};
    std::array<u32, 3> workgroup;
    Common::unordered_map<const IR::Inst*, std::optional<IdBound>> memo;
    Common::unordered_set<const IR::Inst*> active;
    std::optional<IdBound> guard;
    bool guard_failed{};
};

/// The stride of a store at pointer + index * stride + constant that stays inside its element, or 0
u32 StoreStride(IR::Inst& inst, const IR::Inst* pointer) {
    const std::optional<LowAddrInfo> address{TrackLowAddress(&inst)};
    if (!address || pointer == nullptr) {
        return 0;
    }
    s64 constant{address->imm_offset};
    size_t pointers{};
    std::optional<u32> stride;
    small_vector<IR::Value, 8> terms{address->value};
    for (size_t steps = 0; !terms.empty(); ++steps) {
        const IR::Value term{terms.back()};
        terms.pop_back();
        if (term.IsImmediate()) {
            constant += static_cast<s32>(term.U32());
            continue;
        }
        const IR::Inst* const value{term.InstRecursive()};
        if (value == pointer) {
            ++pointers;
            continue;
        }
        if (value->GetOpcode() == IR::Opcode::IAdd32 && steps < 32) {
            terms.push_back(value->Arg(0));
            terms.push_back(value->Arg(1));
            continue;
        }
        const bool shifted{value->GetOpcode() == IR::Opcode::ShiftLeftLogical32};
        if (stride || (!shifted && value->GetOpcode() != IR::Opcode::IMul32) ||
            !value->Arg(1).IsImmediate() || (shifted && value->Arg(1).U32() >= 16)) {
            return 0;
        }
        stride = shifted ? 1U << value->Arg(1).U32() : value->Arg(1).U32();
    }
    if (pointers != 1 || !stride || constant < 0 ||
        constant + StoreSize(inst.GetOpcode()) > *stride) {
        return 0;
    }
    return *stride;
}

/// Counts the comparisons of a byte offset / 4 with the word 8 bytes into the record that holds a
/// written buffer's pointer: the size in words of a view {address, size}, which The Duskbloods'
/// compute programs check each store against and skip those past it.
std::map<StorageBufferAddr, size_t> ViewSizeChecks(
    const IR::Program& program, const std::map<StorageBufferAddr, size_t>& written) {
    std::map<StorageBufferAddr, size_t> result;
    if (std::ranges::none_of(written, [](const auto& entry) {
            return entry.first.indirect != ~0U && entry.first.indirect2 == 0;
        })) {
        return result;
    }
    const auto checked_view{[&](const IR::Value& size,
                                const IR::Value& index) -> std::optional<StorageBufferAddr> {
        if (size.IsImmediate() || index.IsImmediate()) {
            return std::nullopt;
        }
        const IR::Inst* const shift{index.InstRecursive()};
        if (shift->GetOpcode() != IR::Opcode::ShiftRightLogical32 ||
            !shift->Arg(1).IsImmediate() || shift->Arg(1).U32() != 2) {
            return std::nullopt;
        }
        IR::Inst* const load{size.InstRecursive()};
        if (load->GetOpcode() != IR::Opcode::LoadGlobal32) {
            return std::nullopt;
        }
        const std::optional<LowAddrInfo> address{TrackLowAddress(load)};
        if (!address || address->imm_offset != 8 || address->value.IsImmediate()) {
            return std::nullopt;
        }
        const std::optional<IndirectAddr> record{TrackIndirect(*load, *address)};
        if (!record || record->storage_buffer.indirect2 != ~0U ||
            address->value.InstRecursive() != record->base.InstRecursive()) {
            return std::nullopt;
        }
        StorageBufferAddr view{record->storage_buffer};
        view.indirect2 = 0;
        return view;
    }};
    for (const IR::Block* const block : program.post_order_blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            const bool greater{inst.GetOpcode() == IR::Opcode::UGreaterThan};
            if (!greater && inst.GetOpcode() != IR::Opcode::ULessThan) {
                continue;
            }
            const auto view{checked_view(inst.Arg(greater ? 0 : 1), inst.Arg(greater ? 1 : 0))};
            if (view && written.contains(*view)) {
                ++result[*view];
            }
        }
    }
    return result;
}

/// Returns the offset in indices (not bytes) for an equivalent storage instruction
IR::U32 StorageOffset(IR::Block& block, IR::Inst& inst, StorageBufferAddr buffer, u32 alignment,
                      const IR::Value& indirect_base) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    IR::U32 offset;
    if (const std::optional<LowAddrInfo> low_addr{TrackLowAddress(&inst)}) {
        offset = low_addr->value;
        if (low_addr->imm_offset != 0) {
            offset = ir.IAdd(offset, ir.Imm32(low_addr->imm_offset));
        }
    } else {
        offset = ir.UConvert(32, IR::U64{inst.Arg(0)});
    }
    // Subtract the least significant 32 bits from the guest offset. The result is the storage
    // buffer offset in bytes.
    IR::U32 low_cbuf{buffer.indirect != ~0U
                         ? IR::U32{indirect_base}
                         : ir.GetCbuf(ir.Imm32(buffer.index), ir.Imm32(buffer.offset))};

    // Align the offset base to match the host alignment requirements
    low_cbuf = ir.BitwiseAnd(low_cbuf, ir.Imm32(~(alignment - 1U)));
    return ir.ISub(offset, low_cbuf);
}

/// Replace a global memory load instruction with its storage buffer equivalent
void ReplaceLoad(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
                 const IR::U32& offset) {
    const IR::Opcode new_opcode{GlobalToStorage(inst.GetOpcode())};
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::Value value{&*block.PrependNewInst(it, new_opcode, {storage_index, offset})};
    inst.ReplaceUsesWith(value);
}

/// Replace a global memory write instruction with its storage buffer equivalent
void ReplaceWrite(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
                  const IR::U32& offset) {
    const IR::Opcode new_opcode{GlobalToStorage(inst.GetOpcode())};
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    block.PrependNewInst(it, new_opcode, {storage_index, offset, inst.Arg(1)});
    inst.Invalidate();
}

/// Replace an atomic operation on global memory instruction with its storage buffer equivalent
void ReplaceAtomic(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
                   const IR::U32& offset) {
    const IR::Opcode new_opcode{GlobalToStorage(inst.GetOpcode())};
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::Value value{
        &*block.PrependNewInst(it, new_opcode, {storage_index, offset, inst.Arg(1)})};
    inst.ReplaceUsesWith(value);
}

/// Replace a global memory instruction with its storage buffer equivalent
void Replace(IR::Block& block, IR::Inst& inst, const IR::U32& storage_index,
             const IR::U32& offset) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadGlobalS8:
    case IR::Opcode::LoadGlobalU8:
    case IR::Opcode::LoadGlobalS16:
    case IR::Opcode::LoadGlobalU16:
    case IR::Opcode::LoadGlobal32:
    case IR::Opcode::LoadGlobal64:
    case IR::Opcode::LoadGlobal128:
        return ReplaceLoad(block, inst, storage_index, offset);
    case IR::Opcode::WriteGlobalS8:
    case IR::Opcode::WriteGlobalU8:
    case IR::Opcode::WriteGlobalS16:
    case IR::Opcode::WriteGlobalU16:
    case IR::Opcode::WriteGlobal32:
    case IR::Opcode::WriteGlobal64:
    case IR::Opcode::WriteGlobal128:
        return ReplaceWrite(block, inst, storage_index, offset);
    case IR::Opcode::GlobalAtomicIAdd32:
    case IR::Opcode::GlobalAtomicSMin32:
    case IR::Opcode::GlobalAtomicUMin32:
    case IR::Opcode::GlobalAtomicSMax32:
    case IR::Opcode::GlobalAtomicUMax32:
    case IR::Opcode::GlobalAtomicInc32:
    case IR::Opcode::GlobalAtomicDec32:
    case IR::Opcode::GlobalAtomicAnd32:
    case IR::Opcode::GlobalAtomicOr32:
    case IR::Opcode::GlobalAtomicXor32:
    case IR::Opcode::GlobalAtomicExchange32:
    case IR::Opcode::GlobalAtomicIAdd64:
    case IR::Opcode::GlobalAtomicSMin64:
    case IR::Opcode::GlobalAtomicUMin64:
    case IR::Opcode::GlobalAtomicSMax64:
    case IR::Opcode::GlobalAtomicUMax64:
    case IR::Opcode::GlobalAtomicAnd64:
    case IR::Opcode::GlobalAtomicOr64:
    case IR::Opcode::GlobalAtomicXor64:
    case IR::Opcode::GlobalAtomicExchange64:
    case IR::Opcode::GlobalAtomicIAdd32x2:
    case IR::Opcode::GlobalAtomicSMin32x2:
    case IR::Opcode::GlobalAtomicUMin32x2:
    case IR::Opcode::GlobalAtomicSMax32x2:
    case IR::Opcode::GlobalAtomicUMax32x2:
    case IR::Opcode::GlobalAtomicAnd32x2:
    case IR::Opcode::GlobalAtomicOr32x2:
    case IR::Opcode::GlobalAtomicXor32x2:
    case IR::Opcode::GlobalAtomicExchange32x2:
    case IR::Opcode::GlobalAtomicAddF32:
    case IR::Opcode::GlobalAtomicAddF16x2:
    case IR::Opcode::GlobalAtomicAddF32x2:
    case IR::Opcode::GlobalAtomicMinF16x2:
    case IR::Opcode::GlobalAtomicMinF32x2:
    case IR::Opcode::GlobalAtomicMaxF16x2:
    case IR::Opcode::GlobalAtomicMaxF32x2:
        return ReplaceAtomic(block, inst, storage_index, offset);
    default:
        throw InvalidArgument("Invalid global memory opcode {}", inst.GetOpcode());
    }
}

/// The low word of a table buffer's pointer, as a value an access can use. The address can reach the
/// access from several loads of the pointer, one per branch, and only one of them is known here. If
/// that one does not run before every way to the access, the pointer is read again at the access.
/// Carried there by phis it was undefined on the other ways: The Duskbloods' particle emitter
/// (0b85f31a561df11a) then added to random words up to 8 MiB past its 1 KiB of random number state,
/// among them hair vertices.
class TablePointer {
public:
    TablePointer(IR::Program& program_, const StorageBufferSet& set_, u32 alignment_)
        : program{program_}, set{set_}, alignment{alignment_} {}

    IR::Value At(const StorageInst& access) {
        const IR::Value& base{access.indirect_base};
        if (base.IsImmediate() || Dominates(base.InstRecursive(), access.block)) {
            return base;
        }
        // From the constant buffer word through one or two tables
        const StorageBufferAddr& buffer{access.storage_buffer};
        IR::IREmitter ir{*access.block, IR::Block::InstructionList::s_iterator_to(*access.inst)};
        IR::U32 pointer{ir.GetCbuf(ir.Imm32(buffer.index), ir.Imm32(buffer.offset))};
        StorageBufferAddr table{.index = buffer.index, .offset = buffer.offset};
        for (const u32 entry : {buffer.indirect, buffer.indirect2}) {
            if (entry == ~0U) {
                break;
            }
            const auto it{set.find(table)};
            if (it == set.end()) {
                throw NotImplementedException("Table of a storage buffer is not bound");
            }
            const IR::U32 aligned{ir.BitwiseAnd(pointer, ir.Imm32(~(alignment - 1U)))};
            const IR::U32 offset{ir.ISub(ir.IAdd(pointer, ir.Imm32(entry)), aligned)};
            const IR::U32 binding{ir.Imm32(static_cast<u32>(set.index_of(it)))};
            const IR::Value loaded{&*access.block->PrependNewInst(
                IR::Block::InstructionList::s_iterator_to(*access.inst),
                IR::Opcode::LoadStorage64, {binding, offset})};
            pointer = IR::U32{ir.CompositeExtract(loaded, 0)};
            (table.indirect == ~0U ? table.indirect : table.indirect2) = entry;
        }
        return pointer;
    }

private:
    /// Whether an instruction runs before every way from the entry to another block's access
    bool Dominates(const IR::Inst* inst, IR::Block* access_block) {
        if (inst_blocks.empty()) {
            BuildDominance();
        }
        const auto found{inst_blocks.find(inst)};
        if (found == inst_blocks.end()) {
            return true; // Made for another access of its block: not a tracked load
        }
        IR::Block* const def_block{found->second};
        if (def_block == access_block) {
            return true;
        }
        const auto def_num{block_numbers.find(def_block)};
        const auto access_num{block_numbers.find(access_block)};
        if (def_num == block_numbers.end() || access_num == block_numbers.end()) {
            return false;
        }
        const size_t target{def_num->second};
        for (size_t number = access_num->second; idom[number] != NONE;) {
            if (idom[number] == number) {
                return false;
            }
            number = idom[number];
            if (number == target) {
                return true;
            }
        }
        return false;
    }

    void BuildDominance() {
        for (IR::Block* const block : program.blocks) {
            for (const IR::Inst& block_inst : block->Instructions()) {
                inst_blocks.emplace(&block_inst, block);
            }
        }
        const IR::BlockList& order{program.post_order_blocks};
        block_numbers.reserve(order.size());
        for (size_t number = 0; number < order.size(); ++number) {
            block_numbers.emplace(order[number], number);
        }
        idom.assign(order.size(), NONE);
        if (order.empty()) {
            return;
        }
        const size_t entry{order.size() - 1};
        idom[entry] = entry;
        const auto intersect{[this](size_t lhs, size_t rhs) {
            while (lhs != rhs) {
                while (lhs < rhs) {
                    lhs = idom[lhs];
                }
                while (rhs < lhs) {
                    rhs = idom[rhs];
                }
            }
            return lhs;
        }};
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t number = entry; number-- > 0;) {
                size_t dominator{NONE};
                for (const IR::Block* const pred : order[number]->ImmPredecessors()) {
                    const auto it{block_numbers.find(pred)};
                    if (it == block_numbers.end() || idom[it->second] == NONE) {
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

    static constexpr size_t NONE{~size_t{0}};
    IR::Program& program;
    const StorageBufferSet& set;
    u32 alignment;
    Common::unordered_map<const IR::Inst*, IR::Block*> inst_blocks;
    Common::unordered_map<const IR::Block*, size_t> block_numbers;
    std::vector<size_t> idom;
};

/// Replaces a load whose address sums several pointers with a load from each of their buffers,
/// keeping the one from the buffer whose base is the closest one at or below the address. Every
/// other load reads offset 0, so none of them reads past its buffer.
void ReplaceRoutedLoad(IR::Block& block, IR::Inst& inst, const StorageBufferSet& set,
                       const StorageInst& storage_inst, u32 alignment) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::Value addr{ir.UnpackUint2x32(IR::U64{inst.Arg(0)})};
    const IR::U32 addr_lo{ir.CompositeExtract(addr, 0)};
    const IR::U32 addr_hi{ir.CompositeExtract(addr, 1)};
    const auto less{[&](const IR::U32& a_lo, const IR::U32& a_hi, const IR::U32& b_lo,
                        const IR::U32& b_hi) {
        return ir.LogicalOr(ir.ILessThan(a_hi, b_hi, false),
                            ir.LogicalAnd(ir.IEqual(a_hi, b_hi), ir.ILessThan(a_lo, b_lo, false)));
    }};
    small_vector<StorageBufferAddr, 3> buffers{storage_inst.storage_buffer};
    buffers.insert(buffers.end(), storage_inst.alternatives.begin(),
                   storage_inst.alternatives.end());
    // The tracked buffer is kept when no base is at or below the address
    IR::U32 route{ir.Imm32(0)};
    IR::U32 best_lo{ir.Imm32(~0U)};
    IR::U32 best_hi{ir.Imm32(~0U)};
    for (size_t i = 0; i < buffers.size(); ++i) {
        const IR::U32 binding{ir.Imm32(buffers[i].index)};
        const IR::U32 base_lo{ir.BitwiseAnd(ir.GetCbuf(binding, ir.Imm32(buffers[i].offset)),
                                            ir.Imm32(~(alignment - 1U)))};
        const IR::U32 base_hi{ir.GetCbuf(binding, ir.Imm32(buffers[i].offset + 4))};
        const IR::U1 borrow{ir.ILessThan(addr_lo, base_lo, false)};
        const IR::U32 distance_lo{ir.ISub(addr_lo, base_lo)};
        const IR::U32 distance_hi{
            ir.ISub(ir.ISub(addr_hi, base_hi), IR::U32{ir.Select(borrow, ir.Imm32(1), ir.Imm32(0))})};
        const IR::U1 better{ir.LogicalAnd(ir.LogicalNot(less(addr_lo, addr_hi, base_lo, base_hi)),
                                          less(distance_lo, distance_hi, best_lo, best_hi))};
        route = IR::U32{ir.Select(better, ir.Imm32(static_cast<u32>(i)), route)};
        best_lo = IR::U32{ir.Select(better, distance_lo, best_lo)};
        best_hi = IR::U32{ir.Select(better, distance_hi, best_hi)};
    }
    const size_t components{inst.GetOpcode() == IR::Opcode::LoadGlobal128  ? 4U
                            : inst.GetOpcode() == IR::Opcode::LoadGlobal64 ? 2U
                                                                           : 1U};
    const auto select{[&](const IR::U1& condition, const IR::Value& lhs, const IR::Value& rhs) {
        if (components == 1) {
            return ir.Select(condition, lhs, rhs);
        }
        std::array<IR::Value, 4> elements;
        for (size_t element = 0; element < components; ++element) {
            elements[element] = ir.Select(condition, ir.CompositeExtract(lhs, element),
                                          ir.CompositeExtract(rhs, element));
        }
        return components == 2 ? ir.CompositeConstruct(elements[0], elements[1])
                               : ir.CompositeConstruct(elements[0], elements[1], elements[2],
                                                       elements[3]);
    }};
    const IR::Opcode new_opcode{GlobalToStorage(inst.GetOpcode())};
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    IR::Value result;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const IR::U1 picked{ir.IEqual(route, ir.Imm32(static_cast<u32>(i)))};
        const IR::U32 offset{StorageOffset(block, inst, buffers[i], alignment, {})};
        const IR::U32 index{
            IR::Value{static_cast<u32>(set.index_of(set.find(buffers[i])))}};
        const IR::Value load{&*block.PrependNewInst(
            it, new_opcode, {index, IR::U32{ir.Select(picked, offset, ir.Imm32(0))}})};
        result = i == 0 ? load : select(picked, load, result);
    }
    inst.ReplaceUsesWith(result);
}

} // Anonymous namespace

void GlobalMemoryToStorageBufferPassTables(IR::Program& program,
                                            const HostTranslateInfo& host_info) {
    StorageInfo info;
    size_t stores{};
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsGlobalMemory(inst)) {
                continue;
            }
            stores += IsGlobalMemoryWrite(inst) ? 1 : 0;
            CollectStorageBuffers(*block, inst, info);
        }
    }
    // How far the stores reach, before the accesses are rebased (the analysis reads the guest
    // addresses). A store left global is routed at run time, to a buffer not known here.
    std::map<StorageBufferAddr, StorageWriteExtent> extents;
    std::map<StorageBufferAddr, size_t> store_counts;
    std::map<StorageBufferAddr, u32> strides;
    if (stores == static_cast<size_t>(std::ranges::count_if(
                      info.to_replace, [](const StorageInst& storage_inst) {
                          return IsGlobalMemoryWrite(*storage_inst.inst);
                      }))) {
        std::map<StorageBufferAddr, StoreExtentAnalysis> analyses;
        for (const StorageInst& storage_inst : info.to_replace) {
            const StorageBufferAddr& storage_buffer{storage_inst.storage_buffer};
            if (!IsGlobalMemoryWrite(*storage_inst.inst)) {
                continue;
            }
            const auto [analysis, first]{analyses.try_emplace(
                storage_buffer, StoreExtentAnalysis{storage_buffer, program.workgroup_size})};
            if (first) {
                // An empty bounded extent, widened by every store
                extents.emplace(storage_buffer, StorageWriteExtent{.bounded = true});
            }
            analysis->second.AddStore(*storage_inst.inst,
                                      storage_inst.indirect_base.IsEmpty()
                                          ? nullptr
                                          : storage_inst.indirect_base.InstRecursive(),
                                      extents[storage_buffer]);
            ++store_counts[storage_buffer];
            const u32 stride{storage_buffer.indirect2 == 0
                                 ? StoreStride(*storage_inst.inst,
                                               storage_inst.indirect_base.InstRecursive())
                                 : 0U};
            const auto [shared, first_store]{strides.try_emplace(storage_buffer, stride)};
            if (!first_store && shared->second != stride) {
                shared->second = 0;
            }
        }
    }
    const std::map<StorageBufferAddr, size_t> size_checks{ViewSizeChecks(program, store_counts)};
    for (const StorageBufferAddr& storage_buffer : info.set) {
        const auto extent{extents.find(storage_buffer)};
        const auto checks{size_checks.find(storage_buffer)};
        const auto stride{strides.find(storage_buffer)};
        u32 view_stride{stride != strides.end() ? stride->second : 0U};
        if (checks != size_checks.end() && checks->second >= store_counts.at(storage_buffer)) {
            view_stride = sizeof(u32);
        } else if (view_stride == 0 && storage_buffer.indirect2 == 0 && extent != extents.end()) {
            // The stores do not tell the element size: more than an element can have (2 KiB)
            view_stride = 4096;
        }
        program.info.storage_buffers_descriptors.push_back({
            .cbuf_index = storage_buffer.index,
            .cbuf_offset = storage_buffer.offset,
            .count = 1,
            .is_written = info.writes.contains(storage_buffer),
            .indirect_offset = storage_buffer.indirect,
            .indirect_offset2 = storage_buffer.indirect2,
            .write_extent = extent != extents.end() ? extent->second : StorageWriteExtent{},
            .view_stride = view_stride,
        });
    }
    TablePointer table_pointer{program, info.set, u32(host_info.min_ssbo_alignment)};
    for (const StorageInst& storage_inst : info.to_replace) {
        const StorageBufferAddr storage_buffer{storage_inst.storage_buffer};
        const auto it{info.set.find(storage_inst.storage_buffer)};
        const IR::U32 index{IR::Value{static_cast<u32>(info.set.index_of(it))}};
        IR::Block* const block{storage_inst.block};
        IR::Inst* const inst{storage_inst.inst};
        if (!storage_inst.alternatives.empty() && host_info.support_int64) {
            ReplaceRoutedLoad(*block, *inst, info.set, storage_inst,
                              u32(host_info.min_ssbo_alignment));
            continue;
        }
        const IR::Value indirect_base{storage_buffer.indirect != ~0U
                                          ? table_pointer.At(storage_inst)
                                          : storage_inst.indirect_base};
        const IR::U32 offset{StorageOffset(*block, *inst, storage_buffer,
                                           u32(host_info.min_ssbo_alignment), indirect_base)};
        Replace(*block, *inst, index, offset);
    }
}

} // namespace Shader::Optimization
