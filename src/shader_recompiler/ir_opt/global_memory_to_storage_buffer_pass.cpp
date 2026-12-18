// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <deque>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <boost/container/flat_set.hpp>
#include <boost/container/small_vector.hpp>

#include "common/alignment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/breadth_first_search.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/carried_value.h"
#include "shader_recompiler/ir_opt/passes.h"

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
    std::unordered_map<const IR::Inst*, std::optional<StorageBufferAddr>> biased_tracks;
    std::unordered_map<const IR::Inst*, std::optional<StorageBufferAddr>> unbiased_tracks;
    /// Instructions from which a search with (or without) the bias cannot succeed. Each search
    /// from a new address otherwise walked again what failed searches had walked: 725 failing
    /// biased searches of ~5,600 instructions each in a 28,000 instruction compute shader.
    std::unordered_set<const IR::Inst*> biased_exhausted;
    std::unordered_set<const IR::Inst*> unbiased_exhausted;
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
std::optional<IndirectAddr> TrackIndirect(IR::Inst& inst, const LowAddrInfo& low_addr,
                                          bool nested = false) {
    const IR::Inst* const addr_inst{inst.Arg(0).IsImmediate() ? nullptr
                                                              : inst.Arg(0).InstRecursive()};
    if (low_addr.value.IsImmediate() || !addr_inst) {
        return std::nullopt;
    }
    // The base pointer's low word, among the terms of the low address
    const auto base{BreadthFirstSearch(
        low_addr.value, [](const IR::Inst* candidate) -> std::optional<const IR::Inst*> {
            if (const auto word{LoadedWord(*candidate)}; word && word->second % 2 == 0) {
                return candidate;
            }
            return std::nullopt;
        })};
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
        const std::optional<IndirectAddr> table{TrackIndirect(*table_load, *load_addr, true)};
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
        std::unordered_set<const IR::Inst*> visited;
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
            if (const std::optional<IndirectAddr> indirect{TrackIndirect(inst, *low_addr_info)}) {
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
            LOG_WARNING(Shader, "Storage buffer failed to track, using global memory fallbacks");
            return;
        }
        LOG_DEBUG(Shader, "Storage buffer tracked without bias, index {} offset {}",
                    storage_buffer->index, storage_buffer->offset);
        // The pointer summed nearest to the address is its base. Pointers tied for nearest (The
        // Duskbloods' c1[0] + c3[0x18]) are a base and an offset that only their values tell
        // apart: loads read the buffer whose base is the closest one at or below the address, as
        // Lichii routes them.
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

/// An indirect storage buffer's base pointer as a value the access can use. The base can be
/// loaded in a branch the access is not dominated by, when the address reaches it through a phi
/// (an address chosen in one `if` and read in another on the same condition): used as it is, the
/// SPIR-V breaks dominance and the driver's result is undefined. It is then carried to the access
/// by phis, undefined on the paths that don't pass its definition.
class DominatingBase {
public:
    explicit DominatingBase(IR::Program& program_) : program{program_} {}

    IR::Value At(const IR::Value& base, IR::Block& access_block) {
        if (base.IsImmediate()) {
            return base;
        }
        IR::Inst* const base_inst{base.InstRecursive()};
        IR::Block* const base_block{BlockOf(base_inst)};
        if (!base_block || base_block == &access_block) {
            return base;
        }
        def_block = base_block;
        def_value = IR::Value{base_inst};
        values.clear();
        dominated.clear();
        return Read(&access_block);
    }

private:
    IR::Block* BlockOf(const IR::Inst* inst) {
        if (inst_blocks.empty()) {
            for (IR::Block* const block : program.blocks) {
                for (const IR::Inst& block_inst : block->Instructions()) {
                    inst_blocks.emplace(&block_inst, block);
                }
            }
        }
        const auto it{inst_blocks.find(inst)};
        return it != inst_blocks.end() ? it->second : nullptr;
    }

    /// Whether every path from the entry to `block` passes the base's block
    bool Dominated(IR::Block* block) {
        if (const auto it{dominated.find(block)}; it != dominated.end()) {
            return it->second;
        }
        bool result{true};
        std::unordered_set<IR::Block*> visited{block};
        std::vector<IR::Block*> pending{block};
        while (result && !pending.empty()) {
            IR::Block* const current{pending.back()};
            pending.pop_back();
            if (current == def_block) {
                continue;
            }
            const std::span preds{current->ImmPredecessors()};
            if (preds.empty()) {
                result = false;
                break;
            }
            for (IR::Block* const pred : preds) {
                if (visited.insert(pred).second) {
                    pending.push_back(pred);
                }
            }
        }
        dominated.emplace(block, result);
        return result;
    }

    IR::Value Undef() {
        if (!undef) {
            IR::Block* const entry{program.blocks.front()};
            undef = IR::Value{&*entry->PrependNewInst(entry->begin(), IR::Opcode::UndefU32)};
        }
        return *undef;
    }

    /// The base at the end of `block` (at its start for the access block, which is not the
    /// base's): the base where its block dominates, else a phi of the predecessors' values
    IR::Value Read(IR::Block* block) {
        if (const auto it{values.find(block)}; it != values.end()) {
            return it->second;
        }
        if (Dominated(block)) {
            return def_value;
        }
        const std::span preds{block->ImmPredecessors()};
        if (preds.empty()) {
            return Undef();
        }
        if (preds.size() == 1) {
            const IR::Value value{Read(preds.front())};
            values.emplace(block, value);
            return value;
        }
        IR::Inst* const phi{&*block->PrependNewInst(block->begin(), IR::Opcode::Phi)};
        phi->SetFlags(IR::Type::U32);
        values.emplace(block, IR::Value{phi});
        for (IR::Block* const pred : preds) {
            phi->AddPhiOperand(pred, Read(pred));
        }
        return IR::Value{phi};
    }

    IR::Program& program;
    std::unordered_map<const IR::Inst*, IR::Block*> inst_blocks;
    std::unordered_map<IR::Block*, IR::Value> values;
    std::unordered_map<IR::Block*, bool> dominated;
    std::optional<IR::Value> undef;
    IR::Block* def_block{};
    IR::Value def_value{};
};
} // Anonymous namespace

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

void GlobalMemoryToStorageBufferPass(IR::Program& program, const HostTranslateInfo& host_info) {
    StorageInfo info;
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsGlobalMemory(inst)) {
                continue;
            }
            CollectStorageBuffers(*block, inst, info);
        }
    }
    for (const StorageBufferAddr& storage_buffer : info.set) {
        program.info.storage_buffers_descriptors.push_back({
            .cbuf_index = storage_buffer.index,
            .cbuf_offset = storage_buffer.offset,
            .count = 1,
            .is_written = info.writes.contains(storage_buffer),
            .indirect_offset = storage_buffer.indirect,
            .indirect_offset2 = storage_buffer.indirect2,
        });
    }
    DominatingBase dominating_base{program};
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
                                          ? dominating_base.At(storage_inst.indirect_base, *block)
                                          : storage_inst.indirect_base};
        const IR::U32 offset{StorageOffset(*block, *inst, storage_buffer,
                                           u32(host_info.min_ssbo_alignment), indirect_base)};
        Replace(*block, *inst, index, offset);
    }
}

void JoinStorageInfo(Info& base, Info& source) {
    auto& descriptors = base.storage_buffers_descriptors;
    for (auto& desc : source.storage_buffers_descriptors) {
        auto it{std::ranges::find_if(descriptors, [&desc](const auto& existing) {
            return desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.indirect_offset == existing.indirect_offset &&
                   desc.indirect_offset2 == existing.indirect_offset2;
        })};
        if (it != descriptors.end()) {
            it->is_written |= desc.is_written;
            continue;
        }
        descriptors.push_back(desc);
    }
}

} // namespace Shader::Optimization
