// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <boost/container/static_vector.hpp>
#include "common/assert.h"
#include "common/scope_exit.h"
#include "common/logging.h"
#include "common/nx2_switch.h"
#include "shader_recompiler/exception.h"
#include "core/core.h"
#include "video_core/front_qmd.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2.h"
#include "video_core/nx2_mode_diag.h"
#include "video_core/nx2_pass_dump.h"
#include "video_core/nx2_sync_diag.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/nx2_upscale_pick.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/native_query_trace.h"
#ifdef ARCHITECTURE_x86_64
#include "video_core/macro_turing_jit.h"
#endif
#include "video_core/rasterizer_interface.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/format_lookup_table.h"
#include "video_core/nx2_async_readback.h"
#include "video_core/nx2_bug_probe.h"
#include "video_core/nx2_resident_grid.h"
#include "video_core/textures/decoders.h"

namespace Tegra::Engines {

KeplerCompute::KeplerCompute(MemoryManager& memory_manager_)
    : memory_manager{memory_manager_}
    , upload_state{memory_manager, regs.upload}
{
    stage_is_compute = true;
    stage_engine_name = "compute";
    // EDEN_NX2_QMD_TRACE: log the QMD scheduler's loads, dependency counts and launches.
    if (std::getenv("EDEN_NX2_QMD_TRACE")) {
        native_qmd.trace = [this](std::string_view event, u64 address, s32 value) {
            LOG_INFO(HW_GPU, "QMD trace {} {:#x} {} (engine {} as {})", event, address, value,
                     fmt::ptr(this), memory_manager.GetID());
        };
    }
    execution_mask.reset();
    execution_mask[KEPLER_COMPUTE_REG_INDEX(exec_upload)] = true;
    execution_mask[KEPLER_COMPUTE_REG_INDEX(data_upload)] = true;
    execution_mask[KEPLER_COMPUTE_REG_INDEX(launch)] = true;
    // Everything ProcessNativeMethod acts on besides storing the value; the QMD and 0x5a
    // trace range too while native draw diagnostics trace it.
    native_plain_methods.set();
    for (const u32 method : {0x45U, 0x46U, 0x47U, 0x48U, 0xaeU, 0xafU, 0xb0U, 0x107U, 0x6c3U,
                             static_cast<u32>(KEPLER_COMPUTE_REG_INDEX(exec_upload)),
                             static_cast<u32>(KEPLER_COMPUTE_REG_INDEX(data_upload))}) {
        native_plain_methods[method] = false;
    }
    if (std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr) {
        native_plain_methods[0x5a] = false;
        for (u32 method = 0xc6; method <= 0x108; ++method) {
            native_plain_methods[method] = false;
        }
    }
}

KeplerCompute::~KeplerCompute() = default;

void KeplerCompute::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
    upload_state.BindRasterizer(rasterizer);
}

void KeplerCompute::ConsumeSinkImpl(Core::System& system) {
    for (auto [method, value] : method_sink) {
        if (method < Regs::NUM_REGS) {
            regs.reg_array[method] = value;
        }
    }
    method_sink.clear();
}

// SET_REPORT_SEMAPHORE_A-D (0x6c0-0x6c3): address high/low, payload, then operation in bits 1:0
// (release / acquire / report only / trap), reduction enable bit 3 with the op in bits 11:9, and
// a one-word (no timestamp) structure in bit 28. NVN2 releases queue syncs from compute this way.
void KeplerCompute::ProcessNativeReportSemaphore(u32 argument) {
    const GPUVAddr address = (GPUVAddr{native_registers[0x6c0] & 0x1ffffff} << 32) |
                             native_registers[0x6c1];
    const u32 payload = native_registers[0x6c2];
    const u32 operation = argument & 3;
    const bool one_word = (argument >> 28) & 1;
    static u32 logged{};
    if (logged++ < 32) {
        LOG_INFO(HW_GPU, "Native compute report semaphore {:#x} = {:#x}, control {:#x}", address,
                 payload, argument);
    }
    if (operation != 0 && operation != 2) {
        LOG_WARNING(HW_GPU, "Native compute report semaphore operation {} not supported", operation);
        return;
    }
    if ((argument >> 3) & 1) {
        const u32 reduction = (argument >> 9) & 7;
        rasterizer->SignalFenceWrite(address, [this, address, payload, reduction] {
            const u32 old_value = memory_manager.Read<u32>(address);
            const u32 value = reduction == 0   ? old_value + payload
                              : reduction == 1 ? (std::min)(old_value, payload)
                              : reduction == 2 ? (std::max)(old_value, payload)
                              : reduction == 3 ? (old_value >= payload ? 0 : old_value + 1)
                              : reduction == 4 ? (old_value == 0 || old_value > payload ? payload : old_value - 1)
                              : reduction == 5 ? (old_value & payload)
                              : reduction == 6 ? (old_value | payload)
                                               : (old_value ^ payload);
            memory_manager.Write<u32>(address, value);
            VideoCommon::Nx2AcquireWho::Note(address,
                                             VideoCommon::Nx2AcquireWho::Kind::ComputeReport);
        });
        return;
    }
    VideoCommon::Nx2ModeDiag::SourceScope diag_source{
        VideoCommon::Nx2ModeDiag::Source::ComputeReport};
    VideoCommon::Nx2AcquireWho::Note(address, VideoCommon::Nx2AcquireWho::Kind::ComputeReport);
    rasterizer->Query(address, VideoCommon::QueryType::Payload,
                      one_word ? VideoCommon::QueryPropertiesFlags::IsAFence
                               : VideoCommon::QueryPropertiesFlags::HasTimeout,
                      payload, 0);
}

bool KeplerCompute::ProcessNativeMethod(Core::System& system, u32 method, u32 argument, bool is_last_call) {
    if (native_context && !front_macros) {
        if (method == 0x45 || method == 0x47) native_compute_uploaded = true;
        native_macro = native_compute_uploaded ? &native_context->compute_engine : &native_context->engine;
        native_macro_positions = native_compute_uploaded ? std::span<u32>{native_context->compute_positions} : std::span<u32>{native_context->positions};
    }
    if (method >= native_registers.size()) {
        LOG_ERROR(HW_GPU, "Native compute method out of range: {:#x}", method);
        return true;
    }
    if (method >= 0xe00) {
        if (!native_executing_macro) {
            if (method & 1) { LOG_ERROR(HW_GPU, "Native compute macro starts on argument method"); return true; }
            native_executing_macro = method;
        }
        native_parameters.push_back(argument);
        if (!is_last_call) return true;
        const u32 entry = ((*native_executing_macro - 0xe00) / 2) % native_macro_positions.size();
        native_executing_macro_logged = native_executing_macro;
        native_executing_macro.reset();
        static const u32 watch = [] {
            const char* value = std::getenv("EDEN_NX2_SEM_WATCH");
            return value ? static_cast<u32>(std::strtoull(value, nullptr, 16)) : 0U;
        }();
        const bool watched = watch != 0 && std::ranges::any_of(native_parameters,
            [](u32 parameter) { return (parameter & ~0xfU) == watch; });
        if (watched) {
            LOG_INFO(HW_GPU, "Semaphore watch: compute macro start={:#x} parameters={:08x}",
                     native_macro_positions[entry], fmt::join(native_parameters, ","));
        }
        // EDEN_NX2_MME_DUMP: write the compute macro code once per engine, and log each macro
        // call with its entry and parameters (diagnostics).
        if (static const bool mme_dump = std::getenv("EDEN_NX2_MME_DUMP") != nullptr; mme_dump) {
            if (!native_mme_dumped && native_macro_positions[entry] == 0xda) {
                native_mme_dumped = true;
                std::ofstream dump(fmt::format("native-compute-mme-{}.bin", fmt::ptr(this)),
                                   std::ios::binary);
                dump.write(reinterpret_cast<const char*>(native_macro->native_code.data()),
                           sizeof(native_macro->native_code));
            }
            LOG_INFO(HW_GPU, "MME call engine {} method {:#x} start={:#x} parameters={:08x}",
                     fmt::ptr(this), *native_executing_macro_logged, native_macro_positions[entry],
                     fmt::join(native_parameters, ","));
        }
        if (native_data_ram) native_macro->native_interpreter.active_dram = native_data_ram;
        const u32 dram0_before = (*native_macro->native_interpreter.active_dram)[0x27];
        const u32 start = native_macro_positions[entry];
        const auto emit = [&](u32 address, u32 value) {
            static u32 diagnostic_writes{};
            static const bool log_emits = std::getenv("EDEN_NX2_SEM_WATCH_EMITS") != nullptr;
            if (watched && log_emits) LOG_INFO(HW_GPU, "Semaphore watch: compute macro emit {:#x} = {:#x}", address, value);
            if (diagnostic_writes++ < 4096) LOG_DEBUG(HW_GPU, "Native compute MME emit method={:#x}, value={:#x}", address, value);
            if (address >= 0xe00) return false;
            VideoCommon::Nx2Profile::Scope method_scope{VideoCommon::Nx2Profile::Zone::Method};
            CallMethod(system, address, value, true);
            return true;
        };
#ifdef ARCHITECTURE_x86_64
        // Compiled macro code, as for 3D macros (macro_turing_jit.h); EDEN_NX2_MME_JIT=0 off.
        static const bool use_jit = [] {
            const char* value = std::getenv("EDEN_NX2_MME_JIT");
            return value == nullptr || value[0] != '0';
        }();
        if (use_jit && !watched) {
            if (!native_macro->native_jit) {
                native_macro->native_jit = std::make_shared<TuringMacroJit>();
            }
            native_macro->native_jit->Prepare(native_macro->native_code,
                                              native_macro->native_code_generation);
            const auto result = native_macro->native_jit->Execute(
                start, native_parameters,
                std::span<u32>{*native_macro->native_interpreter.active_dram},
                [&](u32 address) { return address < native_registers.size() ? native_registers[address] : 0U; },
                emit);
            if (!result.success) {
                native_macro->native_execution_failed = true;
                LOG_ERROR(HW_GPU, "Native MME (JIT) failed: compute start={:#x}, consumed={}/{}, error={}",
                          start, result.consumed, native_parameters.size(), result.error);
            }
            native_parameters.clear();
            return true;
        }
#endif
        // Repeated calls replay their writes, as for 3D macros (macro_memo.h).
        static const bool use_memo = [] {
            const char* value = std::getenv("EDEN_NX2_MME_MEMO");
            return value == nullptr || value[0] != '0';
        }();
        auto& memo = native_macro->native_memo;
        if (use_memo && !watched) {
            memo.Synchronize(native_macro->native_code_generation);
            if (std::remove_reference_t<decltype(memo)>::Effects effects;
                memo.Find(start, native_parameters, *native_macro->native_interpreter.active_dram,
                          effects)) {
                auto& data_ram = *native_macro->native_interpreter.active_dram;
                for (size_t i = 0; i < effects.data_ram_writes.size(); i += 2) {
                    data_ram[effects.data_ram_writes[i]] = effects.data_ram_writes[i + 1];
                }
                for (size_t i = 0; i < effects.writes.size(); i += 2) {
                    emit(effects.writes[i], effects.writes[i + 1]);
                }
                native_parameters.clear();
                return true;
            }
            native_macro->native_writes.clear();
        }
        // The interpreter consumes native_parameters as its FIFO: keep the call's own parameters.
        native_memo_parameters.assign(native_parameters.begin(), native_parameters.end());
        const u64 code_generation = native_macro->native_code_generation;
        const auto result = native_macro->native_interpreter.Execute(native_macro->native_code,
            start, native_parameters,
            [&](u32 address) { return address < native_registers.size() ? native_registers[address] : 0U; },
            [&](u32 address, u32 value) {
                if (use_memo) {
                    native_macro->native_writes.emplace_back(address, value);
                }
                return emit(address, value);
            });
        const auto& interpreter = native_macro->native_interpreter;
        if (use_memo && !watched && result.success && !interpreter.read_registers &&
            !interpreter.reread_data_ram && code_generation == native_macro->native_code_generation) {
            memo.Store(start, native_memo_parameters, interpreter.data_ram_reads,
                       interpreter.data_ram_writes, native_macro->native_writes);
        }
        if (static const bool mme_dump = std::getenv("EDEN_NX2_MME_DUMP") != nullptr;
            mme_dump && (*native_macro->native_interpreter.active_dram)[0x27] != dram0_before) {
            LOG_INFO(HW_GPU, "MME data RAM[0x27] {:#x} -> {:#x} by engine {} macro start={:#x}",
                     dram0_before, (*native_macro->native_interpreter.active_dram)[0x27], fmt::ptr(this),
                     native_macro_positions[entry]);
        }
        if (!result.success) {
            native_macro->native_execution_failed = true;
            if (static const bool diagnostics = std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr;
                diagnostics) {
                std::ofstream dump("native-compute-mme.bin", std::ios::binary);
                dump.write(reinterpret_cast<const char*>(native_macro->native_code.data()), sizeof(native_macro->native_code));
            }
            LOG_ERROR(HW_GPU, "Native MME failed: compute start={:#x}, pc={:#x}, consumed={}/{}, error={}, parameters={:08x}",
                native_macro_positions[entry], result.pc, result.consumed, native_parameters.size(), result.error,
                fmt::join(native_parameters, ","));
        }
        native_parameters.clear();
        return true;
    }
    native_registers[method] = argument;
    if (method == 0x6c3) { // SET_REPORT_SEMAPHORE_D: the compute class's semaphore release
        ProcessNativeReportSemaphore(argument);
        return true;
    }
    if (method == 0x5a || (method >= 0xc6 && method <= 0x108)) {
        VideoCommon::TraceNativeQuery(12, memory_manager.GetID(), method, 0, 0, argument, 0);
    }
    if (method == 0x107) {
        const GPUVAddr address = ((GPUVAddr{native_registers[0xc6]} << 32) |
            native_registers[0xc7]) << 8;
        const GPUVAddr program = (GPUVAddr{native_registers[0xc8 + 49] & 0x1ffff} << 32) |
            native_registers[0xc8 + 48];
        const u32 control = native_registers[0xa7];
        LOG_DEBUG(HW_GPU, "Native inline QMD: address={:#x}, program={:#x}, control={:#x}, grid={}/{}/{}",
            address, program, control, native_registers[0xc8 + 12],
            native_registers[0xc8 + 13] & 0xffff, native_registers[0xc8 + 14] & 0xffff);
        if (static const bool diagnostics = std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr;
            diagnostics) {
            std::ofstream dump("native-inline-qmd.bin", std::ios::binary);
            dump.write(reinterpret_cast<const char*>(native_registers.data() + 0xc8), 256);
            std::ofstream registers("native-inline-compute-registers.bin", std::ios::binary);
            registers.write(reinterpret_cast<const char*>(native_registers.data()), sizeof(native_registers));
            if (memory_manager.IsFullyMappedRange(program, 0x10000)) {
                std::vector<u8> code(0x10000);
                memory_manager.ReadBlockUnsafe(program, code.data(), code.size());
                std::ofstream shader("native-inline-compute-shader.bin", std::ios::binary);
                shader.write(reinterpret_cast<const char*>(code.data()), code.size());
            }
        }
        if (!memory_manager.IsFullyMappedRange(address, 256)) {
            if (tracking_grid && VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
                ++VideoCommon::Nx2Profile::t_data.grid_invalid;
            }
            native_macro->native_execution_failed = true;
            LOG_ERROR(HW_GPU, "Unmapped native inline QMD destination");
            return true;
        }
        const bool launch = (control & (1U << 24)) || !(native_registers[0xcc] & (1U << 12));
        const auto bytes = std::span<const u8>{
            reinterpret_cast<const u8*>(native_registers.data() + 0xc8), 256};
        if (back_grid_mask == 7 && launch && tracking_grid && dispatch_ticket &&
            (native_registers[0xc8 + 18] & 0xff) == 0x30 && !(native_registers[0xcc] & 0x100)) {
            const auto* expected = back_grid->verify ? back_grid->Get().words.data() : nullptr;
            deferred_dispatch = rasterizer->WriteGrid(address + 48, dispatch_ticket, expected);
        }
        if (deferred_dispatch) {
            rasterizer->AccelerateInlineToMemory(address, 48, bytes.first(48));
            rasterizer->AccelerateInlineToMemory(address + 60, 196, bytes.subspan(60));
        } else {
            // A later partial QMD can inherit individual words from a previous launch.
            if (back_grid_mask) {
                const auto& words = back_grid->Get().words;
                for (u32 i = 0; i < 3; ++i) {
                    if (back_grid_mask & (1U << i)) {
                        native_registers[0xd4 + i] = regs.reg_array[0xd4 + i] = words[i];
                    }
                }
                back_grid_mask = 0;
                back_grid.reset();
            }
            rasterizer->AccelerateInlineToMemory(address, 256, bytes);
        }
        if (launch) {
            const u32 previous = native_registers[0xad];
            native_registers[0xad] = static_cast<u32>(address >> 8);
            ProcessNativeMethod(system, 0xb0, 3, true);
            native_registers[0xad] = previous;
        } else if (tracking_grid && VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
            ++VideoCommon::Nx2Profile::t_data.grid_stored;
        }
        return true;
    }
    if (front_macros && method >= 0x45 && method <= 0x48) {
        return true; // Loaded and bound by the split GPU thread's front (FrontApply).
    }
    switch (method) {
    case 0x45: native_macro->ClearCode(argument); return true;
    case 0x46: native_macro->AddCode(0, argument); return true;
    case 0x47: native_bind_pointer = argument; return true;
    case 0x48:
        if (native_bind_pointer < native_macro_positions.size()) native_macro_positions[native_bind_pointer++] = argument;
        else LOG_ERROR(HW_GPU, "Native compute macro bind out of bounds");
        return true;
    case 0xae: case 0xaf: case 0xb0: {
        const GPUVAddr qmd_address = GPUVAddr{native_registers[0xad]} << 8;
        if (VideoCommon::TraceNativeQueryEnabled()) {
            VideoCommon::TraceNativeQuery(9, memory_manager.GetID(), qmd_address,
                memory_manager.GpuToCpuAddress(qmd_address).value_or(0), method, argument, 0);
        }
        if (method == 0xae || (method == 0xaf && !(argument & 2)) ||
            (method == 0xb0 && ((argument & 15) == 0 || (argument & 15) == 1))) return true;
        static const bool qmd_diagnostics = std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS") != nullptr;
        if ((argument & 15) == 12 && qmd_diagnostics) {
            static u32 captured{};
            if (captured++ == 0 && memory_manager.IsFullyMappedRange(qmd_address, 256)) {
                std::array<u32, 64> descriptor{};
                memory_manager.ReadBlockUnsafe(qmd_address, descriptor.data(), sizeof(descriptor));
                std::ofstream dump("native-increment-qmd.bin", std::ios::binary);
                dump.write(reinterpret_cast<const char*>(descriptor.data()), sizeof(descriptor));
                LOG_WARNING(HW_GPU, "Native increment dependency descriptor: address={:#x}, words={:08x}",
                    qmd_address, fmt::join(descriptor, ","));
            }
        }
        using Root = NativeQmdScheduler::RootResult;
        auto root = Root::Invalid;
        bool inline_root = DeferredGridDispatch();
        const auto error = native_qmd.Signal(qmd_address, argument,
            [&](u64 address, NativeQmdScheduler::Descriptor& descriptor) {
                if (!memory_manager.IsFullyMappedRange(address, sizeof(descriptor))) return false;
                if (inline_root) {
                    inline_root = false;
                    std::copy_n(native_registers.begin() + 0xc8, descriptor.size(), descriptor.begin());
                } else {
                    // A dependency or a later PCAS can reload a previously deferred descriptor.
                    constexpr auto cache = VideoCommon::CacheType::BufferCache;
                    if (VideoCommon::Nx2AsyncReadback::DeferredGrid() &&
                        memory_manager.IsMemoryDirty(address + 48, 12, cache)) {
                        memory_manager.FlushRegion(address + 48, 12, cache);
                    }
                    memory_manager.ReadBlockUnsafe(address, descriptor.data(), sizeof(descriptor));
                    // A grid the GPU wrote into the descriptor (indirect) is still only in host GPU
                    // memory: guest memory holds stale words. Bring the GPU's copy back and reread.
                    if (u64{descriptor[12]} * (descriptor[13] & 0xffff) * (descriptor[14] & 0xffff) >
                        (u64{1} << 26)) {
                        if (const auto device = memory_manager.GpuToCpuAddress(address)) {
                            rasterizer->FlushRegion(*device, sizeof(descriptor),
                                                    VideoCommon::CacheType::All);
                            memory_manager.ReadBlockUnsafe(address, descriptor.data(),
                                                           sizeof(descriptor));
                        }
                    }
                }
                if (static u32 logged{}; (descriptor[53] & (1U << 23)) && logged < 8) {
                    ++logged;
                    LOG_INFO(HW_GPU, "Native QMD {:#x} releases: {:08x} | {:08x} | {:08x}", address,
                             fmt::join(std::span{descriptor}.subspan(24, 4), ","),
                             fmt::join(std::span{descriptor}.subspan(28, 4), ","),
                             fmt::join(std::span{descriptor}.subspan(52, 4), ","));
                }
                if (VideoCommon::TraceNativeQueryEnabled()) {
                    for (u32 slot = 0; slot < 2; ++slot) {
                        const u32 flags = descriptor[25 + slot * 4];
                        if (!(flags & (1U << 23))) continue;
                        const GPUVAddr destination = (GPUVAddr{flags & 0xff} << 32) | descriptor[24 + slot * 4];
                        VideoCommon::TraceNativeQuery(7 + slot, memory_manager.GetID(), destination,
                            memory_manager.GpuToCpuAddress(destination).value_or(0),
                            descriptor[4], descriptor[26 + slot * 4], flags);
                    }
                }
                return true;
            },
            [&](u64 address, u32 payload, u32 flags) {
                const bool four_words = (flags >> 30) == 0;
                if (!memory_manager.IsFullyMappedRange(address, four_words ? 16 : sizeof(payload))) return false;
                if (VideoCommon::Nx2ModeDiag::Enabled()) [[unlikely]] {
                    VideoCommon::Nx2ModeDiag::QmdRelease(flags, address);
                }
                const s64 sync_diag_ns =
                    VideoCommon::Nx2SyncDiag::On() ? VideoCommon::Nx2SyncDiag::NowNs() : 0;
                if (sync_diag_ns != 0 && (flags & ((1U << 26) | (1U << 19))) != 0) {
                    VideoCommon::Nx2SyncDiag::NoteQmdRelease();
                }
                if (flags & (1U << 26)) {
                    rasterizer->SignalFenceWrite(address, [this, address, payload, sync_diag_ns] {
                        if (sync_diag_ns != 0) {
                            VideoCommon::Nx2SyncDiag::NoteQmdLanded(sync_diag_ns);
                        }
                        const u32 value = memory_manager.Read<u32>(address) + payload;
                        memory_manager.Write<u32>(address, value);
                        VideoCommon::Nx2AcquireWho::Note(address,
                                                         VideoCommon::Nx2AcquireWho::Kind::QmdAdd);
                        const auto device = memory_manager.GpuToCpuAddress(address);
                        if (device) {
                            Tegra::Nx2SemaphoreWaiters::Get().OnWrite(*device, value,
                                                                Tegra::Nx2LatchSource::QmdAdd);
                        }
                        static const u64 watch = [] {
                            const char* text = std::getenv("EDEN_NX2_SEM_WATCH");
                            return text ? u64{std::strtoull(text, nullptr, 16)} : u64{};
                        }();
                        if (watch != 0 && (address & ~u64{0xf}) == watch) {
                            LOG_INFO(HW_GPU, "Semaphore watch: QMD release add {:#x} -> {:#x}", address, value);
                        }
                        if (VideoCommon::TraceNativeQueryEnabled()) {
                            VideoCommon::TraceNativeQuery(1, memory_manager.GetID(), address,
                                device.value_or(0), 0, value, 1U << 26);
                        }
                    });
                } else if (flags & (1U << 19)) {
                    // NVN2 tracks QMD completion with a max release (bit 19) into a word other
                    // releases also advance: a plain write would move it backwards and leave
                    // GEQ acquires waiting forever.
                    rasterizer->SignalFenceWrite(address, [this, address, payload, sync_diag_ns] {
                        if (sync_diag_ns != 0) {
                            VideoCommon::Nx2SyncDiag::NoteQmdLanded(sync_diag_ns);
                        }
                        const u32 value = (std::max)(memory_manager.Read<u32>(address), payload);
                        memory_manager.Write<u32>(address, value);
                        VideoCommon::Nx2AcquireWho::Note(address,
                                                         VideoCommon::Nx2AcquireWho::Kind::QmdMax);
                        if (const auto device = memory_manager.GpuToCpuAddress(address)) {
                            Tegra::Nx2SemaphoreWaiters::Get().OnWrite(*device, value,
                                                                Tegra::Nx2LatchSource::QmdMax);
                        }
                    });
                } else if (four_words) {
                    VideoCommon::Nx2AcquireWho::Note(address,
                                                     VideoCommon::Nx2AcquireWho::Kind::QmdQuery);
                    rasterizer->Query(address, VideoCommon::QueryType::Payload,
                        VideoCommon::QueryPropertiesFlags::IsAFence | VideoCommon::QueryPropertiesFlags::HasTimeout,
                        payload, 0);
                } else {
                    static const u64 watch = [] {
                        const char* text = std::getenv("EDEN_NX2_SEM_WATCH");
                        return text ? u64{std::strtoull(text, nullptr, 16)} : u64{};
                    }();
                    if (watch != 0 && (address & ~u64{0xf}) == (watch & ~u64{0xf})) {
                        LOG_INFO(HW_GPU, "Semaphore watch: QMD release {:#x} = {:#x} flags {:#x}", address, payload, flags);
                    }
                    VideoCommon::Nx2AcquireWho::Note(address,
                                                     VideoCommon::Nx2AcquireWho::Kind::QmdQuery);
                    rasterizer->Query(address, VideoCommon::QueryType::Payload,
                        VideoCommon::QueryPropertiesFlags::IsAFence, payload, 0);
                }
                return true;
            }, [&](const auto& descriptor) {
                // Only the root may consume the inline grid. Its dependent QMDs
                // have their own launch parameters even when the sizes coincide.
                const u64 ticket = dispatch_ticket;
                if (root != Root::Dispatch) {
                    dispatch_ticket = 0;
                }
                SCOPE_EXIT { dispatch_ticket = ticket; };
                if (dispatch_ticket && VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
                    auto& stats = VideoCommon::Nx2Profile::t_data;
                    const auto classified = [&] {
                        return stats.grid_indirect + stats.grid_expired + stats.grid_rejected;
                    };
                    const auto before = classified();
                    const bool ok = DispatchNativeCompute(descriptor);
                    stats.grid_skipped += classified() == before;
                    return ok;
                }
                return DispatchNativeCompute(descriptor);
            }, tracking_grid ? &root : nullptr, DeferredGridDispatch());
        if (tracking_grid && VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
            auto& stats = VideoCommon::Nx2Profile::t_data;
            stats.grid_empty += root == Root::Empty;
            stats.grid_deferred += root == Root::Deferred;
            stats.grid_invalid += root == Root::Invalid;
            stats.grid_dispatched += root == Root::Finished;
            stats.grid_no_ticket += root == Root::Finished && !dispatch_ticket;
        }
        if (error.empty()) {
            LOG_DEBUG(HW_GPU, "Native QMD control action={:#x}, QMD={:#x}", argument, qmd_address);
            return true;
        }
        native_macro->native_execution_failed = true;
        std::array<u32, 128> qmd{};
        if (memory_manager.IsFullyMappedRange(qmd_address, sizeof(qmd))) {
            memory_manager.ReadBlockUnsafe(qmd_address, qmd.data(), sizeof(qmd));
        }
        // Log a failing program's first few dispatches only (QMD words 48-49 hold its code
        // address); it fails the same way every frame.
        static std::unordered_map<u64, u32> failures;
        const u64 program = (u64{qmd[49]} << 32) | qmd[48];
        if (failures[program ^ std::hash<std::string>{}(std::string{error})]++ >= 2) {
            return true;
        }
        LOG_ERROR(HW_GPU, "Native QMD failed: {}", error);
        if (qmd_diagnostics && memory_manager.IsFullyMappedRange(qmd_address, sizeof(qmd))) {
            std::ofstream dump("native-qmd.bin", std::ios::binary);
            dump.write(reinterpret_cast<const char*>(qmd.data()), sizeof(qmd));
            std::ofstream macros("native-dispatch-mme.bin", std::ios::binary);
            macros.write(reinterpret_cast<const char*>(native_macro->native_code.data()), sizeof(native_macro->native_code));
            std::ofstream registers("native-dispatch-registers.bin", std::ios::binary);
            registers.write(reinterpret_cast<const char*>(native_registers.data()), sizeof(native_registers));
        }
        LOG_ERROR(HW_GPU, "Native compute dispatch unsupported: method={:#x}, value={:#x}, QMD={:#x}, words={:08x}", method, argument,
                  qmd_address, fmt::join(qmd, ","));
        return true;
    }
    default:
        // The inline upload register block is shared with the older class.
        if (method < Regs::NUM_REGS) regs.reg_array[method] = argument;
        return method != KEPLER_COMPUTE_REG_INDEX(exec_upload) && method != KEPLER_COMPUTE_REG_INDEX(data_upload);
    }
}

void KeplerCompute::CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    if (native_mode) {
        OverwriteGridWord(method);
        // Most of the compute class's register writes (QMD fields replayed by its macros for
        // each of thousands of dispatches a second) only store the value: ~4% of title 1's GPU
        // thread went through ProcessNativeMethod's checks for them.
        if (method < native_plain_methods.size() && native_plain_methods[method]) {
            native_registers[method] = method_argument;
            if (method < Regs::NUM_REGS) {
                regs.reg_array[method] = method_argument;
            }
            return;
        }
        if (ProcessNativeMethod(system, method, method_argument, is_last_call)) return;
    }
    if (method >= Regs::NUM_REGS) {
        LOG_ERROR(HW_GPU, "Compute register out of range: {:#x}", method);
        return;
    }

    regs.reg_array[method] = method_argument;

    switch (method) {
    case KEPLER_COMPUTE_REG_INDEX(exec_upload): {
        UploadInfo info{.upload_address = upload_address,
                        .exec_address = upload_state.ExecTargetAddress(),
                        .copy_size = upload_state.GetUploadSize(),
                        .was_dirty = upload_dirty};
        // Only the register launch below reads and clears this list. Native (QMD) launches never
        // did, so it grew by one entry per upload for the whole session. A launch only looks at
        // uploads since the previous one: keep the newest.
        if (uploads.size() >= MaxPendingUploads) {
            uploads.erase(uploads.begin(), uploads.begin() + MaxPendingUploads / 2);
        }
        uploads.push_back(info);
        upload_state.ProcessExec(regs.exec_upload.linear != 0);
        break;
    }
    case KEPLER_COMPUTE_REG_INDEX(data_upload): {
        upload_address = current_dma_segment;
        upload_dirty = current_dirty;
        current_dirty = false;
        upload_state.ProcessData(method_argument, is_last_call);
        break;
    }
    case KEPLER_COMPUTE_REG_INDEX(launch): {
        const GPUVAddr launch_desc_loc = regs.launch_desc_loc.Address();

        for (auto& data : uploads) {
            const GPUVAddr offset = data.exec_address - launch_desc_loc;
            if (offset / sizeof(u32) == LAUNCH_REG_INDEX(grid_dim_x)) {
                const bool source_dirty = memory_manager.IsMemoryDirty(data.upload_address, data.copy_size);
                if (data.was_dirty || source_dirty) {
                    indirect_compute = {data.upload_address};
                }
            }
        }
        uploads.clear();
        ProcessLaunch();
        indirect_compute = std::nullopt;
        break;
    }
    default:
        break;
    }
}

void KeplerCompute::CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) {
    if (native_mode) {
        if (method == KEPLER_COMPUTE_REG_INDEX(data_upload) && amount > 0 &&
            regs.exec_upload.linear != 0 && regs.upload.line_count == 1) {
            native_registers[method] = base_start[amount - 1];
            regs.reg_array[method] = base_start[amount - 1];
            upload_address = current_dma_segment;
            upload_dirty = current_dirty;
            current_dirty = false;
            upload_state.ProcessData(base_start, amount);
            return;
        }
        for (u32 i = 0; i < amount; ++i) CallMethod(system, method, base_start[i], methods_pending - i <= 1);
        return;
    }
    switch (method) {
    case KEPLER_COMPUTE_REG_INDEX(data_upload):
        upload_address = current_dma_segment;
        upload_dirty = current_dirty;
        current_dirty = false;
        upload_state.ProcessData(base_start, amount);
        return;
    default:
        for (u32 i = 0; i < amount; i++) {
            CallMethod(system, method, base_start[i], methods_pending - i <= 1);
        }
        break;
    }
}

void KeplerCompute::CallMethodBatch(Core::System& system, const u64* writes, u32 count) {
    constexpr u32 data_upload_method = KEPLER_COMPUTE_REG_INDEX(data_upload);
    for (u32 i = 0; i < count;) {
        const u32 method = static_cast<u32>(writes[i] & 0xffff);
        const u32 argument = static_cast<u32>(writes[i] >> 32);
        OverwriteGridWord(method);
        if (native_mode && method < native_plain_methods.size() && native_plain_methods[method]) {
            native_registers[method] = argument;
            if (method < Regs::NUM_REGS) {
                regs.reg_array[method] = argument;
            }
            ++i;
            continue;
        }
        if (native_mode && method == data_upload_method && regs.exec_upload.linear != 0 &&
            regs.upload.line_count == 1) {
            std::array<u32, 64> run{};
            u32 n = 0;
            while (i < count && n < run.size() &&
                   static_cast<u32>(writes[i] & 0xffff) == data_upload_method) {
                run[n++] = static_cast<u32>(writes[i++] >> 32);
            }
            native_registers[data_upload_method] = run[n - 1];
            regs.reg_array[data_upload_method] = run[n - 1];
            upload_address = current_dma_segment;
            upload_dirty = current_dirty;
            current_dirty = false;
            upload_state.ProcessData(run.data(), n);
            continue;
        }
        CallMethod(system, method, argument, true);
        ++i;
    }
}

bool KeplerCompute::DispatchNativeCompute(const NativeQmdScheduler::Descriptor& qmd) {
    // A native launch consumes the uploads made for it (the register launch does the same).
    uploads.clear();
    // A grid the GPU writes into the descriptor (indirect) reads stale or unrelated words here
    // until the write lands in guest memory: billions of workgroups hang the host GPU. Lichii
    // tracks those words (Nx2ListIndirect); until then, drop such a dispatch.
    if (const u64 groups = u64{qmd[12]} * (qmd[13] & 0xffff) * (qmd[14] & 0xffff);
        groups > (u64{1} << 26)) {
        static std::atomic<u32> dropped{};
        if (dropped.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_WARNING(HW_GPU, "Native dispatch with grid {}x{}x{} dropped (program {:#x})",
                        qmd[12], qmd[13] & 0xffff, qmd[14] & 0xffff,
                        (u64{qmd[49] & 0x1ffff} << 32) | qmd[48]);
        }
        return true;
    }
    launch_description = {};
    launch_description.grid_dim_x.Assign(qmd[12]);
    launch_description.grid_dim_y.Assign(qmd[13] & 0xffff);
    launch_description.grid_dim_z.Assign(qmd[14] & 0xffff);
    launch_description.shared_alloc.Assign(qmd[17] & 0x3ffff);
    launch_description.block_dim_x.Assign(qmd[18] >> 16);
    launch_description.block_dim_y.Assign(qmd[19] & 0xffff);
    launch_description.block_dim_z.Assign(qmd[19] >> 16);
    launch_description.const_buffer_enable_mask.Assign(qmd[20] & 0xff);
    launch_description.local_pos_alloc.Assign(qmd[23] & 0xffffff);
    launch_description.local_crs_alloc.Assign(qmd[50] & 0xffffff);
    regs.code_loc.address_low = qmd[48];
    regs.code_loc.address_high = qmd[49] & 0x1ffff;
    if (g_nx2_trace_draws_after_upscale > 0) {
        LOG_INFO(HW_GPU, "after upscale: dispatch {:#x} grid {}x{}x{}", regs.code_loc.Address(), qmd[12],
                 qmd[13] & 0xffff, qmd[14] & 0xffff);
        if (VideoCommon::Nx2PassDump::Enabled()) {
            VideoCommon::Nx2PassDump::Flush(*rasterizer, memory_manager);
            VideoCommon::Nx2PassDump::SetLabel(
                fmt::format("dispatch{:x}", regs.code_loc.Address()));
        }
    }
    for (u32 slot = 0; slot < NumConstBuffers; ++slot) {
        const u32 high = qmd[33 + slot * 2];
        if (high & 0x1ff00) {
            LOG_ERROR(HW_GPU, "Native compute constant address exceeds supported GPU width");
            return false;
        }
        auto& buffer = launch_description.const_buffer_config[slot];
        buffer.address_low = qmd[32 + slot * 2];
        buffer.address_high.Assign(high & 0xff);
        buffer.size.Assign(((high >> 19) & 0x1fff) << 4);
    }
    if (!launch_description.block_dim_x || !launch_description.block_dim_y || !launch_description.block_dim_z)
        return false;
    try {
        rasterizer->DispatchCompute();
    } catch (const Shader::Exception& error) {
        static std::unordered_set<std::string> logged;
        if (logged.insert(error.what()).second) {
            LOG_ERROR(HW_GPU, "Native compute shader rejected: {}", error.what());
        }
        if (VideoCommon::Nx2ModeDiag::Enabled()) [[unlikely]] {
            VideoCommon::Nx2ModeDiag::RejectedCompute(regs.code_loc.Address());
        }
        if (std::string_view{error.what()}.find("matrix multiply") != std::string_view::npos) {
            if (DeferredGridDispatch()) {
                auto concrete = qmd;
                const auto& words = back_grid->Get().words;
                std::copy(words.begin(), words.end(), concrete.begin() + 12);
                DescribeNativeResources(concrete);
                return UpscaleInsteadOfNativeProgram(concrete);
            }
            DescribeNativeResources(qmd);
            // The console runs this on tensor cores; stand in with a plain upscale of its input.
            if (UpscaleInsteadOfNativeProgram(qmd)) {
                return true;
            }
            // A network layer without an upscale of its own (one feeding the layer that has
            // one): skip it, after checking whether it carries this frame's DLSS prepass inputs.
            RememberRejectedDlssPrepass();
            static std::unordered_set<GPUVAddr> skipped;
            if (skipped.insert(regs.code_loc.Address()).second) {
                LOG_WARNING(HW_GPU, "Skipping matrix multiply program {:#x}: no upscale stands in",
                            regs.code_loc.Address());
            }
            return true;
        }
        RememberRejectedDlssPrepass();
        return false;
    }
    return true;
}

// Logs the images a rejected program's handles (constant bank 0, bytes 0x80-0x11c) point to, so a
// substitute (e.g. an upscale blit for a tensor-core pass) can find its inputs and output.
void KeplerCompute::DescribeNativeResources(const NativeQmdScheduler::Descriptor& qmd) {
    static const bool upscale_diag = [] {
        const char* text = std::getenv("EDEN_NX2_UPSCALE_DIAG");
        return text != nullptr && text[0] != '0';
    }();
    if (upscale_diag) {
        DescribeUpscaleInputs(qmd);
        return;
    }
    static u32 described{};
    if (described++ >= 2) return;
    const auto& cbuf = launch_description.const_buffer_config[0];
    const GPUVAddr cbuf_address = (GPUVAddr{cbuf.address_high} << 32) | cbuf.address_low;
    LOG_INFO(HW_GPU, "Native resources: cbuf0 {:#x} size {:#x}, grid {}x{}x{}, block {}x{}x{}, tic pool {:#x}",
             cbuf_address, cbuf.size.Value(), qmd[12], qmd[13] & 0xffff, qmd[14] & 0xffff,
             launch_description.block_dim_x.Value(), launch_description.block_dim_y.Value(),
             launch_description.block_dim_z.Value(), regs.tic.Address());
    for (u32 offset = 0x80; offset < 0x120; offset += 4) {
        const u32 handle = memory_manager.Read<u32>(cbuf_address + offset);
        const u32 tic_index = handle & 0xfffff;
        if (handle == 0 || tic_index > regs.tic.limit) continue;
        const auto tic = GetTICEntry(tic_index);
        LOG_INFO(HW_GPU, "  handle @{:#x} = {:#x}: tic {} address {:#x} {}x{} format {:#x} types {}/{}/{}/{}",
                 offset, handle, tic_index, tic.Address(), tic.Width(), tic.Height(),
                 static_cast<u32>(tic.format.Value()), static_cast<u32>(tic.r_type.Value()),
                 static_cast<u32>(tic.g_type.Value()), static_cast<u32>(tic.b_type.Value()),
                 static_cast<u32>(tic.a_type.Value()));
    }
}

std::atomic<u32> g_nx2_trace_draws_after_upscale{};

namespace {
struct TracedTarget {
    GPUVAddr address;
    u32 width, height, format;
    VideoCore::Surface::PixelFormat pixel_format;
    bool is_image;
};
std::mutex traced_targets_mutex;
std::vector<TracedTarget> traced_targets;

float HalfToFloat(u32 bits) {
    const u32 exponent = (bits >> 10) & 0x1f, mantissa = bits & 0x3ff;
    const float sign = (bits & 0x8000) ? -1.0f : 1.0f;
    if (exponent == 0) return sign * std::ldexp(static_cast<float>(mantissa), -24);
    if (exponent == 31) return mantissa ? std::numeric_limits<float>::quiet_NaN()
                                        : sign * std::numeric_limits<float>::infinity();
    return sign * std::ldexp(static_cast<float>(mantissa | 0x400), static_cast<int>(exponent) - 25);
}

// An unsigned float with a 5-bit exponent and a mantissa of the given width (B10G11R11).
float SmallFloatToFloat(u32 bits, u32 mantissa_bits) {
    const u32 exponent = bits >> mantissa_bits, mantissa = bits & ((1U << mantissa_bits) - 1);
    if (exponent == 31) return mantissa ? std::numeric_limits<float>::quiet_NaN()
                                        : std::numeric_limits<float>::infinity();
    if (exponent == 0) return std::ldexp(static_cast<float>(mantissa), -14 - static_cast<int>(mantissa_bits));
    return std::ldexp(static_cast<float>(mantissa | (1U << mantissa_bits)),
                      static_cast<int>(exponent) - 15 - static_cast<int>(mantissa_bits));
}
} // Anonymous namespace

namespace {
void RecordTraced(const TracedTarget& traced) {
    if (traced.address == 0 || traced.width == 0 || traced.height == 0) return;
    std::scoped_lock lock{traced_targets_mutex};
    for (const auto& target : traced_targets)
        if (target.address == traced.address) return;
    if (traced_targets.size() < 160) traced_targets.push_back(traced);
}
} // Anonymous namespace

void Nx2RecordTracedTarget(GPUVAddr address, u32 width, u32 height, u32 format) {
    RecordTraced({address, width, height, format,
                  VideoCore::Surface::PixelFormatFromRenderTargetFormat(
                      static_cast<Tegra::RenderTargetFormat>(format)),
                  false});
}

void Nx2RecordTracedImage(GPUVAddr address, u32 width, u32 height, u32 pixel_format) {
    RecordTraced({address, width, height, pixel_format,
                  static_cast<VideoCore::Surface::PixelFormat>(pixel_format), true});
}

// Reads back the render targets the traced draws wrote, a frame later (before this frame's
// post-processing overwrites them): how much of each is non-zero, NaN or infinite, the mean of
// its first channels, and the values of a small one (exposure and luminance reductions).
void KeplerCompute::SampleTracedTargets() {
    std::vector<TracedTarget> targets;
    {
        std::scoped_lock lock{traced_targets_mutex};
        targets.swap(traced_targets);
    }
    using PF = VideoCore::Surface::PixelFormat;
    for (const auto& target : targets) {
        const PF format = target.pixel_format;
        if (format == PF::Invalid) continue;
        const u32 bpp = VideoCore::Surface::BytesPerBlock(format);
        if (bpp == 0 || bpp > 16) continue;
        const u64 pixels = u64{target.width} * target.height;
        if (const auto device = memory_manager.GpuToCpuAddress(target.address)) {
            rasterizer->FlushRegion(*device, pixels * bpp, VideoCommon::CacheType::All);
        }
        const u64 step = std::max<u64>(1, pixels / 1024);
        u64 samples{}, nonzero{}, invalid{}, finite{}, dark{};
        double sums[2]{};
        std::string values;
        for (u64 pixel = 0; pixel < pixels; pixel += step) {
            std::array<u32, 4> words{};
            memory_manager.ReadBlockUnsafe(target.address + pixel * bpp, words.data(), bpp);
            ++samples;
            nonzero += std::any_of(words.begin(), words.begin() + (bpp + 3) / 4, [](u32 w) { return w != 0; });
            std::array<float, 2> channel{};
            bool decoded = true;
            switch (format) {
            case PF::B10G11R11_FLOAT:
                channel = {SmallFloatToFloat(words[0] & 0x7ff, 6), SmallFloatToFloat((words[0] >> 11) & 0x7ff, 6)};
                break;
            case PF::R32G32B32A32_FLOAT:
            case PF::R32G32_FLOAT:
                channel = {std::bit_cast<float>(words[0]), std::bit_cast<float>(words[1])};
                break;
            case PF::R32_FLOAT:
                channel = {std::bit_cast<float>(words[0]), 0.0f};
                break;
            case PF::R16G16B16A16_FLOAT:
            case PF::R16G16_FLOAT:
                channel = {HalfToFloat(words[0] & 0xffff), HalfToFloat(words[0] >> 16)};
                break;
            case PF::R16_FLOAT:
                channel = {HalfToFloat(words[0] & 0xffff), 0.0f};
                break;
            case PF::A2B10G10R10_UNORM:
                channel = {(words[0] & 0x3ff) / 1023.0f, ((words[0] >> 10) & 0x3ff) / 1023.0f};
                break;
            case PF::A8B8G8R8_UNORM:
            case PF::A8B8G8R8_SRGB:
            case PF::R8G8_UNORM:
                // Raw stored bytes (sRGB not linearized)
                channel = {(words[0] & 0xff) / 255.0f, ((words[0] >> 8) & 0xff) / 255.0f};
                break;
            case PF::B8G8R8A8_UNORM:
            case PF::B8G8R8A8_SRGB:
                channel = {((words[0] >> 16) & 0xff) / 255.0f, ((words[0] >> 8) & 0xff) / 255.0f};
                break;
            case PF::R8_UNORM:
                channel = {(words[0] & 0xff) / 255.0f, 0.0f};
                break;
            default:
                decoded = false;
                break;
            }
            if (!decoded) continue;
            if (!std::isfinite(channel[0]) || !std::isfinite(channel[1])) {
                ++invalid;
            } else {
                ++finite;
                dark += channel[0] < 1e-3f && channel[1] < 1e-3f;
                sums[0] += channel[0];
                sums[1] += channel[1];
            }
            if (pixels <= 16) values += fmt::format(" ({},{})", channel[0], channel[1]);
        }
        LOG_INFO(HW_GPU,
                 "Traced {} {:#x} {}x{} fmt {:#x}: {}/{} sampled non-zero, {} NaN/inf, {} dark, mean {} {}{}",
                 target.is_image ? "image" : "target", target.address, target.width,
                 target.height, target.format, nonzero, samples,
                 invalid, dark, finite ? sums[0] / finite : 0.0, finite ? sums[1] / finite : 0.0, values);
    }
}

namespace {
/// The render target format the upscale blit uses for a texture format, if it takes it.
std::optional<Tegra::RenderTargetFormat> BlitFormat(Texture::TextureFormat format) {
    using RTFormat = Tegra::RenderTargetFormat;
    switch (format) {
    case Texture::TextureFormat::A2B10G10R10: return RTFormat::A2B10G10R10_UNORM;
    case Texture::TextureFormat::A8B8G8R8: return RTFormat::A8B8G8R8_UNORM;
    case Texture::TextureFormat::B10G11R11: return RTFormat::B10G11R11_FLOAT;
    case Texture::TextureFormat::R16G16B16A16: return RTFormat::R16G16B16A16_FLOAT;
    default: return std::nullopt;
    }
}

Fermi2D::Surface BlitSurface(const Texture::TICEntry& tic, Tegra::RenderTargetFormat format) {
    Fermi2D::Surface result{};
    result.format = format;
    result.linear = Fermi2D::MemoryLayout::BlockLinear;
    result.block_width.Assign(tic.block_width);
    result.block_height.Assign(tic.block_height);
    result.block_depth.Assign(tic.block_depth);
    result.depth = 1;
    result.width = tic.Width();
    result.height = tic.Height();
    result.addr_upper = static_cast<u32>(tic.Address() >> 32);
    result.addr_lower = static_cast<u32>(tic.Address());
    return result;
}

/// BlitFormat for an image the size-matched stand-in found by scanning words: only with the
/// component type the blit's format stands for (the texture cache keeps e.g. R16G16B16A16 UNORM
/// and FLOAT apart, and a blit in the wrong one would write an alias, not the image) and no sRGB.
std::optional<Tegra::RenderTargetFormat> ScannedBlitFormat(const Texture::TICEntry& tic) {
    using RTFormat = Tegra::RenderTargetFormat;
    using Type = Texture::ComponentType;
    const std::optional<RTFormat> format = BlitFormat(tic.format.Value());
    if (!format || tic.srgb_conversion != 0) {
        return std::nullopt;
    }
    const Type type = *format == RTFormat::R16G16B16A16_FLOAT || *format == RTFormat::B10G11R11_FLOAT
                          ? Type::FLOAT
                          : Type::UNORM;
    if (tic.r_type.Value() != type || tic.g_type.Value() != type || tic.b_type.Value() != type) {
        return std::nullopt;
    }
    return format;
}

struct UpscaleOptions {
    bool scan{true};
    bool learn{true};
    bool skip_header{true}; ///< EDEN_NX2_UPSCALE_HEADER=0: bank 0's size words may be handles
    std::optional<Nx2UpscalePick::Location> input_at;
    std::optional<Nx2UpscalePick::Location> output_at;
};

const UpscaleOptions& GetUpscaleOptions() {
    static std::mutex mutex;
    static std::atomic<u32> cached_gen{0};
    static UpscaleOptions options{};
    const u32 gen = Common::Nx2Switch::Generation();
    if (cached_gen.load(std::memory_order_acquire) != gen) {
        std::scoped_lock lock{mutex};
        if (cached_gen.load(std::memory_order_relaxed) != gen) {
            UpscaleOptions o;
            const char* scan = std::getenv("EDEN_NX2_UPSCALE_SCAN");
            o.scan = scan == nullptr || scan[0] != '0';
            const char* learn = std::getenv("EDEN_NX2_UPSCALE_LEARN");
            o.learn = learn == nullptr || learn[0] != '0';
            const char* header = std::getenv("EDEN_NX2_UPSCALE_HEADER");
            o.skip_header = header == nullptr || header[0] != '0';
            o.input_at = Nx2UpscalePick::ParseLocation(std::getenv("EDEN_NX2_UPSCALE_IN"));
            o.output_at = Nx2UpscalePick::ParseLocation(std::getenv("EDEN_NX2_UPSCALE_OUT"));
            options = o;
            cached_gen.store(gen, std::memory_order_release);
        }
    }
    return options;
}

/// Input formats of the size-matched stand-in, most likely first (HDR colour).
constexpr std::array<u32, 4> UpscaleFormats{
    static_cast<u32>(Texture::TextureFormat::R16G16B16A16),
    static_cast<u32>(Texture::TextureFormat::B10G11R11),
    static_cast<u32>(Texture::TextureFormat::A2B10G10R10),
    static_cast<u32>(Texture::TextureFormat::A8B8G8R8),
};
} // Anonymous namespace

// The Duskbloods' DLSS prepass (Lichii's capture) has its colour at cbuf0+0x278, its motion vectors
// (R16G16 float, on the colour's pixel grid) at +0x290 and this frame's camera jitter (x, y; input
// pixels) at +0x1b0. Its depth is at +0x288: the prepass takes the greatest value of a neighbourhood
// as the nearest when the flag at +0x218 is set, the least otherwise. The output pass's stand-in
// accumulates the jittered frames with them.
void KeplerCompute::NoteNativeProgram(u64 native_key) {
    if (VideoCommon::Nx2BugProbe::Enabled()) [[unlikely]] {
        boost::container::static_vector<VideoCommon::Nx2BugProbe::Constants, NumConstBuffers>
            constants;
        for (u32 slot = 0; slot < NumConstBuffers; ++slot) {
            const auto& cbuf = launch_description.const_buffer_config[slot];
            if (((launch_description.const_buffer_enable_mask >> slot) & 1) != 0) {
                constants.push_back({slot, cbuf.Address(), cbuf.size.Value()});
            }
        }
        VideoCommon::Nx2BugProbe::NoteDispatch(native_key, constants, regs.tic.Address(),
                                               regs.tic.limit, memory_manager);
    }
    constexpr u64 DuskbloodsPrepassKey = 0xe5efe04581720f15ULL;
    constexpr u64 FastFusionPrepassKey = 0x7a06618494a29bcdULL;
    const bool fast_fusion = native_key == FastFusionPrepassKey;
    if (native_key != DuskbloodsPrepassKey && !fast_fusion) {
        RememberRejectedDlssPrepass();
        return;
    }
    dlss_prepass.reset();
    const auto& cbuf = launch_description.const_buffer_config[0];
    const GPUVAddr address = (GPUVAddr{cbuf.address_high} << 32) | cbuf.address_low;
    const u32 needed = fast_fusion ? 0x390U : 0x294U;
    if (!(launch_description.const_buffer_enable_mask & 1) || cbuf.size.Value() < needed ||
        !memory_manager.IsFullyMappedRange(address, needed)) {
        return;
    }
    const auto entry = [&](u32 index) -> std::optional<Texture::TICEntry> {
        if (index > regs.tic.limit ||
            !memory_manager.IsFullyMappedRange(regs.tic.Address() + u64{index} *
                                                                        sizeof(Texture::TICEntry),
                                               sizeof(Texture::TICEntry))) {
            return std::nullopt;
        }
        return GetTICEntry(index);
    };
    const auto image = [&](u32 offset) -> std::optional<Texture::TICEntry> {
        return entry(memory_manager.Read<u32>(address + offset) & 0xfffff);
    };
    const u32 color_index =
        memory_manager.Read<u32>(address + (fast_fusion ? 0x328U : 0x278U)) & 0xfffff;
    const auto color = entry(color_index);
    if (!color || !color->IsBlockLinear() ||
        (color->format != Texture::TextureFormat::B10G11R11 &&
         (!fast_fusion || color->format != Texture::TextureFormat::R16G16B16A16))) {
        return;
    }
    DlssPrepass prepass{.color_address = color->Address(), .from_key = true};
    prepass.fast_fusion = fast_fusion;
    const u32 jitter_offset = fast_fusion ? 0x388U : 0x1b0U;
    const f32 jitter_first = std::bit_cast<f32>(memory_manager.Read<u32>(address + jitter_offset));
    const f32 jitter_second =
        std::bit_cast<f32>(memory_manager.Read<u32>(address + jitter_offset + 4));
    // Fast Fusion stores jitter at 0x388 as (y, x).
    const std::array jitter =
        fast_fusion ? std::array{jitter_second, jitter_first} : std::array{jitter_first, jitter_second};
    if (std::isfinite(jitter[0]) && std::isfinite(jitter[1]) && std::abs(jitter[0]) <= 0.5f &&
        std::abs(jitter[1]) <= 0.5f) {
        prepass.jitter = jitter;
    }
    const auto motion = fast_fusion ? entry(color_index + 2) : image(0x290);
    if (motion && motion->format == Texture::TextureFormat::R16G16 && motion->Address() != 0 &&
        motion->IsBlockLinear()) {
        prepass.motion = *motion;
    }
    const auto depth = fast_fusion ? entry(color_index + 1) : image(0x288);
    if (depth && depth->Address() != 0 && depth->IsBlockLinear() &&
        VideoCommon::IsUpscaleDepthFormat(VideoCommon::PixelFormatFromTextureInfo(
            depth->format, depth->r_type, depth->g_type, depth->b_type, depth->a_type,
            depth->srgb_conversion != 0))) {
        const bool inverted =
            fast_fusion ? false : memory_manager.Read<u32>(address + 0x218) != 0;
        prepass.depth = VideoCommon::UpscaleDepth{.tic = *depth, .inverted = inverted};
    }
    dlss_prepass = prepass;
}

// Fire Emblem: Fortune's Weave's first DLSS pass (rejected, before the network) has the input
// colour at cbuf0+0x278, its motion vectors (R16G16 float, the input's size) at +0x290, its
// reversed depth (Z32, the input's size) at +0x298 and this frame's camera jitter (x, y; input
// pixels) at +0x1b0.
void KeplerCompute::RememberRejectedDlssPrepass() {
    if (VideoCommon::GetDlssReplacement() == VideoCommon::DlssReplacement::None ||
        (dlss_prepass && dlss_prepass->from_key)) {
        return;
    }
    const auto& cbuf = launch_description.const_buffer_config[0];
    const GPUVAddr address = (GPUVAddr{cbuf.address_high} << 32) | cbuf.address_low;
    if (!(launch_description.const_buffer_enable_mask & 1) || cbuf.size.Value() < 0x29c ||
        !memory_manager.IsFullyMappedRange(address, 0x29c)) {
        return;
    }
    const auto image = [&](u32 offset) -> std::optional<Texture::TICEntry> {
        const u32 index = memory_manager.Read<u32>(address + offset) & 0xfffff;
        if (index > regs.tic.limit ||
            !memory_manager.IsFullyMappedRange(regs.tic.Address() + u64{index} *
                                                                        sizeof(Texture::TICEntry),
                                               sizeof(Texture::TICEntry))) {
            return std::nullopt;
        }
        return GetTICEntry(index);
    };
    const auto color = image(0x278);
    const auto motion = image(0x290);
    if (!color || !motion || color->format != Texture::TextureFormat::B10G11R11 ||
        motion->format != Texture::TextureFormat::R16G16 || color->Address() == 0 ||
        motion->Address() == 0 || motion->Width() != color->Width() ||
        motion->Height() != color->Height() || !color->IsBlockLinear() ||
        !motion->IsBlockLinear()) {
        return;
    }
    DlssPrepass prepass{.color_address = color->Address(), .motion = *motion};
    const std::array jitter{std::bit_cast<f32>(memory_manager.Read<u32>(address + 0x1b0)),
                            std::bit_cast<f32>(memory_manager.Read<u32>(address + 0x1b4))};
    if (std::isfinite(jitter[0]) && std::isfinite(jitter[1]) && std::abs(jitter[0]) <= 0.5f &&
        std::abs(jitter[1]) <= 0.5f) {
        prepass.jitter = jitter;
    }
    const auto depth = image(0x298);
    if (depth && depth->Address() != 0 && depth->IsBlockLinear() &&
        depth->Width() == color->Width() && depth->Height() == color->Height()) {
        const auto depth_format = VideoCommon::PixelFormatFromTextureInfo(
            depth->format, depth->r_type, depth->g_type, depth->b_type, depth->a_type,
            depth->srgb_conversion != 0);
        if (VideoCommon::IsUpscaleDepthFormat(depth_format)) {
            prepass.depth = VideoCommon::UpscaleDepth{
                .tic = *depth,
                .inverted = depth_format == VideoCore::Surface::PixelFormat::D32_FLOAT,
            };
        }
    }
    dlss_prepass = prepass;
}

bool KeplerCompute::ShouldInterceptNativeProgram(u64 native_key) const {
    constexpr u64 FastFusionOutputKey = 0xd4ae33b8c2daa40dULL;
    return native_key == FastFusionOutputKey &&
           VideoCommon::GetDlssReplacement() != VideoCommon::DlssReplacement::None;
}

bool KeplerCompute::TryInterceptNativeProgram(u64 native_key) {
    if (!ShouldInterceptNativeProgram(native_key) || !dlss_prepass || !dlss_prepass->fast_fusion) {
        return false;
    }
    const auto& cbuf = launch_description.const_buffer_config[0];
    if (cbuf.size.Value() < 0x270) {
        return false;
    }
    const GPUVAddr cbuf_address = (GPUVAddr{cbuf.address_high} << 32) | cbuf.address_low;
    const auto image = [&](u32 offset) -> std::optional<Texture::TICEntry> {
        const u32 tic_index = memory_manager.Read<u32>(cbuf_address + offset) & 0xfffff;
        if (tic_index > regs.tic.limit) {
            return std::nullopt;
        }
        return GetTICEntry(tic_index);
    };
    const auto in = image(0x220), out = image(0x26c);
    if (!in || !out || in->Address() == 0 || out->Address() == 0 ||
        in->Address() == out->Address() || !in->IsBlockLinear() || !out->IsBlockLinear() ||
        in->Width() < 64 || in->Height() < 64 || out->Width() < in->Width() ||
        out->Height() < in->Height()) {
        return false;
    }
    const auto in_format = ScannedBlitFormat(*in);
    const auto out_format = ScannedBlitFormat(*out);
    if (!in_format || !out_format) {
        return false;
    }
    const FastFusionUpscalePair pair{
        .input = *in,
        .output = *out,
        .input_format = *in_format,
        .output_format = *out_format,
    };
    const NativeQmdScheduler::Descriptor empty_qmd{};
    return UpscaleInsteadOfNativeProgram(empty_qmd, &pair);
}

// Title 4's upscaler reads the tonemapped frame through the texture handle at cbuf0+0x90 and
// writes the output resolution image through the surface handle at cbuf0+0xa0 (from its
// TLD/SUST operands). Blit one to the other with bilinear filtering when both are plain 2D images
// of the same format and the output is larger.
bool KeplerCompute::UpscaleInsteadOfNativeProgram(const NativeQmdScheduler::Descriptor& qmd,
                                                  const FastFusionUpscalePair* fast_fusion_pair) {
    // Bananza's upscalers (their bank 0 holds their sizes) have buffer addresses at 0x90 / 0xa0,
    // not handles: only the size-matched stand-in, never a blit between what those words name.
    if (!fast_fusion_pair && GetUpscaleOptions().scan &&
        Nx2UpscalePick::SizesFromBank0(ReadNativeBank(0, 0x100),
                                       launch_description.block_dim_x.Value(), qmd[12],
                                       qmd[13] & 0xffff)) {
        return UpscaleBySizes(qmd);
    }
    const auto& cbuf = launch_description.const_buffer_config[0];
    const GPUVAddr cbuf_address = (GPUVAddr{cbuf.address_high} << 32) | cbuf.address_low;
    const auto image = [&](u32 offset) -> std::optional<Texture::TICEntry> {
        if (offset + sizeof(u32) > cbuf.size.Value()) return std::nullopt;
        const u32 tic_index = memory_manager.Read<u32>(cbuf_address + offset) & 0xfffff;
        if (tic_index > regs.tic.limit) return std::nullopt;
        return GetTICEntry(tic_index);
    };
    using RTFormat = Tegra::RenderTargetFormat;
    // The blit format of one image of a converting pair: as ScannedBlitFormat, with sRGB A8B8G8R8
    // kept as such.
    const auto pair_format = [](const Texture::TICEntry& tic) -> std::optional<RTFormat> {
        if (tic.format == Texture::TextureFormat::A8B8G8R8 && tic.srgb_conversion != 0 &&
            tic.r_type == Texture::ComponentType::UNORM &&
            tic.g_type == Texture::ComponentType::UNORM &&
            tic.b_type == Texture::ComponentType::UNORM) {
            return RTFormat::A8B8G8R8_SRGB;
        }
        return ScannedBlitFormat(tic);
    };
    std::optional<Texture::TICEntry> input, output;
    std::optional<RTFormat> input_format, output_format;
    // The Duskbloods network test (EDEN_NX2_DLSS_REPLACEMENT, from Lichii and Eglantine's catalog):
    // colour at +0x328, output at +0x348. The game renders a varying region of the colour, whose
    // last column and row are at +0x39c and +0x394. In handheld mode the colour stays 1920x1080 and
    // the output is smaller: the region only has to fit the colour.
    std::optional<std::pair<u32, u32>> region;
    bool full_frame_dlss = false;
    const auto replacement = VideoCommon::GetDlssReplacement();
    if (fast_fusion_pair) {
        input = fast_fusion_pair->input;
        output = fast_fusion_pair->output;
        input_format = fast_fusion_pair->input_format;
        output_format = fast_fusion_pair->output_format;
        region = std::pair{input->Width(), input->Height()};
    } else {
        input = image(0x90);
        output = image(0xa0);
        if (replacement != VideoCommon::DlssReplacement::None && cbuf.size.Value() >= 0x3a0 &&
            !(dlss_prepass && dlss_prepass->fast_fusion)) {
            const auto in = image(0x328), out = image(0x348);
            if (in && out && in->Address() != 0 && out->Address() != 0 &&
                in->Address() != out->Address() && in->IsBlockLinear() && out->IsBlockLinear() &&
                BlitFormat(in->format) && BlitFormat(out->format) && out->Width() <= in->Width() &&
                out->Height() <= in->Height()) {
                const u32 width = memory_manager.Read<u32>(cbuf_address + 0x39c) + 1;
                const u32 height = memory_manager.Read<u32>(cbuf_address + 0x394) + 1;
                if (width >= 64 && height >= 64 && width <= in->Width() && height <= in->Height()) {
                    input = in;
                    output = out;
                    input_format = BlitFormat(in->format);
                    output_format = BlitFormat(out->format);
                    region = std::pair{width, height};
                }
            }
        }
    }
    // Fire Emblem: Fortune's Weave's DLSS output pass reads the full input colour at +0x328 and
    // writes the larger output at +0x348 (both B10G11R11, e.g. 720p -> 1440p docked).
    if (!region && replacement != VideoCommon::DlssReplacement::None &&
        cbuf.size.Value() >= 0x34c) {
        const auto in = image(0x328), out = image(0x348);
        if (in && out && in->format == out->format && in->Address() != 0 && out->Address() != 0 &&
            in->Address() != out->Address() && in->IsBlockLinear() && out->IsBlockLinear() &&
            BlitFormat(in->format) && out->Width() > in->Width() &&
            out->Height() >= in->Height()) {
            input = in;
            output = out;
            input_format = output_format = BlitFormat(in->format);
            full_frame_dlss = true;
        }
    }
    if (region || full_frame_dlss) {
        // Found above
    } else if (input && output && input->format == output->format && input->Address() != 0 &&
        output->Address() != 0 && output->Width() > input->Width() && input->IsBlockLinear() &&
        output->IsBlockLinear()) {
        input_format = output_format = BlitFormat(input->format);
        if (!input_format) {
            return false;
        }
    } else {
        // Named slots holding images of different formats (Yoshi and the Mysterious Book pairs its
        // 960x540 frame with a 1920x1080 image of another format; from Eglantine 3378e4d74).
        input.reset();
        output.reset();
        for (const auto& [from, to] : {std::pair{0x90U, 0xa0U}, {0x328U, 0x348U}, {0x60U, 0x70U}}) {
            const auto in = image(from), out = image(to);
            if (in && out && in->format != out->format && pair_format(*in) && pair_format(*out) &&
                in->Address() != 0 && out->Address() != 0 && in->Address() != out->Address() &&
                in->IsBlockLinear() && out->IsBlockLinear() && in->Width() >= 64 &&
                out->Width() >= in->Width() && out->Height() >= in->Height() &&
                out->Width() <= in->Width() * 4) {
                input = in;
                output = out;
                input_format = pair_format(*in);
                output_format = pair_format(*out);
                break;
            }
        }
        if (!input) {
            return UpscaleBySizes(qmd);
        }
        static u32 logged_pairs{};
        if (logged_pairs++ < 4) {
            LOG_INFO(HW_GPU, "Upscale stand-in: converting pair {:#x} {}x{} f{:#x} -> {:#x} {}x{} f{:#x}",
                     input->Address(), input->Width(), input->Height(),
                     static_cast<u32>(input->format.Value()), output->Address(), output->Width(),
                     output->Height(), static_cast<u32>(output->format.Value()));
        }
    }
    // The Duskbloods' motion target is as large as its render region can be, and that is also the
    // DLSS output's size: 1920x1080 docked, 1536x864 in handheld, where a later pass scales the
    // top-left 1536x864 of the output to the 1080p panel; filling all of the output showed
    // handheld zoomed into the top-left corner.
    std::optional<std::array<u32, 2>> output_region;
    if (region && !(dlss_prepass && dlss_prepass->fast_fusion)) {
        if (dlss_prepass && dlss_prepass->motion) {
            dlss_motion_size = {dlss_prepass->motion->Width(), dlss_prepass->motion->Height()};
        }
        const auto [motion_width, motion_height] = dlss_motion_size;
        if (motion_width >= region->first && motion_height >= region->second &&
            (motion_width < output->Width() || motion_height < output->Height()) &&
            motion_width <= output->Width() && motion_height <= output->Height()) {
            output_region = dlss_motion_size;
        }
    }
    const u32 output_width = output_region ? (*output_region)[0] : output->Width();
    const u32 output_height = output_region ? (*output_region)[1] : output->Height();
    const Fermi2D::Config config{
        .operation = Fermi2D::Operation::SrcCopy,
        .filter = Fermi2D::Filter::Bilinear,
        .must_accelerate = true,
        .dst_x0 = 0,
        .dst_y0 = 0,
        .dst_x1 = static_cast<s32>(output_width),
        .dst_y1 = static_cast<s32>(output_height),
        .src_x0 = 0,
        .src_y0 = 0,
        .src_x1 = static_cast<s32>(region ? region->first : input->Width()),
        .src_y1 = static_cast<s32>(region ? region->second : input->Height()),
    };
    // Debug: does the input hold anything? Download it once and count non-zero words.
    static const u32 sample_at = [] {
        const char* value = std::getenv("EDEN_NX2_SAMPLE_AT");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 20U;
    }();
    if (static u32 sampled{}; sampled++ == sample_at) {
        const auto sample = [&](const Texture::TICEntry& tic) {
            const u64 size = u64{tic.Width()} * tic.Height() * 4;
            if (const auto device = memory_manager.GpuToCpuAddress(tic.Address())) {
                rasterizer->FlushRegion(*device, size, VideoCommon::CacheType::All);
            }
            u32 nonzero{}, samples{};
            u64 sum{};
            for (u64 offset = 0; offset < size; offset += 4096 + 4) {
                const u32 word = memory_manager.Read<u32>(tic.Address() + offset);
                ++samples;
                nonzero += word != 0;
                sum += (word & 0x3ff) + ((word >> 10) & 0x3ff) + ((word >> 20) & 0x3ff);
            }
            LOG_INFO(HW_GPU, "Upscale fallback image {:#x}: {}/{} sampled words non-zero, mean channel {}",
                     tic.Address(), nonzero, samples, samples ? sum / (samples * 3) : 0);
        };
        sample(*input);
        sample(*output);
        // Every 2560x1440 target the in-game passes draw to (from EDEN_NX2_RT_TRACE).
        for (const GPUVAddr address : {0x8116a03000ULL, 0x8117ae5000ULL, 0x8114b62000ULL,
                                       0x8115a63000ULL, 0x8117904000ULL, 0x8114a02000ULL}) {
            Texture::TICEntry fake = *input;
            const u64 size = 2560ULL * 1440 * 4;
            if (const auto device = memory_manager.GpuToCpuAddress(address)) {
                rasterizer->FlushRegion(*device, size, VideoCommon::CacheType::All);
            }
            u32 nonzero{}, samples{}, distinct{};
            u32 last{};
            for (u64 offset = 0; offset < size; offset += 4096 + 4) {
                const u32 word = memory_manager.Read<u32>(address + offset);
                ++samples;
                nonzero += word != 0;
                distinct += word != last;
                last = word;
            }
            LOG_INFO(HW_GPU, "Upscale fallback target {:#x}: {}/{} non-zero, {} changes", address, nonzero,
                     samples, distinct);
            (void)fake;
        }
    }
    auto source = BlitSurface(*input, *input_format);
    // EDEN_NX2_UPSCALE_SOURCE=<gpu address>: blit from another same-sized image (debug aid).
    if (static const u64 override_source = [] {
            const char* value = std::getenv("EDEN_NX2_UPSCALE_SOURCE");
            return value ? std::strtoull(value, nullptr, 16) : 0ULL;
        }();
        override_source != 0) {
        source.addr_upper = static_cast<u32>(override_source >> 32);
        source.addr_lower = static_cast<u32>(override_source);
        if (const char* value = std::getenv("EDEN_NX2_UPSCALE_SOURCE_FORMAT")) {
            source.format = static_cast<RTFormat>(std::strtoul(value, nullptr, 16));
        }
    }
    // Accumulate the jittered frames along the prepass's motion vectors (NVIDIA DLSS, FSR 3.1, or
    // the temporal stand-in without a depth; from Lichii), as a plain scale shimmers. Without this
    // frame's jitter or motion, the frame is still de-jittered without history; then the blit.
    bool temporal = false;
    if (region || full_frame_dlss) {
        const auto prepass = std::exchange(dlss_prepass, std::nullopt);
        const bool supported_hdr =
            input->format == Texture::TextureFormat::B10G11R11 ||
            (prepass && prepass->fast_fusion &&
             input->format == Texture::TextureFormat::R16G16B16A16);
        if (replacement != VideoCommon::DlssReplacement::Spatial &&
            source.Address() == input->Address() && supported_hdr &&
            output->format == input->format) {
            const bool is_region = region.has_value();
            const u32 width = is_region ? region->first : input->Width();
            const u32 height = is_region ? region->second : input->Height();
            const bool prepass_ok =
                prepass && (is_region || prepass->color_address == input->Address());
            const auto fits_grid = [&](const Texture::TICEntry& tic) {
                return is_region ? (width <= tic.Width() && height <= tic.Height())
                                 : (tic.Width() == width && tic.Height() == height);
            };
            const bool use_history =
                prepass_ok && prepass->jitter && prepass->motion && fits_grid(*prepass->motion);
            const auto motion = use_history
                                    ? BlitSurface(*prepass->motion, RTFormat::R16G16_FLOAT)
                                    : Fermi2D::Surface{};
            // Fast Fusion's motion vectors are in clip space (2 units wide); Duskbloods' are in
            // output pixels; Fortune's Weave's are already in UV units.
            const std::array motion_scale =
                prepass && prepass->fast_fusion
                    ? std::array{0.5f, 0.5f}
                    : (is_region ? std::array{1.0f / static_cast<f32>(output_width),
                                              1.0f / static_cast<f32>(output_height)}
                                 : std::array{1.0f, 1.0f});
            const std::array jitter = prepass_ok && prepass->jitter ? *prepass->jitter
                                                                    : std::array{0.0f, 0.0f};
            const VideoCommon::UpscaleDepth* const depth =
                use_history && prepass->depth && fits_grid(prepass->depth->tic) ? &*prepass->depth
                                                                                : nullptr;
            const std::optional<std::array<u32, 2>> render_region =
                is_region ? std::optional{std::array{width, height}} : std::nullopt;
            const auto with_history = [&](const VideoCommon::UpscaleDepth* used_depth) {
                return rasterizer->AccelerateTemporalUpscale(
                    source, BlitSurface(*output, *output_format), motion, jitter, motion_scale,
                    true, render_region, output_region, used_depth);
            };
            temporal = use_history && ((depth && with_history(depth)) || with_history(nullptr));
            if (!temporal) {
                temporal = rasterizer->AccelerateTemporalUpscale(
                    source, BlitSurface(*output, *output_format), Fermi2D::Surface{}, jitter,
                    {0.0f, 0.0f}, false, render_region, output_region);
            }
            // The sizes change with the docked mode; logged on each change, with this region.
            const u64 sizes = (u64{input->Width()} << 48) | (u64{input->Height()} << 32) |
                              (u64{output->Width()} << 16) | output->Height();
            const u32 motion_size = prepass_ok && prepass->motion
                                        ? (prepass->motion->Width() << 16) |
                                              prepass->motion->Height()
                                        : 0;
            if (static std::pair<u64, u32> last{}; std::pair{sizes, motion_size} != last) {
                last = {sizes, motion_size};
                std::string words;
                for (u32 offset = 0x380; offset < 0x3c0 && offset + 4 <= cbuf.size.Value();
                     offset += 4) {
                    words += fmt::format(" {:x}", memory_manager.Read<u32>(cbuf_address + offset));
                }
                LOG_INFO(HW_GPU,
                         "DLSS upscale: region {}x{} of {}x{} to {}x{} of {}x{}, motion "
                         "{}x{}, {}, {}; bank 0 +0x380:{}",
                         width, height, input->Width(), input->Height(), output_width,
                         output_height, output->Width(), output->Height(), motion_size >> 16,
                         motion_size & 0xffff,
                         !depth            ? "no depth"
                         : depth->inverted ? "inverted depth"
                                           : "standard depth",
                         temporal ? (use_history ? "temporal" : "no history") : "blit", words);
            }
            if (static bool reported{}; !reported && (!temporal || !use_history)) {
                reported = true;
                LOG_WARNING(HW_GPU,
                            "DLSS temporal stand-in: {} (prepass {}, jitter {}, motion {})",
                            temporal ? "no history" : "declined", prepass_ok ? "seen" : "missing",
                            prepass_ok && prepass->jitter ? "valid" : "missing",
                            prepass_ok && prepass->motion
                                ? fmt::format("{}x{}", prepass->motion->Width(),
                                              prepass->motion->Height())
                                : std::string{"missing"});
            }
        }
    }
    const bool done =
        temporal || rasterizer->AccelerateSurfaceCopy(source, BlitSurface(*output, *output_format), config);
    // The Duskbloods' output pass writes a second image at +0x350 (Eglantine's catalog): an
    // RGBA16F image, not the frame. Only described.
    const auto second_output = region ? image(0x350) : std::nullopt;
    if (static std::unordered_set<GPUVAddr> reported;
        reported.insert(regs.code_loc.Address()).second && reported.size() <= 32) {
        LOG_INFO(HW_GPU, "Upscale fallback for {:#x}: {:#x} {}x{} f{:#x} to {:#x} {}x{} f{:#x}, {}",
                 regs.code_loc.Address(), input->Address(), config.src_x1, config.src_y1,
                 static_cast<u32>(input->format.Value()), output->Address(), output->Width(),
                 output->Height(), static_cast<u32>(output->format.Value()),
                 temporal ? "temporal" : done ? "blitted" : "blit failed");
        if (second_output) {
            LOG_INFO(HW_GPU, "Upscale fallback second output +0x350: {:#x} {}x{} f{:#x} {}, {}",
                     second_output->Address(), second_output->Width(), second_output->Height(),
                     static_cast<u32>(second_output->format.Value()),
                     second_output->IsBlockLinear() ? "block linear" : "pitch", "not written");
        }
    }
    if (static u32 checked{}; checked++ == sample_at) {
        const u64 size = u64{output->Width()} * output->Height() * 4;
        if (const auto device = memory_manager.GpuToCpuAddress(output->Address())) {
            rasterizer->FlushRegion(*device, size, VideoCommon::CacheType::All);
        }
        u32 nonzero{}, samples{}, changes{}, last{};
        for (u64 offset = 0; offset < size; offset += 4096 + 4) {
            const u32 word = memory_manager.Read<u32>(output->Address() + offset);
            ++samples;
            nonzero += word != 0;
            changes += word != last;
            last = word;
        }
        LOG_INFO(HW_GPU, "Upscale fallback output after blit: {}/{} non-zero, {} changes", nonzero, samples,
                 changes);
    }
    // Debug: trace the draws that follow one upscale (EDEN_NX2_TRACE_AFTER_UPSCALE, or the 30th
    // with EDEN_NX2_TRACE_DRAWS alone). Off when neither is set.
    static const u32 trace_at = [] {
        const char* value = std::getenv("EDEN_NX2_TRACE_AFTER_UPSCALE");
        if (value != nullptr) {
            return static_cast<u32>(std::strtoul(value, nullptr, 10));
        }
        return std::getenv("EDEN_NX2_TRACE_DRAWS") != nullptr ? 30U
                                                             : (std::numeric_limits<u32>::max)();
    }();
    static const u32 trace_draws = [] {
        const char* value = std::getenv("EDEN_NX2_TRACE_DRAWS");
        return value ? static_cast<u32>(std::strtoul(value, nullptr, 10)) : 4000U;
    }();
    // EDEN_NX2_TRACE_FRAMES: frames each trace covers, one after another (a transient glitch
    // can last a frame or two)
    static const u32 trace_frames = [] {
        const char* value = std::getenv("EDEN_NX2_TRACE_FRAMES");
        return value ? (std::max)(1U, static_cast<u32>(std::strtoul(value, nullptr, 10))) : 1U;
    }();
    static u32 upscale_count{};
    static u32 trace_start = trace_at;
    ++upscale_count;
    const bool in_trace = upscale_count > trace_start && upscale_count - trace_start <= trace_frames;
    // EDEN_NX2_TRACE_DUMP: a "now" file in its directory traces this frame (Nx2PassDump).
    if (!in_trace && VideoCommon::Nx2PassDump::TakeTrigger()) {
        trace_start = upscale_count;
    }
    const u32 traced_frame = upscale_count - trace_start;
    if (upscale_count >= trace_start && traced_frame > 0 && traced_frame <= trace_frames) {
        g_nx2_trace_draws_after_upscale = 0;
        // This upscale's input and output (B10G11R11 or as the blit wrote them).
        if (const auto format = BlitFormat(output->format.Value())) {
            Nx2RecordTracedTarget(output->Address(), output->Width(), output->Height(),
                                  static_cast<u32>(*format));
        }
        LOG_INFO(HW_GPU, "Traced upscale (frame {} of {}): {:#x} region {}x{} -> {:#x}",
                 traced_frame, trace_frames, input->Address(), config.src_x1, config.src_y1,
                 output->Address());
        if (const auto format = BlitFormat(output->format.Value());
            format && VideoCommon::Nx2PassDump::Enabled()) {
            VideoCommon::Nx2PassDump::Flush(*rasterizer, memory_manager);
            VideoCommon::Nx2PassDump::SetLabel("upscale");
            VideoCommon::Nx2PassDump::Add({
                .address = output->Address(),
                .width = output->Width(),
                .height = output->Height(),
                .format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(*format),
                .block_height = output->block_height.Value(),
                .block_depth = output->block_depth.Value(),
                .pitch_linear = !output->IsBlockLinear(),
            });
            VideoCommon::Nx2PassDump::Flush(*rasterizer, memory_manager);
        }
        SampleTracedTargets();
    }
    if (upscale_count >= trace_start && traced_frame < trace_frames) {
        {
            std::scoped_lock lock{traced_targets_mutex};
            traced_targets.clear();
        }
        g_nx2_trace_draws_after_upscale = trace_draws;
    }
    static u32 logged{};
    if (logged++ < 4) {
        LOG_INFO(HW_GPU, "Upscale fallback {:#x} {}x{} block {}/{}/{} -> {:#x} {}x{} block {}/{}/{} levels {}: {}",
                 input->Address(), input->Width(), input->Height(), input->block_width.Value(),
                 input->block_height.Value(), input->block_depth.Value(), output->Address(),
                 output->Width(), output->Height(), output->block_width.Value(),
                 output->block_height.Value(), output->block_depth.Value(), output->max_mip_level.Value(),
                 done ? "blitted" : "not accelerated");
    }
    return done;
}

std::vector<u32> KeplerCompute::ReadNativeBank(u32 slot, u32 max_bytes) {
    const auto& bank = launch_description.const_buffer_config[slot];
    const GPUVAddr address = (GPUVAddr{bank.address_high} << 32) | bank.address_low;
    const u32 bytes = (std::min)(static_cast<u32>(bank.size.Value()), max_bytes) & ~3U;
    if (address == 0 || bytes == 0 || !memory_manager.IsFullyMappedRange(address, bytes)) {
        return {};
    }
    std::vector<u32> words(bytes / 4);
    memory_manager.ReadBlockUnsafe(address, words.data(), bytes);
    return words;
}

// Bananza's upscalers (nx2_upscale_pick.h): the input and the output are the images of the sizes
// in constant bank 0 that words of the bound banks name; the input is blitted (bilinear) to each
// output. The words found are kept per program and read again first. EDEN_NX2_UPSCALE_SCAN=0
// leaves the outputs unwritten as before; EDEN_NX2_UPSCALE_IN /
// EDEN_NX2_UPSCALE_OUT=<bank>:<offset> (hex, from EDEN_NX2_UPSCALE_DIAG) take only that word. Bank
// 0's size words are not taken as handles (EDEN_NX2_UPSCALE_HEADER=0: they are, as before). The
// first full scan whose only input-sized image a bank 0 word names teaches that word to the other
// programs (EDEN_NX2_UPSCALE_LEARN=0: not); programs that remembered an input elsewhere scan again.
// Every 10 s with blits, one line of how many each program made, over the time up to the last call.
bool KeplerCompute::UpscaleBySizes(const NativeQmdScheduler::Descriptor& qmd) {
    namespace Up = Nx2UpscalePick;
    const UpscaleOptions& options = GetUpscaleOptions();
    if (!options.scan) {
        return false;
    }
    struct Memo {
        Up::Sizes sizes;
        std::vector<Up::Location> words;
        u32 failed{};  ///< scans in a row that found no pair
        u32 skipped{}; ///< dispatches since: once 3 failed, scanned again every 60th
        u32 warnings{};
        u32 blitted{};
        u32 window_blits{}; ///< since the last summary
        bool warned{};
        bool told_ambiguous{};
    };
    static std::unordered_map<u64, Memo> memos;
    static std::optional<Up::Location> learned_input;
    static u32 last_session = ~u32{0};
    if (const u32 session = Core::g_nx2_session.load(std::memory_order_relaxed);
        session != last_session) {
        memos.clear();
        learned_input.reset();
        last_session = session;
    }
    const u64 program = regs.code_loc.Address();
    Memo& memo = memos[program];
    // The 10 s summary (written at the first dispatch after it is due, over the time up to the
    // call before: with no dispatch for a while, at 100% resolution, that time is not counted).
    {
        using Clock = std::chrono::steady_clock;
        static Clock::time_point summary_since = Clock::now();
        static Clock::time_point last_call = summary_since;
        static u32 window_calls{};
        ++window_calls;
        const auto now = Clock::now();
        if (now - summary_since >= std::chrono::seconds{10}) {
            u32 blits = 0;
            std::string programs;
            for (auto& [address, m] : memos) {
                if (m.window_blits != 0) {
                    blits += m.window_blits;
                    programs += fmt::format("{}{:#x} {}x{}: {}", programs.empty() ? "" : ", ",
                                            address, m.sizes.in_w, m.sizes.in_h, m.window_blits);
                    m.window_blits = 0;
                }
            }
            if (blits != 0) {
                LOG_INFO(HW_GPU,
                         "Tensor upscale stand-in, last {:.0f} s: {} blits in {} dispatches ({})",
                         std::chrono::duration<double>(last_call - summary_since).count(), blits,
                         window_calls - 1, programs);
            }
            summary_since = now;
            window_calls = 1;
        }
        last_call = now;
    }
    const auto bank0 = ReadNativeBank(0, 0x100);
    const auto sizes = Up::SizesFromBank0(bank0, launch_description.block_dim_x.Value(), qmd[12],
                                          qmd[13] & 0xffff);
    if (!sizes) {
        if (!memo.warned) {
            memo.warned = true;
            LOG_WARNING(HW_GPU, "Tensor upscale stand-in: program {:#x} has no input and output "
                                "sizes in constant bank 0", program);
        }
        return false;
    }
    // A full scan reads up to 8 banks of 16 KB: after 3 that found nothing, only every 60th
    // dispatch (each one is frame time the game's resolution scaling would see).
    if (memo.words.empty() && memo.failed >= 3 && ++memo.skipped % 60 != 0) {
        return false;
    }
    std::vector<Up::Candidate> candidates;
    std::unordered_map<u32, Texture::TICEntry> tics;
    const auto consider = [&](u32 slot, u32 offset, u32 word) {
        const u32 index = word & 0xfffff;
        if (word == 0 || index > regs.tic.limit) {
            return;
        }
        auto it = tics.find(index);
        if (it == tics.end()) {
            it = tics.emplace(index, GetTICEntry(index)).first;
        }
        const Texture::TICEntry& tic = it->second;
        const u32 width = tic.Width();
        const u32 height = tic.Height();
        const bool in_size = width == sizes->in_w && height == sizes->in_h;
        const bool out_size = width == sizes->out_w && height == sizes->out_h;
        if (tic.Address() == 0 || (!in_size && !out_size)) {
            return;
        }
        const auto type = tic.texture_type.Value();
        candidates.push_back({
            .slot = slot,
            .offset = offset,
            .index = index,
            .address = tic.Address(),
            .width = width,
            .height = height,
            .format = static_cast<u32>(tic.format.Value()),
            .usable = tic.IsBlockLinear() && ScannedBlitFormat(tic).has_value() &&
                      (type == Texture::TextureType::Texture2D ||
                       type == Texture::TextureType::Texture2DNoMipmap),
        });
    };
    const auto choose = [&] {
        return Up::Choose(*sizes, candidates, UpscaleFormats, options.input_at, options.output_at,
                          options.learn && !options.input_at ? learned_input : std::nullopt,
                          options.skip_header);
    };
    bool full_scan = false;
    Up::Pick chosen;
    if (memo.sizes == *sizes && !memo.words.empty()) {
        const u32 mask = launch_description.const_buffer_enable_mask.Value();
        for (const auto& [slot, offset] : memo.words) {
            const auto& bank = launch_description.const_buffer_config[slot];
            if (((mask >> slot) & 1) != 0 && offset + 4 <= bank.size.Value()) {
                const GPUVAddr address = (GPUVAddr{bank.address_high} << 32) | bank.address_low;
                consider(slot, offset, memory_manager.Read<u32>(address + offset));
            }
        }
        chosen = choose();
    }
    if (!chosen.input || chosen.output_count == 0 || chosen.Ambiguous()) {
        candidates.clear();
        const u32 mask = launch_description.const_buffer_enable_mask.Value();
        for (u32 slot = 0; slot < NumConstBuffers; ++slot) {
            if (((mask >> slot) & 1) == 0) {
                continue;
            }
            const auto words = ReadNativeBank(slot, 0x4000);
            for (u32 i = 0; i < words.size(); ++i) {
                consider(slot, i * 4, words[i]);
            }
        }
        chosen = choose();
        full_scan = true;
        memo.sizes = *sizes;
        memo.words.clear();
        if (chosen.input && chosen.output_count != 0 && !chosen.Ambiguous()) {
            memo.words.emplace_back(candidates[*chosen.input].slot, candidates[*chosen.input].offset);
        }
        for (std::size_t k = 0; k < chosen.output_count; ++k) {
            const auto& output = candidates[chosen.outputs[k]];
            memo.words.emplace_back(output.slot, output.offset);
        }
    }
    if (!chosen.input || chosen.output_count == 0 || chosen.Ambiguous()) {
        ++memo.failed;
        if (memo.warnings++ < 2) {
            if (chosen.Ambiguous()) {
                LOG_WARNING(HW_GPU,
                            "Tensor upscale stand-in: program {:#x} ({}x{} -> {}x{}): its constant "
                            "banks name {} images of the output size in the input's format, more "
                            "than {}: not blitted, it could hit another pass's image "
                            "(EDEN_NX2_UPSCALE_OUT=<bank>:<offset> picks one; "
                            "EDEN_NX2_UPSCALE_DIAG=1 lists them)",
                            program, sizes->in_w, sizes->in_h, sizes->out_w, sizes->out_h,
                            chosen.output_total, chosen.outputs.size());
            } else {
                LOG_WARNING(HW_GPU,
                            "Tensor upscale stand-in: program {:#x} ({}x{} -> {}x{}): {} images of "
                            "those sizes named in its constant banks, no input and output pair "
                            "(EDEN_NX2_UPSCALE_DIAG=1 lists them)",
                            program, sizes->in_w, sizes->in_h, sizes->out_w, sizes->out_h,
                            candidates.size());
            }
        }
        memo.words.clear();
        return false;
    }
    memo.failed = 0;
    memo.skipped = 0;
    const Up::Candidate& input = candidates[*chosen.input];
    if (const auto where = Up::Teach(chosen, candidates, full_scan, options.learn,
                                     options.input_at.has_value(), learned_input.has_value())) {
        learned_input = where;
        // Picks remembered before (by format order) see the location only in a scan.
        u32 rescans = 0;
        for (auto& [address, m] : memos) {
            if (Up::RescanAfterLearning(m.words, *where)) {
                m.words.clear();
                ++rescans;
            }
        }
        LOG_INFO(HW_GPU,
                 "Tensor upscale stand-in: input location learned: bank {} +{:#x} (program {:#x} "
                 "{}x{}); {} other program(s) scan again",
                 where->first, where->second, program, sizes->in_w, sizes->in_h, rescans);
    }
    if (full_scan && chosen.input_matches > 1 && !memo.told_ambiguous) {
        memo.told_ambiguous = true;
        const bool learned = learned_input && options.learn && !options.input_at &&
                             input.slot == learned_input->first &&
                             input.offset == learned_input->second;
        LOG_INFO(HW_GPU,
                 "Tensor upscale stand-in: program {:#x} ({}x{}): {} input-sized images, took bank "
                 "{} +{:#x} ({})",
                 program, sizes->in_w, sizes->in_h, chosen.input_matches, input.slot, input.offset,
                 learned ? "learned" : "by format");
    }
    const auto format = ScannedBlitFormat(tics.at(input.index));
    const Fermi2D::Surface source = BlitSurface(tics.at(input.index), *format);
    bool done = false;
    for (std::size_t k = 0; k < chosen.output_count; ++k) {
        const Up::Candidate& output = candidates[chosen.outputs[k]];
        const Fermi2D::Config config{
            .operation = Fermi2D::Operation::SrcCopy,
            .filter = Fermi2D::Filter::Bilinear,
            .must_accelerate = true,
            .dst_x0 = 0,
            .dst_y0 = 0,
            .dst_x1 = static_cast<s32>(output.width),
            .dst_y1 = static_cast<s32>(output.height),
            .src_x0 = 0,
            .src_y0 = 0,
            .src_x1 = static_cast<s32>(input.width),
            .src_y1 = static_cast<s32>(input.height),
        };
        done |= rasterizer->AccelerateSurfaceCopy(source, BlitSurface(tics.at(output.index), *format),
                                                  config);
    }
    memo.window_blits += done ? 1 : 0;
    if (memo.blitted++ < 3) {
        const Up::Candidate& first = candidates[chosen.outputs[0]];
        LOG_INFO(HW_GPU,
                 "Tensor upscale stand-in (EDEN_NX2_UPSCALE_SCAN): program {:#x} {}x{} -> {}x{}, "
                 "bilinear from bank {} +{:#x} ({:#x}, format {:#x}, tic {}) to {} image(s), the "
                 "first at bank {} +{:#x} ({:#x}): {}",
                 program, sizes->in_w, sizes->in_h, sizes->out_w, sizes->out_h, input.slot,
                 input.offset, input.address, input.format, input.index, chosen.output_count,
                 first.slot, first.offset, first.address, done ? "blitted" : "not accelerated");
    }
    return done;
}

// EDEN_NX2_UPSCALE_DIAG=1 (DescribeNativeResources, instead of its two lines): for the first two
// dispatches of each rejected tensor program and the 600th to the 2400th (at most six dumps a
// program, each at most 48 named images a bank), constant bank 0 word by word,
// the bound banks (those up to 0x600 bytes word by word too), every bank word that names an image
// with its size and format, the texture pool's images of the input and output sizes (first
// dispatch only), and then the next 24 draws' targets and textures ("after upscale",
// vk_rasterizer.cpp). EDEN_NX2_RT_TRACE=1 adds the colour targets drawn before.
void KeplerCompute::DescribeUpscaleInputs(const NativeQmdScheduler::Descriptor& qmd) {
    const u64 program = regs.code_loc.Address();
    static std::unordered_map<u64, u32> calls;
    const u32 call = calls[program]++;
    if (call >= 2 && (call % 600 != 0 || call / 600 > 4)) {
        return;
    }
    const auto bank0 = ReadNativeBank(0, 0x100);
    const auto sizes = Nx2UpscalePick::SizesFromBank0(bank0, launch_description.block_dim_x.Value(),
                                                      qmd[12], qmd[13] & 0xffff);
    const u32 mask = launch_description.const_buffer_enable_mask.Value();
    LOG_INFO(HW_GPU,
             "Tensor upscale diag: program {:#x} dispatch {}: grid {}x{}x{}, block {}x{}x{}, banks "
             "{:#04x}, texture pool {:#x} limit {}, {}",
             program, call, qmd[12], qmd[13] & 0xffff, qmd[14] & 0xffff,
             launch_description.block_dim_x.Value(), launch_description.block_dim_y.Value(),
             launch_description.block_dim_z.Value(), mask, regs.tic.Address(), regs.tic.limit,
             sizes ? fmt::format("{}x{} -> {}x{}", sizes->in_w, sizes->in_h, sizes->out_w,
                                 sizes->out_h)
                   : std::string{"no sizes in bank 0"});
    const auto role = [&](const Texture::TICEntry& tic) -> const char* {
        if (!sizes) {
            return "";
        }
        if (tic.Width() == sizes->in_w && tic.Height() == sizes->in_h) {
            return ", input size";
        }
        return tic.Width() == sizes->out_w && tic.Height() == sizes->out_h ? ", output size" : "";
    };
    for (u32 slot = 0; slot < NumConstBuffers; ++slot) {
        if (((mask >> slot) & 1) == 0) {
            continue;
        }
        const auto& bank = launch_description.const_buffer_config[slot];
        const auto words = ReadNativeBank(slot, 0x4000);
        LOG_INFO(HW_GPU, "  bank {} at {:#x}, {:#x} bytes{}", slot,
                 (GPUVAddr{bank.address_high} << 32) | bank.address_low, bank.size.Value(),
                 words.empty() ? " (not mapped)" : "");
        if (words.size() * 4 <= 0x600) {
            const std::span<const u32> all{words};
            for (std::size_t i = 0; i < all.size(); i += 8) {
                LOG_INFO(HW_GPU, "  bank {} +{:#05x}: {:08x}", slot, i * 4,
                         fmt::join(all.subspan(i, (std::min<std::size_t>)(8, all.size() - i)), " "));
            }
        }
        u32 named = 0;
        for (std::size_t i = 0; i < words.size() && named < 48; ++i) {
            const u32 index = words[i] & 0xfffff;
            if (words[i] == 0 || index > regs.tic.limit) {
                continue;
            }
            const auto tic = GetTICEntry(index);
            if (tic.Address() == 0 || tic.Width() < 16 || tic.Height() < 16) {
                continue;
            }
            ++named;
            LOG_INFO(HW_GPU,
                     "  bank {} +{:#x} = {:#x}: texture {} at {:#x}, {}x{}, format {:#x}, type {}, "
                     "{}{}",
                     slot, i * 4, words[i], index, tic.Address(), tic.Width(), tic.Height(),
                     static_cast<u32>(tic.format.Value()), static_cast<u32>(tic.texture_type.Value()),
                     tic.IsBlockLinear() ? "block linear" : "pitch", role(tic));
        }
    }
    if (call != 0 || !sizes) {
        return;
    }
    // The texture pool's images of the two sizes, whatever names them.
    u32 count = regs.tic.limit < 65536 ? regs.tic.limit + 1 : 65536;
    if (!memory_manager.IsFullyMappedRange(regs.tic.Address(), u64{count} * sizeof(Texture::TICEntry))) {
        count = 0;
    }
    std::vector<Texture::TICEntry> pool(count);
    if (count != 0) {
        memory_manager.ReadBlockUnsafe(regs.tic.Address(), pool.data(),
                                       pool.size() * sizeof(Texture::TICEntry));
    }
    u32 listed = 0;
    for (u32 index = 0; index < count && listed < 32; ++index) {
        const auto& tic = pool[index];
        const char* const size = role(tic);
        if (tic.Address() == 0 || size[0] == '\0') {
            continue;
        }
        ++listed;
        LOG_INFO(HW_GPU, "  texture pool {}: {:#x}, {}x{}, format {:#x}, type {}, {}{}", index,
                 tic.Address(), tic.Width(), tic.Height(), static_cast<u32>(tic.format.Value()),
                 static_cast<u32>(tic.texture_type.Value()),
                 tic.IsBlockLinear() ? "block linear" : "pitch", size);
    }
    g_nx2_trace_draws_after_upscale = 24;
}

void KeplerCompute::ProcessLaunch() {
    const GPUVAddr launch_desc_loc = regs.launch_desc_loc.Address();
    memory_manager.ReadBlockUnsafe(launch_desc_loc, &launch_description,
                                   LaunchParams::NUM_LAUNCH_PARAMETERS * sizeof(u32));
    rasterizer->DispatchCompute();
}

Texture::TICEntry KeplerCompute::GetTICEntry(u32 tic_index) const {
    const GPUVAddr tic_address_gpu{regs.tic.Address() + tic_index * sizeof(Texture::TICEntry)};

    Texture::TICEntry tic_entry;
    memory_manager.ReadBlockUnsafe(tic_address_gpu, &tic_entry, sizeof(Texture::TICEntry));
    return tic_entry;
}

Texture::TSCEntry KeplerCompute::GetTSCEntry(u32 tsc_index) const {
    const GPUVAddr tsc_address_gpu{regs.tsc.Address() + tsc_index * sizeof(Texture::TSCEntry)};

    Texture::TSCEntry tsc_entry;
    memory_manager.ReadBlockUnsafe(tsc_address_gpu, &tsc_entry, sizeof(Texture::TSCEntry));
    return tsc_entry;
}

// Split GPU thread with macros on its front half (gpu_split.h, EDEN_NX2_SPLIT=2): the front
// runs compute macros against its own copy of the native registers (which hold the last value
// written to each, on the back too) and loads and binds the compute macro code itself.
struct KeplerCompute::FrontState {
    std::shared_ptr<ResidentGrid::Handoff> pending;
    bool launched{};
    ResidentGrid::DeferredRegisters deferred;
    bool lazy_restore{};
    bool overwrite{};
    u64 next_grid{};
    ResidentGrid::Origin grid;
    ResidentGrid::TaggedRun trace;
    std::vector<TuringMacroInterpreter::Decoded> decoded;
    std::array<u32, 0x1000> registers{};
    std::optional<u32> executing_macro;
    std::vector<u32> parameters;
    bool compute_uploaded{};
    u32 bind_pointer{};
    MacroEngine* macro{}; ///< Without a native context: the one macro engine
};

KeplerCompute::FrontState& KeplerCompute::Front(VideoCommon::GpuSplit& split) {
    if (!front) [[unlikely]] {
        // Copy the back's state and take the macros over while it is idle.
        VideoCommon::Nx2Profile::CountDrain(split,
                                            VideoCommon::Nx2Profile::DrainSite::FrontCompute);
        front = std::make_unique<FrontState>();
        front->registers = native_registers;
        front->executing_macro = native_executing_macro;
        front->parameters = std::move(native_parameters);
        native_parameters.clear();
        native_executing_macro.reset();
        front->compute_uploaded = native_compute_uploaded;
        front->bind_pointer = native_bind_pointer;
        front->macro = native_macro;
        front_macros = true;
    }
    return *front;
}

void KeplerCompute::FrontApply(FrontState& fs, u32 method, u32 argument) {
    // As ProcessNativeMethod does with the macro code and bindings.
    if (method == 0x45 || method == 0x47) {
        fs.compute_uploaded = true;
    }
    // A concrete upload replaces the register without reading its previous value.
    if (method == 0x6d) {
        fs.deferred.upload.reset();
    }
    if (fs.pending && fs.launched && fs.overwrite) {
        fs.deferred.WriteDimension(method);
    }
    fs.registers[method] = argument;
    switch (method) {
    case 0x45:
        FrontMacroEngine(fs).ClearCode(argument);
        break;
    case 0x46:
        FrontMacroEngine(fs).AddCode(0, argument);
        break;
    case 0x47:
        fs.bind_pointer = argument;
        break;
    case 0x48: {
        const auto positions = FrontMacroPositions(fs);
        if (fs.bind_pointer < positions.size()) {
            positions[fs.bind_pointer++] = argument;
        } else {
            LOG_ERROR(HW_GPU, "Native compute macro bind out of bounds");
        }
        break;
    }
    default:
        break;
    }
}

MacroEngine& KeplerCompute::FrontMacroEngine(FrontState& fs) {
    if (native_context) {
        return fs.compute_uploaded ? native_context->compute_engine : native_context->engine;
    }
    return *fs.macro;
}

std::span<u32> KeplerCompute::FrontMacroPositions(FrontState& fs) {
    if (native_context) {
        return fs.compute_uploaded ? std::span<u32>{native_context->compute_positions}
                                      : std::span<u32>{native_context->positions};
    }
    return native_macro_positions;
}

void KeplerCompute::FrontCallMethod(Core::System& system, VideoCommon::GpuSplit& split,
                                    u32 method, u32 argument, bool is_last_call,
                                    const GPUVAddr* segment) {
    auto& fs = Front(split);
    if (method >= fs.registers.size()) {
        split.Method(this, method, argument, is_last_call, segment);
        return;
    }
    if (method >= 0xe00) {
        if (!fs.executing_macro) {
            if (method & 1) {
                LOG_ERROR(HW_GPU, "Native compute macro starts on argument method");
                return;
            }
            fs.executing_macro = method;
        }
        fs.parameters.push_back(argument);
        if (is_last_call) {
            FrontRunMacro(system, split, fs);
        }
        return;
    }
    if (fs.pending && ((method >= 0xd4 && method <= 0xd6) || method == 0x107)) {
        ResolveFrontGrid("direct compute", method);
    }
    FrontApply(fs, method, argument);
    split.Method(this, method, argument, is_last_call, segment);
    if (static_cast<u32>(method - 0x60) <= 0xd) {
        Tegra::FrontQmd::Get().NoteUploadMethod(split, memory_manager, this, method, argument,
                                                is_last_call);
    }
    if (method == 0x6c3) {
        FrontNoteReport(split, fs, argument);
    }
    FrontNoteLaunch(split, fs, method, argument);
}

void KeplerCompute::FrontNoteLaunch(VideoCommon::GpuSplit& split, const FrontState& fs, u32 method,
                                    u32 argument) {
    // The QMD control methods and the inline QMD (ProcessNativeMethod): without EDEN_NX2_FRONT_QMD
    // the QMD's releases are read on the back.
    if (method != 0xae && method != 0xaf && method != 0xb0 && method != 0x107) {
        return;
    }
    if (!Tegra::FrontQmd::Enabled()) {
        split.NoteComputeLaunch();
        return;
    }
    if (method == 0x107) {
        const GPUVAddr address =
            ((GPUVAddr{fs.registers[0xc6]} << 32) | fs.registers[0xc7]) << 8;
        if (!memory_manager.IsFullyMappedRange(address, 256)) {
            return;
        }
        const u32 control = fs.registers[0xa7];
        const bool launch = (control & (1U << 24)) || !(fs.registers[0xcc] & (1U << 12));
        Tegra::FrontQmd::Get().NoteInlineQmd(
            split, memory_manager, address,
            std::span<const u32, 64>{fs.registers.data() + 0xc8, 64}, launch);
        return;
    }
    if (method == 0xae || (method == 0xaf && !(argument & 2U)) ||
        (method == 0xb0 && ((argument & 15U) == 0 || (argument & 15U) == 1))) {
        return;
    }
    const GPUVAddr qmd_address = GPUVAddr{fs.registers[0xad]} << 8;
    Tegra::FrontQmd::Get().Signal(split, memory_manager, qmd_address, argument);
}

void KeplerCompute::FrontNoteReport(VideoCommon::GpuSplit& split, const FrontState& fs,
                                    u32 control) {
    // As ProcessNativeReportSemaphore writes it.
    const u32 operation = control & 3;
    if (operation != 0 && operation != 2) {
        return;
    }
    const GPUVAddr address =
        (GPUVAddr{fs.registers[0x6c0] & 0x1ffffff} << 32) | fs.registers[0x6c1];
    const auto device = memory_manager.GpuToCpuAddress(address);
    if (!device) {
        return;
    }
    // A reduction combines the payload with the word's value then.
    const bool reduction = ((control >> 3) & 1) != 0;
    split.NoteSemaphoreWrite(*device, fs.registers[0x6c2], !reduction);
    if (!reduction && ((control >> 28) & 1) == 0) {
        // 64 bits, followed by a 64-bit timestamp.
        split.NoteSemaphoreWrite(*device + 4, 0, true);
        split.NoteSemaphoreWrite(*device + 8, 0, false);
        split.NoteSemaphoreWrite(*device + 12, 0, false);
    }
}

void KeplerCompute::FrontCallMultiMethod(Core::System& system, VideoCommon::GpuSplit& split,
                                         u32 method, const u32* base_start, u32 amount,
                                         u32 methods_pending, const GPUVAddr* segment) {
    auto& fs = Front(split);
    if (method >= 0xe00 && method < fs.registers.size()) {
        for (u32 i = 0; i < amount; ++i) {
            FrontCallMethod(system, split, method, base_start[i], methods_pending - i <= 1, segment);
        }
        return;
    }
    if (fs.pending && ((method >= 0xd4 && method <= 0xd6) || method == 0x107)) {
        ResolveFrontGrid("direct compute", method);
    }
    if (method < fs.registers.size()) {
        for (u32 i = 0; i < amount; ++i) {
            FrontApply(fs, method, base_start[i]);
        }
    }
    split.MultiMethod(this, method, base_start, amount, methods_pending, segment);
    if (method == 0x6d) {
        Tegra::FrontQmd::Get().NoteUploadMulti(split, memory_manager, this, method, base_start,
                                               amount);
    } else if (method >= 0x60 && method < 0x6d) {
        for (u32 i = 0; i < amount; ++i) {
            Tegra::FrontQmd::Get().NoteUploadMethod(split, memory_manager, this, method,
                                                    base_start[i]);
        }
    }
    if (method == 0x6c3) {
        for (u32 i = 0; i < amount; ++i) {
            FrontNoteReport(split, fs, base_start[i]);
        }
    }
    for (u32 i = 0; i < amount; ++i) {
        FrontNoteLaunch(split, fs, method, base_start[i]);
    }
}

bool KeplerCompute::HandOffGrid(VideoCommon::GpuSplit& split,
                                std::shared_ptr<ResidentGrid::Handoff> grid) {
#ifdef ARCHITECTURE_x86_64
    if (!native_mode || !native_data_ram) {
        return false;
    }
    auto& fs = Front(split);
    if (fs.executing_macro || !fs.parameters.empty()) {
        return false;
    }
    const bool replace = fs.pending && fs.launched && fs.lazy_restore;
    if (!replace) {
        ResolveFrontGrid("next producer", 0xe74);
    }
    bool observed = false;
    const auto positions = FrontMacroPositions(fs);
    const u32 start = positions[0x3a % positions.size()];
    const auto& macro = FrontMacroEngine(fs);
    constexpr ResidentGrid::Dimensions axes{0, 1, 2};
    constexpr std::array<u8, 3> tags{1, 1, 1};
    ResidentGrid::RunTagged(
        macro.native_code, start, axes, tags,
        [&](u32 address) {
            observed |= replace && std::ranges::find(fs.grid.addresses, address) !=
                                       fs.grid.addresses.end();
            return std::pair{(*native_data_ram)[address], false};
        },
        [&](u32 address) {
            observed |= replace && fs.deferred.Pending(address);
            return std::pair{address < fs.registers.size() ? fs.registers[address] : 0U, false};
        },
        fs.decoded, fs.trace);
    ResidentGrid::Origin next_origin;
    if (!next_origin.Learn(1, fs.trace, axes) ||
        (replace && !ResidentGrid::CanReplace(fs.grid, next_origin, observed))) {
        // The ordinary parameter path runs the producer with real values.
        ResolveFrontGrid("producer dependency", 0xe74);
        return false;
    }
    if (replace && grid->verify) {
        // Only the previous capture is published here. Check the new store with
        // symbolic axes against the previous concrete state, never wait on grid.
        TuringMacroInterpreter reference;
        reference.dram = *native_data_ram;
        const auto& previous = fs.pending->Get().words;
        for (u32 i = 0; i < 3; ++i) {
            if (fs.deferred.ram_mask & (1U << i)) {
                reference.dram[fs.grid.addresses[i]] = previous[i];
            }
        }
        auto registers = fs.registers;
        fs.deferred.Restore(registers);
        std::vector<u32> parameters(axes.begin(), axes.end());
        const auto check = reference.Execute(
            macro.native_code, start, parameters,
            [&](u32 reg) { return reg < registers.size() ? registers[reg] : 0U; },
            [](u32, u32) { return false; });
        const bool match = check.success && check.consumed == axes.size() &&
                           std::ranges::equal(reference.data_ram_writes, fs.trace.data_ram,
                               [](const auto& actual, const auto& expected) {
                                   return actual.first == expected.address &&
                                          actual.second == expected.value;
                               });
        if (VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
            ++VideoCommon::Nx2Profile::t_data.handoff_compared;
            VideoCommon::Nx2Profile::t_data.handoff_failed += !match;
        }
        if (!match) {
            LOG_ERROR(HW_GPU, "Grid producer overwrite verification failed");
            ResolveFrontGrid("producer verification", 0xe74);
            return false;
        }
    }
    if (replace && VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
        ++VideoCommon::Nx2Profile::t_data.grid_replaced;
    }
    static const bool lazy = [] {
        const char* value = std::getenv("EDEN_NX2_GRID_LAZY");
        return !value || !*value || value[0] == '1';
    }();
    static Common::Nx2Switch::Cache<bool> overwrite_cache;
    const bool overwrite = overwrite_cache.Get([] {
        const char* value = std::getenv("EDEN_NX2_GRID_OVERWRITE");
        return VideoCommon::Nx2Stages::PipelineOption(VideoCommon::Nx2Stages::Get().fused, value);
    });
    fs.lazy_restore = lazy;
    fs.overwrite = lazy && overwrite;
    fs.deferred.ram_mask = 7;
    fs.grid = next_origin;
    fs.pending = std::move(grid);
    fs.launched = false;
    return true;
#else
    return false;
#endif
}

void KeplerCompute::ResolveFrontGrid(const char* reason, u32 method, bool shared_ram_only) {
    if (!front || !front->pending) {
        return;
    }
    auto& fs = *front;
    namespace Profile = VideoCommon::Nx2Profile;
    const bool profile = Profile::GpfifoProfileEnabled();
    const u64 start = profile ? Profile::Now() : 0;
    if (shared_ram_only && !fs.deferred.ram_mask) {
        return; // Only the RAM is shared with the 3D engine.
    }
    ResidentGrid::Result result{};
    if (fs.deferred.ram_mask) {
        result = fs.pending->Get();
        for (u32 i = 0; i < 3; ++i) {
            if (fs.deferred.ram_mask & (1U << i)) {
                (*native_data_ram)[fs.grid.addresses[i]] = result.words[i];
            }
        }
    }
    fs.deferred.Restore(fs.registers);
    fs.deferred = {};
    if (profile) {
        Profile::t_data.handoff_early += !fs.launched;
        const u64 elapsed = Profile::Now() - start;
        Profile::t_data.handoff_front_ns += elapsed;
        if (fs.launched) {
            auto& stats = Profile::t_data;
            if (!shared_ram_only && method >= 0xe00 && method < 0x1000 && !(method & 1)) {
                auto& sample = stats.restore_methods[(method - 0xe00) / 2];
                ++sample.calls;
                sample.ns += elapsed;
            }
            if (shared_ram_only) {
                stats.restore_3d_ns += elapsed;
            } else if (method == 0xe74) {
                stats.restore_producer_ns += elapsed;
            } else {
                stats.restore_compute_ns += elapsed;
            }
            static thread_local unsigned post_samples{};
            if (post_samples++ < 16) {
                LOG_INFO(HW_GPU, "Grid restore after launch by {} method={:#x}", reason, method);
            }
        }
    }
    fs.grid.Materialize(result.words, result.ticket, fs.launched);
    if (profile && !fs.launched) {
        static thread_local unsigned samples{};
        if (samples++ < 16) {
            LOG_INFO(HW_GPU, "Grid early resolve by {} method={:#x} snapshot={}", reason,
                     method, result.ticket != 0);
        }
    }
    fs.pending.reset();
}

// Only replay complete, proven moves. All real uploads and QMD writes still run in
// order on the owner. Other consumers first materialize the shared data RAM.
KeplerCompute::GridAction KeplerCompute::RunGridConsumer(
    Core::System& system, VideoCommon::GpuSplit& split, FrontState& fs, u32 method, u32 start,
    MacroEngine& macro) {
    const bool after_launch = fs.launched && fs.overwrite;
    if ((fs.launched && !fs.lazy_restore) || (method == 0xe74 && !after_launch) ||
        fs.next_grid) {
        return GridAction::Resolve;
    }
    bool read_grid = false;
    bool unknown_register = false;
    ResidentGrid::RunTagged(
        macro.native_code, start, fs.parameters, {},
        [&](u32 address) -> std::pair<u32, bool> {
            for (u32 i = 0; i < 3; ++i) {
                if ((fs.deferred.ram_mask & (1U << i)) && fs.grid.addresses[i] == address) {
                    read_grid = true;
                    return {i, true};
                }
            }
            return {(*native_data_ram)[address], false};
        },
        [&](u32 address) {
            unknown_register |= fs.deferred.Pending(address);
            return std::pair{address < fs.registers.size() ? fs.registers[address] : 0U, false};
        },
        fs.decoded, fs.trace);
    const bool launch = method == 0xe76;
    const bool intervening = fs.launched || (!launch && method != 0xe7a);
    const bool supported = [&] {
        if (after_launch) {
            return ResidentGrid::CanRunAfterLaunch(fs.trace, read_grid, fs.deferred.dimension_mask);
        }
        if (intervening) {
            return ResidentGrid::Independent(fs.grid, fs.trace, read_grid);
        }
        return launch ? ResidentGrid::IsLaunch(fs.grid, fs.trace) : ResidentGrid::IsUpload(fs.trace);
    }();
    const bool unused_args = ResidentGrid::CanLeaveArguments(
        fs.trace, fs.parameters.size(), after_launch, read_grid || unknown_register);
    if (unknown_register || !supported ||
        (!unused_args && fs.trace.consumed != fs.parameters.size())) {
        if (VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
            static thread_local unsigned samples{};
            if (samples++ < 8) {
                LOG_INFO(HW_GPU, "Grid fallback method={:#x} status={} consumed={}/{} emits={} "
                                 "RAM writes={} unknown register={} grid read={} reason={}", method,
                         static_cast<int>(fs.trace.status), fs.trace.consumed, fs.parameters.size(),
                         fs.trace.emits.size(), fs.trace.data_ram.size(), unknown_register, read_grid,
                         fs.trace.why);
            }
        }
        return GridAction::Resolve;
    }
    namespace Profile = VideoCommon::Nx2Profile;
    if (fs.pending->verify) {
        // Verification deliberately waits on A. Execute the original macro on a
        // private copy of the concrete registers and RAM before publishing any writes.
        const auto& words = fs.pending->Get().words;
        TuringMacroInterpreter reference;
        reference.dram = *native_data_ram;
        for (u32 i = 0; i < 3; ++i) {
            if (fs.deferred.ram_mask & (1U << i)) {
                reference.dram[fs.grid.addresses[i]] = words[i];
            }
        }
        auto registers = fs.registers;
        fs.deferred.Restore(registers);
        auto parameters = fs.parameters;
        size_t emitted = 0;
        const auto result = reference.Execute(
            macro.native_code, start, parameters,
            [&](u32 reg) { return reg < registers.size() ? registers[reg] : 0U; },
            [&](u32 address, u32 value) {
                if (emitted >= fs.trace.emits.size() || address >= registers.size()) {
                    return false;
                }
                const auto& out = fs.trace.emits[emitted++];
                registers[address] = value;
                return out.address == address && value == (out.tagged ? words[out.value] : out.value);
            });
        const bool match = result.success && result.consumed == fs.trace.consumed &&
                           emitted == fs.trace.emits.size() &&
                           std::ranges::equal(reference.data_ram_writes, fs.trace.data_ram,
                               [](const auto& actual, const auto& expected) {
                                   return actual.first == expected.address &&
                                          actual.second == expected.value && !expected.tagged;
                               });
        if (Profile::GpfifoProfileEnabled()) {
            ++Profile::t_data.handoff_compared;
            Profile::t_data.handoff_failed += !match;
        }
        if (!match) {
            LOG_ERROR(HW_GPU, "Grid macro verification failed for {:#x}", method);
            return GridAction::Resolve;
        }
    }
    if (intervening) {
        if (Profile::GpfifoProfileEnabled()) {
            ++Profile::t_data.handoff_independent;
            Profile::t_data.grid_unused_args += unused_args;
        }
        return GridAction::Independent;
    }
    if (Profile::GpfifoProfileEnabled()) {
        if (launch) {
            ++Profile::t_data.handoff_launch;
        } else {
            ++Profile::t_data.handoff_upload;
        }
    }
    // Resolve before parking C, so a late copy cannot hold up the record stage.
    if (!fs.pending->resident_ticket && (!launch || fs.deferred.upload != fs.pending)) {
        split.DeferFunction([pending = fs.pending] { pending->Get(); });
    }
    split.DeferFunctionTo<VideoCommon::DeferTarget::Join>(
        [this, host = &system, pending = fs.pending, writes = fs.trace.emits, launch] {
            const u64 ticket = pending->Ticket();
            const bool resident = ticket && pending->resident_ticket;
            GPUVAddr base = 0;
            for (size_t i = 0; i < writes.size(); ++i) {
                const auto& out = writes[i];
                if (resident && out.tagged) {
                    if (launch) {
                        // IsLaunch proves all three registers are replaced before the commit.
                        back_grid = pending;
                        back_grid_mask = 7;
                        continue;
                    }
                    if (ResidentGrid::ContiguousUpload(std::span{writes}.subspan(i))) {
                        const GPUVAddr addr = upload_state.PendingGridAddress();
                        const auto* expected = pending->verify ? pending->Get().words.data() : nullptr;
                        if (addr && rasterizer->WriteGrid(addr, ticket, expected)) {
                            upload_address = current_dma_segment;
                            upload_dirty = current_dirty = false;
                            upload_state.CommitGridUpload();
                            i += 2;
                            continue;
                        }
                    }
                }
                const u32 word = out.tagged ? pending->Get().words[out.value] : out.value;
                if (out.tagged && !launch) {
                    const GPUVAddr addr = upload_state.NextLinearWord();
                    if (out.value == 0) {
                        base = addr;
                    } else if (addr != base + out.value * sizeof(u32)) {
                        base = 0;
                    }
                }
                if (out.address == 0x107) {
                    tracking_grid = true;
                    dispatch_ticket = ticket;
                    SCOPE_EXIT {
                        deferred_dispatch = false;
                        dispatch_ticket = 0;
                        tracking_grid = false;
                    };
                    CallMethod(*host, out.address, word, true);
                } else {
                    CallMethod(*host, out.address, word, true);
                }
            }
            if (!launch) {
                grid_upload = base;
                upload_ticket = ticket;
            }
        });
    for (const auto& out : fs.trace.emits) {
        if (!out.tagged) {
            FrontApply(fs, out.address, out.value);
        }
        if (out.address == 0x6d && out.tagged) {
            fs.deferred.upload = fs.pending;
            fs.deferred.axis = out.value;
        }
        if (out.address >= 0x60 && out.address <= 0x6d) {
            FrontQmd::Get().NoteUploadMethod(split, memory_manager, this, out.address,
                                             out.value, false, out.tagged);
        }
        // The front scheduler examines dependencies and releases only. Grid
        // dimensions are consumed by the back from the real inline descriptor.
        FrontNoteLaunch(split, fs, out.address, out.value);
    }
    if (launch) {
        fs.deferred.dimensions = fs.pending;
        fs.deferred.dimension_mask = 7;
        fs.grid.ticket = 0;
    }
    fs.launched = launch;
    return GridAction::Replayed;
}

void KeplerCompute::FrontGridSnapshot(VideoCommon::GpuSplit& split, u64 ticket) {
    auto& fs = Front(split);
    if (!fs.executing_macro && fs.parameters.empty()) {
        fs.next_grid = ticket;
    }
}

void KeplerCompute::FrontRunMacro(Core::System& system, VideoCommon::GpuSplit& split,
                                  FrontState& fs) {
#ifdef ARCHITECTURE_x86_64
    const auto positions = FrontMacroPositions(fs);
    const u32 method = *fs.executing_macro;
    const u32 start = positions[((method - 0xe00) / 2) % positions.size()];
    fs.executing_macro.reset();
    auto& macro = FrontMacroEngine(fs);
    if (native_data_ram) {
        macro.native_interpreter.active_dram = native_data_ram;
    }
    VideoCommon::Nx2Profile::Scope profile_scope{VideoCommon::Nx2Profile::Zone::Macro};
    if (!macro.native_jit) {
        macro.native_jit = std::make_shared<TuringMacroJit>();
    }
    if (fs.pending) {
        switch (RunGridConsumer(system, split, fs, method, start, macro)) {
        case GridAction::Replayed:
            fs.parameters.clear();
            return;
        case GridAction::Independent:
            break; // Run the normal JIT with the grid still pending.
        case GridAction::Resolve:
            ResolveFrontGrid("compute macro", method);
            break;
        }
    }
    u64 dispatch = 0;
    const auto snapshot = std::exchange(fs.next_grid, u64{0});
    if (method == 0xe74) {
        fs.grid.ticket = 0;
    }
    // Keep tags out of shared data RAM, guest uploads and the QMD scheduler.
    // Follow only the NVN store, constant upload and inline launch sequence.
    const bool producer = snapshot && method == 0xe74 && fs.parameters.size() == 3;
    if (native_data_ram && (producer || (fs.grid.ticket && (method == 0xe76 || method == 0xe7a)))) {
        namespace Profile = VideoCommon::Nx2Profile;
        const std::array<u32, 3> axes{0, 1, 2};
        const std::array<u8, 3> tags{1, 1, 1};
        ResidentGrid::RunTagged(
            macro.native_code, start,
            producer ? std::span<const u32>{axes} : std::span<const u32>{fs.parameters},
            producer ? std::span<const u8>{tags} : std::span<const u8>{},
            [&](u32 address) { return fs.grid.Read(address, (*native_data_ram)[address]); },
            [&fs](u32 address) {
                return std::pair{address < fs.registers.size() ? fs.registers[address] : 0U, false};
            },
            fs.decoded, fs.trace);
        if (producer) {
            const bool learned = fs.grid.Learn(snapshot, fs.trace, fs.parameters);
            if (Profile::GpfifoProfileEnabled()) {
                auto& stats = Profile::t_data;
                ++stats.grid_producers;
                stats.grid_learned += learned;
            }
        } else if (method == 0xe76) {
            if (fs.grid.CanDispatch(fs.trace)) {
                dispatch = fs.grid.ticket;
                if (Profile::GpfifoProfileEnabled()) {
                    ++Profile::t_data.grid_launches;
                }
            }
            fs.grid.ticket = 0;
        } else if (Profile::GpfifoProfileEnabled()) {
            for (const auto& out : fs.trace.emits) {
                Profile::t_data.grid_upload_words += out.tagged && out.address == 0x6d;
            }
        }
    }
    macro.native_jit->Prepare(macro.native_code, macro.native_code_generation);
    const auto result = macro.native_jit->Execute(
        start, fs.parameters, std::span<u32>{*macro.native_interpreter.active_dram},
        [&fs](u32 address) {
            return address < fs.registers.size() ? fs.registers[address] : 0U;
        },
        [&](u32 address, u32 value) {
            if (address >= 0xe00) {
                return false;
            }
            FrontApply(fs, address, value);
            if (address == 0x107 && dispatch) {
                split.DeferTo<VideoCommon::DeferTarget::Join>(
                    [this, host = &system, ticket = std::exchange(dispatch, u64{0}), value] {
                        tracking_grid = true;
                        dispatch_ticket = ticket;
                        SCOPE_EXIT { dispatch_ticket = 0; tracking_grid = false; };
                        CallMethod(*host, 0x107, value, true);
                    });
            } else {
                split.MacroWrite(this, address, value);
            }
            if (static_cast<u32>(address - 0x60) <= 0xd) {
                Tegra::FrontQmd::Get().NoteUploadMethod(split, memory_manager, this, address,
                                                        value, false);
            }
            if (address == 0x6c3) {
                FrontNoteReport(split, fs, value);
            }
            FrontNoteLaunch(split, fs, address, value);
            return true;
        });
    if (result.success && fs.pending && fs.launched && fs.overwrite) {
        const u32 prior_mask = fs.deferred.ram_mask;
        fs.deferred.RetireStores(fs.grid, fs.trace);
        if (prior_mask && !fs.deferred.ram_mask && VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
            ++VideoCommon::Nx2Profile::t_data.grid_ram_overwritten;
        }
        if (!fs.deferred.ram_mask && !fs.deferred.dimensions && !fs.deferred.upload) {
            fs.pending.reset();
            if (VideoCommon::Nx2Profile::GpfifoProfileEnabled()) {
                ++VideoCommon::Nx2Profile::t_data.grid_fully_overwritten;
            }
        }
    }
    if (!result.success) {
        macro.native_execution_failed = true;
        LOG_ERROR(HW_GPU, "Native MME (JIT, split front) failed: compute start={:#x}, consumed={}, error={}",
                  start, result.consumed, result.error);
    }
#else
    fs.executing_macro.reset();
#endif
    fs.parameters.clear();
}

} // namespace Tegra::Engines
