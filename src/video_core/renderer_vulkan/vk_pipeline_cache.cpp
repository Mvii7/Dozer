// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2019 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <bit>
#include <numeric>
#include "common/cityhash.h"
#include "common/nx2_switch.h"
#include "common/scope_exit.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/thread_worker.h"
#include "core/core.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/ir_opt/nx2_root.h"
#include "shader_recompiler/frontend/ir/attribute.h"
#include "shader_recompiler/program_header.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/pipeline_helper.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/renderer_vulkan/pipeline_stats.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_reuse.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/shader_cache.h"
#include "video_core/shader_environment.h"
#include "video_core/shader_notify.h"
#include "video_core/surface.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/gpu_logging/gpu_logging.h"

#ifdef __ANDROID__
#include "../../android/app/src/main/jni/android_settings.h"
#endif

namespace Vulkan {

namespace {
using Shader::Backend::SPIRV::EmitSPIRV;
using Shader::Maxwell::ConvertLegacyToGeneric;
using Shader::Maxwell::GenerateGeometryPassthrough;
using Shader::Maxwell::MergeDualVertexPrograms;
using Shader::Maxwell::TranslateProgram;

// EDEN_NX2_ROOT_DIAG (shader_recompiler/ir_opt/nx2_root.h): after a VertexB or Fragment stage is
// translated, what BlitConstantsPass found in its bank 17 reads. The first 20 programs reading a
// root table (past the blit block, or only words the blit leaves zero) or reading bank 17 at a
// register offset are logged by hash; a count of each kind at powers of two.
void LogBank17Reads(u64 hash, size_t stage) {
    namespace Nx2Root = Shader::Optimization::Nx2Root;
    const Nx2Root::Reads reads = std::exchange(Nx2Root::LastReads(), Nx2Root::Reads{});
    if (reads.immediate == 0 && reads.indirect == 0) {
        return;
    }
    static std::mutex mutex;
    static u32 logged{};
    static u64 blit{};
    static u64 table{};
    static u64 indirect{};
    std::scoped_lock lock{mutex};
    const bool reads_table = reads.ReadsTable();
    ++(reads_table ? table : (reads.immediate != 0 ? blit : indirect));
    if ((reads_table || reads.indirect != 0) && logged < 20) {
        ++logged;
        std::string offsets;
        for (u32 i = 0; i < reads.offset_count; ++i) {
            offsets += fmt::format("{}{:#x}", offsets.empty() ? " (" : " ", reads.offsets[i]);
        }
        if (!offsets.empty()) {
            offsets += ")";
        }
        const char* const kind = reads.outside != 0 ? "past the blit block"
                                 : reads_table      ? "only where the blit block is zero"
                                                    : "at a register offset";
        LOG_INFO(Render_Vulkan,
                 "nx2 root diag: shader {:016x} (stage {}) reads bank 17 {}: {} reads, {} past the "
                 "blit block{}, {} of words the blit makes nonzero, {} at a register offset{}",
                 hash, stage, kind, reads.immediate, reads.outside, offsets, reads.nonzero,
                 reads.indirect,
                 Nx2Root::TablesEnabled() && reads_table ? "; kept (EDEN_NX2_ROOT_TABLES)" : "");
    }
    const u64 total = blit + table + indirect;
    if ((total & (total - 1)) == 0) {
        LOG_INFO(Render_Vulkan,
                 "nx2 root diag: {} programs read bank 17: {} the blit block, {} a root table, {} "
                 "only at a register offset",
                 total, blit, table, indirect);
    }
}

using VideoCommon::ComputeEnvironment;
using VideoCommon::FileEnvironment;
using VideoCommon::GenericEnvironment;
using VideoCommon::GraphicsEnvironment;

// The disk cache stores lowered native code, so lowering changes need a new version. Ours count
// from 1000 + upstream's: 2.5.0's 19 is another file layout and must never be read here.
constexpr u32 CACHE_VERSION = 1034;
constexpr size_t VULKAN_CACHE_FLUSH_PIPELINES = 128;
constexpr size_t VULKAN_CACHE_FLUSH_MIN_SECONDS = 30;
constexpr std::array<char, 8> VULKAN_CACHE_MAGIC_NUMBER{'y', 'u', 'z', 'u', 'v', 'k', 'c', 'h'};

template <typename Container>
auto MakeSpan(Container& container) {
    return std::span(container.data(), container.size());
}

Shader::OutputTopology MaxwellToOutputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::OutputTopology::PointList;
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::OutputTopology::LineStrip;
    default:
        return Shader::OutputTopology::TriangleStrip;
    }
}

Shader::CompareFunction MaxwellToCompareFunction(Maxwell::ComparisonOp comparison) {
    switch (comparison) {
    case Maxwell::ComparisonOp::Never_D3D:
    case Maxwell::ComparisonOp::Never_GL:
        return Shader::CompareFunction::Never;
    case Maxwell::ComparisonOp::Less_D3D:
    case Maxwell::ComparisonOp::Less_GL:
        return Shader::CompareFunction::Less;
    case Maxwell::ComparisonOp::Equal_D3D:
    case Maxwell::ComparisonOp::Equal_GL:
        return Shader::CompareFunction::Equal;
    case Maxwell::ComparisonOp::LessEqual_D3D:
    case Maxwell::ComparisonOp::LessEqual_GL:
        return Shader::CompareFunction::LessThanEqual;
    case Maxwell::ComparisonOp::Greater_D3D:
    case Maxwell::ComparisonOp::Greater_GL:
        return Shader::CompareFunction::Greater;
    case Maxwell::ComparisonOp::NotEqual_D3D:
    case Maxwell::ComparisonOp::NotEqual_GL:
        return Shader::CompareFunction::NotEqual;
    case Maxwell::ComparisonOp::GreaterEqual_D3D:
    case Maxwell::ComparisonOp::GreaterEqual_GL:
        return Shader::CompareFunction::GreaterThanEqual;
    case Maxwell::ComparisonOp::Always_D3D:
    case Maxwell::ComparisonOp::Always_GL:
        return Shader::CompareFunction::Always;
    }
    UNIMPLEMENTED_MSG("Unimplemented comparison op={}", comparison);
    return {};
}

Shader::AttributeType CastAttributeType(const FixedPipelineState::VertexAttribute& attr) {
    if (attr.enabled == 0) {
        return Shader::AttributeType::Disabled;
    }
    switch (attr.Type()) {
    case Maxwell::VertexAttribute::Type::UnusedEnumDoNotUseBecauseItWillGoAway:
        ASSERT_MSG(false, "Invalid vertex attribute type!");
        return Shader::AttributeType::Disabled;
    case Maxwell::VertexAttribute::Type::SNorm:
    case Maxwell::VertexAttribute::Type::UNorm:
    case Maxwell::VertexAttribute::Type::Float:
        return Shader::AttributeType::Float;
    case Maxwell::VertexAttribute::Type::SInt:
        return Shader::AttributeType::SignedInt;
    case Maxwell::VertexAttribute::Type::UInt:
        return Shader::AttributeType::UnsignedInt;
    case Maxwell::VertexAttribute::Type::UScaled:
        return Shader::AttributeType::UnsignedScaled;
    case Maxwell::VertexAttribute::Type::SScaled:
        return Shader::AttributeType::SignedScaled;
    }
    return Shader::AttributeType::Float;
}

Shader::AttributeType AttributeType(const FixedPipelineState& state, size_t index) {
    switch (state.DynamicAttributeType(index)) {
    case 0:
        return Shader::AttributeType::Disabled;
    case 1:
        return Shader::AttributeType::Float;
    case 2:
        return Shader::AttributeType::SignedInt;
    case 3:
        return Shader::AttributeType::UnsignedInt;
    }
    return Shader::AttributeType::Disabled;
}

Shader::InputTopology MaxwellToInputTopology(Maxwell::PrimitiveTopology topology) {
    switch (topology) {
    case Maxwell::PrimitiveTopology::Points:
        return Shader::InputTopology::Points;
    case Maxwell::PrimitiveTopology::Lines:
    case Maxwell::PrimitiveTopology::LineLoop:
    case Maxwell::PrimitiveTopology::LineStrip:
        return Shader::InputTopology::Lines;
    case Maxwell::PrimitiveTopology::Triangles:
    case Maxwell::PrimitiveTopology::TriangleStrip:
    case Maxwell::PrimitiveTopology::TriangleFan:
    case Maxwell::PrimitiveTopology::Quads:
    case Maxwell::PrimitiveTopology::QuadStrip:
    case Maxwell::PrimitiveTopology::Polygon:
    case Maxwell::PrimitiveTopology::Patches:
        return Shader::InputTopology::Triangles;
    case Maxwell::PrimitiveTopology::LinesAdjacency:
    case Maxwell::PrimitiveTopology::LineStripAdjacency:
        return Shader::InputTopology::LinesAdjacency;
    case Maxwell::PrimitiveTopology::TrianglesAdjacency:
    case Maxwell::PrimitiveTopology::TriangleStripAdjacency:
        return Shader::InputTopology::TrianglesAdjacency;
    }
    return {};
}

Shader::TessPrimitive MaxwellToTessPrimitive(u32 raw) {
    switch (static_cast<Maxwell::Tessellation::DomainType>(raw)) {
    case Maxwell::Tessellation::DomainType::Isolines:
        return Shader::TessPrimitive::Isolines;
    case Maxwell::Tessellation::DomainType::Triangles:
        return Shader::TessPrimitive::Triangles;
    case Maxwell::Tessellation::DomainType::Quads:
        return Shader::TessPrimitive::Quads;
    }
    ASSERT(false);
    return Shader::TessPrimitive::Triangles;
}

Shader::TessSpacing MaxwellToTessSpacing(u32 raw) {
    switch (static_cast<Maxwell::Tessellation::Spacing>(raw)) {
    case Maxwell::Tessellation::Spacing::Integer:
        return Shader::TessSpacing::Equal;
    case Maxwell::Tessellation::Spacing::FractionalOdd:
        return Shader::TessSpacing::FractionalOdd;
    case Maxwell::Tessellation::Spacing::FractionalEven:
        return Shader::TessSpacing::FractionalEven;
    }
    ASSERT(false);
    return Shader::TessSpacing::Equal;
}

Shader::AttributeType ColorOutputType(u8 render_target_format) {
    const auto format = static_cast<Tegra::RenderTargetFormat>(render_target_format);
    const auto pixel_format = VideoCore::Surface::PixelFormatFromRenderTargetFormat(format);
    if (!VideoCore::Surface::IsPixelFormatInteger(pixel_format)) {
        return Shader::AttributeType::Float;
    }
    return VideoCore::Surface::IsPixelFormatSignedInteger(pixel_format)
               ? Shader::AttributeType::SignedInt
               : Shader::AttributeType::UnsignedInt;
}

// What translation and SPIR-V emission read of a pipeline key, plus the settings they read
// (see vk_shader_reuse.h). MakeRuntimeInfo and the layer passthrough only get this key, so
// nothing they use can be left out of it. A field is only filled when a stage of the pipeline
// reads it: pipelines differing in state their shaders ignore then share the shaders.
ShaderTranslationKey MakeShaderTranslationKey(const GraphicsPipelineCacheKey& pipeline_key,
                                              const Device& device) {
    const FixedPipelineState& state{pipeline_key.state};
    const bool has_tessellation_eval{pipeline_key.unique_hashes[3] != 0};
    const bool has_geometry{pipeline_key.unique_hashes[4] != 0};
    const bool has_fragment{pipeline_key.unique_hashes[5] != 0};

    ShaderTranslationKey key{};
    key.unique_hashes = pipeline_key.unique_hashes;
    key.input_topology = MaxwellToInputTopology(state.topology);
    key.passthrough_topology = MaxwellToOutputTopology(state.topology);
    key.convert_depth_mode = state.ndc_minus_one_to_one != 0;
    key.force_early_z = state.early_z != 0;
    key.y_negate = state.y_negate != 0;

    if (state.dynamic_vertex_input) {
        for (size_t index = 0; index < Maxwell::NumVertexAttributes; ++index) {
            key.generic_input_types[index] = AttributeType(state, index);
        }
    } else {
        std::ranges::transform(state.attributes, key.generic_input_types.begin(),
                               &CastAttributeType);
    }
    // A fixed point size is written by the last vertex stage when points are drawn, and by a
    // geometry stage that outputs points (a generated passthrough one outputs what is drawn).
    if (key.input_topology == Shader::InputTopology::Points || has_geometry) {
        key.point_size = state.point_size;
    }
    if (state.xfb_enabled) {
        if (device.IsExtTransformFeedbackSupported()) {
            key.xfb_enabled = true;
            key.xfb_state = state.xfb_state;
        } else {
            LOG_WARNING(Render_Vulkan, "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring XFB decorations");
        }
    }
    if (has_tessellation_eval) {
        key.tess_clockwise = state.tessellation_clockwise != 0;
        key.tess_primitive = MaxwellToTessPrimitive(state.tessellation_primitive.Value());
        key.tess_spacing = MaxwellToTessSpacing(state.tessellation_spacing);
    }
    if (has_fragment) {
        key.alpha_test_func = MaxwellToCompareFunction(
            state.UnpackComparisonOp(state.alpha_test_func.Value()));
        key.alpha_test_reference = state.alpha_test_ref;
        key.dual_source_blend = state.attachment0_dual_source_blend != 0;
        if (device.IsMoltenVK()) {
            std::ranges::transform(state.color_formats, key.color_output_types.begin(),
                                   &ColorOutputType);
        }
    }

    const auto& resolution{Settings::values.resolution_info};
    key.resolution_up_scale = resolution.up_scale;
    key.resolution_down_shift = resolution.down_shift;
    key.rescaling_active = resolution.active;
    key.renderer_debug = Settings::values.renderer_debug.GetValue();
    key.disable_shader_loop_safety_checks =
        Settings::values.disable_shader_loop_safety_checks.GetValue();
    key.fix_bloom_effects = Settings::values.fix_bloom_effects.GetValue();
    return key;
}

void SetTransformFeedback(Shader::RuntimeInfo& info, const ShaderTranslationKey& key) {
    if (key.xfb_enabled) {
        auto [varyings, count] = VideoCommon::MakeTransformFeedbackVaryings(key.xfb_state);
        info.xfb_varyings = varyings;
        info.xfb_count = count;
    }
}

// Switch 2 geometry shaders may write all 32 generic outputs next to Position and Layer: 133
// components where Vulkan devices allow 128 (maxGeometryOutputComponents). AMD's Windows driver
// closed the emulator compiling such a shader. Drop the outputs the fragment shader never reads;
// skipped where it can't tell (legacy, indexed, XFB) and for passthrough shaders the host runs
// natively.
void PruneUnreadGeometryOutputs(Shader::IR::Program& geometry, const Shader::IR::Program& fragment,
                                const ShaderTranslationKey& key, bool native_passthrough) {
    const Shader::Info& fs{fragment.info};
    Shader::VaryingState& stores{geometry.info.stores};
    if (fragment.stage != Shader::Stage::Fragment || key.xfb_enabled ||
        (geometry.is_geometry_passthrough && native_passthrough) || fs.loads_indexed_attributes ||
        fs.loads.Legacy() || stores.Legacy()) {
        return;
    }
    for (size_t index = 0; index < Shader::IR::NUM_GENERICS; ++index) {
        if (!fs.loads.Generic(index)) {
            for (size_t element = 0; element < 4; ++element) {
                stores.Set(Shader::IR::Attribute::Generic0X + index * 4 + element, false);
            }
        }
    }
}

Shader::RuntimeInfo MakeRuntimeInfo(std::span<const Shader::IR::Program> programs,
                                    const ShaderTranslationKey& key,
                                    const Shader::IR::Program& program,
                                    const Shader::IR::Program* previous_program) {
    Shader::RuntimeInfo info;
    if (previous_program) {
        info.previous_stage_stores = previous_program->info.stores;
        info.previous_stage_legacy_stores_mapping = previous_program->info.legacy_stores_mapping;
        if (previous_program->is_geometry_passthrough) {
            info.previous_stage_stores.mask |= previous_program->info.passthrough.mask;
        }
        if (previous_program->stage == Shader::Stage::Mesh) {
            for (const u32 line : previous_program->mesh.primitive_lines) {
                const auto attribute{static_cast<Shader::IR::Attribute>(line)};
                if (Shader::IR::IsGeneric(attribute)) {
                    info.per_primitive_generics.set(Shader::IR::GenericAttributeIndex(attribute));
                }
            }
        }
    } else {
        info.previous_stage_stores.mask.set();
    }
    const Shader::Stage stage{program.stage};
    const bool has_geometry{key.unique_hashes[4] != 0 && !programs[4].is_geometry_passthrough};
    const float point_size{std::bit_cast<float>(key.point_size)};
    switch (stage) {
    case Shader::Stage::VertexB:
        if (!has_geometry) {
            if (key.input_topology == Shader::InputTopology::Points) {
                info.fixed_state_point_size = point_size;
            }
            SetTransformFeedback(info, key);
            info.convert_depth_mode = key.convert_depth_mode;
        }
        info.generic_input_types = key.generic_input_types;
        break;
    case Shader::Stage::TessellationEval:
        info.tess_clockwise = key.tess_clockwise;
        info.tess_primitive = key.tess_primitive;
        info.tess_spacing = key.tess_spacing;
        break;
    case Shader::Stage::Mesh:
        info.convert_depth_mode = key.convert_depth_mode;
        info.mesh_has_task = previous_program != nullptr &&
                             previous_program->stage == Shader::Stage::Task;
        if (program.mesh.topology == 0 && point_size > 0.0f) {
            info.fixed_state_point_size = point_size;
        }
        break;
    case Shader::Stage::Geometry:
        if (program.output_topology == Shader::OutputTopology::PointList) {
            info.fixed_state_point_size = point_size;
        }
        SetTransformFeedback(info, key);
        info.convert_depth_mode = key.convert_depth_mode;
        break;
    case Shader::Stage::Fragment:
        info.alpha_test_func = key.alpha_test_func;
        info.alpha_test_reference = std::bit_cast<float>(key.alpha_test_reference);
        info.dual_source_blend = key.dual_source_blend;
        info.color_output_types = key.color_output_types;
        break;
    default:
        break;
    }
    info.input_topology = key.input_topology;
    info.force_early_z = key.force_early_z;
    info.y_negate = key.y_negate;
    return info;
}

// EDEN_NX2_SHADER_REUSE=0: translate every graphics pipeline's shaders, as before (for A/B
// tests). Otherwise pipelines reuse the shaders of an earlier one when they fit (vk_shader_reuse.h).
bool IsShaderReuseAllowed() {
    const char* const value = std::getenv("EDEN_NX2_SHADER_REUSE");
    return value == nullptr || value[0] != '0';
}

size_t GetTotalPipelineWorkers() {
    const size_t max_core_threads =
        std::max<size_t>(static_cast<size_t>(std::thread::hardware_concurrency()), 2ULL) - 1ULL;
#ifdef __ANDROID__
    const int configured = AndroidSettings::values.pipeline_worker_count.GetValue();
    const int clamped = std::clamp(configured, 2, 8);
    const size_t desired = static_cast<size_t>(clamped);
    if (desired == 0) {
        return 1ULL;
    }
    return std::min(max_core_threads, desired);
#else
    return max_core_threads;
#endif
}

// EDEN_NX2_ASYNC_TRANSLATION=0: translate every graphics pipeline on the GPU thread, as before
// (for A/B tests). Otherwise, with asynchronous shaders on, native graphics pipelines are
// translated on worker threads.
bool IsAsyncTranslationAllowed() {
    const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_ASYNC_TRANSLATION");
    return value == nullptr || value[0] != '0';
}

// EDEN_NX2_ASYNC_TRANSLATION_WAIT_MS=<milliseconds>: how long the GPU thread waits for a
// pipeline it just queued before skipping the draw. Default 3; 0 never waits.
std::chrono::microseconds GetTranslationWaitBudget() {
    constexpr double DefaultMilliseconds = 3.0;
    const char* const value = std::getenv("EDEN_NX2_ASYNC_TRANSLATION_WAIT_MS");
    const double milliseconds = value != nullptr ? std::strtod(value, nullptr) : DefaultMilliseconds;
    if (!(milliseconds > 0.0)) {
        return std::chrono::microseconds{0};
    }
    return std::chrono::microseconds{static_cast<s64>(milliseconds * 1000.0)};
}

// EDEN_NX2_ASYNC_SKIP: what a native (Switch 2) draw does when its pipeline is still compiling.
// Unset: waits for it within a per-frame budget, then is skipped. =0 waits in full (before 0.1.7);
// =1 is skipped at once (Selevet 8b076b167f).
PipelineCache::NativeDrawWait GetNativeDrawWait() {
    const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_ASYNC_SKIP");
    if (value != nullptr && value[0] == '0') {
        return PipelineCache::NativeDrawWait::Full;
    }
    if (value != nullptr && value[0] == '1') {
        return PipelineCache::NativeDrawWait::Skip;
    }
    return PipelineCache::NativeDrawWait::Bounded;
}

// EDEN_NX2_ASYNC_DRAW_WAIT_MS=<milliseconds>: how long native draws may wait in all, per frame,
// for pipelines still compiling (translation waits included). Default 8.
std::chrono::microseconds GetNativeDrawWaitBudget() {
    constexpr double DefaultMilliseconds = 8.0;
    const char* const value = std::getenv("EDEN_NX2_ASYNC_DRAW_WAIT_MS");
    const double milliseconds = value != nullptr ? std::strtod(value, nullptr) : DefaultMilliseconds;
    if (!(milliseconds > 0.0)) {
        return std::chrono::microseconds{0};
    }
    return std::chrono::microseconds{static_cast<s64>(milliseconds * 1000.0)};
}

// EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE=1: draws that CanSkipNativeDraw rejects wait for their pipeline,
// and compute dispatches skipped for over 2 s wait for theirs, instead of being skipped. Off by
// default: these waits stall the GPU thread while new pipelines compile.
bool WaitsForUnskippablePipelines() {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] {
        const char* const value = Common::Nx2Switch::GetEnv("EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE");
        return value != nullptr && value[0] == '1';
    });
}

// EDEN_NX2_ASYNC_SKIP_COMPUTE=1 (off by default): a dispatch with an output the GPU has not written
// yet is skipped too, once the wait budget is spent, while its pipeline compiles. Otherwise the
// render thread waits for the driver: 3-4 s at once in Hyrule Warriors: Age of Imprisonment. What a
// program dispatched only once writes is then missing. Programs that write buffers still wait: a
// draw may take its arguments from there, and garbage in them crashes.
bool SkipsUnwrittenDispatches() {
    static Common::Nx2Switch::Cache<bool> cache;
    return cache.Get([] { return Common::Nx2SwitchMode("EDEN_NX2_ASYNC_SKIP_COMPUTE", 0) != 0; });
}

void SetSkipUnwritten(ComputePipeline& pipeline, u64 hash) {
    if (!SkipsUnwrittenDispatches()) {
        return;
    }
    pipeline.skip_unwritten = !pipeline.WritesBuffers();
    if (!pipeline.skip_unwritten) {
        LOG_INFO(Render_Vulkan, "Compute pipeline {:016x} writes buffers: waits for its compile while "
                                "an output holds no GPU data", hash);
    }
}

// EDEN_NX2_ASYNC_TRANSLATION_COMPUTE=1 (off by default): native compute programs that write no
// buffers are translated on the translation workers too. Nothing tells whether their outputs hold
// GPU data until that is done, so their dispatches are skipped: only with
// EDEN_NX2_ASYNC_SKIP_COMPUTE=1.
bool TranslatesComputeOnWorkers() {
    static Common::Nx2Switch::Cache<bool> cache;
    return SkipsUnwrittenDispatches() && cache.Get([] {
        return Common::Nx2SwitchMode("EDEN_NX2_ASYNC_TRANSLATION_COMPUTE", 0) != 0;
    });
}

// EDEN_NX2_TENSOR_SKIP_UNBUILT=1 (off by default; =2, for Tears of the Kingdom: not when native
// draws wait in full for their pipelines): dispatches of a tensor (HMMA) program are skipped while
// the driver compiles it, instead of waiting. That compile took 37 s for Tears of the Kingdom's
// movie network: the picture stood still while the sound went on.
bool SkipsUnbuiltTensorPrograms(bool waits_in_full) {
    static Common::Nx2Switch::Cache<int> cache;
    const int setting =
        cache.Get([] { return Common::Nx2SwitchMode("EDEN_NX2_TENSOR_SKIP_UNBUILT", 0); });
    return setting == 1 || (setting == 2 && !waits_in_full);
}

// Translation threads also run the driver compile of what they translate. They get half of the
// pipeline workers' count, so they cannot hold up the driver compiles queued on those (compute
// pipelines wait for theirs).
size_t GetTotalTranslationWorkers() {
    return std::max<size_t>(1, GetTotalPipelineWorkers() / 2);
}

} // Anonymous namespace

size_t ComputePipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), sizeof *this);
    return static_cast<size_t>(hash);
}

bool ComputePipelineCacheKey::operator==(const ComputePipelineCacheKey& rhs) const noexcept {
    return std::memcmp(&rhs, this, sizeof *this) == 0;
}

size_t GraphicsPipelineCacheKey::Hash() const noexcept {
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(this), Size());
    return static_cast<size_t>(hash);
}

bool GraphicsPipelineCacheKey::operator==(const GraphicsPipelineCacheKey& rhs) const noexcept {
    // EDEN_NX2_KEY_CMP (elBart0 0017): the shader hashes as six words first, then the state's
    // bytes in use; the same bytes as one memcmp of Size() (no padding between them). =0 one
    // memcmp as before; =2 both, logging a different answer.
    static Common::Nx2Switch::Cache<s8> mode;
    const int compare = VideoCommon::ReadNx2Mode(mode, "EDEN_NX2_KEY_CMP");
    if (compare == 0) {
        return std::memcmp(&rhs, this, Size()) == 0;
    }
    const bool equal = unique_hashes == rhs.unique_hashes &&
                       std::memcmp(&state, &rhs.state, state.Size()) == 0;
    if (compare == 2 && equal != (std::memcmp(&rhs, this, Size()) == 0)) {
        static u32 reported{};
        if (reported++ < 16) {
            LOG_ERROR(Render_Vulkan, "EDEN_NX2_KEY_CMP: the comparisons differ");
        }
        return !equal;
    }
    return equal;
}

PipelineCache::PipelineCache(Tegra::MaxwellDeviceMemoryManager& device_memory_,
                             const Device& device_, Scheduler& scheduler_,
                             DescriptorPool& descriptor_pool_,
                             GuestDescriptorQueue& guest_descriptor_queue_,
                             DescriptorBufferRing& descriptor_buffer_ring_,
                             RenderPassCache& render_pass_cache_, BufferCache& buffer_cache_,
                             TextureCache& texture_cache_, VideoCore::ShaderNotify& shader_notify_)
    : VideoCommon::ShaderCache{device_memory_}, device{device_}, scheduler{scheduler_},
      descriptor_pool{descriptor_pool_}, guest_descriptor_queue{guest_descriptor_queue_},
      descriptor_buffer_ring{descriptor_buffer_ring_},
      render_pass_cache{render_pass_cache_}, buffer_cache{buffer_cache_},
      texture_cache{texture_cache_}, shader_notify{shader_notify_},
      use_asynchronous_shaders{Settings::values.use_asynchronous_shaders.GetValue()},
      use_vulkan_pipeline_cache{Settings::values.use_vulkan_driver_pipeline_cache.GetValue() &&
                                !device_.DriverCachesPipelines()},
      // Translation threads compile in parallel with the pipeline workers: not on drivers that
      // break with parallel compiles.
      use_async_translation{use_asynchronous_shaders && IsAsyncTranslationAllowed() &&
                            !device.HasBrokenParallelShaderCompiling()},
      use_shader_reuse{IsShaderReuseAllowed()},
      translation_wait_budget{GetTranslationWaitBudget()},
      native_draw_wait{use_asynchronous_shaders ? GetNativeDrawWait() : NativeDrawWait::Full},
      native_draw_wait_budget{GetNativeDrawWaitBudget()},
      native_draw_wait_left{native_draw_wait_budget},
      num_translation_threads{use_async_translation ? GetTotalTranslationWorkers() : 0},
      workers(device.HasBrokenParallelShaderCompiling() ? 1ULL : GetTotalPipelineWorkers(),
              "VkPipelineBuilder", {}, Common::ThreadPlacement::Background),
      serialization_thread(1, "VkPipelineSerialization", {},
                           Common::ThreadPlacement::Background),
      translation_workers(num_translation_threads, "VkPipelineTranslator", {},
                          Common::ThreadPlacement::Background) {
    if (Settings::values.use_vulkan_driver_pipeline_cache.GetValue() &&
        !use_vulkan_pipeline_cache) {
        LOG_INFO(Render_Vulkan, "Driver keeps its own pipeline cache, not saving a Vulkan one");
    }
    if (use_async_translation) {
        LOG_INFO(Render_Vulkan,
                 "Native graphics pipelines are translated on {} worker threads, wait budget "
                 "{:.1f} ms",
                 num_translation_threads, translation_wait_budget.count() / 1000.0);
    }
    switch (native_draw_wait) {
    case NativeDrawWait::Full:
        LOG_INFO(Render_Vulkan, "Native draws wait for pipelines still compiling");
        break;
    case NativeDrawWait::Bounded:
        LOG_INFO(Render_Vulkan,
                 "Native draws wait up to {:.1f} ms per frame for pipelines still compiling, "
                 "then are skipped",
                 native_draw_wait_budget.count() / 1000.0);
        break;
    case NativeDrawWait::Skip:
        LOG_INFO(Render_Vulkan, "Native draws with a pipeline still compiling are skipped");
        break;
    }
    if (native_draw_wait != NativeDrawWait::Full && SkipsUnwrittenDispatches()) {
        LOG_INFO(Render_Vulkan, "Native dispatches still compiling that write no buffers are "
                                "skipped whatever their outputs hold (EDEN_NX2_ASYNC_SKIP_COMPUTE)");
        if (use_async_translation && TranslatesComputeOnWorkers()) {
            LOG_INFO(Render_Vulkan, "Their pipelines are translated on worker threads too "
                                    "(EDEN_NX2_ASYNC_TRANSLATION_COMPUTE)");
        }
    }
    LOG_INFO(Render_Vulkan, "Graphics pipelines {} the shaders of earlier pipelines that fit them",
             use_shader_reuse ? "reuse" : "do not reuse (EDEN_NX2_SHADER_REUSE=0)");
    const auto& float_control{device.FloatControlProperties()};
    const VkDriverId driver_id{device.GetDriverID()};
    const VkShaderStageFlags subgroup_stages{device.GetSubgroupSupportedStages()};
    const auto subgroup_stage_bit{[subgroup_stages](VkShaderStageFlags flag, Shader::Stage stage) {
        return (subgroup_stages & flag) != 0 ? (1u << static_cast<u32>(stage)) : 0u;
    }};
    u32 supported_subgroup_stages{
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexA) |
        subgroup_stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexB) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                           Shader::Stage::TessellationControl) |
        subgroup_stage_bit(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                           Shader::Stage::TessellationEval) |
        subgroup_stage_bit(VK_SHADER_STAGE_GEOMETRY_BIT, Shader::Stage::Geometry) |
        subgroup_stage_bit(VK_SHADER_STAGE_FRAGMENT_BIT, Shader::Stage::Fragment) |
        subgroup_stage_bit(VK_SHADER_STAGE_COMPUTE_BIT, Shader::Stage::Compute) |
        subgroup_stage_bit(VK_SHADER_STAGE_TASK_BIT_EXT, Shader::Stage::Task) |
        subgroup_stage_bit(VK_SHADER_STAGE_MESH_BIT_EXT, Shader::Stage::Mesh)};
    if (driver_id == VK_DRIVER_ID_MESA_TURNIP) {
        supported_subgroup_stages &= ~(1u << static_cast<u32>(Shader::Stage::Geometry));
    }
    profile = Shader::Profile{
        .supported_spirv = device.SupportedSpirvVersion(),
        .unified_descriptor_binding = true,
        .support_descriptor_aliasing = device.IsDescriptorAliasingSupported(),
        .support_int8 = device.IsInt8Supported(),
        .support_uniform_and_storage_buffer_8bit =
            device.IsUniformAndStorageBuffer8BitAccessSupported(),
        .support_storage_buffer_8bit = device.IsStorageBuffer8BitAccessSupported(),
        .support_int16 = device.IsShaderInt16Supported(),
        .support_uniform_and_storage_buffer_16bit =
            device.IsUniformAndStorageBuffer16BitAccessSupported(),
        .support_storage_buffer_16bit = device.IsStorageBuffer16BitAccessSupported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .support_vertex_instance_id = false,
        .support_float_controls = device.IsKhrShaderFloatControlsSupported(),
        .support_separate_denorm_behavior =
            float_control.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_separate_rounding_mode =
            float_control.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
        .support_fp16_denorm_preserve = float_control.shaderDenormPreserveFloat16 != VK_FALSE,
        .support_fp32_denorm_preserve = float_control.shaderDenormPreserveFloat32 != VK_FALSE,
        .support_fp16_denorm_flush = float_control.shaderDenormFlushToZeroFloat16 != VK_FALSE,
        .support_fp32_denorm_flush = float_control.shaderDenormFlushToZeroFloat32 != VK_FALSE,
        .support_fp16_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat16 != VK_FALSE,
        .support_fp32_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat32 != VK_FALSE,
        .support_fp64_signed_zero_nan_preserve =
            float_control.shaderSignedZeroInfNanPreserveFloat64 != VK_FALSE,
        .support_explicit_workgroup_layout = device.IsKhrWorkgroupMemoryExplicitLayoutSupported(),
        .support_workgroup_layout_8bit_access =
            device.IsWorkgroupMemoryExplicitLayout8BitAccessSupported(),
        .support_workgroup_layout_16bit_access =
            device.IsWorkgroupMemoryExplicitLayout16BitAccessSupported(),
        .support_shader_quad_control = device.IsKhrShaderQuadControlSupported(),
        .support_quad_shuffles = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_QUAD_BIT),
        .support_vote = device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_VOTE_BIT),
        .support_shuffle_relative =
            device.IsSubgroupFeatureSupported(VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT),
        .supported_subgroup_stages = supported_subgroup_stages,
        .support_viewport_index_layer_non_geometry =
            device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_typeless_image_loads = device.IsFormatlessImageLoadSupported(),
        .support_demote_to_helper_invocation =
            device.IsExtShaderDemoteToHelperInvocationSupported(),
        .support_int64_atomics = device.IsExtShaderAtomicInt64Supported(),
        .support_shared_int64_atomics = device.IsSharedInt64AtomicsSupported(),
        .support_derivative_control = true,
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .has_broken_mesh_user_sgprs = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                      driver_id == VK_DRIVER_ID_MESA_RADV,
        .support_native_ndc = device.IsExtDepthClipControlSupported(),
        .support_scaled_attributes = !device.MustEmulateScaledFormats(),
        .support_multi_viewport = device.SupportsMultiViewport(),
        .support_geometry_streams = device.AreTransformFeedbackGeometryStreamsSupported(),
        .support_sampled_image_array_nonuniform_indexing =
            device.IsSampledImageArrayNonUniformIndexingSupported(),
        .support_storage_image_array_nonuniform_indexing =
            device.IsStorageImageArrayNonUniformIndexingSupported(),
        .support_uniform_texel_buffer_array_nonuniform_indexing =
            device.IsUniformTexelBufferArrayNonUniformIndexingSupported(),
        .support_storage_texel_buffer_array_nonuniform_indexing =
            device.IsStorageTexelBufferArrayNonUniformIndexingSupported(),

        .warp_size_potentially_larger_than_guest = device.IsWarpSizePotentiallyBiggerThanGuest(),

        .lower_left_origin_mode = false,
        .need_declared_frag_colors = false,
        .need_gather_subpixel_offset = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                       driver_id == VK_DRIVER_ID_MESA_RADV ||
                                       driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS ||
                                       driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA ||
                                       driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
                                       driver_id == VK_DRIVER_ID_MESA_TURNIP,

        .has_broken_spirv_clamp = driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS,
        .has_broken_spirv_position_input = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .has_broken_unsigned_image_offsets = false,
        .has_broken_signed_operations = false,
        .has_broken_fp16_float_controls = driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        .has_broken_fp32_denorm_flush = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .ignore_nan_fp_comparisons = false,
        .has_broken_spirv_subgroup_mask_vector_extract_dynamic =
            driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY &&
            device.GetDriverVersion() < VK_MAKE_VERSION(512, 672, 0),
        .has_broken_spirv_subgroup_shuffle = driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY,
        .has_broken_spirv_fragment_shuffle = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY,
        .zero_undefined_registers = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                    driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                    driver_id == VK_DRIVER_ID_MESA_RADV,
        .max_subgroup_size = device.GetMaxSubgroupSize(),
        .has_broken_robust =
            device.IsNvidia() && device.GetNvidiaArch() <= NvidiaArchitecture::Arch_Pascal,
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_user_clip_distances = device.GetMaxUserClipDistances()
    };
    if (device.IsExtMeshShaderSupported()) {
        const auto& mesh{device.GetMeshShaderProperties()};
        profile.max_mesh_output_vertices = mesh.maxMeshOutputVertices;
        profile.max_mesh_output_primitives = mesh.maxMeshOutputPrimitives;
        profile.max_mesh_shared_memory_size = mesh.maxMeshSharedMemorySize;
        profile.max_task_payload_size = mesh.maxTaskPayloadSize;
        // Mesh tasks are emitted as (count, 1, 1).
        profile.max_mesh_work_group_count =
            (std::min)(mesh.maxMeshWorkGroupCount[0], mesh.maxMeshWorkGroupTotalCount);
    }

    host_info = Shader::HostTranslateInfo{
        .min_ssbo_alignment = device.GetStorageBufferAlignment(),
        .max_per_stage_descriptor_sampled_images = device.GetMaxPerStageDescriptorSampledImages(),
        .max_per_stage_resources = device.GetMaxPerStageResources(),
        .max_descriptor_set_samplers = device.GetMaxDescriptorSetSamplers(),
        .max_descriptor_set_uniform_buffers = device.GetMaxDescriptorSetUniformBuffers(),
        .max_descriptor_set_uniform_buffers_dynamic = device.GetMaxDescriptorSetUniformBuffersDynamic(),
        .max_descriptor_set_storage_buffers = device.GetMaxDescriptorSetStorageBuffers(),
        .max_descriptor_set_storage_buffers_dynamic = device.GetMaxDescriptorSetStorageBuffersDynamic(),
        .max_descriptor_set_sampled_images = device.GetMaxDescriptorSetSampledImages(),
        .max_descriptor_set_storage_images = device.GetMaxDescriptorSetStorageImages(),
        .max_descriptor_set_input_attachements = device.GetMaxDescriptorSetInputAttachments(),
        .support_float64 = device.IsFloat64Supported(),
        .support_float16 = device.IsFloat16Supported(),
        .support_int64 = device.IsShaderInt64Supported(),
        .needs_demote_reorder = driver_id == VK_DRIVER_ID_AMD_PROPRIETARY ||
                                driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                                driver_id == VK_DRIVER_ID_SAMSUNG_PROPRIETARY,
        .support_snorm_render_buffer = true,
        .support_viewport_index_layer = device.IsExtShaderViewportIndexLayerSupported(),
        .support_viewport_mask = device.IsNvViewportArray2Supported(),
        .support_geometry_shader_passthrough = device.IsNvGeometryShaderPassthroughSupported(),
        .support_conditional_barrier = device.SupportsConditionalBarriers(),
        .single_lane_geometry_subgroups = !profile.SupportsSubgroupStage(Shader::Stage::Geometry),
        // Combined image samplers count as samplers too: with few of those a 64 element array
        // could make a pipeline that fits without it too large.
        .support_handle_table_arrays = device.IsSampledImageArrayNonUniformIndexingSupported() &&
                                       device.GetMaxDescriptorSetSamplers() >= 4096 &&
                                       device.GetMaxPerStageDescriptorSampledImages() >= 4096,
    };
    host_info.ApplyDescriptorLimitPolicy();

    if (device.GetMaxVertexInputAttributes() < Maxwell::NumVertexAttributes) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputAttributes is too low: {} < {}",
                    device.GetMaxVertexInputAttributes(), Maxwell::NumVertexAttributes);
    }
    if (device.GetMaxVertexInputBindings() < Maxwell::NumVertexArrays) {
        LOG_WARNING(Render_Vulkan, "maxVertexInputBindings is too low: {} < {}",
                    device.GetMaxVertexInputBindings(), Maxwell::NumVertexArrays);
    }

    LOG_INFO(Render_Vulkan, "DynamicState setting value: {}", u32(Settings::values.dyna_state.GetValue()));

    dynamic_features = {};
    dynamic_features.driver_id = device.GetDriverID();

    // User granularity enforced in vulkan_device.cpp switch statement:
    //   Level 0: Core Dynamic States only
    //   Level 1: Core + EDS1
    //   Level 2: Core + EDS1 + EDS2 (accumulative)
    //   Level 3: Core + EDS1 + EDS2 + EDS3 (accumulative)
    // Here we only verify if extensions were successfully loaded by the device

    dynamic_features.has_extended_dynamic_state =
        device.IsExtExtendedDynamicStateSupported();

    dynamic_features.has_extended_dynamic_state_2 =
        device.IsExtExtendedDynamicState2Supported();
    dynamic_features.has_extended_dynamic_state_2_logic_op =
        device.IsExtExtendedDynamicState2ExtrasSupported();
    dynamic_features.has_extended_dynamic_state_2_patch_control_points = false;

    dynamic_features.has_extended_dynamic_state_3_blend =
        device.IsExtExtendedDynamicState3BlendingSupported();
    dynamic_features.has_extended_dynamic_state_3_enables =
        device.IsExtExtendedDynamicState3EnablesSupported();
    dynamic_features.has_color_write_enable =
        device.IsExtColorWriteEnableSupported();
    dynamic_features.has_dynamic_state3_depth_clamp_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3DepthClampEnable();
    dynamic_features.has_dynamic_state3_logic_op_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LogicOpEnable();
    dynamic_features.has_dynamic_state3_line_stipple_enable =
        dynamic_features.has_extended_dynamic_state_3_enables &&
        device.SupportsDynamicState3LineStippleEnable();

    // VIDS: Independent toggle (not affected by dyna_state levels)
    dynamic_features.has_dynamic_vertex_input =
        device.IsExtVertexInputDynamicStateSupported() &&
        Settings::values.vertex_input_dynamic_state.GetValue();

    dynamic_features.has_provoking_vertex = device.IsExtProvokingVertexSupported();
    dynamic_features.has_provoking_vertex_first_mode =
        device.SupportsProvokingVertexFirstMode();
    dynamic_features.has_provoking_vertex_last_mode =
        device.SupportsProvokingVertexLastMode();
    dynamic_features.has_provoking_vertex_tf_preserve =
        device.SupportsTransformFeedbackProvokingVertexPreservation();
}

PipelineCache::~PipelineCache() {
    if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
    }
}

GraphicsPipeline* PipelineCache::CurrentGraphicsPipeline(bool texture_cache_locked_) {
    texture_cache_locked = texture_cache_locked_;
    if (num_translated.load(std::memory_order_acquire) != 0) {
        AdoptTranslatedPipelines();
    }
    if (!RefreshStages(graphics_key.unique_hashes)) {
        current_pipeline = nullptr;
        return nullptr;
    }
    graphics_key.state.Refresh(*maxwell3d, dynamic_features);

    if (current_pipeline) {
        GraphicsPipeline* const next{current_pipeline->Next(graphics_key)};
        if (next) {
            current_pipeline = next;
            return BuiltPipeline(current_pipeline);
        }
    }
    return CurrentGraphicsPipelineSlowPath();
}

ComputePipeline* PipelineCache::CurrentComputePipeline(u64* native_key, bool* translating) {
    const auto& qmd{kepler_compute->launch_description};
    const GPUVAddr shader_addr{kepler_compute->regs.code_loc.Address() + qmd.program_start};
    const size_t owner{gpu_memory->GetID()};
    const u64 map_epoch{gpu_memory->MappingEpoch()};
    const u64 inv_hits{InvalidationHits()};
    const std::array<u32, 3> wg{qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z};
    for (const auto& entry : compute_mru) {
        if (entry.pipeline != nullptr && entry.shader_addr == shader_addr &&
            entry.shared_memory_size == qmd.shared_alloc && entry.workgroup_size == wg &&
            entry.owner == owner && entry.map_epoch == map_epoch &&
            entry.invalidation_hits == inv_hits) {
            if (native_key) {
                *native_key = entry.native_key;
            }
            return entry.pipeline;
        }
    }

    const ShaderInfo* const shader{ComputeShader()};
    const u64 resolved_native_key =
        shader && shader->lowered_native ? shader->lowered_native->native_program_key : 0;
    if (native_key) {
        *native_key = resolved_native_key;
    }
    if (!shader) {
        return nullptr;
    }
    const ComputePipelineCacheKey key{
        .unique_hash = shader->unique_hash,
        .shared_memory_size = qmd.shared_alloc,
        .workgroup_size{wg},
    };
    if (num_translated.load(std::memory_order_acquire) != 0) {
        AdoptTranslatedPipelines();
    }
    if (!compute_cache.contains(key) && CanTranslateAsynchronously(*shader) &&
        !TranslateComputeOnWorker(key, *shader)) {
        *translating = true;
        return nullptr;
    }
    const auto [pair, is_new]{compute_cache.try_emplace(key)};
    auto& pipeline{pair->second};
    if (is_new) {
        pipeline = CreateComputePipeline(key, shader);
        if (pipeline && shader->lowered_native && shader->lowered_native->matrix_multiply) {
            pipeline->skip_unbuilt =
                SkipsUnbuiltTensorPrograms(native_draw_wait == NativeDrawWait::Full);
        }
        if (pipeline) {
            SetSkipUnwritten(*pipeline, key.unique_hash);
        }
    }
    // A program with an emulated HMMA that fails to build (CreateComputePipeline logs why) gets
    // KeplerCompute's upscale stand-in, which looks for "matrix multiply", as a rejected one does.
    if (!pipeline && shader->lowered_native && shader->lowered_native->matrix_multiply) {
        throw Shader::RuntimeError("Native matrix multiply program has no compute pipeline");
    }
    if (pipeline) {
        compute_mru[compute_mru_next] = ComputePipelineMruEntry{
            .owner = owner,
            .map_epoch = map_epoch,
            .invalidation_hits = inv_hits,
            .shader_addr = shader_addr,
            .shared_memory_size = qmd.shared_alloc,
            .workgroup_size = wg,
            .pipeline = pipeline.get(),
            .native_key = resolved_native_key,
        };
        compute_mru_next = (compute_mru_next + 1) & (compute_mru.size() - 1);
    }
    return pipeline.get();
}

void PipelineCache::LoadDiskResources(u64 title_id, std::stop_token stop_loading,
                                      const VideoCore::DiskResourceLoadCallback& callback) {
    if (title_id == 0) {
        return;
    }
    if (!pipeline_cache_filename.empty()) {
        serialization_thread.WaitForRequests();
        if (use_vulkan_pipeline_cache && !vulkan_pipeline_cache_filename.empty()) {
            SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                         CACHE_VERSION);
        }
    }

    const auto shader_dir{Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir)};
    const auto base_dir{shader_dir / fmt::format("{:016x}", title_id)};
    if (!Common::FS::CreateDir(shader_dir) || !Common::FS::CreateDir(base_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create pipeline cache directories");
        return;
    }
    pipeline_cache_filename = base_dir / "vulkan.bin";

    if (use_vulkan_pipeline_cache) {
        vulkan_pipeline_cache_filename = base_dir / "vulkan_pipelines.bin";
        vulkan_pipeline_cache =
            LoadVulkanPipelineCache(vulkan_pipeline_cache_filename, CACHE_VERSION);
    }

    struct {
        std::mutex mutex;
        size_t total{};
        size_t built{};
        bool has_loaded{};
        std::unique_ptr<PipelineStatistics> statistics;
    } state;

    // Records written under an older driver differ only in these two words. Clearing them makes
    // the key match a pipeline built now; a second record of the same key is not built again.
    ::Common::unordered_set<GraphicsPipelineCacheKey> loaded_graphics_keys;
    // A session whose boot load was stopped appends the pipelines it builds again.
    ::Common::unordered_set<ComputePipelineCacheKey> loaded_compute_keys;

    if (device.IsKhrPipelineExecutablePropertiesEnabled()) {
        state.statistics = std::make_unique<PipelineStatistics>(device);
    }
    const auto load_compute{[&](std::ifstream& file, FileEnvironment env) {
        ComputePipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        if (!loaded_compute_keys.insert(key).second) {
            return;
        }

        workers.QueueWork([this, key, env_ = std::move(env), &state, &callback]() mutable {
            const PipelineStats::ScopedRole stats_role{PipelineStats::Role::Boot};
            ShaderPools pools;
            auto pipeline{CreateComputePipeline(pools, key, env_, state.statistics.get(), false)};
            std::scoped_lock lock{state.mutex};
            if (pipeline) {
                compute_cache.emplace(key, std::move(pipeline));
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built, state.total);
            }
        });
        ++state.total;
    }};
    const auto load_graphics{[&](std::ifstream& file, std::vector<FileEnvironment> envs) {
        GraphicsPipelineCacheKey key;
        file.read(reinterpret_cast<char*>(&key), sizeof(key));
        key.state.driver_id = 0;
        key.state.driver_version = 0;

        if ((key.state.extended_dynamic_state != 0) !=
                dynamic_features.has_extended_dynamic_state ||
            (key.state.extended_dynamic_state_2 != 0) !=
                dynamic_features.has_extended_dynamic_state_2 ||
            (key.state.extended_dynamic_state_2_logic_op != 0) !=
                dynamic_features.has_extended_dynamic_state_2_logic_op ||
            (key.state.extended_dynamic_state_3_blend != 0) !=
                dynamic_features.has_extended_dynamic_state_3_blend ||
            (key.state.extended_dynamic_state_3_enables != 0) !=
                dynamic_features.has_extended_dynamic_state_3_enables ||
            (key.state.color_write_enable_dynamic != 0) !=
                dynamic_features.has_color_write_enable ||
            (key.state.dynamic_vertex_input != 0) !=
                dynamic_features.has_dynamic_vertex_input) {
            return;
        }

        const bool key_requests_provoking_last = key.state.provoking_vertex_last != 0;
        if (key_requests_provoking_last && !dynamic_features.has_provoking_vertex_last_mode) {
            return;
        }

        const bool key_uses_transform_feedback = key.state.xfb_enabled != 0;
        if (key_uses_transform_feedback && key_requests_provoking_last &&
            !dynamic_features.has_provoking_vertex_tf_preserve) {
            return;
        }

        if (!loaded_graphics_keys.insert(key).second) {
            return;
        }

        workers.QueueWork([this, key, envs_ = std::move(envs), &state, &callback]() mutable {
            const PipelineStats::ScopedRole stats_role{PipelineStats::Role::Boot};
            ShaderPools pools;
            boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram>
                env_ptrs;
            for (auto& env : envs_) {
                env_ptrs.push_back(&env);
            }
            auto pipeline{CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs),
                                                 state.statistics.get(), false)};

            std::scoped_lock lock{state.mutex};
            if (pipeline) {
                graphics_cache.emplace(key, std::move(pipeline));
            }
            ++state.built;
            if (state.has_loaded) {
                callback(VideoCore::LoadCallbackStage::Build, state.built, state.total);
            }
        });
        ++state.total;
    }};
    VideoCommon::LoadPipelines(stop_loading, pipeline_cache_filename, CACHE_VERSION, load_compute,
                               load_graphics);

    LOG_INFO(Render_Vulkan, "Total Pipeline Count: {}", state.total);

    std::unique_lock lock{state.mutex};
    callback(VideoCore::LoadCallbackStage::Build, 0, state.total);
    state.has_loaded = true;
    lock.unlock();

    workers.WaitForRequests(stop_loading);

    if (use_vulkan_pipeline_cache) {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        last_flush = std::chrono::steady_clock::now();
    }

    if (state.statistics) {
        state.statistics->Report();
    }
}

void PipelineCache::QueueVulkanPipelineCacheFlush() {
    if (!use_vulkan_pipeline_cache || vulkan_pipeline_cache_filename.empty()) {
        return;
    }
    if (++pipelines_since_flush < VULKAN_CACHE_FLUSH_PIPELINES) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto megabytes = last_cache_size.load(std::memory_order_relaxed) / (1024 * 1024);
    const std::chrono::seconds interval{
        std::max<size_t>(VULKAN_CACHE_FLUSH_MIN_SECONDS, megabytes)};
    if (last_flush.time_since_epoch().count() != 0 && now - last_flush < interval) {
        return;
    }
    if (flush_in_flight.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    pipelines_since_flush = 0;
    last_flush = now;
    serialization_thread.QueueWork([this] {
        SerializeVulkanPipelineCache(vulkan_pipeline_cache_filename, vulkan_pipeline_cache,
                                     CACHE_VERSION);
        size_t size = 0;
        vulkan_pipeline_cache.Read(&size, nullptr);
        last_cache_size.store(size, std::memory_order_relaxed);
        flush_in_flight.store(false, std::memory_order_release);
    });
}

namespace {
// EDEN_NX2_PIPELINE_DIFF=1: for a new graphics pipeline whose shaders an earlier one uses too,
// log which parts of the fixed state differ from that one (finds state that splits the same
// draws into many pipelines, each translated on the GPU thread).
void ReportNewPipelineKey(const GraphicsPipelineCacheKey& key) {
    static const bool enabled = std::getenv("EDEN_NX2_PIPELINE_DIFF") != nullptr;
    if (!enabled) {
        return;
    }
    static std::unordered_map<u64, GraphicsPipelineCacheKey> last_by_shaders;
    static u32 logged{};
    const u64 shaders = Common::CityHash64(reinterpret_cast<const char*>(key.unique_hashes.data()),
                                           sizeof(key.unique_hashes));
    const auto [it, first] = last_by_shaders.try_emplace(shaders, key);
    if (first) {
        return;
    }
    const FixedPipelineState& now = key.state;
    const FixedPipelineState& before = it->second.state;
    std::string diffs;
    if (now.raw1 != before.raw1) diffs += fmt::format(" raw1^{:#x}", now.raw1 ^ before.raw1);
    if (now.raw2 != before.raw2) diffs += fmt::format(" raw2^{:#x}", now.raw2 ^ before.raw2);
    if (now.color_formats != before.color_formats) {
        diffs += fmt::format(" color_formats {:02x} -> {:02x}", fmt::join(before.color_formats, ""),
                             fmt::join(now.color_formats, ""));
    }
    if (now.alpha_test_ref != before.alpha_test_ref) {
        diffs += fmt::format(" alpha_test_ref {:#x} -> {:#x} (func {})", before.alpha_test_ref,
                             now.alpha_test_ref, now.alpha_test_func.Value());
    }
    if (now.point_size != before.point_size) {
        diffs += fmt::format(" point_size {:#x} -> {:#x}", before.point_size, now.point_size);
    }
    if (now.viewport_swizzles != before.viewport_swizzles) diffs += " viewport_swizzles";
    if (now.attribute_types != before.attribute_types) {
        diffs += fmt::format(" attribute_types^{:#x}", now.attribute_types ^ before.attribute_types);
    }
    if (std::memcmp(&now.dynamic_state, &before.dynamic_state, sizeof(now.dynamic_state)) != 0) {
        diffs += " dynamic_state";
    }
    const size_t size = now.Size();
    if (diffs.empty() && size > offsetof(FixedPipelineState, attachments)) {
        diffs = fmt::format(" past attachments (key size {})", size);
    }
    it->second = key;
    if (logged++ < 400) {
        LOG_INFO(Render_Vulkan, "New pipeline for known shaders {:016x} differs in:{}", shaders,
                 diffs.empty() ? std::string{" nothing in the key prefix"} : diffs);
    }
}
} // Anonymous namespace

GraphicsPipeline* PipelineCache::CurrentGraphicsPipelineSlowPath() {
    auto it{graphics_cache.find(graphics_key)};
    if (it == graphics_cache.end()) {
        if (translating_graphics.contains(graphics_key)) {
            // Its translation is still running on a worker thread. With
            // EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE=1 a draw that may build a texture used later waits
            // for it (see BuildNewGraphicsPipeline).
            if (!WaitsForUnskippablePipelines() || CanSkipNativeDraw()) {
                return nullptr;
            }
            const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds{5};
            while (translating_graphics.contains(graphics_key) &&
                   std::chrono::steady_clock::now() < give_up) {
                std::this_thread::sleep_for(std::chrono::microseconds{100});
                AdoptTranslatedPipelines();
            }
            it = graphics_cache.find(graphics_key);
            if (it == graphics_cache.end()) {
                return nullptr;
            }
        } else {
            ReportNewPipelineKey(graphics_key);
            if (!BuildNewGraphicsPipeline()) {
                return nullptr;
            }
            it = graphics_cache.find(graphics_key);
        }
    }
    auto& pipeline{it->second};
    if (!pipeline) {
        return nullptr;
    }
    if (current_pipeline) {
        current_pipeline->AddTransition(pipeline.get());
    }
    current_pipeline = pipeline.get();
    return BuiltPipeline(current_pipeline);
}

void PipelineCache::TickFrame() noexcept {
    native_draw_wait_left = native_draw_wait_budget;
}

GraphicsPipeline* PipelineCache::BuiltPipeline(GraphicsPipeline* pipeline) {
    if (pipeline->IsBuilt() || !use_asynchronous_shaders) {
        return pipeline;
    }
    if (!maxwell3d->GetNativeMacroEngine().native_turing) {
        return CanSkipDraw() ? nullptr : pipeline;
    }
    // Waiting in full for native pipelines reached ~3 s in 10 s of new scenery in Donkey Kong
    // Bananza (255 ms at once), the game running slow and then catching up. A skipped draw pops in
    // once its pipeline is built (PrepareDraw finds no pipeline).
    switch (native_draw_wait) {
    case NativeDrawWait::Full:
        return pipeline;
    case NativeDrawWait::Skip:
        return CanSkipDraw() ? nullptr : pipeline;
    case NativeDrawWait::Bounded: {
        if (!CanSkipNativeDraw()) {
            return pipeline;
        }
        if (native_draw_wait_left.count() > 0) {
            const auto begin = std::chrono::steady_clock::now();
            const bool built = pipeline->WaitBuilt(native_draw_wait_left);
            ChargeNativeDrawWait(std::chrono::steady_clock::now() - begin);
            if (built) {
                return pipeline;
            }
        }
        NoteNativeSkip(true);
        return nullptr;
    }
    }
    return pipeline;
}

bool PipelineCache::WaitForUnbuiltDispatch(ComputePipeline& pipeline) {
    switch (native_draw_wait) {
    case NativeDrawWait::Full:
        return true;
    case NativeDrawWait::Skip:
        return false;
    case NativeDrawWait::Bounded:
        break;
    }
    // With EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE=1, a dispatch skipped for over 2 s waits for its
    // pipeline instead of being skipped again. Off by default.
    const auto now{std::chrono::steady_clock::now()};
    const bool watchdog{WaitsForUnskippablePipelines()};
    if (watchdog && !pipeline.first_skip) {
        pipeline.first_skip = now;
    } else if (watchdog && now - *pipeline.first_skip > std::chrono::seconds{2}) {
        LOG_WARNING(Render_Vulkan,
                    "Compute pipeline {:016x} still building after {} ms of skipped dispatches "
                    "(driver compile {}); waiting for it",
                    pipeline.ShaderHash(),
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - *pipeline.first_skip)
                        .count(),
                    pipeline.BuildStarted() ? "running" : "not started, still queued");
        const auto begin{std::chrono::steady_clock::now()};
        while (!pipeline.WaitBuilt(std::chrono::seconds{5})) {
            LOG_WARNING(Render_Vulkan, "Compute pipeline {:016x} still building after {} s more",
                        pipeline.ShaderHash(),
                        std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now() - begin)
                            .count());
        }
        return true;
    }
    if (native_draw_wait_left.count() > 0) {
        const auto begin = std::chrono::steady_clock::now();
        const bool built = pipeline.WaitBuilt(native_draw_wait_left);
        ChargeNativeDrawWait(std::chrono::steady_clock::now() - begin);
        if (built) {
            return true;
        }
    }
    NoteNativeSkip(false);
    return false;
}

void PipelineCache::NoteNativeSkip(bool draw) noexcept {
    u64& count = draw ? skipped_native_draws : skipped_native_dispatches;
    if ((count++ & 255) == 0) {
        LOG_INFO(Render_Vulkan,
                 "Pipelines still compiling: {} native draw lookups and {} dispatches skipped",
                 skipped_native_draws, skipped_native_dispatches);
    }
}

void PipelineCache::ChargeNativeDrawWait(std::chrono::steady_clock::duration waited) noexcept {
    native_draw_wait_left -= std::chrono::duration_cast<std::chrono::microseconds>(waited);
}

bool PipelineCache::CanSkipNativeDraw() {
    // Depth-tested draws into color targets drawn in earlier frames are scene geometry, redrawn
    // every frame. Others can build a texture used later: Mario Kart World bakes its terrain once
    // with depth-tested draws (Lichii b7980efd7), so a target first written this frame waits.
    const auto& regs = maxwell3d->regs;
    if (regs.zeta_enable == 0 || regs.depth_test_enable == 0) {
        return false;
    }
    const u32 count = std::min<u32>(regs.rt_control.count, Maxwell::NumRenderTargets);
    std::unique_lock lock{texture_cache.mutex, std::defer_lock};
    bool writes_color = false;
    for (u32 i = 0; i < count; ++i) {
        const u32 rt_index = regs.rt_control.Map(i);
        if (regs.rt[rt_index].format == Tegra::RenderTargetFormat::NONE ||
            regs.color_mask[regs.color_mask_common ? 0 : rt_index].raw == 0) {
            continue;
        }
        if (!texture_cache_locked && !lock.owns_lock()) {
            lock.lock();
        }
        if (!texture_cache.ColorTargetWrittenBeforeThisFrame(rt_index)) {
            return false;
        }
        writes_color = true;
    }
    return writes_color;
}

bool PipelineCache::CanSkipDraw() const noexcept {
    // If something is using depth, we can assume that games are not rendering anything which
    // will be used one time.
    if (maxwell3d->regs.zeta_enable) {
        return true;
    }
    // If games are using a small index count, we can assume these are full screen quads.
    // Usually these shaders are only used once for building textures so we can assume they
    // can't be built async
    const auto& draw_state = maxwell3d->draw_manager.draw_state;
    if (draw_state.index_buffer.count <= 6 || draw_state.vertex_buffer.count <= 6) {
        return false;
    }
    return true;
}

bool PipelineCache::BuildNewGraphicsPipeline() {
    if (CanTranslateAsynchronously()) {
        // With an earlier pipeline's shaders only the driver compile is left, and it goes to the
        // pipeline workers: no translation worker is needed.
        if (std::unique_ptr<GraphicsPipeline> pipeline{CreateGraphicsPipelineFromReusedShaders()}) {
            graphics_cache.emplace(graphics_key, std::move(pipeline));
            return true;
        }
        if (std::optional<std::future<void>> done{QueueGraphicsTranslation()}) {
            if (WaitForGraphicsTranslation(*done)) {
                return true;
            }
            // Only scene geometry, redrawn every frame, is skipped (CanSkipNativeDraw). Another
            // draw with a depth buffer bound can bake a texture the frame reads later, which left
            // skipped may be garbage: with EDEN_NX2_ASYNC_WAIT_UNSKIPPABLE=1 it waits for its
            // pipeline.
            if (!WaitsForUnskippablePipelines() || CanSkipNativeDraw()) {
                return false;
            }
            if (done->wait_for(std::chrono::seconds{5}) != std::future_status::ready) {
                return false;
            }
            AdoptTranslatedPipelines();
            return graphics_cache.contains(graphics_key);
        }
    }
    graphics_cache.emplace(graphics_key, CreateGraphicsPipeline());
    return true;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline(
    ShaderPools& pools, const GraphicsPipelineCacheKey& key,
    std::span<Shader::Environment* const> envs, PipelineStatistics* statistics,
    bool build_in_parallel, bool allow_translation) try {
    auto hash = key.Hash();
    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);
    const ShaderTranslationKey translation_key{MakeShaderTranslationKey(key, device)};
    std::shared_ptr<const ReusableShaders> shaders{FindReusableShaders(translation_key, envs, hash)};
    if (!shaders && !allow_translation) {
        return nullptr;
    }
    PipelineStats::NotePipeline(
        PipelineStats::Kind::Graphics,
        Common::CityHash64(reinterpret_cast<const char*>(key.unique_hashes.data()),
                           sizeof(key.unique_hashes)));
    if (!shaders) {
        shaders = BuildGraphicsShaders(pools, translation_key, envs, hash);
        if (!shaders) {
            return nullptr;
        }
        if (use_shader_reuse) {
            shader_reuse.Add(translation_key, shaders);
        }
    }
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    return std::make_unique<GraphicsPipeline>(
        scheduler, buffer_cache, texture_cache, vulkan_pipeline_cache, &shader_notify, device,
        descriptor_pool, guest_descriptor_queue, descriptor_buffer_ring, thread_worker, statistics,
        render_pass_cache, key, shaders->modules, shaders->InfoPointers(), shaders->mesh);

} catch (const Shader::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "{}", exception.what());
    auto hash = key.Hash();
    size_t env_index{0};
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        // The CFG throws again for the stage that failed its flow analysis, and a throw out of this
        // handler would end the process; that stage is still the one worth dumping.
        try {
            const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
            Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        } catch (const Shader::Exception&) {
        }
        env.Dump(hash, key.unique_hashes[index]);
    }
    return nullptr;
}

std::shared_ptr<const ReusableShaders> PipelineCache::FindReusableShaders(
    const ShaderTranslationKey& key, std::span<Shader::Environment* const> envs,
    u64 pipeline_hash) const {
    if (!use_shader_reuse) {
        return nullptr;
    }
    ShaderReuseCache::Lookup found;
    {
        const PipelineStats::ScopedTimer reuse_timer{PipelineStats::Kind::Graphics,
                                                     PipelineStats::Stage::Reuse};
        found = shader_reuse.Find(key, envs);
    }
    if (found.shaders || found.rejected) {
        PipelineStats::NoteReuse(PipelineStats::Kind::Graphics, found.shaders != nullptr);
    }
    if (found.shaders && Settings::values.dump_guest_shaders) {
        // What BuildGraphicsShaders dumps for a pipeline it translates.
        size_t env_index{0};
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                envs[env_index++]->Dump(pipeline_hash, key.unique_hashes[index]);
            }
        }
    }
    return found.shaders;
}

bool PipelineCache::HasReusableShaders(const GraphicsPipelineCacheKey& key) const {
    return use_shader_reuse && shader_reuse.Contains(MakeShaderTranslationKey(key, device));
}

// Translation (Maxwell code to IR) and SPIR-V emission of a graphics pipeline's programs. Reads
// nothing of the pipeline key but `key`, so the shaders fit every pipeline with that key and
// environments that answer the same (vk_shader_reuse.h). Null for programs with known issues.
std::shared_ptr<ReusableShaders> PipelineCache::BuildGraphicsShaders(
    ShaderPools& pools, const ShaderTranslationKey& key,
    std::span<Shader::Environment* const> pipeline_envs, u64 pipeline_hash) {
    // With reuse on, translation asks the environments through recorders: their answers tell
    // which later pipelines these shaders fit.
    boost::container::static_vector<RecordingEnvironment, Maxwell::MaxShaderProgram> recorders;
    boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram> envs;
    for (Shader::Environment* const env : pipeline_envs) {
        envs.push_back(use_shader_reuse ? &recorders.emplace_back(*env) : env);
    }

    size_t env_index{0};
    std::array<Shader::IR::Program, Maxwell::MaxShaderProgram> programs;
    const bool uses_vertex_a{key.unique_hashes[0] != 0};
    const bool uses_vertex_b{key.unique_hashes[1] != 0};

    // Layer passthrough generation for devices without VK_EXT_shader_viewport_index_layer
    Shader::IR::Program* layer_source_program{};

    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && is_emulated_stage) {
            programs[index] = GenerateGeometryPassthrough(pools.inst, pools.block, host_info,
                                                          *layer_source_program,
                                                          key.passthrough_topology);
            continue;
        }
        if (key.unique_hashes[index] == 0) {
            continue;
        }
        Shader::Environment& env{*envs[env_index]};
        ++env_index;

        // Control flow analysis, translation and the dual vertex merge are charged together.
        std::optional<PipelineStats::ScopedTimer> translate_timer;
        translate_timer.emplace(PipelineStats::Kind::Graphics, PipelineStats::Stage::Translate);
        PipelineStats::NoteTranslation(PipelineStats::Kind::Graphics, static_cast<unsigned>(index),
                                       key.unique_hashes[index]);
        const u32 cfg_offset{static_cast<u32>(env.StartAddress() + sizeof(Shader::ProgramHeader))};
        Shader::Maxwell::Flow::CFG cfg(env, pools.flow_block, cfg_offset, index == 0);
        if (!uses_vertex_a || index != 1) {
            // Normal path
            programs[index] = TranslateProgram(pools.inst, pools.block, env, cfg, host_info);
        } else {
            // VertexB path when VertexA is present.
            auto& program_va{programs[0]};
            auto program_vb{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
            programs[index] = MergeDualVertexPrograms(program_va, program_vb, env);
        }
        translate_timer.reset();
        if (Shader::Optimization::Nx2Root::DiagEnabled()) [[unlikely]] {
            LogBank17Reads(key.unique_hashes[index], index);
        }

        if (device.GetDriverID() != VK_DRIVER_ID_NVIDIA_PROPRIETARY && Shader::Optimization::HasBrokenPattern(programs[index])) {
            LOG_WARNING(Render_Vulkan, "0x{:016x}: Skipping shader with known issues", key.unique_hashes[index]);
            return nullptr;
        }

        if (Settings::values.dump_guest_shaders) {
            env.Dump(pipeline_hash, key.unique_hashes[index]);
        }

        if (programs[index].info.requires_layer_emulation) {
            layer_source_program = &programs[index];
        }
    }
    // Mesh programs on a device without VK_EXT_mesh_shader run as compute. Anything this
    // fallback cannot draw is skipped, which is what a missing extension did before.
    std::optional<MeshEmulationSetup> mesh_emulation;
    if (!device.IsExtMeshShaderSupported()) {
        const bool has_task{key.unique_hashes[1] != 0 && programs[1].stage == Shader::Stage::Task};
        size_t mesh_index{};
        for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0 && programs[index].stage == Shader::Stage::Mesh) {
                mesh_index = index;
                break;
            }
        }
        const bool any_mesh{std::ranges::any_of(programs, [](const Shader::IR::Program& program) {
            return program.stage == Shader::Stage::Task || program.stage == Shader::Stage::Mesh;
        })};
        if (any_mesh) {
            bool eligible{mesh_index != 0 && (mesh_index == 1 || has_task) &&
                          layer_source_program == nullptr};
            const Shader::IR::Program& mesh{programs[mesh_index]};
            const u32 topology{mesh.mesh.topology};
            eligible = eligible && (topology == 0 || topology == 1 || topology == 4) &&
                       !mesh.mesh.vertex_lines.empty() && mesh.mesh.max_vertices != 0 &&
                       mesh.mesh.max_primitives != 0;
            for (size_t index = 1; index < Maxwell::MaxShaderProgram && eligible; ++index) {
                const bool emulated{index == mesh_index || (has_task && index == 1)};
                eligible = emulated || key.unique_hashes[index] == 0 ||
                           programs[index].stage == Shader::Stage::Fragment;
            }
            std::bitset<Shader::IR::NUM_GENERICS> vertex_generics;
            std::bitset<Shader::IR::NUM_GENERICS> primitive_generics;
            const char* reason{};
            if (eligible) {
                for (const u32 line : mesh.mesh.vertex_lines) {
                    const auto attribute{static_cast<Shader::IR::Attribute>(line)};
                    if (Shader::IR::IsGeneric(attribute)) {
                        vertex_generics.set(Shader::IR::GenericAttributeIndex(attribute));
                    }
                }
                bool writes_primitive_id{};
                for (const u32 line : mesh.mesh.primitive_lines) {
                    const auto attribute{static_cast<Shader::IR::Attribute>(line)};
                    if (Shader::IR::IsGeneric(attribute)) {
                        primitive_generics.set(Shader::IR::GenericAttributeIndex(attribute));
                    } else if (attribute == Shader::IR::Attribute::PrimitiveId) {
                        writes_primitive_id = true;
                    } else if ((attribute == Shader::IR::Attribute::Layer ||
                                attribute == Shader::IR::Attribute::ViewportIndex) &&
                               !profile.support_viewport_index_layer_non_geometry) {
                        reason = "Layer or ViewportIndex without VK_EXT_shader_viewport_index_layer";
                    } else if (attribute == Shader::IR::Attribute::ViewportIndex &&
                               !profile.support_multi_viewport) {
                        reason = "ViewportIndex without multiViewport";
                    }
                }
                if ((vertex_generics & primitive_generics).any()) {
                    reason = "a generic written both per vertex and per primitive";
                }
                const size_t pixel_index{static_cast<size_t>(Maxwell::ShaderType::Pixel)};
                const Shader::Info* const pixel{key.unique_hashes[pixel_index] != 0
                                                    ? &programs[pixel_index].info
                                                    : nullptr};
                u32 primitive_id_location{~0U};
                if (writes_primitive_id && pixel &&
                    pixel->loads[Shader::IR::Attribute::PrimitiveId]) {
                    const auto used{vertex_generics | primitive_generics};
                    for (u32 location = 0; location < Shader::IR::NUM_GENERICS &&
                                           !pixel->loads.Legacy();
                         ++location) {
                        if (!used[location] && !pixel->loads.Generic(location)) {
                            primitive_id_location = location;
                            break;
                        }
                    }
                    if (primitive_id_location == ~0U) {
                        reason = "no free generic location for PrimitiveId";
                    }
                }
                u32 output_binding{};
                u32 compute_storage{has_task ? 4U : 1U};
                u32 compute_sampled{};
                u32 compute_samplers{};
                u32 compute_resources{compute_storage};
                size_t storage_buffers{};
                if (!reason) {
                    for (size_t index = 1; index < Maxwell::MaxShaderProgram; ++index) {
                        if (key.unique_hashes[index] == 0) {
                            continue;
                        }
                        const Shader::Info& info{programs[index].info};
                        const bool emulated{index == mesh_index || (has_task && index == 1)};
                        const auto add = [&](const auto& descriptors, u32* category) {
                            output_binding += static_cast<u32>(descriptors.size());
                            if (emulated && category) {
                                const u32 count{Shader::NumDescriptors(descriptors)};
                                compute_resources += count;
                                *category += count;
                            } else if (emulated) {
                                compute_resources += Shader::NumDescriptors(descriptors);
                            }
                        };
                        add(info.constant_buffer_descriptors, nullptr);
                        add(info.storage_buffers_descriptors, &compute_storage);
                        storage_buffers +=
                            Shader::NumDescriptors(info.storage_buffers_descriptors);
                        add(info.texture_buffer_descriptors, &compute_sampled);
                        add(info.image_buffer_descriptors, nullptr);
                        add(info.texture_descriptors, &compute_sampled);
                        add(info.image_descriptors, nullptr);
                        if (emulated) {
                            compute_samplers += Shader::NumDescriptors(info.texture_descriptors);
                        }
                    }
                    const auto fits = [](u32 count, u32 limit) {
                        return limit == 0 || count <= limit;
                    };
                    const u32 set_limit{device.GetMaxDescriptorSetStorageBuffers()};
                    if (!fits(static_cast<u32>(storage_buffers + (has_task ? 4U : 1U)),
                              set_limit) ||
                        !fits(compute_storage, set_limit) ||
                        !fits(compute_sampled, device.GetMaxPerStageDescriptorSampledImages()) ||
                        !fits(compute_samplers, device.GetMaxDescriptorSetSamplers()) ||
                        !fits(compute_resources, device.GetMaxPerStageResources())) {
                        reason = "descriptor limits";
                    }
                }
                if (!reason) {
                    mesh_emulation.emplace();
                    mesh_emulation->output_binding = output_binding;
                    mesh_emulation->mesh_stage = static_cast<u32>(mesh_index - 1);
                    mesh_emulation->primitive_id_location = primitive_id_location;
                    mesh_emulation->block_words =
                        Shader::Backend::SPIRV::MeshEmulationBlockWords(mesh.mesh);
                    mesh_emulation->max_primitives = mesh.mesh.max_primitives;
                    mesh_emulation->primitive_vertices = mesh.mesh.PrimitiveVertices();
                    if (has_task) {
                        mesh_emulation->has_task = true;
                        mesh_emulation->payload_stride =
                            (std::max)(programs[1].mesh.payload_words, 2U);
                        mesh_emulation->payload_binding = output_binding + 1;
                        mesh_emulation->offsets_binding = output_binding + 2;
                        mesh_emulation->args_binding = output_binding + 3;
                        mesh_emulation->distribution_spirv =
                            Shader::Backend::SPIRV::EmitMeshEmulationDistribution(profile);
                    }
                    static bool logged = false;
                    if (!logged) {
                        logged = true;
                        LOG_INFO(Render_Vulkan,
                                 "Mesh programs are running as compute: no VK_EXT_mesh_shader");
                    }
                }
            }
            if (!mesh_emulation) {
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    LOG_WARNING(Render_Vulkan, "Mesh shaders are not supported; skipping the draw{}",
                                reason ? fmt::format(" ({})", reason) : "");
                }
                return nullptr;
            }
        }
    }
    std::array<const Shader::Info*, Maxwell::MaxShaderStage> infos{};
    auto modules{std::make_shared<GraphicsShaderModules>()};

    const Shader::IR::Program* previous_stage{};
    Shader::Backend::Bindings binding;
    for (size_t index = uses_vertex_a && uses_vertex_b ? 1 : 0; index < Maxwell::MaxShaderProgram;
         ++index) {
        const bool is_emulated_stage = layer_source_program != nullptr &&
                                       index == static_cast<u32>(Maxwell::ShaderType::Geometry);
        if (key.unique_hashes[index] == 0 && !is_emulated_stage) {
            continue;
        }
        UNIMPLEMENTED_IF(index == 0);

        Shader::IR::Program& program{programs[index]};
        const size_t stage_index{index - 1};
        infos[stage_index] = &program.info;

        auto runtime_info{MakeRuntimeInfo(programs, key, program, previous_stage)};
        if (mesh_emulation && (program.stage == Shader::Stage::Mesh ||
                               program.stage == Shader::Stage::Task)) {
            runtime_info.mesh_as_compute = true;
            runtime_info.mesh_output_binding = mesh_emulation->output_binding;
            if (mesh_emulation->has_task) {
                runtime_info.mesh_task_payload_binding = mesh_emulation->payload_binding;
                runtime_info.mesh_task_offsets_binding = mesh_emulation->offsets_binding;
                runtime_info.mesh_task_args_binding = mesh_emulation->args_binding;
                runtime_info.mesh_task_payload_stride = mesh_emulation->payload_stride;
            }
            if (program.stage == Shader::Stage::Mesh) {
                mesh_emulation->vertex_spirv = Shader::Backend::SPIRV::EmitMeshEmulationVertex(
                    profile, program.mesh, mesh_emulation->output_binding,
                    runtime_info.convert_depth_mode && !profile.support_native_ndc,
                    runtime_info.fixed_state_point_size.value_or(1.0f),
                    mesh_emulation->primitive_id_location);
            }
        }
        if (mesh_emulation && program.stage == Shader::Stage::Fragment) {
            runtime_info.per_primitive_flat = true;
            runtime_info.primitive_id_location = mesh_emulation->primitive_id_location;
        }
        ConvertLegacyToGeneric(program, runtime_info);
        if (index == static_cast<size_t>(Maxwell::ShaderType::Geometry)) {
            PruneUnreadGeometryOutputs(
                program, programs[static_cast<size_t>(Maxwell::ShaderType::Pixel)], key,
                device.IsNvGeometryShaderPassthroughSupported());
        }
        std::vector<u32> code;
        {
            const PipelineStats::ScopedTimer emit_timer{PipelineStats::Kind::Graphics,
                                                        PipelineStats::Stage::Emit};
            code = EmitSPIRV(profile, runtime_info, program, binding);
        }
        device.SaveShader(code);
        {
            const PipelineStats::ScopedTimer module_timer{PipelineStats::Kind::Graphics,
                                                          PipelineStats::Stage::Module};
            (*modules)[stage_index] = BuildShader(device, code);
        }

        // Text log + .spv dump. Text log is gated by gpu_log_level != Off; .spv dump
        // is independent and gated only by gpu_log_shader_dumps.
        const bool should_log = GPU::Logging::IsActive();
        const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
        if (should_log || should_dump) {
            static constexpr std::array stage_names{"vertex", "tess_control", "tess_eval", "geometry", "fragment"};
            const std::string shader_name = fmt::format("shader_{:016x}_{}", key.unique_hashes[index], stage_names[stage_index]);
            if (should_log) {
                const std::string shader_info = fmt::format("SPIR-V size: {} bytes, hash: {:016x}",
                    code.size() * sizeof(u32), key.unique_hashes[index]);
                GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
            }
            if (should_dump) {
                GPU::Logging::DumpSpirvShader(key.unique_hashes[index],
                                              std::span<const u32>(code.data(), code.size()));
            }
        }

        if (device.HasDebuggingToolAttached()) {
            const std::string name{fmt::format("Shader {:016x}", key.unique_hashes[index])};
            (*modules)[stage_index].SetObjectNameEXT(name.c_str());
        }
        previous_stage = &program;
    }

    auto shaders{std::make_shared<ReusableShaders>()};
    shaders->modules = std::move(modules);
    shaders->mesh = std::move(mesh_emulation);
    for (size_t stage = 0; stage < infos.size(); ++stage) {
        if (infos[stage]) {
            shaders->infos[stage] = *infos[stage];
        }
    }
    for (RecordingEnvironment& recorder : recorders) {
        shaders->reads.push_back(recorder.TakeReads());
    }
    return shaders;
}

namespace {
// Pipelines built on the GPU thread at run time (shader translation; the driver compile is on
// workers): every one over 2 ms is logged, and the total every 10 s, to tell how much of the
// stutter on new content is translation.
void ReportRuntimePipeline(const char* kind, std::chrono::steady_clock::time_point begin) {
    static std::chrono::steady_clock::duration total{};
    static u32 count{}, logged{};
    static auto window = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    const auto elapsed = now - begin;
    total += elapsed;
    ++count;
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    if (elapsed > std::chrono::milliseconds{2} && logged < 400) {
        ++logged;
        LOG_INFO(Render_Vulkan, "{} pipeline built on the GPU thread in {:.1f} ms", kind, ms(elapsed));
    }
    if (now - window > std::chrono::seconds{10}) {
        LOG_INFO(Render_Vulkan, "Runtime pipelines in the last 10 s: {} built, {:.1f} ms on the GPU thread",
                 count, ms(total));
        total = {};
        count = 0;
        window = now;
    }
}

// Graphics pipelines translated on worker threads: what they still cost the GPU thread
// (environments and snapshots, waiting within the budget) and the workers, logged every 10 s.
// Used on the GPU thread only.
class TranslationReport {
public:
    using Duration = std::chrono::steady_clock::duration;

    void Queued(Duration preparation, size_t snapshot_bytes) {
        ++queued;
        preparation_time += preparation;
        copied_bytes += snapshot_bytes;
        LogEvery10Seconds();
    }

    void NotDetached() {
        ++not_detached;
        LogEvery10Seconds();
    }

    void Waited(Duration wait, bool in_time) {
        wait_time += wait;
        if (in_time) {
            ++ready_in_time;
        }
        LogEvery10Seconds();
    }

    void Adopted(Duration build) {
        ++adopted;
        build_time += build;
        LogEvery10Seconds();
    }

private:
    void LogEvery10Seconds() {
        const auto now = std::chrono::steady_clock::now();
        if (now - window < std::chrono::seconds{10}) {
            return;
        }
        const auto ms = [](Duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
        LOG_INFO(Render_Vulkan,
                 "Graphics pipelines translated on workers in the last 10 s: {} queued ({} KiB "
                 "of state copied), {} ready within the wait budget, {} adopted ({:.1f} ms on "
                 "workers), {} built on the GPU thread (texture pool not contiguous); GPU "
                 "thread: {:.1f} ms preparing, {:.1f} ms waiting",
                 queued, copied_bytes / 1024, ready_in_time, adopted, ms(build_time),
                 not_detached, ms(preparation_time), ms(wait_time));
        // Start a new window.
        *this = TranslationReport{};
    }

    u32 queued{};
    u32 not_detached{};
    u32 ready_in_time{};
    u32 adopted{};
    size_t copied_bytes{};
    Duration preparation_time{};
    Duration wait_time{};
    Duration build_time{};
    std::chrono::steady_clock::time_point window{std::chrono::steady_clock::now()};
};

TranslationReport& GetTranslationReport() {
    static TranslationReport report;
    return report;
}
} // Anonymous namespace

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipeline() {
    const auto begin = std::chrono::steady_clock::now();
    SCOPE_EXIT {
        ReportRuntimePipeline("Graphics", begin);
    };
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);

    main_pools.ReleaseContents();
    auto pipeline{
        CreateGraphicsPipeline(main_pools, graphics_key, environments.Span(), nullptr, true)};
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    SerializeGraphicsPipeline(graphics_key, std::move(environments.envs));
    QueueVulkanPipelineCacheFlush();
    return pipeline;
}

std::unique_ptr<GraphicsPipeline> PipelineCache::CreateGraphicsPipelineFromReusedShaders() {
    if (!HasReusableShaders(graphics_key)) {
        return nullptr;
    }
    const auto begin = std::chrono::steady_clock::now();
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);
    auto pipeline{CreateGraphicsPipeline(main_pools, graphics_key, environments.Span(), nullptr,
                                         true, false)};
    if (!pipeline) {
        return nullptr;
    }
    ReportRuntimePipeline("Graphics (reused shaders)", begin);
    if (!pipeline_cache_filename.empty()) {
        SerializeGraphicsPipeline(graphics_key, std::move(environments.envs));
        QueueVulkanPipelineCacheFlush();
    }
    return pipeline;
}

void PipelineCache::SerializeGraphicsPipeline(const GraphicsPipelineCacheKey& key,
                                              GraphicsEnvironmentArray envs) {
    serialization_thread.QueueWork([this, key, envs = std::move(envs)] {
        boost::container::static_vector<const GenericEnvironment*, Maxwell::MaxShaderProgram>
            env_ptrs;
        for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
            if (key.unique_hashes[index] != 0) {
                env_ptrs.push_back(&envs[index]);
            }
        }
        SerializePipeline(key, env_ptrs, pipeline_cache_filename, CACHE_VERSION);
    });
}

// Asynchronous translation of native graphics pipelines (NX2_SHADER_STUTTER.md).
//
// The GPU thread used to translate a new pipeline (Maxwell code to IR to SPIR-V) before its
// draw, ~2-4 ms each. Now it builds the environments, detaches them from the 3D engine (copies
// what translation reads, see GraphicsEnvironment::Detach) and queues the translation and the
// driver compile on translation_workers. It then waits up to translation_wait_budget for the
// result; if the pipeline is not ready by then the draw is skipped, like a draw whose driver
// compile is not done yet, and a later draw adopts the pipeline.
//
// Only native (Switch 2) programs take this path: their code was lowered when the shader cache
// met them, so translation never reads guest memory for instructions. Compute pipelines are
// translated on the GPU thread unless EDEN_NX2_ASYNC_TRANSLATION_COMPUTE=1
// (TranslateComputeOnWorker): only their driver compile is asynchronous (WaitForUnbuiltDispatch).
bool PipelineCache::CanTranslateAsynchronously() const {
    if (!use_async_translation || !CanSkipDraw()) {
        return false;
    }
    if (!maxwell3d->GetNativeMacroEngine().native_turing) {
        return false;
    }
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (graphics_key.unique_hashes[index] == 0) {
            continue;
        }
        if (!shader_infos[index] || !shader_infos[index]->lowered_native) {
            return false;
        }
    }
    return true;
}

std::optional<std::future<void>> PipelineCache::QueueGraphicsTranslation() {
    const auto begin = std::chrono::steady_clock::now();
    GraphicsEnvironments environments;
    GetGraphicsEnvironments(environments, graphics_key.unique_hashes);

    size_t snapshot_bytes{};
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (graphics_key.unique_hashes[index] == 0) {
            continue;
        }
        if (!environments.envs[index].Detach(device_memory)) {
            GetTranslationReport().NotDetached();
            return std::nullopt;
        }
        snapshot_bytes += environments.envs[index].SnapshotSizeBytes();
    }

    std::promise<void> done;
    std::future<void> result{done.get_future()};
    translating_graphics.insert(graphics_key);
    translation_workers.QueueWork([this, key = graphics_key, envs = std::move(environments.envs),
                                   done = std::move(done)]() mutable {
        TranslateGraphicsPipeline(key, std::move(envs), std::move(done));
    });
    GetTranslationReport().Queued(std::chrono::steady_clock::now() - begin, snapshot_bytes);
    return result;
}

bool PipelineCache::WaitForGraphicsTranslation(std::future<void>& done) {
    // Waiting only helps when the job starts right away: behind a backlog it would spend the
    // whole budget without getting the pipeline.
    std::chrono::microseconds budget{translation_wait_budget};
    const bool bounded = native_draw_wait == NativeDrawWait::Bounded;
    if (bounded) {
        budget = std::min(budget, native_draw_wait_left);
    }
    if (budget.count() <= 0 || NumTranslating() > num_translation_threads) {
        return false;
    }
    const auto begin = std::chrono::steady_clock::now();
    const bool in_time = done.wait_for(budget) == std::future_status::ready;
    const auto waited = std::chrono::steady_clock::now() - begin;
    if (bounded) {
        ChargeNativeDrawWait(waited);
    }
    GetTranslationReport().Waited(waited, in_time);
    if (!in_time) {
        return false;
    }
    AdoptTranslatedPipelines();
    return graphics_cache.contains(graphics_key);
}

void PipelineCache::TranslateGraphicsPipeline(const GraphicsPipelineCacheKey& key,
                                              GraphicsEnvironmentArray envs,
                                              std::promise<void> done) {
    const PipelineStats::ScopedRole stats_role{PipelineStats::Role::Xlate};
    const auto begin = std::chrono::steady_clock::now();
    ShaderPools pools;
    boost::container::static_vector<Shader::Environment*, Maxwell::MaxShaderProgram> env_ptrs;
    for (size_t index = 0; index < Maxwell::MaxShaderProgram; ++index) {
        if (key.unique_hashes[index] != 0) {
            env_ptrs.push_back(&envs[index]);
        }
    }
    std::unique_ptr<GraphicsPipeline> pipeline;
    try {
        // Not built in parallel: the driver compile runs here too, so the pipeline can be drawn
        // with as soon as the GPU thread adopts it.
        pipeline = CreateGraphicsPipeline(pools, key, MakeSpan(env_ptrs), nullptr, false);
    } catch (const std::exception& exception) {
        // Shader errors are handled inside; nothing else may end the worker thread.
        LOG_ERROR(Render_Vulkan, "Graphics pipeline translation failed: {}", exception.what());
    }
    {
        std::scoped_lock lock{translated_mutex};
        translated_graphics.push_back({
            .key = key,
            .pipeline = std::move(pipeline),
            .envs = std::move(envs),
            .build_time = std::chrono::steady_clock::now() - begin,
        });
        num_translated.store(translated_graphics.size() + translated_compute.size(),
                             std::memory_order_release);
    }
    // Signalled after the lock is released: the GPU thread may be waiting to adopt this result.
    done.set_value();
}

void PipelineCache::AdoptTranslatedPipelines() {
    std::vector<TranslatedGraphicsPipeline> translated;
    std::vector<TranslatedComputePipeline> compute;
    {
        std::scoped_lock lock{translated_mutex};
        translated.swap(translated_graphics);
        compute.swap(translated_compute);
        num_translated.store(0, std::memory_order_relaxed);
    }
    for (TranslatedGraphicsPipeline& result : translated) {
        translating_graphics.erase(result.key);
        GetTranslationReport().Adopted(result.build_time);
        // What CreateGraphicsPipeline() does after building on the GPU thread.
        if (result.pipeline && !pipeline_cache_filename.empty()) {
            SerializeGraphicsPipeline(result.key, std::move(result.envs));
            QueueVulkanPipelineCacheFlush();
        }
        graphics_cache.emplace(result.key, std::move(result.pipeline));
    }
    for (TranslatedComputePipeline& result : compute) {
        const auto translating{translating_compute.find(result.key)};
        const u32 skipped{translating->second};
        translating_compute.erase(translating);
        LOG_INFO(Render_Vulkan, "Compute pipeline {:016x} {} after {:.1f} ms on a worker",
                 result.key.unique_hash,
                 result.needs_gpu_thread ? "reads guest memory, left to the GPU thread"
                 : result.pipeline       ? "translated"
                                         : "failed",
                 std::chrono::duration<double, std::milli>(result.build_time).count());
        if (result.needs_gpu_thread) {
            compute_on_gpu_thread.insert(result.key);
            continue;
        }
        if (result.pipeline) {
            SetSkipUnwritten(*result.pipeline, result.key.unique_hash);
            result.pipeline->NoteSkipsBefore(skipped);
            if (!pipeline_cache_filename.empty()) {
                SerializeComputePipeline(result.key, std::move(result.env));
                QueueVulkanPipelineCacheFlush();
            }
        }
        compute_cache.emplace(result.key, std::move(result.pipeline));
    }
}

// On the GPU thread stay HMMA programs (a failed build has to give KeplerCompute its stand-in) and
// those that write buffers (their dispatches must not be skipped).
bool PipelineCache::CanTranslateAsynchronously(const ShaderInfo& shader) const {
    return use_async_translation && native_draw_wait != NativeDrawWait::Full &&
           kepler_compute->IsNativeMode() && shader.lowered_native &&
           !shader.lowered_native->matrix_multiply && !shader.lowered_native->writes_buffers &&
           TranslatesComputeOnWorkers();
}

bool PipelineCache::TranslateComputeOnWorker(const ComputePipelineCacheKey& key,
                                             const ShaderInfo& shader) {
    if (compute_on_gpu_thread.contains(key)) {
        return true;
    }
    if (const auto it{translating_compute.find(key)}; it != translating_compute.end()) {
        ++it->second;
        NoteNativeSkip(false);
        return false;
    }
    ComputeEnvironment env{*kepler_compute, *gpu_memory, kepler_compute->regs.code_loc.Address(),
                           kepler_compute->launch_description.program_start, shader.lowered_native};
    env.SetCachedSize(shader.size_bytes);
    if (!env.Detach(device_memory)) {
        return true;
    }
    std::promise<void> promise;
    const std::future<void> done{promise.get_future()};
    translating_compute.emplace(key, 0U);
    translation_workers.QueueWork(
        [this, key, env_ = std::move(env), promise_ = std::move(promise)]() mutable {
            TranslateComputePipeline(key, std::move(env_), std::move(promise_));
        });

    // As WaitForGraphicsTranslation.
    std::chrono::microseconds budget{translation_wait_budget};
    const bool bounded = native_draw_wait == NativeDrawWait::Bounded;
    if (bounded) {
        budget = std::min(budget, native_draw_wait_left);
    }
    if (budget.count() > 0 && NumTranslating() <= num_translation_threads) {
        const auto begin = std::chrono::steady_clock::now();
        const bool in_time = done.wait_for(budget) == std::future_status::ready;
        if (bounded) {
            ChargeNativeDrawWait(std::chrono::steady_clock::now() - begin);
        }
        if (in_time) {
            AdoptTranslatedPipelines();
            return true;
        }
    }
    LOG_INFO(Render_Vulkan, "Compute pipeline {:016x} is being translated: skipping its dispatches",
             key.unique_hash);
    ++translating_compute.find(key)->second;
    NoteNativeSkip(false);
    return false;
}

void PipelineCache::TranslateComputePipeline(const ComputePipelineCacheKey& key,
                                             ComputeEnvironment env, std::promise<void> done) {
    const PipelineStats::ScopedRole stats_role{PipelineStats::Role::Xlate};
    const auto begin = std::chrono::steady_clock::now();
    ShaderPools pools;
    std::unique_ptr<ComputePipeline> pipeline;
    bool needs_gpu_thread = false;
    try {
        // The driver compile goes to the pipeline workers: it can take seconds, and would hold up
        // the graphics translations queued here.
        pipeline = CreateComputePipeline(pools, key, env, nullptr, true);
    } catch (const VideoCommon::DetachedMemoryRead&) {
        needs_gpu_thread = true;
    } catch (const std::exception& exception) {
        LOG_ERROR(Render_Vulkan, "Compute pipeline translation failed: {}", exception.what());
    }
    {
        std::scoped_lock lock{translated_mutex};
        translated_compute.push_back({
            .key = key,
            .pipeline = std::move(pipeline),
            .env = std::move(env),
            .needs_gpu_thread = needs_gpu_thread,
            .build_time = std::chrono::steady_clock::now() - begin,
        });
        num_translated.store(translated_graphics.size() + translated_compute.size(),
                             std::memory_order_release);
    }
    done.set_value();
}

void PipelineCache::SerializeComputePipeline(const ComputePipelineCacheKey& key,
                                             ComputeEnvironment env) {
    serialization_thread.QueueWork([this, key, env_ = std::move(env)] {
        SerializePipeline(key, std::array<const GenericEnvironment*, 1>{&env_},
                          pipeline_cache_filename, CACHE_VERSION);
    });
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipeline(
    const ComputePipelineCacheKey& key, const ShaderInfo* shader) {
    const auto begin = std::chrono::steady_clock::now();
    SCOPE_EXIT {
        ReportRuntimePipeline("Compute", begin);
    };
    const GPUVAddr program_base{kepler_compute->regs.code_loc.Address()};
    const auto& qmd{kepler_compute->launch_description};
    ComputeEnvironment env{*kepler_compute, *gpu_memory, program_base, qmd.program_start,
                           shader->lowered_native};
    env.SetCachedSize(shader->size_bytes);

    main_pools.ReleaseContents();
    auto pipeline{CreateComputePipeline(main_pools, key, env, nullptr, true)};
    if (!pipeline || pipeline_cache_filename.empty()) {
        return pipeline;
    }
    SerializeComputePipeline(key, std::move(env));
    QueueVulkanPipelineCacheFlush();
    return pipeline;
}

std::unique_ptr<ComputePipeline> PipelineCache::CreateComputePipeline(
    ShaderPools& pools, const ComputePipelineCacheKey& key, Shader::Environment& env,
    PipelineStatistics* statistics, bool build_in_parallel) try {
    auto hash = key.Hash();
    if (device.HasBrokenCompute()) {
        LOG_ERROR(Render_Vulkan, "Skipping {:#016x}", hash);
        return nullptr;
    }

    LOG_DEBUG(Render_Vulkan, "{:#016x}", hash);
    PipelineStats::NotePipeline(PipelineStats::Kind::Compute, key.unique_hash);

    std::optional<PipelineStats::ScopedTimer> translate_timer;
    translate_timer.emplace(PipelineStats::Kind::Compute, PipelineStats::Stage::Translate);
    PipelineStats::NoteTranslation(PipelineStats::Kind::Compute, 5, key.unique_hash);
    Shader::Maxwell::Flow::CFG cfg{env, pools.flow_block, env.StartAddress()};

    // Dump it before error.
    if (Settings::values.dump_guest_shaders) {
        env.Dump(hash, key.unique_hash);
    }

    auto program{TranslateProgram(pools.inst, pools.block, env, cfg, host_info)};
    translate_timer.reset();
    const VkDriverIdKHR driver_id = device.GetDriverID();
    const bool needs_shared_mem_clamp =
        driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY ||
        driver_id == VK_DRIVER_ID_ARM_PROPRIETARY;
    const u32 max_shared_memory = device.GetMaxComputeSharedMemorySize();
    if (needs_shared_mem_clamp && program.shared_memory_size > max_shared_memory) {
        LOG_WARNING(Render_Vulkan,
                    "Compute shader {:#016x} requests {}KB shared memory but device max is {}KB - clamping",
                    key.unique_hash,
                    program.shared_memory_size / 1024,
                    max_shared_memory / 1024);
        program.shared_memory_size = max_shared_memory;
    }
    std::vector<u32> code;
    {
        const PipelineStats::ScopedTimer emit_timer{PipelineStats::Kind::Compute,
                                                    PipelineStats::Stage::Emit};
        code = EmitSPIRV(profile, program);
    }
    device.SaveShader(code);
    vk::ShaderModule spv_module;
    {
        const PipelineStats::ScopedTimer module_timer{PipelineStats::Kind::Compute,
                                                      PipelineStats::Stage::Module};
        spv_module = BuildShader(device, code);
    }

    // Text log + .spv dump. Same split as the graphics path.
    const bool should_log = GPU::Logging::IsActive();
    const bool should_dump = Settings::values.gpu_log_shader_dumps.GetValue();
    if (should_log || should_dump) {
        const std::string shader_name = fmt::format("shader_{:016x}_compute", key.unique_hash);
        if (should_log) {
            const std::string shader_info = fmt::format("SPIR-V size: {} bytes, hash: {:016x}",
                code.size() * sizeof(u32), key.unique_hash);
            GPU::Logging::GPULogger::GetInstance().LogShaderCompilation(shader_name, shader_info);
        }
        if (should_dump) {
            GPU::Logging::DumpSpirvShader(key.unique_hash,
                                          std::span<const u32>(code.data(), code.size()));
        }
    }

    if (device.HasDebuggingToolAttached()) {
        const auto name{fmt::format("Shader {:016x}", key.unique_hash)};
        spv_module.SetObjectNameEXT(name.c_str());
    }
    Common::ThreadWorker* const thread_worker{build_in_parallel ? &workers : nullptr};
    return std::make_unique<ComputePipeline>(device, scheduler, vulkan_pipeline_cache, descriptor_pool,
                                             guest_descriptor_queue, descriptor_buffer_ring,
                                             thread_worker, statistics,
                                             &shader_notify, program.info, std::move(spv_module),
                                             key.unique_hash);

} catch (const Shader::Exception& exception) {
    LOG_ERROR(Render_Vulkan, "Compute shader {:#x}: {}", env.ProgramAddress(),
              exception.what());
    return nullptr;
}

void PipelineCache::SerializeVulkanPipelineCache(const std::filesystem::path& filename,
                                                 const vk::PipelineCache& pipeline_cache,
                                                 u32 cache_version) try {
    // Written beside the cache and renamed over it: the emulator stopped mid-write left the cache
    // empty, and every later boot failed to read it.
    auto temporary = filename;
    temporary += ".tmp";
    std::ofstream file(temporary, std::ios::binary);
    file.exceptions(std::ifstream::failbit);
    if (!file.is_open()) {
        LOG_ERROR(Common_Filesystem, "Failed to open Vulkan driver pipeline cache file {}",
                  Common::FS::PathToUTF8String(filename));
        return;
    }
    file.write(VULKAN_CACHE_MAGIC_NUMBER.data(), VULKAN_CACHE_MAGIC_NUMBER.size())
        .write(reinterpret_cast<const char*>(&cache_version), sizeof(cache_version));

    size_t cache_size = 0;
    std::vector<char> cache_data;
    if (pipeline_cache) {
        pipeline_cache.Read(&cache_size, nullptr);
        cache_data.resize(cache_size);
        pipeline_cache.Read(&cache_size, cache_data.data());
    }
    file.write(cache_data.data(), cache_size);
    file.close();
    std::error_code error;
    std::filesystem::rename(temporary, filename, error);
    if (error) {
        LOG_ERROR(Common_Filesystem, "Failed to replace Vulkan driver pipeline cache file {}: {}",
                  Common::FS::PathToUTF8String(filename), error.message());
        std::filesystem::remove(temporary, error);
        return;
    }

    LOG_INFO(Render_Vulkan, "Vulkan driver pipelines cached at: {}",
             Common::FS::PathToUTF8String(filename));

} catch (const std::ios_base::failure& e) {
    LOG_ERROR(Common_Filesystem, "{}", e.what());
    if (!Common::FS::RemoveFile(filename)) {
        LOG_ERROR(Common_Filesystem, "Failed to delete Vulkan driver pipeline cache file {}",
                  Common::FS::PathToUTF8String(filename));
    }
}

vk::PipelineCache PipelineCache::LoadVulkanPipelineCache(const std::filesystem::path& filename,
                                                         u32 expected_cache_version) {
    const auto create_pipeline_cache = [this](size_t data_size, const void* data) {
        VkPipelineCacheCreateInfo pipeline_cache_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .initialDataSize = data_size,
            .pInitialData = data};
        return device.GetLogical().CreatePipelineCache(pipeline_cache_ci);
    };
    try {
        std::ifstream file(filename, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            return create_pipeline_cache(0, nullptr);
        }
        file.exceptions(std::ifstream::failbit);
        const auto end{file.tellg()};
        file.seekg(0, std::ios::beg);

        std::array<char, 8> magic_number;
        u32 cache_version;
        // A file cut short (the emulator stopped while writing it) would throw from the reads
        // below, and macOS's libc++ throws an ios_base::failure the handler doesn't match.
        if (static_cast<size_t>(end) < magic_number.size() + sizeof(cache_version)) {
            file.close();
            LOG_ERROR(Common_Filesystem, "Truncated Vulkan driver pipeline cache file, deleting it");
            Common::FS::RemoveFile(filename);
            return create_pipeline_cache(0, nullptr);
        }
        file.read(magic_number.data(), magic_number.size())
            .read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
        if (magic_number != VULKAN_CACHE_MAGIC_NUMBER || cache_version != expected_cache_version) {
            file.close();
            if (Common::FS::RemoveFile(filename)) {
                if (magic_number != VULKAN_CACHE_MAGIC_NUMBER) {
                    LOG_ERROR(Common_Filesystem, "Invalid Vulkan driver pipeline cache file");
                }
                if (cache_version != expected_cache_version) {
                    LOG_INFO(Common_Filesystem, "Deleting old Vulkan driver pipeline cache");
                }
            } else {
                LOG_ERROR(Common_Filesystem,
                          "Invalid Vulkan pipeline cache file and failed to delete it in \"{}\"",
                          Common::FS::PathToUTF8String(filename));
            }
            return create_pipeline_cache(0, nullptr);
        }

        static constexpr size_t header_size = magic_number.size() + sizeof(cache_version);
        const size_t cache_size = static_cast<size_t>(end) - header_size;
        std::vector<char> cache_data(cache_size);
        file.read(cache_data.data(), cache_size);

        LOG_INFO(Render_Vulkan,
                 "Loaded Vulkan driver pipeline cache: ", Common::FS::PathToUTF8String(filename));

        try {
            return create_pipeline_cache(cache_size, cache_data.data());
        } catch (const vk::Exception& e) {
            // The blob came from another driver or driver version and the driver rejects it:
            // start empty and drop the stale file so the next run doesn't retry it.
            LOG_ERROR(Render_Vulkan,
                      "Driver rejected the Vulkan pipeline cache file ({}), starting with an empty "
                      "cache and deleting it",
                      e.what());
            file.close();
            Common::FS::RemoveFile(filename);
            return create_pipeline_cache(0, nullptr);
        }

    } catch (const std::ios_base::failure& e) {
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        if (!Common::FS::RemoveFile(filename)) {
            LOG_ERROR(Common_Filesystem, "Failed to delete Vulkan driver pipeline cache file {}",
                      Common::FS::PathToUTF8String(filename));
        }

        return create_pipeline_cache(0, nullptr);
    }
}

} // namespace Vulkan
