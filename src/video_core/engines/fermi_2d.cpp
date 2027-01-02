// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <cstring>
#include <vector>
#include "common/assert.h"
#include "common/div_ceil.h"
#include "common/logging.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/sw_blitter/blitter.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/surface.h"
#include "video_core/textures/decoders.h"

using VideoCore::Surface::BytesPerBlock;
using VideoCore::Surface::PixelFormatFromRenderTargetFormat;

namespace Tegra::Engines {

using namespace Texture;

Fermi2D::Fermi2D(MemoryManager& memory_manager_) : memory_manager{memory_manager_} {
    sw_blitter = std::make_unique<Blitter::SoftwareBlitEngine>(memory_manager);
    // Nvidia's OpenGL driver seems to assume these values
    regs.src.depth = 1;
    regs.dst.depth = 1;

    execution_mask.reset();
    execution_mask[FERMI2D_REG_INDEX(pixels_from_memory.src_y0) + 1] = true;
    stage_is_fermi2d = true;
    stage_engine_name = "fermi2d";
}

Fermi2D::~Fermi2D() = default;

void Fermi2D::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

void Fermi2D::CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    ASSERT_MSG(method < Regs::NUM_REGS, "Invalid Fermi2D register, increase the size of the Regs structure");
    regs.reg_array[method] = method_argument;

    if (method == FERMI2D_REG_INDEX(pixels_from_memory.src_y0) + 1) {
        Blit();
    }
}

void Fermi2D::CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) {
    for (u32 i = 0; i < amount; ++i) {
        CallMethod(system, method, base_start[i], methods_pending - i <= 1);
    }
}

void Fermi2D::ConsumeSinkImpl(Core::System& system) {
    for (auto [method, value] : method_sink) {
        regs.reg_array[method] = value;
    }
    method_sink.clear();
}

void Fermi2D::Blit() {
    if (static const u64 trace_destination = [] {
            const char* value = std::getenv("EDEN_NX2_TRACE_DST");
            return value != nullptr ? std::strtoull(value, nullptr, 16) : 0ULL;
        }();
        trace_destination != 0 && regs.dst.Address() >= trace_destination &&
        regs.dst.Address() < trace_destination + (32ULL << 20)) {
        static u32 traced_destination{};
        if (traced_destination++ < 40) {
            LOG_INFO(HW_GPU, "nx2 2D blit to traced dst: {:#x} {}x{} -> {:#x} {}x{}",
                     regs.src.Address(), regs.src.width, regs.src.height, regs.dst.Address(),
                     regs.dst.width, regs.dst.height);
        }
    }
    if (static const bool trace = std::getenv("EDEN_NX2_RT_TRACE") != nullptr; trace) {
        static u32 traced{};
        if (traced++ < 64) {
            LOG_INFO(HW_GPU, "nx2 2D blit {:#x} {}x{} -> {:#x} {}x{}", regs.src.Address(),
                     regs.src.width, regs.src.height, regs.dst.Address(), regs.dst.width,
                     regs.dst.height);
        }
    }
    LOG_DEBUG(HW_GPU, "called. source address={:#x}, destination address={:#x}", regs.src.Address(), regs.dst.Address());

    UNIMPLEMENTED_IF_MSG(regs.operation != Operation::SrcCopy, "Operation is not copy");
    UNIMPLEMENTED_IF_MSG(regs.src.layer != 0, "Source layer is not zero");
    UNIMPLEMENTED_IF_MSG(regs.dst.layer != 0, "Destination layer is not zero");
    UNIMPLEMENTED_IF_MSG(regs.clip_enable != 0, "Clipped blit enabled");

    const auto& args = regs.pixels_from_memory;
    constexpr s64 null_derivative = 1ULL << 32;
    Surface src = regs.src;
    const auto bytes_per_pixel = BytesPerBlock(PixelFormatFromRenderTargetFormat(src.format));
    const bool delegate_to_gpu = src.width > 512 && src.height > 512 && bytes_per_pixel <= 8 &&
                                 src.format != regs.dst.format;

    auto srcX = args.src_x0;
    auto srcY = args.src_y0;
    if (args.sample_mode.origin == Origin::Corner) {
        srcX -= (args.du_dx >> 33) << 32;
        srcY -= (args.dv_dy >> 33) << 32;
    }

    Config config{
        .operation = regs.operation,
        .filter = args.sample_mode.filter,
        .must_accelerate =
            args.du_dx != null_derivative || args.dv_dy != null_derivative || delegate_to_gpu,
        .dst_x0 = args.dst_x0,
        .dst_y0 = args.dst_y0,
        .dst_x1 = args.dst_x0 + args.dst_width,
        .dst_y1 = args.dst_y0 + args.dst_height,
        .src_x0 = static_cast<s32>(srcX >> 32),
        .src_y0 = static_cast<s32>(srcY >> 32),
        .src_x1 = static_cast<s32>((srcX + args.du_dx * args.dst_width) >> 32),
        .src_y1 = static_cast<s32>((srcY + args.dv_dy * args.dst_height) >> 32),
    };

    const auto need_align_to_pitch =
        src.linear == Tegra::Engines::Fermi2D::MemoryLayout::Pitch &&
        static_cast<s32>(src.width) == config.src_x1 &&
        config.src_x1 > static_cast<s32>(src.pitch / bytes_per_pixel) && config.src_x0 > 0;
    if (need_align_to_pitch) {
        auto address = src.Address() + config.src_x0 * bytes_per_pixel;
        src.addr_upper = static_cast<u32>(address >> 32);
        src.addr_lower = static_cast<u32>(address);
        src.width -= config.src_x0;
        config.src_x1 -= config.src_x0;
        config.src_x0 = 0;
    }

    memory_manager.FlushCaching();
    static const bool stage_fermi2d = [] {
        const char* value = std::getenv("EDEN_NX2_STAGE_FERMI2D");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    if (stage_fermi2d) {
        rasterizer->PostSurfaceCopy(
            src, regs.dst, config,
            [](void* user, const Surface& s, const Surface& d, const Config& c) {
                auto* self = static_cast<Fermi2D*>(user);
                if (!self->CopyVolumeSliceInMemory(s, d, c)) {
                    Surface src_copy = s;
                    Surface dst_copy = d;
                    Config cfg_copy = c;
                    self->sw_blitter->Blit(src_copy, dst_copy, cfg_copy, *self->rasterizer);
                }
            },
            this);
        return;
    }
    if (!rasterizer->AccelerateSurfaceCopy(src, regs.dst, config)) {
        if (!CopyVolumeSliceInMemory(src, regs.dst, config)) {
            sw_blitter->Blit(src, regs.dst, config, *rasterizer);
        }
    }
}

// A whole-slice copy between two 3D surfaces of one format, size and block shape the texture
// cache holds no volumes for. The surface addresses point at the slices, so slice 0 of each
// view is the slice copied: its GOBs sit at the same offsets in both, and are moved as they are.
bool Fermi2D::CopyVolumeSliceInMemory(const Surface& src, const Surface& dst, const Config& config) {
    if (src.linear != MemoryLayout::BlockLinear || dst.linear != MemoryLayout::BlockLinear ||
        src.depth <= 1 || dst.depth <= 1 || src.layer != 0 || dst.layer != 0 ||
        src.format != dst.format || src.width != dst.width || src.height != dst.height ||
        src.block_height != dst.block_height || src.block_depth != dst.block_depth ||
        config.src_x0 != 0 || config.src_y0 != 0 || config.dst_x0 != 0 || config.dst_y0 != 0 ||
        config.src_x1 != static_cast<s32>(src.width) ||
        config.src_y1 != static_cast<s32>(src.height) ||
        config.dst_x1 != static_cast<s32>(dst.width) ||
        config.dst_y1 != static_cast<s32>(dst.height)) {
        return false;
    }
    constexpr u64 gob_size = 512;
    const u32 bytes_per_pixel = BytesPerBlock(PixelFormatFromRenderTargetFormat(src.format));
    const u64 gobs_x = Common::DivCeil(u64{src.width} * bytes_per_pixel, u64{64});
    const u64 gobs_per_block_y = u64{1} << src.block_height;
    const u64 blocks_y = Common::DivCeil(Common::DivCeil(u64{src.height}, u64{8}), gobs_per_block_y);
    const u64 block_size = gob_size << (src.block_height + src.block_depth);
    const u64 span = (blocks_y * gobs_x - 1) * block_size + gobs_per_block_y * gob_size;
    std::vector<u8> source(span);
    std::vector<u8> destination(span);
    memory_manager.ReadBlock(src.Address(), source.data(), span);
    memory_manager.ReadBlock(dst.Address(), destination.data(), span);
    for (u64 block = 0; block < blocks_y * gobs_x; ++block) {
        const u64 offset = block * block_size;
        std::memcpy(destination.data() + offset, source.data() + offset,
                    gobs_per_block_y * gob_size);
    }
    memory_manager.WriteBlock(dst.Address(), destination.data(), span);
    return true;
}

} // namespace Tegra::Engines
