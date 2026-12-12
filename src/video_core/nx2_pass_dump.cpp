// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/stb.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_pass_dump.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/textures/decoders.h"

namespace VideoCommon::Nx2PassDump {
namespace {

using PF = VideoCore::Surface::PixelFormat;

std::mutex mutex;
std::vector<Surface> pending;
std::string label;
u32 sequence{};

const std::filesystem::path* Directory() {
    static const std::optional<std::filesystem::path> directory =
        []() -> std::optional<std::filesystem::path> {
        const char* const value = std::getenv("EDEN_NX2_TRACE_DUMP");
        if (value == nullptr) {
            return std::nullopt;
        }
        std::string text{value};
        std::erase(text, '"');
        std::filesystem::path path{text};
        std::error_code error;
        std::filesystem::create_directories(path, error);
        LOG_INFO(HW_GPU, "Pass dump: writing to {}{}", std::filesystem::absolute(path, error).string(),
                 error ? fmt::format(" (cannot create it: {})", error.message()) : "");
        return path;
    }();
    return directory ? &*directory : nullptr;
}

float Half(u32 bits) {
    const u32 exponent = (bits >> 10) & 0x1f, mantissa = bits & 0x3ff;
    const float sign = (bits & 0x8000) ? -1.0f : 1.0f;
    if (exponent == 0) {
        return sign * std::ldexp(static_cast<float>(mantissa), -24);
    }
    if (exponent == 31) {
        return mantissa ? std::numeric_limits<float>::quiet_NaN()
                        : sign * std::numeric_limits<float>::infinity();
    }
    return sign * std::ldexp(static_cast<float>(mantissa | 0x400), static_cast<int>(exponent) - 25);
}

// An unsigned float with a 5-bit exponent (B10G11R11)
float SmallFloat(u32 bits, u32 mantissa_bits) {
    const u32 exponent = bits >> mantissa_bits, mantissa = bits & ((1U << mantissa_bits) - 1);
    if (exponent == 31) {
        return mantissa ? std::numeric_limits<float>::quiet_NaN()
                        : std::numeric_limits<float>::infinity();
    }
    if (exponent == 0) {
        return std::ldexp(static_cast<float>(mantissa), -14 - static_cast<int>(mantissa_bits));
    }
    return std::ldexp(static_cast<float>(mantissa | (1U << mantissa_bits)),
                      static_cast<int>(exponent) - 15 - static_cast<int>(mantissa_bits));
}

/// The pixel's channels, and whether they are unbounded (float) values
std::optional<std::pair<std::array<float, 4>, bool>> Decode(PF format, const u8* pixel) {
    std::array<u32, 4> w{};
    std::memcpy(w.data(), pixel, VideoCore::Surface::BytesPerBlock(format));
    const auto unorm8 = [&](u32 shift) { return ((w[0] >> shift) & 0xff) / 255.0f; };
    const auto unorm16 = [](u32 bits) { return (bits & 0xffff) / 65535.0f; };
    switch (format) {
    case PF::A8B8G8R8_UNORM:
    case PF::A8B8G8R8_SRGB:
        return std::pair{std::array{unorm8(0), unorm8(8), unorm8(16), unorm8(24)}, false};
    case PF::B8G8R8A8_UNORM:
    case PF::B8G8R8A8_SRGB:
        return std::pair{std::array{unorm8(16), unorm8(8), unorm8(0), unorm8(24)}, false};
    case PF::R8_UNORM:
        return std::pair{std::array{unorm8(0), 0.0f, 0.0f, 1.0f}, false};
    case PF::R8G8_UNORM:
        return std::pair{std::array{unorm8(0), unorm8(8), 0.0f, 1.0f}, false};
    case PF::A2B10G10R10_UNORM:
        return std::pair{std::array{(w[0] & 0x3ff) / 1023.0f, ((w[0] >> 10) & 0x3ff) / 1023.0f,
                                    ((w[0] >> 20) & 0x3ff) / 1023.0f, (w[0] >> 30) / 3.0f},
                         false};
    case PF::R16_UNORM:
        return std::pair{std::array{unorm16(w[0]), 0.0f, 0.0f, 1.0f}, false};
    case PF::R16G16_UNORM:
        return std::pair{std::array{unorm16(w[0]), unorm16(w[0] >> 16), 0.0f, 1.0f}, false};
    case PF::R16G16B16A16_UNORM:
        return std::pair{std::array{unorm16(w[0]), unorm16(w[0] >> 16), unorm16(w[1]),
                                    unorm16(w[1] >> 16)},
                         false};
    case PF::B10G11R11_FLOAT:
        return std::pair{std::array{SmallFloat(w[0] & 0x7ff, 6), SmallFloat((w[0] >> 11) & 0x7ff, 6),
                                    SmallFloat(w[0] >> 22, 5), 1.0f},
                         true};
    case PF::R16_FLOAT:
        return std::pair{std::array{Half(w[0]), 0.0f, 0.0f, 1.0f}, true};
    case PF::R16G16_FLOAT:
        return std::pair{std::array{Half(w[0]), Half(w[0] >> 16), 0.0f, 1.0f}, true};
    case PF::R16G16B16A16_FLOAT:
    case PF::R16G16B16X16_FLOAT:
        return std::pair{std::array{Half(w[0]), Half(w[0] >> 16), Half(w[1]), Half(w[1] >> 16)},
                         true};
    case PF::R32_FLOAT:
        return std::pair{std::array{std::bit_cast<float>(w[0]), 0.0f, 0.0f, 1.0f}, true};
    case PF::R32G32_FLOAT:
        return std::pair{
            std::array{std::bit_cast<float>(w[0]), std::bit_cast<float>(w[1]), 0.0f, 1.0f}, true};
    case PF::R32G32B32A32_FLOAT:
        return std::pair{std::array{std::bit_cast<float>(w[0]), std::bit_cast<float>(w[1]),
                                    std::bit_cast<float>(w[2]), std::bit_cast<float>(w[3])},
                         true};
    case PF::R32_UINT:
        return std::pair{std::array{static_cast<float>(w[0]), 0.0f, 0.0f, 1.0f}, true};
    case PF::D16_UNORM: {
        const float depth = (w[0] & 0xffff) / 65535.0f;
        return std::pair{std::array{depth, depth, depth, 1.0f}, false};
    }
    case PF::D32_FLOAT:
    case PF::D32_FLOAT_S8_UINT: {
        const float depth = std::bit_cast<float>(w[0]);
        return std::pair{std::array{depth, depth, depth, 1.0f}, false};
    }
    case PF::X8_D24_UNORM:
    case PF::D24_UNORM_S8_UINT: {
        const float depth = (w[0] & 0xffffff) / 16777215.0f;
        return std::pair{std::array{depth, depth, depth, 1.0f}, false};
    }
    case PF::S8_UINT_D24_UNORM: {
        const float depth = (w[0] >> 8) / 16777215.0f;
        return std::pair{std::array{depth, depth, depth, 1.0f}, false};
    }
    default:
        return std::nullopt;
    }
}

void Dump(VideoCore::RasterizerInterface& rasterizer, Tegra::MemoryManager& memory,
          const Surface& surface, const std::string& name, u32 index) {
    const u32 bpp = VideoCore::Surface::BytesPerBlock(surface.format);
    if (bpp == 0 || bpp > 16 || surface.pitch_linear || surface.width == 0 ||
        surface.height == 0) {
        LOG_INFO(HW_GPU, "Pass dump {:04} {}: {:#x} {}x{} format {}: not read back", index, name,
                 surface.address, surface.width, surface.height,
                 static_cast<u32>(surface.format));
        return;
    }
    const u32 depth = std::max(1U, surface.depth);
    const size_t size = Tegra::Texture::CalculateSize(true, bpp, surface.width, surface.height,
                                                      depth, surface.block_height,
                                                      surface.block_depth);
    if (const auto device = memory.GpuToCpuAddress(surface.address)) {
        rasterizer.FlushRegion(*device, size, VideoCommon::CacheType::All);
    }
    std::vector<u8> tiled(size);
    memory.ReadBlockUnsafe(surface.address, tiled.data(), size);
    // Slices one under the other: a 2D image of width x (height * depth)
    const u32 height = surface.height * depth;
    std::vector<u8> linear(size_t{surface.width} * height * bpp);
    Tegra::Texture::UnswizzleTexture(linear, tiled, bpp, surface.width, surface.height, depth,
                                     surface.block_height, surface.block_depth, 1,
                                     memory.UsesNativeTiling());
    // Box-filtered to at most 960 pixels wide
    const u32 scale = std::max(1U, (surface.width + 959) / 960);
    const u32 out_w = std::max(1U, surface.width / scale);
    const u32 out_h = std::max(1U, height / scale);
    std::vector<std::array<double, 4>> sums(size_t{out_w} * out_h);
    std::array<double, 4> mean{};
    std::array<float, 4> max{};
    max.fill(-std::numeric_limits<float>::infinity());
    u64 invalid{}, finite{};
    bool is_float{};
    for (u32 y = 0; y < out_h * scale; ++y) {
        for (u32 x = 0; x < out_w * scale; ++x) {
            const auto decoded =
                Decode(surface.format, linear.data() + (size_t{y} * surface.width + x) * bpp);
            if (!decoded) {
                LOG_INFO(HW_GPU, "Pass dump {:04} {}: {:#x} {}x{} format {}: not decoded", index,
                         name, surface.address, surface.width, surface.height,
                         static_cast<u32>(surface.format));
                return;
            }
            is_float = decoded->second;
            const auto& value = decoded->first;
            if (std::ranges::any_of(value, [](float v) { return !std::isfinite(v); })) {
                ++invalid;
                continue;
            }
            ++finite;
            auto& sum = sums[size_t{y / scale} * out_w + x / scale];
            for (size_t c = 0; c < 4; ++c) {
                sum[c] += value[c];
                mean[c] += value[c];
                max[c] = std::max(max[c], value[c]);
            }
        }
    }
    for (auto& c : mean) {
        c = finite ? c / static_cast<double>(finite) : 0.0;
    }
    // Float values are shown as v / (1 + v), so values above 1 stay apart; NaN shows as magenta.
    std::vector<u8> rgb(sums.size() * 3);
    const double area = double(scale) * scale;
    for (size_t i = 0; i < sums.size(); ++i) {
        for (size_t c = 0; c < 3; ++c) {
            double v = sums[i][c] / area;
            if (is_float) {
                v = v > 0.0 ? v / (1.0 + v) : 0.0;
            }
            rgb[i * 3 + c] = static_cast<u8>(std::clamp(v, 0.0, 1.0) * 255.0 + 0.5);
        }
    }
    const std::filesystem::path file =
        *Directory() / fmt::format("{:04}_{}_{:x}_{}x{}x{}_f{}.png", index, name, surface.address,
                                   surface.width, surface.height, depth,
                                   static_cast<u32>(surface.format));
    std::vector<u8> png;
    stbi_write_png_to_func(
        [](void* context, void* data, int length) {
            auto& out = *static_cast<std::vector<u8>*>(context);
            out.insert(out.end(), static_cast<u8*>(data), static_cast<u8*>(data) + length);
        },
        &png, static_cast<int>(out_w), static_cast<int>(out_h), 3, rgb.data(),
        static_cast<int>(out_w * 3));
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!out) {
        LOG_WARNING(HW_GPU, "Pass dump: cannot write {}", file.string());
    }
    LOG_INFO(HW_GPU,
             "Pass dump {:04} {}: {:#x} {}x{} format {}: mean {:.4g} {:.4g} {:.4g} {:.4g}, max {:.4g} "
             "{:.4g} {:.4g} {:.4g}, {} NaN/inf of {}",
             index, name, surface.address, surface.width, surface.height,
             static_cast<u32>(surface.format), mean[0], mean[1], mean[2], mean[3], max[0], max[1],
             max[2], max[3], invalid, invalid + finite);
}

} // Anonymous namespace

bool Enabled() {
    return Directory() != nullptr;
}

bool TakeTrigger() {
    const std::filesystem::path* directory = Directory();
    if (directory == nullptr) {
        return false;
    }
    const std::filesystem::path trigger = *directory / "now";
    std::error_code error;
    if (!std::filesystem::exists(trigger, error)) {
        return false;
    }
    std::filesystem::remove(trigger, error);
    LOG_INFO(HW_GPU, "Pass dump: {} found, tracing the next frame from file {:04}",
             trigger.string(), sequence);
    return true;
}

bool Pending(GPUVAddr address) {
    std::scoped_lock lock{mutex};
    return std::ranges::any_of(pending, [address](const Surface& s) { return s.address == address; });
}

void SetLabel(std::string text) {
    std::scoped_lock lock{mutex};
    label = std::move(text);
}

void Add(const Surface& surface) {
    if (surface.address == 0) {
        return;
    }
    std::scoped_lock lock{mutex};
    if (std::ranges::none_of(pending,
                             [&](const Surface& s) { return s.address == surface.address; })) {
        pending.push_back(surface);
    }
}

void Flush(VideoCore::RasterizerInterface& rasterizer, Tegra::MemoryManager& memory) {
    std::vector<Surface> surfaces;
    std::string name;
    u32 index{};
    {
        std::scoped_lock lock{mutex};
        if (pending.empty()) {
            return;
        }
        surfaces.swap(pending);
        name = label;
        index = sequence++;
    }
    for (const Surface& surface : surfaces) {
        Dump(rasterizer, memory, surface, name, index);
    }
}

std::span<const std::pair<u32, u32>> ProbePoints() {
    static const std::vector<std::pair<u32, u32>> points = [] {
        std::vector<std::pair<u32, u32>> result;
        const char* text = std::getenv("EDEN_NX2_TRACE_PROBE");
        while (text != nullptr && *text != '\0') {
            char* end{};
            const unsigned long x = std::strtoul(text, &end, 10);
            if (end == text || *end != ',') {
                break;
            }
            text = end + 1;
            const unsigned long y = std::strtoul(text, &end, 10);
            if (end == text) {
                break;
            }
            result.emplace_back(static_cast<u32>(x), static_cast<u32>(y));
            text = *end == ';' ? end + 1 : end;
        }
        if (!result.empty()) {
            LOG_INFO(HW_GPU, "Pass dump: probing {} pixels", result.size());
        }
        return result;
    }();
    return points;
}

std::optional<std::array<float, 4>> ReadPixel(VideoCore::RasterizerInterface& rasterizer,
                                              Tegra::MemoryManager& memory, const Surface& surface,
                                              u32 x, u32 y) {
    const u32 bpp = VideoCore::Surface::BytesPerBlock(surface.format);
    if (bpp == 0 || bpp > 16 || surface.pitch_linear || x >= surface.width ||
        y >= surface.height) {
        return std::nullopt;
    }
    const size_t size = Tegra::Texture::CalculateSize(true, bpp, surface.width, surface.height, 1,
                                                      surface.block_height, surface.block_depth);
    if (const auto device = memory.GpuToCpuAddress(surface.address)) {
        rasterizer.FlushRegion(*device, size, VideoCommon::CacheType::All);
    }
    std::vector<u8> tiled(size);
    memory.ReadBlockUnsafe(surface.address, tiled.data(), size);
    std::array<u8, 16> pixel{};
    Tegra::Texture::UnswizzleSubrect(std::span{pixel.data(), bpp}, tiled, bpp, surface.width,
                                     surface.height, 1, x, y, 1, 1, surface.block_height,
                                     surface.block_depth, bpp, memory.UsesNativeTiling());
    const auto decoded = Decode(surface.format, pixel.data());
    return decoded ? std::optional{decoded->first} : std::nullopt;
}

} // namespace VideoCommon::Nx2PassDump
