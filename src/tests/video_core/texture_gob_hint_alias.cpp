// SPDX-FileCopyrightText: Copyright 2026 Dozer Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/util.h"

using namespace VideoCommon;
using VideoCore::Surface::PixelFormat;

namespace {
constexpr GPUVAddr Address = 0x100000;
constexpr VAddr CpuAddress = 0x200000;
constexpr auto AliasOptions = RelaxedOptions::Size | RelaxedOptions::Format;

// The scene as Eglantine's Tears of the Kingdom case has it: drawn 752 wide, sampled 740 wide.
ImageInfo Target() {
    ImageInfo info;
    info.format = PixelFormat::B10G11R11_FLOAT;
    info.type = ImageType::e2D;
    info.size = {752, 416, 1};
    info.block = {0, 4, 0};
    info.layer_stride = 1540096;
    info.maybe_unaligned_layer_stride = info.layer_stride;
    return info;
}

ImageInfo HintedChain() {
    ImageInfo info = Target();
    info.size = {740, 416, 1};
    info.resources.levels = 3;
    info.maxwell_gobs = true;
    info.layer_stride = CalculateLayerStride(info);
    info.maybe_unaligned_layer_stride = CalculateLayerSize(info);
    return info;
}
} // namespace

TEST_CASE("A target of another stride aliases a hinted chain's first level", "[video_core]") {
    ImageInfo target = Target();
    ImageInfo chain = HintedChain();
    REQUIRE(chain.layer_stride != target.layer_stride);
    const auto aliases = [&](RelaxedOptions options) {
        const ImageBase image{chain, Address, CpuAddress};
        return FindSubresource(target, image, Address, options, false, true).has_value();
    };
    CHECK(aliases(AliasOptions));
    // Lookups of an image to use as it is stay strict.
    CHECK_FALSE(aliases(RelaxedOptions{}));
    CHECK_FALSE(aliases(RelaxedOptions::Size));

    SECTION("the copy covers the shared pixels of level 0") {
        ImageBase image{chain, Address, CpuAddress};
        ImageBase attachment{target, Address, CpuAddress};
        REQUIRE(AddImageAlias(image, attachment, ImageId{1}, ImageId{2}));
        REQUIRE(image.aliased_images.size() == 1);
        REQUIRE(image.aliased_images[0].copies.size() == 1);
        const ImageCopy& copy = image.aliased_images[0].copies[0];
        CHECK(copy.dst_subresource.base_level == 0);
        CHECK(copy.extent == chain.size);
    }
    SECTION("not without the hint") {
        chain.maxwell_gobs = false;
        CHECK_FALSE(aliases(AliasOptions));
    }
    SECTION("not with another pitch") {
        target.size.width += 16;
        CHECK_FALSE(aliases(AliasOptions));
    }
    SECTION("not with another block height") {
        target.block.height = 3;
        CHECK_FALSE(aliases(AliasOptions));
    }
    SECTION("not with layers") {
        target.resources.layers = 2;
        CHECK_FALSE(aliases(AliasOptions));
    }
}

TEST_CASE("A read back image holds the GPU's output until the guest writes", "[video_core]") {
    ImageBase image{Target(), Address, CpuAddress};
    image.flags &= ~ImageFlagBits::CpuModified;
    CHECK_FALSE(image.HoldsGpuOutput());
    image.flags |= ImageFlagBits::GpuModified;
    image.first_gpu_write_frame = 1;
    CHECK(image.HoldsGpuOutput());
    image.flags &= ~ImageFlagBits::GpuModified;
    CHECK_FALSE(image.IsSafeGpuCopy());
    CHECK(image.HoldsGpuOutput());
    image.flags |= ImageFlagBits::CpuModified;
    CHECK_FALSE(image.HoldsGpuOutput());
}
