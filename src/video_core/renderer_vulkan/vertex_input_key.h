// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>

#include "common/common_types.h"

namespace Vulkan {

// Only the layout goes to SetVertexInputEXT. Buffer addresses belong to the bind command.
struct VertexInputKey {
    std::array<u32, 32> formats;
    std::array<u32, 32> divisors;
    std::array<u16, 32> strides;
    u32 instanced{};

    bool operator==(const VertexInputKey&) const = default;

    template <typename Regs>
    static VertexInputKey Capture(const Regs& regs) {
        static_assert(Regs::NumVertexArrays == 32 && Regs::NumVertexAttributes == 32);
        VertexInputKey key;
        for (u32 i = 0; i < 32; ++i) {
            const auto& stream = regs.vertex_streams[i];
            const bool instance = regs.vertex_stream_instances.IsInstancingEnabled(i);
            key.formats[i] = regs.vertex_attrib_format[i].hex;
            key.strides[i] = static_cast<u16>(stream.stride);
            key.divisors[i] = instance ? stream.frequency : 1;
            key.instanced |= static_cast<u32>(instance) << i;
        }
        return key;
    }
};
static_assert(sizeof(VertexInputKey) == 324);

} // namespace Vulkan
