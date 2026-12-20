// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

namespace Vulkan {

/// Snapshot only the values consumed by the recording thread.
template <typename Primitive>
struct DynamicEnables {
    enum Bit : u32 { Bounds = 1, Test = 2, Write = 4, Stencil = 8, Topology = 16 };

    u32 changed{};
    u32 enabled{};
    Primitive topology{};

    void Set(Bit bit, bool value) {
        changed |= bit;
        if (value) {
            enabled |= bit;
        } else {
            enabled &= ~bit;
        }
    }

    void Apply(auto& commands) const {
        if (changed & Bounds) {
            commands.SetDepthBoundsTestEnableEXT((enabled & Bounds) != 0);
        }
        if (changed & Test) {
            commands.SetDepthTestEnableEXT((enabled & Test) != 0);
        }
        if (changed & Write) {
            commands.SetDepthWriteEnableEXT((enabled & Write) != 0);
        }
        if (changed & Stencil) {
            commands.SetStencilTestEnableEXT((enabled & Stencil) != 0);
        }
        if (changed & Topology) {
            commands.SetPrimitiveTopologyEXT(topology);
        }
    }
};

struct RasterChanges {
    bool cull;
    bool compare;
    bool front;

    int Count() const {
        return cull + compare + front;
    }

    void Apply(auto& commands, const auto& set_cull, const auto& set_compare,
               const auto& set_front) const {
        if (cull) {
            set_cull(commands);
        }
        if (compare) {
            set_compare(commands);
        }
        if (front) {
            set_front(commands);
        }
    }
};

} // namespace Vulkan
