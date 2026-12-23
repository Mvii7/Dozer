// SPDX-FileCopyrightText: Copyright 2026 Dozer Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <mutex>

#include "common/common_types.h"

namespace Tegra::Engines {

/// The last linear data that copies swizzled in the Switch 2 GOB order in titles with Switch 1
/// order textures. A texture first seen over one of them is read in the wrong order: the texture
/// cache did not know it yet when the copy asked (gob_order.h). Only for the log.
class Nx2GobWrites {
public:
    static void Note(GPUVAddr address, size_t size) {
        std::scoped_lock lock{mutex};
        writes[next] = {address, size};
        next = (next + 1) % writes.size();
    }

    static void Forget(GPUVAddr address, size_t size) {
        std::scoped_lock lock{mutex};
        for (Write& write : writes) {
            if (write.Overlaps(address, size)) {
                write = {};
            }
        }
    }

    [[nodiscard]] static bool Contains(GPUVAddr address, size_t size) {
        std::scoped_lock lock{mutex};
        for (const Write& write : writes) {
            if (write.Overlaps(address, size)) {
                return true;
            }
        }
        return false;
    }

private:
    struct Write {
        GPUVAddr address{};
        size_t size{};

        [[nodiscard]] bool Overlaps(GPUVAddr other, size_t other_size) const {
            return size != 0 && address < other + other_size && other < address + size;
        }
    };

    static inline std::mutex mutex;
    static inline std::array<Write, 1024> writes{};
    static inline size_t next{};
};

} // namespace Tegra::Engines
