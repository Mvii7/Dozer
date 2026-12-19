// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstring>
#include "common/common_types.h"

namespace VideoCommon {

struct StorageDescriptor {
    GPUVAddr address;
    u64 next_qword;
};

/// Share ordinary memory reads with light draw tracking. The syncpoint shim affects
/// 32-bit tracking reads only, so keep the raw 64-bit binding reads for that range.
template <typename Memory>
StorageDescriptor ReadStorageDescriptor(Memory& memory, GPUVAddr address, u32* capture) {
    if (capture && memory.ReadWordsUnsafe(address, capture, 4)) {
        StorageDescriptor result;
        static_assert(sizeof(result) == 4 * sizeof(u32));
        std::memcpy(&result, capture, sizeof(result));
        return result;
    }
    const GPUVAddr gpu_addr = memory.template Read<u64>(address);
    return {gpu_addr, gpu_addr ? memory.template Read<u64>(address + 8) : 0};
}

} // namespace VideoCommon
