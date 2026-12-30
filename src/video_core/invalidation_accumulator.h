// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <utility>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

class InvalidationAccumulator {
public:
    InvalidationAccumulator() = default;
    ~InvalidationAccumulator() = default;

    void Add(GPUVAddr address, size_t size) noexcept {
        auto const end_address = start_address + accumulated_size;
        if (!(address >= start_address && address + size <= end_address)) {
            // Align the end first, then the start. Measuring the size from the original
            // address and only then pulling the start down ends the range address % 32
            // bytes early. A write that did not start on a 32-byte boundary lost that tail.
            const GPUVAddr aligned_end = (address + size + atomicity_size_mask) & atomicity_mask;
            address &= atomicity_mask;
            size = static_cast<size_t>(aligned_end - address);
            if (start_address == 0) {
                start_address = address;
                accumulated_size = size;
                // will now have collected as this point
            } else if (address <= end_address && aligned_end >= start_address) {
                const GPUVAddr new_start = address < start_address ? address : start_address;
                const GPUVAddr new_end = aligned_end > end_address ? aligned_end : end_address;
                start_address = new_start;
                accumulated_size = static_cast<size_t>(new_end - new_start);
            } else {
                buffer.emplace_back(start_address, accumulated_size);
                start_address = address;
                accumulated_size = size;
            }
        }
    }

    [[nodiscard]] bool Empty() const noexcept {
        return start_address == 0;
    }

    [[nodiscard]] bool Overlaps(GPUVAddr address, size_t size) const noexcept {
        if (start_address == 0 || size == 0) {
            return false;
        }
        const GPUVAddr end = address + size;
        if (address < start_address + accumulated_size && end > start_address) {
            return true;
        }
        for (const auto& [buf_start, buf_size] : buffer) {
            if (address < buf_start + buf_size && end > buf_start) {
                return true;
            }
        }
        return false;
    }

    template <typename F>
    [[nodiscard]] bool AnyOverlaps(F&& pred) const noexcept {
        if (start_address == 0) {
            return false;
        }
        if (pred(start_address, accumulated_size)) {
            return true;
        }
        for (const auto& [buf_start, buf_size] : buffer) {
            if (pred(buf_start, buf_size)) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool TakeSingleRange(GPUVAddr& out_address, size_t& out_size) noexcept {
        if (start_address == 0 || !buffer.empty()) {
            return false;
        }
        out_address = start_address;
        out_size = accumulated_size;
        start_address = 0;
        accumulated_size = 0;
        return true;
    }

    template <typename F>
    [[nodiscard]] bool InvalidateAll(F&& f) noexcept {
        if (start_address > 0) {
            for (auto [address, size] : buffer)
                f(address, size);
            f(start_address, accumulated_size);
            buffer.clear();
            start_address = 0;
            accumulated_size = 0;
            return true;
        }
        return false;
    }

private:
    static constexpr size_t atomicity_bits = 5;
    static constexpr size_t atomicity_size = 1ULL << atomicity_bits;
    static constexpr size_t atomicity_size_mask = atomicity_size - 1;
    static constexpr size_t atomicity_mask = ~atomicity_size_mask;
    std::vector<std::pair<VAddr, size_t>> buffer;
    GPUVAddr start_address = 0;
    size_t accumulated_size = 0;
};

} // namespace VideoCommon
