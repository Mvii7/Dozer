// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_bug_probe.h"

namespace VideoCommon::Nx2BugProbe {
namespace {

/// The programs that make the 96x56 fog volumes, in the frame's order
constexpr std::array<u64, 8> FogPrograms{
    0x8ec4a46551a683b5ULL, 0xa5112eddeedae9ebULL, 0x098aa8f90cb4c569ULL, 0x9b930a7e944b96edULL,
    0x70675447b8b81e70ULL, 0x1f6504441b6b15eaULL, 0x0bdf40f68557fd05ULL, 0xcba04903f1e74e23ULL,
};
constexpr u32 StorageSlot = 0x100;    ///< Block::slot of the storage buffer behind c0[0x70]
constexpr u32 HeaderSlot = 0x200;     ///< plus the handle's constant buffer * 0x1000 + offset
constexpr size_t FramesKept = 240;
constexpr size_t FramesJudged = 48;
constexpr u32 MaxDumps = 4;

struct Block {
    u32 slot;
    GPUVAddr address;
    std::vector<u32> words;
    bool rewritten{}; ///< The game changed it before the frame's scene was done
};

struct Dispatch {
    u64 key;
    std::vector<Block> blocks;
};

struct Frame {
    u64 number;
    float brightness{-1.0f};
    std::vector<Dispatch> dispatches;
};

std::mutex mutex;
std::deque<Frame> frames{Frame{.number = 0}};
Tegra::MemoryManager* last_memory{};
u64 judged_frame{};
u32 reports{};
std::atomic<u64> meshes_checked{};
std::atomic<u64> meshes_damaged{};

const char* Value() {
    static const char* const value = std::getenv("EDEN_NX2_BUG_PROBE");
    return value;
}

void Dump(std::span<const Frame* const> kept) {
    const std::string directory{Value()};
    if (directory == "1") {
        return;
    }
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    std::ofstream file{std::filesystem::path{directory} / fmt::format("fog_{}.bin", reports),
                       std::ios::binary};
    const auto put = [&file](const auto& value) {
        file.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    for (const Frame* const frame : kept) {
        put(frame->number);
        put(frame->brightness);
        put(static_cast<u32>(frame->dispatches.size()));
        for (const Dispatch& dispatch : frame->dispatches) {
            put(dispatch.key);
            put(static_cast<u32>(dispatch.blocks.size()));
            for (const Block& block : dispatch.blocks) {
                put(block.address);
                put(block.slot);
                put(static_cast<u32>(block.rewritten));
                put(static_cast<u32>(block.words.size()));
                file.write(reinterpret_cast<const char*>(block.words.data()),
                           static_cast<std::streamsize>(block.words.size() * sizeof(u32)));
            }
        }
    }
}

bool Close(u32 lhs, u32 rhs) {
    if (lhs == rhs) {
        return true;
    }
    const f32 a = std::bit_cast<f32>(lhs);
    const f32 b = std::bit_cast<f32>(rhs);
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= 0.02f * (std::max)(std::abs(a), std::abs(b));
}

/// Whether flashes keep a rhythm, as the fog's do (every 4th frame): fires and camera cuts do not
bool IsRegular(std::span<const size_t> flashes) {
    if (flashes.size() < 6) {
        return false;
    }
    std::array<size_t, FramesJudged> gaps{};
    for (size_t i = 1; i < flashes.size(); ++i) {
        ++gaps[flashes[i] - flashes[i - 1]];
    }
    size_t regular = 0;
    for (size_t gap = 1; gap < 8; ++gap) {
        regular = (std::max)(regular, gaps[gap] + gaps[gap + 1]); // a skipped frame moves one
    }
    return regular * 4 >= (flashes.size() - 1) * 3;
}

/// Words that the two frames around a flash agree on and the flash does not
void Judge() {
    std::vector<const Frame*> kept;
    for (const Frame& frame : frames) {
        if (frame.brightness >= 0.0f) {
            kept.push_back(&frame);
        }
    }
    if (kept.size() < FramesJudged || kept.back()->number < judged_frame + FramesJudged) {
        return;
    }
    judged_frame = kept.back()->number;
    const std::span judged{std::span<const Frame* const>{kept}.last(FramesJudged)};
    std::vector<size_t> flashes;
    for (size_t i = 1; i + 1 < judged.size(); ++i) {
        const f32 around = (std::max)(judged[i - 1]->brightness, judged[i + 1]->brightness);
        if (judged[i]->brightness > around * 1.03f) {
            flashes.push_back(i);
        }
    }
    if (reports >= 16 || !IsRegular(flashes)) {
        return;
    }
    ++reports;
    std::string series;
    for (const Frame* const frame : judged) {
        series += fmt::format(" {:.4g}", frame->brightness);
    }
    LOG_WARNING(HW_GPU, "Fog probe: {} flashes in {} frames up to frame {}, brightness:{}",
                flashes.size(), judged.size(), judged.back()->number, series);

    // By dispatch in the frame, block and word
    std::map<std::tuple<size_t, u32, u32>, std::pair<u32, std::string>> odd;
    std::map<std::pair<size_t, u32>, u32> rewritten;
    std::map<std::pair<size_t, u32>, std::map<GPUVAddr, std::pair<u32, u32>>> places;
    size_t uneven = 0;
    for (size_t i = 0; i < judged.size(); ++i) {
        const bool flash = std::ranges::find(flashes, i) != flashes.end();
        for (size_t d = 0; d < judged[i]->dispatches.size(); ++d) {
            for (const Block& block : judged[i]->dispatches[d].blocks) {
                auto& [flashed, normal] = places[{d, block.slot}][block.address];
                ++(flash ? flashed : normal);
                rewritten[{d, block.slot}] += block.rewritten ? 1 : 0;
            }
        }
    }
    for (const size_t i : flashes) {
        const Frame& before = *judged[i - 1];
        const Frame& here = *judged[i];
        const Frame& after = *judged[i + 1];
        const size_t count = here.dispatches.size();
        if (before.dispatches.size() != count || after.dispatches.size() != count) {
            ++uneven;
            continue;
        }
        for (size_t d = 0; d < count; ++d) {
            const auto& blocks = here.dispatches[d].blocks;
            if (before.dispatches[d].blocks.size() != blocks.size() ||
                after.dispatches[d].blocks.size() != blocks.size()) {
                continue;
            }
            for (size_t b = 0; b < blocks.size(); ++b) {
                const auto& lhs = before.dispatches[d].blocks[b].words;
                const auto& mid = blocks[b].words;
                const auto& rhs = after.dispatches[d].blocks[b].words;
                const size_t words = (std::min)({lhs.size(), mid.size(), rhs.size()});
                for (size_t w = 0; w < words; ++w) {
                    if (!Close(lhs[w], rhs[w]) || Close(lhs[w], mid[w])) {
                        continue;
                    }
                    auto& [times, example] = odd[{d, blocks[b].slot, static_cast<u32>(w * 4)}];
                    if (times++ == 0) {
                        example = fmt::format(
                            "{:#x} ({:.5g}) between {:#x} ({:.5g}) and {:#x} ({:.5g})", mid[w],
                            std::bit_cast<f32>(mid[w]), lhs[w], std::bit_cast<f32>(lhs[w]), rhs[w],
                            std::bit_cast<f32>(rhs[w]));
                    }
                }
            }
        }
    }
    const auto name = [&](size_t d, u32 slot) {
        const auto& dispatches = judged[flashes.front()]->dispatches;
        return fmt::format("dispatch {} ({:016x}) {}", d,
                           d < dispatches.size() ? dispatches[d].key : 0,
                           slot >= HeaderSlot    ? fmt::format("texture header c{}+{:#x}",
                                                               (slot - HeaderSlot) >> 12,
                                                               (slot - HeaderSlot) & 0xfff)
                           : slot == StorageSlot ? std::string{"storage c0+0x70"}
                                                 : fmt::format("c{}", slot));
    };
    u32 lines = 0;
    for (const auto& [where, what] : odd) {
        const auto& [d, slot, offset] = where;
        if (what.first * 2 < flashes.size() || ++lines > 48) {
            continue;
        }
        LOG_WARNING(HW_GPU, "Fog probe: {} +{:#x} differs on {} of {} flashes: {}", name(d, slot),
                    offset, what.first, flashes.size(), what.second);
    }
    if (lines == 0) {
        LOG_WARNING(HW_GPU,
                    "Fog probe: no constant differs on the flashes ({} with another number of fog "
                    "dispatches)",
                    uneven);
    }
    for (const auto& [where, addresses] : places) {
        for (const auto& [address, counts] : addresses) {
            if (counts.first != 0 && counts.first >= counts.second && addresses.size() > 1) {
                LOG_WARNING(HW_GPU, "Fog probe: {} at {:#x} in {} flashes and {} other frames",
                            name(where.first, where.second), address, counts.first, counts.second);
            }
        }
    }
    for (const auto& [where, times] : rewritten) {
        if (times != 0) {
            LOG_WARNING(HW_GPU, "Fog probe: {} rewritten by the game during {} of {} frames",
                        name(where.first, where.second), times, judged.size());
        }
    }
    if (reports <= MaxDumps) {
        Dump(judged);
    }
}

struct Mesh {
    u64 checked_frame{};
    bool reported{};
};

} // Anonymous namespace

bool Enabled() {
    return Value() != nullptr && Value()[0] != '\0' && Value()[0] != '0';
}

void NoteDispatch(u64 native_key, std::span<const Constants> constants, GPUVAddr headers,
                  u32 header_limit, Tegra::MemoryManager& memory) {
    if (std::ranges::find(FogPrograms, native_key) == FogPrograms.end()) {
        return;
    }
    Dispatch dispatch{.key = native_key};
    const auto add = [&](u32 slot, GPUVAddr address, size_t bytes) -> const Block* {
        bytes &= ~size_t{3};
        if (address == 0 || bytes == 0 || !memory.IsFullyMappedRange(address, bytes)) {
            return nullptr;
        }
        Block& block = dispatch.blocks.emplace_back(Block{.slot = slot, .address = address});
        block.words.resize(bytes / sizeof(u32));
        memory.ReadBlockUnsafe(address, block.words.data(), bytes);
        return &block;
    };
    dispatch.blocks.reserve(constants.size() + 8);
    GPUVAddr storage{};
    std::vector<std::pair<u32, u32>> handles;
    for (const Constants& constant : constants) {
        const Block* const block =
            add(constant.slot, constant.address, (std::min<size_t>)(constant.size, 0x1000));
        if (block == nullptr) {
            continue;
        }
        const auto word = [&](u32 offset) {
            return offset / 4 < block->words.size() ? block->words[offset / 4] : 0U;
        };
        if (constant.slot == 0) {
            storage = word(0x70) | (GPUVAddr{word(0x74)} << 32);
            handles.emplace_back(HeaderSlot + 0x8, word(0x8));
        } else if (constant.slot == 3) {
            for (const u32 offset : {0x10U, 0x18U, 0x20U, 0x28U}) {
                handles.emplace_back(HeaderSlot + 0x3000 + offset, word(offset));
            }
        }
    }
    add(StorageSlot, storage, 0x4000);
    for (const auto& [slot, handle] : handles) {
        const u32 index = handle & 0xfffff;
        if (handle != 0 && index <= header_limit) {
            add(slot, headers + u64{index} * 32, 32);
        }
    }
    std::scoped_lock lock{mutex};
    last_memory = &memory;
    if (frames.back().dispatches.size() < 64) {
        frames.back().dispatches.push_back(std::move(dispatch));
    }
}

u64 EndFrame() {
    std::scoped_lock lock{mutex};
    Frame& frame = frames.back();
    std::vector<u32> now;
    for (Dispatch& dispatch : frame.dispatches) {
        for (Block& block : dispatch.blocks) {
            now.resize(block.words.size());
            last_memory->ReadBlockUnsafe(block.address, now.data(), now.size() * sizeof(u32));
            block.rewritten = now != block.words;
        }
    }
    const u64 number = frame.number;
    if (number % 1024 == 1023) {
        LOG_INFO(HW_GPU,
                 "Bug probe: frame {}, {} fog dispatches in it, brightness of frame {} {:.4g}, {} "
                 "fog reports; {} meshes checked, {} damaged",
                 number, frame.dispatches.size(), frames.front().number,
                 frames.front().brightness, reports, meshes_checked.load(), meshes_damaged.load());
    }
    frames.push_back(Frame{.number = number + 1});
    if (frames.size() > FramesKept) {
        frames.pop_front();
    }
    return number;
}

void NoteBrightness(u64 number, float brightness) {
    std::scoped_lock lock{mutex};
    for (Frame& frame : frames) {
        if (frame.number == number) {
            frame.brightness = brightness;
            break;
        }
    }
    Judge();
}

float MeanBrightness(std::span<const u32> texels) {
    const auto unpack = [](u32 value, u32 mantissa_bits) {
        const u32 mantissa = value & ((1U << mantissa_bits) - 1);
        const u32 exponent = (value >> mantissa_bits) & 0x1f;
        const f32 fraction = static_cast<f32>(mantissa) / static_cast<f32>(1U << mantissa_bits);
        return exponent == 0 ? std::ldexp(fraction, -14)
                             : std::ldexp(1.0f + fraction, static_cast<int>(exponent) - 15);
    };
    f64 sum = 0.0;
    for (const u32 texel : texels) {
        // Bounded: a few very bright pixels must not hide a change of the whole picture
        const f32 value = 0.2126f * unpack(texel & 0x7ff, 6) +
                          0.7152f * unpack((texel >> 11) & 0x7ff, 6) +
                          0.0722f * unpack(texel >> 22, 5);
        sum += value / (1.0f + value);
    }
    return texels.empty() ? 0.0f : static_cast<float>(sum / static_cast<f64>(texels.size()));
}

void NoteDraw(const Tegra::Engines::Maxwell3D& maxwell3d, Tegra::MemoryManager& memory) {
    const auto& regs = maxwell3d.regs;
    const auto& state = maxwell3d.draw_manager.draw_state;
    const auto& index = state.index_buffer;
    const auto& streams = regs.vertex_streams;
    // Skinned: positions as three floats, then bone indices and weights as four bytes each
    if (index.count < 3 || index.count > (1U << 20) ||
        index.format != Tegra::Engines::Maxwell3D::Regs::IndexFormat::UnsignedShort ||
        !streams[0].IsEnabled() || !streams[3].IsEnabled() || !streams[4].IsEnabled() ||
        streams[0].stride != 12 || streams[3].stride != 4 || streams[4].stride != 4) {
        return;
    }
    static std::unordered_map<u64, Mesh> meshes;
    static u64 checked_in_frame{};
    static u64 frame{};
    u64 now;
    {
        std::scoped_lock lock{mutex};
        now = frames.back().number;
    }
    if (now != frame) {
        frame = now;
        checked_in_frame = 0;
    }
    const GPUVAddr start = index.StartAddress() + u64{index.first} * sizeof(u16);
    Mesh& mesh = meshes[start ^ (u64{index.count} << 44)];
    if (mesh.reported || (mesh.checked_frame != 0 && now < mesh.checked_frame + 120) ||
        checked_in_frame >= 4) {
        return;
    }
    ++checked_in_frame;
    ++meshes_checked;
    mesh.checked_frame = now + 1;
    if (!memory.IsFullyMappedRange(start, index.count * sizeof(u16))) {
        return;
    }
    static std::vector<u16> indices;
    indices.resize(index.count);
    memory.ReadBlockUnsafe(start, indices.data(), indices.size() * sizeof(u16));
    std::ranges::sort(indices);
    indices.erase(std::ranges::unique(indices).begin(), indices.end());
    if (indices.back() == 0xffff) {
        indices.pop_back(); // primitive restart
    }
    if (indices.empty()) {
        return;
    }
    const s64 base = static_cast<s32>(state.base_index);
    const s64 first = indices.front() + base;
    const s64 count = indices.back() - indices.front() + 1;
    const GPUVAddr positions = streams[0].Address() + static_cast<u64>(first) * 12;
    const GPUVAddr weights = streams[4].Address() + static_cast<u64>(first) * 4;
    if (first < 0 || !memory.IsFullyMappedRange(positions, static_cast<size_t>(count) * 12) ||
        !memory.IsFullyMappedRange(weights, static_cast<size_t>(count) * 4)) {
        return;
    }
    static std::vector<std::array<f32, 3>> position_data;
    static std::vector<std::array<u8, 4>> weight_data;
    position_data.resize(static_cast<size_t>(count));
    weight_data.resize(static_cast<size_t>(count));
    memory.ReadBlockUnsafe(positions, position_data.data(), position_data.size() * 12);
    memory.ReadBlockUnsafe(weights, weight_data.data(), weight_data.size() * 4);
    u32 bad = 0;
    std::string examples;
    s64 lowest = 0;
    s64 highest = 0;
    for (const u16 value : indices) {
        const size_t vertex = static_cast<size_t>(value - indices.front());
        const auto& position = position_data[vertex];
        const auto& weight = weight_data[vertex];
        const u32 sum = u32{weight[0]} + weight[1] + weight[2] + weight[3];
        const bool finite = std::ranges::all_of(
            position, [](f32 axis) { return std::isfinite(axis) && std::abs(axis) < 10000.0f; });
        if (finite && sum >= 248 && sum <= 260) {
            continue;
        }
        if (bad++ == 0) {
            lowest = first + static_cast<s64>(vertex);
        }
        highest = first + static_cast<s64>(vertex);
        if (bad <= 6) {
            examples += fmt::format(" [{}: {} {} {}, weights {} {} {} {}]", highest, position[0],
                                    position[1], position[2], weight[0], weight[1], weight[2],
                                    weight[3]);
        }
    }
    // A mesh whose streams mean something else fails nearly everywhere: not damage
    static u32 logged{};
    if (bad == 0 || bad * 2 > indices.size() || logged >= 64) {
        return;
    }
    ++logged;
    ++meshes_damaged;
    mesh.reported = true;
    const auto& vs = regs.pipelines[1].reserved;
    LOG_WARNING(HW_GPU,
                "Mesh probe: {} of {} vertices damaged ({} to {}) in the mesh at index {:#x} x{}, "
                "positions {:#x}, bones {:#x}, weights {:#x}, vs {:#x}, frame {}:{}",
                bad, indices.size(), lowest, highest, start, index.count, streams[0].Address(),
                streams[3].Address(), streams[4].Address(),
                (u64{vs[0] & 0xff} << 32) | vs[1], now, examples);
}

} // namespace VideoCommon::Nx2BugProbe
