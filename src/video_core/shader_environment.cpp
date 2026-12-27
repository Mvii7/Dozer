// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <filesystem>
#include <cstring>
#include <string>
#include <fstream>
#include <memory>
#include <optional>
#include <utility>

#include "common/assert.h"
#include "common/cityhash.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/nx2_switch.h"
#include "common/settings.h"
#include <ranges>
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/program_override.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/memory_manager.h"
#include "video_core/renderer_vulkan/pipeline_stats.h"
#include "video_core/mkw_wave_workaround.h"
#include "video_core/shader_environment.h"
#include "video_core/texture_cache/format_lookup_table.h"
#include "video_core/textures/texture.h"

namespace VideoCommon {

constexpr std::array<char, 8> MAGIC_NUMBER{'y', 'u', 'z', 'u', 'c', 'a', 'c', 'h'};

constexpr size_t INST_SIZE = sizeof(u64);

using Maxwell = Tegra::Engines::Maxwell3D::Regs;

static u64 MakeCbufKey(u32 index, u32 offset) {
    return (static_cast<u64>(index) << 32) | offset;
}

// Guest memory words share the constant buffer words' map (and disk cache entries), under
// indices no constant buffer has.
static u64 MakeGpuWordKey(u64 gpu_addr) {
    return MakeCbufKey(0xC0000000U | static_cast<u32>(gpu_addr >> 32), static_cast<u32>(gpu_addr));
}

static Shader::TextureType ConvertTextureType(const Tegra::Texture::TICEntry& entry) {
    switch (entry.texture_type) {
    case Tegra::Texture::TextureType::Texture1D:
        return Shader::TextureType::Color1D;
    case Tegra::Texture::TextureType::Texture2D:
    case Tegra::Texture::TextureType::Texture2DNoMipmap:
        return entry.normalized_coords ? Shader::TextureType::Color2D
                                       : Shader::TextureType::Color2DRect;
    case Tegra::Texture::TextureType::Texture3D:
        return Shader::TextureType::Color3D;
    case Tegra::Texture::TextureType::TextureCubemap:
        return Shader::TextureType::ColorCube;
    case Tegra::Texture::TextureType::Texture1DArray:
        return Shader::TextureType::ColorArray1D;
    case Tegra::Texture::TextureType::Texture2DArray:
        return Shader::TextureType::ColorArray2D;
    case Tegra::Texture::TextureType::Texture1DBuffer:
        return Shader::TextureType::Buffer;
    case Tegra::Texture::TextureType::TextureCubeArray:
        return Shader::TextureType::ColorArrayCube;
    default:
        LOG_ERROR(Shader, "Invalid texture_type={}. Falling back to texture_type={}", static_cast<int>(entry.texture_type.Value()), Shader::TextureType::Color2D);
        return Shader::TextureType::Color2D;
    }
}

static Shader::TexturePixelFormat ConvertTexturePixelFormat(const Tegra::Texture::TICEntry& entry) {
    if (entry.HasNoFormat()) {
        // The texture cache binds the null view for it (IsValidEntry), an RGBA8 texture.
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    return static_cast<Shader::TexturePixelFormat>(
        PixelFormatFromTextureInfo(entry.format, entry.r_type, entry.g_type, entry.b_type,
                                   entry.a_type, entry.srgb_conversion));
}

static std::string_view StageToPrefix(Shader::Stage stage) {
    switch (stage) {
    case Shader::Stage::VertexB:
        return "vs";
    case Shader::Stage::TessellationControl:
        return "tc";
    case Shader::Stage::TessellationEval:
        return "te";
    case Shader::Stage::Geometry:
        return "gs";
    case Shader::Stage::Fragment:
        return "fs";
    case Shader::Stage::Compute:
        return "cs";
    case Shader::Stage::VertexA:
        return "va";
    case Shader::Stage::Task:
        return "ts";
    case Shader::Stage::Mesh:
        return "ms";
    default:
        return "uk";
    }
}

static void DumpImpl(u64 /*pipeline_hash*/, u64 shader_hash, std::span<const u64> code,
                     [[maybe_unused]] u32 read_highest, [[maybe_unused]] u32 read_lowest,
                     u32 initial_offset, Shader::Stage stage) {
    const auto dump_dir{Common::FS::GetEdenPath(Common::FS::EdenPath::DumpDir)};
    if (!Common::FS::CreateDir(dump_dir)) {
        LOG_ERROR(Common_Filesystem, "Failed to create dump directory");
        return;
    }
    const auto prefix = StageToPrefix(stage);
    const auto name{dump_dir /
                    fmt::format("{:016x}_{:016x}_{}.ash",
                                Settings::GetCurrentProgramID(), shader_hash, prefix)};
    std::fstream shader_file(name, std::ios::out | std::ios::binary);
    ASSERT(initial_offset % sizeof(u64) == 0);
    const size_t jump_index = initial_offset / sizeof(u64);
    const size_t code_size = code.size_bytes() - initial_offset;
    shader_file.write(reinterpret_cast<const char*>(&code[jump_index]), code_size);

    // + 1 instruction, due to the fact that we skip the final self branch instruction in the code,
    // but we need to consider it for padding, otherwise nvdisasm rages.
    const size_t padding_needed = (32 - ((code_size + INST_SIZE) % 32)) % 32;
    for (size_t i = 0; i < INST_SIZE + padding_needed; i++) {
        shader_file.put(0);
    }
}

GenericEnvironment::GenericEnvironment(Tegra::MemoryManager& gpu_memory_, GPUVAddr program_base_,
                                       u32 start_address_)
    : gpu_memory{&gpu_memory_}, program_base{program_base_} {
    start_address = start_address_;
}

GenericEnvironment::~GenericEnvironment() = default;

u32 GenericEnvironment::TextureBoundBuffer() const {
    return texture_bound;
}

u32 GenericEnvironment::LocalMemorySize() const {
    return local_memory_size;
}

u32 GenericEnvironment::SharedMemorySize() const {
    return shared_memory_size;
}

std::array<u32, 3> GenericEnvironment::WorkgroupSize() const {
    return workgroup_size;
}

u64 GenericEnvironment::ReadInstruction(u32 address) {
    read_lowest = (std::min)(read_lowest, address);
    read_highest = (std::max)(read_highest, address);

    if (address >= cached_lowest && address < cached_highest) {
        return code[(address - cached_lowest) / INST_SIZE];
    }
    if (native_source_size) {
        throw Shader::RuntimeError("Lowered native instruction address out of range: {:#x}", address);
    }
    has_unbound_instructions = true;
    return gpu_memory->Read<u64>(program_base + address);
}

u32 GenericEnvironment::TranslateProgramAddress(u32 address) const {
    if (const auto translated = Shader::Ampere::NativeProgramAddress(code, address)) return *translated;
    if (native_source_size || Shader::Ampere::HasNativeAddressMap(code))
        throw Shader::RuntimeError("Invalid native indirect branch address {:#x}", address);
    return address;
}

bool GenericEnvironment::HasNativeInstructions() const {
    return native_source_size || Shader::Ampere::HasNativeAddressMap(code);
}

std::optional<u64> GenericEnvironment::Analyze() {
    if (native_source_size) {
        // Include the converted header and a version tag to isolate this experimental ABI.
        return Common::CityHash64(reinterpret_cast<const char*>(code.data()),
                                  code.size() * sizeof(u64)) ^ 0x4f554e4345000002ULL;
    }
    const std::optional<u64> size{TryFindSize()};
    if (!size) {
        return std::nullopt;
    }
    cached_lowest = start_address;
    cached_highest = start_address + static_cast<u32>(*size);
    return Common::CityHash64(reinterpret_cast<const char*>(code.data()), *size);
}

void GenericEnvironment::SetCachedSize(size_t size_bytes) {
    if (native_source_size) {
        if (size_bytes != CachedSizeBytes()) {
            throw Shader::RuntimeError("Native shader changed while constructing pipeline");
        }
        return;
    }
    cached_lowest = start_address;
    cached_highest = start_address + static_cast<u32>(size_bytes);
    code.resize(CachedSizeWords());
    gpu_memory->ReadBlock(program_base + cached_lowest, code.data(), code.size() * sizeof(u64));
}

size_t GenericEnvironment::CachedSizeWords() const noexcept {
    return CachedSizeBytes() / INST_SIZE;
}

size_t GenericEnvironment::CachedSizeBytes() const noexcept {
    return static_cast<size_t>(cached_highest) - cached_lowest + INST_SIZE;
}

size_t GenericEnvironment::ReadSizeBytes() const noexcept {
    return read_highest - read_lowest + INST_SIZE;
}

std::optional<u32> GenericEnvironment::ReadGpuWord(u64 gpu_addr) {
    if (gpu_addr == 0 || (gpu_addr & 3) != 0 || (gpu_addr >> 56) != 0 ||
        !gpu_memory->IsFullyMappedRange(gpu_addr, sizeof(u32))) {
        return std::nullopt;
    }
    const u32 value{gpu_memory->Read<u32>(gpu_addr)};
    cbuf_values.emplace(MakeGpuWordKey(gpu_addr), value);
    return value;
}

bool GenericEnvironment::CanBeSerialized() const noexcept {
    return !has_unbound_instructions;
}

u64 GenericEnvironment::CalculateHash() const {
    const size_t size{ReadSizeBytes()};
    const auto data{std::make_unique<char[]>(size)};
    gpu_memory->ReadBlock(program_base + read_lowest, data.get(), size);
    return Common::CityHash64(data.get(), size);
}

void GenericEnvironment::Dump(u64 pipeline_hash, u64 shader_hash) {
    DumpImpl(pipeline_hash, shader_hash, code, read_highest, read_lowest, initial_offset, stage);
}

void GenericEnvironment::Serialize(std::ofstream& file) const {
    const u64 code_size{static_cast<u64>(CachedSizeBytes())};
    const u64 num_texture_types{static_cast<u64>(texture_types.size())};
    const u64 num_texture_pixel_formats{static_cast<u64>(texture_pixel_formats.size())};
    const u64 num_cbuf_values{static_cast<u64>(cbuf_values.size())};
    const u64 num_cbuf_replacement_values{static_cast<u64>(cbuf_replacements.size())};

    file.write(reinterpret_cast<const char*>(&code_size), sizeof(code_size))
        .write(reinterpret_cast<const char*>(&num_texture_types), sizeof(num_texture_types))
        .write(reinterpret_cast<const char*>(&num_texture_pixel_formats),
               sizeof(num_texture_pixel_formats))
        .write(reinterpret_cast<const char*>(&num_cbuf_values), sizeof(num_cbuf_values))
        .write(reinterpret_cast<const char*>(&num_cbuf_replacement_values),
               sizeof(num_cbuf_replacement_values))
        .write(reinterpret_cast<const char*>(&local_memory_size), sizeof(local_memory_size))
        .write(reinterpret_cast<const char*>(&texture_bound), sizeof(texture_bound))
        .write(reinterpret_cast<const char*>(&start_address), sizeof(start_address))
        .write(reinterpret_cast<const char*>(&cached_lowest), sizeof(cached_lowest))
        .write(reinterpret_cast<const char*>(&cached_highest), sizeof(cached_highest))
        .write(reinterpret_cast<const char*>(&viewport_transform_state),
               sizeof(viewport_transform_state))
        .write(reinterpret_cast<const char*>(&stage), sizeof(stage))
        .write(reinterpret_cast<const char*>(code.data()), code_size);
    for (const auto& [key, type] : texture_types) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&type), sizeof(type));
    }
    for (const auto& [key, format] : texture_pixel_formats) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&format), sizeof(format));
    }
    for (const auto& [key, type] : cbuf_values) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&type), sizeof(type));
    }
    for (const auto& [key, type] : cbuf_replacements) {
        file.write(reinterpret_cast<const char*>(&key), sizeof(key))
            .write(reinterpret_cast<const char*>(&type), sizeof(type));
    }
    if (stage == Shader::Stage::Compute) {
        file.write(reinterpret_cast<const char*>(&workgroup_size), sizeof(workgroup_size))
            .write(reinterpret_cast<const char*>(&shared_memory_size), sizeof(shared_memory_size));
    } else {
        file.write(reinterpret_cast<const char*>(&sph), sizeof(sph));
        if (stage == Shader::Stage::Geometry) {
            file.write(reinterpret_cast<const char*>(&gp_passthrough_mask),
                       sizeof(gp_passthrough_mask));
        }
        if (stage == Shader::Stage::Task || stage == Shader::Stage::Mesh) {
            file.write(reinterpret_cast<const char*>(mesh_registers.data()), sizeof(mesh_registers))
                .write(reinterpret_cast<const char*>(&mesh_primitive_header),
                       sizeof(mesh_primitive_header));
        }
    }
}

std::optional<u64> GenericEnvironment::TryFindSize() {
    static constexpr size_t BLOCK_SIZE = 0x1000;
    static constexpr size_t MAXIMUM_SIZE = 0x100000;

    static constexpr u64 SELF_BRANCH_A = 0xE2400FFFFF87000FULL;
    static constexpr u64 SELF_BRANCH_B = 0xE2400FFFFF07000FULL;

    static constexpr u64 EXIT_VALUE = 0xE30000000007000FULL;

    code.resize(MAXIMUM_SIZE / INST_SIZE);

    GPUVAddr guest_addr{program_base + start_address};
    size_t offset{0};
    size_t size{BLOCK_SIZE};
    while (size <= MAXIMUM_SIZE) {
        u64* const data = code.data() + offset / INST_SIZE;
        gpu_memory->ReadBlock(guest_addr, data, BLOCK_SIZE);
        for (size_t index = 0; index < BLOCK_SIZE; index += INST_SIZE) {
            const u64 inst = data[index / INST_SIZE];
            if (inst == SELF_BRANCH_A || inst == SELF_BRANCH_B) {
                return offset + index;
            }
            if (!is_proprietary_driver && inst == EXIT_VALUE) {
                return offset + index + INST_SIZE;
            }
        }
        guest_addr += BLOCK_SIZE;
        size += BLOCK_SIZE;
        offset += BLOCK_SIZE;
    }
    return std::nullopt;
}

template <typename ReadEntry>
Tegra::Texture::TICEntry GenericEnvironment::ReadTextureInfoWith(u32 tic_limit,
                                                                 bool via_header_index, u32 raw,
                                                                 ReadEntry&& read_entry) {
    auto handle{Tegra::Texture::TexturePair(raw, via_header_index)};
    handle.first = Tegra::Texture::TextureHeaderIndex(handle.first, tic_limit,
                                                      Settings::GetCurrentProgramID());
    Tegra::Texture::TICEntry entry;
    if (handle.first > tic_limit) {
        // Past the pool the bytes are not a descriptor and gave the shader a random texture type
        // and format (crashes and device losses on AMD). Compile for a plain 2D RGBA8 texture.
        static std::atomic<u32> warnings{};
        if (warnings.fetch_add(1, std::memory_order_relaxed) < 16) {
            LOG_WARNING(HW_GPU, "Texture handle {:#x} indexes past the descriptor pool (index {} > "
                                "limit {}) in program {:#x}; using a null 2D texture",
                        raw, handle.first, tic_limit, program_base);
        }
        entry.raw.fill(0);
        entry.format.Assign(Tegra::Texture::TextureFormat::A8B8G8R8);
        entry.r_type.Assign(Tegra::Texture::ComponentType::UNORM);
        entry.g_type.Assign(Tegra::Texture::ComponentType::UNORM);
        entry.b_type.Assign(Tegra::Texture::ComponentType::UNORM);
        entry.a_type.Assign(Tegra::Texture::ComponentType::UNORM);
        entry.texture_type.Assign(Tegra::Texture::TextureType::Texture2D);
        entry.normalized_coords.Assign(1);
        return entry;
    }
    read_entry(handle.first * sizeof(Tegra::Texture::TICEntry), entry);
    NoteEmptyDescriptor(raw, handle.first, tic_limit, entry);
    return entry;
}

Tegra::Texture::TICEntry GenericEnvironment::ReadTextureInfo(GPUVAddr tic_addr, u32 tic_limit,
                                                             bool via_header_index, u32 raw) {
    return ReadTextureInfoWith(tic_limit, via_header_index, raw,
                               [&](u64 offset, Tegra::Texture::TICEntry& entry) {
                                   gpu_memory->ReadBlock(tic_addr + offset, &entry, sizeof(entry));
                               });
}

void GenericEnvironment::NoteEmptyDescriptor(u32 raw, u32 index, u32 limit,
                                             const Tegra::Texture::TICEntry& entry) const {
    if (static_cast<u32>(entry.format.Value()) != 0) {
        return;
    }
    static std::atomic<u32> reports{};
    if (reports.fetch_add(1, std::memory_order_relaxed) < 128) {
        LOG_WARNING(HW_GPU,
                    "nx2 handle: shader {:#x} compiles against empty texture descriptor {} "
                    "(handle {:#x}, pool limit {})",
                    program_base, index, raw, limit);
    }
}

namespace {

// Reads a native program a 4 KiB page at a time instead of one 16-byte instruction at a time.
// Each page is read with ReadBlock, so GPU-written code is flushed first, once per page instead
// of once per instruction. An instruction that is not inside a fully mapped page is left to the
// caller.
class NativeInstructionReader {
public:
    using Instruction = Shader::Ampere::Instruction;
    static constexpr GPUVAddr PageSize = 0x1000;

    explicit NativeInstructionReader(Tegra::MemoryManager& gpu_memory_)
        : gpu_memory{gpu_memory_} {}

    /// Copies the instruction at `address` into `out`, loading its page first if needed.
    /// Returns false when the instruction is not inside a fully mapped page.
    bool TryRead(GPUVAddr address, Instruction& out) {
        if (!Holds(address)) {
            LoadFrom(address);
        }
        if (!Holds(address)) {
            return false;
        }
        out = page[(address - page_begin) / sizeof(Instruction)];
        return true;
    }

private:
    bool Holds(GPUVAddr address) const {
        return address >= page_begin && address + sizeof(Instruction) <= page_end;
    }

    // Loads from `address` up to the next page boundary; loads nothing if that range is not
    // fully mapped.
    void LoadFrom(GPUVAddr address) {
        const GPUVAddr next_page = (address | (PageSize - 1)) + 1;
        const GPUVAddr length = next_page - address;
        page_begin = address;
        page_end = address;
        if (length >= sizeof(Instruction) && gpu_memory.IsFullyMappedRange(address, length)) {
            gpu_memory.ReadBlock(address, page.data(), length);
            page_end = next_page;
        }
    }

    Tegra::MemoryManager& gpu_memory;
    std::array<Instruction, PageSize / sizeof(Instruction)> page;
    GPUVAddr page_begin{};
    GPUVAddr page_end{};
};

} // Anonymous namespace

// Whether a Maxwell instruction writes global memory or a texel buffer.
static bool WritesBuffer(u64 instruction) {
    using Shader::Maxwell::Opcode;
    switch (Shader::Maxwell::Decode(instruction)) {
    case Opcode::ST:
    case Opcode::STG:
    case Opcode::STP:
    case Opcode::ATOM:
    case Opcode::ATOM_cas:
        return true;
    case Opcode::SUST:
    case Opcode::SURED:
    case Opcode::SUATOM:
    case Opcode::SUATOM_cas:
        return ((instruction >> 33) & 7) == 1; // 1D_BUFFER
    default:
        return false;
    }
}

// A native program is captured and lowered once, when the shader cache first meets it. The
// environments built later for its pipelines receive that result instead of lowering again.
void GenericEnvironment::InitializeNativeCode(std::shared_ptr<const LoweredNativeCode> lowered,
                                              u32 source_header_size, bool is_compute) {
    if (!lowered) {
        const Vulkan::PipelineStats::ScopedTimer timer{
            is_compute ? Vulkan::PipelineStats::Kind::Compute
                       : Vulkan::PipelineStats::Kind::Graphics,
            Vulkan::PipelineStats::Stage::Lower};
        lowered = LowerNativeCode(source_header_size);
    }
    if (lowered->texture_bound != ~0U) {
        // Native TEX carries its cbuf index explicitly; TEXS obtains it from the environment.
        texture_bound = lowered->texture_bound;
    }
    native_source_size = lowered->source_size;
    code = lowered->code;
    cached_lowest = 0;
    cached_highest = static_cast<u32>((code.size() - 1) * sizeof(u64));
    lowered_native = std::move(lowered);
}

std::shared_ptr<const LoweredNativeCode> GenericEnvironment::LowerNativeCode(u32 source_header_size) {
    using Shader::Ampere::Instruction;
    const u32 native_header_size = source_header_size;
    constexpr u32 maximum_instructions = Shader::Ampere::ProgramCaptureState::MaximumInstructions;
    std::vector<Instruction> native;
    Shader::Ampere::ProgramCaptureState capture;
    NativeInstructionReader reader{*gpu_memory};
    for (u32 index = 0; index < maximum_instructions; ++index) {
        const GPUVAddr address = program_base + native_header_size + index * sizeof(Instruction);
        Instruction instruction;
        if (!reader.TryRead(address, instruction)) {
            // Not inside a fully mapped page: check and read this one instruction on its own.
            if (!gpu_memory->IsFullyMappedRange(address, sizeof(Instruction))) {
                // The program may end before a branch target past its last EXIT (the capture
                // can't tell); stop at the mapping's end and let the lowering judge what was
                // captured.
                if (!native.empty()) break;
                throw Shader::RuntimeError("Unmapped native shader instruction at {:#x}", address);
            }
            gpu_memory->ReadBlock(address, &instruction, sizeof(instruction));
        }
        native.push_back(instruction);
        const auto status = capture.Observe(instruction, index);
        if (status == Shader::Ampere::ProgramCaptureState::Result::InvalidTarget) {
            if (const char* dir = std::getenv("EDEN_NX2_SHADER_DUMP")) {
                const auto path = fmt::format("{}/rejected-{:x}.bin", dir, program_base + native_header_size);
                if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(native.data(), sizeof(Instruction), std::min<size_t>(native.size(), 4096), file);
                    std::fclose(file);
                }
            }
            throw Shader::RuntimeError("Native shader branch outside capture bounds at {:#x} +{:#x} [{:08x} {:08x} {:08x} {:08x}]",
                                       program_base + native_header_size, index * 16,
                                       instruction.words[0], instruction.words[1],
                                       instruction.words[2], instruction.words[3]);
        }
        if (status == Shader::Ampere::ProgramCaptureState::Result::Complete) break;
    }
    auto lowered = Shader::Ampere::LowerToMaxwell(
        native, stage == Shader::Stage::TessellationControl ? Shader::Ampere::TessellationStage::Control
                : stage == Shader::Stage::TessellationEval  ? Shader::Ampere::TessellationStage::Evaluation
                                                            : Shader::Ampere::TessellationStage::None);
    // EDEN_NX2_REJECT=<hex address>,...: treat these programs as rejected (to find which newly
    // lowered program changes a game's behaviour without rebuilding).
    if (static const std::string reject_list = [] {
            const char* text = std::getenv("EDEN_NX2_REJECT");
            return text ? "," + std::string{text} + "," : std::string{};
        }();
        !reject_list.empty() &&
        reject_list.find(fmt::format(",{:x},", program_base)) != std::string::npos) {
        throw Shader::RuntimeError("Native shader at {:#x} rejected by EDEN_NX2_REJECT", program_base);
    }
    // EDEN_NX2_SHADER_DUMP=<dir>: keep every captured native program (named by its key) so the
    // lowering can be tested offline against all of a game's shaders.
    if (static const char* const dump_directory = std::getenv("EDEN_NX2_SHADER_DUMP");
        dump_directory != nullptr) {
        const auto folder = std::filesystem::path{dump_directory};
        const auto path = folder / fmt::format("{:016x}-{}-{:x}.bin", Shader::Ampere::NativeProgramKey(native),
                                               source_header_size == 0 ? "cs" : "gfx", program_base);
        if (!std::filesystem::exists(path)) {
            std::filesystem::create_directories(folder);
            std::ofstream dump(path, std::ios::binary);
            dump.write(reinterpret_cast<const char*>(native.data()),
                       native.size() * sizeof(Shader::Ampere::Instruction));
        }
    }
    if (!lowered) {
        if (const char* directory = std::getenv("EDEN_NATIVE_SHADER_OVERRIDE_DIR")) {
            const auto key = fmt::format("{:016x}", Shader::Ampere::NativeProgramKey(native));
            const auto folder = std::filesystem::path{directory};
            std::filesystem::create_directories(folder);
            const auto source_path = folder / (key + ".source.bin");
            const auto override_path = folder / (key + ".override.bin");
            {
                std::ofstream dump(source_path, std::ios::binary);
                dump.write(reinterpret_cast<const char*>(native.data()), native.size() * sizeof(Shader::Ampere::Instruction));
            }
            {
                // Retain mapped bytes beyond the first EXIT for investigating
                // native CALL targets in compiler library subroutines.
                std::ofstream mapped(folder / (key + ".mapped.bin"), std::ios::binary);
                std::array<u8, 0x1000> block{};
                for (u32 offset = 0; offset < 0x10000; offset += 0x1000) {
                    if (!gpu_memory->IsFullyMappedRange(program_base + offset, block.size())) break;
                    gpu_memory->ReadBlock(program_base + offset, block.data(), block.size());
                    mapped.write(reinterpret_cast<const char*>(block.data()), block.size());
                }
            }
            LOG_WARNING(Shader, "Native shader paused: key={}, offset={:#x}, reason={}, source={}",
                        key, lowered.error_offset, lowered.error, source_path.string());
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes{30};
            while (!gpu_memory->IsShuttingDown() && std::chrono::steady_clock::now() < deadline) {
                if (std::filesystem::exists(override_path)) {
                    std::ifstream file(override_path, std::ios::binary | std::ios::ate);
                    const auto length = file.tellg();
                    if (length <= 0 || length > 16 * 1024 * 1024) {
                        throw Shader::RuntimeError("Invalid native shader override size");
                    }
                    std::vector<u8> bytes(static_cast<size_t>(length));
                    file.seekg(0);
                    file.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
                    if (!file) throw Shader::RuntimeError("Native shader override read failed");
                    const u32 source_bytes = Shader::Ampere::ProgramOverrideSourceSize(bytes);
                    if (source_bytes > native.size() * sizeof(Shader::Ampere::Instruction)) {
                        if (!gpu_memory->IsFullyMappedRange(program_base + native_header_size, source_bytes))
                            throw Shader::RuntimeError("Unmapped extended native shader source");
                        native.resize(source_bytes / sizeof(Shader::Ampere::Instruction));
                        gpu_memory->ReadBlock(program_base + native_header_size, native.data(), source_bytes);
                    }
                    lowered = Shader::Ampere::DecodeProgramOverride(bytes, native);
                    if (!lowered) throw Shader::RuntimeError("Native shader override rejected: {}", lowered.error);
                    LOG_WARNING(Shader, "Native shader resumed: key={}, instructions={}", key, lowered.instructions.size());
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds{100});
            }
        }
    }
    if (!lowered) {
        const size_t failed = lowered.error_offset / sizeof(Shader::Ampere::Instruction);
        const auto words = failed < native.size() ? native[failed].words : std::array<u32, 4>{};
        throw Shader::RuntimeError(
            "Native shader at {:#x}, instruction {:#x}: {} [op {:03x} {:08x} {:08x} {:08x} {:08x}]",
            program_base, lowered.error_offset, lowered.error, words[0] & 0xfff, words[0],
            words[1], words[2], words[3]);
    }
    // Yoshi and the Mysterious Book's upscaler network smears with the HMMA emulation, and after a
    // pause one of its pipelines never finished building (black screen). Take the upscale
    // stand-in as with EDEN_NX2_TENSOR=off (EDEN_NX2_TENSOR_STANDIN=1); setting EDEN_NX2_TENSOR runs
    // the network.
    if (lowered.matrix_multiply && std::getenv("EDEN_NX2_TENSOR") == nullptr &&
        Common::Nx2SwitchMode("EDEN_NX2_TENSOR_STANDIN", 0) != 0) {
        throw Shader::RuntimeError("Native shader at {:#x}: native matrix multiply (upscale stand-in "
                                   "for this title)",
                                   program_base);
    }
    VideoCommon::ApplyMkwZeroDepthFallback(native, lowered);
    auto result = std::make_shared<LoweredNativeCode>();
    result->native_program_key = Shader::Ampere::NativeProgramKey(native);
    result->texture_bound = lowered.required_texture_buffer;
    result->matrix_multiply = lowered.matrix_multiply;
    result->writes_buffers = std::ranges::any_of(lowered.instructions, WritesBuffer);
    result->source_size = native_header_size + lowered.source_size;
    auto& lowered_code = result->code;
    lowered_code.resize(sizeof(sph) / sizeof(u64));
    std::memcpy(lowered_code.data(), &sph, sizeof(sph));
    for (const u64 instruction : lowered.instructions) {
        if ((lowered_code.size() * sizeof(u64)) % 32 == 0) {
            lowered_code.push_back(0); // Maxwell scheduling word, absent from native instructions.
        }
        lowered_code.push_back(instruction);
    }
    // Keep the original padding ABI, then retain the native address map as
    // unreachable data. Existing disk-cache serialization carries it with code.
    lowered_code.push_back(0);
    Shader::Ampere::AppendNativeAddressMap(lowered_code, lowered.source_instruction_offsets);
    LOG_DEBUG(Shader, "Lowered native shader at {:#x}: {} source bytes, {} instructions",
              program_base, result->source_size, lowered.instructions.size());
    return result;
}

GraphicsEnvironment::GraphicsEnvironment(Tegra::Engines::Maxwell3D& maxwell3d_,
                                         Tegra::MemoryManager& gpu_memory_,
                                         Maxwell::ShaderType program, GPUVAddr program_base_,
                                         u32 start_address_,
                                         std::shared_ptr<const LoweredNativeCode> lowered_native_)
    : GenericEnvironment{gpu_memory_, program_base_, start_address_}, maxwell3d{&maxwell3d_} {
    gpu_memory->ReadBlock(program_base + start_address, &sph, sizeof(sph));
    initial_offset = sizeof(sph);
    texture_bound = maxwell3d->regs.bindless_texture_const_buffer_slot;
    const auto& regs{maxwell3d->regs};
    const bool native{maxwell3d->GetNativeMacroEngine().native_turing};
    // Task and mesh programs: the task in the vertex slot, its mesh program in the tessellation
    // slot (without a task, the mesh program is in the vertex slot).
    const bool mesh_slot{native && regs.IsMeshEnabled() &&
                         (program == Maxwell::ShaderType::VertexB ||
                          program == Maxwell::ShaderType::Tessellation)};
    gp_passthrough_mask = maxwell3d->regs.post_vtg_shader_attrib_skip_mask;
    switch (program) {
    case Maxwell::ShaderType::VertexA:
        stage = Shader::Stage::VertexA;
        stage_index = 0;
        break;
    case Maxwell::ShaderType::VertexB:
        stage = Shader::Stage::VertexB;
        stage_index = 0;
        break;
    case Maxwell::ShaderType::TessellationInit:
        stage = Shader::Stage::TessellationControl;
        stage_index = 1;
        break;
    case Maxwell::ShaderType::Tessellation:
        stage = Shader::Stage::TessellationEval;
        stage_index = 2;
        break;
    case Maxwell::ShaderType::Geometry:
        stage = Shader::Stage::Geometry;
        stage_index = 3;
        break;
    case Maxwell::ShaderType::Pixel:
        stage = Shader::Stage::Fragment;
        stage_index = 4;
        break;
    default:
        ASSERT_MSG(false, "Invalid program={}", program);
        break;
    }
    if (mesh_slot) {
        const bool has_task{regs.IsShaderConfigEnabled(Maxwell::ShaderType::Tessellation)};
        stage = program == Maxwell::ShaderType::VertexB && has_task ? Shader::Stage::Task
                                                                    : Shader::Stage::Mesh;
        mesh_registers = {regs.reg_array[Maxwell::MeshShaderA], regs.reg_array[Maxwell::MeshShaderB],
                          regs.reg_array[Maxwell::MeshInitShader]};
        if (stage == Shader::Stage::Mesh &&
            regs.IsShaderConfigEnabled(Maxwell::ShaderType::Geometry)) {
            const auto& geometry_pipeline{
                regs.pipelines[static_cast<size_t>(Maxwell::ShaderType::Geometry)]};
            const GPUVAddr address{(static_cast<u64>(geometry_pipeline.reserved[0] & 0xff) << 32) |
                                   geometry_pipeline.reserved[1]};
            gpu_memory->ReadBlock(address, &mesh_primitive_header, sizeof(mesh_primitive_header));
        }
    }
    // Lowered after the stage is known: tessellation programs lower per stage.
    if (native) {
        // Tessellation programs only in their own slots (the slots also hold task and mesh
        // programs, lowered as those stages).
        const bool tessellation = !mesh_slot &&
                                  (program == Maxwell::ShaderType::TessellationInit ||
                                   program == Maxwell::ShaderType::Tessellation) &&
                                  sph.common0.shader_type == static_cast<u32>(program);
        if (program != Maxwell::ShaderType::VertexB && program != Maxwell::ShaderType::Geometry &&
            program != Maxwell::ShaderType::Pixel && !tessellation && !mesh_slot) {
            throw Shader::RuntimeError("Unsupported native graphics shader stage {}", static_cast<u32>(program));
        }
        if (std::getenv("EDEN_NATIVE_DRAW_DIAGNOSTICS")) {
            const u32 native_stage = stage_index;
            const auto& table = maxwell3d->state.shader_stages[native_stage].const_buffers[1];
            if (table.enabled && table.size && table.size <= Tegra::Engines::Maxwell3D::Regs::MaxConstBufferSize) {
                std::vector<u8> bytes(table.size);
                gpu_memory->ReadBlock(table.address, bytes.data(), bytes.size());
                std::ofstream dump(fmt::format("native-graphics-cbuf-{}-1.bin", static_cast<u32>(program)), std::ios::binary);
                dump.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            }
        }
        InitializeNativeCode(std::move(lowered_native_));
    }
    const u64 local_size{sph.LocalMemorySize()};
    ASSERT(local_size <= (std::numeric_limits<u32>::max)());
    local_memory_size = static_cast<u32>(local_size) + sph.common3.shader_local_memory_crs_size;
    is_proprietary_driver = maxwell3d->GetNativeMacroEngine().native_turing || texture_bound == 2;
    has_hle_engine_state =
        maxwell3d->engine_state != Tegra::Engines::Maxwell3D::EngineHint::None;
}

u32 GraphicsEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    u32 value{};
    if (snapshot) {
        const auto& cbuf{snapshot->const_buffers[cbuf_index]};
        ASSERT(cbuf.enabled);
        if (cbuf_offset < cbuf.size) {
            std::memcpy(&value, cbuf.bytes.data() + cbuf_offset, sizeof(value));
        }
    } else {
        const auto& cbuf{maxwell3d->state.shader_stages[stage_index].const_buffers[cbuf_index]};
        ASSERT(cbuf.enabled);
        if (cbuf_offset < cbuf.size) {
            value = gpu_memory->Read<u32>(cbuf.address + cbuf_offset);
        }
    }
    cbuf_values.emplace(MakeCbufKey(cbuf_index, cbuf_offset), value);
    return value;
}

std::optional<Shader::ReplaceConstant> GraphicsEnvironment::GetReplaceConstBuffer(u32 bank,
                                                                                  u32 offset) {
    if (!has_hle_engine_state) {
        return std::nullopt;
    }
    const u64 key = (static_cast<u64>(bank) << 32) | static_cast<u64>(offset);
    const auto& replace_table{snapshot ? snapshot->replace_table : maxwell3d->replace_table};
    auto it = replace_table.find(key);
    if (it == replace_table.end()) {
        return std::nullopt;
    }
    const auto converted_value = [](Tegra::Engines::Maxwell3D::HLEReplacementAttributeType name) {
        switch (name) {
        case Tegra::Engines::Maxwell3D::HLEReplacementAttributeType::BaseVertex:
            return Shader::ReplaceConstant::BaseVertex;
        case Tegra::Engines::Maxwell3D::HLEReplacementAttributeType::BaseInstance:
            return Shader::ReplaceConstant::BaseInstance;
        case Tegra::Engines::Maxwell3D::HLEReplacementAttributeType::DrawID:
            return Shader::ReplaceConstant::DrawID;
        default:
            UNREACHABLE();
        }
    }(it->second);
    cbuf_replacements.emplace(key, converted_value);
    return converted_value;
}

Shader::TextureType GraphicsEnvironment::ReadTextureType(u32 handle) {
    const auto entry{ReadTextureDescriptor(handle)};
    const Shader::TextureType result{ConvertTextureType(entry)};
    texture_types.emplace(handle, result);
    return result;
}

Shader::TexturePixelFormat GraphicsEnvironment::ReadTexturePixelFormat(u32 handle) {
    const auto entry{ReadTextureDescriptor(handle)};
    const Shader::TexturePixelFormat result(ConvertTexturePixelFormat(entry));
    texture_pixel_formats.emplace(handle, result);
    return result;
}

bool GraphicsEnvironment::IsTexturePixelFormatInteger(u32 handle) {
    return VideoCore::Surface::IsPixelFormatInteger(
        static_cast<VideoCore::Surface::PixelFormat>(ReadTexturePixelFormat(handle)));
}

u32 GraphicsEnvironment::ReadViewportTransformState() {
    viewport_transform_state = snapshot ? snapshot->viewport_scale_offset_enabled
                                        : maxwell3d->regs.viewport_scale_offset_enabled;
    return viewport_transform_state;
}

Tegra::Texture::TICEntry GraphicsEnvironment::ReadTextureDescriptor(u32 handle) {
    if (!snapshot) {
        const auto& regs{maxwell3d->regs};
        const bool via_header_index{regs.sampler_binding ==
                                    Maxwell::SamplerBinding::ViaHeaderBinding};
        return ReadTextureInfo(regs.tex_header.Address(), regs.tex_header.limit,
                               via_header_index, handle);
    }
    const u32 index{Tegra::Texture::TextureHeaderIndex(
        Tegra::Texture::TexturePair(handle, snapshot->via_header_index).first,
        snapshot->texture_pool_limit, Settings::GetCurrentProgramID())};
    ASSERT(index <= snapshot->texture_pool_limit);
    Tegra::Texture::TICEntry entry{};
    if (index <= snapshot->texture_pool_limit) {
        // Only the pool's own range was checked to be contiguous: never read past it.
        snapshot->device_memory->ReadBlockUnsafe(snapshot->texture_pool + index * sizeof(entry),
                                                 &entry, sizeof(entry));
        NoteEmptyDescriptor(handle, index, snapshot->texture_pool_limit, entry);
    }
    return entry;
}

// Runs on the GPU thread, before the environment is handed to a translation worker.
// - Constant buffers are copied whole: translation folds some of their values into the shader
//   (driver constants in bank 1, texture handles, indirect branch tables), and games reuse
//   uniform memory once the GPU is past the draw, so a later read could see another draw's data.
// - The texture pool is not copied, only located: its entries are read on the worker through
//   the device address, unsynchronized. An entry rewritten in the meantime gives the newer
//   texture type, an accepted risk (pools hold long-lived descriptors).
// - The viewport transform flag and the HLE macro replacements are copied.
bool GraphicsEnvironment::Detach(Tegra::MaxwellDeviceMemoryManager& device_memory) {
    // A texture handle indexes at most 2^20 descriptors; a larger limit is not a real pool and
    // would make the contiguity check below walk gigabytes of page table.
    constexpr u32 MaxTexturePoolLimit = (1U << 20) - 1;
    const auto& regs{maxwell3d->regs};
    if (regs.tex_header.limit > MaxTexturePoolLimit) {
        return false;
    }
    const GPUVAddr pool_address{regs.tex_header.Address()};
    const size_t pool_size{(size_t{regs.tex_header.limit} + 1) * sizeof(Tegra::Texture::TICEntry)};
    const std::optional<DAddr> pool_device_address{gpu_memory->GpuToCpuAddress(pool_address)};
    if (!pool_device_address || !gpu_memory->IsContinuousRange(pool_address, pool_size)) {
        return false;
    }
    EngineSnapshot copy;
    const auto& live_buffers{maxwell3d->state.shader_stages[stage_index].const_buffers};
    for (size_t index = 0; index < live_buffers.size(); ++index) {
        const auto& live{live_buffers[index]};
        auto& copied{copy.const_buffers[index]};
        copied.enabled = live.enabled;
        if (!live.enabled || live.size == 0) {
            continue;
        }
        // The size register can exceed what a constant buffer holds; never copy more than that.
        copied.size = (std::min)(live.size, static_cast<u32>(Maxwell::MaxConstBufferSize));
        copied.bytes.resize(copied.size + sizeof(u32));
        gpu_memory->ReadBlockUnsafe(live.address, copied.bytes.data(), copied.bytes.size());
    }
    copy.device_memory = &device_memory;
    copy.texture_pool = *pool_device_address;
    copy.texture_pool_limit = regs.tex_header.limit;
    copy.via_header_index = regs.sampler_binding == Maxwell::SamplerBinding::ViaHeaderBinding;
    copy.viewport_scale_offset_enabled = regs.viewport_scale_offset_enabled;
    if (has_hle_engine_state) {
        copy.replace_table = maxwell3d->replace_table;
    }
    snapshot = std::move(copy);
    maxwell3d = nullptr;
    return true;
}

size_t GraphicsEnvironment::SnapshotSizeBytes() const noexcept {
    if (!snapshot) {
        return 0;
    }
    size_t total{};
    for (const auto& cbuf : snapshot->const_buffers) {
        total += cbuf.bytes.size();
    }
    return total;
}

ComputeEnvironment::ComputeEnvironment(Tegra::Engines::KeplerCompute& kepler_compute_,
                                       Tegra::MemoryManager& gpu_memory_, GPUVAddr program_base_,
                                       u32 start_address_,
                                       std::shared_ptr<const LoweredNativeCode> lowered_native_)
    : GenericEnvironment{gpu_memory_, program_base_, start_address_}, kepler_compute{
                                                                          &kepler_compute_} {
    const auto& qmd{kepler_compute->launch_description};
    stage = Shader::Stage::Compute;
    local_memory_size = qmd.local_pos_alloc + qmd.local_crs_alloc;
    texture_bound = kepler_compute->regs.tex_cb_index;
    is_proprietary_driver = texture_bound == 2;
    shared_memory_size = qmd.shared_alloc;
    workgroup_size = {qmd.block_dim_x, qmd.block_dim_y, qmd.block_dim_z};
    if (kepler_compute->IsNativeMode()) {
        initial_offset = sizeof(sph);
        is_proprietary_driver = true;
        InitializeNativeCode(std::move(lowered_native_), 0, true);
        start_address = sizeof(sph);
    }
}

u32 ComputeEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    u32 value{};
    if (snapshot) {
        ASSERT(cbuf_index < snapshot->const_buffers.size());
        const auto& cbuf{snapshot->const_buffers[cbuf_index]};
        ASSERT(cbuf.enabled);
        if (cbuf_offset < cbuf.size) {
            std::memcpy(&value, cbuf.bytes.data() + cbuf_offset, sizeof(value));
        }
    } else {
        const auto& qmd{kepler_compute->launch_description};
        ASSERT(((qmd.const_buffer_enable_mask.Value() >> cbuf_index) & 1) != 0);
        const auto& cbuf{qmd.const_buffer_config[cbuf_index]};
        if (cbuf_offset < cbuf.size) {
            value = gpu_memory->Read<u32>(cbuf.Address() + cbuf_offset);
        }
    }
    cbuf_values.emplace(MakeCbufKey(cbuf_index, cbuf_offset), value);
    return value;
}

Tegra::Texture::TICEntry ComputeEnvironment::ReadTextureDescriptor(u32 handle) {
    if (!snapshot) {
        const auto& regs{kepler_compute->regs};
        return ReadTextureInfo(regs.tic.Address(), regs.tic.limit,
                               kepler_compute->launch_description.linked_tsc != 0, handle);
    }
    return ReadTextureInfoWith(snapshot->texture_pool_limit, snapshot->via_header_index, handle,
                               [this](u64 offset, Tegra::Texture::TICEntry& entry) {
                                   snapshot->device_memory->ReadBlockUnsafe(
                                       snapshot->texture_pool + offset, &entry, sizeof(entry));
                               });
}

std::optional<u32> ComputeEnvironment::ReadGpuWord(u64 gpu_addr) {
    if (snapshot) {
        throw DetachedMemoryRead{};
    }
    return GenericEnvironment::ReadGpuWord(gpu_addr);
}

// Runs on the GPU thread, before the environment is handed to a translation worker. What is copied
// and what is only located, and why: see GraphicsEnvironment::Detach.
bool ComputeEnvironment::Detach(Tegra::MaxwellDeviceMemoryManager& device_memory) {
    constexpr u32 MaxTexturePoolLimit = (1U << 20) - 1;
    const auto& regs{kepler_compute->regs};
    // Instructions of other programs are read from guest memory.
    if (!native_source_size || regs.tic.limit > MaxTexturePoolLimit) {
        return false;
    }
    const GPUVAddr pool_address{regs.tic.Address()};
    const size_t pool_size{(size_t{regs.tic.limit} + 1) * sizeof(Tegra::Texture::TICEntry)};
    const std::optional<DAddr> pool_device_address{gpu_memory->GpuToCpuAddress(pool_address)};
    if (!pool_device_address || !gpu_memory->IsContinuousRange(pool_address, pool_size)) {
        return false;
    }
    const auto& qmd{kepler_compute->launch_description};
    EngineSnapshot copy;
    static_assert(std::tuple_size_v<decltype(copy.const_buffers)> ==
                  std::tuple_size_v<decltype(qmd.const_buffer_config)>);
    for (size_t index = 0; index < copy.const_buffers.size(); ++index) {
        const auto& live{qmd.const_buffer_config[index]};
        auto& copied{copy.const_buffers[index]};
        copied.enabled = ((qmd.const_buffer_enable_mask.Value() >> index) & 1) != 0;
        if (!copied.enabled || live.size == 0) {
            continue;
        }
        copied.size = (std::min)(live.size.Value(), static_cast<u32>(Maxwell::MaxConstBufferSize));
        copied.bytes.resize(copied.size + sizeof(u32));
        gpu_memory->ReadBlockUnsafe(live.Address(), copied.bytes.data(), copied.bytes.size());
    }
    copy.device_memory = &device_memory;
    copy.texture_pool = *pool_device_address;
    copy.texture_pool_limit = regs.tic.limit;
    copy.via_header_index = qmd.linked_tsc != 0;
    snapshot = std::move(copy);
    kepler_compute = nullptr;
    return true;
}

Shader::TextureType ComputeEnvironment::ReadTextureType(u32 handle) {
    const auto entry{ReadTextureDescriptor(handle)};
    const Shader::TextureType result{ConvertTextureType(entry)};
    texture_types.emplace(handle, result);
    return result;
}

Shader::TexturePixelFormat ComputeEnvironment::ReadTexturePixelFormat(u32 handle) {
    const auto entry{ReadTextureDescriptor(handle)};
    const Shader::TexturePixelFormat result(ConvertTexturePixelFormat(entry));
    texture_pixel_formats.emplace(handle, result);
    return result;
}

bool ComputeEnvironment::IsTexturePixelFormatInteger(u32 handle) {
    return VideoCore::Surface::IsPixelFormatInteger(
        static_cast<VideoCore::Surface::PixelFormat>(ReadTexturePixelFormat(handle)));
}

u32 ComputeEnvironment::ReadViewportTransformState() {
    return viewport_transform_state;
}

void FileEnvironment::Deserialize(std::ifstream& file, u64 file_size) {
    u64 code_size{};
    u64 num_texture_types{};
    u64 num_texture_pixel_formats{};
    u64 num_cbuf_values{};
    u64 num_cbuf_replacement_values{};
    file.read(reinterpret_cast<char*>(&code_size), sizeof(code_size))
        .read(reinterpret_cast<char*>(&num_texture_types), sizeof(num_texture_types))
        .read(reinterpret_cast<char*>(&num_texture_pixel_formats),
              sizeof(num_texture_pixel_formats))
        .read(reinterpret_cast<char*>(&num_cbuf_values), sizeof(num_cbuf_values))
        .read(reinterpret_cast<char*>(&num_cbuf_replacement_values),
              sizeof(num_cbuf_replacement_values))
        .read(reinterpret_cast<char*>(&local_memory_size), sizeof(local_memory_size))
        .read(reinterpret_cast<char*>(&texture_bound), sizeof(texture_bound))
        .read(reinterpret_cast<char*>(&start_address), sizeof(start_address))
        .read(reinterpret_cast<char*>(&read_lowest), sizeof(read_lowest))
        .read(reinterpret_cast<char*>(&read_highest), sizeof(read_highest))
        .read(reinterpret_cast<char*>(&viewport_transform_state), sizeof(viewport_transform_state))
        .read(reinterpret_cast<char*>(&stage), sizeof(stage));
    // Counts from a damaged record would allocate without bound: none may reach past the file.
    const u64 left{file_size - static_cast<u64>(file.tellg())};
    const auto fits = [left](u64 count, u64 entry_size) { return count <= left / entry_size; };
    if (stage > Shader::Stage::Mesh || !fits(code_size, 1) ||
        !fits(num_texture_types, sizeof(u32) + sizeof(Shader::TextureType)) ||
        !fits(num_texture_pixel_formats, sizeof(u32) + sizeof(Shader::TexturePixelFormat)) ||
        !fits(num_cbuf_values, sizeof(u64) + sizeof(u32)) ||
        !fits(num_cbuf_replacement_values, sizeof(u64) + sizeof(Shader::ReplaceConstant))) {
        throw std::ios_base::failure("Damaged pipeline cache record");
    }
    code.resize(Common::DivCeil(code_size, sizeof(u64)));
    file.read(reinterpret_cast<char*>(code.data()), code_size);
    for (size_t i = 0; i < num_texture_types; ++i) {
        u32 key;
        Shader::TextureType type;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&type), sizeof(type));
        texture_types.emplace(key, type);
    }
    for (size_t i = 0; i < num_texture_pixel_formats; ++i) {
        u32 key;
        Shader::TexturePixelFormat format;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&format), sizeof(format));
        texture_pixel_formats.emplace(key, format);
    }
    for (size_t i = 0; i < num_cbuf_values; ++i) {
        u64 key;
        u32 value;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&value), sizeof(value));
        cbuf_values.emplace(key, value);
    }
    for (size_t i = 0; i < num_cbuf_replacement_values; ++i) {
        u64 key;
        Shader::ReplaceConstant value;
        file.read(reinterpret_cast<char*>(&key), sizeof(key))
            .read(reinterpret_cast<char*>(&value), sizeof(value));
        cbuf_replacements.emplace(key, value);
    }
    if (stage == Shader::Stage::Compute) {
        file.read(reinterpret_cast<char*>(&workgroup_size), sizeof(workgroup_size))
            .read(reinterpret_cast<char*>(&shared_memory_size), sizeof(shared_memory_size));
        initial_offset = Shader::Ampere::HasNativeAddressMap(code) ? sizeof(sph) : 0;
    } else {
        file.read(reinterpret_cast<char*>(&sph), sizeof(sph));
        initial_offset = sizeof(sph);
        if (stage == Shader::Stage::Geometry) {
            file.read(reinterpret_cast<char*>(&gp_passthrough_mask), sizeof(gp_passthrough_mask));
        }
        if (stage == Shader::Stage::Task || stage == Shader::Stage::Mesh) {
            file.read(reinterpret_cast<char*>(mesh_registers.data()), sizeof(mesh_registers))
                .read(reinterpret_cast<char*>(&mesh_primitive_header),
                      sizeof(mesh_primitive_header));
        }
    }
    // Native programs fold bank 1 reads as they did when they were built.
    is_proprietary_driver = texture_bound == 2 || Shader::Ampere::HasNativeAddressMap(code);
}

void FileEnvironment::Dump(u64 pipeline_hash, u64 shader_hash) {
    DumpImpl(pipeline_hash, shader_hash, code, read_highest, read_lowest, initial_offset, stage);
}

u32 FileEnvironment::TranslateProgramAddress(u32 address) const {
    if (const auto translated = Shader::Ampere::NativeProgramAddress(code, address)) return *translated;
    if (Shader::Ampere::HasNativeAddressMap(code))
        throw Shader::RuntimeError("Invalid cached native indirect branch address {:#x}", address);
    return address;
}

bool FileEnvironment::HasNativeInstructions() const {
    return Shader::Ampere::HasNativeAddressMap(code);
}

u64 FileEnvironment::ReadInstruction(u32 address) {
    if (address < read_lowest || address > read_highest) {
        throw Shader::LogicError("Out of bounds address {}", address);
    }
    return code[(address - read_lowest) / sizeof(u64)];
}

u32 FileEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    const auto it{cbuf_values.find(MakeCbufKey(cbuf_index, cbuf_offset))};
    if (it == cbuf_values.end()) {
        throw Shader::LogicError("Uncached read texture type");
    }
    return it->second;
}

std::optional<u32> FileEnvironment::ReadGpuWord(u64 gpu_addr) {
    if ((gpu_addr >> 56) != 0) {
        return std::nullopt;
    }
    const auto it{cbuf_values.find(MakeGpuWordKey(gpu_addr))};
    if (it == cbuf_values.end()) {
        return std::nullopt;
    }
    return it->second;
}

Shader::TextureType FileEnvironment::ReadTextureType(u32 handle) {
    const auto it{texture_types.find(handle)};
    if (it == texture_types.end()) {
        throw Shader::LogicError("Uncached read texture type");
    }
    return it->second;
}

Shader::TexturePixelFormat FileEnvironment::ReadTexturePixelFormat(u32 handle) {
    const auto it{texture_pixel_formats.find(handle)};
    if (it == texture_pixel_formats.end()) {
        throw Shader::LogicError("Uncached read texture pixel format");
    }
    return it->second;
}

bool FileEnvironment::IsTexturePixelFormatInteger(u32 handle) {
    return VideoCore::Surface::IsPixelFormatInteger(
        static_cast<VideoCore::Surface::PixelFormat>(ReadTexturePixelFormat(handle)));
}

u32 FileEnvironment::ReadViewportTransformState() {
    return viewport_transform_state;
}

u32 FileEnvironment::LocalMemorySize() const {
    return local_memory_size;
}

u32 FileEnvironment::SharedMemorySize() const {
    return shared_memory_size;
}

u32 FileEnvironment::TextureBoundBuffer() const {
    return texture_bound;
}

std::array<u32, 3> FileEnvironment::WorkgroupSize() const {
    return workgroup_size;
}

std::optional<Shader::ReplaceConstant> FileEnvironment::GetReplaceConstBuffer(u32 bank,
                                                                              u32 offset) {
    const u64 key = (static_cast<u64>(bank) << 32) | static_cast<u64>(offset);
    auto it = cbuf_replacements.find(key);
    if (it == cbuf_replacements.end()) {
        return std::nullopt;
    }
    return it->second;
}

namespace {
// Cuts the pipeline cache back to its first `size` bytes, the records before a damaged or
// unfinished one. Removes it when that fails, or when not even the header is left.
void TruncatePipelineCache(const std::filesystem::path& filename, std::streamoff size) {
    std::error_code error;
    if (size > 0) {
        std::filesystem::resize_file(filename, static_cast<std::uintmax_t>(size), error);
        if (!error) {
            return;
        }
    }
    if (!Common::FS::RemoveFile(filename)) {
        LOG_ERROR(Common_Filesystem, "Failed to delete pipeline cache file {}",
                  Common::FS::PathToUTF8String(filename));
    }
}
} // Anonymous namespace

void SerializePipeline(std::span<const char> key, std::span<const GenericEnvironment* const> envs,
                       const std::filesystem::path& filename, u32 cache_version) {
    if (!std::ranges::all_of(envs, &GenericEnvironment::CanBeSerialized)) {
        return;
    }
    std::ofstream file(filename, std::ios::binary | std::ios::ate | std::ios::app);
    if (!file.is_open()) {
        LOG_ERROR(Common_Filesystem, "Failed to open pipeline cache file {}",
                  Common::FS::PathToUTF8String(filename));
        return;
    }
    const std::streamoff record_begin{file.tellp()};
    try {
        file.exceptions(std::ifstream::failbit);
        if (record_begin == 0) {
            // Write header
            file.write(MAGIC_NUMBER.data(), MAGIC_NUMBER.size())
                .write(reinterpret_cast<const char*>(&cache_version), sizeof(cache_version));
        }
        const u32 num_envs{static_cast<u32>(envs.size())};
        file.write(reinterpret_cast<const char*>(&num_envs), sizeof(num_envs));
        for (const GenericEnvironment* const env : envs) {
            env->Serialize(file);
        }
        file.write(key.data(), key.size_bytes());
        file.close();
    } catch (const std::ios_base::failure& e) {
        LOG_ERROR(Common_Filesystem, "{}", e.what());
        // A part of this record would end the load of every record appended after it.
        file.exceptions(std::ios::goodbit);
        file.close();
        TruncatePipelineCache(filename, record_begin);
    }
}

void LoadPipelines(
    std::stop_token stop_loading, const std::filesystem::path& filename, u32 expected_cache_version,
    Common::UniqueFunction<void, std::ifstream&, FileEnvironment> load_compute,
    Common::UniqueFunction<void, std::ifstream&, std::vector<FileEnvironment>> load_graphics) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return;
    }
    // Where the last complete record ends. Records are appended while the game runs, so one cut
    // off by a crash or a kill is usual; the records before it are kept.
    std::streamoff complete_end{};
    size_t num_records{};
    try {
        file.exceptions(std::ifstream::failbit);
        const std::streamoff end{file.tellg()};
        file.seekg(0, std::ios::beg);

        std::array<char, 8> magic_number;
        u32 cache_version;
        file.read(magic_number.data(), magic_number.size())
            .read(reinterpret_cast<char*>(&cache_version), sizeof(cache_version));
        if (magic_number != MAGIC_NUMBER || cache_version != expected_cache_version) {
            file.close();
            if (Common::FS::RemoveFile(filename)) {
                if (magic_number != MAGIC_NUMBER) {
                    LOG_ERROR(Common_Filesystem, "Invalid pipeline cache file");
                }
                if (cache_version != expected_cache_version) {
                    LOG_INFO(Common_Filesystem, "Deleting old pipeline cache");
                }
            } else {
                LOG_ERROR(Common_Filesystem,
                          "Invalid pipeline cache file and failed to delete it in \"{}\"",
                          Common::FS::PathToUTF8String(filename));
            }
            return;
        }
        complete_end = file.tellg();
        while (complete_end != end) {
            // Stopped when the emulation stops, so no appends follow; a cut-off record further
            // on is trimmed at the next boot.
            if (stop_loading.stop_requested()) {
                return;
            }
            u32 num_envs{};
            file.read(reinterpret_cast<char*>(&num_envs), sizeof(num_envs));
            if (num_envs == 0 || num_envs > Tegra::Engines::Maxwell3D::Regs::MaxShaderProgram) {
                throw std::ios_base::failure("Damaged pipeline cache record");
            }
            std::vector<FileEnvironment> envs(num_envs);
            for (FileEnvironment& env : envs) {
                env.Deserialize(file, static_cast<u64>(end));
            }
            // The callbacks read the key, the record's last part.
            if (envs.front().ShaderStage() == Shader::Stage::Compute) {
                if (num_envs != 1) {
                    throw std::ios_base::failure("Damaged pipeline cache record");
                }
                load_compute(file, std::move(envs.front()));
            } else {
                load_graphics(file, std::move(envs));
            }
            complete_end = file.tellg();
            ++num_records;
        }
    } catch (const std::ios_base::failure& e) {
        if (complete_end == 0) {
            LOG_ERROR(Common_Filesystem, "{}", e.what());
        } else {
            LOG_WARNING(Common_Filesystem,
                        "Pipeline cache ends in a damaged or unfinished record ({}); keeping the "
                        "{} records before it",
                        e.what(), num_records);
        }
        file.exceptions(std::ios::goodbit);
        file.close();
        TruncatePipelineCache(filename, complete_end);
    }
}

} // namespace VideoCommon
