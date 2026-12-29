// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstring>
#include <vector>
#include <boost/container/static_vector.hpp>

#include "common/assert.h"
#include "common/common_types.h"
#include "common/logging.h"
#include "common/swap.h"
#include "core/core.h"
#include "core/file_sys/content_archive.h"
#include "core/file_sys/nca_metadata.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/system_archive/system_archive.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_shared_memory.h"
#include "core/hle/kernel/k_transfer_memory.h"
#include "core/hle/kernel/svc_results.h"
#include "core/memory.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/cmif_serialization.h"
#include "common/alignment.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/hle/service/ipc_helpers.h"
#include "core/hle/service/ns/platform_service_manager.h"

namespace Service::NS {

struct FontRegion {
    u32 offset;
    u32 size;
};

// The below data is specific to shared font data dumped from Switch on f/w 2.2
// Virtual address and offsets/sizes likely will vary by dump
[[maybe_unused]] constexpr VAddr SHARED_FONT_MEM_VADDR{0x00000009d3016000ULL};
constexpr u32 EXPECTED_RESULT{0x7f9a0218}; // What we expect the decrypted bfttf first 4 bytes to be
constexpr u32 EXPECTED_MAGIC{0x36f81a1e};  // What we expect the encrypted bfttf first 4 bytes to be
constexpr u64 SHARED_FONT_MEM_SIZE{0x1100000};
constexpr FontRegion EMPTY_REGION{0, 0};

static void DecryptSharedFont(const std::span<u32 const> input, std::span<u8> output, std::size_t& offset) {
    ASSERT(offset + (input.size() * sizeof(u32)) < SHARED_FONT_MEM_SIZE && "Shared fonts exceeds 17mb!");
    ASSERT(input[0] == EXPECTED_MAGIC && "Failed to derive key, unexpected magic number");
    const u32 KEY = input[0] ^ EXPECTED_RESULT; // Derive key using an inverse xor
    std::vector<u32> transformed_font(input.size());
    // TODO(ogniK): Figure out a better way to do this
    std::transform(input.begin(), input.end(), transformed_font.begin(), [&KEY](u32 font_data) { return Common::swap32(font_data ^ KEY); });
    transformed_font[1] = Common::swap32(transformed_font[1]) ^ KEY; // "re-encrypt" the size
    std::memcpy(output.data() + offset, transformed_font.data(), transformed_font.size() * sizeof(u32));
    offset += transformed_font.size() * sizeof(u32);
}

void DecryptSharedFontToTTF(const std::vector<u32>& input, std::vector<u8>& output) {
    ASSERT_MSG(input[0] == EXPECTED_MAGIC, "Failed to derive key, unexpected magic number");
    if (input.size() < 2) {
        LOG_ERROR(Service_NS, "Input font is empty");
        return;
    }
    const u32 KEY = input[0] ^ EXPECTED_RESULT; // Derive key using an inverse xor
    std::vector<u32> transformed_font(input.size());
    // TODO(ogniK): Figure out a better way to do this
    std::transform(input.begin(), input.end(), transformed_font.begin(), [&KEY](u32 font_data) { return Common::swap32(font_data ^ KEY); });
    std::memcpy(output.data(), transformed_font.data() + 2, (transformed_font.size() - 2) * sizeof(u32));
}

void EncryptSharedFont(const std::vector<u32>& input, std::vector<u8>& output, std::size_t& offset) {
    ASSERT(offset + (input.size() * sizeof(u32)) < SHARED_FONT_MEM_SIZE && "Shared fonts exceeds 17mb!");
    const auto key = Common::swap32(EXPECTED_RESULT ^ EXPECTED_MAGIC);
    std::vector<u32> transformed_font(input.size() + 2);
    transformed_font[0] = Common::swap32(EXPECTED_MAGIC);
    transformed_font[1] = Common::swap32(static_cast<u32>(input.size() * sizeof(u32))) ^ key;
    std::transform(input.begin(), input.end(), transformed_font.begin() + 2, [key](u32 in) { return in ^ key; });
    std::memcpy(output.data() + offset, transformed_font.data(), transformed_font.size() * sizeof(u32));
    offset += transformed_font.size() * sizeof(u32);
}

// Interface returned by RequestLoadNxFont. Offsets refer to the caller's transfer memory.
class INx2FontService final : public ServiceFramework<INx2FontService> {
public:
    explicit INx2FontService(Core::System& system_, std::vector<FontRegion> regions_)
        : ServiceFramework{system_, "nx2:pl:font"}, regions{std::move(regions_)} {
        static const FunctionInfo functions[] = {
            {0, &INx2FontService::GetFontData, "GetFontData"},
        };
        RegisterHandlers(functions);
    }

private:
    void GetFontData(HLERequestContext& ctx) {
        IPC::RequestParser rp{ctx};
        const u32 type = rp.Pop<u32>() & 0xff;
        const bool found = type < regions.size() && regions[type].size != 0;
        const FontRegion region = found ? regions[type] : EMPTY_REGION;
        LOG_INFO(Service_NS, "Switch 2 font type {}: found {}, offset {:#x}, size {:#x}", type,
                 found, region.offset, region.size);
        IPC::ResponseBuilder rb{ctx, 6};
        rb.Push(ResultSuccess);
        rb.Push<u32>(found ? 1 : 0);
        rb.Push<u32>(0);
        rb.Push<u32>(region.offset);
        rb.Push<u32>(region.size);
    }

    std::vector<FontRegion> regions;
};

struct IPlatformServiceManager::Impl {
    const FontRegion& GetSharedFontRegion(std::size_t index) const {
        return index < shared_font_regions.size() ? shared_font_regions[index] : EMPTY_REGION;
    }
    // Automatically populated based on shared_fonts dump or system archives.
    // 6 builtin fonts + extra 2 for whatever may come after
    boost::container::static_vector<FontRegion, 8> shared_font_regions;
    /// Plain TTF copies of the same fonts (Switch 2 GetBuiltInFontData), offsets into builtin_font.
    boost::container::static_vector<FontRegion, 8> builtin_font_regions;
    /// Backing memory for the shared font data
    std::array<u8, SHARED_FONT_MEM_SIZE> shared_font;
    /// Plain TTF copies get their own shared memory so installed firmware fonts don't crowd them out.
    std::vector<u8> builtin_font;
    Kernel::KSharedMemory* builtin_font_mem{};
    std::size_t builtin_font_mem_size{};
};

IPlatformServiceManager::IPlatformServiceManager(Core::System& system_, const char* service_name_)
    : ServiceFramework{system_, service_name_}, impl{std::make_unique<Impl>()} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, D<&IPlatformServiceManager::RequestLoad>, "RequestLoad"},
        {1, D<&IPlatformServiceManager::GetLoadState>, "GetLoadState"},
        {2, D<&IPlatformServiceManager::GetSize>, "GetSize"},
        {3, D<&IPlatformServiceManager::GetSharedMemoryAddressOffset>, "GetSharedMemoryAddressOffset"},
        {4, D<&IPlatformServiceManager::GetSharedMemoryNativeHandle>, "GetSharedMemoryNativeHandle"},
        {5, D<&IPlatformServiceManager::GetSharedFontInOrderOfPriority>, "GetSharedFontInOrderOfPriority"},
        {6, D<&IPlatformServiceManager::GetSharedFontInOrderOfPriority>, "GetSharedFontInOrderOfPriorityForSystem"},
        {100, nullptr, "RequestApplicationFunctionAuthorization"},
        {101, nullptr, "RequestApplicationFunctionAuthorizationByProcessId"},
        {102, nullptr, "RequestApplicationFunctionAuthorizationByApplicationId"},
        {103, nullptr, "RefreshApplicationFunctionBlackListDebugRecord"},
        {104, nullptr, "RequestApplicationFunctionAuthorizationByProgramId"},
        {105, nullptr, "GetFunctionBlackListSystemVersionToAuthorize"},
        {106, nullptr, "GetFunctionBlackListVersion"},
        {1000, nullptr, "LoadNgWordDataForPlatformRegionChina"},
        {1001, nullptr, "GetNgWordDataSizeForPlatformRegionChina"},
        {2100, &IPlatformServiceManager::RequestLoadNxFont, "RequestLoadNxFont"},
        {2000, &IPlatformServiceManager::GetBuiltInFontSharedMemory, "GetBuiltInFontSharedMemory (Switch 2)"},
        {2010, &IPlatformServiceManager::GetBuiltInFontData, "GetBuiltInFontData (Switch 2)"},
    };
    // clang-format on
    RegisterHandlers(functions);

    auto& fsc = system.GetFileSystemController();

    // Attempt to load shared font data from disk
    const auto* nand = fsc.GetSystemNANDContents();
    std::size_t offset = 0;
    std::array<FontRegion, SHARED_FONTS.size()> type_regions{};
    std::array<FontRegion, SHARED_FONTS.size()> shared_regions{};
    // Rebuild shared fonts from data ncas or synthesize
    for (size_t font_index = 0; font_index < SHARED_FONTS.size(); ++font_index) {
        const auto& font = SHARED_FONTS[font_index];
        const auto load_font = [&](const FileSys::VirtualFile& romfs,
                                   std::vector<u32>& out_data) -> bool {
            if (!romfs) {
                return false;
            }
            const auto extracted_romfs = FileSys::ExtractRomFS(romfs);
            if (!extracted_romfs) {
                return false;
            }
            const auto font_fp = extracted_romfs->GetFile(font.second);
            if (!font_fp) {
                return false;
            }
            const auto size = font_fp->GetSize();
            if (size <= 2 * sizeof(u32) || size % sizeof(u32) != 0 ||
                size >= SHARED_FONT_MEM_SIZE - offset) {
                LOG_ERROR(Service_NS, "Invalid font size for \"{}\": {}", font.second, size);
                return false;
            }
            std::vector<u32> data(size / sizeof(u32));
            if (font_fp->ReadBytes<u32>(data.data(), size) != size ||
                Common::swap32(data.front()) != EXPECTED_MAGIC) {
                LOG_ERROR(Service_NS, "Invalid font data for \"{}\"", font.second);
                return false;
            }
            out_data = std::move(data);
            return true;
        };

        std::vector<u32> font_data_u32;
        bool loaded = false;
        const auto nca =
            nand->GetEntry(static_cast<u64>(font.first), FileSys::ContentRecordType::Data);
        if (nca) {
            loaded = load_font(nca->GetRomFS(), font_data_u32);
            if (!loaded) {
                LOG_WARNING(Service_NS,
                            "Cannot read \"{}\" from installed {:016X}, falling back to built-in font",
                            font.second, font.first);
            }
        }
        if (!loaded) {
            loaded = load_font(
                FileSys::SystemArchive::SynthesizeSystemArchive(static_cast<u64>(font.first)),
                font_data_u32);
        }
        if (!loaded) {
            LOG_ERROR(Service_NS, "Failed to find or synthesize {:016X} (\"{}\")! Skipping",
                      font.first, font.second);
            continue;
        }
        // We need to be BigEndian as u32s for the xor encryption
        std::transform(font_data_u32.begin(), font_data_u32.end(), font_data_u32.begin(),
                       Common::swap32);
        // Font offset and size do not account for the header
        const FontRegion region{u32(offset + 8), u32((font_data_u32.size() * sizeof(u32)) - 8)};
        std::vector<u8> plain(region.size);
        DecryptSharedFontToTTF(font_data_u32, plain);
        const std::size_t plain_offset = Common::AlignUp(impl->builtin_font.size(), 0x1000);
        impl->builtin_font.resize(plain_offset + plain.size());
        std::memcpy(impl->builtin_font.data() + plain_offset, plain.data(), plain.size());
        type_regions[font_index] = {u32(plain_offset), u32(plain.size())};
        DecryptSharedFont(font_data_u32, impl->shared_font, offset);
        shared_regions[font_index] = region;
    }

    for (const auto& region : shared_regions) {
        impl->shared_font_regions.push_back(region);
    }
    for (const auto& region : type_regions) {
        impl->builtin_font_regions.push_back(region);
    }
}

// The Nx font SDK supplies transfer memory and expects an interface whose offsets refer to it.
void IPlatformServiceManager::RequestLoadNxFont(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const u32 flags = rp.Pop<u32>();
    const u32 requested_size = rp.Pop<u32>();
    auto transfer_object = ctx.GetObjectFromHandle<Kernel::KTransferMemory>(ctx.GetCopyHandle(0));
    auto* const transfer = transfer_object.GetPointerUnsafe();
    if (transfer == nullptr || transfer->GetOwner() == nullptr) {
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(Kernel::ResultInvalidHandle);
        return;
    }
    u32 fonts_size = 0;
    for (const auto& region : impl->builtin_font_regions) {
        fonts_size = std::max(fonts_size, region.offset + region.size);
    }
    if (requested_size > transfer->GetSize() || requested_size < fonts_size) {
        LOG_ERROR(Service_NS, "Font transfer memory too small: requested {:#x}, transfer {:#x}, fonts {:#x}",
                  requested_size, transfer->GetSize(), fonts_size);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(Kernel::ResultInvalidSize);
        return;
    }
    LOG_INFO(Service_NS, "Loading Switch 2 Nx fonts into transfer memory: flags {:#x}, size {:#x}",
             flags, requested_size);
    auto& memory = transfer->GetOwner()->GetMemory();
    const auto address = transfer->GetSourceAddress();
    for (const auto& region : impl->builtin_font_regions) {
        if (region.size != 0) {
            memory.WriteBlock(address + region.offset, impl->builtin_font.data() + region.offset,
                              region.size);
        }
    }
    std::vector<FontRegion> regions{impl->builtin_font_regions.begin(),
                                    impl->builtin_font_regions.end()};
    IPC::ResponseBuilder rb{ctx, 2, 0, 1};
    rb.Push(ResultSuccess);
    rb.PushIpcInterface<INx2FontService>(ctx, system, std::move(regions));
}

// Switch 2: the shared memory GetBuiltInFontData offsets point into (copy handle, u32 size); the
// SDK maps it read-only. Created on first use, so Switch 1 programs don't pay for it.
void IPlatformServiceManager::GetBuiltInFontSharedMemory(HLERequestContext& ctx) {
    LOG_WARNING(Service_NS, "(STUBBED) Switch 2 GetBuiltInFontSharedMemory");
    if (impl->builtin_font_mem == nullptr) {
        const std::size_t size =
            Common::AlignUp((std::max<std::size_t>)(impl->builtin_font.size(), 1), 0x1000);
        auto* const memory = Kernel::KSharedMemory::Create(kernel);
        if (memory == nullptr) {
            IPC::ResponseBuilder rb{ctx, 2};
            rb.Push(Kernel::ResultOutOfResource);
            return;
        }
        const Result result = memory->Initialize(
            kernel, system.DeviceMemory(), nullptr, Kernel::Svc::MemoryPermission::None,
            Kernel::Svc::MemoryPermission::Read, size);
        if (result.IsError()) {
            LOG_ERROR(Service_NS, "Failed to create built-in font shared memory ({:#x} bytes)", size);
            memory->Close(kernel);
            IPC::ResponseBuilder rb{ctx, 2};
            rb.Push(result);
            return;
        }
        Kernel::KSharedMemory::Register(kernel, memory);
        std::memset(memory->GetPointer(), 0, size);
        if (!impl->builtin_font.empty()) {
            std::memcpy(memory->GetPointer(), impl->builtin_font.data(), impl->builtin_font.size());
        }
        impl->builtin_font_mem = memory;
        impl->builtin_font_mem_size = size;
    }
    IPC::ResponseBuilder rb{ctx, 3, 1};
    rb.Push(ResultSuccess);
    rb.Push<u32>(static_cast<u32>(impl->builtin_font_mem_size));
    rb.PushCopyObjects(ctx, *impl->builtin_font_mem);
}

// nn::pl::GetBuiltInFontData(BuiltInFontDataOunce*, BuiltInFontTypeOunce, bool): returns a bool
// indicating whether the font exists and the font's offset/size in built-in font shared memory.
void IPlatformServiceManager::GetBuiltInFontData(HLERequestContext& ctx) {
    // The SDK packs the type in the first byte and the bool in the second; the upper two bytes are
    // uninitialized stack padding.
    IPC::RequestParser rp{ctx};
    const u32 args = rp.Pop<u32>();
    const u32 type = args & 0xff;
    const bool flag = ((args >> 8) & 1) != 0;
    const auto& regions = impl->builtin_font_regions;
    const bool found = type < regions.size() && regions[type].size != 0;
    const FontRegion region = found ? regions[type] : EMPTY_REGION;
    LOG_WARNING(Service_NS, "(STUBBED) Switch 2 GetBuiltInFontData type={} flag={} -> offset={:#x} size={:#x}",
                type, flag, region.offset, region.size);
    IPC::ResponseBuilder rb{ctx, 2 + 4};
    rb.Push(ResultSuccess);
    rb.Push<u32>(found ? 1 : 0);
    rb.Push<u32>(0);
    rb.Push<u32>(region.offset);
    rb.Push<u32>(region.size);
}

IPlatformServiceManager::~IPlatformServiceManager() {
    if (impl->builtin_font_mem != nullptr) {
        impl->builtin_font_mem->Close(kernel);
    }
}

Result IPlatformServiceManager::RequestLoad(SharedFontType type) {
    // Games don't call this so all fonts should be loaded
    LOG_DEBUG(Service_NS, "called, shared_font_type={}", type);
    R_SUCCEED();
}

Result IPlatformServiceManager::GetLoadState(Out<LoadState> out_load_state, SharedFontType type) {
    LOG_DEBUG(Service_NS, "called, shared_font_type={}", type);
    *out_load_state = LoadState::Loaded;
    R_SUCCEED();
}

Result IPlatformServiceManager::GetSize(Out<u32> out_size, SharedFontType type) {
    LOG_DEBUG(Service_NS, "called, shared_font_type={}", type);
    *out_size = impl->GetSharedFontRegion(static_cast<size_t>(type)).size;
    R_SUCCEED();
}

Result IPlatformServiceManager::GetSharedMemoryAddressOffset(Out<u32> out_shared_memory_offset,
                                                             SharedFontType type) {
    LOG_DEBUG(Service_NS, "called, shared_font_type={}", type);
    *out_shared_memory_offset = impl->GetSharedFontRegion(static_cast<size_t>(type)).offset;
    R_SUCCEED();
}

Result IPlatformServiceManager::GetSharedMemoryNativeHandle(OutCopyHandle<Kernel::KSharedMemory> out_shared_memory_native_handle) {
    // Map backing memory for the font data
    LOG_DEBUG(Service_NS, "called");

    // Create shared font memory object
    std::memcpy(kernel.GetFontSharedMem().GetPointer(), impl->shared_font.data(), impl->shared_font.size());

    // FIXME: this shouldn't belong to the kernel
    *out_shared_memory_native_handle = &kernel.GetFontSharedMem();
    R_SUCCEED();
}

Result IPlatformServiceManager::GetSharedFontInOrderOfPriority(
    OutArray<u32, BufferAttr_HipcMapAlias> out_font_codes,
    OutArray<u32, BufferAttr_HipcMapAlias> out_font_offsets,
    OutArray<u32, BufferAttr_HipcMapAlias> out_font_sizes, Out<bool> out_fonts_are_loaded,
    Out<u32> out_font_count, Set::LanguageCode language_code) {
    LOG_DEBUG(Service_NS, "called, language_code={:#x}", language_code);

    // The maximum number of elements that can be returned is 6. Regardless of the available fonts
    // or buffer size.
    constexpr size_t MaxElementCount = 6;

    // TODO(ogniK): Have actual priority order
    const auto max_size = (std::min)({MaxElementCount, out_font_codes.size(), out_font_offsets.size(),
                                    out_font_sizes.size(), impl->shared_font_regions.size()});

    for (size_t i = 0; i < max_size; i++) {
        auto& region = impl->GetSharedFontRegion(i);

        out_font_codes[i] = static_cast<u32>(i);
        out_font_offsets[i] = region.offset;
        out_font_sizes[i] = region.size;
    }

    *out_fonts_are_loaded = true;
    *out_font_count = static_cast<u32>(max_size);
    R_SUCCEED();
}

} // namespace Service::NS
