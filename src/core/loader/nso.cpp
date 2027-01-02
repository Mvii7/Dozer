// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#include "common/common_funcs.h"
#include "common/hex_util.h"
#include "common/logging.h"
#include "common/lz4_compression.h"
#include "common/nx2_switch.h"
#include "common/zbic_compression.h"
#include "common/settings.h"
#include "common/swap.h"
#include "core/core.h"
#include "core/file_sys/patch_manager.h"
#include "core/hle/kernel/code_set.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/loader/fps_target.h"
#include "core/loader/nso.h"
#include "core/loader/nx2_dk_dynamic_fps.h"
#include "core/loader/nx2_dk_foliage.h"
#include "core/loader/nx2_dk_reflections.h"
#include "core/loader/nx2_dk_shadow.h"
#include "core/loader/nx2_mkw_dynamic_fps.h"
#include "core/loader/nx2_oot_dynamic_fps.h"
#include "core/memory.h"
#include "core/nx2_game_defaults.h"

#ifdef HAS_NCE
#include "core/arm/nce/patcher.h"
#endif

namespace Loader {
namespace {
struct MODHeader {
    u32_le magic;
    u32_le dynamic_offset;
    u32_le bss_start_offset;
    u32_le bss_end_offset;
    u32_le eh_frame_hdr_start_offset;
    u32_le eh_frame_hdr_end_offset;
    u32_le module_offset; // Offset to runtime-generated module object. typically equal to .bss base
};
static_assert(sizeof(MODHeader) == 0x1c, "MODHeader has incorrect size.");

constexpr u32 PageAlignSize(u32 size) {
    return static_cast<u32>((size + Core::Memory::YUZU_PAGEMASK) & ~Core::Memory::YUZU_PAGEMASK);
}
} // Anonymous namespace

bool NSOHeader::IsSegmentCompressed(size_t segment_num) const {
    ASSERT_MSG(segment_num < 3, "Invalid segment {}", segment_num);
    return ((flags >> segment_num) & 1) != 0;
}

AppLoader_NSO::AppLoader_NSO(FileSys::VirtualFile file_) : AppLoader(std::move(file_)) {}

FileType AppLoader_NSO::IdentifyType(const FileSys::VirtualFile& in_file) {
    u32 magic = 0;
    if (in_file->ReadObject(&magic) != sizeof(magic)) {
        return FileType::Error;
    }

    if (Common::MakeMagic('N', 'S', 'O', '0') != magic) {
        return FileType::Error;
    }

    return FileType::NSO;
}

std::optional<VAddr> AppLoader_NSO::LoadModule(Kernel::KProcess& process, Core::System& system, const FileSys::VfsFile& nso_file, VAddr load_base, bool should_pass_arguments, bool load_into_process, std::optional<FileSys::PatchManager> pm, std::vector<Core::NCE::Patcher>* patches, s32 patch_index) {
    if (nso_file.GetSize() < sizeof(NSOHeader))
        return std::nullopt;
    NSOHeader nso_header{};
    if (sizeof(NSOHeader) != nso_file.ReadObject(&nso_header))
        return std::nullopt;
    if (nso_header.magic != Common::MakeMagic('N', 'S', 'O', '0'))
        return std::nullopt;
    if (nso_header.segments.empty())
        return std::nullopt;

    // Allocate some space at the beginning if we are patching in PreText mode.
    const size_t module_start = [&]() -> size_t {
#ifdef HAS_NCE
        if (patches && load_into_process) {
            auto* patch = &patches->operator[](patch_index);
            if (patch->GetPatchMode() == Core::NCE::PatchMode::PreText) {
                return patch->GetSectionSize();
            } else if (patch->GetPatchMode() == Core::NCE::PatchMode::Split) {
                return patch->GetPreSectionSize();
            }
        }
#endif
        return 0;
    }();

    auto const last_segment_it = &nso_header.segments[nso_header.segments.size() - 1];
    // Build program image directly in codeset memory :)
    Kernel::CodeSet codeset;
    codeset.memory.resize(module_start + last_segment_it->location + last_segment_it->size);
    {
        std::vector<u8> compressed_data(*std::ranges::max_element(nso_header.segments_compressed_size));
        std::vector<u8> decompressed_size(std::ranges::max_element(nso_header.segments, [](auto const& a, auto const& b) {
            return a.size < b.size;
        })->size);
        for (std::size_t i = 0; i < nso_header.segments.size(); ++i) {
            nso_file.Read(compressed_data.data(), nso_header.segments_compressed_size[i], nso_header.segments[i].offset);
            if (nso_header.IsSegmentCompressed(i)) {
                if (nso_header.IsZBICCompressed()) {
                    // ZBIC compression
                    const int r = Common::Compression::DecompressDataZBIC(
                        std::span<u8>{decompressed_size}.first(nso_header.segments[i].size),
                        std::span<const u8>{compressed_data}.first(nso_header.segments_compressed_size[i])
                    );
                    ASSERT(r > 0);
                } else {
                    // LZ4 compression
                    int r = Common::Compression::DecompressDataLZ4(
                        decompressed_size.data(),
                        nso_header.segments[i].size,
                        compressed_data.data(),
                        nso_header.segments_compressed_size[i]
                    );
                    ASSERT(r == int(nso_header.segments[i].size));
                }

                std::memcpy(
                    codeset.memory.data() + module_start + nso_header.segments[i].location,
                    decompressed_size.data(),
                    nso_header.segments[i].size
                );
            } else {
                // Not compressed
                std::memcpy(
                    codeset.memory.data() + module_start + nso_header.segments[i].location,
                    compressed_data.data(),
                    nso_header.segments[i].size
                );
            }
            codeset.segments[i].addr = module_start + nso_header.segments[i].location;
            codeset.segments[i].offset = module_start + nso_header.segments[i].location;
            codeset.segments[i].size = nso_header.segments[i].size;
        }
    }

    if (should_pass_arguments && !Settings::values.program_args.GetValue().empty()) {
        const auto arg_data{Settings::values.program_args.GetValue()};

        codeset.DataSegment().size += NSO_ARGUMENT_DATA_ALLOCATION_SIZE;
        NSOArgumentHeader args_header{NSO_ARGUMENT_DATA_ALLOCATION_SIZE, static_cast<u32_le>(arg_data.size()), {}};
        const auto end_offset = codeset.memory.size();
        codeset.memory.resize(u32(codeset.memory.size()) + NSO_ARGUMENT_DATA_ALLOCATION_SIZE);
        std::memcpy(codeset.memory.data() + end_offset, &args_header, sizeof(NSOArgumentHeader));
        std::memcpy(codeset.memory.data() + end_offset + sizeof(NSOArgumentHeader), arg_data.data(), arg_data.size());
    }

    codeset.DataSegment().size += nso_header.segments[2].bss_size;
    u32 image_size = PageAlignSize(u32(codeset.memory.size()) + nso_header.segments[2].bss_size);
    codeset.memory.resize(image_size);

    for (std::size_t i = 0; i < nso_header.segments.size(); ++i) {
        codeset.segments[i].size = PageAlignSize(codeset.segments[i].size);
    }

    // EDEN_NX2_MKW_DYN_MIN_FPS's code and state (nx2_mkw_dynamic_fps.h) get two pages of their own
    // after the main module. Both passes reserve them; the first does not know the title yet, and
    // the switch is only set for Mario Kart World. Not with NCE, whose patches also go there.
    const char* const mkw_dyn_switch = std::getenv("EDEN_NX2_MKW_DYN");
    const char* const mkw_dyn_min_fps = std::getenv("EDEN_NX2_MKW_DYN_MIN_FPS");
    const u32 mkw_extra_at = image_size;
    u32 mkw_extra = 0;
    if (nso_file.GetName() == "main" && Nx2MkwDynamicFps::Enabled(mkw_dyn_switch) &&
        Nx2MkwDynamicFps::MaxSteps(mkw_dyn_min_fps) != 0 && !Settings::IsNceEnabled()) {
        mkw_extra = Nx2MkwDynamicFps::ExtraBytes;
        image_size += mkw_extra;
        codeset.memory.resize(image_size);
    }

    // Apply patches if necessary
    const auto name = nso_file.GetName();
    if (pm && (pm->HasNSOPatch(nso_header.build_id, name) || Settings::values.dump_nso)) {
        std::span<u8> patchable_section(codeset.memory.data() + module_start, codeset.memory.size() - module_start);
        std::vector<u8> pi_header(sizeof(NSOHeader) + patchable_section.size());
        std::memcpy(pi_header.data(), &nso_header, sizeof(NSOHeader));
        std::memcpy(pi_header.data() + sizeof(NSOHeader), patchable_section.data(),
                    patchable_section.size());

        pi_header = pm->PatchNSO(pi_header, name);

        std::copy(pi_header.begin() + sizeof(NSOHeader), pi_header.end(), patchable_section.data());
    }

    // EDEN_NX2_DK_DYN=1 (off by default): Donkey Kong Bananza's dynamic frame rate
    // (nx2_dk_dynamic_fps.h). Off, no module is touched.
    const char* const dk_dyn_switch = std::getenv("EDEN_NX2_DK_DYN");
    // EDEN_NX2_DK_DYN_MIN_FPS=<1-60> (unset: 25; the game's: 40): below it the whole interval.
    const Nx2DkDynamicFps::MinFps dk_dyn_min_fps = [] {
        const char* value = std::getenv("EDEN_NX2_DK_DYN_MIN_FPS");
        auto parsed = Nx2DkDynamicFps::ParseMinFps(value);
        if (parsed.refused) {
            LOG_WARNING(Loader, "EDEN_NX2_DK_DYN_MIN_FPS=\"{}\": not a whole number of 1-60, the "
                                "game's 40 kept",
                        value);
        } else if (parsed.fps == 0) {
            parsed.fps = Nx2DkDynamicFps::MinFpsDefault;
        }
        return parsed;
    }();
    {
        const auto& text = nso_header.segments[0];
        const size_t text_start = module_start + text.location;
        const std::span<u8> image{codeset.memory};
        const auto dk_dyn = Nx2DkDynamicFps::ApplyIfEnabled(
            dk_dyn_switch, process.GetProgramId(), name,
            text_start <= image.size() ? image.subspan(text_start) : std::span<u8>{}, text.size,
            PageAlignSize(text.size), dk_dyn_min_fps.fps);
        if (dk_dyn) {
            Core::g_nx2_dk_dyn_applied.store(dk_dyn->applied, std::memory_order_relaxed);
            if (dk_dyn->applied) {
                LOG_INFO(Loader,
                         "Donkey Kong Bananza: dynamic FPS on (main+{:#x}, main+{:#x}, main+{:#x}; "
                         "EDEN_NX2_DK_DYN)",
                         text.location + dk_dyn->controller * sizeof(u32),
                         text.location + dk_dyn->sleep * sizeof(u32),
                         text.location + dk_dyn->step * sizeof(u32));
                if (dk_dyn->min_fps != 0) {
                    LOG_INFO(Loader,
                             "Donkey Kong Bananza: the whole interval below {} fps instead of 40 "
                             "(main+{:#x}; EDEN_NX2_DK_DYN_MIN_FPS)",
                             dk_dyn->min_fps,
                             text.location +
                                 (dk_dyn->controller + Nx2DkDynamicFps::LowTargetOffset) *
                                     sizeof(u32));
                } else if (dk_dyn->min_fps_missed) {
                    LOG_WARNING(Loader, "Donkey Kong Bananza: EDEN_NX2_DK_DYN_MIN_FPS not "
                                        "applied: the 40 fps checks are not where expected");
                }
                // EDEN_NX2_DK_DYN_NOWAIT=0 keeps the vsync function's wait, which Mario Kart
                // World's patch skips too (nx2_mkw_dynamic_fps.h); on by default.
                const char* const nowait = std::getenv("EDEN_NX2_DK_DYN_NOWAIT");
                if (nowait == nullptr || nowait[0] != '0') {
                    const auto wait = Nx2MkwDynamicFps::SkipVblankWait(
                        text_start <= image.size() ? image.subspan(text_start) : std::span<u8>{},
                        text.size);
                    if (wait.applied) {
                        LOG_INFO(Loader,
                                 "Donkey Kong Bananza: vblank wait skipped (main+{:#x}; "
                                 "EDEN_NX2_DK_DYN_NOWAIT)",
                                 text.location + wait.site * sizeof(u32));
                    } else {
                        LOG_WARNING(Loader,
                                    "Donkey Kong Bananza: EDEN_NX2_DK_DYN_NOWAIT not applied "
                                    "({} matches)",
                                    wait.matches);
                    }
                }
            } else {
                LOG_WARNING(Loader,
                            "Donkey Kong Bananza: dynamic FPS not applied ({}, {}, {} matches; "
                            "EDEN_NX2_DK_DYN)",
                            dk_dyn->controller_matches, dk_dyn->sleep_matches,
                            dk_dyn->step_matches);
            }
        }
    }

    // EDEN_NX2_DK_SHADOW_CASCADES=<1-3> (unset by default): Bananza's shadow quality
    // (nx2_dk_shadow.h).
    const int dk_shadow_cascades =
        Nx2DkShadow::CascadesFrom(std::getenv(Nx2DkShadow::Switch));
    if (dk_shadow_cascades == 0 && Nx2DkShadow::IsTarget(process.GetProgramId(), name)) {
        LOG_INFO(Loader, "Donkey Kong Bananza: sun shadow cascades the game's own ({} unset or 0)",
                 Nx2DkShadow::Switch);
    } else if (dk_shadow_cascades != 0 && Nx2DkShadow::IsTarget(process.GetProgramId(), name)) {
        const auto& text = nso_header.segments[0];
        const size_t text_start = module_start + text.location;
        const std::span<u8> image{codeset.memory};
        if (text_start <= image.size() &&
            Nx2DkShadow::Apply(image.subspan(text_start), text.size, PageAlignSize(text.size),
                               dk_shadow_cascades)) {
            LOG_INFO(Loader, "Donkey Kong Bananza: sun shadow cascades capped at {} ({})",
                     dk_shadow_cascades, Nx2DkShadow::Switch);
        } else {
            LOG_WARNING(Loader,
                        "Donkey Kong Bananza: {} not applied: the shadow setup is not where "
                        "expected",
                        Nx2DkShadow::Switch);
        }
    }

    // EDEN_NX2_DK_FOLIAGE_DISTANCE=<20-700> (unset by default): the foliage models without a draw
    // distance of their own take the code's default of 100, brought down to a distance under it
    // here (nx2_dk_foliage.h; the others are in the game's data). Read on each boot, as the
    // RomFS layer is.
    const auto dk_foliage = Nx2DkFoliage::LevelsFromEnvironment();
    if (dk_foliage.distance != 0 && dk_foliage.distance < 100 &&
        Nx2DkReflections::IsTarget(process.GetProgramId(), name)) {
        const auto& text = nso_header.segments[0];
        const size_t text_start = module_start + text.location;
        const std::span<u8> image{codeset.memory};
        if (text_start <= image.size() &&
            Nx2DkFoliage::PatchDefaultDistance(image.subspan(text_start), text.size,
                                               PageAlignSize(text.size), dk_foliage)) {
            LOG_INFO(Loader,
                     "Donkey Kong Bananza: the default foliage draw distance brought down to {} "
                     "({})",
                     dk_foliage.distance, Nx2DkFoliage::DistanceSwitch);
        } else {
            LOG_WARNING(Loader,
                        "Donkey Kong Bananza: {} not applied to the default distance: not where "
                        "expected, or shared with other code",
                        Nx2DkFoliage::DistanceSwitch);
        }
    }

    // EDEN_NX2_DK_CUBEMAP_INTERVAL=<1-240> (unset by default): how often Bananza's reflection
    // cube map is captured (nx2_dk_reflections.h).
    const int dk_cubemap_interval =
        Nx2DkReflections::IntervalFrom(std::getenv(Nx2DkReflections::IntervalSwitch));
    if (Nx2DkReflections::IsTarget(process.GetProgramId(), name)) {
        if (dk_cubemap_interval == 0 || dk_cubemap_interval == Nx2DkReflections::GameInterval) {
            LOG_INFO(Loader, "Donkey Kong Bananza: reflections the game's own ({} unset or 8)",
                     Nx2DkReflections::IntervalSwitch);
        } else {
            const auto& text = nso_header.segments[0];
            const size_t text_start = module_start + text.location;
            const std::span<u8> image{codeset.memory};
            if (Nx2DkReflections::Apply(
                    text_start <= image.size() ? image.subspan(text_start) : std::span<u8>{},
                    text.size, dk_cubemap_interval)) {
                LOG_INFO(Loader, "Donkey Kong Bananza: reflections captured every {} frames ({})",
                         dk_cubemap_interval, Nx2DkReflections::IntervalSwitch);
            } else {
                LOG_WARNING(Loader, "Donkey Kong Bananza: {} not applied: not where expected",
                            Nx2DkReflections::IntervalSwitch);
            }
        }
    }

    // EDEN_NX2_MKW_DYN=1 (off by default): Mario Kart World's dynamic frame rate
    // (nx2_mkw_dynamic_fps.h). Off, no module is touched.
    // EDEN_NX2_MKW_DYN_MIN_FPS=<15|20|30> (unset: 15; 30: off): full speed down to it.
    {
        const auto& text = nso_header.segments[0];
        const size_t text_start = module_start + text.location;
        const std::span<u8> image{codeset.memory};
        const u64 cave = mkw_extra != 0 ? mkw_extra_at - text_start : 0;
        const auto mkw_dyn = Nx2MkwDynamicFps::ApplyIfEnabled(
            mkw_dyn_switch, process.GetProgramId(), name,
            text_start <= image.size() ? image.subspan(text_start) : std::span<u8>{}, text.size,
            cave, cave != 0 ? cave + 0x1000 : 0, Nx2MkwDynamicFps::MaxSteps(mkw_dyn_min_fps));
        if (mkw_dyn) {
            Core::g_nx2_mkw_dyn_applied.store(mkw_dyn->applied, std::memory_order_relaxed);
            if (mkw_dyn->applied) {
                LOG_INFO(Loader,
                         "Mario Kart World: dynamic FPS on (main+{:#x}, main+{:#x}, main+{:#x}; "
                         "EDEN_NX2_MKW_DYN)",
                         text.location + mkw_dyn->mode * sizeof(u32),
                         text.location + mkw_dyn->frame_time * sizeof(u32),
                         text.location + mkw_dyn->vblank_wait * sizeof(u32));
                if (mkw_dyn->max_steps != 0) {
                    if (load_into_process) {
                        Core::g_nx2_mkw_dyn_counts.store(load_base + mkw_extra_at + 0x1000 +
                                                             Nx2MkwDynamicFps::CountsOffset,
                                                         std::memory_order_relaxed);
                    }
                    LOG_INFO(Loader,
                             "Mario Kart World: up to {} vblanks a frame, full speed down to {} fps "
                             "(EDEN_NX2_MKW_DYN_MIN_FPS)",
                             mkw_dyn->max_steps, 60 / mkw_dyn->max_steps);
                } else if (mkw_dyn->min_fps_missed) {
                    LOG_WARNING(Loader, "Mario Kart World: EDEN_NX2_MKW_DYN_MIN_FPS not applied: "
                                        "not with NCE");
                } else if (!Nx2MkwDynamicFps::KnownMinFps(mkw_dyn_min_fps)) {
                    LOG_WARNING(Loader, "EDEN_NX2_MKW_DYN_MIN_FPS=\"{}\": not 20, 15 or 30, "
                                        "full speed only down to 30 fps",
                                mkw_dyn_min_fps);
                }
            } else {
                LOG_WARNING(Loader,
                            "Mario Kart World: dynamic FPS not applied (mode {}, frame time {}, "
                            "vblank wait {} matches; EDEN_NX2_MKW_DYN)",
                            mkw_dyn->mode_matches, mkw_dyn->frame_time_matches,
                            mkw_dyn->vblank_wait_matches);
            }
        }
    }

    // EDEN_NX2_OOT_DYN=1 (the Tuning tab and the launchers set it): Ocarina of Time keeps its
    // speed below 60 fps (nx2_oot_dynamic_fps.h). Off, no module is touched.
    if (const char* const oot_dyn = Common::Nx2Switch::GetEnv("EDEN_NX2_OOT_DYN");
        oot_dyn != nullptr && oot_dyn[0] == '1' && name == "main" &&
        process.GetProgramId() == Nx2OotDynamicFps::ProgramId) {
        const auto& text = nso_header.segments[0];
        switch (Nx2OotDynamicFps::Apply(std::span<u8>{codeset.memory}.subspan(module_start),
                                        size_t{text.location} + text.size, nso_header.build_id)) {
        case Nx2OotDynamicFps::Result::Applied:
            Core::g_nx2_oot_dyn_applied.store(true, std::memory_order_relaxed);
            LOG_INFO(Loader, "Ocarina of Time: dynamic FPS on (EDEN_NX2_OOT_DYN)");
            break;
        case Nx2OotDynamicFps::Result::OtherBuild:
            LOG_WARNING(Loader, "Ocarina of Time: dynamic FPS not applied, it is for another build "
                                "of the game (EDEN_NX2_OOT_DYN)");
            break;
        case Nx2OotDynamicFps::Result::Changed:
            LOG_WARNING(Loader, "Ocarina of Time: dynamic FPS not applied, the code or memory it "
                                "uses is not as expected, maybe another mod's (EDEN_NX2_OOT_DYN)");
            break;
        }
    }

    // Fire Emblem: Fortune's Weave's target frame rate (nx2_gsv.h, EDEN_NX2_FE_60FPS).
    // Only scan when loading into the process; offsets for build DB93B0125F485060 are preferred.
    u64 frame_target_offset = 0;
    u32 frame_target_field = 0;
    if (load_into_process && name == "main" &&
        Core::Nx2GameDefaults::SameGame(process.GetProgramId(),
                                        Core::Nx2GameDefaults::FireEmblemFortunesWeave.program_id)) {
        const auto& text = nso_header.segments[0];
        const auto& data = nso_header.segments[2];
        const std::span<const u8> image{codeset.memory.data() + module_start,
                                        codeset.memory.size() - module_start};
        auto target = FpsTarget::Find(image, text.location, text.size, data.location);
        const auto build_id = Common::HexToString(std::span{nso_header.build_id}.first(8));
        if (build_id == "DB93B0125F485060") {
            const FpsTarget::Target known{
                .global_offset = 0x21E60D8,
                .field_offset = 0x1DC,
                .readers = target ? target->readers : 0,
                .stores_of_thirty = target ? target->stores_of_thirty : 0,
            };
            if (target && (target->global_offset != known.global_offset ||
                           target->field_offset != known.field_offset)) {
                LOG_WARNING(Loader,
                            "Fire Emblem: Fortune's Weave: scan found main+{:#x} +{:#x}, using "
                            "the known main+{:#x} +{:#x} for build {}",
                            target->global_offset, target->field_offset, known.global_offset,
                            known.field_offset, build_id);
            }
            target = known;
        }
        if (target) {
            frame_target_offset = target->global_offset;
            frame_target_field = target->field_offset;
            LOG_INFO(Loader,
                     "Fire Emblem: Fortune's Weave target frame rate at main+{:#x} +{:#x} "
                     "({} readers of 60 / target, {} stores of 30)",
                     frame_target_offset, frame_target_field, target->readers,
                     target->stores_of_thirty);
        } else {
            LOG_WARNING(Loader,
                        "Fire Emblem: Fortune's Weave target frame rate not found (build {})",
                        build_id);
        }
    }

#ifdef HAS_NCE
    // If we are computing the process code layout and using nce backend, patch.
    const auto& code = codeset.CodeSegment();
    auto* patch = patches ? &patches->operator[](patch_index) : nullptr;
    if (patch && !load_into_process) {
        //Set module ID using build_id from the NSO header
        patch->SetModuleID(nso_header.build_id);
        // Patch SVCs and MRS calls in the guest code
        while (!patch->PatchText(codeset.memory, code)) {
            patch = &patches->emplace_back();
            patch->SetModuleID(nso_header.build_id);  // In case the patcher is changed for big modules, the new patcher should also have the build_id
        }
    } else if (patch) {
        // Relocate code patch and copy to the program image.
        // Save size before RelocateAndCopy (which may resize)
        const size_t size_before_relocate = codeset.memory.size();
        if (patch->RelocateAndCopy(load_base, code, codeset.memory, &process.GetPostHandlers())) {
            // Update patch section.
            auto& patch_segment = codeset.PatchSegment();
            auto& post_patch_segment = codeset.PostPatchSegment();
            const auto patch_mode = patch->GetPatchMode();
            if (patch_mode == Core::NCE::PatchMode::PreText) {
                patch_segment.addr = 0;
                patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            } else if (patch_mode == Core::NCE::PatchMode::Split) {
                // For Split-mode, we are using pre-patch buffer at start, post-patch buffer at end
                patch_segment.addr = 0;
                patch_segment.size = static_cast<u32>(patch->GetPreSectionSize());
                post_patch_segment.addr = size_before_relocate;
                post_patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            } else {
                patch_segment.addr = image_size;
                patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            }
        }

        // Refresh image_size to take account the patch section if it was added by RelocateAndCopy
        image_size = static_cast<u32>(codeset.memory.size());
    }
#endif

    // If we aren't actually loading (i.e. just computing the process code layout), we are done
    if (!load_into_process) {
#ifdef HAS_NCE
        // Ok, so for Split mode, we need to account for pre-patch and post-patch space
        // which will be added during RelocateAndCopy in the second pass. Where it crashed
        // in Android Studio at PreText. May be a better way. Works for now.
        if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::Split) {
            return load_base + patch->GetPreSectionSize() + image_size + patch->GetSectionSize();
        } else if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::PreText) {
            return load_base + patch->GetSectionSize() + image_size;
        } else if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::PostData) {
            return load_base + image_size + patch->GetSectionSize();
        }
#endif
        return load_base + image_size;
    }

    // Apply cheats if they exist and the program has a valid title ID
    if (pm) {
        // TODO(Maufeat): Check if there is a better way to check
        if (name == "main")
            system.SetApplicationProcessBuildID(nso_header.build_id);

        const auto cheats = pm->CreateCheatList(nso_header.build_id);
        if (!cheats.empty()) {
            system.RegisterCheatList(cheats, nso_header.build_id, load_base, image_size);
        }
    }

    // Load codeset for current process
    LOG_INFO(Loader, "Module {} loaded at {:#x} (size {:#x})", nso_file.GetName(), load_base, image_size);
    const VAddr rodata = load_base + GetInteger(codeset.RODataSegment().addr);
    process.RegisterLoadedModule({
        .base = load_base,
        .end = load_base + image_size,
        .name = nso_file.GetName(),
        .dynsym = rodata + nso_header.dynsyn_extent.data_offset,
        .dynsym_size = nso_header.dynsyn_extent.size,
        .dynstr = rodata + nso_header.dynstr_extent.data_offset,
        .dynstr_size = nso_header.dynstr_extent.size,
    });
    if (mkw_extra != 0) {
        codeset.ExtraCodeSegment().addr = mkw_extra_at;
        codeset.ExtraCodeSegment().size = 0x1000;
        codeset.ExtraDataSegment().addr = mkw_extra_at + 0x1000;
        codeset.ExtraDataSegment().size = 0x1000;
    }
    process.LoadModule(system.Kernel(), std::move(codeset), load_base);
    if (frame_target_offset != 0) {
        process.SetFrameTarget(load_base + module_start + frame_target_offset, frame_target_field);
    }
    return load_base + image_size;
}

AppLoader_NSO::LoadResult AppLoader_NSO::Load(Kernel::KProcess& process, Core::System& system) {
    if (is_loaded) {
        return {ResultStatus::ErrorAlreadyLoaded, {}};
    }

    modules.clear();

    // Load module
    const VAddr base_address = GetInteger(process.GetEntryPoint());
    if (!LoadModule(process, system, *file, base_address, true, true)) {
        return {ResultStatus::ErrorLoadingNSO, {}};
    }

    modules.insert_or_assign(base_address, file->GetName());
    LOG_DEBUG(Loader, "loaded module {} @ {:#x}", file->GetName(), base_address);

    is_loaded = true;
    return {ResultStatus::Success, LoadParameters{Kernel::KThread::DefaultThreadPriority,
                                                  Core::Memory::DEFAULT_STACK_SIZE}};
}

ResultStatus AppLoader_NSO::ReadNSOModules(Modules& out_modules) {
    out_modules = this->modules;
    return ResultStatus::Success;
}

} // namespace Loader
