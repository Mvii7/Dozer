// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// NVIDIA DLSS super resolution through NVIDIA Streamline (ported from Lichii and Eglantine).
// Only Streamline's MIT-licensed headers are built in: NVIDIA's DLLs are loaded at run time from
// the user's PC, and none ship with the emulator.

#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::Streamline {

/// NVIDIA's files DLSS needs, as found on this PC. Paths are empty when missing.
struct DlssFiles {
    std::filesystem::path folder;     ///< Where the loader is, or where it should go
    std::filesystem::path interposer; ///< sl.interposer.dll (Streamline's loader)
    std::filesystem::path model;      ///< nvngx_dlss.dll next to the loader
    std::filesystem::path app_model;  ///< Newest DLSS the NVIDIA app downloaded
    std::string interposer_version;
    std::string model_version;
    std::string app_model_version;
    std::vector<std::string> missing; ///< File names, without a model the NVIDIA app has
    bool mixed{};                     ///< The sl.* files are not all from one release

    [[nodiscard]] bool Ready() const {
        return missing.empty() && !mixed;
    }
};

[[nodiscard]] DlssFiles FindDlssFiles();

/// The files DlssFiles looks for, all part of a Streamline release.
[[nodiscard]] std::span<const char* const> RequiredFiles();

/// Whether a file carries NVIDIA's signature: Streamline's own for its modules (sl.*), an
/// Authenticode one for the others.
[[nodiscard]] bool IsGenuine(const std::filesystem::path& path, bool streamline_module);

/// When the NVIDIA DLSS setting is on and the game's DLSS is one we replace, loads the user's
/// sl.interposer.dll and starts Streamline. Call before creating the renderer's instance.
bool Start();

/// Whether Streamline is running and waiting for the renderer's device.
[[nodiscard]] bool WantsDevice();

/// Extensions DLSS asks for (empty when Streamline isn't running).
[[nodiscard]] std::vector<std::string> InstanceExtensions();
[[nodiscard]] std::vector<std::string> DeviceExtensions();

/// The Vulkan 1.2 and 1.3 device features DLSS needs, by their Vulkan names.
[[nodiscard]] std::vector<std::string> DeviceFeatures();

/// Hands the renderer's device to Streamline and routes the swapchain calls through it, as
/// Streamline's manual hooking needs. Stops Streamline and returns false when DLSS can't run.
bool AttachDevice(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                  u32 graphics_family, vk::DeviceDispatch& dld);

/// Whether DLSS can run on the attached device.
[[nodiscard]] bool IsDlssAvailable();

/// Shuts Streamline down; call before the device is destroyed.
void Stop();

} // namespace Vulkan::Streamline
