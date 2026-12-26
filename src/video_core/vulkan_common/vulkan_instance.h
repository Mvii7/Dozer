// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "common/dynamic_library.h"
#include "core/frontend/emu_window.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

struct SharedInstance {
    std::shared_ptr<Common::DynamicLibrary> library;
    vk::InstanceDispatch dld{};
    vk::Instance instance;
};

/**
 * Create a Vulkan instance
 *
 * @param library            Dynamic library to load the Vulkan instance from
 * @param dld                Dispatch table to load function pointers into
 * @param required_version   Required Vulkan version (for example, VK_API_VERSION_1_1)
 * @param window_type        Window system type's enabled extension
 * @param enable_validation  Whether to enable Vulkan validation layers or not
 * @param optional_extensions Further instance extensions, enabled where available
 *
 * @return A new Vulkan instance
 * @throw vk::Exception on failure
 */
[[nodiscard]] vk::Instance CreateInstance(
    const Common::DynamicLibrary& library, vk::InstanceDispatch& dld, u32 required_version,
    Core::Frontend::WindowSystemType window_type = Core::Frontend::WindowSystemType::Headless,
    bool enable_validation = false, std::span<const std::string> optional_extensions = {});

/// Returns a cached Vulkan instance matching the requested parameters (except on Android).
[[nodiscard]] std::shared_ptr<SharedInstance> GetOrCreateInstance(
    std::shared_ptr<Common::DynamicLibrary> library, u32 required_version,
    Core::Frontend::WindowSystemType window_type = Core::Frontend::WindowSystemType::Headless,
    bool enable_validation = false, const std::vector<std::string>& optional_extensions = {});

} // namespace Vulkan
