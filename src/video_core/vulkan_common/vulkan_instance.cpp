// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "common/dynamic_library.h"
#include "common/logging.h"
#include <ranges>
#include <vulkan/vulkan_core.h>
#include "core/frontend/emu_window.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
namespace {

[[nodiscard]] bool AreExtensionsSupported(const vk::InstanceDispatch& dld, std::vector<VkExtensionProperties> const& properties, std::span<const char* const> extensions) {
    for (const char* extension : extensions) {
        const auto it = std::ranges::find_if(properties, [extension](const auto& prop) {
            return std::strcmp(extension, prop.extensionName) == 0;
        });
        if (it == properties.end()) {
            LOG_ERROR(Render_Vulkan, "Required instance extension {} is not available", extension);
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::vector<const char*> RequiredExtensions(
    const vk::InstanceDispatch& dld, std::vector<VkExtensionProperties> const& properties,
    Core::Frontend::WindowSystemType window_type, bool enable_validation) {
    std::vector<const char*> extensions;
    extensions.reserve(6);
    switch (window_type) {
    case Core::Frontend::WindowSystemType::Headless:
        break;
#ifdef _WIN32
    case Core::Frontend::WindowSystemType::Windows:
        extensions.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
        break;
#elif defined(__APPLE__)
    case Core::Frontend::WindowSystemType::Cocoa:
        extensions.push_back(VK_EXT_METAL_SURFACE_EXTENSION_NAME);
        break;
#elif defined(__ANDROID__)
    case Core::Frontend::WindowSystemType::Android:
        extensions.push_back(VK_KHR_ANDROID_SURFACE_EXTENSION_NAME);
        break;
#elif defined(__HAIKU__)
    case Core::Frontend::WindowSystemType::Xcb:
        extensions.push_back(VK_KHR_XCB_SURFACE_EXTENSION_NAME);
        break;
#else
    case Core::Frontend::WindowSystemType::X11:
        extensions.push_back(VK_KHR_XLIB_SURFACE_EXTENSION_NAME);
        break;
    case Core::Frontend::WindowSystemType::Wayland:
        extensions.push_back(VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME);
        break;
#endif
    default:
        LOG_ERROR(Render_Vulkan, "Presentation not supported on this platform");
        break;
    }
    if (window_type != Core::Frontend::WindowSystemType::Headless) {
        extensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
        if (std::ranges::any_of(properties, [](const VkExtensionProperties& property) {
                return std::strcmp(property.extensionName,
                                   VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0;
            })) {
            extensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
        }
    }
    // Probe optional extensions against the same snapshot the caller verifies against, so the
    // check here and the verification in CreateInstance can never disagree (see TOCTOU note below).
#ifdef __APPLE__
    if (AreExtensionsSupported(dld, properties, std::array{VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME}))
        extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#endif
    if (enable_validation && AreExtensionsSupported(dld, properties, std::array{VK_EXT_DEBUG_UTILS_EXTENSION_NAME}))
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    return extensions;
}

[[nodiscard]] std::vector<const char*> Layers(bool enable_validation) {
    std::vector<const char*> layers;
    if (enable_validation) {
        layers.push_back("VK_LAYER_KHRONOS_validation");
    }
    return layers;
}

void RemoveUnavailableLayers(const vk::InstanceDispatch& dld, std::vector<const char*>& layers) {
    const std::optional layer_properties = vk::EnumerateInstanceLayerProperties(dld);
    if (!layer_properties) {
        LOG_ERROR(Render_Vulkan, "Failed to query layer properties, disabling layers");
        layers.clear();
    }
    std::erase_if(layers, [&layer_properties](const char* layer) {
        const auto comp = [layer](const VkLayerProperties& layer_property) {
            return std::strcmp(layer, layer_property.layerName) == 0;
        };
        const auto it = std::ranges::find_if(*layer_properties, comp);
        if (it == layer_properties->end()) {
            LOG_ERROR(Render_Vulkan, "Layer {} not available, removing it", layer);
            return true;
        }
        return false;
    });
}
} // Anonymous namespace

vk::Instance CreateInstance(const Common::DynamicLibrary& library, vk::InstanceDispatch& dld,
                            u32 required_version, Core::Frontend::WindowSystemType window_type,
                            bool enable_validation,
                            std::span<const std::string> optional_extensions) {
    if (!library.IsOpen()) {
        LOG_ERROR(Render_Vulkan, "Vulkan library not available");
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
    if (!library.GetSymbol("vkGetInstanceProcAddr", &dld.vkGetInstanceProcAddr)) {
        LOG_ERROR(Render_Vulkan, "vkGetInstanceProcAddr not present in Vulkan");
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
    if (!vk::Load(dld)) {
        LOG_ERROR(Render_Vulkan, "Failed to load Vulkan function pointers");
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
    // Enumerate instance extensions exactly once. RequiredExtensions() used to enumerate a second
    // time internally; if the driver returned a different set between the two calls (a real TOCTOU
    // seen on some AMD iGPU drivers), an extension added to the list could be missing from the
    // verification snapshot, throwing EXTENSION_NOT_PRESENT on an otherwise valid launch. Sharing
    // one snapshot for both the optional-extension probe and the final check removes that window.
    auto const properties = vk::EnumerateInstanceExtensionProperties(dld);
    if (!properties) {
        LOG_ERROR(Render_Vulkan, "Failed to query instance extension properties");
        throw vk::Exception(VK_ERROR_EXTENSION_NOT_PRESENT);
    }
    std::vector<const char*> extensions =
        RequiredExtensions(dld, *properties, window_type, enable_validation);
    for (const std::string& name : optional_extensions) {
        const auto same = [&name](const char* other) { return name == other; };
        if (std::ranges::none_of(extensions, same) &&
            AreExtensionsSupported(dld, *properties, std::array{name.c_str()})) {
            extensions.push_back(name.c_str());
        }
    }
    if (!AreExtensionsSupported(dld, *properties, extensions))
        throw vk::Exception(VK_ERROR_EXTENSION_NOT_PRESENT);
    std::vector<const char*> layers = Layers(enable_validation);
    RemoveUnavailableLayers(dld, layers);

    const u32 available_version = vk::AvailableVersion(dld);
    if (available_version < required_version) {
        LOG_ERROR(Render_Vulkan, "Vulkan {}.{} is not supported, {}.{} is required",
                  VK_VERSION_MAJOR(available_version), VK_VERSION_MINOR(available_version),
                  VK_VERSION_MAJOR(required_version), VK_VERSION_MINOR(required_version));
        throw vk::Exception(VK_ERROR_INCOMPATIBLE_DRIVER);
    }
    vk::Instance instance =
        std::async([&] {
            return vk::Instance::Create(available_version, layers, extensions, dld);
        }).get();
    if (!vk::Load(*instance, dld)) {
        LOG_ERROR(Render_Vulkan, "Failed to load Vulkan instance function pointers");
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
    return instance;
}

std::shared_ptr<SharedInstance> GetOrCreateInstance(
    std::shared_ptr<Common::DynamicLibrary> library, u32 required_version,
    Core::Frontend::WindowSystemType window_type, bool enable_validation,
    const std::vector<std::string>& optional_extensions) {
    if (!library || !library->IsOpen()) {
        LOG_ERROR(Render_Vulkan, "Vulkan library not available");
        throw vk::Exception(VK_ERROR_INITIALIZATION_FAILED);
    }
#ifdef __ANDROID__
    auto shared = std::make_shared<SharedInstance>();
    shared->library = std::move(library);
    shared->instance = CreateInstance(*shared->library, shared->dld, required_version, window_type,
                                      enable_validation, optional_extensions);
    return shared;
#else
    struct Entry {
        u32 required_version;
        Core::Frontend::WindowSystemType window_type;
        bool enable_validation;
        std::vector<std::string> optional_extensions;
        std::shared_ptr<SharedInstance> shared;
    };
    struct InstanceCache {
        std::mutex mutex;
        std::vector<Entry> entries;
    };
    // Intentionally leaked so static destructors never call vkDestroyInstance during DLL teardown.
    static auto* const cache = new InstanceCache{};
    std::scoped_lock lock{cache->mutex};
    for (const Entry& entry : cache->entries) {
        if (entry.required_version == required_version && entry.window_type == window_type &&
            entry.enable_validation == enable_validation &&
            entry.optional_extensions == optional_extensions && entry.shared &&
            entry.shared->library == library) {
            LOG_INFO(Render_Vulkan, "Reusing cached Vulkan instance ({:#x})",
                     static_cast<u64>(reinterpret_cast<uintptr_t>(*entry.shared->instance)));
            return entry.shared;
        }
    }
    auto shared = std::make_shared<SharedInstance>();
    shared->library = std::move(library);
    shared->instance = CreateInstance(*shared->library, shared->dld, required_version, window_type,
                                      enable_validation, optional_extensions);
    cache->entries.push_back(Entry{
        .required_version = required_version,
        .window_type = window_type,
        .enable_validation = enable_validation,
        .optional_extensions = optional_extensions,
        .shared = shared,
    });
    return shared;
#endif
}

} // namespace Vulkan
