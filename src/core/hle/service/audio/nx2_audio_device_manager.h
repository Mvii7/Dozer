// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <string_view>

#include "audio_core/audio_core.h"
#include "audio_core/sink/sink.h"
#include "common/string_util.h"
#include "core/core.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/service/audio/errors.h"
#include "core/hle/service/ipc_helpers.h"
#include "core/hle/service/kernel_helpers.h"
#include "core/hle/service/service.h"

namespace Service::Audio {

// Switch 2 virtual output devices (nn::audio::ListVirtualOutputDevices and friends), reached through
// the object auddmg:u command 0 returns. Eden plays everything through one stereo 48 kHz output, so
// there is one virtual device. The nx2: name keeps the other commands auto-stubbed and logged.
// - 0(u32): u32 count, the device names in the out buffer (0x100 bytes each).
// - 100(u32): the default device's name in the out buffer.
// - 300(16-byte stream format, name buffer): whether the format is supported (result only).
// - 401(u32, name buffer): the device's 0x228-byte property block in the out buffer. The sdk hands
//   the game the name, the channel count (0x108) and the u64 at 0x218; with the zeroed placeholder
//   reply it saw 0 channels and Switch Sports failed to set up audio (2153-1604).
// - 500(16 bytes, name buffer): an event signalled when the device's state changes.
// - 700(u32 stream id, u32 device functionality, name buffer): attach a sysmix stream to the
//   device, which starts it (nn::audio::devmgr::AttachStream, behind OutputStream Start).
// - 800(u32 stream id): detach it again (Stop).
class INx2AudioVirtualDeviceManager final : public ServiceFramework<INx2AudioVirtualDeviceManager> {
public:
    explicit INx2AudioVirtualDeviceManager(Core::System& system_)
        : ServiceFramework{system_, "nx2:auddmg:u:manager"},
          service_context{system_, "nx2:auddmg:u:manager"},
          state_event{service_context.CreateEvent("nx2:auddmg:u:StateEvent")} {
        // clang-format off
        static const FunctionInfo functions[] = {
            {0, &INx2AudioVirtualDeviceManager::ListVirtualOutputDevices, "ListVirtualOutputDevices"},
            {100, &INx2AudioVirtualDeviceManager::GetDefaultVirtualOutputDevice, "GetDefaultVirtualOutputDevice"},
            {300, &INx2AudioVirtualDeviceManager::IsStreamFormatSupported, "IsVirtualOutputDeviceStreamFormatSupported"},
            {401, &INx2AudioVirtualDeviceManager::GetVirtualOutputDeviceProperties, "GetVirtualOutputDeviceProperties"},
            {500, &INx2AudioVirtualDeviceManager::AcquireStateChangeEvent, "AcquireVirtualOutputDeviceStateEvent (guessed)"},
            {700, &INx2AudioVirtualDeviceManager::AttachStream, "AttachStream"},
            {800, &INx2AudioVirtualDeviceManager::DetachStream, "DetachStream"},
        };
        // clang-format on
        RegisterHandlers(functions);
    }

    ~INx2AudioVirtualDeviceManager() override {
        service_context.CloseEvent(state_event);
    }

private:
    static constexpr std::size_t NameSize = 0x100;
    static constexpr std::string_view DeviceName = "AudioVirtualOutput0";
    static constexpr std::string_view PhysicalDeviceName = "AudioTvOutput";
    static constexpr std::string_view InputDeviceName = "AudioVirtualInput0";
    static constexpr std::string_view PhysicalInputDeviceName = "AudioBuiltInMicrophone";

    static void CopyName(u8* out, std::string_view name) {
        std::memcpy(out, name.data(), std::min(name.size(), NameSize - 1));
    }

    /// List the virtual microphone for input functionality, or the virtual playback device.
    void ListVirtualOutputDevices(HLERequestContext& ctx) {
        IPC::RequestParser rp{ctx};
        const auto functionality = rp.Pop<u32>();
        std::array<u8, NameSize> names{};
        CopyName(names.data(), functionality == 2 ? InputDeviceName : DeviceName);
        const u32 count = ctx.GetWriteBufferSize() >= NameSize ? 1 : 0;
        if (count) {
            ctx.WriteBuffer(names);
        }
        LOG_INFO(Service_Audio, "list devices: functionality {}, count {}", functionality, count);
        IPC::ResponseBuilder rb{ctx, 3};
        rb.Push(ResultSuccess);
        rb.Push(count);
    }

    /// Return the default virtual device name for the requested stream direction.
    void GetDefaultVirtualOutputDevice(HLERequestContext& ctx) {
        IPC::RequestParser rp{ctx};
        const auto functionality = rp.Pop<u32>();
        std::array<u8, NameSize> name{};
        CopyName(name.data(), functionality == 2 ? InputDeviceName : DeviceName);
        ctx.WriteBuffer(name);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    /// The one virtual device takes 48 kHz PCM16 or float: stereo or 5.1 out, mono or stereo in.
    void IsStreamFormatSupported(HLERequestContext& ctx) {
        IPC::RequestParser rp{ctx};
        const auto type = rp.Pop<u32>();
        const auto channels = rp.Pop<u32>();
        const auto rate = rp.Pop<u32>();
        const auto functionality = rp.Pop<u32>();
        const bool pcm = type == 2 || type == 5;
        const bool supported =
            pcm && rate == 48000 &&
            (functionality == 2 ? (channels == 1 || channels == 2)
                                : functionality == 1 && (channels == 2 || channels == 6));
        const auto result = supported ? ResultSuccess : ResultNotSupported;
        LOG_INFO(Service_Audio,
                 "format support: sample type {}, {} channels, {} Hz, functionality {}, result {:#x}",
                 type, channels, rate, functionality, result.raw);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(result);
    }

    /**
     * Return the direction's properties: name (0x000), type (0x100, 3), u32 (0x104, 2),
     * channels (0x108), rate (0x10c), physical name (0x110), physical ID (0x210),
     * latency in ns (0x218), device ID (0x220). CreateStream requires a nonzero device ID
     * (Switch Sports failed with 2153-1604 on a zero there).
     */
    void GetVirtualOutputDeviceProperties(HLERequestContext& ctx) {
        IPC::RequestParser rp{ctx};
        const auto functionality = rp.Pop<u32>();
        const bool input = functionality == 2;
        std::array<u8, 0x228> block{};
        const auto name = ctx.ReadBuffer(0);
        std::memcpy(block.data(), name.data(), std::min(name.size(), NameSize - 1));
        if (block[0] == 0) {
            CopyName(block.data(), input ? InputDeviceName : DeviceName);
        }
        const auto put32 = [&](std::size_t offset, u32 value) {
            std::memcpy(block.data() + offset, &value, sizeof(value));
        };
        put32(0x100, 3);
        put32(0x104, 2);
        // Match the output channel count audren reports. Orbitals rejects a stereo device after
        // GetActiveChannelCount said six and retries forever.
        const bool surround =
            !input && system.AudioCore().GetOutputSink().GetSystemChannels() == 6;
        put32(0x108, surround ? 6 : 2);
        put32(0x10c, 48000); // Hz
        CopyName(block.data() + 0x110, input ? PhysicalInputDeviceName : PhysicalDeviceName);
        const u64 latency_ns = 10'000'000;
        std::memcpy(block.data() + 0x218, &latency_ns, sizeof(latency_ns));
        put32(0x220, input ? 2 : 1);
        ctx.WriteBuffer(block);
        LOG_INFO(Service_Audio, "properties: functionality {}, device {}", functionality,
                 Common::StringFromBuffer(name));
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    void AcquireStateChangeEvent(HLERequestContext& ctx) {
        IPC::ResponseBuilder rb{ctx, 2, 1};
        rb.Push(ResultSuccess);
        rb.PushCopyObjects(ctx, state_event->GetReadableEvent());
    }

    // Streams are not backed by a host mixer yet, so attaching and detaching just succeed.
    void AttachStream(HLERequestContext& ctx) {
        IPC::RequestParser rp{ctx};
        const auto stream_id = rp.Pop<u32>();
        const auto functionality = rp.Pop<u32>();
        LOG_INFO(Service_Audio, "attach stream {} (functionality {})", stream_id, functionality);
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    void DetachStream(HLERequestContext& ctx) {
        IPC::RequestParser rp{ctx};
        LOG_INFO(Service_Audio, "detach stream {}", rp.Pop<u32>());
        IPC::ResponseBuilder rb{ctx, 2};
        rb.Push(ResultSuccess);
    }

    KernelHelpers::ServiceContext service_context;
    Kernel::KEvent* state_event;
};

// Switch 2 "auddmg:u": command 0 (16 bytes and the pid) returns the virtual device manager.
class INx2AudioDeviceManagerService final : public ServiceFramework<INx2AudioDeviceManagerService> {
public:
    explicit INx2AudioDeviceManagerService(Core::System& system_)
        : ServiceFramework{system_, "nx2:auddmg:u"} {
        // clang-format off
        static const FunctionInfo functions[] = {
            {0, &INx2AudioDeviceManagerService::OpenVirtualDeviceManager, "OpenVirtualDeviceManager (guessed)"},
        };
        // clang-format on
        RegisterHandlers(functions);
    }

private:
    void OpenVirtualDeviceManager(HLERequestContext& ctx) {
        LOG_DEBUG(Service_Audio, "called");
        IPC::ResponseBuilder rb{ctx, 2, 0, 1};
        rb.Push(ResultSuccess);
        rb.PushIpcInterface<INx2AudioVirtualDeviceManager>(ctx, system);
    }
};

} // namespace Service::Audio
