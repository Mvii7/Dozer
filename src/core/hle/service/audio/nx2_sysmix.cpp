// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "audio_core/sink/sink.h"
#include "audio_core/sink/sink_stream.h"
#include "common/logging.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/service/audio/errors.h"
#include "core/hle/service/audio/nx2_sysmix.h"
#include "core/hle/service/kernel_helpers.h"
#include "core/memory.h"

namespace Service::Audio {
namespace {
constexpr u64 ReadOffset = 0x44;
constexpr u64 WriteOffset = 0x1004;
constexpr u64 PayloadOffset = 0x1040;
constexpr u32 BlockFrames = 240;
constexpr u32 MaxChannels = 6;

u64 AlignUp(u64 value, u64 alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

/// Guest S16 or F32 samples to the sink's S16, with the stream gain applied.
std::vector<s16> ConvertPcm(std::span<const u8> raw, bool is_float, f32 gain) {
    const size_t bytes = is_float ? sizeof(f32) : sizeof(s16);
    std::vector<s16> samples(raw.size() / bytes);
    for (size_t i = 0; i < samples.size(); ++i) {
        f32 value;
        if (is_float) {
            std::memcpy(&value, raw.data() + i * bytes, bytes);
        } else {
            s16 sample;
            std::memcpy(&sample, raw.data() + i * bytes, bytes);
            value = static_cast<f32>(sample) / 32768.0f;
        }
        value = std::isfinite(value) ? std::clamp(value * gain, -1.0f, 1.0f) : 0.0f;
        samples[i] = static_cast<s16>(std::clamp(static_cast<s32>(value * 32768.0f), -32768, 32767));
    }
    return samples;
}
} // namespace

struct SysmixOutput::Impl {
    Impl(Core::System& system_, Kernel::KProcess& process_, u32 id_, u64 buffer_, u64 size_,
         u32 creation_flags_, bool input_)
        : system{system_}, process{system.Kernel(), &process_}, context{system, "sysmix"},
          id{id_}, buffer{buffer_}, size{size_}, creation_flags{creation_flags_},
          input_stream{input_} {
        state_event = context.CreateEvent("sysmix state");
        data_event = context.CreateEvent("sysmix data");
    }

    ~Impl() {
        Close();
        context.CloseEvent(data_event);
        context.CloseEvent(state_event);
    }

    void CloseHost() {
        if (host && sink) {
            sink->CloseStream(host);
        }
        host = nullptr;
    }

    void Close() {
        std::scoped_lock lock{mutex};
        CloseHost();
        open = false;
        engaged = false;
        data_mode = 0;
        if (state_event) {
            state_event->Signal(system.Kernel());
        }
    }

    /// Stop admission and notify the guest after invalid memory or a fatal host-stream failure.
    Result Fault(Result result = ResultInvalidAddressInfo) {
        faulted = true;
        engaged = false;
        ++counters.faults;
        state_event->Signal(system.Kernel());
        LOG_ERROR(Service_Audio, "sysmix stream {} fault {:#x}: copied={} accepted={} blocks={}",
                  id, result.raw, counters.copied_frames, counters.accepted_frames,
                  counters.admitted_blocks);
        return result;
    }

    /// Read valid ring cursors and verify that the guest has not changed our owned cursor.
    bool ReadOccupancy(u32& read, u32& write, u32& filled) {
        auto& memory = process->GetMemory();
        if (!memory.Read32Acquire(buffer + ReadOffset, read) ||
            !memory.Read32Acquire(buffer + WriteOffset, write) ||
            (input_stream ? write : read) != consumer || read >= slots || write >= slots) {
            return false;
        }
        filled = static_cast<u32>((u64{write} + slots - read) % slots);
        return true;
    }

    /// Signal when captured input or free output space reaches the notification threshold.
    void Notify(u32 filled) {
        const auto available = input_stream ? filled : slots - 1 - filled;
        if (data_mode == 2 && available >= static_cast<u32>(threshold)) {
            data_event->Signal(system.Kernel());
        }
    }

    Core::System& system;
    Kernel::KScopedAutoObject<Kernel::KProcess> process;
    KernelHelpers::ServiceContext context;
    Kernel::KEvent* state_event{};
    Kernel::KEvent* data_event{};
    mutable std::mutex mutex;
    u32 id;
    u64 buffer;
    u64 size;
    u32 creation_flags;
    bool input_stream;
    u32 channels{2};
    AudioCore::SampleFormat format{};
    u32 frame_bytes{};
    u32 slots{};
    u32 consumer{};
    u32 data_mode{};
    s32 threshold{};
    f32 gain{1.0f};
    bool open{};
    bool engaged{};
    bool faulted{};
    SysmixOutputCounters counters{};
    AudioCore::Sink::Sink* sink{};
    AudioCore::Sink::SinkStream* host{};
    u64 host_tag{};
};

SysmixOutput::SysmixOutput(Core::System& system, Kernel::KProcess& process,
                           AudioCore::Sink::Sink& sink, u32 id, u64 buffer, u64 size,
                           u32 creation_flags, bool input)
    : impl{std::make_unique<Impl>(system, process, id, buffer, size, creation_flags, input)} {
    impl->sink = &sink;
}

SysmixOutput::~SysmixOutput() = default;

/// Validate direction-specific creation flags and an aligned, mapped guest ring allocation.
Result SysmixOutput::ValidateRegion(Kernel::KProcess& process, u64 buffer, u64 size,
                                    u32 creation_flags, bool input) {
    R_UNLESS(creation_flags == (input ? 2U : 0x24U), ResultNotSupported);
    R_UNLESS(buffer != 0 && (buffer & 0xfff) == 0 && (size & 0xfff) == 0 && size >= 0x2000 &&
                 size <= std::numeric_limits<u64>::max() - buffer &&
                 process.GetMemory().IsValidVirtualAddressRange(buffer, size),
             ResultInvalidAddressInfo);
    R_SUCCEED();
}

/// Accept 48 kHz S16 or F32 output in stereo or 5.1. Pump plays output on a host sink stream.
bool SysmixOutput::IsFormatSupported(u32 sample_type, u32 channels, u32 rate) {
    return (sample_type == static_cast<u32>(AudioCore::SampleFormat::PcmInt16) ||
            sample_type == static_cast<u32>(AudioCore::SampleFormat::PcmFloat)) &&
           (channels == 2 || channels == MaxChannels) && rate == 48000;
}

/// Accept 48 kHz S16 or F32 microphone capture with one or two guest channels.
bool SysmixOutput::IsInputFormatSupported(u32 sample_type, u32 channels, u32 rate) {
    return (channels == 1 || channels == 2) && IsFormatSupported(sample_type, 2, rate);
}

bool SysmixOutput::IsInput() const {
    return impl->input_stream;
}

/// Validate the ring layout and open the host stream, leaving it disengaged until requested.
Result SysmixOutput::Open(u32 sample_type, u32 channels, u32 rate, u32 frames, u32 prefill,
                          u32 flags) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    R_UNLESS(!p.open, ResultOperationFailed);
    R_UNLESS((p.input_stream ? IsInputFormatSupported(sample_type, channels, rate)
                             : IsFormatSupported(sample_type, channels, rate)) &&
                 prefill == 0 && flags == 0,
             ResultNotSupported);
    R_UNLESS(frames > 0 && frames < static_cast<u32>(std::numeric_limits<s32>::max()),
             ResultInvalidArgument);
    R_TRY(ValidateRegion(*p.process, p.buffer, p.size, p.creation_flags, p.input_stream));
    const u64 slots = u64{frames} + 1;
    const auto format = static_cast<AudioCore::SampleFormat>(sample_type);
    const u32 frame_bytes =
        channels * (format == AudioCore::SampleFormat::PcmInt16 ? sizeof(s16) : sizeof(f32));
    const u64 timestamp_bytes = p.input_stream ? 0 : std::min<u64>(16, slots) * 8;
    const u64 minimum = AlignUp(0x1000 + AlignUp(0x40 + timestamp_bytes, 64) +
                                    AlignUp(slots * frame_bytes, 64),
                                0x1000);
    R_UNLESS(p.size >= minimum && PayloadOffset + slots * frame_bytes <= p.size,
             ResultInsufficientBuffer);
    R_UNLESS(p.state_event && p.data_event, ResultOutOfSessions);
    u32 read{}, write{};
    auto& memory = p.process->GetMemory();
    R_UNLESS(memory.Read32Acquire(p.buffer + ReadOffset, read) &&
                 memory.Read32Acquire(p.buffer + WriteOffset, write) && read < slots &&
                 write < slots,
             ResultInvalidAddressInfo);
    p.slots = static_cast<u32>(slots);
    p.format = format;
    p.frame_bytes = frame_bytes;
    p.consumer = p.input_stream ? write : read;
    p.channels = channels;
    p.faulted = false;
    p.open = true;
    p.engaged = false;
    p.gain = 1.0f;
    p.counters = {};
    if (!p.input_stream) {
        p.CloseHost();
        p.host = p.sink->AcquireSinkStream(p.system, channels, fmt::format("nx2-sysmix-{}", p.id),
                                           AudioCore::Sink::StreamType::Out);
        if (p.host) {
            p.host->Start();
        }
    }
    p.state_event->Signal(p.system.Kernel());
    p.Notify(static_cast<u32>((write + slots - read) % slots));
    LOG_INFO(Service_Audio,
             "sysmix stream {} ready: input={} sample type {} channels={} 48000 slots={} "
             "payload={:#x}",
             p.id, p.input_stream, sample_type, channels, p.slots, PayloadOffset);
    R_SUCCEED();
}

void SysmixOutput::Close() {
    impl->Close();
}

Result SysmixOutput::SetEngaged(bool engaged) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    R_UNLESS(p.open && !p.faulted, ResultOperationFailed);
    if (p.engaged == engaged) {
        R_SUCCEED();
    }
    p.engaged = engaged;
    p.state_event->Signal(p.system.Kernel());
    R_SUCCEED();
}

Result SysmixOutput::SetDataNotification(u32 mode, s32 threshold) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    R_UNLESS(mode == 0 || mode == 2, ResultNotSupported);
    R_UNLESS(p.open && !p.faulted && threshold >= 0 && static_cast<u32>(threshold) < p.slots,
             ResultInvalidArgument);
    u32 read{}, write{}, filled{};
    R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
    p.data_mode = mode;
    p.threshold = threshold;
    p.Notify(filled);
    R_SUCCEED();
}

/**
 * Discard up to frames of buffered data (zero: all of it) by moving the read cursor.
 * Input: captured frames the game has not read; zero also drains pending host capture.
 * Output: frames the game queued that the host has not played yet. Xenoblade Chronicles DE
 * (Switch 2 Edition) purges its output stream when it opens the controller applet after a
 * docked/handheld switch, and aborts (2153-0002) if this fails.
 * Cursor contention is retried, then returns OperationFailed with purged zero while the stream
 * stays engaged. Invalid memory or cursor ownership still faults the stream.
 */
Result SysmixOutput::Purge(u32 frames, u32& purged) {
    auto& p = *impl;
    std::scoped_lock lock{p.mutex};
    purged = 0;
    R_UNLESS(p.open && !p.faulted, ResultOperationFailed);
    auto& memory = p.process->GetMemory();
    u32 read{}, write{}, filled{};
    // Input: the guest owns the read cursor and may advance it while this call is in flight.
    // Output: Pump moves it, under the same mutex.
    for (u32 attempt = 0; attempt < 8; ++attempt) {
        R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
        const auto count = frames == 0 ? filled : std::min(frames, filled);
        const u32 next = (read + count) % p.slots;
        if (!memory.WriteExclusive32(p.buffer + ReadOffset, next, read)) {
            continue;
        }
        if (!p.input_stream) {
            // The read cursor is the one this side owns for output (as in Pump).
            p.consumer = next;
        }
        R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
        purged = count;
        p.Notify(filled);
        R_SUCCEED();
    }
    R_UNLESS(p.ReadOccupancy(read, write, filled), p.Fault());
    R_RETURN(ResultOperationFailed);
}

Result SysmixOutput::SetGain(f32 gain, s64 ramp_ns) {
    R_UNLESS(ramp_ns == 0, ResultNotSupported);
    R_UNLESS(std::isfinite(gain) && gain >= 0.0f && gain <= 128.0f, ResultInvalidArgument);
    std::scoped_lock lock{impl->mutex};
    impl->gain = gain;
    R_SUCCEED();
}

f32 SysmixOutput::GetGain() const {
    std::scoped_lock lock{impl->mutex};
    return impl->gain;
}

u32 SysmixOutput::GetState() const {
    std::scoped_lock lock{impl->mutex};
    return impl->open && !impl->faulted ? (impl->engaged ? 2 : 1) : 0;
}

/// Transfer bounded PCM between host audio and the guest ring, preserving cursor ownership.
void SysmixOutput::Pump() {
    auto& p = *impl;
    std::unique_lock lock{p.mutex, std::try_to_lock};
    if (!lock || !p.open || p.faulted || p.system.IsShuttingDown()) {
        return;
    }
    ++p.counters.ticks;
    u32 read{}, write{}, filled{};
    if (!p.ReadOccupancy(read, write, filled)) {
        p.Fault();
        return;
    }
    if (!p.engaged) {
        p.Notify(filled);
        return;
    }
    auto& memory = p.process->GetMemory();
    if (p.input_stream) {
        // No host microphone: capture silence, one block per tick.
        const u32 available = std::min(p.slots - 1 - filled, BlockFrames);
        if (!available) {
            p.Notify(filled);
            return;
        }
        const std::array<u8, BlockFrames * MaxChannels * sizeof(f32)> silence{};
        const u32 first = std::min(available, p.slots - write);
        const u32 second = available - first;
        if (!memory.WriteBlock(p.buffer + PayloadOffset + u64{write} * p.frame_bytes,
                               silence.data(), first * p.frame_bytes) ||
            (second && !memory.WriteBlock(p.buffer + PayloadOffset, silence.data(),
                                          second * p.frame_bytes)) ||
            !memory.WriteExclusive32(p.buffer + WriteOffset, (write + available) % p.slots, write)) {
            p.Fault();
            return;
        }
        p.consumer = (write + available) % p.slots;
        p.counters.copied_frames += available;
        p.counters.accepted_frames += available;
        ++p.counters.admitted_blocks;
        if (!p.ReadOccupancy(read, write, filled)) {
            p.Fault();
            return;
        }
        p.Notify(filled);
        return;
    }
    // Play one block of queued output per tick, which is real time at 48 kHz (240 frames every
    // 5 ms), so the guest sees its ring drain at the speed hardware would.
    const u32 taken = std::min(filled, BlockFrames);
    if (taken) {
        if (p.host) {
            std::vector<u8> raw(size_t{taken} * p.frame_bytes);
            const u32 first = std::min(taken, p.slots - read);
            if (!memory.ReadBlock(p.buffer + PayloadOffset + u64{read} * p.frame_bytes, raw.data(),
                                  first * p.frame_bytes) ||
                (taken > first &&
                 !memory.ReadBlock(p.buffer + PayloadOffset, raw.data() + first * p.frame_bytes,
                                   (taken - first) * p.frame_bytes))) {
                p.Fault();
                return;
            }
            auto samples = ConvertPcm(raw, p.format == AudioCore::SampleFormat::PcmFloat, p.gain);
            AudioCore::Sink::SinkBuffer block{taken, 0, p.host_tag++, false};
            p.host->AppendBuffer(block, samples);
        }
        const u32 next = (read + taken) % p.slots;
        u32 checked{};
        if (!memory.Read32Acquire(p.buffer + ReadOffset, checked) || checked != read ||
            !memory.WriteExclusive32(p.buffer + ReadOffset, next, read)) {
            p.Fault();
            return;
        }
        p.consumer = next;
        p.counters.copied_frames += taken;
        p.counters.accepted_frames += taken;
        ++p.counters.admitted_blocks;
        if (!p.ReadOccupancy(read, write, filled)) {
            p.Fault();
            return;
        }
    }
    p.Notify(filled);
}

Kernel::KReadableEvent* SysmixOutput::GetStateEvent() {
    return impl->state_event ? &impl->state_event->GetReadableEvent() : nullptr;
}

Kernel::KReadableEvent* SysmixOutput::GetDataEvent() {
    return impl->data_event ? &impl->data_event->GetReadableEvent() : nullptr;
}

SysmixOutputCounters SysmixOutput::GetCounters() const {
    std::scoped_lock lock{impl->mutex};
    return impl->counters;
}

bool SysmixOutput::IsOwnedBy(const Kernel::KProcess* process) const {
    return impl->process.GetPointerUnsafe() == process;
}

} // namespace Service::Audio
