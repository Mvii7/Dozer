// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"

namespace Vulkan {

/// The last draws and dispatches the rasterizer recorded, printed when a GPU tick stalls: the
/// work of the stuck submission is among them. EDEN_NX2_WORK_RING=1 records them (off by
/// default: a write on every draw and dispatch, and about 24 MiB).
class GpuWorkRing {
public:
    static constexpr size_t Size = 1 << 18;
    /// An indexed indirect draw's arguments: index count, instance count, first index, base
    /// vertex and base instance.
    using Record = std::array<u32, 5>;
    static constexpr size_t RecordsBytes = Size * sizeof(Record);
    static constexpr const char* Legend =
        "D draw / I indirect draw vs ps w h fmt, C dispatch key 0 grid";

    static bool Enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("EDEN_NX2_WORK_RING");
            return value != nullptr && value[0] == '1';
        }();
        return enabled;
    }

    static GpuWorkRing& Get() {
        static GpuWorkRing ring;
        return ring;
    }

    /// What a stall or device loss report shows of the recorded work.
    static std::string DumpTickIfEnabled(u64 tick) {
        return Enabled() ? Get().DumpTick(tick) : std::string{" (EDEN_NX2_WORK_RING=1 records it)"};
    }

    static std::string DumpRecentIfEnabled() {
        return Enabled() ? Get().DumpRecent() : std::string{" (EDEN_NX2_WORK_RING=1 records it)"};
    }

    void Reset() noexcept {
        next.store(0, std::memory_order_relaxed);
    }

    /// Host memory of RecordsBytes the GPU copies indirect arguments to (null: none).
    void SetRecords(u8* memory) noexcept {
        records.store(memory, std::memory_order_release);
    }

    /// `count` and `instances` are a direct draw's, `address` an indirect draw's arguments.
    void Push(char kind, u64 tick, u64 a, u64 b, u32 c, u32 d, u32 e, u32 count = 0,
              u32 instances = 0) noexcept {
        entries[next.fetch_add(1, std::memory_order_relaxed) % Size] = {
            kind, tick, a, b, c, d, e, count, instances, 0};
    }

    /// Notes one record of an indirect draw. Returns where in the records memory the GPU is to
    /// copy it.
    size_t PushIndirect(u64 tick, u64 a, u64 b, u32 c, u32 d, u32 e, u64 address) noexcept {
        const size_t slot = next.fetch_add(1, std::memory_order_relaxed) % Size;
        const size_t offset = slot * sizeof(Record);
        if (u8* const memory = records.load(std::memory_order_acquire)) {
            std::memcpy(memory + offset, &NotRead, sizeof(Record));
        }
        entries[slot] = {'I', tick, a, b, c, d, e, 0, 0, address};
        return offset;
    }

    /// The distinct work recorded on `tick` (a stuck submission), with repeat counts (racy: a
    /// diagnostic).
    std::string DumpTick(u64 tick) const {
        std::vector<Run> runs;
        const u64 end = next.load(std::memory_order_relaxed);
        const u64 first = end > Size ? end - Size : 0;
        for (u64 i = first; i < end; ++i) {
            if (entries[i % Size].tick == tick) {
                Append(runs, i % Size);
            }
        }
        if (runs.empty()) {
            return " (none left in the ring)";
        }
        // The two likeliest to hang come first, whatever the lines below leave out.
        std::string text;
        const auto largest = std::ranges::max_element(runs, {}, &Run::Work);
        if (largest->Work() != 0) {
            text += "\n  largest:" + largest->Text();
        }
        const auto last_read = std::find_if(runs.rbegin(), runs.rend(),
                                            [](const Run& run) { return run.read != 0; });
        if (last_read != runs.rend()) {
            text += fmt::format("\n  last indirect draw reached (line {} of {}):{}",
                                runs.rend() - last_read, runs.size(), last_read->Text());
        }
        for (size_t i = 0; i < (std::min)(runs.size(), size_t{200}); ++i) {
            text += "\n " + runs[i].Text();
        }
        return text;
    }

    /// The most recent distinct work recorded across ticks, with repeat counts (racy: a
    /// diagnostic for VK_ERROR_DEVICE_LOST).
    std::string DumpRecent(size_t max_lines = 80) const {
        std::vector<Run> runs;
        const u64 end = next.load(std::memory_order_relaxed);
        const u64 first = end > Size ? end - Size : 0;
        for (u64 i = end; i-- > first;) {
            Append(runs, i % Size);
            if (runs.size() > max_lines) {
                runs.pop_back();
                break;
            }
        }
        if (runs.empty()) {
            return " (ring empty)";
        }
        std::string text;
        for (auto run = runs.rbegin(); run != runs.rend(); ++run) {
            text += fmt::format("\n  t={}{}", run->entry.tick, run->Text());
        }
        return text;
    }

private:
    /// What a record holds until the GPU has copied it.
    static constexpr Record NotRead{~0U, ~0U, ~0U, ~0U, ~0U};

    struct Entry {
        char kind{};
        u64 tick{};
        u64 a{};
        u64 b{};
        u32 c{};
        u32 d{};
        u32 e{};
        u32 count{};
        u32 instances{};
        u64 address{};
    };

    /// Consecutive entries of the same work, with the largest of its draws.
    struct Run {
        Entry entry;
        u32 repeats{};
        u32 read{}; ///< Indirect records the GPU copied
        Record record{};
        u64 address{};

        u64 Work() const {
            return u64{record[0]} * record[1];
        }

        std::string Text() const {
            std::string text = fmt::format(" {} {:#x} {:#x} {} {} {} x{}", entry.kind, entry.a,
                                           entry.b, entry.c, entry.d, entry.e, repeats);
            if (entry.kind == 'I') {
                text += fmt::format(" ({} read)", read);
            }
            if (entry.kind == 'D' || read != 0) {
                text += fmt::format(" max {} x {} instances", record[0], record[1]);
            }
            if (read != 0) {
                text += fmt::format(" first {} vertex {} instance {} at {:#x}", record[2],
                                    static_cast<s32>(record[3]), record[4], address);
            }
            return text;
        }
    };

    void Append(std::vector<Run>& runs, size_t slot) const {
        const Entry& e = entries[slot];
        const bool same = !runs.empty() && [&] {
            const Entry& last = runs.back().entry;
            return last.tick == e.tick && last.kind == e.kind && last.a == e.a && last.b == e.b &&
                   last.c == e.c && last.d == e.d && last.e == e.e;
        }();
        if (!same) {
            runs.push_back(Run{.entry = e});
        }
        Run& run = runs.back();
        ++run.repeats;
        Record record{e.count, e.instances};
        if (e.kind == 'I') {
            const u8* const memory = records.load(std::memory_order_acquire);
            if (memory == nullptr) {
                return;
            }
            std::memcpy(&record, memory + slot * sizeof(Record), sizeof(record));
            if (record == NotRead) {
                return;
            }
            ++run.read;
        }
        if (run.repeats == 1 || run.read == 1 || u64{record[0]} * record[1] > run.Work()) {
            run.record = record;
            run.address = e.address;
        }
    }

    std::array<Entry, Size> entries{};
    std::atomic<u64> next{};
    std::atomic<u8*> records{};
};

} // namespace Vulkan
