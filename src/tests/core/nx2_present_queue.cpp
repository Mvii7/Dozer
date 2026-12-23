// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <memory>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "core/core_timing.h"
#include "core/hle/service/nx2_present_queue.h"
#include "video_core/host1x/syncpoint_manager.h"

namespace {

using namespace std::chrono_literals;

constexpr u32 ReleaseId = 40;
constexpr u32 FrameId = 41;

struct Fixture {
    Fixture() {
        timing.SetMulticore(true);
        timing.Initialize([] {});
        timing.SyncPause(false);
        queue = std::make_shared<Service::Nx2PresentReleaseQueue>(timing, syncpoints, ReleaseId);
    }

    bool Reaches(u32 value) {
        for (int i = 0; i < 2000 && !syncpoints.IsReadyGuest(ReleaseId, value); ++i) {
            std::this_thread::sleep_for(1ms);
        }
        return syncpoints.IsReadyGuest(ReleaseId, value);
    }

    Core::Timing::CoreTiming timing;
    Tegra::Host1x::SyncpointManager syncpoints;
    std::shared_ptr<Service::Nx2PresentReleaseQueue> queue;
};

} // Anonymous namespace

TEST_CASE("Nx2PresentReleaseQueue: releases in present order, composited and due", "[core]") {
    Fixture f;
    const auto now = f.timing.GetGlobalTimeNs();
    const auto first = f.queue->Queue(now);
    const auto second = f.queue->Queue(now + 50ms);
    REQUIRE((first && second));
    f.queue->OnComposited(*second)();
    std::this_thread::sleep_for(5ms);
    CHECK_FALSE(f.syncpoints.IsReadyGuest(ReleaseId, *first)); // not composited yet
    f.queue->OnComposited(*first)();
    REQUIRE(f.Reaches(*first));
    REQUIRE(f.Reaches(*second));
    CHECK(f.timing.GetGlobalTimeNs() >= now + 50ms);
}

TEST_CASE("Nx2PresentReleaseQueue: a composite inside another increment does not deadlock", "[core]") {
    Fixture f;
    const auto value = f.queue->Queue(f.timing.GetGlobalTimeNs());
    REQUIRE(value);
    f.syncpoints.RegisterGuestAction(FrameId, 1, f.queue->OnComposited(*value));
    f.syncpoints.IncrementGuest(FrameId);
    CHECK(f.Reaches(*value));
}

TEST_CASE("Nx2PresentReleaseQueue: stopping reaches the outstanding values", "[core]") {
    Fixture f;
    const auto value = f.queue->Queue(f.timing.GetGlobalTimeNs() + 1h);
    REQUIRE(value);
    const auto composited = f.queue->OnComposited(*value);
    f.queue->Stop();
    CHECK(f.syncpoints.GetGuestSyncpointValue(ReleaseId) == *value);
    composited();
    CHECK_FALSE(f.queue->Queue(f.timing.GetGlobalTimeNs()));
    f.queue.reset();
    composited();
}
