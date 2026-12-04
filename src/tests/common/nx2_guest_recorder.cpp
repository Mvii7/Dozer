// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "common/nx2_guest_recorder.h"

using Common::Nx2GuestRecorder::Entry;
using Common::Nx2GuestRecorder::Format;
using Common::Nx2GuestRecorder::Rings;

namespace {

Entry Svc(s64 start_ns, u32 svc, u64 arg0) {
    return Entry{.start_ns = start_ns, .kind = Entry::Kind::Svc, .code = svc, .args = {arg0}};
}

} // namespace

TEST_CASE("Nx2GuestRecorder: keeps each thread's last entries, oldest first", "[common]") {
    auto rings = std::make_unique<Rings>();
    for (u64 i = 0; i < Rings::Size + 3; ++i) {
        rings->Begin(7, Svc(static_cast<s64>(i), 0x18, i));
    }
    rings->Begin(8, Svc(0, 0x0B, 99));

    const auto entries = rings->Snapshot(7);
    REQUIRE(entries.size() == Rings::Size);
    REQUIRE(entries.front().args[0] == 3);
    REQUIRE(entries.back().args[0] == Rings::Size + 2);
    REQUIRE(rings->Snapshot(8).size() == 1);
    REQUIRE(rings->Snapshot(9).empty());
}

TEST_CASE("Nx2GuestRecorder: ends an entry by its ticket while it is kept", "[common]") {
    auto rings = std::make_unique<Rings>();
    const u64 ticket = rings->Begin(5, Svc(100, 0x18, 1));
    rings->Begin(5, Svc(200, 0x21, 2)); // a request answered while the SVC waits
    const std::array<u64, 2> out{0xea01, 0};
    rings->End(5, ticket, 500, out);

    auto entries = rings->Snapshot(5);
    REQUIRE(entries[0].end_ns == 500);
    REQUIRE(entries[0].out[0] == 0xea01);
    REQUIRE(entries[1].end_ns == 0);

    // Once overwritten, a late End changes nothing.
    for (u64 i = 0; i < Rings::Size; ++i) {
        rings->Begin(5, Svc(1000, 0x0B, i));
    }
    rings->End(5, ticket, 900, out);
    for (const auto& entry : rings->Snapshot(5)) {
        REQUIRE(entry.end_ns == 0);
    }
}

TEST_CASE("Nx2GuestRecorder: a thread sharing a ring takes it over", "[common]") {
    auto rings = std::make_unique<Rings>();
    const u64 old_ticket = rings->Begin(3, Svc(0, 0x18, 1));
    rings->Begin(3 + Rings::Count, Svc(10, 0x0B, 2));
    REQUIRE(rings->Snapshot(3).empty());
    REQUIRE(rings->Snapshot(3 + Rings::Count).size() == 1);

    // The old owner's End no longer applies.
    const std::array<u64, 2> out{0, 0};
    rings->End(3, old_ticket, 50, out);
    REQUIRE(rings->Snapshot(3 + Rings::Count)[0].end_ns == 0);
}

TEST_CASE("Nx2GuestRecorder: formats SVCs and requests", "[common]") {
    Entry wait = Svc(1'000'000, 0x18, 0x1234);
    wait.end_ns = 3'000'000;
    wait.out = {0xea01, 0};
    Entry brk = Svc(4'000'000, 0x26, 0);

    Entry request{.start_ns = 2'000'000, .end_ns = 2'500'000, .kind = Entry::Kind::Ipc,
                  .code = 213};
    request.args[0] = 0x00000000'000000e5ULL; // words 0, 1
    request.args[1] = 0xfffffff9'00000000ULL; // words 2, 3
    request.out = {0x1c286f, 16};
    const std::string_view name = "nx2:vdecsvc";
    std::copy(name.begin(), name.end(), request.service.begin());

    const auto lines = Format({wait, request, brk}, 5'000'000);
    REQUIRE(lines[0] == "[   -4.000 ms] svc 0x18 WaitSynchronization [0]=0x1234 [1]=0x0 [2]=0x0 "
                        "[3]=0x0 -> 0xea01 [1]=0x0 (2.000 ms)");
    REQUIRE(lines[1] == "[   -3.000 ms] request nx2:vdecsvc 213 (tipc) words 000000e5 00000000 "
                        "00000000 fffffff9 00000000 00000000 00000000 00000000 -> 0x1c286f "
                        "(0.500 ms)");
    REQUIRE(lines[2] == "[   -1.000 ms] svc 0x26 Break [0]=0x0 [1]=0x0 [2]=0x0 [3]=0x0 (still in it)");
}
