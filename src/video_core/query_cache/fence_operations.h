// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"

namespace VideoCommon {

enum class FenceOperation : u8 {
    Other,
    ResetSamples,
    AmendSamples,
    Report,
    Replicate,
    Cleanup,
};

// Protected by the same lock as the callbacks. Only host counter bookkeeping
// can ride a stub fence. A report or replica in the same batch needs ordering.
class FenceOperations {
public:
    void Add(FenceOperation op) {
        switch (op) {
        case FenceOperation::ResetSamples:
            reset = true;
            break;
        case FenceOperation::AmendSamples:
            amend = true;
            break;
        case FenceOperation::Report:
            report = true;
            break;
        case FenceOperation::Replicate:
            replica = true;
            break;
        case FenceOperation::Cleanup:
            cleanup = true;
            break;
        default:
            other = true;
            break;
        }
    }

    [[nodiscard]] bool StateOnly() const {
        return (reset || amend) && !report && !replica && !other && !cleanup;
    }

    // CommitAsyncFlushes appends unregister work after the fence decision.
    // It only releases results already processed by earlier callbacks.
    [[nodiscard]] bool CanReleaseState() const {
        return (reset || amend) && !report && !replica && !other;
    }

    bool reset{};
    bool amend{};
    bool report{};
    bool replica{};
    bool cleanup{};
    bool other{};
};

} // namespace VideoCommon
