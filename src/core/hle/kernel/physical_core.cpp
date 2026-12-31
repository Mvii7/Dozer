// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <cstdlib>
#include <thread>
#include "common/nx2_sync_diag.h"
#include "core/arm/debug.h"
#include "core/hle/kernel/nx2_guest_profile.h"
#include "core/memory.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#if defined(_M_X64) || defined(__x86_64__)
#include "core/arm/dynarmic/arm_dynarmic_64.h"
#endif
#include "core/core.h"
#include "core/debugger/debugger.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/physical_core.h"
#include "core/hle/kernel/svc.h"

namespace Kernel {

PhysicalCore::PhysicalCore(KernelCore& kernel, std::size_t core_index)
    : m_core_index{core_index}
{
    m_is_single_core = !kernel.IsMulticore();
    if (Nx2GuestProfile::On() && !m_is_single_core) {
        m_profiler = std::jthread([this](std::stop_token stop) {
            const auto interval = Nx2GuestProfile::Interval();
            while (!stop.stop_requested()) {
                std::this_thread::sleep_for(interval);
                std::scoped_lock lk{m_guard};
                if (m_arm_interface != nullptr) {
                    m_arm_interface->SignalProfileSample();
                }
            }
        });
    }
}

namespace {

void NoteProfileSample(Core::ArmInterface* interface, KThread* thread, KProcess* process) {
    Svc::ThreadContext ctx{};
    interface->GetContext(ctx);
    auto& memory = process->GetMemory();
    std::array<u64, Nx2GuestProfile::MaxFrames> frames{};
    size_t depth = 0;
    frames[depth++] = ctx.lr;
    u64 fp = ctx.fp;
    while (depth < frames.size() && fp != 0 && (fp & 0xf) == 0 &&
           memory.IsValidVirtualAddressRange(fp, 16)) {
        const u64 next = memory.Read64(fp);
        const u64 ret = memory.Read64(fp + 8);
        if (ret == 0) {
            break;
        }
        frames[depth++] = ret;
        if (next <= fp) {
            break;
        }
        fp = next;
    }
    Nx2GuestProfile::Profile::Get().Note(
        thread->GetThreadId(), ctx.pc, frames, depth,
        [thread] { return Core::GetThreadName(thread).value_or("?"); },
        [process] { return Core::FindModules(process); },
        [&memory](u64 address) -> u32 {
            return memory.IsValidVirtualAddressRange(address, 4) ? memory.Read32(address) : 0;
        },
        [interface](u64 address) { return interface->GetBlockHostCode(address); });
}

} // namespace
PhysicalCore::~PhysicalCore() = default;

void PhysicalCore::RunThread(KernelCore& kernel, Kernel::KThread* thread) {
    auto* process = thread->GetOwnerProcess();
    auto& system = kernel.System();
    auto* interface = process->GetArmInterface(m_core_index);

    interface->Initialize();

    const auto EnterContext = [&]() {
        // Lock the core context.
        std::scoped_lock lk{m_guard};

        // Check if we are already interrupted. If we are, we can just stop immediately.
        if (m_is_interrupted) {
            return false;
        }

        // Mark that we are running.
        m_arm_interface = interface;
        m_current_thread = thread;

        // Acquire the lock on the thread parameters.
        // This allows us to force synchronization with Interrupt.
        interface->LockThread(thread);

        return true;
    };

    const auto ExitContext = [&]() {
        // Save the JIT context back to the thread so the debugger can
        // read the current register state. Debug halt paths (step,
        // breakpoint, watchpoint) return from RunThread without going
        // through the scheduler's Unload/SaveContext.
        if (system.DebuggerEnabled()) {
            interface->GetContext(thread->GetContext());
        }

        // Unlock the thread.
        interface->UnlockThread(thread);

        // Lock the core context.
        std::scoped_lock lk{m_guard};

        // On exit, we no longer are running.
        m_arm_interface = nullptr;
        m_current_thread = nullptr;
    };

    while (true) {
        // If the thread is scheduled for termination, exit.
        if (thread->HasDpc() && thread->IsTerminationRequested()) {
            thread->Exit(kernel);
        }

        // Notify the debugger and go to sleep if a step was performed
        // and this thread has been scheduled again.
        if (thread->GetStepState() == StepState::StepPerformed) {
            system.GetDebugger().NotifyThreadStopped(thread);
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Otherwise, run the thread.
        Core::HaltReason hr{};
        {
            // If we were interrupted, exit immediately.
            if (!EnterContext()) {
                return;
            }

            if (thread->GetStepState() == StepState::StepPending) {
                hr = interface->StepThread(thread);

                if (True(hr & Core::HaltReason::StepThread)) {
                    thread->SetStepState(StepState::StepPerformed);
                }
            } else {
                hr = interface->RunThread(thread);
            }

            ExitContext();
        }

        // Determine why we stopped.
        // If a step completed successfully, skip other halt reason handlers
        // the step takes priority (e.g. step may also set InstructionBreakpoint
        // if the next instruction happens to be a breakpoint).
        const bool step_completed = True(hr & Core::HaltReason::StepThread)
                                    && thread->GetStepState() == StepState::StepPerformed;
        const bool supervisor_call = !step_completed && True(hr & Core::HaltReason::SupervisorCall);
        const bool prefetch_abort = !step_completed && True(hr & Core::HaltReason::PrefetchAbort);
        const bool breakpoint = !step_completed && True(hr & Core::HaltReason::InstructionBreakpoint);
        const bool data_abort = !step_completed && True(hr & Core::HaltReason::DataAbort);
        const bool interrupt = !step_completed && True(hr & Core::HaltReason::BreakLoop);
        if (True(hr & Core::HaltReason::ProfileSample)) {
            NoteProfileSample(interface, thread, process);
        }

        // Since scheduling may occur here, we cannot use any cached
        // state after returning from calls we make.

        // Notify the debugger and go to sleep if a breakpoint was hit,
        // or if the thread is unable to continue for any reason.
        if (breakpoint || prefetch_abort) {
            if (breakpoint) {
                interface->RewindBreakpointInstruction();
                // RewindBreakpointInstruction sets the JIT state to the
                // saved breakpoint context. Update the thread context to
                // match, since ExitContext already saved the post-execution
                // state.
                interface->GetContext(thread->GetContext());
            }
            if (system.DebuggerEnabled()) {
                system.GetDebugger().NotifyThreadStopped(thread);
            } else {
                interface->LogBacktrace(process);
            }
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Notify the debugger and go to sleep on data abort.
        if (data_abort) {
            if (system.DebuggerEnabled()) {
                system.GetDebugger().NotifyThreadWatchpoint(thread, *interface->HaltedWatchpoint());
            }
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Handle system calls.
        if (supervisor_call) {
            // Perform call.
            Svc::Call(system, interface->GetSvcNumber());
            return;
        }

        // Handle external interrupt sources.
        if (interrupt || m_is_single_core) {
            return;
        }
    }
}

void PhysicalCore::LoadContext(const KThread* thread) {
    auto* const process = thread->GetOwnerProcess();
    if (!process) {
        // Kernel threads do not run on emulated CPU cores.
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->SetContext(thread->GetContext());
        interface->SetTpidrroEl0(GetInteger(thread->GetTlsAddress()));
        interface->SetWatchpointArray(&process->GetWatchpoints());
    }
}

void PhysicalCore::LoadSvcArguments(const KProcess& process, std::span<const uint64_t, 8> args) {
    process.GetArmInterface(m_core_index)->SetSvcArguments(args);
}

void PhysicalCore::SaveContext(KThread* thread) const {
    auto* const process = thread->GetOwnerProcess();
    if (!process) {
        // Kernel threads do not run on emulated CPU cores.
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->GetContext(thread->GetContext());
    }
}

void PhysicalCore::SaveSvcArguments(KProcess& process, std::span<uint64_t, 8> args) const {
    process.GetArmInterface(m_core_index)->GetSvcArguments(args);
}

void PhysicalCore::CloneFpuStatus(KThread* dst) const {
    auto* process = dst->GetOwnerProcess();

    Svc::ThreadContext ctx{};
    process->GetArmInterface(m_core_index)->GetContext(ctx);

    dst->GetContext().fpcr = ctx.fpcr;
    dst->GetContext().fpsr = ctx.fpsr;
}

void PhysicalCore::LogBacktrace(KernelCore& kernel) {
    auto* process = GetCurrentProcessPointer(kernel);
    if (!process) {
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->LogBacktrace(process);
    }
}

void PhysicalCore::Idle(KernelCore& kernel) {
    const s64 diag_start = Common::Nx2SyncDiag::On() ? Common::Nx2SyncDiag::NowNs() : 0;
    SCOPE_EXIT {
        if (diag_start != 0) {
            Common::Nx2SyncDiag::NoteCoreIdle(m_core_index, Common::Nx2SyncDiag::NowNs() - diag_start);
        }
    };
#if defined(_M_X64) || defined(__x86_64__)
    // EDEN_NX2_JIT_IDLE_COMPILE: the new blocks other cores compiled, until this core has work.
    if (!m_is_single_core) {
        Core::ArmDynarmic64::CompileForOtherCores(m_core_index, m_is_interrupted);
        if (m_is_interrupted) {
            return;
        }
    }
#endif
    // Guest job systems hand work between cores many times per frame; blocking at once adds the
    // host's thread wake-up latency to every handoff. EDEN_NX2_IDLE_SPIN_US=<n>: poll for up to
    // that many microseconds before blocking (0 blocks at once). Switch 2 titles poll 100 us by
    // default outside Android and Windows.
    static const long long spin_setting = [] {
        const char* text = std::getenv("EDEN_NX2_IDLE_SPIN_US");
        return text ? std::strtoll(text, nullptr, 10) : -1LL;
    }();
    long long spin_us = spin_setting;
    if (spin_us < 0) {
#if defined(__ANDROID__) || defined(_WIN32)
        spin_us = 0;
#else
        const KProcess* process = kernel.ApplicationProcess();
        spin_us = process != nullptr && process->IsSwitch2() ? 100 : 0;
#endif
    }
    // The poll waits on the interrupt flag in hardware (Common::WaitForFlag), and only as long as
    // recent idle periods suggest it pays (Common::NextPollWindow).
    const std::chrono::nanoseconds limit = std::chrono::microseconds{spin_us};
    const auto start = std::chrono::steady_clock::now();
    bool polled = false;
    if (limit.count() > 0) {
        if (m_idle_poll.count() <= 0 || m_idle_poll > limit) {
            m_idle_poll = limit;
        }
        polled = Common::WaitForFlag(m_is_interrupted, start + m_idle_poll);
    }
    if (!polled) {
        std::unique_lock lk{m_guard};
        m_is_sleeping_on_cv = true;
        m_on_interrupt.wait(lk, [this] { return m_is_interrupted.load(); });
        m_is_sleeping_on_cv = false;
    }
    if (limit.count() > 0) {
        m_idle_poll =
            Common::NextPollWindow(m_idle_poll, std::chrono::steady_clock::now() - start, limit);
    }
}

bool PhysicalCore::IsInterrupted() const {
    return m_is_interrupted;
}

void PhysicalCore::Interrupt() {
    bool notify_cv = false;
    {
        // Lock core context.
        std::scoped_lock lk{m_guard};

        // Load members.
        auto* arm_interface = m_arm_interface;
        auto* thread = m_current_thread;

        // Add interrupt flag.
        m_is_interrupted = true;
        notify_cv = m_is_sleeping_on_cv;

        // If a thread is running, interrupt the CPU while holding m_guard.
        if (arm_interface != nullptr) {
            arm_interface->SignalInterrupt(thread);
        }
    }

    if (notify_cv) {
        m_on_interrupt.notify_one();
    }
}

void PhysicalCore::ClearInterrupt() {
    std::scoped_lock lk{m_guard};
    m_is_interrupted = false;
}

} // namespace Kernel
