// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/alignment.h"
#include "common/arch.h"
#include "common/logging/log.h"
#include "core/libraries/kernel/threads/pthread.h"
#include "thread.h"
#ifdef _WIN64
#include <intrin.h>
#include <windows.h>
#include "common/ntapi.h"
#else
#include <csignal>
#include <pthread.h>
#include <unistd.h>
#ifdef ARCH_X86_64
#include <xmmintrin.h>
#endif
#endif

#ifdef _WIN64
// Switches rsp to `sp` and calls `fn` there. Never returns.
asm(R"(
    .att_syntax prefix
    .text
    .globl shadps4_call_on_stack
shadps4_call_on_stack:
    movq %rcx, %rsp
    andq $-16, %rsp
    subq $32, %rsp
    callq *%rdx
    ud2
)");
extern "C" [[noreturn]] void shadps4_call_on_stack(void* sp, void (*fn)());
#endif

namespace Core {

static constexpr u32 ORBIS_MXCSR = 0x9fc0;
static constexpr u32 ORBIS_FPUCW = 0x037f;

#ifdef _WIN64
// Host stack of the current thread, recorded before it switches to its guest stack.
static thread_local void* t_host_exit_sp = nullptr;
static thread_local void* t_host_stack_base = nullptr;
static thread_local void* t_host_stack_limit = nullptr;
static thread_local HANDLE t_exit_handle = nullptr;

[[noreturn]] static void ExitOnHostStack() {
    // _runOnAnotherStack cleared the TEB stack bounds for the guest stack; put the host ones back
    // so Windows' thread teardown sees a normal stack.
    auto* tib = reinterpret_cast<NT_TIB*>(NtCurrentTeb());
    tib->StackBase = t_host_stack_base;
    tib->StackLimit = t_host_stack_limit;
    if (t_exit_handle) {
        CloseHandle(t_exit_handle);
        t_exit_handle = nullptr;
    }
    ExitThread(0);
}
#endif

NativeThread::NativeThread() : native_handle{0} {}

NativeThread::~NativeThread() {}

int NativeThread::Create(ThreadFunc func, void* arg) {
#ifndef _WIN64
    pthread_t* pthr = reinterpret_cast<pthread_t*>(&native_handle);
    return pthread_create(pthr, nullptr, func, arg);
#else
    // CreateThread can fail transiently (seen in Nioh after ~1 h: ERROR_ACCESS_DENIED from a
    // single call on the guest main thread). Retry for up to ~1 s before reporting failure.
    static constexpr int MaxAttempts = 20;
    DWORD error = 0;
    for (int attempt = 1; attempt <= MaxAttempts; ++attempt) {
        // Start suspended so native_handle is stored before the thread can reach Exit().
        native_handle = CreateThread(nullptr, 0, func, arg, CREATE_SUSPENDED, nullptr);
        if (native_handle != nullptr) {
            ResumeThread(native_handle);
            if (attempt > 1) {
                LOG_WARNING(Core, "CreateThread succeeded on attempt {} (last error {})", attempt,
                            error);
            }
            return 0;
        }
        error = GetLastError();
        DWORD handle_count = 0;
        GetProcessHandleCount(GetCurrentProcess(), &handle_count);
        LOG_ERROR(Core, "CreateThread failed (attempt {}/{}): error {}, process handles {}",
                  attempt, MaxAttempts, error, handle_count);
        Sleep(attempt < 5 ? 1 : 50);
    }
    return static_cast<int>(error == 0 ? ERROR_GEN_FAILURE : error);
#endif
}

void NativeThread::Exit() {
    if (!native_handle) {
        return;
    }

    tid = 0;

#ifdef _WIN64
    // Close our own handle before exiting; it was never closed before, so every guest thread
    // that exited leaked a handle and kept its kernel thread object alive.
    HANDLE handle = native_handle;
    native_handle = nullptr;
    if (t_host_exit_sp) {
        // A guest pthread_exit gets here on the guest stack. Once tid is TidTerminated another
        // thread may free that stack and hand it (memset to 0) to a new thread, while ExitThread
        // is still running DLL thread-detach on it, often blocked on the loader lock. The
        // zeroed frames then made the exiting thread return to address 0 (Nioh's
        // KTGLCollisionUltWorker crashes). Run the teardown on this thread's own host stack.
        t_exit_handle = handle;
        shadps4_call_on_stack(t_host_exit_sp, ExitOnHostStack);
    }
    CloseHandle(handle);
    ExitThread(0);
#else
    // Disable and free the signal stack.
    constexpr stack_t sig_stack = {
        .ss_flags = SS_DISABLE,
    };
    sigaltstack(&sig_stack, nullptr);

    if (sig_stack_ptr) {
        free(sig_stack_ptr);
        sig_stack_ptr = nullptr;
    }
    pthread_exit(nullptr);
#endif
}

void NativeThread::Initialize() {
#ifdef ARCH_X86_64
    // Set MXCSR and FPUCW registers to the values used by Orbis.
    _mm_setcsr(ORBIS_MXCSR);
    asm volatile("fldcw %0" : : "m"(ORBIS_FPUCW));
#endif
#if _WIN64
    tid = GetCurrentThreadId();
    // Called from RunThread on the host stack before it switches to the guest stack: everything
    // below our return address is free once the guest code runs, so Exit() can reuse it.
    {
        const auto* tib = reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
        t_host_stack_base = tib->StackBase;
        t_host_stack_limit = tib->StackLimit;
        const auto ret_addr_slot = reinterpret_cast<uintptr_t>(_AddressOfReturnAddress());
        t_host_exit_sp = reinterpret_cast<void*>((ret_addr_slot - 64) & ~uintptr_t{15});
    }
#else
    tid = (u64)pthread_self();

    // Set up an alternate signal handler stack to avoid overflowing small thread stacks.
    const size_t page_size = getpagesize();
    const size_t sig_stack_size = Common::AlignUp(std::max<size_t>(64_KB, MINSIGSTKSZ), page_size);
    ASSERT_MSG(posix_memalign(&sig_stack_ptr, page_size, sig_stack_size) == 0,
               "Failed to allocate signal stack: {}", errno);

    stack_t sig_stack;
    sig_stack.ss_sp = sig_stack_ptr;
    sig_stack.ss_size = sig_stack_size;
    sig_stack.ss_flags = 0;
    ASSERT_MSG(sigaltstack(&sig_stack, nullptr) == 0, "Failed to set signal stack: {}", errno);
#endif
}

} // namespace Core
