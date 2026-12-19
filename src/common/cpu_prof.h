// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

// Diagnostic CPU-time accumulators (env SHADPS4_CPU_PROF), reported once a second.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include "common/logging/log.h"
#include "common/types.h"

namespace CpuProf {

inline bool Enabled() {
    static const bool enabled = std::getenv("SHADPS4_CPU_PROF") != nullptr;
    return enabled;
}

struct Slot {
    std::atomic<u64> ns{0};
    std::atomic<u64> n{0};
};

inline std::array<Slot, 32> slots;
inline std::array<const char*, 32> names{};
inline thread_local int ctx = 0; // 1 = draw, 2 = dispatch

class Scope {
public:
    Scope(int id_, const char* name) : id{id_} {
        if (Enabled()) {
            names[id] = name;
            start = std::chrono::steady_clock::now();
        }
    }
    ~Scope() {
        if (Enabled()) {
            const auto d = std::chrono::steady_clock::now() - start;
            slots[id].ns += std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
            slots[id].n++;
        }
    }

private:
    int id;
    std::chrono::steady_clock::time_point start{};
};

inline void Count(int id, const char* name, u64 n = 1) {
    if (Enabled()) {
        names[id] = name;
        slots[id].n += n;
    }
}

inline void Report() {
    if (!Enabled()) {
        return;
    }
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last).count();
    if (ms < 1000) {
        return;
    }
    last = now;
    for (int i = 0; i < 32; ++i) {
        const u64 n = slots[i].n.exchange(0);
        const u64 ns = slots[i].ns.exchange(0);
        if (n && names[i]) {
            LOG_INFO(Render, "CPUPROF {:2} {:28} {:9.2f}ms n={:6} avg={:.1f}us", i, names[i],
                     ns / 1e6, n, ns / 1e3 / n);
        }
    }
    LOG_INFO(Render, "CPUPROF window={}ms", ms);
}

} // namespace CpuProf

#define CPU_PROF_CAT2(a, b) a##b
#define CPU_PROF_CAT(a, b) CPU_PROF_CAT2(a, b)
#define CPU_PROF(id, name) ::CpuProf::Scope CPU_PROF_CAT(cpu_prof_, __LINE__){id, name}
