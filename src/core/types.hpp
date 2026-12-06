#pragma once

// =============================================================================
// core/types.hpp — Fundamental Guest Address, Register, and Privilege Types
// =============================================================================
//
// Shared architectural primitives used across the frontend, IR, MMU, JIT
// backend, and device models:
//   - `Addr` / `RegIdx`: 64-bit guest addresses and 5-bit GPR indices (x0..x31).
//   - Page geometry constants (`kPageShift`, `kPageSize`, `kPageMask`) matching
//     RISC-V Sv39 4 KiB base pages.
//   - `PrivMode`: architectural 2-bit privilege level encodings (`U=0`, `S=1`,
//     `M=3`) matching `mstatus.MPP` and `sstatus.SPP`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace prism {

// Guest virtual or physical address (RV64 uses 64-bit effective addresses).
using Addr = uint64_t;

// Architectural RISC-V general-purpose register index (x0..x31).
using RegIdx = uint8_t;

inline constexpr std::size_t kNumGprs = 32;  // Integer registers x0..x31 (`x0` hardwired 0)
inline constexpr std::size_t kNumFprs = 32;  // Floating-point registers f0..f31 (all R/W)

// Standard RISC-V Sv39 / Sv48 base page geometry (4 KiB pages).
inline constexpr uint64_t kPageShift = 12;
inline constexpr uint64_t kPageSize = 1ULL << kPageShift;
inline constexpr uint64_t kPageMask = kPageSize - 1ULL;

// RISC-V privilege levels (Privileged Architecture Spec §1.2).
// Values match the 2-bit architectural encoding stored in `mstatus.MPP` and
// `sstatus.SPP`; encoding `2` is reserved by the specification.
enum class PrivMode : uint8_t {
    USER = 0,
    SUPERVISOR = 1,
    MACHINE = 3,
};

// Human-readable label for trace logs and diagnostic dumps.
constexpr std::string_view PrivModeName(PrivMode mode) noexcept {
    switch (mode) {
        case PrivMode::USER:
            return "U";
        case PrivMode::SUPERVISOR:
            return "S";
        case PrivMode::MACHINE:
            return "M";
    }

    return "?";
}

}  // namespace prism
