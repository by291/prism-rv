#pragma once

// =============================================================================
// jit/target_reg_info.hpp — Target Physical Register Pool Description
// =============================================================================
//
// Defines `PhysReg`, `kNoPhysReg`, and `TargetRegInfo`, decoupling the
// linear-scan register allocator (`RegAlloc`) from any specific host ISA so the
// same allocator serves ARM64 (Phase 1) and future backends (e.g., x86_64).
//
// ARCHITECTURAL INVARIANTS (ARM64 / AAPCS64 Darwin Pool, Spec §5.4):
// - Caller-saved pool: `x0`–`x15`. All caller-saved registers are treated as
//   clobbered across `CallHelper` and SoftTLB slow-path calls (`GuestLoad` /
//   `GuestStore`).
// - Callee-saved pool: `x22`–`x27`. Preserved across C++ ABI calls by the
//   shared `Arm64Trampoline` prologue/epilogue.
// - Fixed / reserved registers EXCLUDED from both pools:
//     `x16`, `x17` : Backend intra-instruction scratch registers
//     `x18`        : Darwin / macOS ARM64 platform-reserved (NEVER modify!)
//     `x19`        : `CpuState*` fixed guest-state pointer
//     `x20`        : Signed `exec_budget` fixed remaining-instruction counter
//     `x21`        : Pinned non-null `SoftTlbEntry*` table pointer
//     `x28`        : Reserved (saved/restored by trampoline, unallocated)
//     `x29`, `x30` : AAPCS64 frame pointer (`fp`) and link register (`lr`)
//     `31`         : `sp` / `xzr`
// =============================================================================

#include <cstdint>
#include <vector>

namespace prism {

// Host physical general-purpose register encoding (`0..30` on ARM64).
using PhysReg = uint8_t;

// Sentinel denoting an unassigned or spilled virtual temporary's `.reg` field.
inline constexpr PhysReg kNoPhysReg = 0xFF;

// Target-agnostic physical register pool and spill slot geometry consumed by
// `allocate_registers`.
struct TargetRegInfo {
    std::vector<PhysReg> caller_saved;  // Clobbered across C-ABI helper / slow-path calls.
    std::vector<PhysReg> callee_saved;  // Preserved across C-ABI helper / slow-path calls.
    uint32_t spill_slot_bytes = 8;      // Byte size of one 64-bit stack spill slot.
};

// Returns the Apple Silicon (Darwin ARM64) allocatable register pool.
inline TargetRegInfo MakeArm64TargetRegInfo() {
    return TargetRegInfo{
        // `x0`–`x15`: AAPCS64 caller-saved / temporary GPRs.
        .caller_saved = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        // `x22`–`x27`: AAPCS64 callee-saved GPRs (`x18` platform-reserved,
        // `x19` = `CpuState*`, `x20` = `exec_budget`, `x21` = `tlb_ptr`,
        // `x28` scratch/reserved, `x29`/`x30` fp/lr).
        .callee_saved = {22, 23, 24, 25, 26, 27},
        .spill_slot_bytes = 8,
    };
}

}  // namespace prism
