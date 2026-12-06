#pragma once

// =============================================================================
// core/cpu_state.hpp — Standard-Layout Guest Hart & JIT Runtime State
// =============================================================================
//
// Defines `CpuState`, the single shared state block accessed by both C++
// subsystems (MMU, CSRs, devices, IR interpreter) and ARM64 JIT machine code:
//   - Strictly standard-layout and trivially copyable so C++ `offsetof` and
//     ARM64 `[x19, #offset]` addressing stay guaranteed in lockstep.
//   - `gpr[32]` starts at byte offset 0 (`[x19, #r*8]`), and the entire struct
//     stays well under 4 KiB for single-instruction scaled addressing.
//   - Holds hot JIT runtime pointers (`tlb_ptr`, `jump_cache_ptr`,
//     `machine_ptr`) and exit/trap handoff fields (`exec_budget`,
//     `exit_reason`, `exit_slot_addr`, `next_pc`, `pending_trap`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/trap.hpp"
#include "core/types.hpp"

namespace prism {

// Architectural and JIT-runtime state for a single RISC-V hart.
//
// ARCHITECTURAL & ABI INVARIANTS:
// 1. `CpuState` MUST stay strictly standard-layout and trivially copyable so
//    both C++ code and emitted ARM64 machine code agree on every `offsetof`.
// 2. While executing inside compiled Translation Blocks (TBs), the ARM64
//    trampoline pins callee-saved `x19` to `CpuState*` and `x20` to the active
//    `exec_budget`.
// 3. `gpr[32]` MUST sit at byte offset 0 so any guest register `r` can be
//    addressed directly as `[x19, #r*8]` (`0..248` fits in ARM64's 12-bit
//    scaled unsigned immediate without pointer arithmetic).
// 4. Keeping the entire struct under 4 KiB ensures every `uint64_t` / pointer
//    field is reachable via a single `ldr`/`str` `[x19, #offset]` instruction
//    and every `bool` / `uint8_t` flag is reachable via `ldrb`/`strb`.
struct CpuState {
    // RISC-V integer registers x0..x31. `gpr[0]` (x0) is always 0.
    uint64_t gpr[kNumGprs]{};

    // Architectural program counter of the next instruction to execute or the
    // faulting instruction after a synchronous trap.
    uint64_t pc = 0;

    // Current RISC-V privilege mode (`User = 0`, `Supervisor = 1`, `Machine = 3`).
    PrivMode priv = PrivMode::Machine;

    // Remaining instruction budget for the current native JIT slice. Copied into
    // ARM64 register `x20` on `enter_jit` and written back on JIT exit so the
    // dispatcher can service interrupts, timers, and HTIF cleanly.
    uint64_t exec_budget = 0;

    // Total retired guest instructions backing `minstret` / `instret`.
    uint64_t instret = 0;

    // Hardware thread ID exposed through `mhartid` (always 0 in Phase 1).
    uint64_t mhartid = 0;

    // Single-hart LR/SC atomic reservation state (`lr.w`/`lr.d`, `sc.w`/`sc.d`).
    // Cleared on `sc`, traps, `mret`/`sret`, or conflicting guest stores.
    bool reservation_valid = false;
    uint64_t reservation_paddr = 0;

    // Pending trap handoff set by runtime helpers or SoftTLB slow paths. Checked
    // immediately after helper returns in JIT code to abort the TB cleanly.
    bool trap_pending = false;
    TrapCause pending_trap{};

    // Hot runtime table pointers dereferenced directly by ARM64 JIT fast paths:
    // - `tlb_ptr`:        `SoftTlbEntry*` direct-mapped SoftTLB array.
    // - `jump_cache_ptr`: `JumpCacheEntry*` direct-mapped indirect-branch cache.
    // - `machine_ptr`:    owning `Machine*` passed to C-ABI `extern "C"` helpers.
    void* tlb_ptr = nullptr;
    void* jump_cache_ptr = nullptr;
    void* machine_ptr = nullptr;

    // Native JIT exit metadata populated by TB exit stubs before jumping to the
    // shared trampoline epilogue:
    // - `exit_reason`:    reason code indicating budget expiry, unchained direct
    //                     branch, indirect cache miss, trap, or serialization.
    // - `exit_slot_addr`: host address of the patchable `B` instruction in the
    //                     exiting TB for in-place direct block chaining.
    // - `next_pc`:        guest target PC to resume or chain toward.
    uint64_t exit_reason = 0;
    uint64_t exit_slot_addr = 0;
    uint64_t next_pc = 0;

    // Inline ARM64 SoftTLB and `JumpCache` hit counters incremented directly on
    // fast-path hits without leaving native JIT execution.
    uint64_t tlb_hits = 0;
    uint64_t indirect_cache_hits = 0;
};

static_assert(std::is_standard_layout_v<CpuState>,
              "CpuState must remain standard-layout for JIT offsetof addressing");
static_assert(std::is_trivially_copyable_v<CpuState>,
              "CpuState must remain trivially copyable POD");
static_assert(offsetof(CpuState, gpr) == 0,
              "CpuState::gpr must reside at offset 0 for ARM64 [x19, #reg*8]");

}  // namespace prism
