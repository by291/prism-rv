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
//    trampoline pins callee-saved `x19` to `CpuState*`, `x20` to the active
//    signed `exec_budget`, and `x21` to the non-null `SoftTlbEntry*` table.
// 3. `gpr[32]` MUST sit at byte offset 0 so any guest register `r` can be
//    addressed directly as `[x19, #r*8]` (`0..248` fits in ARM64's 12-bit
//    scaled unsigned immediate without pointer arithmetic).
// 4. Keeping the entire struct under 4 KiB ensures every `uint64_t` / pointer
//    field is reachable via a single `ldr`/`str` `[x19, #offset]` instruction
//    and every `bool` / `uint8_t` flag is reachable via `ldrb`/`strb`.
struct CpuState {
  uint64_t gpr[kNumGprs]{};           // RISC-V integer registers x0..x31 (`gpr[0]` always 0)
  uint64_t pc = 0;                    // Next guest PC, or faulting PC on synchronous trap
  PrivMode priv = PrivMode::MACHINE;  // Current privilege mode (U=0, S=1, M=3)
  int64_t exec_budget = 0;            // Signed JIT slice budget (mirrored in ARM64 `x20`)
  int64_t slice_start_budget = 0;     // Anchor budget for lazy `instret` delta accounting
  uint64_t instret = 0;               // Total retired guest instructions (`minstret`/`instret`)
  uint64_t mhartid = 0;               // Hardware thread ID (`0..num_harts-1`)

  bool reservation_valid = false;     // Active LR/SC reservation valid flag
  uint64_t reservation_paddr = 0;     // Physical address reserved by `lr.w`/`lr.d`
  uint64_t reservation_value = 0;   // Value atomically loaded by `lr.w`/`lr.d` for CAS verification
  uint8_t reservation_size = 0;     // Width in bytes (`4` or `8`) of active `lr` reservation

  bool trap_pending = false;        // Set by slow-path/helper on synchronous architectural trap
  bool debug_exit_pending = false;  // Set by helper on host GDB pre-access watchpoint hit
  TrapCause pending_trap{};         // Trap cause/tval handed off to dispatcher

  // Returns `true` when either a synchronous architectural trap or a host
  // debugger watchpoint stop requires immediate exit from the active IR/JIT block.
  constexpr bool HasPendingExit() const noexcept { return trap_pending || debug_exit_pending; }

  void* tlb_ptr = nullptr;           // `SoftTlbEntry*` direct-mapped SoftTLB table
  void* jump_cache_ptr = nullptr;    // `JumpCacheEntry*` indirect-branch jump cache
  void* machine_ptr = nullptr;       // Owning `RuntimeEnv*` for C-ABI helpers

  uint64_t exit_reason = 0;          // `JitExitReason` written by TB exit stub
  uint64_t exit_slot_addr = 0;       // Host addr of patchable `B` slot for direct chaining
  uint64_t next_pc = 0;              // Guest target PC to resume or chain toward
  uint64_t pc_page_base = 0;         // Active 4 KiB virtual page base (`pc & ~0xFFF`) for pcrel TBs

  uint64_t tlb_hits = 0;             // Inline ARM64 SoftTLB fast-path hit counter
  uint64_t indirect_cache_hits = 0;  // Inline ARM64 `JumpCache` fast-path hit counter

  uint64_t fpr[kNumFprs]{};          // RISC-V FP registers f0..f31 (F values NaN-boxed)
  uint32_t fcsr = 0;                 // FP control/status: `frm[7:5] | fflags[4:0]`
};

static_assert(std::is_standard_layout_v<CpuState>,
              "CpuState must remain standard-layout for JIT offsetof addressing");
static_assert(std::is_trivially_copyable_v<CpuState>,
              "CpuState must remain trivially copyable POD");
static_assert(offsetof(CpuState, gpr) == 0,
              "CpuState::gpr must reside at offset 0 for ARM64 [x19, #reg*8]");
static_assert(offsetof(CpuState, fpr) % 8 == 0 && offsetof(CpuState, fcsr) % 4 == 0,
              "CpuState::fpr and fcsr must remain naturally aligned for JIT addressing");
static_assert(sizeof(CpuState) <= 4096,
              "CpuState must fit within 4 KiB for single-instruction ARM64 [x19, #off]");

}  // namespace prism
