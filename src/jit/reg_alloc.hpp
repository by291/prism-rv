#pragma once

// =============================================================================
// jit/reg_alloc.hpp — Target-Agnostic Linear-Scan Register Allocator
// =============================================================================
//
// Computes intra-TB liveness intervals and assigns physical registers or stack
// spill offsets to every virtual `IrTemp` in an `IrBlock` using Poletto &
// Sarkar linear-scan allocation parameterized by `TargetRegInfo`.
//
// LIVENESS & CALL-SITE INVARIANTS:
// 1. Live intervals are closed `[first_touch, last_touch]` instruction-index
//    ranges over the flat forward-only `IrBlock` (covering both definitions and
//    reads, including `CallHelper::helper_args[0..helper_argc-1]`). Treating
//    intervals as closed guarantees that an instruction's destination register
//    never aliases a dying source operand, preventing early-write clobbers
//    during multi-instruction backend lowering (e.g., `Div`, `Rem`, `MulHSU`).
// 2. `IrOp::CallHelper`, `IrOp::GuestLoad`, and `IrOp::GuestStore` are call
//    sites because SoftTLB misses call `helper_load_slow` / `helper_store_slow`
//    and clobber all `caller_saved` registers.
// 3. A temporary `t` crosses a call site iff there exists a call site `c`
//    strictly inside its live interval (`first_touch < c && c < last_touch`):
//      - Temps only produced AT `c` (`first_touch == c`) are written after the
//        call returns and do NOT cross `c`.
//      - Temps only consumed AT `c` (`last_touch == c`) are read before the
//        call and do NOT need to survive `c`.
// 4. Call-crossing temporaries MUST be allocated strictly from
//    `target.callee_saved` (or spilled when `callee_saved` is exhausted —
//    never assigned a `caller_saved` register). Non-crossing temporaries prefer
//    `target.caller_saved` first and fall back to `target.callee_saved` before
//    spilling.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ir/ir_block.hpp"
#include "jit/target_reg_info.hpp"

namespace prism {

// Physical assignment for a single `IrTemp` inside an `IrBlock`.
struct TempLocation {
  bool is_spilled = false;   // True iff `IrTemp` resides in the stack spill area.
  PhysReg reg = kNoPhysReg;  // Assigned host `PhysReg` when `!is_spilled`.
  int32_t spill_offset = 0;  // Byte offset inside the stack spill frame when `is_spilled`.
};

// Complete register and stack-spill allocation plan for one `IrBlock`.
struct RegAllocResult {
  std::vector<TempLocation> locations;  // Indexed by `IrTemp` (`0..block.temp_count-1`).
  uint32_t spill_bytes_needed = 0;      // Total spill frame bytes, 16-byte aligned.
  uint32_t used_callee_saved_mask = 0;  // Bit `r` set iff callee-saved `PhysReg r` (< 32) used.
};

// Reusable per-hart scratch buffers eliminating per-TB heap allocations in `AllocateRegisters`.
struct RegAllocScratch {
  struct LiveInterval {
    IrTemp temp = kInvalidTemp;
    size_t start = 0;
    size_t end = 0;
    bool crosses_call = false;
  };

  struct ActiveEntry {
    size_t interval_idx = 0;
    PhysReg reg = kNoPhysReg;
    bool is_callee_pool = false;
    size_t pool_slot = 0;
    size_t end = 0;
  };

  struct IntervalAssignment {
    bool is_spilled = false;
    PhysReg reg = kNoPhysReg;
    bool is_callee_pool = false;
  };

  std::vector<LiveInterval> per_temp;
  std::vector<uint8_t> referenced;
  std::vector<size_t> call_sites;
  std::vector<LiveInterval> intervals;
  std::vector<uint8_t> caller_in_use;
  std::vector<uint8_t> callee_in_use;
  std::vector<ActiveEntry> active;
  std::vector<IntervalAssignment> assignments;
  std::vector<size_t> slot_ends;
};

// Performs intra-TB linear-scan register allocation over `block` for `target`,
// reusing caller-owned `scratch` and writing into `out_result` with zero per-TB
// steady-state heap allocations.
void AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                       const std::vector<uint8_t>* elided_temps, RegAllocScratch& scratch,
                       RegAllocResult& out_result);

// Convenience overload allocating temporary scratch and returning a fresh `RegAllocResult`.
RegAllocResult AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                                 const std::vector<uint8_t>* elided_temps = nullptr);

}  // namespace prism
