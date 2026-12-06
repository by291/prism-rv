#pragma once

// =============================================================================
// jit/reg_alloc.hpp — Target-Agnostic Linear-Scan Register Allocator
// =============================================================================
//
// Computes intra-TB liveness intervals and assigns physical registers or stack
// spill offsets to every live `IrTemp` in an `IrBlock` using Poletto & Sarkar
// linear-scan allocation parameterized by `TargetRegInfo`:
//
// LIVENESS, CONSTRAINT, & CALL-SITE INVARIANTS:
// 1. Dead-destination omission: a temporary defined (`inst.dst`) with zero
//    reads (`read_count == 0`) is left `TempLocation::IsUnused()` so it never
//    consumes a register or evicts a live value. Side-effecting ops (`GUEST_LOAD`,
//    `CALL_HELPER`) still execute and discard unused destinations.
// 2. Half-open intervals `[start, end)` for register allocation: an active
//    interval from an earlier instruction (`entry.start < current.start`) whose
//    last use is at `current.start` (`entry.end <= current.start`) expires
//    before `inst.dst` is allocated, enabling `x86_64` two-address coalescing
//    (`tie_dst_to_src1`) and tighter ARM64 register reuse. Instructions marked
//    `early_clobber_dst` forbid `dst` from aliasing any dying source register.
//    Spill-slot coloring conservatively retains strict `slot_ends[s] < start`.
// 3. Per-op clobbers & hints: any interval strictly crossing an instruction `c`
//    with `clobber_mask != 0` (`start < c < end`) is forbidden from holding any
//    clobbered physical register (immediate shifts with elided `src2` skip the
//    shift-count clobber). `fixed_dst`, `tie_dst_to_src1`, and `fixed_src*`
//    steer free-register selection before falling back to pool order.
// 4. Hot vs Cold Call Sites:
//      - `IrOp::CALL_HELPER` is always a hot C-ABI call site: crossing temps
//        MUST be placed in `target.callee_saved` (or spilled).
//      - When `target.preserve_caller_saved_in_mem_slow_stub == false`,
//        `GUEST_LOAD`/`GUEST_STORE` are also treated as hot call sites.
//      - When `target.preserve_caller_saved_in_mem_slow_stub == true`, temps
//        crossing `GUEST_LOAD`/`GUEST_STORE` may stay in `caller_saved` on the
//        inline SoftTLB fast path, and `mem_slow_live_caller_masks[idx]` records
//        the exact caller-saved bitmask saved/restored in the cold slow stub.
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

  // True iff this temp was unreferenced, elided, or a dead never-read definition.
  bool IsUnused() const noexcept { return !is_spilled && reg == kNoPhysReg; }
};

// Complete register, spill-slot, and cold-path caller-save plan for one `IrBlock`.
struct RegAllocResult {
  std::vector<TempLocation> locations;  // Indexed by `IrTemp` (`0..block.temp_count-1`).
  uint32_t spill_bytes_needed = 0;      // Total spill area bytes, 16-byte aligned.

  // Indexed by instruction index `0..block.insts.size()-1` when
  // `target.preserve_caller_saved_in_mem_slow_stub == true` (empty otherwise).
  // Bit `r` is set iff caller-saved `PhysReg r` holds a live value strictly
  // crossing `GUEST_LOAD`/`GUEST_STORE` at that instruction index.
  std::vector<uint64_t> mem_slow_live_caller_masks;

  // Maximum bytes needed in the cold `MemSlowStub` caller-save area across all
  // memory instructions in the block, 16-byte aligned.
  uint32_t max_mem_slow_save_bytes = 0;
};

// Reusable per-hart scratch buffers eliminating per-TB heap allocations in `AllocateRegisters`.
struct RegAllocScratch {
  struct LiveInterval {
    IrTemp temp = kInvalidTemp;
    size_t start = 0;
    size_t end = 0;
    bool crosses_call = false;
    uint64_t forbidden_reg_mask = 0;
    PhysReg preferred_reg = kNoPhysReg;
  };

  struct ClobberSite {
    size_t idx = 0;
    uint64_t mask = 0;
  };

  struct ActiveEntry {
    size_t interval_idx = 0;
    PhysReg reg = kNoPhysReg;
    bool is_callee_pool = false;
    size_t pool_slot = 0;
    size_t start = 0;
    size_t end = 0;
  };

  struct IntervalAssignment {
    bool is_spilled = false;
    PhysReg reg = kNoPhysReg;
    bool is_callee_pool = false;
  };

  std::vector<LiveInterval> per_temp;
  std::vector<uint8_t> referenced;
  std::vector<uint32_t> read_counts;
  std::vector<PhysReg> temp_pref_hint;
  std::vector<size_t> temp_to_interval;
  std::vector<size_t> call_sites;
  std::vector<size_t> mem_slow_sites;
  std::vector<ClobberSite> clobber_sites;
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
