#pragma once

// =============================================================================
// ir/ir_optimizer.hpp — Intra-TB Flat IR Optimizer
// =============================================================================
//
// Applies fast linear-time optimization passes over a single strict-SSA
// `IrBlock` (as produced by `IrBuilder` and enforced by `VerifyIr`):
//   1. Constant folding, copy propagation, and algebraic identities (respecting
//      RV64 `W`-op 32-bit sign-extension semantics, plus `GUEST_LOAD` and
//      `SET_COND` sign/zero-extension propagation).
//   2. Intra-TB guest GPR/FPR read/write caching & coalescing (`x0` folded to 0,
//      overwritten `WriteGpr`/`WriteFpr` elimination, `Read*` -> `Mov`
//      forwarding) driven by O(1) 32-bit dirty/cached bitmasks via a unified
//      `RegCacheBank`.
//   3. Strict trap-precision barriers: flushes all dirty cached GPRs/FPRs in
//      place before every potentially trapping op (`GuestLoad`, `GuestStore`,
//      `CallHelper`), conditional branch, and exit. After `CallHelper`,
//      `CallHelperEffect::PRESERVES_GPR` keeps the read-only GPR cache warm
//      while `CallHelperEffect::CLOBBER_ALL` invalidates both register banks.
//   4. Dead code elimination (DCE) preserving all side-effecting ops (including
//      unused `GuestLoad`s for trap/MMIO fidelity) and compacting live temps.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ir/ir_block.hpp"

namespace prism {

// Reusable per-hart scratch buffers eliminating per-TB heap allocations inside
// `OptimizeIr(IrBlock&, IrOptScratch&)`.
struct IrOptScratch {
  std::vector<IrTemp> copy_of;
  std::vector<uint64_t> const_val;
  std::vector<uint8_t> is_const;
  std::vector<uint8_t> is_sext32;
  std::vector<uint8_t> is_zext32;
  std::vector<uint8_t> branch_targets;
  std::vector<IrInst> out_insts;
  std::vector<size_t> old_to_new;
  std::vector<uint8_t> keep;
  std::vector<uint8_t> live_temp;
  std::vector<IrTemp> temp_remap;
};

// Optimizes a strict-SSA `block` in place using caller-owned reusable `scratch`
// buffers while preserving exact mid-TB trap semantics.
void OptimizeIr(IrBlock& block, IrOptScratch& scratch);

// Convenience overload allocating a temporary `IrOptScratch` (used by unit tests).
void OptimizeIr(IrBlock& block);

}  // namespace prism
