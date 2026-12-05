// =============================================================================
// ir/ir_optimizer.hpp — Intra-TB Flat IR Optimizer
// =============================================================================
//
// Applies fast linear-time optimization passes over a single `IrBlock`:
//   1. Constant folding, copy propagation, and algebraic identities (respecting
//      RV64 `W`-op 32-bit sign-extension semantics).
//   2. Intra-TB guest GPR read/write caching & coalescing (`x0` folded to 0,
//      overwritten `WriteGpr` elimination, `ReadGpr` -> `Mov` forwarding).
//   3. Strict trap-precision barriers: flushes all dirty cached GPRs in place
//      before every potentially trapping op (`GuestLoad`, `GuestStore`,
//      `CallHelper`), conditional branch, and exit, and invalidates the GPR
//      cache after `CallHelper` (since helpers can mutate `CpuState`).
//   4. Dead code elimination (DCE) preserving all side-effecting ops (including
//      unused `GuestLoad`s for trap/MMIO fidelity) and compacting live temps.
// =============================================================================

#pragma once

#include "ir/ir_block.hpp"

namespace prism {

// Optimizes `block` in place while preserving exact mid-TB trap semantics.
void optimize_ir(IrBlock& block);

}  // namespace prism