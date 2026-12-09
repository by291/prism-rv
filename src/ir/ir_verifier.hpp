#pragma once

// =============================================================================
// ir/ir_verifier.hpp — Structural & Dataflow Verifier for Flat IR
// =============================================================================
//
// Validates structural and SSA-like def-before-use invariants on `IrBlock`
// before optimization, IR interpretation, or native JIT lowering:
//   - Non-empty instruction stream ending in `ExitDirect` or `ExitIndirect`.
//   - Valid opcodes, guest register indices (`0..31`), condition codes, memory
//     widths, exit slots (`0..1`), and helper descriptors (`fn != nullptr`,
//     `helper_argc <= 4`).
//   - Strictly forward intra-TB `BranchCond` targets (`idx < target < size`),
//     with no unreachable instructions trailing a mid-block `Exit*` op.
//   - Every referenced source/argument temporary defined strictly before use.
// =============================================================================

#include <string>

#include "ir/ir_block.hpp"

namespace prism {

// Verifies all structural, operand, branch-target, and def-before-use rules on
// `block`. Writes a human-readable diagnostic into `*err` when returning false.
bool VerifyIr(const IrBlock& block, std::string* err = nullptr);

}  // namespace prism
