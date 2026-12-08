#pragma once

// =============================================================================
// jit/folding.hpp — Architecture-Neutral Immediate Folding & Fusion Plan
// =============================================================================
//
// Defines the shared immediate-folding, shifted-add fusion, and branch-target
// analysis structures consumed by both the ARM64 and x86_64 JIT backends (and
// by `RegAlloc` for accurate operand-folding and fused-instruction liveness).
//
// Strictly AsmJit-free so target-agnostic headers (`reg_alloc.hpp`, unit tests)
// can include this header without pulling in assembler types.
// =============================================================================

#include <cstdint>
#include <vector>

#include "ir/ir_block.hpp"
#include "ir/ir_op.hpp"

namespace prism {

// Which operand slot (if any) of an IR instruction is folded into an inline
// target-specific immediate operand instead of reading a materialized
// `CONST_I64` temporary from a register or spill slot.
enum class FoldSlot : uint8_t {
  NONE = 0,  // Neither operand is folded; emit register-register form.
  SRC1 = 1,  // `inst.src1` is folded as an immediate (commutative ops / swapped cmp).
  SRC2 = 2,  // `inst.src2` is folded as an immediate.
};

// Descriptor for an adjacent single-use `SHL(x, 1..3)` + `ADD(shl_dst, base)`
// sequence fused into a single target instruction:
//   - ARM64:  `add d, base, scaled, lsl #shift`
//   - x86_64: `lea d, [base + scaled * (1 << shift)]`
struct ShiftedAddFusion {
  IrTemp base = kInvalidTemp;    // Unshifted addend temporary.
  IrTemp scaled = kInvalidTemp;  // Shifted addend temporary (`shl.src1`).
  uint8_t shift = 0;             // `1..3` when active; `0` when unused.
};

// Reusable per-`IrBlock` immediate-folding, fusion, and branch-target plan.
// Backends own one instance inside their `CompileScratch` so steady-state TB
// compilation performs zero heap allocations (all vectors reset via `.assign`).
struct FoldingPlan {
  std::vector<uint8_t> elided_temps;  // Non-zero iff live `CONST_I64` needs no materialization.
  std::vector<uint8_t> is_const;      // Non-zero iff temp is a `CONST_I64` definition.
  std::vector<uint64_t> const_val;    // Constant value for `CONST_I64` temps.
  std::vector<FoldSlot> fold_slot;    // Per-instruction immediate-folding choice.
  std::vector<uint8_t> elided_shl;  // Non-zero iff `SHL` is fused into the immediately next `ADD`.
  std::vector<ShiftedAddFusion> shifted_add;  // Per-instruction shifted-add fusion metadata.
  std::vector<uint8_t> is_branch_target;      // Non-zero iff any `BRANCH_COND` targets this inst.
  std::vector<uint32_t> use_count;            // Reusable scratch: per-temp total use counts.
  std::vector<uint32_t> folded_use_count;     // Reusable scratch: per-temp folded use counts.
};

// Lightweight architecture policy parameterizing `AnalyzeFolding` without
// virtual dispatch. Each backend supplies its own immediate-encodability rules.
struct FoldingPolicy {
  // Selects `FoldSlot::SRC1`, `FoldSlot::SRC2`, or `FoldSlot::NONE` for `inst`
  // given whether `src1`/`src2` are known `CONST_I64` temporaries and their
  // 64-bit values. Must only return `SRC1` when `s1_const` is true and `SRC2`
  // when `s2_const` is true.
  FoldSlot (*select_imm_fold)(const IrInst& inst, bool s1_const, uint64_t s1_val, bool s2_const,
                              uint64_t s2_val) noexcept = nullptr;
};

// Runs the shared 4-pass immediate-folding, `SHL+ADD` fusion, constant-elision,
// and `BRANCH_COND` target analysis over `block`, writing results into `plan`.
void AnalyzeFolding(const IrBlock& block, const FoldingPolicy& policy, FoldingPlan& plan);

}  // namespace prism
