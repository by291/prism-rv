// =============================================================================
// jit/folding.cpp — Shared Immediate Folding, Fusion, & Branch-Target Analyzer
// =============================================================================
//
// Pre-scans a flat `IrBlock` once before register allocation using four linear
// passes parameterized by a backend's `FoldingPolicy`:
//   - Pass 1:  Capture strict-SSA `CONST_I64` definitions, count per-temp uses
//              via `ForEachIrUse`, and mark every `BRANCH_COND` target index so
//              back-ends bind only real join labels and clear live flags there.
//   - Pass 2a: Ask `policy.select_imm_fold` to pick at most one inline
//              immediate operand per instruction and tally folded constant uses.
//   - Pass 2b: Fuse adjacent single-use `SHL(x, 1..3)` + `ADD(shl_dst, base)`
//              pairs into `ShiftedAddFusion` (matching ARM64 `add ..., lsl #k`
//              and x86_64 `lea [base + scaled * {2,4,8}]`).
//   - Pass 3:  Mark live `CONST_I64` temps whose uses are 100% folded as elided
//              so `RegAlloc` allocates zero registers or spill slots for them.
//
// Every vector inside `plan` is reset with `.assign(...)` / `.resize(...)` so
// repeated TB compilations reuse capacity with zero steady-state allocations.
// =============================================================================

#include "jit/folding.hpp"

#include <cstddef>
#include <cstdint>

namespace prism {

void AnalyzeFolding(const IrBlock& block, const FoldingPolicy& policy, FoldingPlan& plan) {
  plan.elided_temps.assign(block.temp_count, 0U);
  plan.is_const.assign(block.temp_count, 0U);
  plan.const_val.resize(block.temp_count);
  plan.fold_slot.assign(block.insts.size(), FoldSlot::NONE);
  plan.elided_shl.assign(block.insts.size(), 0U);
  plan.shifted_add.assign(block.insts.size(), ShiftedAddFusion{});
  plan.is_branch_target.assign(block.insts.size(), 0U);

  if (block.temp_count == 0U || block.insts.empty()) {
    return;
  }

  // Pass 1: count all source-operand uses, capture strict-SSA `CONST_I64`
  // values, and mark every `BRANCH_COND` target instruction index.
  plan.use_count.assign(block.temp_count, 0U);
  auto& use_count = plan.use_count;

  auto record_use = [&](IrTemp t) {
    if (t != kInvalidTemp && t < block.temp_count) {
      ++use_count[t];
    }
  };

  for (const IrInst& inst : block.insts) {
    if (inst.op == IrOp::CONST_I64 && inst.dst != kInvalidTemp && inst.dst < block.temp_count) {
      plan.is_const[inst.dst] = 1U;
      plan.const_val[inst.dst] = inst.imm;
    }

    ForEachIrUse(inst, record_use);

    if (inst.op == IrOp::BRANCH_COND && inst.imm < block.insts.size()) {
      plan.is_branch_target[static_cast<size_t>(inst.imm)] = 1U;
    }
  }

  // Pass 2a: select at most one architecture-encodable folded immediate slot
  // per instruction and tally how many uses of each constant are satisfied
  // inline without materializing the constant into a physical register.
  plan.folded_use_count.assign(block.temp_count, 0U);
  auto& folded_use_count = plan.folded_use_count;

  auto is_const_temp = [&](IrTemp t) -> bool {
    return t != kInvalidTemp && t < block.temp_count && plan.is_const[t] != 0U;
  };

  if (policy.select_imm_fold != nullptr) {
    for (size_t i = 0; i < block.insts.size(); ++i) {
      const IrInst& inst = block.insts[i];
      const bool s1_const = is_const_temp(inst.src1);
      const bool s2_const = is_const_temp(inst.src2);
      const uint64_t s1_val = s1_const ? plan.const_val[inst.src1] : 0ULL;
      const uint64_t s2_val = s2_const ? plan.const_val[inst.src2] : 0ULL;

      const FoldSlot chosen = policy.select_imm_fold(inst, s1_const, s1_val, s2_const, s2_val);
      if (chosen == FoldSlot::SRC1 && s1_const) {
        plan.fold_slot[i] = FoldSlot::SRC1;
        ++folded_use_count[inst.src1];
      } else if (chosen == FoldSlot::SRC2 && s2_const) {
        plan.fold_slot[i] = FoldSlot::SRC2;
        ++folded_use_count[inst.src2];
      }
    }
  }

  // Pass 2b: fuse adjacent single-use `SHL(x, 1..3)` + `ADD(shl_dst, base)`
  // pairs into a single shifted-add (`Zba` `sh{1,2,3}add` and scaled array
  // indexing). Adjacency (`i + 1`) and `!is_branch_target[i + 1]` guarantee no
  // intervening control-flow join or clobber separates the elided `SHL` from
  // the fused `ADD`.
  for (size_t i = 0; i + 1U < block.insts.size(); ++i) {
    const IrInst& shl_inst = block.insts[i];
    const IrInst& add_inst = block.insts[i + 1U];
    if (shl_inst.op != IrOp::SHL || add_inst.op != IrOp::ADD) {
      continue;
    }

    if (plan.is_branch_target[i + 1U] != 0U || plan.fold_slot[i] != FoldSlot::SRC2 ||
        plan.fold_slot[i + 1U] != FoldSlot::NONE) {
      continue;
    }

    if (shl_inst.dst == kInvalidTemp || shl_inst.dst >= block.temp_count ||
        use_count[shl_inst.dst] != 1U || is_const_temp(shl_inst.src1)) {
      continue;
    }

    // Both ARM64 shifted-register `add` and x86_64 SIB `lea` support scale
    // factors 2, 4, and 8 (`shamt` in `1..3` after RISC-V's 6-bit shift mask).
    const uint64_t shamt = plan.const_val[shl_inst.src2] & 63ULL;
    if (shamt < 1ULL || shamt > 3ULL) {
      continue;
    }

    IrTemp base_temp = kInvalidTemp;
    if (add_inst.src1 == shl_inst.dst && add_inst.src2 != shl_inst.dst) {
      base_temp = add_inst.src2;
    } else if (add_inst.src2 == shl_inst.dst && add_inst.src1 != shl_inst.dst) {
      base_temp = add_inst.src1;
    } else {
      continue;
    }

    plan.elided_shl[i] = 1U;
    plan.shifted_add[i + 1U] = ShiftedAddFusion{
        .base = base_temp,
        .scaled = shl_inst.src1,
        .shift = static_cast<uint8_t>(shamt),
    };
  }

  // Pass 3: mark a live `CONST_I64` temp as elided iff EVERY use in the block
  // was folded into an immediate operand (requiring `use_count[t] > 0U` keeps
  // dead constants distinct—`RegAlloc` already marks zero-use defs `IsUnused`).
  for (IrTemp t = 0; t < block.temp_count; ++t) {
    if (plan.is_const[t] != 0U && use_count[t] > 0U && folded_use_count[t] == use_count[t]) {
      plan.elided_temps[t] = 1U;
    }
  }
}

}  // namespace prism
