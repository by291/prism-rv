// =============================================================================
// jit/arm64/arm64_folding.cpp — ARM64 Immediate Folding & Branch-Target Analysis
// =============================================================================
//
// Pre-scans a flat `IrBlock` once before register allocation to:
//   1. Count uses of every strict-SSA `CONST_I64` temporary.
//   2. Pick at most one ARM64-encodable immediate operand (`FoldSlot::SRC1` or
//      `FoldSlot::SRC2`) for ALU, shift, logical bitmask, and compare ops.
//   3. Mark any `CONST_I64` whose uses are 100% folded as elided so `RegAlloc`
//      never allocates a register or stack spill slot for it.
//   4. Record every `BRANCH_COND` destination index so `EmitInst` binds only
//      real join labels and invalidates `LiveNzcv` conservatively at joins.
// =============================================================================

#include "jit/arm64/arm64_emitter.hpp"

#include <cstddef>
#include <cstdint>

namespace prism::arm64_detail {

bool IsArm64AddSubImm(uint64_t val) noexcept {
  return asmjit::arm::Utils::isAddSubImm(val);
}

bool CanFoldAddSub64(uint64_t val) noexcept {
  return IsArm64AddSubImm(val) || IsArm64AddSubImm(0ULL - val);
}

bool CanFoldAddSub32(uint64_t val) noexcept {
  const uint32_t imm32 = static_cast<uint32_t>(val);
  const uint32_t neg32 = static_cast<uint32_t>(0U - imm32);
  return IsArm64AddSubImm(imm32) || IsArm64AddSubImm(neg32);
}

bool IsArm64LogicalImm64(uint64_t val) noexcept {
  return asmjit::arm::Utils::isLogicalImm(val, 64);
}

bool CanFoldCmp64(uint64_t val) noexcept {
  // Both `cmp x, #val` (`val` encodable) and `cmn x, #-val` (`-val` encodable,
  // `val != 0`) produce identical N/Z/C/V flags to `cmp x, x_const`.
  return IsArm64AddSubImm(val) || IsArm64AddSubImm(0ULL - val);
}

void AnalyzeArm64Folding(const IrBlock& block, Arm64FoldingPlan& plan) {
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

  plan.use_count.assign(block.temp_count, 0U);
  auto& use_count = plan.use_count;

  auto record_use = [&](IrTemp t) {
    if (t != kInvalidTemp && t < block.temp_count) {
      ++use_count[t];
    }
  };

  // Pass 1: count uses, capture strict-SSA `CONST_I64` values, and mark every
  // `BRANCH_COND` destination index so `LiveNzcv` clears at join points.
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

  // Pass 2: pick at most one folded immediate operand per instruction and
  // track how many uses of each constant are satisfied via immediate folding.
  plan.folded_use_count.assign(block.temp_count, 0U);
  auto& folded_use_count = plan.folded_use_count;
  auto is_single_const = [&](IrTemp t) -> bool {
    return t != kInvalidTemp && t < block.temp_count && plan.is_const[t] != 0U;
  };

  for (size_t i = 0; i < block.insts.size(); ++i) {
    const IrInst& inst = block.insts[i];
    FoldSlot chosen = FoldSlot::NONE;

    switch (inst.op) {
      case IrOp::ADD:
        if (is_single_const(inst.src2) && CanFoldAddSub64(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        } else if (is_single_const(inst.src1) && CanFoldAddSub64(plan.const_val[inst.src1])) {
          chosen = FoldSlot::SRC1;
        }
        break;

      case IrOp::SUB:
        if (is_single_const(inst.src2) && CanFoldAddSub64(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        }
        break;

      case IrOp::ADD_W:
        if (is_single_const(inst.src2) && CanFoldAddSub32(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        } else if (is_single_const(inst.src1) && CanFoldAddSub32(plan.const_val[inst.src1])) {
          chosen = FoldSlot::SRC1;
        }
        break;

      case IrOp::SUB_W:
        if (is_single_const(inst.src2) && CanFoldAddSub32(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        }
        break;

      case IrOp::SHL:
      case IrOp::SHR_U:
      case IrOp::SHR_S:
      case IrOp::SHL_W:
      case IrOp::SHR_UW:
      case IrOp::SHR_SW:
      case IrOp::ROL:
      case IrOp::ROR:
      case IrOp::ROL_W:
      case IrOp::ROR_W:
        if (is_single_const(inst.src2)) {
          chosen = FoldSlot::SRC2;
        }
        break;

      case IrOp::AND:
      case IrOp::OR:
      case IrOp::XOR:
        if (is_single_const(inst.src2) && IsArm64LogicalImm64(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        } else if (is_single_const(inst.src1) && IsArm64LogicalImm64(plan.const_val[inst.src1])) {
          chosen = FoldSlot::SRC1;
        }
        break;

      case IrOp::SET_COND:
      case IrOp::BRANCH_COND:
        if (is_single_const(inst.src2) && CanFoldCmp64(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        } else if (is_single_const(inst.src1) && CanFoldCmp64(plan.const_val[inst.src1])) {
          chosen = FoldSlot::SRC1;
        }
        break;

      default:
        break;
    }

    plan.fold_slot[i] = chosen;
    if (chosen == FoldSlot::SRC1) {
      ++folded_use_count[inst.src1];
    } else if (chosen == FoldSlot::SRC2) {
      ++folded_use_count[inst.src2];
    }
  }

  // Pass 2b: fuse adjacent single-use `SHL(x, 1..3)` + `ADD(shl_dst, y)` into
  // a single ARM64 `add d, y, x, lsl #k` instruction (`Zba` `sh{1,2,3}add` and
  // scaled array indexing). Adjacency (`i + 1`) and non-branch-target guarantee
  // `x`'s `RegAlloc` register remains untouched between `i` and `i + 1`.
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
    if (shl_inst.dst == kInvalidTemp || use_count[shl_inst.dst] != 1U ||
        is_single_const(shl_inst.src1)) {
      continue;
    }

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

  // Elide a `CONST_I64` temp iff EVERY use in the block is folded into an
  // immediate slot, ensuring `RegAlloc` skips allocating a register or spill.
  for (IrTemp t = 0; t < block.temp_count; ++t) {
    if (plan.is_const[t] != 0U && use_count[t] > 0U && folded_use_count[t] == use_count[t]) {
      plan.elided_temps[t] = 1U;
    }
  }
}

}  // namespace prism::arm64_detail
