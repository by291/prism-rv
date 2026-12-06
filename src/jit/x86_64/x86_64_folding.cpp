// =============================================================================
// jit/x86_64/x86_64_folding.cpp — x86_64 Immediate Folding & Branch Targets
// =============================================================================
//
// Pre-scans a flat `IrBlock` once before register allocation to:
//   1. Count uses of every strict-SSA `CONST_I64` temporary.
//   2. Pick at most one x86_64-encodable immediate operand (`FoldSlot::SRC1` or
//      `FoldSlot::SRC2`) for 64-bit/32-bit ALU, shift, and compare ops.
//   3. Mark any `CONST_I64` whose uses are 100% folded as elided so `RegAlloc`
//      allocates zero registers or spill slots for it (and automatically skips
//      `RCX` clobber exclusion on immediate shifts!).
//   4. Record every `BRANCH_COND` destination index so `EmitInst` binds only
//      real join labels and conservatively clears `LiveFlags` at join points.
// =============================================================================

#include "jit/x86_64/x86_64_emitter.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace prism::x86_64_detail {

bool IsX86_64Imm32(uint64_t val) noexcept {
  const int64_t sval = static_cast<int64_t>(val);
  return sval >= std::numeric_limits<int32_t>::min() && sval <= std::numeric_limits<int32_t>::max();
}

void AnalyzeX86_64Folding(const IrBlock& block, X86_64FoldingPlan& plan) {
  plan.elided_temps.assign(block.temp_count, 0U);
  plan.is_const.assign(block.temp_count, 0U);
  plan.const_val.resize(block.temp_count);
  plan.fold_slot.assign(block.insts.size(), FoldSlot::NONE);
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
  // `BRANCH_COND` destination index so `LiveFlags` clears at join points.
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
  // count how many uses of each constant are satisfied inline.
  plan.folded_use_count.assign(block.temp_count, 0U);
  auto& folded_use_count = plan.folded_use_count;

  auto is_const = [&](IrTemp t) -> bool {
    return t != kInvalidTemp && t < block.temp_count && plan.is_const[t] != 0U;
  };

  for (size_t i = 0; i < block.insts.size(); ++i) {
    const IrInst& inst = block.insts[i];
    FoldSlot chosen = FoldSlot::NONE;

    const bool c1 = is_const(inst.src1);
    const bool c2 = is_const(inst.src2);

    switch (inst.op) {
      case IrOp::ADD:
      case IrOp::AND:
      case IrOp::OR:
      case IrOp::XOR:
        if (c2 && IsX86_64Imm32(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        } else if (c1 && IsX86_64Imm32(plan.const_val[inst.src1])) {
          chosen = FoldSlot::SRC1;
        }
        break;

      case IrOp::SUB:
        if (c2 && IsX86_64Imm32(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        }
        break;

      case IrOp::ADD_W:
        // Any 32-bit constant fits in a 32-bit `add r32, imm32`.
        if (c2) {
          chosen = FoldSlot::SRC2;
        } else if (c1) {
          chosen = FoldSlot::SRC1;
        }
        break;

      case IrOp::SUB_W:
        if (c2) {
          chosen = FoldSlot::SRC2;
        }
        break;

      case IrOp::SHL:
      case IrOp::SHR_U:
      case IrOp::SHR_S:
      case IrOp::SHL_W:
      case IrOp::SHR_UW:
      case IrOp::SHR_SW:
        // Immediate shifts always encode into `shl/shr/sar reg, imm8` without
        // needing `CL` (`RCX`).
        if (c2) {
          chosen = FoldSlot::SRC2;
        }
        break;

      case IrOp::SET_COND:
      case IrOp::BRANCH_COND:
        // Prefer folding `0` first so `BRANCH_COND(EQ/NE, dst, 0)` unlocks
        // `LiveFlags` reuse and `test reg, reg`.
        if (c2 && plan.const_val[inst.src2] == 0ULL) {
          chosen = FoldSlot::SRC2;
        } else if (c1 && plan.const_val[inst.src1] == 0ULL) {
          chosen = FoldSlot::SRC1;
        } else if (c2 && IsX86_64Imm32(plan.const_val[inst.src2])) {
          chosen = FoldSlot::SRC2;
        } else if (c1 && IsX86_64Imm32(plan.const_val[inst.src1])) {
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

  // Pass 3: elide every `CONST_I64` whose uses are 100% folded (plus dead
  // unused constants) so `RegAlloc` skips allocating a register or spill slot.
  for (IrTemp t = 0; t < block.temp_count; ++t) {
    if (plan.is_const[t] != 0U && folded_use_count[t] == use_count[t]) {
      plan.elided_temps[t] = 1U;
    }
  }
}

}  // namespace prism::x86_64_detail
