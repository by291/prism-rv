// =============================================================================
// jit/arm64/arm64_folding.cpp — ARM64 Immediate-Folding Policy
// =============================================================================
//
// Supplies ARM64 immediate-encodability predicates to the shared
// `AnalyzeFolding` pass (`src/jit/folding.cpp`):
//   - 12-bit unsigned (optionally `<< 12`) add/sub immediates (`IsArm64AddSubImm`)
//     and their negations (`add` <-> `sub`, `cmp` <-> `cmn`).
//   - 64-bit ARMv8 bitmask logical immediates (`IsArm64LogicalImm64`).
//   - 6-bit / 5-bit shift and rotate counts (always foldable on `src2`).
// =============================================================================

#include "jit/arm64/arm64_emitter.hpp"

#include <cstdint>

namespace prism::arm64_detail {

bool IsArm64AddSubImm(uint64_t val) noexcept {
  // ARM64 `ADD`/`SUB`/`CMP`/`CMN` accept an unsigned 12-bit immediate,
  // optionally shifted left by 12 bits (`0x000..0xFFF` or `0x001000..0xFFF000`).
  return asmjit::arm::Utils::isAddSubImm(val);
}

bool CanFoldAddSub64(uint64_t val) noexcept {
  // Either `add/sub x, #val` or the negated form `sub/add x, #-val` works
  // identically under modular 64-bit arithmetic.
  return IsArm64AddSubImm(val) || IsArm64AddSubImm(0ULL - val);
}

bool CanFoldAddSub32(uint64_t val) noexcept {
  // 32-bit `ADD_W`/`SUB_W` operate on the low 32 bits before sign-extending,
  // so test encodability on `uint32_t(val)` and its 32-bit two's complement.
  const uint32_t imm32 = static_cast<uint32_t>(val);
  const uint32_t neg32 = static_cast<uint32_t>(0U - imm32);
  return IsArm64AddSubImm(imm32) || IsArm64AddSubImm(neg32);
}

bool IsArm64LogicalImm64(uint64_t val) noexcept {
  // ARM64 `AND`/`ORR`/`EOR` accept repeating rotated contiguous bitmasks
  // (excluding all-zeros and all-ones).
  return asmjit::arm::Utils::isLogicalImm(val, 64);
}

bool CanFoldCmp64(uint64_t val) noexcept {
  // Both `cmp x, #val` (`val` encodable) and `cmn x, #-val` (`-val` encodable,
  // `val != 0`) produce identical N/Z/C/V flags to `cmp x, x_const`.
  return IsArm64AddSubImm(val) || IsArm64AddSubImm(0ULL - val);
}

namespace {

FoldSlot SelectArm64ImmFold(const IrInst& inst, bool s1_const, uint64_t s1_val, bool s2_const,
                            uint64_t s2_val) noexcept {
  switch (inst.op) {
    case IrOp::ADD:
      if (s2_const && CanFoldAddSub64(s2_val)) {
        return FoldSlot::SRC2;
      }
      if (s1_const && CanFoldAddSub64(s1_val)) {
        return FoldSlot::SRC1;
      }
      return FoldSlot::NONE;

    case IrOp::SUB:
      return (s2_const && CanFoldAddSub64(s2_val)) ? FoldSlot::SRC2 : FoldSlot::NONE;

    case IrOp::ADD_W:
      if (s2_const && CanFoldAddSub32(s2_val)) {
        return FoldSlot::SRC2;
      }
      if (s1_const && CanFoldAddSub32(s1_val)) {
        return FoldSlot::SRC1;
      }
      return FoldSlot::NONE;

    case IrOp::SUB_W:
      return (s2_const && CanFoldAddSub32(s2_val)) ? FoldSlot::SRC2 : FoldSlot::NONE;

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
      return s2_const ? FoldSlot::SRC2 : FoldSlot::NONE;

    case IrOp::AND:
    case IrOp::OR:
    case IrOp::XOR:
      if (s2_const && IsArm64LogicalImm64(s2_val)) {
        return FoldSlot::SRC2;
      }
      if (s1_const && IsArm64LogicalImm64(s1_val)) {
        return FoldSlot::SRC1;
      }
      return FoldSlot::NONE;

    case IrOp::SET_COND:
    case IrOp::BRANCH_COND:
      if (s2_const && CanFoldCmp64(s2_val)) {
        return FoldSlot::SRC2;
      }
      if (s1_const && CanFoldCmp64(s1_val)) {
        return FoldSlot::SRC1;
      }
      return FoldSlot::NONE;

    default:
      return FoldSlot::NONE;
  }
}

constexpr FoldingPolicy kArm64FoldingPolicy{&SelectArm64ImmFold};

}  // namespace

void AnalyzeArm64Folding(const IrBlock& block, Arm64FoldingPlan& plan) {
  AnalyzeFolding(block, kArm64FoldingPolicy, plan);
}

}  // namespace prism::arm64_detail
