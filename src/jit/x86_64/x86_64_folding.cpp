// =============================================================================
// jit/x86_64/x86_64_folding.cpp — x86_64 Immediate-Folding Policy
// =============================================================================
//
// Supplies x86_64 immediate-encodability predicates to the shared
// `AnalyzeFolding` pass (`src/jit/folding.cpp`):
//   - Sign-extended 32-bit immediates (`IsX86_64Imm32`) for 64-bit ALU/cmp ops.
//   - Any 32-bit constant for 32-bit `ADD_W`/`SUB_W` (`add/sub r32, imm32`).
//   - `imm8` shift/rotate counts on `src2` (avoiding `CL`/`RCX` staging).
//   - Zero-first preference on `SET_COND`/`BRANCH_COND` to unlock `test reg, reg`
//     and `LiveFlags` reuse.
// =============================================================================

#include "jit/x86_64/x86_64_emitter.hpp"

#include <cstdint>
#include <limits>

namespace prism::x86_64_detail {

bool IsX86_64Imm32(uint64_t val) noexcept {
  // 64-bit x86_64 ALU and `cmp` instructions sign-extend a 32-bit immediate to
  // 64 bits (`INT32_MIN..INT32_MAX`).
  const int64_t sval = static_cast<int64_t>(val);
  return sval >= std::numeric_limits<int32_t>::min() && sval <= std::numeric_limits<int32_t>::max();
}

namespace {

FoldSlot SelectX86_64ImmFold(const IrInst& inst, bool s1_const, uint64_t s1_val, bool s2_const,
                             uint64_t s2_val) noexcept {
  switch (inst.op) {
    case IrOp::ADD:
    case IrOp::AND:
    case IrOp::OR:
    case IrOp::XOR:
      if (s2_const && IsX86_64Imm32(s2_val)) {
        return FoldSlot::SRC2;
      }
      if (s1_const && IsX86_64Imm32(s1_val)) {
        return FoldSlot::SRC1;
      }
      return FoldSlot::NONE;

    case IrOp::SUB:
      return (s2_const && IsX86_64Imm32(s2_val)) ? FoldSlot::SRC2 : FoldSlot::NONE;

    case IrOp::ADD_W:
      // Any 32-bit constant fits in a 32-bit `add r32, imm32`.
      if (s2_const) {
        return FoldSlot::SRC2;
      }
      if (s1_const) {
        return FoldSlot::SRC1;
      }
      return FoldSlot::NONE;

    case IrOp::SUB_W:
      // Any 32-bit constant fits in a 32-bit `sub r32, imm32`.
      return s2_const ? FoldSlot::SRC2 : FoldSlot::NONE;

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
      // Immediate shifts and rotates encode into `shl/shr/sar/rol/ror reg, imm8`
      // without needing `CL` (`RCX`).
      return s2_const ? FoldSlot::SRC2 : FoldSlot::NONE;

    case IrOp::SET_COND:
    case IrOp::BRANCH_COND:
      // Prefer folding `0` first so `BRANCH_COND(EQ/NE, dst, 0)` unlocks
      // `LiveFlags` reuse and shorter `test reg, reg`.
      if (s2_const && s2_val == 0ULL) {
        return FoldSlot::SRC2;
      }
      if (s1_const && s1_val == 0ULL) {
        return FoldSlot::SRC1;
      }
      if (s2_const && IsX86_64Imm32(s2_val)) {
        return FoldSlot::SRC2;
      }
      if (s1_const && IsX86_64Imm32(s1_val)) {
        return FoldSlot::SRC1;
      }
      return FoldSlot::NONE;

    default:
      return FoldSlot::NONE;
  }
}

constexpr FoldingPolicy kX86_64FoldingPolicy{&SelectX86_64ImmFold};

}  // namespace

void AnalyzeX86_64Folding(const IrBlock& block, X86_64FoldingPlan& plan) {
  AnalyzeFolding(block, kX86_64FoldingPolicy, plan);
}

}  // namespace prism::x86_64_detail
