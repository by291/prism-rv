// =============================================================================
// frontend/trans_rvb.cpp — RV64 Bitmanip (`Zba`/`Zbb`/`Zbc`/`Zbs`) IR Translator
// =============================================================================
//
// Translates all 43 ratified RV64 Bitmanip instructions into pure, side-effect-
// free flat IR:
//   - `Zba` (address generation): composed from `ZEXT32`, `SHL`, and `ADD` so
//     `IrOptimizer` folds constants automatically and ARM64/`x86_64` folding
//     passes fuse `ADD(SHL(x, 1..3), y)` into single shifted-add / `lea` ops.
//   - `Zbs` (single-bit ops): immediate forms (`BSETI`/`BCLRI`/`BINVI`) emit
//     exact 64-bit masks (`1ULL << k` / `~(1ULL << k)`) that natively encode as
//     ARM64 logical immediates; register forms compose cleanly via `SHL`/`ANDN`.
//   - `Zbb` / `Zbc`: emit first-class pure ALU `IrOp`s lowered natively by both
//     JIT backends and evaluated in `EvalIrAlu` for constant folding & IR interp.
// =============================================================================

#include <cstdint>

#include "core/trap.hpp"
#include "frontend/trans_context.hpp"

namespace prism {

TransStatus TranslateRvb(TransContext& ctx, const DecodedInst& inst) {
  // All 43 RV64 Bitmanip instructions are pure integer GPR ops with zero trap
  // or architectural side effects, so writes to `x0` are dropped cleanly.
  if (inst.rd == 0U) {
    return TransStatus::CONTINUE;
  }

  IrBuilder& ir = ctx.ir;
  const IrTemp lhs = ir.EmitReadGpr(inst.rs1);

  auto emit_zba_shadd = [&](uint64_t shift, bool zero_ext_word) -> TransStatus {
    const IrTemp base = zero_ext_word ? ir.EmitAlu(IrOp::ZEXT32, lhs) : lhs;
    // Read `rs2` BEFORE emitting `SHL` so `SHL` and `ADD` remain immediately
    // adjacent in the IR stream, unlocking single-instruction ARM64
    // `add d, y, x, lsl #k` and `x86_64` `lea d, [y + x*scale]` fusion.
    const IrTemp rhs = ir.EmitReadGpr(inst.rs2);
    const IrTemp scaled = (shift == 0ULL) ? base : ir.EmitAlu(IrOp::SHL, base, ir.EmitConst(shift));
    ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::ADD, scaled, rhs));
    return TransStatus::CONTINUE;
  };

  auto emit_binary = [&](IrOp op) -> TransStatus {
    const IrTemp rhs = ir.EmitReadGpr(inst.rs2);
    ir.EmitWriteGpr(inst.rd, ir.EmitAlu(op, lhs, rhs));
    return TransStatus::CONTINUE;
  };

  auto emit_unary = [&](IrOp op) -> TransStatus {
    ir.EmitWriteGpr(inst.rd, ir.EmitAlu(op, lhs));
    return TransStatus::CONTINUE;
  };

  switch (inst.op) {
    // -------------------------------------------------------------------------
    // Zba: Address Generation (8 instructions)
    // -------------------------------------------------------------------------
    case RvOpcode::ADD_UW:
      return emit_zba_shadd(0ULL, /*zero_ext_word=*/true);
    case RvOpcode::SH1ADD:
      return emit_zba_shadd(1ULL, /*zero_ext_word=*/false);
    case RvOpcode::SH1ADD_UW:
      return emit_zba_shadd(1ULL, /*zero_ext_word=*/true);
    case RvOpcode::SH2ADD:
      return emit_zba_shadd(2ULL, /*zero_ext_word=*/false);
    case RvOpcode::SH2ADD_UW:
      return emit_zba_shadd(2ULL, /*zero_ext_word=*/true);
    case RvOpcode::SH3ADD:
      return emit_zba_shadd(3ULL, /*zero_ext_word=*/false);
    case RvOpcode::SH3ADD_UW:
      return emit_zba_shadd(3ULL, /*zero_ext_word=*/true);
    case RvOpcode::SLLI_UW: {
      const IrTemp zext = ir.EmitAlu(IrOp::ZEXT32, lhs);
      const IrTemp shamt = ir.EmitConst(static_cast<uint64_t>(inst.imm) & 63ULL);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::SHL, zext, shamt));
      return TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Zbb: Basic Bit Manipulation (24 instructions)
    // -------------------------------------------------------------------------
    case RvOpcode::ANDN:
      return emit_binary(IrOp::ANDN);
    case RvOpcode::ORN:
      return emit_binary(IrOp::ORN);
    case RvOpcode::XNOR:
      return emit_binary(IrOp::XNOR);

    case RvOpcode::CLZ:
      return emit_unary(IrOp::CLZ);
    case RvOpcode::CTZ:
      return emit_unary(IrOp::CTZ);
    case RvOpcode::CPOP:
      return emit_unary(IrOp::CPOP);
    case RvOpcode::CLZW:
      return emit_unary(IrOp::CLZ_W);
    case RvOpcode::CTZW:
      return emit_unary(IrOp::CTZ_W);
    case RvOpcode::CPOPW:
      return emit_unary(IrOp::CPOP_W);

    case RvOpcode::MIN:
      return emit_binary(IrOp::MIN);
    case RvOpcode::MINU:
      return emit_binary(IrOp::MIN_U);
    case RvOpcode::MAX:
      return emit_binary(IrOp::MAX);
    case RvOpcode::MAXU:
      return emit_binary(IrOp::MAX_U);

    case RvOpcode::SEXT_B:
      return emit_unary(IrOp::SEXT8);
    case RvOpcode::SEXT_H:
      return emit_unary(IrOp::SEXT16);
    case RvOpcode::ZEXT_H:
      return emit_unary(IrOp::ZEXT16);

    case RvOpcode::ROL:
      return emit_binary(IrOp::ROL);
    case RvOpcode::ROR:
      return emit_binary(IrOp::ROR);
    case RvOpcode::RORI: {
      const IrTemp shamt = ir.EmitConst(static_cast<uint64_t>(inst.imm) & 63ULL);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::ROR, lhs, shamt));
      return TransStatus::CONTINUE;
    }
    case RvOpcode::ROLW:
      return emit_binary(IrOp::ROL_W);
    case RvOpcode::RORW:
      return emit_binary(IrOp::ROR_W);
    case RvOpcode::RORIW: {
      const IrTemp shamt = ir.EmitConst(static_cast<uint64_t>(inst.imm) & 31ULL);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::ROR_W, lhs, shamt));
      return TransStatus::CONTINUE;
    }

    case RvOpcode::ORC_B:
      return emit_unary(IrOp::ORC_B);
    case RvOpcode::REV8:
      return emit_unary(IrOp::REV8);

    // -------------------------------------------------------------------------
    // Zbc: Carry-Less Multiplication (3 instructions)
    // -------------------------------------------------------------------------
    case RvOpcode::CLMUL:
      return emit_binary(IrOp::CLMUL);
    case RvOpcode::CLMULR:
      return emit_binary(IrOp::CLMUL_R);
    case RvOpcode::CLMULH:
      return emit_binary(IrOp::CLMUL_H);

    // -------------------------------------------------------------------------
    // Zbs: Single-Bit Instructions (8 instructions)
    // -------------------------------------------------------------------------
    case RvOpcode::BSET: {
      const IrTemp bit_idx = ir.EmitReadGpr(inst.rs2);
      const IrTemp mask = ir.EmitAlu(IrOp::SHL, ir.EmitConst(1ULL), bit_idx);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::OR, lhs, mask));
      return TransStatus::CONTINUE;
    }
    case RvOpcode::BSETI: {
      const uint64_t mask = uint64_t{1} << (static_cast<uint64_t>(inst.imm) & 63ULL);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::OR, lhs, ir.EmitConst(mask)));
      return TransStatus::CONTINUE;
    }
    case RvOpcode::BCLR: {
      const IrTemp bit_idx = ir.EmitReadGpr(inst.rs2);
      const IrTemp mask = ir.EmitAlu(IrOp::SHL, ir.EmitConst(1ULL), bit_idx);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::ANDN, lhs, mask));
      return TransStatus::CONTINUE;
    }
    case RvOpcode::BCLRI: {
      // Every inverted single-bit mask `~(1ULL << k)` is natively encodable as
      // an ARM64 logical immediate (`and d, a1, #~(1<<k)` in 1 instruction).
      const uint64_t mask = ~(uint64_t{1} << (static_cast<uint64_t>(inst.imm) & 63ULL));
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::AND, lhs, ir.EmitConst(mask)));
      return TransStatus::CONTINUE;
    }
    case RvOpcode::BINV: {
      const IrTemp bit_idx = ir.EmitReadGpr(inst.rs2);
      const IrTemp mask = ir.EmitAlu(IrOp::SHL, ir.EmitConst(1ULL), bit_idx);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::XOR, lhs, mask));
      return TransStatus::CONTINUE;
    }
    case RvOpcode::BINVI: {
      const uint64_t mask = uint64_t{1} << (static_cast<uint64_t>(inst.imm) & 63ULL);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::XOR, lhs, ir.EmitConst(mask)));
      return TransStatus::CONTINUE;
    }
    case RvOpcode::BEXT: {
      const IrTemp bit_idx = ir.EmitReadGpr(inst.rs2);
      const IrTemp shifted = ir.EmitAlu(IrOp::SHR_U, lhs, bit_idx);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::AND, shifted, ir.EmitConst(1ULL)));
      return TransStatus::CONTINUE;
    }
    case RvOpcode::BEXTI: {
      const IrTemp shamt = ir.EmitConst(static_cast<uint64_t>(inst.imm) & 63ULL);
      const IrTemp shifted = ir.EmitAlu(IrOp::SHR_U, lhs, shamt);
      ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::AND, shifted, ir.EmitConst(1ULL)));
      return TransStatus::CONTINUE;
    }

    default:
      return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
  }
}

}  // namespace prism
