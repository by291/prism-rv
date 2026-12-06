// =============================================================================
// frontend/trans_rvd.cpp — RV64D Double-Precision Floating-Point IR Translator
// =============================================================================
//
// Translates all 32 RV64D instructions (plus compressed `C.FLD`/`C.FSD`/
// `C.FLDSP`/`C.FSDSP` expanded to canonical `FLD`/`FSD` by `RvcDecoder`) into
// flat IR:
//   - Native IR / ARM64 lowering (zero helper calls in `FS == Dirty` steady
//     state): `FLD`, `FSD`, `FMV.X.D`, `FMV.D.X`, `FSGNJ.D`, `FSGNJN.D`,
//     `FSGNJX.D`.
//   - Berkeley SoftFloat-3 C-ABI helpers (`fp_arith`, `fp_fma`, `fp_cmp`,
//     `fp_cvt`): double-precision arithmetic, 4 FMAs, `FMIN.D`/`FMAX.D`,
//     `FEQ.D`/`FLT.D`/`FLE.D`/`FCLASS.D`, integer <-> double conversions, and
//     `FCVT.S.D` / `FCVT.D.S`.
//
// ARCHITECTURAL INVARIANTS:
// 1. `mstatus.FS == Off` (`ctx.fs_state == 0`) traps `IllegalInstruction` at
//    translate time for EVERY RV64D instruction (including `C.FLD`/`C.FSD`).
// 2. Rounding mode validation (`rm ∈ {5, 6}` or `rm == 7 && ctx.frm_invalid`)
//    traps `IllegalInstruction` at translate time.
// 3. When `ctx.fs_state == 1` (`Initial`/`Clean`), native FPR-writing ops emit
//    `fp_mark_dirty` AFTER any potentially faulting `GUEST_LOAD` followed by
//    `EmitSerializedExit` (using `inst.len`, which is `2` for `C.FLD`/`C.FLDSP`
//    and `4` for 32-bit encodings!).
// =============================================================================

#include <cstdint>

#include "core/runtime_helpers.hpp"
#include "core/trap.hpp"
#include "frontend/trans_context.hpp"
#include "frontend/trans_fp_common.hpp"
#include "ir/ir_op.hpp"

namespace prism {
namespace {

constexpr uint64_t kSignMaskF64 = 0x8000'0000'0000'0000ULL;
constexpr uint64_t kMagMaskF64 = 0x7FFF'FFFF'FFFF'FFFFULL;

}  // namespace

TransStatus TranslateRvd(TransContext& ctx, const DecodedInst& inst) {
  if (ctx.fs_state == 0U) {
    return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
  }

  IrBuilder& ir = ctx.ir;

  switch (inst.op) {
    // ---------------------------------------------------------------------
    // Native 64-Bit FP Loads, Stores, Moves, and Sign-Injection
    // ---------------------------------------------------------------------
    case RvOpcode::FLD: {
      const IrTemp addr = EmitFpEffectiveAddr(ir, inst);
      const IrTemp raw64 = ir.EmitGuestLoad(MemWidth::U64, addr);
      ir.EmitWriteFpr(inst.rd, raw64);
      return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/true);
    }

    case RvOpcode::FSD: {
      const IrTemp addr = EmitFpEffectiveAddr(ir, inst);
      const IrTemp val = ir.EmitReadFpr(inst.rs2);
      ir.EmitGuestStore(MemWidth::U64, addr, val);
      return TransStatus::CONTINUE;
    }

    case RvOpcode::FMV_X_D: {
      // `FMV.X.D` transfers raw 64 bits and never raises flags or dirties `FS`,
      // so `rd == x0` is a complete no-op.
      if (inst.rd == 0U) {
        return TransStatus::CONTINUE;
      }
      ir.EmitWriteGpr(inst.rd, ir.EmitReadFpr(inst.rs1));
      return TransStatus::CONTINUE;
    }

    case RvOpcode::FMV_D_X: {
      ir.EmitWriteFpr(inst.rd, ir.EmitReadGpr(inst.rs1));
      return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/true);
    }

    case RvOpcode::FSGNJ_D:
    case RvOpcode::FSGNJN_D:
    case RvOpcode::FSGNJX_D: {
      const IrTemp a = ir.EmitReadFpr(inst.rs1);
      const IrTemp b = (inst.rs2 == inst.rs1) ? a : ir.EmitReadFpr(inst.rs2);
      const IrTemp sgn_b = ir.EmitAlu(IrOp::AND, b, ir.EmitConst(kSignMaskF64));

      IrTemp res = kInvalidTemp;
      if (inst.op == RvOpcode::FSGNJ_D) {
        const IrTemp mag = ir.EmitAlu(IrOp::AND, a, ir.EmitConst(kMagMaskF64));
        res = ir.EmitAlu(IrOp::OR, mag, sgn_b);
      } else if (inst.op == RvOpcode::FSGNJN_D) {
        const IrTemp mag = ir.EmitAlu(IrOp::AND, a, ir.EmitConst(kMagMaskF64));
        const IrTemp inv_sgn = ir.EmitAlu(IrOp::XOR, sgn_b, ir.EmitConst(kSignMaskF64));
        res = ir.EmitAlu(IrOp::OR, mag, inv_sgn);
      } else {
        res = ir.EmitAlu(IrOp::XOR, a, sgn_b);
      }

      ir.EmitWriteFpr(inst.rd, res);
      return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/true);
    }

    // ---------------------------------------------------------------------
    // SoftFloat-3 Backed Arithmetic, FMA, Min/Max, Comparisons & Converts
    // ---------------------------------------------------------------------
    case RvOpcode::FMADD_D:
      return EmitFpFma(ctx, inst, FpFmaOp::MADD, /*is_double=*/true);
    case RvOpcode::FMSUB_D:
      return EmitFpFma(ctx, inst, FpFmaOp::MSUB, /*is_double=*/true);
    case RvOpcode::FNMSUB_D:
      return EmitFpFma(ctx, inst, FpFmaOp::NMSUB, /*is_double=*/true);
    case RvOpcode::FNMADD_D:
      return EmitFpFma(ctx, inst, FpFmaOp::NMADD, /*is_double=*/true);

    case RvOpcode::FADD_D:
      return EmitFpArith(ctx, inst, FpArithOp::ADD, /*is_double=*/true, /*has_rm=*/true,
                         /*unary=*/false);
    case RvOpcode::FSUB_D:
      return EmitFpArith(ctx, inst, FpArithOp::SUB, /*is_double=*/true, /*has_rm=*/true,
                         /*unary=*/false);
    case RvOpcode::FMUL_D:
      return EmitFpArith(ctx, inst, FpArithOp::MUL, /*is_double=*/true, /*has_rm=*/true,
                         /*unary=*/false);
    case RvOpcode::FDIV_D:
      return EmitFpArith(ctx, inst, FpArithOp::DIV, /*is_double=*/true, /*has_rm=*/true,
                         /*unary=*/false);
    case RvOpcode::FSQRT_D:
      return EmitFpArith(ctx, inst, FpArithOp::SQRT, /*is_double=*/true, /*has_rm=*/true,
                         /*unary=*/true);
    case RvOpcode::FMIN_D:
      return EmitFpArith(ctx, inst, FpArithOp::MIN, /*is_double=*/true, /*has_rm=*/false,
                         /*unary=*/false);
    case RvOpcode::FMAX_D:
      return EmitFpArith(ctx, inst, FpArithOp::MAX, /*is_double=*/true, /*has_rm=*/false,
                         /*unary=*/false);

    case RvOpcode::FEQ_D:
      return EmitFpCmp(ctx, inst, FpCmpOp::EQ, /*is_double=*/true, /*unary=*/false);
    case RvOpcode::FLT_D:
      return EmitFpCmp(ctx, inst, FpCmpOp::LT, /*is_double=*/true, /*unary=*/false);
    case RvOpcode::FLE_D:
      return EmitFpCmp(ctx, inst, FpCmpOp::LE, /*is_double=*/true, /*unary=*/false);
    case RvOpcode::FCLASS_D:
      return EmitFpCmp(ctx, inst, FpCmpOp::CLASS, /*is_double=*/true, /*unary=*/true);

    case RvOpcode::FCVT_S_D:
      return EmitFpCvt(ctx, inst, FpCvtOp::S_D, /*is_double=*/true, /*src_is_fpr=*/true,
                       /*dst_is_fpr=*/true);
    case RvOpcode::FCVT_D_S:
      return EmitFpCvt(ctx, inst, FpCvtOp::D_S, /*is_double=*/true, /*src_is_fpr=*/true,
                       /*dst_is_fpr=*/true);

    case RvOpcode::FCVT_W_D:
      return EmitFpCvt(ctx, inst, FpCvtOp::W_D, /*is_double=*/true, /*src_is_fpr=*/true,
                       /*dst_is_fpr=*/false);
    case RvOpcode::FCVT_WU_D:
      return EmitFpCvt(ctx, inst, FpCvtOp::WU_D, /*is_double=*/true, /*src_is_fpr=*/true,
                       /*dst_is_fpr=*/false);
    case RvOpcode::FCVT_L_D:
      return EmitFpCvt(ctx, inst, FpCvtOp::L_D, /*is_double=*/true, /*src_is_fpr=*/true,
                       /*dst_is_fpr=*/false);
    case RvOpcode::FCVT_LU_D:
      return EmitFpCvt(ctx, inst, FpCvtOp::LU_D, /*is_double=*/true, /*src_is_fpr=*/true,
                       /*dst_is_fpr=*/false);

    case RvOpcode::FCVT_D_W:
      return EmitFpCvt(ctx, inst, FpCvtOp::D_W, /*is_double=*/true, /*src_is_fpr=*/false,
                       /*dst_is_fpr=*/true);
    case RvOpcode::FCVT_D_WU:
      return EmitFpCvt(ctx, inst, FpCvtOp::D_WU, /*is_double=*/true, /*src_is_fpr=*/false,
                       /*dst_is_fpr=*/true);
    case RvOpcode::FCVT_D_L:
      return EmitFpCvt(ctx, inst, FpCvtOp::D_L, /*is_double=*/true, /*src_is_fpr=*/false,
                       /*dst_is_fpr=*/true);
    case RvOpcode::FCVT_D_LU:
      return EmitFpCvt(ctx, inst, FpCvtOp::D_LU, /*is_double=*/true, /*src_is_fpr=*/false,
                       /*dst_is_fpr=*/true);

    default:
      return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
  }
}

}  // namespace prism
