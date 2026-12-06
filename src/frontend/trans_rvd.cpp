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
#include "ir/ir_op.hpp"

namespace prism {
namespace {

constexpr uint64_t kSignMaskF64 = 0x8000'0000'0000'0000ULL;
constexpr uint64_t kMagMaskF64 = 0x7FFF'FFFF'FFFF'FFFFULL;

bool IsInvalidRm(uint8_t rm, bool frm_invalid) noexcept {
    return (rm == 5U) || (rm == 6U) || (rm == 7U && frm_invalid);
}

TransStatus FinishFprWrite(TransContext& ctx, const DecodedInst& inst, bool emit_mark_dirty_call) {
    if (ctx.fs_state != 1U) {
        return TransStatus::CONTINUE;
    }

    if (emit_mark_dirty_call) {
        (void)ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_mark_dirty), {}, false);
    }

    return EmitSerializedExit(ctx, inst.len);
}

TransStatus EmitFpArithD(TransContext& ctx, const DecodedInst& inst, FpArithOp op, bool has_rm,
                         bool unary) {
    if (has_rm && IsInvalidRm(inst.rm, ctx.frm_invalid)) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    const uint8_t rm = has_rm ? inst.rm : 0U;
    const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), true, rm));
    const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
    const IrTemp t_b = unary ? ctx.ir.EmitConst(0ULL) : ctx.ir.EmitReadFpr(inst.rs2);
    const IrTemp t_res = ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_arith),
                                               {t_arg, t_a, t_b}, true);
    ctx.ir.EmitWriteFpr(inst.rd, t_res);
    return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/false);
}

TransStatus EmitFpFmaD(TransContext& ctx, const DecodedInst& inst, FpFmaOp op) {
    if (IsInvalidRm(inst.rm, ctx.frm_invalid)) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), true, inst.rm));
    const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
    const IrTemp t_b = ctx.ir.EmitReadFpr(inst.rs2);
    const IrTemp t_c = ctx.ir.EmitReadFpr(inst.rs3);
    const IrTemp t_res = ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_fma),
                                               {t_arg, t_a, t_b, t_c}, true);
    ctx.ir.EmitWriteFpr(inst.rd, t_res);
    return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/false);
}

TransStatus EmitFpCmpD(TransContext& ctx, const DecodedInst& inst, FpCmpOp op, bool unary) {
    const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), true, 0U));
    const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
    const IrTemp t_b = unary ? ctx.ir.EmitConst(0ULL) : ctx.ir.EmitReadFpr(inst.rs2);
    const IrTemp t_res =
        ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_cmp), {t_arg, t_a, t_b}, true);
    ctx.ir.EmitWriteGpr(inst.rd, t_res);
    return TransStatus::CONTINUE;
}

TransStatus EmitFpCvtD(TransContext& ctx, const DecodedInst& inst, FpCvtOp op, bool src_is_fpr,
                       bool dst_is_fpr) {
    if (IsInvalidRm(inst.rm, ctx.frm_invalid)) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), true, inst.rm));
    const IrTemp t_src = src_is_fpr ? ctx.ir.EmitReadFpr(inst.rs1) : ctx.ir.EmitReadGpr(inst.rs1);
    const IrTemp t_res =
        ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_cvt), {t_arg, t_src}, true);

    if (dst_is_fpr) {
        ctx.ir.EmitWriteFpr(inst.rd, t_res);
        return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/false);
    }

    ctx.ir.EmitWriteGpr(inst.rd, t_res);
    return TransStatus::CONTINUE;
}

}  // namespace

TransStatus TranslateRvd(TransContext& ctx, const DecodedInst& inst) {
    if (ctx.fs_state == 0U) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    IrBuilder& ir = ctx.ir;

    switch (inst.op) {
        // ---------------------------------------------------------------------
        // Native 64-Bit FP Loads, Stores, Moves, and Sign-Injection
        // ---------------------------------------------------------------------
        case RvOpcode::FLD: {
            const IrTemp base = ir.EmitReadGpr(inst.rs1);
            const IrTemp addr =
                ir.EmitAlu(IrOp::ADD, base, ir.EmitConst(static_cast<uint64_t>(inst.imm)));
            const IrTemp raw64 = ir.EmitGuestLoad(MemWidth::U64, addr);
            ir.EmitWriteFpr(inst.rd, raw64);
            return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/true);
        }

        case RvOpcode::FSD: {
            const IrTemp base = ir.EmitReadGpr(inst.rs1);
            const IrTemp addr =
                ir.EmitAlu(IrOp::ADD, base, ir.EmitConst(static_cast<uint64_t>(inst.imm)));
            const IrTemp val = ir.EmitReadFpr(inst.rs2);
            ir.EmitGuestStore(MemWidth::U64, addr, val);
            return TransStatus::CONTINUE;
        }

        case RvOpcode::FMV_X_D: {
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
            return EmitFpFmaD(ctx, inst, FpFmaOp::MADD);
        case RvOpcode::FMSUB_D:
            return EmitFpFmaD(ctx, inst, FpFmaOp::MSUB);
        case RvOpcode::FNMSUB_D:
            return EmitFpFmaD(ctx, inst, FpFmaOp::NMSUB);
        case RvOpcode::FNMADD_D:
            return EmitFpFmaD(ctx, inst, FpFmaOp::NMADD);

        case RvOpcode::FADD_D:
            return EmitFpArithD(ctx, inst, FpArithOp::ADD, /*has_rm=*/true, /*unary=*/false);
        case RvOpcode::FSUB_D:
            return EmitFpArithD(ctx, inst, FpArithOp::SUB, /*has_rm=*/true, /*unary=*/false);
        case RvOpcode::FMUL_D:
            return EmitFpArithD(ctx, inst, FpArithOp::MUL, /*has_rm=*/true, /*unary=*/false);
        case RvOpcode::FDIV_D:
            return EmitFpArithD(ctx, inst, FpArithOp::DIV, /*has_rm=*/true, /*unary=*/false);
        case RvOpcode::FSQRT_D:
            return EmitFpArithD(ctx, inst, FpArithOp::SQRT, /*has_rm=*/true, /*unary=*/true);
        case RvOpcode::FMIN_D:
            return EmitFpArithD(ctx, inst, FpArithOp::MIN, /*has_rm=*/false, /*unary=*/false);
        case RvOpcode::FMAX_D:
            return EmitFpArithD(ctx, inst, FpArithOp::MAX, /*has_rm=*/false, /*unary=*/false);

        case RvOpcode::FEQ_D:
            return EmitFpCmpD(ctx, inst, FpCmpOp::EQ, /*unary=*/false);
        case RvOpcode::FLT_D:
            return EmitFpCmpD(ctx, inst, FpCmpOp::LT, /*unary=*/false);
        case RvOpcode::FLE_D:
            return EmitFpCmpD(ctx, inst, FpCmpOp::LE, /*unary=*/false);
        case RvOpcode::FCLASS_D:
            return EmitFpCmpD(ctx, inst, FpCmpOp::CLASS, /*unary=*/true);

        case RvOpcode::FCVT_S_D:
            return EmitFpCvtD(ctx, inst, FpCvtOp::S_D, /*src_is_fpr=*/true, /*dst_is_fpr=*/true);
        case RvOpcode::FCVT_D_S:
            return EmitFpCvtD(ctx, inst, FpCvtOp::D_S, /*src_is_fpr=*/true, /*dst_is_fpr=*/true);

        case RvOpcode::FCVT_W_D:
            return EmitFpCvtD(ctx, inst, FpCvtOp::W_D, /*src_is_fpr=*/true, /*dst_is_fpr=*/false);
        case RvOpcode::FCVT_WU_D:
            return EmitFpCvtD(ctx, inst, FpCvtOp::WU_D, /*src_is_fpr=*/true, /*dst_is_fpr=*/false);
        case RvOpcode::FCVT_L_D:
            return EmitFpCvtD(ctx, inst, FpCvtOp::L_D, /*src_is_fpr=*/true, /*dst_is_fpr=*/false);
        case RvOpcode::FCVT_LU_D:
            return EmitFpCvtD(ctx, inst, FpCvtOp::LU_D, /*src_is_fpr=*/true, /*dst_is_fpr=*/false);

        case RvOpcode::FCVT_D_W:
            return EmitFpCvtD(ctx, inst, FpCvtOp::D_W, /*src_is_fpr=*/false, /*dst_is_fpr=*/true);
        case RvOpcode::FCVT_D_WU:
            return EmitFpCvtD(ctx, inst, FpCvtOp::D_WU, /*src_is_fpr=*/false, /*dst_is_fpr=*/true);
        case RvOpcode::FCVT_D_L:
            return EmitFpCvtD(ctx, inst, FpCvtOp::D_L, /*src_is_fpr=*/false, /*dst_is_fpr=*/true);
        case RvOpcode::FCVT_D_LU:
            return EmitFpCvtD(ctx, inst, FpCvtOp::D_LU, /*src_is_fpr=*/false, /*dst_is_fpr=*/true);

        default:
            return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                                inst.raw);
    }
}

}  // namespace prism
