// =============================================================================
// frontend/trans_rvf.cpp — RV64F Single-Precision Floating-Point IR Translator
// =============================================================================
//
// Translates all 30 RV64F instructions into flat IR using a hybrid strategy:
//   - Native IR / ARM64 lowering (zero helper calls in `FS == Dirty` steady
//     state): `FLW`, `FSW`, `FMV.X.W`, `FMV.W.X`, `FSGNJ.S`, `FSGNJN.S`,
//     `FSGNJX.S` (with branchless 64-bit NaN-unboxing on `FSGNJ*.S`).
//   - Berkeley SoftFloat-3 C-ABI helpers (`fp_arith`, `fp_fma`, `fp_cmp`,
//     `fp_cvt`): all rounding, flag-producing, FMA, min/max, comparison,
//     classification, and conversion instructions.
//
// ARCHITECTURAL INVARIANTS:
// 1. `mstatus.FS == Off` (`ctx.fs_state == 0`) traps `IllegalInstruction` at
//    translate time for EVERY RV64F instruction (including loads/stores/moves).
// 2. Rounding mode validation (`rm ∈ {5, 6}` or `rm == 7 && ctx.frm_invalid`)
//    traps `IllegalInstruction` at translate time so SoftFloat helpers never
//    trap at runtime.
// 3. When `ctx.fs_state == 1` (`Initial`/`Clean`), native FPR-writing ops emit
//    `fp_mark_dirty` AFTER any potentially faulting `GUEST_LOAD` followed by
//    `EmitSerializedExit` so a faulting `FLW` never dirties `mstatus.FS` and
//    subsequent TBs immediately execute under `fs_state == 2 (Dirty)`.
// 4. Single-precision FPR writes always NaN-box bits [63:32] with `0xFFFFFFFF`;
//    `FSW` and `FMV.X.W` transfer raw low 32 bits without NaN-box checking per
//    RISC-V Unprivileged Spec §12.2.
// =============================================================================

#include <cstdint>

#include "core/runtime_helpers.hpp"
#include "core/trap.hpp"
#include "frontend/trans_context.hpp"
#include "ir/ir_op.hpp"

namespace prism {
namespace {

constexpr uint64_t kNanBoxPrefix = 0xFFFF'FFFF'0000'0000ULL;
constexpr uint64_t kCanonNanF32 = 0x0000'0000'7FC0'0000ULL;
constexpr uint64_t kSignMaskF32 = 0x0000'0000'8000'0000ULL;
constexpr uint64_t kMagMaskF32 = 0x0000'0000'7FFF'FFFFULL;

bool IsInvalidRm(uint8_t rm, bool frm_invalid) noexcept {
    return (rm == 5U) || (rm == 6U) || (rm == 7U && frm_invalid);
}

// Branchless 64-bit NaN-unboxing for single-precision operands (`FSGNJ*.S`):
// returns low 32 bits of `v` if `(v >> 32) == 0xFFFFFFFF`, else `0x7FC00000`.
IrTemp EmitUnboxF32(IrBuilder& ir, IrTemp v) {
    const IrTemp hi = ir.EmitAlu(IrOp::SHR_U, v, ir.EmitConst(32ULL));
    const IrTemp is_boxed = ir.EmitSetCond(CondCode::EQ, hi, ir.EmitConst(0xFFFF'FFFFULL));
    const IrTemp mask = ir.EmitAlu(IrOp::SUB, ir.EmitConst(0ULL), is_boxed);
    const IrTemp qnan = ir.EmitConst(kCanonNanF32);
    const IrTemp diff = ir.EmitAlu(IrOp::XOR, v, qnan);
    const IrTemp sel = ir.EmitAlu(IrOp::AND, diff, mask);
    return ir.EmitAlu(IrOp::XOR, qnan, sel);
}

// Finalizes an FPR-writing instruction under `fs_state == 1 (Initial/Clean)`:
// native ops invoke `fp_mark_dirty` explicitly before exiting the serialized TB,
// while SoftFloat helpers already marked `FS = Dirty` inside the helper itself.
TransStatus FinishFprWrite(TransContext& ctx, const DecodedInst& inst, bool emit_mark_dirty_call) {
    if (ctx.fs_state != 1U) {
        return TransStatus::CONTINUE;
    }

    if (emit_mark_dirty_call) {
        (void)ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_mark_dirty), {}, false);
    }

    return EmitSerializedExit(ctx, inst.len);
}

TransStatus EmitFpArithS(TransContext& ctx, const DecodedInst& inst, FpArithOp op, bool has_rm,
                         bool unary) {
    if (has_rm && IsInvalidRm(inst.rm, ctx.frm_invalid)) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    const uint8_t rm = has_rm ? inst.rm : 0U;
    const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), false, rm));
    const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
    const IrTemp t_b = unary ? ctx.ir.EmitConst(0ULL) : ctx.ir.EmitReadFpr(inst.rs2);
    const IrTemp t_res = ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_arith),
                                               {t_arg, t_a, t_b}, true);
    ctx.ir.EmitWriteFpr(inst.rd, t_res);
    return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/false);
}

TransStatus EmitFpFmaS(TransContext& ctx, const DecodedInst& inst, FpFmaOp op) {
    if (IsInvalidRm(inst.rm, ctx.frm_invalid)) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), false, inst.rm));
    const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
    const IrTemp t_b = ctx.ir.EmitReadFpr(inst.rs2);
    const IrTemp t_c = ctx.ir.EmitReadFpr(inst.rs3);
    const IrTemp t_res = ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_fma),
                                               {t_arg, t_a, t_b, t_c}, true);
    ctx.ir.EmitWriteFpr(inst.rd, t_res);
    return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/false);
}

TransStatus EmitFpCmpS(TransContext& ctx, const DecodedInst& inst, FpCmpOp op, bool unary) {
    const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), false, 0U));
    const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
    const IrTemp t_b = unary ? ctx.ir.EmitConst(0ULL) : ctx.ir.EmitReadFpr(inst.rs2);
    const IrTemp t_res =
        ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_cmp), {t_arg, t_a, t_b}, true);
    ctx.ir.EmitWriteGpr(inst.rd, t_res);
    return TransStatus::CONTINUE;
}

TransStatus EmitFpCvtS(TransContext& ctx, const DecodedInst& inst, FpCvtOp op, bool dst_is_fpr) {
    if (IsInvalidRm(inst.rm, ctx.frm_invalid)) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), false, inst.rm));
    const IrTemp t_src = dst_is_fpr ? ctx.ir.EmitReadGpr(inst.rs1) : ctx.ir.EmitReadFpr(inst.rs1);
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

TransStatus TranslateRvf(TransContext& ctx, const DecodedInst& inst) {
    // Per RISC-V Privileged Spec §3.1.6.6, every FP instruction traps when `mstatus.FS == Off`.
    if (ctx.fs_state == 0U) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    IrBuilder& ir = ctx.ir;

    switch (inst.op) {
        // ---------------------------------------------------------------------
        // Native FP Loads, Stores, Moves, and Sign-Injection (Zero Helper Calls)
        // ---------------------------------------------------------------------
        case RvOpcode::FLW: {
            const IrTemp base = ir.EmitReadGpr(inst.rs1);
            const IrTemp addr =
                ir.EmitAlu(IrOp::ADD, base, ir.EmitConst(static_cast<uint64_t>(inst.imm)));
            const IrTemp raw32 = ir.EmitGuestLoad(MemWidth::U32, addr);
            const IrTemp boxed = ir.EmitAlu(IrOp::OR, raw32, ir.EmitConst(kNanBoxPrefix));
            ir.EmitWriteFpr(inst.rd, boxed);
            return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/true);
        }

        case RvOpcode::FSW: {
            // `FSW` stores raw low 32 bits without NaN-box checking and never dirties `FS`.
            const IrTemp base = ir.EmitReadGpr(inst.rs1);
            const IrTemp addr =
                ir.EmitAlu(IrOp::ADD, base, ir.EmitConst(static_cast<uint64_t>(inst.imm)));
            const IrTemp val = ir.EmitReadFpr(inst.rs2);
            ir.EmitGuestStore(MemWidth::U32, addr, val);
            return TransStatus::CONTINUE;
        }

        case RvOpcode::FMV_X_W: {
            // `FMV.X.W` sign-extends raw low 32 bits without NaN-box checking and never dirties
            // `FS`.
            const IrTemp raw = ir.EmitReadFpr(inst.rs1);
            ir.EmitWriteGpr(inst.rd, ir.EmitAlu(IrOp::SEXT32, raw));
            return TransStatus::CONTINUE;
        }

        case RvOpcode::FMV_W_X: {
            const IrTemp raw32 = ir.EmitAlu(IrOp::ZEXT32, ir.EmitReadGpr(inst.rs1));
            const IrTemp boxed = ir.EmitAlu(IrOp::OR, raw32, ir.EmitConst(kNanBoxPrefix));
            ir.EmitWriteFpr(inst.rd, boxed);
            return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/true);
        }

        case RvOpcode::FSGNJ_S:
        case RvOpcode::FSGNJN_S:
        case RvOpcode::FSGNJX_S: {
            // Single-precision `FSGNJ*.S` checks NaN-boxing on both inputs and NaN-boxes output.
            // When `rs1 == rs2` (`FMV.S`/`FABS.S`/`FNEG.S`), unbox once to halve IR ops.
            const IrTemp ua = EmitUnboxF32(ir, ir.EmitReadFpr(inst.rs1));
            const IrTemp ub =
                (inst.rs2 == inst.rs1) ? ua : EmitUnboxF32(ir, ir.EmitReadFpr(inst.rs2));
            const IrTemp sgn_b = ir.EmitAlu(IrOp::AND, ub, ir.EmitConst(kSignMaskF32));

            IrTemp res32 = kInvalidTemp;
            if (inst.op == RvOpcode::FSGNJ_S) {
                const IrTemp mag = ir.EmitAlu(IrOp::AND, ua, ir.EmitConst(kMagMaskF32));
                res32 = ir.EmitAlu(IrOp::OR, mag, sgn_b);
            } else if (inst.op == RvOpcode::FSGNJN_S) {
                const IrTemp mag = ir.EmitAlu(IrOp::AND, ua, ir.EmitConst(kMagMaskF32));
                const IrTemp inv_sgn = ir.EmitAlu(IrOp::XOR, sgn_b, ir.EmitConst(kSignMaskF32));
                res32 = ir.EmitAlu(IrOp::OR, mag, inv_sgn);
            } else {
                const IrTemp a32 = ir.EmitAlu(IrOp::ZEXT32, ua);
                res32 = ir.EmitAlu(IrOp::XOR, a32, sgn_b);
            }

            const IrTemp boxed = ir.EmitAlu(IrOp::OR, res32, ir.EmitConst(kNanBoxPrefix));
            ir.EmitWriteFpr(inst.rd, boxed);
            return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/true);
        }

        // ---------------------------------------------------------------------
        // SoftFloat-3 Backed Arithmetic, FMA, Min/Max, Comparisons & Converts
        // ---------------------------------------------------------------------
        case RvOpcode::FMADD_S:
            return EmitFpFmaS(ctx, inst, FpFmaOp::MADD);
        case RvOpcode::FMSUB_S:
            return EmitFpFmaS(ctx, inst, FpFmaOp::MSUB);
        case RvOpcode::FNMSUB_S:
            return EmitFpFmaS(ctx, inst, FpFmaOp::NMSUB);
        case RvOpcode::FNMADD_S:
            return EmitFpFmaS(ctx, inst, FpFmaOp::NMADD);

        case RvOpcode::FADD_S:
            return EmitFpArithS(ctx, inst, FpArithOp::ADD, /*has_rm=*/true, /*unary=*/false);
        case RvOpcode::FSUB_S:
            return EmitFpArithS(ctx, inst, FpArithOp::SUB, /*has_rm=*/true, /*unary=*/false);
        case RvOpcode::FMUL_S:
            return EmitFpArithS(ctx, inst, FpArithOp::MUL, /*has_rm=*/true, /*unary=*/false);
        case RvOpcode::FDIV_S:
            return EmitFpArithS(ctx, inst, FpArithOp::DIV, /*has_rm=*/true, /*unary=*/false);
        case RvOpcode::FSQRT_S:
            return EmitFpArithS(ctx, inst, FpArithOp::SQRT, /*has_rm=*/true, /*unary=*/true);
        case RvOpcode::FMIN_S:
            return EmitFpArithS(ctx, inst, FpArithOp::MIN, /*has_rm=*/false, /*unary=*/false);
        case RvOpcode::FMAX_S:
            return EmitFpArithS(ctx, inst, FpArithOp::MAX, /*has_rm=*/false, /*unary=*/false);

        case RvOpcode::FEQ_S:
            return EmitFpCmpS(ctx, inst, FpCmpOp::EQ, /*unary=*/false);
        case RvOpcode::FLT_S:
            return EmitFpCmpS(ctx, inst, FpCmpOp::LT, /*unary=*/false);
        case RvOpcode::FLE_S:
            return EmitFpCmpS(ctx, inst, FpCmpOp::LE, /*unary=*/false);
        case RvOpcode::FCLASS_S:
            return EmitFpCmpS(ctx, inst, FpCmpOp::CLASS, /*unary=*/true);

        case RvOpcode::FCVT_W_S:
            return EmitFpCvtS(ctx, inst, FpCvtOp::W_S, /*dst_is_fpr=*/false);
        case RvOpcode::FCVT_WU_S:
            return EmitFpCvtS(ctx, inst, FpCvtOp::WU_S, /*dst_is_fpr=*/false);
        case RvOpcode::FCVT_L_S:
            return EmitFpCvtS(ctx, inst, FpCvtOp::L_S, /*dst_is_fpr=*/false);
        case RvOpcode::FCVT_LU_S:
            return EmitFpCvtS(ctx, inst, FpCvtOp::LU_S, /*dst_is_fpr=*/false);

        case RvOpcode::FCVT_S_W:
            return EmitFpCvtS(ctx, inst, FpCvtOp::S_W, /*dst_is_fpr=*/true);
        case RvOpcode::FCVT_S_WU:
            return EmitFpCvtS(ctx, inst, FpCvtOp::S_WU, /*dst_is_fpr=*/true);
        case RvOpcode::FCVT_S_L:
            return EmitFpCvtS(ctx, inst, FpCvtOp::S_L, /*dst_is_fpr=*/true);
        case RvOpcode::FCVT_S_LU:
            return EmitFpCvtS(ctx, inst, FpCvtOp::S_LU, /*dst_is_fpr=*/true);

        default:
            return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                                inst.raw);
    }
}

}  // namespace prism
