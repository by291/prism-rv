#pragma once

// =============================================================================
// frontend/trans_fp_common.hpp — Shared RV64F/D Translator Helpers
// =============================================================================
//
// Centralizes the shared lowering logic used by both `trans_rvf.cpp` (RV64F)
// and `trans_rvd.cpp` (RV64D):
//   - Translate-time rounding-mode validation (`IsInvalidRm`).
//   - Effective address computation with `imm == 0` elision (`EmitFpEffectiveAddr`).
//   - `mstatus.FS` `Initial`/`Clean` -> `Dirty` serialization (`FinishFprWrite`).
//   - SoftFloat-3 helper emitters (`EmitFpArith`, `EmitFpFma`, `EmitFpCmp`,
//     `EmitFpCvt`) with `rd == x0` write elision and
//     `CallHelperEffect::PRESERVES_GPR` tagging so `IrOptimizer` keeps live
//     guest GPR caches warm across pure floating-point calls.
// =============================================================================

#include <cstdint>

#include "core/runtime_helpers.hpp"
#include "core/trap.hpp"
#include "frontend/trans_context.hpp"
#include "ir/ir_op.hpp"

namespace prism {

// Returns `true` when an instruction's 3-bit `rm` field is reserved (`5`, `6`)
// or selects dynamic `fcsr.frm` (`7`) while the TB's captured `frm_invalid`
// specialization flag indicates `fcsr.frm >= 5`.
inline bool IsInvalidRm(uint8_t rm, bool frm_invalid) noexcept {
  return (rm == 5U) || (rm == 6U) || (rm == 7U && frm_invalid);
}

// Emits effective address `gpr[rs1] + inst.imm` for FP loads and stores,
// returning `gpr[rs1]` directly when `inst.imm == 0` to avoid redundant `ADD`.
inline IrTemp EmitFpEffectiveAddr(IrBuilder& ir, const DecodedInst& inst) {
  const IrTemp base = ir.EmitReadGpr(inst.rs1);
  if (inst.imm == 0) {
    return base;
  }
  return ir.EmitAlu(IrOp::ADD, base, ir.EmitConst(static_cast<uint64_t>(inst.imm)));
}

// Finalizes an FPR-writing instruction under `fs_state == 1 (Initial/Clean)`:
// native ops invoke `fp_mark_dirty` explicitly AFTER any potentially faulting
// load before exiting the serialized TB, while SoftFloat helpers already marked
// `mstatus.FS = Dirty` inside the helper itself.
inline TransStatus FinishFprWrite(TransContext& ctx, const DecodedInst& inst,
                                  bool emit_mark_dirty_call) {
  if (ctx.fs_state != 1U) {
    return TransStatus::CONTINUE;
  }

  if (emit_mark_dirty_call) {
    (void)ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_mark_dirty), {}, false,
                                CallHelperEffect::PRESERVES_GPR);
  }

  return EmitSerializedExit(ctx, inst.len);
}

// Emits a single- or double-precision SoftFloat arithmetic / min-max / sqrt call.
inline TransStatus EmitFpArith(TransContext& ctx, const DecodedInst& inst, FpArithOp op,
                               bool is_double, bool has_rm, bool unary) {
  if (has_rm && IsInvalidRm(inst.rm, ctx.frm_invalid)) {
    return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
  }

  const uint8_t rm = has_rm ? inst.rm : 0U;
  const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), is_double, rm));
  const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
  const IrTemp t_b = unary ? ctx.ir.EmitConst(0ULL) : ctx.ir.EmitReadFpr(inst.rs2);
  const IrTemp t_res =
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_arith), {t_arg, t_a, t_b}, true,
                            CallHelperEffect::PRESERVES_GPR);
  ctx.ir.EmitWriteFpr(inst.rd, t_res);
  return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/false);
}

// Emits a single- or double-precision fused multiply-add (`FMADD`/`FMSUB`/`FNMSUB`/`FNMADD`).
inline TransStatus EmitFpFma(TransContext& ctx, const DecodedInst& inst, FpFmaOp op,
                             bool is_double) {
  if (IsInvalidRm(inst.rm, ctx.frm_invalid)) {
    return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
  }

  const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), is_double, inst.rm));
  const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
  const IrTemp t_b = ctx.ir.EmitReadFpr(inst.rs2);
  const IrTemp t_c = ctx.ir.EmitReadFpr(inst.rs3);
  const IrTemp t_res =
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_fma), {t_arg, t_a, t_b, t_c},
                            true, CallHelperEffect::PRESERVES_GPR);
  ctx.ir.EmitWriteFpr(inst.rd, t_res);
  return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/false);
}

// Emits an FP comparison or `FCLASS` helper call. Still invokes the helper when
// `rd == x0` so sNaN comparisons raise `fflags.NV`, while eliding `WRITE_GPR(x0)`.
inline TransStatus EmitFpCmp(TransContext& ctx, const DecodedInst& inst, FpCmpOp op, bool is_double,
                             bool unary) {
  const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), is_double, 0U));
  const IrTemp t_a = ctx.ir.EmitReadFpr(inst.rs1);
  const IrTemp t_b = unary ? ctx.ir.EmitConst(0ULL) : ctx.ir.EmitReadFpr(inst.rs2);
  const bool write_gpr = (inst.rd != 0U);
  const IrTemp t_res =
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_cmp), {t_arg, t_a, t_b},
                            write_gpr, CallHelperEffect::PRESERVES_GPR);
  if (write_gpr) {
    ctx.ir.EmitWriteGpr(inst.rd, t_res);
  }
  return TransStatus::CONTINUE;
}

// Emits an FP <-> integer or single <-> double conversion helper call.
// When targeting a GPR with `rd == x0`, the helper still executes to update
// `fflags`, while the redundant `WRITE_GPR(x0)` is elided.
inline TransStatus EmitFpCvt(TransContext& ctx, const DecodedInst& inst, FpCvtOp op, bool is_double,
                             bool src_is_fpr, bool dst_is_fpr) {
  if (IsInvalidRm(inst.rm, ctx.frm_invalid)) {
    return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
  }

  const IrTemp t_arg = ctx.ir.EmitConst(PackFpArg(static_cast<uint8_t>(op), is_double, inst.rm));
  const IrTemp t_src = src_is_fpr ? ctx.ir.EmitReadFpr(inst.rs1) : ctx.ir.EmitReadGpr(inst.rs1);
  const bool has_result = dst_is_fpr || (inst.rd != 0U);
  const IrTemp t_res =
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fp_cvt), {t_arg, t_src}, has_result,
                            CallHelperEffect::PRESERVES_GPR);

  if (dst_is_fpr) {
    ctx.ir.EmitWriteFpr(inst.rd, t_res);
    return FinishFprWrite(ctx, inst, /*emit_mark_dirty_call=*/false);
  }

  if (inst.rd != 0U) {
    ctx.ir.EmitWriteGpr(inst.rd, t_res);
  }
  return TransStatus::CONTINUE;
}

}  // namespace prism
