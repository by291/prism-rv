// =============================================================================
// frontend/trans_priv.cpp — Privileged & Synchronizing Instruction Translator
// =============================================================================
//
// Lowers system, trap-return, and memory/instruction-stream synchronizing
// instructions (`ECALL`, `EBREAK`/`C.EBREAK`, `MRET`, `SRET`, `SFENCE.VMA`,
// `FENCE.I`, `WFI`) into `CallHelper` invocations followed by block termination
// (`TransStatus::EndBlock`).
//
// ARCHITECTURAL NOTES:
// - `ECALL` passes `kTrapCauseEcall` and `tval = 0` to `helpers.trap` so the
//   runtime helper computes `EnvironmentCallFrom{U,S,M}` from `cpu->priv`.
// - `MRET` and `SRET` emit `CallHelper` returning the restored `mepc`/`sepc`
//   target into `ExitIndirect` (while trapping cleanly if `cpu->priv` or
//   `mstatus.TSR` forbids the return).
// - `SFENCE.VMA`, `FENCE.I`, and `WFI` emit `CallHelper` followed by an
//   unchainable `ExitIndirect` (`emit_serialized_exit`) to `pc + inst.len` with
//   `insns_so_far + 1` so direct block chaining cannot jump past TLB/CodeCache
//   invalidations or bypass the dispatcher's `check_pending_interrupt` loop.
// =============================================================================

#include "frontend/trans_context.hpp"

namespace prism {
namespace {

TransStatus EmitXret(TransContext& ctx, const DecodedInst& inst, HelperFn fn) {
  const IrTemp t_pc = EmitPcAddr(ctx, 0);
  const IrTemp t_insns = ctx.ir.EmitConst(ctx.insns_so_far);
  const IrTemp t_raw = ctx.ir.EmitConst(inst.raw);
  const IrTemp t_next =
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(fn), {t_pc, t_insns, t_raw}, true);
  ctx.ir.EmitExitIndirect(t_next, static_cast<uint16_t>(ctx.insns_so_far + 1));
  return TransStatus::END_BLOCK;
}

}  // namespace

TransStatus TranslatePriv(TransContext& ctx, const DecodedInst& inst) {
  switch (inst.op) {
    case RvOpcode::ECALL:
      return EmitTrapExit(ctx, kTrapCauseEcall, 0ULL);

    case RvOpcode::EBREAK:
      return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::BREAKPOINT), ctx.pc,
                          /*tval_is_pc=*/true);

    case RvOpcode::MRET:
      return EmitXret(ctx, inst, ctx.helpers.mret);

    case RvOpcode::SRET:
      return EmitXret(ctx, inst, ctx.helpers.sret);

    case RvOpcode::SFENCE_VMA: {
      const IrTemp t_vaddr = ctx.ir.EmitReadGpr(inst.rs1);
      const IrTemp t_packed =
          ctx.ir.EmitConst(PackSfenceArg(inst.rs1, inst.rs2, ctx.insns_so_far, inst.raw));
      const IrTemp t_asid = ctx.ir.EmitReadGpr(inst.rs2);
      const IrTemp t_pc = EmitPcAddr(ctx, 0);
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.sfence_vma),
                            {t_vaddr, t_packed, t_asid, t_pc}, false);
      return EmitSerializedExit(ctx, inst.len);
    }

    case RvOpcode::FENCE_I: {
      const IrTemp t_next = EmitPcAddr(ctx, static_cast<int64_t>(inst.len));
      const IrTemp t_pc = EmitPcAddr(ctx, 0);
      const IrTemp t_insns = ctx.ir.EmitConst(ctx.insns_so_far);
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fence_i), {t_next, t_pc, t_insns},
                            false);
      return EmitSerializedExit(ctx, inst.len);
    }

    case RvOpcode::WFI: {
      const IrTemp t_next = EmitPcAddr(ctx, static_cast<int64_t>(inst.len));
      const IrTemp t_pc = EmitPcAddr(ctx, 0);
      const IrTemp t_insns = ctx.ir.EmitConst(ctx.insns_so_far);
      const IrTemp t_raw = ctx.ir.EmitConst(inst.raw);
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.wfi),
                            {t_next, t_pc, t_insns, t_raw}, false);
      return EmitSerializedExit(ctx, inst.len);
    }

    case RvOpcode::CBO_ZERO: {
      // `TbSpecFlags::cboz_enabled` bakes `(priv, menvcfg.CBZE, senvcfg.CBZE)`
      // into the TB key so disabled modes trap directly without a runtime check,
      // while enabled modes stay in the same TB via inline SoftTLB `CBO_ZERO`.
      if (!ctx.cboz_enabled) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
      }
      const IrTemp t_vaddr = ctx.ir.EmitReadGpr(inst.rs1);
      ctx.ir.EmitCboZero(t_vaddr);
      return TransStatus::CONTINUE;
    }

    case RvOpcode::CBO_INVAL:
    case RvOpcode::CBO_CLEAN:
    case RvOpcode::CBO_FLUSH: {
      const CboMOp cbo_op =
          (inst.op == RvOpcode::CBO_INVAL)
              ? CboMOp::INVAL
              : ((inst.op == RvOpcode::CBO_CLEAN) ? CboMOp::CLEAN : CboMOp::FLUSH);
      const IrTemp t_vaddr = ctx.ir.EmitReadGpr(inst.rs1);
      const IrTemp t_packed = ctx.ir.EmitConst(PackCboMArg(cbo_op, ctx.insns_so_far));
      const IrTemp t_pc = EmitPcAddr(ctx, 0);
      const IrTemp t_raw = ctx.ir.EmitConst(inst.raw);
      ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.cbo_m),
                            {t_vaddr, t_packed, t_pc, t_raw}, /*has_ret=*/false,
                            CallHelperEffect::PRESERVES_GPR);
      return TransStatus::CONTINUE;
    }

    default:
      return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
  }
}

}  // namespace prism
