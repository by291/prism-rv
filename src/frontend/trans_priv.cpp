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
    const IrTemp t_pc = ctx.ir.EmitConst(ctx.pc);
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
            return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::BREAKPOINT), ctx.pc);

        case RvOpcode::MRET:
            return EmitXret(ctx, inst, ctx.helpers.mret);

        case RvOpcode::SRET:
            return EmitXret(ctx, inst, ctx.helpers.sret);

        case RvOpcode::SFENCE_VMA: {
            const IrTemp t_vaddr = ctx.ir.EmitReadGpr(inst.rs1);
            const IrTemp t_packed =
                ctx.ir.EmitConst(PackSfenceArg(inst.rs1, inst.rs2, ctx.insns_so_far, inst.raw));
            const IrTemp t_asid = ctx.ir.EmitReadGpr(inst.rs2);
            const IrTemp t_pc = ctx.ir.EmitConst(ctx.pc);
            ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.sfence_vma),
                                  {t_vaddr, t_packed, t_asid, t_pc}, false);
            return EmitSerializedExit(ctx, inst.len);
        }

        case RvOpcode::FENCE_I: {
            const IrTemp t_next = ctx.ir.EmitConst(ctx.pc + inst.len);
            const IrTemp t_pc = ctx.ir.EmitConst(ctx.pc);
            const IrTemp t_insns = ctx.ir.EmitConst(ctx.insns_so_far);
            ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.fence_i),
                                  {t_next, t_pc, t_insns}, false);
            return EmitSerializedExit(ctx, inst.len);
        }

        case RvOpcode::WFI: {
            const IrTemp t_next = ctx.ir.EmitConst(ctx.pc + inst.len);
            const IrTemp t_pc = ctx.ir.EmitConst(ctx.pc);
            const IrTemp t_insns = ctx.ir.EmitConst(ctx.insns_so_far);
            const IrTemp t_raw = ctx.ir.EmitConst(inst.raw);
            ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.wfi),
                                  {t_next, t_pc, t_insns, t_raw}, false);
            return EmitSerializedExit(ctx, inst.len);
        }

        default:
            return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                                inst.raw);
    }
}

}  // namespace prism
