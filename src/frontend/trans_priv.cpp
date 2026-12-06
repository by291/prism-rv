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

TransStatus emit_xret(TransContext& ctx, const DecodedInst& inst, HelperFn fn) {
    const IrTemp t_pc = ctx.ir.emit_const(ctx.pc);
    const IrTemp t_insns = ctx.ir.emit_const(ctx.insns_so_far);
    const IrTemp t_raw = ctx.ir.emit_const(inst.raw);
    const IrTemp t_next =
        ctx.ir.emit_call_helper(reinterpret_cast<void*>(fn), {t_pc, t_insns, t_raw}, true);
    ctx.ir.emit_exit_indirect(t_next, static_cast<uint16_t>(ctx.insns_so_far + 1));
    return TransStatus::EndBlock;
}

}  // namespace

TransStatus translate_priv(TransContext& ctx, const DecodedInst& inst) {
    switch (inst.op) {
        case RvOpcode::Ecall:
            return emit_trap_exit(ctx, kTrapCauseEcall, 0ULL);

        case RvOpcode::Ebreak:
            return emit_trap_exit(ctx, static_cast<uint64_t>(ExceptionCode::Breakpoint), ctx.pc);

        case RvOpcode::Mret:
            return emit_xret(ctx, inst, ctx.helpers.mret);

        case RvOpcode::Sret:
            return emit_xret(ctx, inst, ctx.helpers.sret);

        case RvOpcode::SfenceVma: {
            const IrTemp t_vaddr = ctx.ir.emit_read_gpr(inst.rs1);
            const IrTemp t_packed =
                ctx.ir.emit_const(pack_sfence_arg(inst.rs1, inst.rs2, ctx.insns_so_far, inst.raw));
            const IrTemp t_asid = ctx.ir.emit_read_gpr(inst.rs2);
            const IrTemp t_pc = ctx.ir.emit_const(ctx.pc);
            ctx.ir.emit_call_helper(reinterpret_cast<void*>(ctx.helpers.sfence_vma),
                                    {t_vaddr, t_packed, t_asid, t_pc}, false);
            return emit_serialized_exit(ctx, inst.len);
        }

        case RvOpcode::FenceI: {
            const IrTemp t_next = ctx.ir.emit_const(ctx.pc + inst.len);
            const IrTemp t_pc = ctx.ir.emit_const(ctx.pc);
            const IrTemp t_insns = ctx.ir.emit_const(ctx.insns_so_far);
            ctx.ir.emit_call_helper(reinterpret_cast<void*>(ctx.helpers.fence_i),
                                    {t_next, t_pc, t_insns}, false);
            return emit_serialized_exit(ctx, inst.len);
        }

        case RvOpcode::Wfi: {
            const IrTemp t_next = ctx.ir.emit_const(ctx.pc + inst.len);
            const IrTemp t_pc = ctx.ir.emit_const(ctx.pc);
            const IrTemp t_insns = ctx.ir.emit_const(ctx.insns_so_far);
            const IrTemp t_raw = ctx.ir.emit_const(inst.raw);
            ctx.ir.emit_call_helper(reinterpret_cast<void*>(ctx.helpers.wfi),
                                    {t_next, t_pc, t_insns, t_raw}, false);
            return emit_serialized_exit(ctx, inst.len);
        }

        default:
            return emit_trap_exit(ctx, static_cast<uint64_t>(ExceptionCode::IllegalInstruction),
                                  inst.raw);
    }
}

}  // namespace prism
