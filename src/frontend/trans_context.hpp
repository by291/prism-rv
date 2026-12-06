// =============================================================================
// frontend/trans_context.hpp — Per-Extension Translator Context & Dispatch
// =============================================================================
//
// Defines `TransStatus`, `TransContext`, the per-extension RISC-V IR translator
// entry points (`translate_{rvi,rvm,rva,zicsr,priv}`), the shared `emit_trap_exit`
// helper, and the top-level `translate_instruction` dispatcher.
//
// ARCHITECTURAL INVARIANTS:
// 1. Every translator appends IR ops for a single `DecodedInst` at `ctx.pc`
//    using `ctx.ir` and returns `TransStatus::EndBlock` iff it already emitted
//    an `ExitDirect` / `ExitIndirect` block terminator.
// 2. When `TransStatus::Continue` is returned, no terminator was emitted; the
//    calling TB loop (or test harness) may append more instructions or close the
//    block with `ExitDirect(0, next_pc, total_insns)`.
// 3. `RvOpcode::Illegal` (and any unexpected opcode fallback) routes uniformly
//    through `emit_trap_exit(ctx, ExceptionCode::IllegalInstruction, inst.raw)`
//    so every resulting `IrBlock` remains structurally valid under `verify_ir`.
// =============================================================================

#pragma once

#include <cstdint>

#include "core/runtime_helpers.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "frontend/decoded_inst.hpp"
#include "ir/ir_builder.hpp"

namespace prism {

// Control-flow status returned by translating a single decoded instruction.
enum class TransStatus : uint8_t {
    Continue = 0,  // Sequential instruction; caller may continue appending to TB.
    EndBlock = 1,  // Terminator already emitted (`ExitDirect` or `ExitIndirect`).
};

// Mutable state passed into per-extension instruction translators.
struct TransContext {
    IrBuilder& ir;
    const RuntimeHelperTable& helpers;
    Addr pc = 0;
    uint16_t insns_so_far = 0;
};

// Per-extension translator entry points partitioned by `DecodedInst::group`.
TransStatus translate_rvi(TransContext& ctx, const DecodedInst& inst);
TransStatus translate_rvm(TransContext& ctx, const DecodedInst& inst);
TransStatus translate_rva(TransContext& ctx, const DecodedInst& inst);
TransStatus translate_zicsr(TransContext& ctx, const DecodedInst& inst);
TransStatus translate_priv(TransContext& ctx, const DecodedInst& inst);

// Emits a synchronous trap call (`helpers.trap(cause, tval, pc, insns_so_far)`)
// followed by a structural `ExitDirect` terminator so `verify_ir` always passes
// even if a synthetic test stub leaves `cpu.trap_pending == false`.
inline TransStatus emit_trap_exit(TransContext& ctx, uint64_t cause, uint64_t tval) {
    const IrTemp t_cause = ctx.ir.emit_const(cause);
    const IrTemp t_tval = ctx.ir.emit_const(tval);
    const IrTemp t_pc = ctx.ir.emit_const(ctx.pc);
    const IrTemp t_insns = ctx.ir.emit_const(ctx.insns_so_far);
    ctx.ir.emit_call_helper(reinterpret_cast<void*>(ctx.helpers.trap),
                            {t_cause, t_tval, t_pc, t_insns}, false);
    ctx.ir.emit_exit_direct(0, ctx.pc, ctx.insns_so_far);
    return TransStatus::EndBlock;
}

// Emits an unchainable `ExitIndirect` to `ctx.pc + inst_len` so direct block
// chaining (`TbCache::chain`) cannot patch a direct branch past serializing or
// context-changing instructions (`SFENCE.VMA`, `FENCE.I`, `WFI`, CSR writes).
inline TransStatus emit_serialized_exit(TransContext& ctx, uint8_t inst_len) {
    const IrTemp t_next = ctx.ir.emit_const(ctx.pc + inst_len);
    ctx.ir.emit_exit_indirect(t_next, static_cast<uint16_t>(ctx.insns_so_far + 1));
    return TransStatus::EndBlock;
}

// Stamps the instruction's PC and prior retired count onto `ctx.ir` and
// dispatches `inst` to the matching extension translator (or `Illegal` trap).
inline TransStatus translate_instruction(TransContext& ctx, const DecodedInst& inst) {
    ctx.ir.set_current_guest_pc(ctx.pc, ctx.insns_so_far);

    if (inst.op == RvOpcode::Illegal) {
        return emit_trap_exit(ctx, static_cast<uint64_t>(ExceptionCode::IllegalInstruction),
                              inst.raw);
    }

    switch (inst.group) {
        case InstGroup::Rvi:
            return translate_rvi(ctx, inst);
        case InstGroup::Rvm:
            return translate_rvm(ctx, inst);
        case InstGroup::Rva:
            return translate_rva(ctx, inst);
        case InstGroup::Zicsr:
            return translate_zicsr(ctx, inst);
        case InstGroup::Priv:
            return translate_priv(ctx, inst);
    }

    return emit_trap_exit(ctx, static_cast<uint64_t>(ExceptionCode::IllegalInstruction), inst.raw);
}

}  // namespace prism
