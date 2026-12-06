#pragma once

// =============================================================================
// frontend/trans_context.hpp — Per-Extension Translator Context & Dispatch
// =============================================================================
//
// Defines `TransStatus`, `TransContext`, the per-extension RISC-V IR translator
// entry points (`Translate{Rvi,Rvm,Rva,Rvf,Rvd,Zicsr,Priv}`), the shared
// `EmitTrapExit` helper, and the top-level `TranslateInstruction` dispatcher.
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

#include <cstdint>

#include "core/runtime_helpers.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "frontend/decoded_inst.hpp"
#include "ir/ir_builder.hpp"

namespace prism {

// Control-flow status returned by translating a single decoded instruction.
enum class TransStatus : uint8_t {
    CONTINUE = 0,   // Sequential instruction; caller may continue appending to TB.
    END_BLOCK = 1,  // Terminator already emitted (`ExitDirect` or `ExitIndirect`).
};

// Mutable state passed into per-extension instruction translators.
struct TransContext {
    IrBuilder& ir;
    const RuntimeHelperTable& helpers;
    Addr pc = 0;
    uint16_t insns_so_far = 0;
    uint8_t fs_state = 0;      // `CsrBank::FsState()`: 0=Off, 1=Initial/Clean, 2=Dirty
    bool frm_invalid = false;  // True when `fcsr.frm >= 5` (reserved dynamic rounding mode)
};

// Per-extension translator entry points partitioned by `DecodedInst::group`.
TransStatus TranslateRvi(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRvm(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRva(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRvf(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRvd(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateZicsr(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslatePriv(TransContext& ctx, const DecodedInst& inst);

// Emits a synchronous trap call (`helpers.trap(cause, tval, pc, insns_so_far)`)
// followed by a structural `ExitDirect` terminator so `verify_ir` always passes
// even if a synthetic test stub leaves `cpu.trap_pending == false`.
inline TransStatus EmitTrapExit(TransContext& ctx, uint64_t cause, uint64_t tval) {
    const IrTemp t_cause = ctx.ir.EmitConst(cause);
    const IrTemp t_tval = ctx.ir.EmitConst(tval);
    const IrTemp t_pc = ctx.ir.EmitConst(ctx.pc);
    const IrTemp t_insns = ctx.ir.EmitConst(ctx.insns_so_far);
    ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.trap),
                          {t_cause, t_tval, t_pc, t_insns}, false);
    ctx.ir.EmitExitDirect(0, ctx.pc, ctx.insns_so_far);
    return TransStatus::END_BLOCK;
}

// Emits an unchainable `ExitIndirect` to `ctx.pc + inst_len` so direct block
// chaining (`TbCache::chain`) cannot patch a direct branch past serializing or
// context-changing instructions (`SFENCE.VMA`, `FENCE.I`, `WFI`, CSR writes).
inline TransStatus EmitSerializedExit(TransContext& ctx, uint8_t inst_len) {
    const IrTemp t_next = ctx.ir.EmitConst(ctx.pc + inst_len);
    ctx.ir.EmitExitIndirect(t_next, static_cast<uint16_t>(ctx.insns_so_far + 1));
    return TransStatus::END_BLOCK;
}

// Stamps the instruction's PC and prior retired count onto `ctx.ir` and
// dispatches `inst` to the matching extension translator (or `Illegal` trap).
inline TransStatus TranslateInstruction(TransContext& ctx, const DecodedInst& inst) {
    ctx.ir.SetCurrentGuestPc(ctx.pc, ctx.insns_so_far);

    if (inst.op == RvOpcode::ILLEGAL) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    switch (inst.group) {
        case InstGroup::RVI:
            return TranslateRvi(ctx, inst);
        case InstGroup::RVM:
            return TranslateRvm(ctx, inst);
        case InstGroup::RVA:
            return TranslateRva(ctx, inst);
        case InstGroup::RVF:
            return TranslateRvf(ctx, inst);
        case InstGroup::RVD:
            return TranslateRvd(ctx, inst);
        case InstGroup::ZICSR:
            return TranslateZicsr(ctx, inst);
        case InstGroup::PRIV:
            return TranslatePriv(ctx, inst);
    }

    return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
}

}  // namespace prism
