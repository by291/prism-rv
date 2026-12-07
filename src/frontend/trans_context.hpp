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
//    using `ctx.ir` and returns `TransStatus::END_BLOCK` iff it already emitted
//    an `EXIT_DIRECT`, `EXIT_INDIRECT`, or `EXIT_TRAP` block terminator.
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
  END_BLOCK = 1,  // Terminator already emitted (`EXIT_DIRECT`, `EXIT_INDIRECT`, or `EXIT_TRAP`).
};

// Mutable state passed into per-extension instruction translators.
struct TransContext {
  IrBuilder& ir;
  const RuntimeHelperTable& helpers;
  Addr pc = 0;
  uint16_t insns_so_far = 0;
  uint8_t fs_state = 0;       // `CsrBank::FsState()`: 0=Off, 1=Initial/Clean, 2=Dirty
  bool frm_invalid = false;   // True when `fcsr.frm >= 5` (reserved dynamic rounding mode)
  bool pcrel = false;         // True when emitting VA-page-independent PC-relative IR
  bool cboz_enabled = false;  // True when `cbo.zero` is permitted at current `(priv, envcfg)`
};

// Per-extension translator entry points partitioned by `DecodedInst::group`.
TransStatus TranslateRvi(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRvm(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRva(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRvb(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRvf(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateRvd(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslateZicsr(TransContext& ctx, const DecodedInst& inst);
TransStatus TranslatePriv(TransContext& ctx, const DecodedInst& inst);

// Emits a temporary holding `ctx.pc + offset`. In PC-relative (`ctx.pcrel`)
// TBs, computes `cpu.pc_page_base + ((ctx.pc & kPageMask) + offset)` so the
// compiled block embeds no absolute virtual page address.
inline IrTemp EmitPcAddr(TransContext& ctx, int64_t offset = 0) {
  if (!ctx.pcrel) {
    return ctx.ir.EmitConst(ctx.pc + static_cast<uint64_t>(offset));
  }

  const IrTemp t_base = ctx.ir.EmitReadPcPageBase();
  const int64_t delta = static_cast<int64_t>(ctx.pc & kPageMask) + offset;
  if (delta == 0) {
    return t_base;
  }

  const IrTemp t_delta = ctx.ir.EmitConst(static_cast<uint64_t>(delta));
  return ctx.ir.EmitAlu(IrOp::ADD, t_base, t_delta);
}

// Emits a synchronous trap call (`helpers.trap(cause, tval, pc, insns_so_far)`)
// followed by an unchainable `EXIT_TRAP` terminator (no wasted direct-branch
// patch slot or dead `DIRECT_UNCHAINED` stub in JIT code cache).
// When `tval_is_pc` is true (e.g., `EBREAK` or misaligned fetch), `tval` uses
// the dynamic `t_pc` temporary rather than a baked absolute constant.
inline TransStatus EmitTrapExit(TransContext& ctx, uint64_t cause, uint64_t tval,
                                bool tval_is_pc = false) {
  const IrTemp t_cause = ctx.ir.EmitConst(cause);
  const IrTemp t_pc = EmitPcAddr(ctx, 0);
  const IrTemp t_tval = tval_is_pc ? t_pc : ctx.ir.EmitConst(tval);
  const IrTemp t_insns = ctx.ir.EmitConst(ctx.insns_so_far);
  ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.trap), {t_cause, t_tval, t_pc, t_insns},
                        false);
  ctx.ir.EmitExitTrap(ctx.insns_so_far);
  return TransStatus::END_BLOCK;
}

// Emits an unchainable `ExitIndirect` to `ctx.pc + inst_len` so direct block
// chaining (`TbCache::chain`) cannot patch a direct branch past serializing or
// context-changing instructions (`SFENCE.VMA`, `FENCE.I`, `WFI`, CSR writes).
inline TransStatus EmitSerializedExit(TransContext& ctx, uint8_t inst_len) {
  const IrTemp t_next = EmitPcAddr(ctx, static_cast<int64_t>(inst_len));
  ctx.ir.EmitExitIndirect(t_next, static_cast<uint16_t>(ctx.insns_so_far + 1));
  return TransStatus::END_BLOCK;
}

// Stamps the instruction's PC and prior retired count onto `ctx.ir` and
// dispatches `inst` to the matching extension translator (or `Illegal` trap).
inline TransStatus TranslateInstruction(TransContext& ctx, const DecodedInst& inst) {
  ctx.ir.SetCurrentGuestPc(ctx.pc, ctx.insns_so_far);

  if (inst.op == RvOpcode::ILLEGAL) {
    return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
  }

  switch (inst.group) {
    case InstGroup::RVI:
      return TranslateRvi(ctx, inst);
    case InstGroup::RVM:
      return TranslateRvm(ctx, inst);
    case InstGroup::RVA:
      return TranslateRva(ctx, inst);
    case InstGroup::RVB:
      return TranslateRvb(ctx, inst);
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
