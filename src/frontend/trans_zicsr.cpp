// =============================================================================
// frontend/trans_zicsr.cpp — Zicsr CSR Read/Modify/Write IR Translator
// =============================================================================
//
// Lowers `CSRRW`, `CSRRS`, `CSRRC`, `CSRRWI`, `CSRRSI`, and `CSRRCI` into
// `helpers.csr` calls via `pack_csr_arg(op, addr, rd, rs1, insns_so_far)`.
//
// RISC-V Zicsr SIDE-EFFECT & CONTEXT INVARIANTS:
// 1. Passing `rd` and `rs1` (or 5-bit `zimm`) inside `a0` allows `helper_csr`
//    to honor RISC-V Spec §9.1 side-effect rules:
//    - `CSRRW`/`CSRRWI` with `rd == x0` suppresses CSR read side-effects.
//    - `CSRRS`/`CSRRC`/`CSRRSI`/`CSRRCI` with `rs1 == x0` / `zimm == 0`
//      suppresses CSR writes (and read-only write traps).
// 2. Any CSR instruction that can write (`CSRRW`/`CSRRWI`, or `CSRRS`/`CSRRC`/
//    `CSRRSI`/`CSRRCI` with `rs1 != 0`) terminates the TB with an unchainable
//    `ExitIndirect` (`emit_serialized_exit`) to `pc + inst.len` so changes to
//    `satp`, `mstatus`, `sstatus`, `menvcfg`, or `stimecmp` take effect
//    immediately without direct block chaining bypassing translation/IRQ checks.
//    Pure CSR reads (`rs1 == 0` on set/clear) continue the TB.
// =============================================================================

#include "frontend/trans_context.hpp"

#include <optional>

namespace prism {
namespace {

struct CsrSpec {
    CsrOp op;
    bool is_imm;
};

std::optional<CsrSpec> map_csr_spec(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::Csrrw:
            return CsrSpec{CsrOp::Write, false};
        case RvOpcode::Csrrs:
            return CsrSpec{CsrOp::Set, false};
        case RvOpcode::Csrrc:
            return CsrSpec{CsrOp::Clear, false};
        case RvOpcode::Csrrwi:
            return CsrSpec{CsrOp::Write, true};
        case RvOpcode::Csrrsi:
            return CsrSpec{CsrOp::Set, true};
        case RvOpcode::Csrrci:
            return CsrSpec{CsrOp::Clear, true};
        default:
            return std::nullopt;
    }
}

}  // namespace

TransStatus translate_zicsr(TransContext& ctx, const DecodedInst& inst) {
    const std::optional<CsrSpec> spec = map_csr_spec(inst.op);
    if (!spec.has_value()) {
        return emit_trap_exit(ctx, static_cast<uint64_t>(ExceptionCode::IllegalInstruction),
                              inst.raw);
    }

    // For immediate CSR variants (`CSRRWI`/`CSRRSI`/`CSRRCI`), `inst.rs1` holds
    // the 5-bit unsigned zero-extended `zimm` (`0..31`), NOT a GPR index.
    const IrTemp t_src = spec->is_imm ? ctx.ir.emit_const(static_cast<uint64_t>(inst.rs1))
                                      : ctx.ir.emit_read_gpr(inst.rs1);
    const IrTemp t_packed = ctx.ir.emit_const(pack_csr_arg(
        spec->op, static_cast<uint16_t>(inst.imm), inst.rd, inst.rs1, ctx.insns_so_far));
    const IrTemp t_pc = ctx.ir.emit_const(ctx.pc);
    const IrTemp t_raw = ctx.ir.emit_const(inst.raw);

    const bool write_rd = (inst.rd != 0);
    const IrTemp t_old = ctx.ir.emit_call_helper(reinterpret_cast<void*>(ctx.helpers.csr),
                                                 {t_packed, t_src, t_pc, t_raw}, write_rd);
    if (write_rd) {
        ctx.ir.emit_write_gpr(inst.rd, t_old);
    }

    // End the TB with an unchainable ExitIndirect on any CSR write (`CSRRW`/
    // `CSRRWI` always write; set/clear write iff `rs1/zimm != 0`).
    const bool performs_write = (spec->op == CsrOp::Write) || (inst.rs1 != 0);
    if (performs_write) {
        return emit_serialized_exit(ctx, inst.len);
    }

    return TransStatus::Continue;
}

}  // namespace prism
