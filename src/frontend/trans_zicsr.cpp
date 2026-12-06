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

std::optional<CsrSpec> MapCsrSpec(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::CSRRW:
            return CsrSpec{CsrOp::WRITE, false};
        case RvOpcode::CSRRS:
            return CsrSpec{CsrOp::SET, false};
        case RvOpcode::CSRRC:
            return CsrSpec{CsrOp::CLEAR, false};
        case RvOpcode::CSRRWI:
            return CsrSpec{CsrOp::WRITE, true};
        case RvOpcode::CSRRSI:
            return CsrSpec{CsrOp::SET, true};
        case RvOpcode::CSRRCI:
            return CsrSpec{CsrOp::CLEAR, true};
        default:
            return std::nullopt;
    }
}

}  // namespace

TransStatus TranslateZicsr(TransContext& ctx, const DecodedInst& inst) {
    const std::optional<CsrSpec> spec = MapCsrSpec(inst.op);
    if (!spec.has_value()) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    // For immediate CSR variants (`CSRRWI`/`CSRRSI`/`CSRRCI`), `inst.rs1` holds
    // the 5-bit unsigned zero-extended `zimm` (`0..31`), NOT a GPR index.
    const IrTemp t_src = spec->is_imm ? ctx.ir.EmitConst(static_cast<uint64_t>(inst.rs1))
                                      : ctx.ir.EmitReadGpr(inst.rs1);
    const IrTemp t_packed = ctx.ir.EmitConst(
        PackCsrArg(spec->op, static_cast<uint16_t>(inst.imm), inst.rd, inst.rs1, ctx.insns_so_far));
    const IrTemp t_pc = ctx.ir.EmitConst(ctx.pc);
    const IrTemp t_raw = ctx.ir.EmitConst(inst.raw);

    const bool write_rd = (inst.rd != 0);
    const IrTemp t_old = ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.csr),
                                               {t_packed, t_src, t_pc, t_raw}, write_rd);
    if (write_rd) {
        ctx.ir.EmitWriteGpr(inst.rd, t_old);
    }

    // End the TB with an unchainable ExitIndirect on any CSR write (`CSRRW`/
    // `CSRRWI` always write; set/clear write iff `rs1/zimm != 0`).
    const bool performs_write = (spec->op == CsrOp::WRITE) || (inst.rs1 != 0);
    if (performs_write) {
        return EmitSerializedExit(ctx, inst.len);
    }

    return TransStatus::CONTINUE;
}

}  // namespace prism
