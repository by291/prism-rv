// =============================================================================
// frontend/trans_rva.cpp — RV64A Atomic Memory Operations IR Translator
// =============================================================================
//
// Lowers RV64A load-reserved (`LR.W`/`LR.D`), store-conditional (`SC.W`/`SC.D`),
// and atomic read-modify-write (`AMO*.W`/`AMO*.D`) instructions into unified
// 4-argument C-ABI `CallHelper` invocations (`helpers.lr`, `helpers.sc`,
// `helpers.amo`).
//
// ARCHITECTURAL NOTES:
// - `.W` operations encode `MemWidth::I32` so the runtime helper checks 4-byte
//   alignment and sign-extends bit 31 into bits [63:32] for `rd`; `.D`
//   operations encode `MemWidth::U64` with 8-byte alignment.
// - `CallHelper` is ALWAYS emitted even when `rd == x0` because atomics read/
//   modify memory and can raise alignment, access, or page faults.
// =============================================================================

#include "frontend/trans_context.hpp"

#include <optional>

namespace prism {
namespace {

struct AmoSpec {
    AmoOp op;
    MemWidth width;
};

std::optional<AmoSpec> map_amo_spec(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::LrW:
            return AmoSpec{AmoOp::Lr, MemWidth::I32};
        case RvOpcode::LrD:
            return AmoSpec{AmoOp::Lr, MemWidth::U64};
        case RvOpcode::ScW:
            return AmoSpec{AmoOp::Sc, MemWidth::I32};
        case RvOpcode::ScD:
            return AmoSpec{AmoOp::Sc, MemWidth::U64};
        case RvOpcode::AmoswapW:
            return AmoSpec{AmoOp::Swap, MemWidth::I32};
        case RvOpcode::AmoswapD:
            return AmoSpec{AmoOp::Swap, MemWidth::U64};
        case RvOpcode::AmoaddW:
            return AmoSpec{AmoOp::Add, MemWidth::I32};
        case RvOpcode::AmoaddD:
            return AmoSpec{AmoOp::Add, MemWidth::U64};
        case RvOpcode::AmoxorW:
            return AmoSpec{AmoOp::Xor, MemWidth::I32};
        case RvOpcode::AmoxorD:
            return AmoSpec{AmoOp::Xor, MemWidth::U64};
        case RvOpcode::AmoandW:
            return AmoSpec{AmoOp::And, MemWidth::I32};
        case RvOpcode::AmoandD:
            return AmoSpec{AmoOp::And, MemWidth::U64};
        case RvOpcode::AmoorW:
            return AmoSpec{AmoOp::Or, MemWidth::I32};
        case RvOpcode::AmoorD:
            return AmoSpec{AmoOp::Or, MemWidth::U64};
        case RvOpcode::AmominW:
            return AmoSpec{AmoOp::Min, MemWidth::I32};
        case RvOpcode::AmominD:
            return AmoSpec{AmoOp::Min, MemWidth::U64};
        case RvOpcode::AmomaxW:
            return AmoSpec{AmoOp::Max, MemWidth::I32};
        case RvOpcode::AmomaxD:
            return AmoSpec{AmoOp::Max, MemWidth::U64};
        case RvOpcode::AmominuW:
            return AmoSpec{AmoOp::MinU, MemWidth::I32};
        case RvOpcode::AmominuD:
            return AmoSpec{AmoOp::MinU, MemWidth::U64};
        case RvOpcode::AmomaxuW:
            return AmoSpec{AmoOp::MaxU, MemWidth::I32};
        case RvOpcode::AmomaxuD:
            return AmoSpec{AmoOp::MaxU, MemWidth::U64};
        default:
            return std::nullopt;
    }
}

}  // namespace

TransStatus translate_rva(TransContext& ctx, const DecodedInst& inst) {
    const std::optional<AmoSpec> spec = map_amo_spec(inst.op);
    if (!spec.has_value()) {
        return emit_trap_exit(ctx, static_cast<uint64_t>(ExceptionCode::IllegalInstruction),
                              inst.raw);
    }

    const IrTemp t_packed =
        ctx.ir.emit_const(pack_amo_arg(spec->op, spec->width, inst.aq, inst.rl, ctx.insns_so_far));
    const IrTemp t_vaddr = ctx.ir.emit_read_gpr(inst.rs1);
    const IrTemp t_pc = ctx.ir.emit_const(ctx.pc);
    const bool write_rd = (inst.rd != 0);

    IrTemp ret = kInvalidTemp;
    if (spec->op == AmoOp::Lr) {
        ret = ctx.ir.emit_call_helper(reinterpret_cast<void*>(ctx.helpers.lr),
                                      {t_packed, t_vaddr, t_pc}, write_rd);
    } else {
        const IrTemp t_src = ctx.ir.emit_read_gpr(inst.rs2);
        const HelperFn fn = (spec->op == AmoOp::Sc) ? ctx.helpers.sc : ctx.helpers.amo;
        ret = ctx.ir.emit_call_helper(reinterpret_cast<void*>(fn), {t_packed, t_vaddr, t_src, t_pc},
                                      write_rd);
    }

    if (write_rd) {
        ctx.ir.emit_write_gpr(inst.rd, ret);
    }
    return TransStatus::Continue;
}

}  // namespace prism
