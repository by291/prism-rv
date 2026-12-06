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

std::optional<AmoSpec> MapAmoSpec(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::LR_W:
            return AmoSpec{AmoOp::LR, MemWidth::I32};
        case RvOpcode::LR_D:
            return AmoSpec{AmoOp::LR, MemWidth::U64};
        case RvOpcode::SC_W:
            return AmoSpec{AmoOp::SC, MemWidth::I32};
        case RvOpcode::SC_D:
            return AmoSpec{AmoOp::SC, MemWidth::U64};
        case RvOpcode::AMOSWAP_W:
            return AmoSpec{AmoOp::SWAP, MemWidth::I32};
        case RvOpcode::AMOSWAP_D:
            return AmoSpec{AmoOp::SWAP, MemWidth::U64};
        case RvOpcode::AMOADD_W:
            return AmoSpec{AmoOp::ADD, MemWidth::I32};
        case RvOpcode::AMOADD_D:
            return AmoSpec{AmoOp::ADD, MemWidth::U64};
        case RvOpcode::AMOXOR_W:
            return AmoSpec{AmoOp::XOR, MemWidth::I32};
        case RvOpcode::AMOXOR_D:
            return AmoSpec{AmoOp::XOR, MemWidth::U64};
        case RvOpcode::AMOAND_W:
            return AmoSpec{AmoOp::AND, MemWidth::I32};
        case RvOpcode::AMOAND_D:
            return AmoSpec{AmoOp::AND, MemWidth::U64};
        case RvOpcode::AMOOR_W:
            return AmoSpec{AmoOp::OR, MemWidth::I32};
        case RvOpcode::AMOOR_D:
            return AmoSpec{AmoOp::OR, MemWidth::U64};
        case RvOpcode::AMOMIN_W:
            return AmoSpec{AmoOp::MIN, MemWidth::I32};
        case RvOpcode::AMOMIN_D:
            return AmoSpec{AmoOp::MIN, MemWidth::U64};
        case RvOpcode::AMOMAX_W:
            return AmoSpec{AmoOp::MAX, MemWidth::I32};
        case RvOpcode::AMOMAX_D:
            return AmoSpec{AmoOp::MAX, MemWidth::U64};
        case RvOpcode::AMOMINU_W:
            return AmoSpec{AmoOp::MIN_U, MemWidth::I32};
        case RvOpcode::AMOMINU_D:
            return AmoSpec{AmoOp::MIN_U, MemWidth::U64};
        case RvOpcode::AMOMAXU_W:
            return AmoSpec{AmoOp::MAX_U, MemWidth::I32};
        case RvOpcode::AMOMAXU_D:
            return AmoSpec{AmoOp::MAX_U, MemWidth::U64};
        default:
            return std::nullopt;
    }
}

}  // namespace

TransStatus TranslateRva(TransContext& ctx, const DecodedInst& inst) {
    const std::optional<AmoSpec> spec = MapAmoSpec(inst.op);
    if (!spec.has_value()) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    const IrTemp t_packed =
        ctx.ir.EmitConst(PackAmoArg(spec->op, spec->width, inst.aq, inst.rl, ctx.insns_so_far));
    const IrTemp t_vaddr = ctx.ir.EmitReadGpr(inst.rs1);
    const IrTemp t_pc = ctx.ir.EmitConst(ctx.pc);
    const bool write_rd = (inst.rd != 0);

    IrTemp ret = kInvalidTemp;
    if (spec->op == AmoOp::LR) {
        ret = ctx.ir.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.lr),
                                    {t_packed, t_vaddr, t_pc}, write_rd);
    } else {
        const IrTemp t_src = ctx.ir.EmitReadGpr(inst.rs2);
        const HelperFn fn = (spec->op == AmoOp::SC) ? ctx.helpers.sc : ctx.helpers.amo;
        ret = ctx.ir.EmitCallHelper(reinterpret_cast<void*>(fn), {t_packed, t_vaddr, t_src, t_pc},
                                    write_rd);
    }

    if (write_rd) {
        ctx.ir.EmitWriteGpr(inst.rd, ret);
    }
    return TransStatus::CONTINUE;
}

}  // namespace prism
