// =============================================================================
// frontend/trans_rvm.cpp — RV64M Multiplication & Division IR Translator
// =============================================================================
//
// Lowers RV64M instructions (`Mul`, `Mulh`, `Mulhsu`, `Mulhu`, `Div`, `Divu`,
// `Rem`, `Remu`, `Mulw`, `Divw`, `Divuw`, `Remw`, `Remuw`) directly into the
// matching `IrOp` primitives, whose semantics (`eval_ir_alu` and `Arm64Backend`)
// enforce RISC-V division-by-zero, `INT_MIN / -1`, 128-bit high products, and
// 32->64 sign extension.
// =============================================================================

#include "frontend/trans_context.hpp"

#include <optional>

namespace prism {
namespace {

std::optional<IrOp> MapRvmIrOp(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::MUL:
            return IrOp::MUL;
        case RvOpcode::MULH:
            return IrOp::MUL_H;
        case RvOpcode::MULHSU:
            return IrOp::MUL_HSU;
        case RvOpcode::MULHU:
            return IrOp::MUL_HU;
        case RvOpcode::DIV:
            return IrOp::DIV;
        case RvOpcode::DIVU:
            return IrOp::DIV_U;
        case RvOpcode::REM:
            return IrOp::REM;
        case RvOpcode::REMU:
            return IrOp::REM_U;
        case RvOpcode::MULW:
            return IrOp::MUL_W;
        case RvOpcode::DIVW:
            return IrOp::DIV_W;
        case RvOpcode::DIVUW:
            return IrOp::DIV_UW;
        case RvOpcode::REMW:
            return IrOp::REM_W;
        case RvOpcode::REMUW:
            return IrOp::REM_UW;
        default:
            return std::nullopt;
    }
}

}  // namespace

TransStatus TranslateRvm(TransContext& ctx, const DecodedInst& inst) {
    const std::optional<IrOp> ir_op = MapRvmIrOp(inst.op);
    if (!ir_op.has_value()) {
        return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION),
                            inst.raw);
    }

    // RV64M arithmetic never raises traps; `rd == x0` can be dropped cleanly.
    if (inst.rd == 0) {
        return TransStatus::CONTINUE;
    }

    const IrTemp lhs = ctx.ir.EmitReadGpr(inst.rs1);
    const IrTemp rhs = ctx.ir.EmitReadGpr(inst.rs2);
    const IrTemp res = ctx.ir.EmitAlu(*ir_op, lhs, rhs);
    ctx.ir.EmitWriteGpr(inst.rd, res);
    return TransStatus::CONTINUE;
}

}  // namespace prism
