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

std::optional<IrOp> map_rvm_ir_op(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::Mul:
            return IrOp::Mul;
        case RvOpcode::Mulh:
            return IrOp::MulH;
        case RvOpcode::Mulhsu:
            return IrOp::MulHSU;
        case RvOpcode::Mulhu:
            return IrOp::MulHU;
        case RvOpcode::Div:
            return IrOp::Div;
        case RvOpcode::Divu:
            return IrOp::DivU;
        case RvOpcode::Rem:
            return IrOp::Rem;
        case RvOpcode::Remu:
            return IrOp::RemU;
        case RvOpcode::Mulw:
            return IrOp::MulW;
        case RvOpcode::Divw:
            return IrOp::DivW;
        case RvOpcode::Divuw:
            return IrOp::DivUW;
        case RvOpcode::Remw:
            return IrOp::RemW;
        case RvOpcode::Remuw:
            return IrOp::RemUW;
        default:
            return std::nullopt;
    }
}

}  // namespace

TransStatus translate_rvm(TransContext& ctx, const DecodedInst& inst) {
    const std::optional<IrOp> ir_op = map_rvm_ir_op(inst.op);
    if (!ir_op.has_value()) {
        return emit_trap_exit(ctx, static_cast<uint64_t>(ExceptionCode::IllegalInstruction),
                              inst.raw);
    }

    // RV64M arithmetic never raises traps; `rd == x0` can be dropped cleanly.
    if (inst.rd == 0) {
        return TransStatus::Continue;
    }

    const IrTemp lhs = ctx.ir.emit_read_gpr(inst.rs1);
    const IrTemp rhs = ctx.ir.emit_read_gpr(inst.rs2);
    const IrTemp res = ctx.ir.emit_alu(*ir_op, lhs, rhs);
    ctx.ir.emit_write_gpr(inst.rd, res);
    return TransStatus::Continue;
}

}  // namespace prism
