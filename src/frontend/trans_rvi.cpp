// =============================================================================
// frontend/trans_rvi.cpp — RV64I Base Integer IR Translator
// =============================================================================
//
// Lowers canonical RV64I instructions (and RV64C instructions pre-expanded into
// canonical `RvOpcode` values with `inst.len == 2`) into flat IR:
//   - Upper immediates (`Lui`, `Auipc`)
//   - Unconditional jumps (`Jal`, `Jalr` with LSB masking & `rd == rs1` safety)
//   - Conditional branches (`Beq`, `Bne`, `Blt`, `Bge`, `Bltu`, `Bgeu`) using a
//     forward `BranchCond` to `ExitDirect` slot 1 and fallthrough slot 0
//   - Loads (`Lb`..`Lwu`) & Stores (`Sb`..`Sd`) via `GuestLoad` / `GuestStore`
//   - 64-bit integer ALU and 32-bit `W`-variant ALU (5-bit shift mask + sext32)
//   - `Fence` (architectural NOP on single-hart Phase 1)
// =============================================================================

#include "frontend/trans_context.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace prism {
namespace {

// Computes `gpr[rs1] + imm`, skipping the constant addition when `imm == 0`.
IrTemp EmitEffectiveAddr(TransContext& ctx, RegIdx rs1, int64_t imm) {
    const IrTemp base = ctx.ir.EmitReadGpr(rs1);
    if (imm == 0) {
        return base;
    }
    const IrTemp offset = ctx.ir.EmitConst(static_cast<uint64_t>(imm));
    return ctx.ir.EmitAlu(IrOp::ADD, base, offset);
}

TransStatus EmitAluImm(TransContext& ctx, const DecodedInst& inst, IrOp op) {
    if (inst.rd == 0) {
        return TransStatus::CONTINUE;
    }
    const IrTemp lhs = ctx.ir.EmitReadGpr(inst.rs1);
    const IrTemp rhs = ctx.ir.EmitConst(static_cast<uint64_t>(inst.imm));
    const IrTemp res = ctx.ir.EmitAlu(op, lhs, rhs);
    ctx.ir.EmitWriteGpr(inst.rd, res);
    return TransStatus::CONTINUE;
}

TransStatus EmitAluReg(TransContext& ctx, const DecodedInst& inst, IrOp op) {
    if (inst.rd == 0) {
        return TransStatus::CONTINUE;
    }
    const IrTemp lhs = ctx.ir.EmitReadGpr(inst.rs1);
    const IrTemp rhs = ctx.ir.EmitReadGpr(inst.rs2);
    const IrTemp res = ctx.ir.EmitAlu(op, lhs, rhs);
    ctx.ir.EmitWriteGpr(inst.rd, res);
    return TransStatus::CONTINUE;
}

TransStatus EmitSetCond(TransContext& ctx, const DecodedInst& inst, CondCode cc, bool is_imm) {
    if (inst.rd == 0) {
        return TransStatus::CONTINUE;
    }
    const IrTemp lhs = ctx.ir.EmitReadGpr(inst.rs1);
    const IrTemp rhs =
        is_imm ? ctx.ir.EmitConst(static_cast<uint64_t>(inst.imm)) : ctx.ir.EmitReadGpr(inst.rs2);
    const IrTemp res = ctx.ir.EmitSetCond(cc, lhs, rhs);
    ctx.ir.EmitWriteGpr(inst.rd, res);
    return TransStatus::CONTINUE;
}

TransStatus EmitLoad(TransContext& ctx, const DecodedInst& inst, MemWidth width) {
    // Always emit `GuestLoad` even when `rd == x0` because loads can fault or
    // trigger MMIO read side effects; only the destination writeback is dropped.
    const IrTemp vaddr = EmitEffectiveAddr(ctx, inst.rs1, inst.imm);
    const IrTemp loaded = ctx.ir.EmitGuestLoad(width, vaddr);
    if (inst.rd != 0) {
        ctx.ir.EmitWriteGpr(inst.rd, loaded);
    }
    return TransStatus::CONTINUE;
}

TransStatus EmitStore(TransContext& ctx, const DecodedInst& inst, MemWidth width) {
    const IrTemp vaddr = EmitEffectiveAddr(ctx, inst.rs1, inst.imm);
    const IrTemp val = ctx.ir.EmitReadGpr(inst.rs2);
    ctx.ir.EmitGuestStore(width, vaddr, val);
    return TransStatus::CONTINUE;
}

TransStatus EmitBranch(TransContext& ctx, const DecodedInst& inst, CondCode cc) {
    const IrTemp lhs = ctx.ir.EmitReadGpr(inst.rs1);
    const IrTemp rhs = ctx.ir.EmitReadGpr(inst.rs2);
    const uint16_t retired = static_cast<uint16_t>(ctx.insns_so_far + 1);

    // Slot 0 = fallthrough (`pc + len`), Slot 1 = taken branch (`pc + imm`),
    // allowing independent direct block chaining on both exit paths.
    const size_t br_idx = ctx.ir.EmitBranchCond(cc, lhs, rhs, 0);
    ctx.ir.EmitExitDirect(0, ctx.pc + inst.len, retired);
    const size_t taken_idx = ctx.ir.NextInstIndex();
    ctx.ir.EmitExitDirect(1, ctx.pc + static_cast<uint64_t>(inst.imm), retired);
    ctx.ir.PatchBranchTarget(br_idx, taken_idx);
    return TransStatus::END_BLOCK;
}

std::optional<IrOp> MapRviAluImmOp(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::ADDI:
            return IrOp::ADD;
        case RvOpcode::XORI:
            return IrOp::XOR;
        case RvOpcode::ORI:
            return IrOp::OR;
        case RvOpcode::ANDI:
            return IrOp::AND;
        case RvOpcode::SLLI:
            return IrOp::SHL;
        case RvOpcode::SRLI:
            return IrOp::SHR_U;
        case RvOpcode::SRAI:
            return IrOp::SHR_S;
        case RvOpcode::ADDIW:
            return IrOp::ADD_W;
        case RvOpcode::SLLIW:
            return IrOp::SHL_W;
        case RvOpcode::SRLIW:
            return IrOp::SHR_UW;
        case RvOpcode::SRAIW:
            return IrOp::SHR_SW;
        default:
            return std::nullopt;
    }
}

std::optional<IrOp> MapRviAluRegOp(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::ADD:
            return IrOp::ADD;
        case RvOpcode::SUB:
            return IrOp::SUB;
        case RvOpcode::SLL:
            return IrOp::SHL;
        case RvOpcode::XOR:
            return IrOp::XOR;
        case RvOpcode::SRL:
            return IrOp::SHR_U;
        case RvOpcode::SRA:
            return IrOp::SHR_S;
        case RvOpcode::OR:
            return IrOp::OR;
        case RvOpcode::AND:
            return IrOp::AND;
        case RvOpcode::ADDW:
            return IrOp::ADD_W;
        case RvOpcode::SUBW:
            return IrOp::SUB_W;
        case RvOpcode::SLLW:
            return IrOp::SHL_W;
        case RvOpcode::SRLW:
            return IrOp::SHR_UW;
        case RvOpcode::SRAW:
            return IrOp::SHR_SW;
        default:
            return std::nullopt;
    }
}

std::optional<MemWidth> MapLoadWidth(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::LB:
            return MemWidth::I8;
        case RvOpcode::LH:
            return MemWidth::I16;
        case RvOpcode::LW:
            return MemWidth::I32;
        case RvOpcode::LD:
            return MemWidth::U64;
        case RvOpcode::LBU:
            return MemWidth::U8;
        case RvOpcode::LHU:
            return MemWidth::U16;
        case RvOpcode::LWU:
            return MemWidth::U32;
        default:
            return std::nullopt;
    }
}

std::optional<MemWidth> MapStoreWidth(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::SB:
            return MemWidth::U8;
        case RvOpcode::SH:
            return MemWidth::U16;
        case RvOpcode::SW:
            return MemWidth::U32;
        case RvOpcode::SD:
            return MemWidth::U64;
        default:
            return std::nullopt;
    }
}

std::optional<CondCode> MapBranchCond(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::BEQ:
            return CondCode::EQ;
        case RvOpcode::BNE:
            return CondCode::NE;
        case RvOpcode::BLT:
            return CondCode::LT;
        case RvOpcode::BGE:
            return CondCode::GE;
        case RvOpcode::BLTU:
            return CondCode::LT_U;
        case RvOpcode::BGEU:
            return CondCode::GE_U;
        default:
            return std::nullopt;
    }
}

}  // namespace

TransStatus TranslateRvi(TransContext& ctx, const DecodedInst& inst) {
    switch (inst.op) {
        case RvOpcode::LUI:
            if (inst.rd != 0) {
                ctx.ir.EmitWriteGpr(inst.rd, ctx.ir.EmitConst(static_cast<uint64_t>(inst.imm)));
            }
            return TransStatus::CONTINUE;

        case RvOpcode::AUIPC:
            if (inst.rd != 0) {
                const uint64_t val = ctx.pc + static_cast<uint64_t>(inst.imm);
                ctx.ir.EmitWriteGpr(inst.rd, ctx.ir.EmitConst(val));
            }
            return TransStatus::CONTINUE;

        case RvOpcode::JAL:
            if (inst.rd != 0) {
                ctx.ir.EmitWriteGpr(inst.rd, ctx.ir.EmitConst(ctx.pc + inst.len));
            }
            ctx.ir.EmitExitDirect(0, ctx.pc + static_cast<uint64_t>(inst.imm),
                                  static_cast<uint16_t>(ctx.insns_so_far + 1));
            return TransStatus::END_BLOCK;

        case RvOpcode::JALR: {
            // Compute target `(gpr[rs1] + imm) & ~1ULL` BEFORE updating `rd` so
            // `jalr x1, x1, 0` jumps to the old `x1` rather than the link address.
            const IrTemp sum = EmitEffectiveAddr(ctx, inst.rs1, inst.imm);
            const IrTemp target = ctx.ir.EmitAlu(IrOp::AND, sum, ctx.ir.EmitConst(~uint64_t{1}));
            if (inst.rd != 0) {
                ctx.ir.EmitWriteGpr(inst.rd, ctx.ir.EmitConst(ctx.pc + inst.len));
            }
            ctx.ir.EmitExitIndirect(target, static_cast<uint16_t>(ctx.insns_so_far + 1));
            return TransStatus::END_BLOCK;
        }

        case RvOpcode::SLTI:
            return EmitSetCond(ctx, inst, CondCode::LT, /*is_imm=*/true);
        case RvOpcode::SLTIU:
            return EmitSetCond(ctx, inst, CondCode::LT_U, /*is_imm=*/true);
        case RvOpcode::SLT:
            return EmitSetCond(ctx, inst, CondCode::LT, /*is_imm=*/false);
        case RvOpcode::SLTU:
            return EmitSetCond(ctx, inst, CondCode::LT_U, /*is_imm=*/false);

        case RvOpcode::FENCE:
            // Single-hart Phase 1 executes sequentially on the host; `FENCE` is an
            // architectural NOP that continues the current Translation Block.
            return TransStatus::CONTINUE;

        default:
            break;
    }

    if (const auto cc = MapBranchCond(inst.op)) {
        return EmitBranch(ctx, inst, *cc);
    }
    if (const auto width = MapLoadWidth(inst.op)) {
        return EmitLoad(ctx, inst, *width);
    }
    if (const auto width = MapStoreWidth(inst.op)) {
        return EmitStore(ctx, inst, *width);
    }
    if (const auto ir_op = MapRviAluImmOp(inst.op)) {
        return EmitAluImm(ctx, inst, *ir_op);
    }
    if (const auto ir_op = MapRviAluRegOp(inst.op)) {
        return EmitAluReg(ctx, inst, *ir_op);
    }

    return EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::ILLEGAL_INSTRUCTION), inst.raw);
}

}  // namespace prism
