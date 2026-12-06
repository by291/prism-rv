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
IrTemp emit_effective_addr(TransContext& ctx, RegIdx rs1, int64_t imm) {
    const IrTemp base = ctx.ir.emit_read_gpr(rs1);
    if (imm == 0) {
        return base;
    }
    const IrTemp offset = ctx.ir.emit_const(static_cast<uint64_t>(imm));
    return ctx.ir.emit_alu(IrOp::Add, base, offset);
}

TransStatus emit_alu_imm(TransContext& ctx, const DecodedInst& inst, IrOp op) {
    if (inst.rd == 0) {
        return TransStatus::Continue;
    }
    const IrTemp lhs = ctx.ir.emit_read_gpr(inst.rs1);
    const IrTemp rhs = ctx.ir.emit_const(static_cast<uint64_t>(inst.imm));
    const IrTemp res = ctx.ir.emit_alu(op, lhs, rhs);
    ctx.ir.emit_write_gpr(inst.rd, res);
    return TransStatus::Continue;
}

TransStatus emit_alu_reg(TransContext& ctx, const DecodedInst& inst, IrOp op) {
    if (inst.rd == 0) {
        return TransStatus::Continue;
    }
    const IrTemp lhs = ctx.ir.emit_read_gpr(inst.rs1);
    const IrTemp rhs = ctx.ir.emit_read_gpr(inst.rs2);
    const IrTemp res = ctx.ir.emit_alu(op, lhs, rhs);
    ctx.ir.emit_write_gpr(inst.rd, res);
    return TransStatus::Continue;
}

TransStatus emit_set_cond(TransContext& ctx, const DecodedInst& inst, CondCode cc, bool is_imm) {
    if (inst.rd == 0) {
        return TransStatus::Continue;
    }
    const IrTemp lhs = ctx.ir.emit_read_gpr(inst.rs1);
    const IrTemp rhs = is_imm ? ctx.ir.emit_const(static_cast<uint64_t>(inst.imm))
                              : ctx.ir.emit_read_gpr(inst.rs2);
    const IrTemp res = ctx.ir.emit_set_cond(cc, lhs, rhs);
    ctx.ir.emit_write_gpr(inst.rd, res);
    return TransStatus::Continue;
}

TransStatus emit_load(TransContext& ctx, const DecodedInst& inst, MemWidth width) {
    // Always emit `GuestLoad` even when `rd == x0` because loads can fault or
    // trigger MMIO read side effects; only the destination writeback is dropped.
    const IrTemp vaddr = emit_effective_addr(ctx, inst.rs1, inst.imm);
    const IrTemp loaded = ctx.ir.emit_guest_load(width, vaddr);
    if (inst.rd != 0) {
        ctx.ir.emit_write_gpr(inst.rd, loaded);
    }
    return TransStatus::Continue;
}

TransStatus emit_store(TransContext& ctx, const DecodedInst& inst, MemWidth width) {
    const IrTemp vaddr = emit_effective_addr(ctx, inst.rs1, inst.imm);
    const IrTemp val = ctx.ir.emit_read_gpr(inst.rs2);
    ctx.ir.emit_guest_store(width, vaddr, val);
    return TransStatus::Continue;
}

TransStatus emit_branch(TransContext& ctx, const DecodedInst& inst, CondCode cc) {
    const IrTemp lhs = ctx.ir.emit_read_gpr(inst.rs1);
    const IrTemp rhs = ctx.ir.emit_read_gpr(inst.rs2);
    const uint16_t retired = static_cast<uint16_t>(ctx.insns_so_far + 1);

    // Slot 0 = fallthrough (`pc + len`), Slot 1 = taken branch (`pc + imm`),
    // allowing independent direct block chaining on both exit paths.
    const size_t br_idx = ctx.ir.emit_branch_cond(cc, lhs, rhs, 0);
    ctx.ir.emit_exit_direct(0, ctx.pc + inst.len, retired);
    const size_t taken_idx = ctx.ir.next_inst_index();
    ctx.ir.emit_exit_direct(1, ctx.pc + static_cast<uint64_t>(inst.imm), retired);
    ctx.ir.patch_branch_target(br_idx, taken_idx);
    return TransStatus::EndBlock;
}

std::optional<IrOp> map_rvi_alu_imm_op(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::Addi:
            return IrOp::Add;
        case RvOpcode::Xori:
            return IrOp::Xor;
        case RvOpcode::Ori:
            return IrOp::Or;
        case RvOpcode::Andi:
            return IrOp::And;
        case RvOpcode::Slli:
            return IrOp::Shl;
        case RvOpcode::Srli:
            return IrOp::ShrU;
        case RvOpcode::Srai:
            return IrOp::ShrS;
        case RvOpcode::Addiw:
            return IrOp::AddW;
        case RvOpcode::Slliw:
            return IrOp::ShlW;
        case RvOpcode::Srliw:
            return IrOp::ShrUW;
        case RvOpcode::Sraiw:
            return IrOp::ShrSW;
        default:
            return std::nullopt;
    }
}

std::optional<IrOp> map_rvi_alu_reg_op(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::Add:
            return IrOp::Add;
        case RvOpcode::Sub:
            return IrOp::Sub;
        case RvOpcode::Sll:
            return IrOp::Shl;
        case RvOpcode::Xor:
            return IrOp::Xor;
        case RvOpcode::Srl:
            return IrOp::ShrU;
        case RvOpcode::Sra:
            return IrOp::ShrS;
        case RvOpcode::Or:
            return IrOp::Or;
        case RvOpcode::And:
            return IrOp::And;
        case RvOpcode::Addw:
            return IrOp::AddW;
        case RvOpcode::Subw:
            return IrOp::SubW;
        case RvOpcode::Sllw:
            return IrOp::ShlW;
        case RvOpcode::Srlw:
            return IrOp::ShrUW;
        case RvOpcode::Sraw:
            return IrOp::ShrSW;
        default:
            return std::nullopt;
    }
}

std::optional<MemWidth> map_load_width(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::Lb:
            return MemWidth::I8;
        case RvOpcode::Lh:
            return MemWidth::I16;
        case RvOpcode::Lw:
            return MemWidth::I32;
        case RvOpcode::Ld:
            return MemWidth::U64;
        case RvOpcode::Lbu:
            return MemWidth::U8;
        case RvOpcode::Lhu:
            return MemWidth::U16;
        case RvOpcode::Lwu:
            return MemWidth::U32;
        default:
            return std::nullopt;
    }
}

std::optional<MemWidth> map_store_width(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::Sb:
            return MemWidth::U8;
        case RvOpcode::Sh:
            return MemWidth::U16;
        case RvOpcode::Sw:
            return MemWidth::U32;
        case RvOpcode::Sd:
            return MemWidth::U64;
        default:
            return std::nullopt;
    }
}

std::optional<CondCode> map_branch_cond(RvOpcode op) noexcept {
    switch (op) {
        case RvOpcode::Beq:
            return CondCode::Eq;
        case RvOpcode::Bne:
            return CondCode::Ne;
        case RvOpcode::Blt:
            return CondCode::Lt;
        case RvOpcode::Bge:
            return CondCode::Ge;
        case RvOpcode::Bltu:
            return CondCode::LtU;
        case RvOpcode::Bgeu:
            return CondCode::GeU;
        default:
            return std::nullopt;
    }
}

}  // namespace

TransStatus translate_rvi(TransContext& ctx, const DecodedInst& inst) {
    switch (inst.op) {
        case RvOpcode::Lui:
            if (inst.rd != 0) {
                ctx.ir.emit_write_gpr(inst.rd, ctx.ir.emit_const(static_cast<uint64_t>(inst.imm)));
            }
            return TransStatus::Continue;

        case RvOpcode::Auipc:
            if (inst.rd != 0) {
                const uint64_t val = ctx.pc + static_cast<uint64_t>(inst.imm);
                ctx.ir.emit_write_gpr(inst.rd, ctx.ir.emit_const(val));
            }
            return TransStatus::Continue;

        case RvOpcode::Jal:
            if (inst.rd != 0) {
                ctx.ir.emit_write_gpr(inst.rd, ctx.ir.emit_const(ctx.pc + inst.len));
            }
            ctx.ir.emit_exit_direct(0, ctx.pc + static_cast<uint64_t>(inst.imm),
                                    static_cast<uint16_t>(ctx.insns_so_far + 1));
            return TransStatus::EndBlock;

        case RvOpcode::Jalr: {
            // Compute target `(gpr[rs1] + imm) & ~1ULL` BEFORE updating `rd` so
            // `jalr x1, x1, 0` jumps to the old `x1` rather than the link address.
            const IrTemp sum = emit_effective_addr(ctx, inst.rs1, inst.imm);
            const IrTemp target = ctx.ir.emit_alu(IrOp::And, sum, ctx.ir.emit_const(~uint64_t{1}));
            if (inst.rd != 0) {
                ctx.ir.emit_write_gpr(inst.rd, ctx.ir.emit_const(ctx.pc + inst.len));
            }
            ctx.ir.emit_exit_indirect(target, static_cast<uint16_t>(ctx.insns_so_far + 1));
            return TransStatus::EndBlock;
        }

        case RvOpcode::Slti:
            return emit_set_cond(ctx, inst, CondCode::Lt, /*is_imm=*/true);
        case RvOpcode::Sltiu:
            return emit_set_cond(ctx, inst, CondCode::LtU, /*is_imm=*/true);
        case RvOpcode::Slt:
            return emit_set_cond(ctx, inst, CondCode::Lt, /*is_imm=*/false);
        case RvOpcode::Sltu:
            return emit_set_cond(ctx, inst, CondCode::LtU, /*is_imm=*/false);

        case RvOpcode::Fence:
            // Single-hart Phase 1 executes sequentially on the host; `FENCE` is an
            // architectural NOP that continues the current Translation Block.
            return TransStatus::Continue;

        default:
            break;
    }

    if (const auto cc = map_branch_cond(inst.op)) {
        return emit_branch(ctx, inst, *cc);
    }
    if (const auto width = map_load_width(inst.op)) {
        return emit_load(ctx, inst, *width);
    }
    if (const auto width = map_store_width(inst.op)) {
        return emit_store(ctx, inst, *width);
    }
    if (const auto ir_op = map_rvi_alu_imm_op(inst.op)) {
        return emit_alu_imm(ctx, inst, *ir_op);
    }
    if (const auto ir_op = map_rvi_alu_reg_op(inst.op)) {
        return emit_alu_reg(ctx, inst, *ir_op);
    }

    return emit_trap_exit(ctx, static_cast<uint64_t>(ExceptionCode::IllegalInstruction), inst.raw);
}

}  // namespace prism
