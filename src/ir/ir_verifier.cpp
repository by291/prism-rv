// =============================================================================
// ir/ir_verifier.cpp — Flat IR Verifier Implementation
// =============================================================================

#include "ir/ir_verifier.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism {

namespace {

bool fail(std::string* err, std::string message) {
    if (err != nullptr) {
        *err = std::move(message);
    }
    return false;
}

bool check_temp_defined(IrTemp temp, size_t inst_idx, uint16_t temp_count,
                        const std::vector<bool>& defined, const char* role, std::string* err) {
    if (temp == kInvalidTemp || temp >= temp_count) {
        return fail(err, fmt::format("inst[{}]: {} temp {} out of bounds (temp_count={})", inst_idx,
                                     role, temp, temp_count));
    }
    if (!defined[temp]) {
        return fail(err,
                    fmt::format("inst[{}]: use-before-def for {} temp t{}", inst_idx, role, temp));
    }
    return true;
}

}  // namespace

bool verify_ir(const IrBlock& block, std::string* err) {
    if (block.insts.empty()) {
        return fail(err, "IrBlock contains no instructions");
    }
    if (block.temp_count > kInvalidTemp) {
        return fail(err, fmt::format("temp_count {} collides with kInvalidTemp", block.temp_count));
    }

    const size_t n = block.insts.size();
    std::vector<bool> defined(block.temp_count, false);
    std::vector<bool> is_branch_target(n, false);

    for (size_t i = 0; i < n; ++i) {
        const IrInst& inst = block.insts[i];
        if (!is_valid_ir_op(inst.op)) {
            return fail(err,
                        fmt::format("inst[{}]: unknown IrOp {}", i, static_cast<int>(inst.op)));
        }

        // Validate required source temporaries and opcode-specific metadata.
        switch (inst.op) {
            case IrOp::ConstI64:
                break;

            case IrOp::Mov:
            case IrOp::Sext32:
            case IrOp::Zext32:
                if (!check_temp_defined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::ReadGpr:
                if (inst.subop >= kNumGprs) {
                    return fail(err,
                                fmt::format("inst[{}]: invalid ReadGpr reg x{}", i, inst.subop));
                }
                break;

            case IrOp::WriteGpr:
                if (inst.subop >= kNumGprs) {
                    return fail(err,
                                fmt::format("inst[{}]: invalid WriteGpr reg x{}", i, inst.subop));
                }
                if (!check_temp_defined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::SetCond:
                if (inst.subop > static_cast<uint8_t>(CondCode::GeU)) {
                    return fail(err, fmt::format("inst[{}]: invalid CondCode {}", i, inst.subop));
                }
                [[fallthrough]];

            case IrOp::Add:
            case IrOp::Sub:
            case IrOp::Mul:
            case IrOp::MulH:
            case IrOp::MulHU:
            case IrOp::MulHSU:
            case IrOp::Div:
            case IrOp::DivU:
            case IrOp::Rem:
            case IrOp::RemU:
            case IrOp::And:
            case IrOp::Or:
            case IrOp::Xor:
            case IrOp::Shl:
            case IrOp::ShrU:
            case IrOp::ShrS:
            case IrOp::AddW:
            case IrOp::SubW:
            case IrOp::MulW:
            case IrOp::DivW:
            case IrOp::DivUW:
            case IrOp::RemW:
            case IrOp::RemUW:
            case IrOp::ShlW:
            case IrOp::ShrUW:
            case IrOp::ShrSW:
                if (!check_temp_defined(inst.src1, i, block.temp_count, defined, "src1", err) ||
                    !check_temp_defined(inst.src2, i, block.temp_count, defined, "src2", err)) {
                    return false;
                }
                break;

            case IrOp::GuestLoad:
                if (inst.subop > static_cast<uint8_t>(MemWidth::U64)) {
                    return fail(err, fmt::format("inst[{}]: invalid MemWidth {}", i, inst.subop));
                }
                if (!check_temp_defined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::GuestStore:
                if (inst.subop > static_cast<uint8_t>(MemWidth::U64)) {
                    return fail(err, fmt::format("inst[{}]: invalid MemWidth {}", i, inst.subop));
                }
                if (!check_temp_defined(inst.src1, i, block.temp_count, defined, "src1", err) ||
                    !check_temp_defined(inst.src2, i, block.temp_count, defined, "src2", err)) {
                    return false;
                }
                break;

            case IrOp::BranchCond:
                if (inst.subop > static_cast<uint8_t>(CondCode::GeU)) {
                    return fail(err, fmt::format("inst[{}]: invalid CondCode {}", i, inst.subop));
                }
                if (!check_temp_defined(inst.src1, i, block.temp_count, defined, "src1", err) ||
                    !check_temp_defined(inst.src2, i, block.temp_count, defined, "src2", err)) {
                    return false;
                }
                if (inst.imm <= i || inst.imm >= n) {
                    return fail(err, fmt::format("inst[{}]: invalid forward BranchCond target {}",
                                                 i, inst.imm));
                }
                is_branch_target[static_cast<size_t>(inst.imm)] = true;
                break;

            case IrOp::ExitDirect:
                if (inst.subop >= 2) {
                    return fail(err,
                                fmt::format("inst[{}]: invalid ExitDirect slot {}", i, inst.subop));
                }
                break;

            case IrOp::ExitIndirect:
                if (!check_temp_defined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::CallHelper:
                if (inst.imm == 0) {
                    return fail(err,
                                fmt::format("inst[{}]: CallHelper target function is null", i));
                }
                if (inst.helper_argc > 4) {
                    return fail(
                        err, fmt::format("inst[{}]: CallHelper argc {} > 4", i, inst.helper_argc));
                }
                for (uint8_t arg_idx = 0; arg_idx < inst.helper_argc; ++arg_idx) {
                    if (!check_temp_defined(inst.helper_args[arg_idx], i, block.temp_count, defined,
                                            "helper_arg", err)) {
                        return false;
                    }
                }
                break;
        }

        // Validate destination slot AFTER checking inputs so self-referential defs
        // (`Add t0, t0, t1` without prior `t0`) are caught as use-before-def.
        if (ir_op_requires_dst(inst.op)) {
            if (inst.dst == kInvalidTemp || inst.dst >= block.temp_count) {
                return fail(err, fmt::format("inst[{}]: dst temp {} out of bounds (temp_count={})",
                                             i, inst.dst, block.temp_count));
            }
            defined[inst.dst] = true;
        } else if (inst.op == IrOp::CallHelper) {
            if (inst.dst != kInvalidTemp) {
                if (inst.dst >= block.temp_count) {
                    return fail(
                        err, fmt::format("inst[{}]: dst temp {} out of bounds (temp_count={})", i,
                                         inst.dst, block.temp_count));
                }
                defined[inst.dst] = true;
            }
        } else if (inst.dst != kInvalidTemp) {
            return fail(err, fmt::format("inst[{}]: op '{}' must have dst=kInvalidTemp", i,
                                         ir_op_name(inst.op)));
        }
    }

    // Ensure the block ends cleanly in a terminator and no unreachable tail sits
    // immediately after an earlier terminator without a branch target label.
    if (!ir_op_is_terminator(block.insts.back().op)) {
        return fail(err, "IrBlock missing ExitDirect/ExitIndirect terminator");
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        if (ir_op_is_terminator(block.insts[i].op) && !is_branch_target[i + 1]) {
            return fail(err,
                        fmt::format("inst[{}]: unreachable instruction after terminator", i + 1));
        }
    }

    return true;
}

}  // namespace prism