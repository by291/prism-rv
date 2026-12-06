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

bool Fail(std::string* err, std::string message) {
    if (err != nullptr) {
        *err = std::move(message);
    }
    return false;
}

bool CheckTempDefined(IrTemp temp, size_t inst_idx, uint16_t temp_count,
                      const std::vector<bool>& defined, const char* role, std::string* err) {
    if (temp == kInvalidTemp || temp >= temp_count) {
        return Fail(err, fmt::format("inst[{}]: {} temp {} out of bounds (temp_count={})", inst_idx,
                                     role, temp, temp_count));
    }
    if (!defined[temp]) {
        return Fail(err,
                    fmt::format("inst[{}]: use-before-def for {} temp t{}", inst_idx, role, temp));
    }
    return true;
}

}  // namespace

bool VerifyIr(const IrBlock& block, std::string* err) {
    if (block.insts.empty()) {
        return Fail(err, "IrBlock contains no instructions");
    }
    if (block.temp_overflow) {
        return Fail(err, "IrBlock exceeded maximum virtual temporary count");
    }
    if (block.temp_count > kInvalidTemp) {
        return Fail(err, fmt::format("temp_count {} collides with kInvalidTemp", block.temp_count));
    }

    const size_t n = block.insts.size();
    std::vector<bool> defined(block.temp_count, false);
    std::vector<bool> is_branch_target(n, false);

    for (size_t i = 0; i < n; ++i) {
        const IrInst& inst = block.insts[i];
        if (!IsValidIrOp(inst.op)) {
            return Fail(err,
                        fmt::format("inst[{}]: unknown IrOp {}", i, static_cast<int>(inst.op)));
        }

        // Validate required source temporaries and opcode-specific metadata.
        switch (inst.op) {
            case IrOp::CONST_I64:
                break;

            case IrOp::MOV:
            case IrOp::SEXT32:
            case IrOp::ZEXT32:
                if (!CheckTempDefined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::READ_GPR:
                if (inst.subop >= kNumGprs) {
                    return Fail(err,
                                fmt::format("inst[{}]: invalid ReadGpr reg x{}", i, inst.subop));
                }
                break;

            case IrOp::WRITE_GPR:
                if (inst.subop >= kNumGprs) {
                    return Fail(err,
                                fmt::format("inst[{}]: invalid WriteGpr reg x{}", i, inst.subop));
                }
                if (!CheckTempDefined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::READ_FPR:
                if (inst.subop >= kNumFprs) {
                    return Fail(err,
                                fmt::format("inst[{}]: invalid ReadFpr reg f{}", i, inst.subop));
                }
                break;

            case IrOp::WRITE_FPR:
                if (inst.subop >= kNumFprs) {
                    return Fail(err,
                                fmt::format("inst[{}]: invalid WriteFpr reg f{}", i, inst.subop));
                }
                if (!CheckTempDefined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::SET_COND:
                if (inst.subop > static_cast<uint8_t>(CondCode::GE_U)) {
                    return Fail(err, fmt::format("inst[{}]: invalid CondCode {}", i, inst.subop));
                }
                [[fallthrough]];

            case IrOp::ADD:
            case IrOp::SUB:
            case IrOp::MUL:
            case IrOp::MUL_H:
            case IrOp::MUL_HU:
            case IrOp::MUL_HSU:
            case IrOp::DIV:
            case IrOp::DIV_U:
            case IrOp::REM:
            case IrOp::REM_U:
            case IrOp::AND:
            case IrOp::OR:
            case IrOp::XOR:
            case IrOp::SHL:
            case IrOp::SHR_U:
            case IrOp::SHR_S:
            case IrOp::ADD_W:
            case IrOp::SUB_W:
            case IrOp::MUL_W:
            case IrOp::DIV_W:
            case IrOp::DIV_UW:
            case IrOp::REM_W:
            case IrOp::REM_UW:
            case IrOp::SHL_W:
            case IrOp::SHR_UW:
            case IrOp::SHR_SW:
                if (!CheckTempDefined(inst.src1, i, block.temp_count, defined, "src1", err) ||
                    !CheckTempDefined(inst.src2, i, block.temp_count, defined, "src2", err)) {
                    return false;
                }
                break;

            case IrOp::GUEST_LOAD:
                if (inst.subop > static_cast<uint8_t>(MemWidth::U64)) {
                    return Fail(err, fmt::format("inst[{}]: invalid MemWidth {}", i, inst.subop));
                }
                if (!CheckTempDefined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::GUEST_STORE:
                if (inst.subop > static_cast<uint8_t>(MemWidth::U64)) {
                    return Fail(err, fmt::format("inst[{}]: invalid MemWidth {}", i, inst.subop));
                }
                if (!CheckTempDefined(inst.src1, i, block.temp_count, defined, "src1", err) ||
                    !CheckTempDefined(inst.src2, i, block.temp_count, defined, "src2", err)) {
                    return false;
                }
                break;

            case IrOp::BRANCH_COND:
                if (inst.subop > static_cast<uint8_t>(CondCode::GE_U)) {
                    return Fail(err, fmt::format("inst[{}]: invalid CondCode {}", i, inst.subop));
                }
                if (!CheckTempDefined(inst.src1, i, block.temp_count, defined, "src1", err) ||
                    !CheckTempDefined(inst.src2, i, block.temp_count, defined, "src2", err)) {
                    return false;
                }
                if (inst.imm <= i || inst.imm >= n) {
                    return Fail(err, fmt::format("inst[{}]: invalid forward BranchCond target {}",
                                                 i, inst.imm));
                }
                is_branch_target[static_cast<size_t>(inst.imm)] = true;
                break;

            case IrOp::EXIT_DIRECT:
                if (inst.subop >= 2) {
                    return Fail(err,
                                fmt::format("inst[{}]: invalid ExitDirect slot {}", i, inst.subop));
                }
                break;

            case IrOp::EXIT_INDIRECT:
                if (!CheckTempDefined(inst.src1, i, block.temp_count, defined, "src1", err)) {
                    return false;
                }
                break;

            case IrOp::CALL_HELPER:
                if (inst.imm == 0) {
                    return Fail(err,
                                fmt::format("inst[{}]: CallHelper target function is null", i));
                }
                if (inst.helper_argc > 4) {
                    return Fail(
                        err, fmt::format("inst[{}]: CallHelper argc {} > 4", i, inst.helper_argc));
                }
                for (uint8_t arg_idx = 0; arg_idx < inst.helper_argc; ++arg_idx) {
                    if (!CheckTempDefined(inst.helper_args[arg_idx], i, block.temp_count, defined,
                                          "helper_arg", err)) {
                        return false;
                    }
                }
                break;
        }

        // Validate destination slot AFTER checking inputs so self-referential defs
        // (`Add t0, t0, t1` without prior `t0`) are caught as use-before-def.
        if (IrOpRequiresDst(inst.op)) {
            if (inst.dst == kInvalidTemp || inst.dst >= block.temp_count) {
                return Fail(err, fmt::format("inst[{}]: dst temp {} out of bounds (temp_count={})",
                                             i, inst.dst, block.temp_count));
            }
            defined[inst.dst] = true;
        } else if (inst.op == IrOp::CALL_HELPER) {
            if (inst.dst != kInvalidTemp) {
                if (inst.dst >= block.temp_count) {
                    return Fail(
                        err, fmt::format("inst[{}]: dst temp {} out of bounds (temp_count={})", i,
                                         inst.dst, block.temp_count));
                }
                defined[inst.dst] = true;
            }
        } else if (inst.dst != kInvalidTemp) {
            return Fail(err, fmt::format("inst[{}]: op '{}' must have dst=kInvalidTemp", i,
                                         IrOpName(inst.op)));
        }
    }

    // Ensure the block ends cleanly in a terminator and no unreachable tail sits
    // immediately after an earlier terminator without a branch target label.
    if (!IrOpIsTerminator(block.insts.back().op)) {
        return Fail(err, "IrBlock missing ExitDirect/ExitIndirect terminator");
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        if (IrOpIsTerminator(block.insts[i].op) && !is_branch_target[i + 1]) {
            return Fail(err,
                        fmt::format("inst[{}]: unreachable instruction after terminator", i + 1));
        }
    }

    return true;
}

}  // namespace prism