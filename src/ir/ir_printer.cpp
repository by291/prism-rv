// =============================================================================
// ir/ir_printer.cpp — Deterministic Flat IR Printer Implementation
// =============================================================================

#include "ir/ir_printer.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <string>

namespace prism {

namespace {

std::string format_temp(IrTemp temp) {
    if (temp == kInvalidTemp) {
        return "<invalid>";
    }
    return fmt::format("t{}", temp);
}

std::string format_cond(uint8_t subop) {
    if (subop > static_cast<uint8_t>(CondCode::GeU)) {
        return fmt::format("?({})", subop);
    }
    return std::string(cond_code_name(static_cast<CondCode>(subop)));
}

std::string format_width(uint8_t subop) {
    if (subop > static_cast<uint8_t>(MemWidth::U64)) {
        return fmt::format("?({})", subop);
    }
    return std::string(mem_width_name(static_cast<MemWidth>(subop)));
}

}  // namespace

std::string print_ir(const IrBlock& block) {
    std::string out = fmt::format("block 0x{:016x} (insns={}, temps={}):\n", block.start_pc,
                                  block.guest_insn_count, block.temp_count);

    for (size_t i = 0; i < block.insts.size(); ++i) {
        const IrInst& inst = block.insts[i];
        out += fmt::format("  [{}] ", i);

        switch (inst.op) {
            case IrOp::ConstI64:
                out += fmt::format("{} = const.i64 0x{:x}\n", format_temp(inst.dst), inst.imm);
                break;

            case IrOp::Mov:
            case IrOp::Sext32:
            case IrOp::Zext32:
                out += fmt::format("{} = {} {}\n", format_temp(inst.dst), ir_op_name(inst.op),
                                   format_temp(inst.src1));
                break;

            case IrOp::ReadGpr:
                out += fmt::format("{} = read_gpr x{}\n", format_temp(inst.dst), inst.subop);
                break;

            case IrOp::WriteGpr:
                out += fmt::format("write_gpr x{}, {}\n", inst.subop, format_temp(inst.src1));
                break;

            case IrOp::SetCond:
                out += fmt::format("{} = set_cond.{} {}, {}\n", format_temp(inst.dst),
                                   format_cond(inst.subop), format_temp(inst.src1),
                                   format_temp(inst.src2));
                break;

            case IrOp::GuestLoad:
                out += fmt::format("{} = guest_load.{} [{}] ; pc=0x{:x} insns={}\n",
                                   format_temp(inst.dst), format_width(inst.subop),
                                   format_temp(inst.src1), inst.guest_pc, inst.insns_so_far);
                break;

            case IrOp::GuestStore:
                out += fmt::format("guest_store.{} [{}], {} ; pc=0x{:x} insns={}\n",
                                   format_width(inst.subop), format_temp(inst.src1),
                                   format_temp(inst.src2), inst.guest_pc, inst.insns_so_far);
                break;

            case IrOp::BranchCond:
                out += fmt::format("br_cond.{} {}, {}, @{}\n", format_cond(inst.subop),
                                   format_temp(inst.src1), format_temp(inst.src2), inst.imm);
                break;

            case IrOp::ExitDirect:
                out += fmt::format("exit_direct slot={}, next_pc=0x{:08x}, insns={}\n", inst.subop,
                                   inst.imm, inst.insns_so_far);
                break;

            case IrOp::ExitIndirect:
                out += fmt::format("exit_indirect next_pc={}, insns={}\n", format_temp(inst.src1),
                                   inst.insns_so_far);
                break;

            case IrOp::CallHelper: {
                std::string args_str;
                const uint8_t argc = inst.helper_argc <= 4 ? inst.helper_argc : 4;
                for (uint8_t a = 0; a < argc; ++a) {
                    if (a > 0) {
                        args_str += ", ";
                    }
                    args_str += format_temp(inst.helper_args[a]);
                }
                if (inst.dst != kInvalidTemp) {
                    out += fmt::format("{} = ", format_temp(inst.dst));
                }
                out += fmt::format("call_helper 0x{:x}({}) ; pc=0x{:x} insns={}\n", inst.imm,
                                   args_str, inst.guest_pc, inst.insns_so_far);
                break;
            }

            default:
                if (ir_op_is_binary_alu(inst.op)) {
                    out +=
                        fmt::format("{} = {} {}, {}\n", format_temp(inst.dst), ir_op_name(inst.op),
                                    format_temp(inst.src1), format_temp(inst.src2));
                } else {
                    out += fmt::format("unknown_op({})\n", static_cast<unsigned>(inst.op));
                }
                break;
        }
    }

    return out;
}

}  // namespace prism