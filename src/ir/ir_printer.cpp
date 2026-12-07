// =============================================================================
// ir/ir_printer.cpp — Deterministic Flat IR Printer Implementation
// =============================================================================

#include "ir/ir_printer.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <string>

namespace prism {

namespace {

std::string FormatTemp(IrTemp temp) {
  if (temp == kInvalidTemp) {
    return "<invalid>";
  }
  return fmt::format("t{}", temp);
}

std::string FormatCond(uint8_t subop) {
  if (subop > static_cast<uint8_t>(CondCode::GE_U)) {
    return fmt::format("?({})", subop);
  }
  return std::string(CondCodeName(static_cast<CondCode>(subop)));
}

std::string FormatWidth(uint8_t subop) {
  if (subop > static_cast<uint8_t>(MemWidth::U64)) {
    return fmt::format("?({})", subop);
  }
  return std::string(MemWidthName(static_cast<MemWidth>(subop)));
}

}  // namespace

std::string PrintIr(const IrBlock& block) {
  std::string out =
      fmt::format("block 0x{:016x} (insns={}, temps={}{}):\n", block.start_pc,
                  block.guest_insn_count, block.temp_count, block.pcrel ? ", pcrel" : "");

  for (size_t i = 0; i < block.insts.size(); ++i) {
    const IrInst& inst = block.insts[i];
    out += fmt::format("  [{}] ", i);

    switch (inst.op) {
      case IrOp::CONST_I64:
        out += fmt::format("{} = const.i64 0x{:x}\n", FormatTemp(inst.dst), inst.imm);
        break;

      case IrOp::MOV:
      case IrOp::SEXT32:
      case IrOp::ZEXT32:
        out += fmt::format("{} = {} {}\n", FormatTemp(inst.dst), IrOpName(inst.op),
                           FormatTemp(inst.src1));
        break;

      case IrOp::READ_GPR:
        out += fmt::format("{} = read_gpr x{}\n", FormatTemp(inst.dst), inst.subop);
        break;

      case IrOp::WRITE_GPR:
        out += fmt::format("write_gpr x{}, {}\n", inst.subop, FormatTemp(inst.src1));
        break;

      case IrOp::READ_FPR:
        out += fmt::format("{} = read_fpr f{}\n", FormatTemp(inst.dst), inst.subop);
        break;

      case IrOp::WRITE_FPR:
        out += fmt::format("write_fpr f{}, {}\n", inst.subop, FormatTemp(inst.src1));
        break;

      case IrOp::READ_PC_PAGE_BASE:
        out += fmt::format("{} = read_pc_page_base\n", FormatTemp(inst.dst));
        break;

      case IrOp::SET_COND:
        out += fmt::format("{} = set_cond.{} {}, {}\n", FormatTemp(inst.dst),
                           FormatCond(inst.subop), FormatTemp(inst.src1), FormatTemp(inst.src2));
        break;

      case IrOp::GUEST_LOAD:
        out += fmt::format("{} = guest_load.{} [{}] ; pc=0x{:x} insns={}\n", FormatTemp(inst.dst),
                           FormatWidth(inst.subop), FormatTemp(inst.src1), inst.guest_pc,
                           inst.insns_so_far);
        break;

      case IrOp::GUEST_STORE:
        out += fmt::format("guest_store.{} [{}], {} ; pc=0x{:x} insns={}\n",
                           FormatWidth(inst.subop), FormatTemp(inst.src1), FormatTemp(inst.src2),
                           inst.guest_pc, inst.insns_so_far);
        break;

      case IrOp::CBO_ZERO:
        out += fmt::format("cbo.zero [{}] ; pc=0x{:x} insns={}\n", FormatTemp(inst.src1),
                           inst.guest_pc, inst.insns_so_far);
        break;

      case IrOp::BRANCH_COND:
        out += fmt::format("br_cond.{} {}, {}, @{}\n", FormatCond(inst.subop),
                           FormatTemp(inst.src1), FormatTemp(inst.src2), inst.imm);
        break;

      case IrOp::EXIT_DIRECT:
        if (block.pcrel) {
          const int64_t rel = static_cast<int64_t>(inst.imm);
          const char sign = (rel < 0) ? '-' : '+';
          const uint64_t mag = (rel < 0) ? (uint64_t{0} - inst.imm) : inst.imm;
          out += fmt::format("exit_direct slot={}, rel={}0x{:x}, insns={}\n", inst.subop, sign, mag,
                             inst.insns_so_far);
        } else {
          out += fmt::format("exit_direct slot={}, next_pc=0x{:08x}, insns={}\n", inst.subop,
                             inst.imm, inst.insns_so_far);
        }
        break;

      case IrOp::EXIT_INDIRECT:
        out += fmt::format("exit_indirect next_pc={}, insns={}\n", FormatTemp(inst.src1),
                           inst.insns_so_far);
        break;

      case IrOp::EXIT_TRAP:
        out += fmt::format("exit_trap insns={}\n", inst.insns_so_far);
        break;

      case IrOp::CALL_HELPER: {
        std::string args_str;
        const uint8_t argc = inst.helper_argc <= 4 ? inst.helper_argc : 4;
        for (uint8_t a = 0; a < argc; ++a) {
          if (a > 0) {
            args_str += ", ";
          }
          args_str += FormatTemp(inst.helper_args[a]);
        }
        if (inst.dst != kInvalidTemp) {
          out += fmt::format("{} = ", FormatTemp(inst.dst));
        }
        out += fmt::format("call_helper 0x{:x}({}) ; pc=0x{:x} insns={}\n", inst.imm, args_str,
                           inst.guest_pc, inst.insns_so_far);
        break;
      }

      case IrOp::FENCE:
        out += "fence\n";
        break;

      default:
        if (IrOpIsBinaryAlu(inst.op)) {
          out += fmt::format("{} = {} {}, {}\n", FormatTemp(inst.dst), IrOpName(inst.op),
                             FormatTemp(inst.src1), FormatTemp(inst.src2));
        } else if (IrOpIsUnaryAlu(inst.op)) {
          out += fmt::format("{} = {} {}\n", FormatTemp(inst.dst), IrOpName(inst.op),
                             FormatTemp(inst.src1));
        } else {
          out += fmt::format("unknown_op({})\n", static_cast<unsigned>(inst.op));
        }
        break;
    }
  }

  return out;
}

}  // namespace prism