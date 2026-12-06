// =============================================================================
// ir/ir_verifier.cpp — Strict-SSA, Path-Sensitive Flat IR Verifier
// =============================================================================
//
// Enforces all structural and dataflow invariants on an `IrBlock`:
//   1. Non-empty block without `temp_overflow`, ending in a valid terminator
//      (`EXIT_DIRECT`, `EXIT_INDIRECT`, or `EXIT_TRAP`), with no unreachable
//      instructions after an earlier terminator.
//   2. Strict SSA: every virtual temporary `IrTemp` (`0..temp_count-1`) is
//      defined at most once within the block.
//   3. Path-sensitive use-before-def across forward `BRANCH_COND` edges: a temp
//      is valid at instruction `i` only if it is defined on ALL control-flow
//      paths reaching `i` (intersection across incoming branch edges and
//      fallthrough from `i - 1`).
//   4. Unique `EXIT_DIRECT` patch slots (`slot 0` and `slot 1` each used at
//      most once per block) and valid opcode-specific `subop`/`imm` fields.
//   5. For PC-relative (`block.pcrel`) blocks, every trapping op's `guest_pc`
//      lies on the same 4 KiB virtual page as `block.start_pc`.
// =============================================================================

#include "ir/ir_verifier.hpp"

#include <fmt/format.h>

#include <array>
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
                      const std::vector<uint8_t>& defined, const char* role, std::string* err) {
  if (temp == kInvalidTemp || temp >= temp_count) {
    return Fail(err, fmt::format("inst[{}]: {} temp {} out of bounds (temp_count={})", inst_idx,
                                 role, temp, temp_count));
  }
  if (defined[temp] == 0U) {
    return Fail(err, fmt::format("inst[{}]: use-before-def for {} temp t{}", inst_idx, role, temp));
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

  const size_t n = block.insts.size();
  const uint16_t tc = block.temp_count;
  const uint64_t start_page = block.start_pc & ~kPageMask;

  // `ever_defined` enforces strict single-definition SSA across the entire block.
  // `cur_defined` tracks temps guaranteed defined along ALL paths reaching `i`,
  // updated at `BRANCH_COND` targets via set intersection over incoming edges.
  std::vector<uint8_t> ever_defined(tc, 0U);
  std::vector<uint8_t> cur_defined(tc, 0U);
  std::vector<uint8_t> has_incoming(n, 0U);
  std::vector<std::vector<uint8_t>> incoming_defined;

  std::array<bool, 2> exit_direct_slot_used = {false, false};
  bool prev_falls_through = false;

  for (size_t i = 0; i < n; ++i) {
    const IrInst& inst = block.insts[i];

    // Merge incoming control-flow paths reaching instruction `i`.
    if (i > 0U) {
      if (has_incoming[i] != 0U) {
        const std::vector<uint8_t>& branch_in = incoming_defined[i];
        if (prev_falls_through) {
          for (uint16_t t = 0; t < tc; ++t) {
            cur_defined[t] = static_cast<uint8_t>(cur_defined[t] & branch_in[t]);
          }
        } else {
          cur_defined = branch_in;
        }
      } else if (!prev_falls_through) {
        return Fail(err, fmt::format("inst[{}]: unreachable instruction after terminator", i));
      }
    }

    if (!IsValidIrOp(inst.op)) {
      return Fail(err, fmt::format("inst[{}]: unknown IrOp {}", i, static_cast<int>(inst.op)));
    }

    // Validate opcode-specific metadata and control-flow constraints.
    switch (inst.op) {
      case IrOp::READ_GPR:
      case IrOp::WRITE_GPR:
        if (inst.subop >= kNumGprs) {
          return Fail(
              err, fmt::format("inst[{}]: invalid {} reg x{}", i, IrOpName(inst.op), inst.subop));
        }
        break;

      case IrOp::READ_FPR:
      case IrOp::WRITE_FPR:
        if (inst.subop >= kNumFprs) {
          return Fail(
              err, fmt::format("inst[{}]: invalid {} reg f{}", i, IrOpName(inst.op), inst.subop));
        }
        break;

      case IrOp::SET_COND:
        if (inst.subop > static_cast<uint8_t>(CondCode::GE_U)) {
          return Fail(err, fmt::format("inst[{}]: invalid CondCode {}", i, inst.subop));
        }
        break;

      case IrOp::GUEST_LOAD:
      case IrOp::GUEST_STORE:
        if (inst.subop > static_cast<uint8_t>(MemWidth::U64)) {
          return Fail(err, fmt::format("inst[{}]: invalid MemWidth {}", i, inst.subop));
        }
        break;

      case IrOp::BRANCH_COND:
        if (inst.subop > static_cast<uint8_t>(CondCode::GE_U)) {
          return Fail(err, fmt::format("inst[{}]: invalid CondCode {}", i, inst.subop));
        }
        if (inst.imm <= i || inst.imm >= n) {
          return Fail(err,
                      fmt::format("inst[{}]: invalid forward BranchCond target {}", i, inst.imm));
        }
        break;

      case IrOp::EXIT_DIRECT:
        if (inst.subop >= 2U) {
          return Fail(err, fmt::format("inst[{}]: invalid ExitDirect slot {}", i, inst.subop));
        }
        if (exit_direct_slot_used[inst.subop]) {
          return Fail(err, fmt::format("inst[{}]: duplicate ExitDirect slot {}", i, inst.subop));
        }
        exit_direct_slot_used[inst.subop] = true;
        break;

      case IrOp::CALL_HELPER:
        if (inst.imm == 0U) {
          return Fail(err, fmt::format("inst[{}]: CallHelper target function is null", i));
        }
        if (inst.helper_argc > 4U) {
          return Fail(err, fmt::format("inst[{}]: CallHelper argc {} > 4", i, inst.helper_argc));
        }
        if (inst.subop > static_cast<uint8_t>(CallHelperEffect::PRESERVES_GPR)) {
          return Fail(err, fmt::format("inst[{}]: invalid CallHelperEffect {}", i, inst.subop));
        }
        break;

      case IrOp::FENCE:
        if (inst.src1 != kInvalidTemp || inst.src2 != kInvalidTemp) {
          return Fail(err, fmt::format("inst[{}]: Fence must not specify src1/src2", i));
        }
        break;

      default:
        break;
    }

    // In a PC-relative block, every trapping op's `guest_pc` must lie on the
    // same 4 KiB page as `block.start_pc` so `pc_page_base + (guest_pc & 0xFFF)`
    // reconstructs the exact relocated faulting VA.
    if (block.pcrel && IrOpCanTrap(inst.op) && ((inst.guest_pc & ~kPageMask) != start_page)) {
      return Fail(err, fmt::format("inst[{}]: pcrel {} guest_pc 0x{:x} off start page 0x{:x}", i,
                                   IrOpName(inst.op), inst.guest_pc, start_page));
    }

    // Validate all source temporaries via the centralized `ForEachIrUse` helper
    // BEFORE recording `inst.dst`, catching self-referential use-before-def.
    bool src_ok = true;
    const char* src_role = (inst.op == IrOp::CALL_HELPER) ? "helper_arg" : "src";
    ForEachIrUse(inst, [&](IrTemp src) {
      if (src_ok && !CheckTempDefined(src, i, tc, cur_defined, src_role, err)) {
        src_ok = false;
      }
    });
    if (!src_ok) {
      return false;
    }

    // Propagate `cur_defined` along a forward `BRANCH_COND` edge into `target`.
    if (inst.op == IrOp::BRANCH_COND) {
      const size_t target = static_cast<size_t>(inst.imm);
      if (incoming_defined.empty()) {
        incoming_defined.resize(n);
      }
      if (has_incoming[target] == 0U) {
        incoming_defined[target] = cur_defined;
        has_incoming[target] = 1U;
      } else {
        std::vector<uint8_t>& target_in = incoming_defined[target];
        for (uint16_t t = 0; t < tc; ++t) {
          target_in[t] = static_cast<uint8_t>(target_in[t] & cur_defined[t]);
        }
      }
    }

    // Validate destination slot and enforce strict single-definition SSA.
    const IrOpDstKind dst_kind = GetIrOpDesc(inst.op).dst_kind;
    if (dst_kind == IrOpDstKind::REQUIRED ||
        (dst_kind == IrOpDstKind::OPTIONAL && inst.dst != kInvalidTemp)) {
      if (inst.dst == kInvalidTemp || inst.dst >= tc) {
        return Fail(err, fmt::format("inst[{}]: dst temp {} out of bounds (temp_count={})", i,
                                     inst.dst, tc));
      }
      if (ever_defined[inst.dst] != 0U) {
        return Fail(
            err, fmt::format("inst[{}]: strict SSA violation: duplicate def of t{}", i, inst.dst));
      }
      ever_defined[inst.dst] = 1U;
      cur_defined[inst.dst] = 1U;
    } else if (inst.dst != kInvalidTemp) {
      return Fail(
          err, fmt::format("inst[{}]: op '{}' must have dst=kInvalidTemp", i, IrOpName(inst.op)));
    }

    prev_falls_through = !IrOpIsTerminator(inst.op);
  }

  // Ensure the block ends cleanly in a terminator.
  if (!IrOpIsTerminator(block.insts.back().op)) {
    return Fail(err, "IrBlock missing ExitDirect/ExitIndirect/ExitTrap terminator");
  }

  return true;
}

}  // namespace prism
