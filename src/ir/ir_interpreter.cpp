// =============================================================================
// ir/ir_interpreter.cpp — Reference Flat IR Interpreter Implementation
// =============================================================================

#include "ir/ir_interpreter.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism {

namespace {

uint64_t InvokeHelperDefault(void* fn, CpuState& cpu, const uint64_t args[4],
                             const IrRuntimeHooks& hooks) {
  if (hooks.invoke_helper) {
    return hooks.invoke_helper(fn, cpu, args);
  }
  if (fn == nullptr) {
    return 0;
  }
  return reinterpret_cast<IrHelperFn>(fn)(&cpu, args[0], args[1], args[2], args[3]);
}

}  // namespace

void RunIrBlock(const IrBlock& block, CpuState& cpu, const IrRuntimeHooks& hooks) {
  // Refuse to execute malformed blocks that overflowed the 16-bit temporary ID
  // space (`kInvalidTemp`), preventing out-of-bounds `temps[]` writes in Release
  // builds where `VerifyIr` assertions are compiled out.
  if (block.insts.empty() || block.temp_overflow) {
    return;
  }

  // Keep a stack-resident temporary file for typical TBs to avoid per-block
  // heap allocation during `--exec=ir-interp` execution.
  std::array<uint64_t, 512> inline_temps{};
  std::vector<uint64_t> heap_temps;
  uint64_t* temps = inline_temps.data();
  if (block.temp_count > inline_temps.size()) {
    heap_temps.assign(block.temp_count, 0);
    temps = heap_temps.data();
  }

  size_t ip = 0;
  while (ip < block.insts.size()) {
    const IrInst& inst = block.insts[ip];

    switch (inst.op) {
      case IrOp::CONST_I64:
        temps[inst.dst] = inst.imm;
        break;

      case IrOp::READ_GPR:
        temps[inst.dst] = (inst.subop == 0) ? 0ULL : cpu.gpr[inst.subop];
        break;

      case IrOp::WRITE_GPR:
        if (inst.subop != 0) {
          cpu.gpr[inst.subop] = temps[inst.src1];
        }
        break;

      case IrOp::READ_FPR:
        temps[inst.dst] = cpu.fpr[inst.subop];
        break;

      case IrOp::WRITE_FPR:
        cpu.fpr[inst.subop] = temps[inst.src1];
        break;

      case IrOp::READ_PC_PAGE_BASE:
        temps[inst.dst] = cpu.pc_page_base;
        break;

      case IrOp::MOV:
      case IrOp::SEXT8:
      case IrOp::SEXT16:
      case IrOp::ZEXT16:
      case IrOp::SEXT32:
      case IrOp::ZEXT32:
      case IrOp::CLZ:
      case IrOp::CLZ_W:
      case IrOp::CTZ:
      case IrOp::CTZ_W:
      case IrOp::CPOP:
      case IrOp::CPOP_W:
      case IrOp::REV8:
      case IrOp::ORC_B:
        temps[inst.dst] = EvalIrAlu(inst.op, temps[inst.src1], 0ULL);
        break;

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
      case IrOp::ANDN:
      case IrOp::ORN:
      case IrOp::XNOR:
      case IrOp::MIN:
      case IrOp::MIN_U:
      case IrOp::MAX:
      case IrOp::MAX_U:
      case IrOp::ROL:
      case IrOp::ROR:
      case IrOp::ROL_W:
      case IrOp::ROR_W:
      case IrOp::CLMUL:
      case IrOp::CLMUL_H:
      case IrOp::CLMUL_R:
      case IrOp::CZERO_EQZ:
      case IrOp::CZERO_NEZ:
        temps[inst.dst] = EvalIrAlu(inst.op, temps[inst.src1], temps[inst.src2]);
        break;

      case IrOp::SET_COND:
        temps[inst.dst] =
            EvalIrCond(static_cast<CondCode>(inst.subop), temps[inst.src1], temps[inst.src2])
                ? 1ULL
                : 0ULL;
        break;

      case IrOp::GUEST_LOAD: {
        const Addr vaddr = temps[inst.src1];
        const MemWidth width = static_cast<MemWidth>(inst.subop);
        const Addr fault_pc =
            block.pcrel ? (cpu.pc_page_base + (inst.guest_pc & kPageMask)) : inst.guest_pc;
        if (!hooks.guest_load) {
          cpu.trap_pending = true;
          cpu.pending_trap = TrapCause::Exception(ExceptionCode::LOAD_ACCESS_FAULT, vaddr);
          cpu.pc = fault_pc;
          cpu.instret += inst.insns_so_far;
          return;
        }

        uint64_t loaded = 0;
        const bool ok = hooks.guest_load(cpu, vaddr, width, fault_pc, inst.insns_so_far, loaded);
        if (!ok || cpu.trap_pending) {
          if (!cpu.trap_pending) {
            cpu.trap_pending = true;
          }
          return;
        }
        temps[inst.dst] = NormalizeLoadValue(width, loaded);
        break;
      }

      case IrOp::GUEST_STORE: {
        const Addr vaddr = temps[inst.src1];
        const uint64_t val = temps[inst.src2];
        const MemWidth width = static_cast<MemWidth>(inst.subop);
        const Addr fault_pc =
            block.pcrel ? (cpu.pc_page_base + (inst.guest_pc & kPageMask)) : inst.guest_pc;
        if (!hooks.guest_store) {
          cpu.trap_pending = true;
          cpu.pending_trap = TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr);
          cpu.pc = fault_pc;
          cpu.instret += inst.insns_so_far;
          return;
        }

        const bool ok = hooks.guest_store(cpu, vaddr, val, width, fault_pc, inst.insns_so_far);
        if (!ok || cpu.trap_pending) {
          if (!cpu.trap_pending) {
            cpu.trap_pending = true;
          }
          return;
        }
        break;
      }

      case IrOp::CBO_ZERO: {
        const Addr vaddr = temps[inst.src1];
        const Addr fault_pc =
            block.pcrel ? (cpu.pc_page_base + (inst.guest_pc & kPageMask)) : inst.guest_pc;
        if (!hooks.cbo_zero) {
          cpu.trap_pending = true;
          cpu.pending_trap = TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr);
          cpu.pc = fault_pc;
          cpu.instret += inst.insns_so_far;
          return;
        }

        const bool ok = hooks.cbo_zero(cpu, vaddr, inst.insns_so_far, fault_pc);
        if (!ok || cpu.trap_pending) {
          if (!cpu.trap_pending) {
            cpu.trap_pending = true;
          }
          return;
        }
        break;
      }

      case IrOp::BRANCH_COND:
        if (EvalIrCond(static_cast<CondCode>(inst.subop), temps[inst.src1], temps[inst.src2])) {
          ip = static_cast<size_t>(inst.imm);
          continue;
        }
        break;

      case IrOp::EXIT_DIRECT: {
        // For `pcrel` blocks, `inst.imm` is already the signed delta relative
        // to `pc_page_base` (two's-complement unsigned addition wraps identically).
        const Addr target_pc = block.pcrel ? (cpu.pc_page_base + inst.imm) : inst.imm;
        cpu.pc = target_pc;
        cpu.next_pc = target_pc;
        cpu.instret += inst.insns_so_far;
        return;
      }

      case IrOp::EXIT_INDIRECT: {
        const Addr target_pc = temps[inst.src1];
        cpu.pc = target_pc;
        cpu.next_pc = target_pc;
        cpu.instret += inst.insns_so_far;
        return;
      }

      case IrOp::EXIT_TRAP:
        // Normally unreachable because the preceding `CALL_HELPER(trap)` sets
        // `cpu.trap_pending` and returns early; if a synthetic test stub leaves
        // `trap_pending == false`, retire `insns_so_far` and exit cleanly.
        cpu.next_pc = cpu.pc;
        cpu.instret += inst.insns_so_far;
        return;

      case IrOp::CALL_HELPER: {
        uint64_t args[4] = {0, 0, 0, 0};
        for (uint8_t i = 0; i < inst.helper_argc && i < 4; ++i) {
          args[i] = temps[inst.helper_args[i]];
        }

        void* fn = reinterpret_cast<void*>(inst.imm);
        const uint64_t ret = InvokeHelperDefault(fn, cpu, args, hooks);
        if (cpu.trap_pending) {
          return;
        }
        if (inst.dst != kInvalidTemp) {
          temps[inst.dst] = ret;
        }
        break;
      }

      case IrOp::FENCE:
        std::atomic_thread_fence(std::memory_order_seq_cst);
        break;

      case IrOp::COUNT:
        break;
    }

    ++ip;
  }
}

}  // namespace prism