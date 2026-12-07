#pragma once

// =============================================================================
// ir/ir_interpreter.hpp — Reference Platform-Independent Flat IR Interpreter
// =============================================================================
//
// Evaluates a single `IrBlock` directly against `CpuState` using pluggable
// memory and C-ABI helper hooks (`IrRuntimeHooks`). Strictly intended as a
// clean reference oracle (`--exec=ir-interp` and IR-vs-ARM64-JIT differential
// tests); all guest ISA semantics reside solely in `src/frontend/`.
// =============================================================================

#include <cstdint>
#include <functional>

#include "core/cpu_state.hpp"
#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_op.hpp"

namespace prism {

// C-ABI signature shared by every runtime helper invoked via `IrOp::CallHelper`.
using IrHelperFn = uint64_t (*)(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);

// Runtime callbacks supplying guest memory translation/access and helper calls
// to `run_ir_block`.
struct IrRuntimeHooks {
  // Reads `width` bytes from guest virtual address `vaddr` into `*out`.
  // Returns `false` if a synchronous trap occurred (updating `cpu`).
  std::function<bool(CpuState& cpu, Addr vaddr, MemWidth width, Addr pc, uint16_t insns,
                     uint64_t& out)>
      guest_load;

  // Writes `width` low bytes of `val` to guest virtual address `vaddr`.
  // Returns `false` if a synchronous trap occurred (updating `cpu`).
  std::function<bool(CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, Addr pc,
                     uint16_t insns)>
      guest_store;

  // Zeroes the 64-byte cache block containing guest virtual address `vaddr`
  // (`Zicboz` `cbo.zero`). Returns `false` on synchronous trap (updating `cpu`).
  std::function<bool(CpuState& cpu, Addr vaddr, uint16_t insns, Addr pc)> cbo_zero;

  // Invokes a C-ABI helper `(CpuState*, a0, a1, a2, a3) -> uint64_t`.
  // When left unset, `run_ir_block` invokes `fn` directly via `IrHelperFn`.
  std::function<uint64_t(void* fn, CpuState& cpu, const uint64_t args[4])> invoke_helper;
};

// Executes `block` once against `cpu`, stopping cleanly on any synchronous trap
// (`guest_load`/`guest_store` returning `false` or `cpu.trap_pending`) or upon
// reaching `ExitDirect` / `ExitIndirect`.
void RunIrBlock(const IrBlock& block, CpuState& cpu, const IrRuntimeHooks& hooks);

}  // namespace prism
