#pragma once

// =============================================================================
// ir/ir_block.hpp — Flat IR Instruction & Translation Block Representation
// =============================================================================
//
// Defines `IrInst` and `IrBlock`, the linear basic-block container produced by
// the RISC-V translator and consumed identically by the verifier, optimizer,
// printer, reference IR interpreter, register allocator, and ARM64 backend.
//
// OPERAND ENCODING INVARIANTS:
// - `ConstI64`:     `dst`, `imm = value`
// - `Mov`:          `dst`, `src1`
// - `ReadGpr`:      `dst`, `subop = RegIdx (0..31)`
// - `WriteGpr`:     `src1 = value`, `subop = RegIdx (0..31)`
// - `ReadFpr`:      `dst`, `subop = RegIdx (0..31)` (`f0` is normal R/W)
// - `WriteFpr`:     `src1 = value`, `subop = RegIdx (0..31)`
// - `ReadPcPageBase`: `dst` (loads `cpu.pc_page_base`, invariant within a TB)
// - Binary ALU:     `dst`, `src1`, `src2`
// - `Sext32`/`Zext32`: `dst`, `src1`
// - `SetCond`:      `dst`, `src1`, `src2`, `subop = uint8_t(CondCode)`
// - `GuestLoad`:    `dst`, `src1 = vaddr`, `subop = uint8_t(MemWidth)`,
//                   `guest_pc`, `insns_so_far`
// - `GuestStore`:   `src1 = vaddr`, `src2 = val`, `subop = uint8_t(MemWidth)`,
//                   `guest_pc`, `insns_so_far`
// - `BranchCond`:   `src1`, `src2`, `subop = uint8_t(CondCode)`,
//                   `imm = target IR instruction index` (strictly forward:
//                   `current_idx < imm < block.insts.size()`)
// - `ExitDirect`:   `subop = exit_slot (0 or 1)`, `imm = constant next_pc`,
//                   `insns_so_far = guest insns retired on this exit`
// - `ExitIndirect`: `src1 = dynamic next_pc temp`,
//                   `insns_so_far = guest insns retired on this exit`
// - `ExitTrap`:     no temps; unchainable terminator after a trap helper call,
//                   `insns_so_far = guest insns retired prior to the trap`
// - `CallHelper`:   `imm = uintptr_t(fn_ptr)`, `subop = uint8_t(CallHelperEffect)`,
//                   `helper_argc = 0..4`, `helper_args[0..helper_argc-1]`, optional
//                   `dst` (`kInvalidTemp` if void/unused), `guest_pc`, `insns_so_far`.
//                   All C-ABI helpers follow:
//                   `uint64_t fn(CpuState*, uint64_t a0, a1, a2, a3)`.
// - `Fence`:        no temps; emits full inner-shareable memory barrier (`dmb ish`).
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/types.hpp"
#include "ir/ir_op.hpp"

namespace prism {

// Single 3-address flat IR instruction inside an `IrBlock`.
struct IrInst {
  IrOp op = IrOp::CONST_I64;   // Operation code.
  IrTemp dst = kInvalidTemp;   // Destination virtual temp (`kInvalidTemp` if none).
  IrTemp src1 = kInvalidTemp;  // First source temp (`kInvalidTemp` if unused).
  IrTemp src2 = kInvalidTemp;  // Second source temp (`kInvalidTemp` if unused).
  uint64_t imm = 0;            // 64-bit constant, target PC, branch IR idx, or fn ptr.
  uint64_t guest_pc = 0;       // Faulting guest instruction PC for precise traps.
  uint16_t insns_so_far = 0;   // Guest instructions retired prior to op (or at exit).
  uint8_t subop = 0;           // `RegIdx`, `CondCode`, `MemWidth`, or exit slot (0/1).
  uint8_t helper_argc = 0;     // Active argument count in `helper_args` (`0..4`).
  IrTemp helper_args[4] = {    // Argument temporaries passed to `CallHelper`.
                           kInvalidTemp, kInvalidTemp, kInvalidTemp, kInvalidTemp};
};

// Single-entry, multiple-exit Translation Block represented as flat linear IR.
struct IrBlock {
  Addr start_pc = 0;  // Guest start PC of this Translation Block (page offset used when pcrel).
  uint32_t guest_insn_count = 0;  // Max guest instructions retired by this TB (budget unit).
  uint16_t temp_count = 0;        // Number of allocated `IrTemp` IDs (`0..temp_count-1`).
  bool temp_overflow = false;     // Set when `IrBuilder` exhausted `kInvalidTemp`.
  bool pcrel = false;  // True when TB is VA-page-independent (anchored on `cpu.pc_page_base`).
  std::vector<IrInst> insts;  // Linear instruction stream ending in an `Exit*` op.
};

// Invokes `fn(IrTemp)` for every source temporary read by `inst`, driven by the
// centralized `kIrOpTable` so verifier, optimizer, register allocator, and JIT
// backends never maintain divergent per-opcode operand switches.
template <typename Fn>
inline void ForEachIrUse(const IrInst& inst, Fn&& fn) {
  if (inst.op == IrOp::CALL_HELPER) {
    const uint8_t argc = std::min<uint8_t>(inst.helper_argc, 4U);
    for (uint8_t i = 0; i < argc; ++i) {
      fn(inst.helper_args[i]);
    }
    return;
  }

  const uint8_t num_srcs = GetIrOpDesc(inst.op).num_srcs;
  if (num_srcs >= 1U) {
    fn(inst.src1);
  }
  if (num_srcs >= 2U) {
    fn(inst.src2);
  }
}

}  // namespace prism
