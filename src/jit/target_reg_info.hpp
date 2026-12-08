#pragma once

// =============================================================================
// jit/target_reg_info.hpp — Target Physical Register Pool & Per-Op Constraints
// =============================================================================
//
// Defines `PhysReg`, `kNoPhysReg`, `OpRegConstraint`, and `TargetRegInfo`,
// decoupling the linear-scan register allocator (`RegAlloc`) from any specific
// host ISA while capturing host-specific allocation constraints cleanly:
//   - Caller-saved vs callee-saved physical register pools.
//   - Per-`IrOp` fixed-register preferences, two-address `tie_dst_to_src1`
//     coalescing hints, `early_clobber_dst` guards, and `clobber_mask`s.
//   - Cold-path `MemSlowStub` live caller-saved preservation toggle so
//     register-constrained ISAs (SysV x86_64) and ARM64 avoid forcing every
//     value live across `GUEST_LOAD`/`GUEST_STORE` into scarce callee-saved GPRs.
//
// ARM64 / AAPCS64 Pool (`MakeArm64TargetRegInfo`):
//   - `caller_saved`: `x0`–`x15` (16 GPRs)
//   - `callee_saved`: `x22`–`x27` (6 GPRs)
//   - Reserved: `x16`/`x17` (scratch), `x18` (Darwin platform), `x19` (`CpuState*`),
//     `x20` (`exec_budget`), `x21` (`tlb_ptr`), `x28` (scratch), `x29`/`x30` (`fp`/`lr`).
//
// SysV x86_64 Pool (`MakeX86_64TargetRegInfo`, Phase 6 preparation):
//   - `caller_saved`: `RAX(0)`, `RCX(1)`, `RDX(2)`, `RSI(6)`, `RDI(7)`, `R8(8)`, `R9(9)` (7 GPRs)
//   - `callee_saved`: `RBX(3)`, `R15(15)` (2 GPRs)
//   - Reserved: `RSP(4)`/`RBP(5)` (stack/frame), `R10(10)`/`R11(11)` (scratch),
//     `R12(12)` (`CpuState*`), `R13(13)` (`exec_budget`), `R14(14)` (`tlb_ptr`).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ir/ir_op.hpp"

namespace prism {

// Host physical general-purpose register encoding (`0..30` on ARM64, `0..15` on x86_64).
using PhysReg = uint8_t;

// Sentinel denoting an unassigned, dead, or spilled virtual temporary's `.reg` field.
inline constexpr PhysReg kNoPhysReg = 0xFF;

// Per-`IrOp` register allocation constraints and coalescing hints ($O(1)$ table lookup).
struct OpRegConstraint {
  // Bitmask of host `PhysReg`s clobbered across this op (`(1ULL << reg)`).
  // Any live interval strictly crossing this instruction cannot hold a clobbered reg.
  uint64_t clobber_mask = 0;

  // Optional preferred physical registers for destination / source operands.
  PhysReg fixed_dst = kNoPhysReg;
  PhysReg fixed_src1 = kNoPhysReg;
  PhysReg fixed_src2 = kNoPhysReg;

  // Prefer allocating `inst.dst` to a dying `inst.src1`'s register (x86_64 2-address ops).
  bool tie_dst_to_src1 = false;

  // True when a 2-address `tie_dst_to_src1` op can also coalesce `inst.dst`
  // into a dying `inst.src2` register without extra moves (symmetric lowering).
  bool commutative_2addr = false;

  // Forbid `inst.dst` from reusing any dying source operand's register at this instruction.
  bool early_clobber_dst = false;
};

// Target-agnostic physical register pool, spill geometry, and per-op constraints
// consumed by `AllocateRegisters`.
struct TargetRegInfo {
  std::vector<PhysReg> caller_saved;  // Clobbered across hot C-ABI helper calls (`CALL_HELPER`).
  std::vector<PhysReg> callee_saved;  // Preserved across C-ABI calls by the shared trampoline.
  uint32_t spill_slot_bytes = 8;      // Byte size of one 64-bit stack spill slot.

  // When true, `GUEST_LOAD`/`GUEST_STORE` do NOT force crossing temporaries into
  // `callee_saved`; instead `RegAllocResult` emits exact per-instruction live
  // caller-saved register bitmasks saved/restored only in cold `MemSlowStub`s.
  bool preserve_caller_saved_in_mem_slow_stub = false;

  // Indexed by `static_cast<size_t>(IrOp)`.
  std::array<OpRegConstraint, static_cast<size_t>(IrOp::COUNT)> op_constraints{};
};

// Returns the ARM64 (AAPCS64) allocatable register pool and constraints.
inline TargetRegInfo MakeArm64TargetRegInfo() {
  TargetRegInfo info{
      // `x0`–`x15`: AAPCS64 caller-saved / temporary GPRs.
      .caller_saved = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
      // `x22`–`x27`: AAPCS64 callee-saved GPRs (`x18` platform-reserved,
      // `x19` = `CpuState*`, `x20` = `exec_budget`, `x21` = `tlb_ptr`,
      // `x28` scratch, `x29`/`x30` fp/lr).
      .callee_saved = {22, 23, 24, 25, 26, 27},
      .spill_slot_bytes = 8,
      // `Arm64Backend` saves/restores live `caller_saved` registers inside
      // cold out-of-line `MemSlowStub` blocks so temps crossing `GUEST_LOAD` /
      // `GUEST_STORE` stay in `x0..x15` on the SoftTLB fast path.
      .preserve_caller_saved_in_mem_slow_stub = true,
  };

  // Multi-instruction signed/unsigned division, remainder, and carry-less
  // multiply lowering reads both operands before writing `dst`; marking
  // `early_clobber_dst` avoids extra `NonAliasingDst` scratch moves.
  for (IrOp op : {IrOp::DIV, IrOp::DIV_U, IrOp::REM, IrOp::REM_U, IrOp::DIV_W, IrOp::DIV_UW,
                  IrOp::REM_W, IrOp::REM_UW, IrOp::CLMUL, IrOp::CLMUL_H, IrOp::CLMUL_R}) {
    info.op_constraints[static_cast<size_t>(op)].early_clobber_dst = true;
  }

  return info;
}

// Returns the SysV x86_64 allocatable register pool and two-address / fixed-reg
// constraints (used for Phase 6 x86_64 backend bring-up and allocator unit tests).
inline TargetRegInfo MakeX86_64TargetRegInfo() {
  constexpr PhysReg kRax = 0;
  constexpr PhysReg kRcx = 1;
  constexpr PhysReg kRdx = 2;
  constexpr PhysReg kRbx = 3;
  constexpr PhysReg kRsi = 6;
  constexpr PhysReg kRdi = 7;
  constexpr PhysReg kR8 = 8;
  constexpr PhysReg kR9 = 9;
  constexpr PhysReg kR15 = 15;

  TargetRegInfo info{
      .caller_saved = {kRax, kRcx, kRdx, kRsi, kRdi, kR8, kR9},
      .callee_saved = {kRbx, kR15},
      .spill_slot_bytes = 8,
      .preserve_caller_saved_in_mem_slow_stub = true,
  };

  auto& ops = info.op_constraints;

  // Two-address ALU ops and `MOV` prefer `dst == src1` to eliminate pre-op `mov`.
  for (IrOp op :
       {IrOp::MOV, IrOp::ADD, IrOp::SUB, IrOp::MUL, IrOp::AND, IrOp::OR, IrOp::XOR, IrOp::ADD_W,
        IrOp::SUB_W, IrOp::MUL_W, IrOp::ANDN, IrOp::ORN, IrOp::XNOR, IrOp::MIN, IrOp::MIN_U,
        IrOp::MAX, IrOp::MAX_U, IrOp::CZERO_EQZ, IrOp::CZERO_NEZ}) {
    ops[static_cast<size_t>(op)].tie_dst_to_src1 = true;
  }

  // Exact subset of x86_64 2-address ops whose lowering swaps operands to emit
  // a single `op d, a1` when `d == a2` (`MIN*`/`MAX*` are intentionally excluded
  // because `x86_64_lower.cpp` stages `d == a2` through scratch `r10` instead).
  for (IrOp op : {IrOp::ADD, IrOp::MUL, IrOp::AND, IrOp::OR, IrOp::XOR, IrOp::ADD_W, IrOp::MUL_W,
                  IrOp::XNOR}) {
    ops[static_cast<size_t>(op)].commutative_2addr = true;
  }

  // Variable shifts and rotates require count in `CL` (`RCX`); `RegAlloc` skips
  // the `RCX` clobber automatically when `src2` is an elided immediate constant.
  for (IrOp op : {IrOp::SHL, IrOp::SHR_U, IrOp::SHR_S, IrOp::SHL_W, IrOp::SHR_UW, IrOp::SHR_SW,
                  IrOp::ROL, IrOp::ROR, IrOp::ROL_W, IrOp::ROR_W}) {
    auto& c = ops[static_cast<size_t>(op)];
    c.tie_dst_to_src1 = true;
    c.fixed_src2 = kRcx;
    c.clobber_mask = uint64_t{1} << kRcx;
  }

  // Multi-instruction `CLMUL*` lowering (both `pclmulqdq` + `shrd` and inline
  // scalar fallback) reads both operands before writing `dst`.
  for (IrOp op : {IrOp::CLMUL, IrOp::CLMUL_H, IrOp::CLMUL_R}) {
    ops[static_cast<size_t>(op)].early_clobber_dst = true;
  }

  // `idiv`/`div` consume dividend in `RAX` (sign/zero-extended into `RDX`) and
  // return quotient in `RAX`, remainder in `RDX`; `mul`/`imul` read `RAX` and
  // `src2` before writing `RDX:RAX`. Leave `early_clobber_dst = false` so
  // `fixed_dst = kRax` can coalesce directly with a dying `fixed_src1 = kRax`.
  constexpr uint64_t kRaxRdxMask = (uint64_t{1} << kRax) | (uint64_t{1} << kRdx);
  for (IrOp op : {IrOp::DIV, IrOp::DIV_U, IrOp::DIV_W, IrOp::DIV_UW}) {
    auto& c = ops[static_cast<size_t>(op)];
    c.fixed_src1 = kRax;
    c.fixed_dst = kRax;
    c.clobber_mask = kRaxRdxMask;
  }

  for (IrOp op : {IrOp::REM, IrOp::REM_U, IrOp::REM_W, IrOp::REM_UW, IrOp::MUL_H, IrOp::MUL_HU,
                  IrOp::MUL_HSU}) {
    auto& c = ops[static_cast<size_t>(op)];
    c.fixed_src1 = kRax;
    c.fixed_dst = kRdx;
    c.clobber_mask = kRaxRdxMask;
  }

  return info;
}

}  // namespace prism
