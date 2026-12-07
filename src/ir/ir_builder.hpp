#pragma once

// =============================================================================
// ir/ir_builder.hpp — Typed Builder for Flat Translation Block IR
// =============================================================================
//
// Provides `IrBuilder`, the stateful emitter used by RISC-V per-extension
// translators (`trans_*`) and tests to construct `IrBlock` instances without
// manually populating raw `IrInst` structs. Automatically stamps the active
// `guest_pc` and `insns_so_far` onto every emitted instruction for precise
// mid-TB traps and maintains `IrBlock::temp_count` and `guest_insn_count`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_op.hpp"

namespace prism {

// Stateful flat-IR builder producing a single `IrBlock`.
class IrBuilder {
 public:
  explicit IrBuilder(Addr start_pc = 0);

  // Updates the guest PC and completed instruction count stamped onto all
  // subsequently emitted IR ops.
  void SetCurrentGuestPc(Addr pc, uint16_t insns_so_far);
  void SetGuestInsnCount(uint32_t count) noexcept;
  void SetPcRel(bool pcrel) noexcept { block_.pcrel = pcrel; }

  Addr CurrentGuestPc() const noexcept { return current_pc_; }
  uint16_t CurrentInsnsSoFar() const noexcept { return current_insns_so_far_; }

  // Allocates a fresh virtual temporary ID (`0..temp_count-1`). Returns
  // `kInvalidTemp` and records overflow if `temp_count` hits `kInvalidTemp`.
  IrTemp AllocTemp();
  IrTemp TempCount() const noexcept { return block_.temp_count; }
  bool HasOverflow() const noexcept { return block_.temp_overflow; }

  // Constants, moves, and guest GPR/FPR transfers.
  IrTemp EmitConst(uint64_t value);
  IrTemp EmitMov(IrTemp src);
  IrTemp EmitReadGpr(RegIdx reg);
  void EmitWriteGpr(RegIdx reg, IrTemp val);
  IrTemp EmitReadFpr(RegIdx reg);
  void EmitWriteFpr(RegIdx reg, IrTemp val);
  IrTemp EmitReadPcPageBase();

  // Integer ALU and 32-bit extension ops (`src2` ignored for unary ops).
  IrTemp EmitAlu(IrOp op, IrTemp src1, IrTemp src2 = kInvalidTemp);

  // Comparison producing `0` or `1` in a fresh temporary.
  IrTemp EmitSetCond(CondCode cc, IrTemp src1, IrTemp src2);

  // SoftTLB-backed guest memory accesses.
  IrTemp EmitGuestLoad(MemWidth width, IrTemp vaddr);
  void EmitGuestStore(MemWidth width, IrTemp vaddr, IrTemp val);
  void EmitCboZero(IrTemp vaddr);

  // Intra-block forward conditional branch. Returns the instruction index of
  // the emitted `BranchCond` so callers can later call `patch_branch_target`.
  size_t EmitBranchCond(CondCode cc, IrTemp src1, IrTemp src2, uint64_t target_inst_idx = 0);
  void PatchBranchTarget(size_t branch_inst_idx, uint64_t target_inst_idx);

  // Index that the next emitted instruction will occupy (for forward targets).
  size_t NextInstIndex() const noexcept { return block_.insts.size(); }

  // Translation Block exit terminators.
  void EmitExitDirect(uint8_t exit_slot, Addr next_pc, uint16_t insns_executed);
  void EmitExitIndirect(IrTemp next_pc_temp, uint16_t insns_executed);
  void EmitExitTrap(uint16_t insns_executed);

  // C-ABI helper invocation (`uint64_t fn(CpuState*, a0, a1, a2, a3)`).
  // Allocates and returns a destination temp iff `has_ret == true`.
  IrTemp EmitCallHelper(void* fn, std::initializer_list<IrTemp> args = {}, bool has_ret = true,
                        CallHelperEffect effect = CallHelperEffect::CLOBBER_ALL);
  IrTemp EmitCallHelper(void* fn, const IrTemp* args, uint8_t argc, bool has_ret = true,
                        CallHelperEffect effect = CallHelperEffect::CLOBBER_ALL);

  // Full inner-shareable memory ordering barrier (`FENCE` -> ARM64 `dmb ish`).
  void EmitFence();

  const IrBlock& Block() const noexcept { return block_; }
  IrBlock& MutableBlock() noexcept { return block_; }
  IrBlock TakeBlock() noexcept;

 private:
  IrInst MakeBaseInst(IrOp op) const noexcept;

  IrBlock block_{};
  Addr current_pc_ = 0;
  uint16_t current_insns_so_far_ = 0;
};

}  // namespace prism
