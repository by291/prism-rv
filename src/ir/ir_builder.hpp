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

#pragma once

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
    void set_current_guest_pc(Addr pc, uint16_t insns_so_far);
    void set_guest_insn_count(uint32_t count) noexcept;

    Addr current_guest_pc() const noexcept { return current_pc_; }
    uint16_t current_insns_so_far() const noexcept { return current_insns_so_far_; }

    // Allocates a fresh virtual temporary ID (`0..temp_count-1`).
    IrTemp alloc_temp();

    // Constants, moves, and guest GPR transfers.
    IrTemp emit_const(uint64_t value);
    IrTemp emit_mov(IrTemp src);
    IrTemp emit_read_gpr(RegIdx reg);
    void emit_write_gpr(RegIdx reg, IrTemp val);

    // Integer ALU and 32-bit extension ops (`src2` ignored for unary ops).
    IrTemp emit_alu(IrOp op, IrTemp src1, IrTemp src2 = kInvalidTemp);

    // Comparison producing `0` or `1` in a fresh temporary.
    IrTemp emit_set_cond(CondCode cc, IrTemp src1, IrTemp src2);

    // SoftTLB-backed guest memory accesses.
    IrTemp emit_guest_load(MemWidth width, IrTemp vaddr);
    void emit_guest_store(MemWidth width, IrTemp vaddr, IrTemp val);

    // Intra-block forward conditional branch. Returns the instruction index of
    // the emitted `BranchCond` so callers can later call `patch_branch_target`.
    size_t emit_branch_cond(CondCode cc, IrTemp src1, IrTemp src2, uint64_t target_inst_idx = 0);
    void patch_branch_target(size_t branch_inst_idx, uint64_t target_inst_idx);

    // Index that the next emitted instruction will occupy (for forward targets).
    size_t next_inst_index() const noexcept { return block_.insts.size(); }

    // Translation Block exit terminators.
    void emit_exit_direct(uint8_t exit_slot, Addr next_pc, uint16_t insns_executed);
    void emit_exit_indirect(IrTemp next_pc_temp, uint16_t insns_executed);

    // C-ABI helper invocation (`uint64_t fn(CpuState*, a0, a1, a2, a3)`).
    // Allocates and returns a destination temp iff `has_ret == true`.
    IrTemp emit_call_helper(void* fn, std::initializer_list<IrTemp> args = {}, bool has_ret = true);
    IrTemp emit_call_helper(void* fn, const IrTemp* args, uint8_t argc, bool has_ret = true);

    const IrBlock& block() const noexcept { return block_; }
    IrBlock& mutable_block() noexcept { return block_; }
    IrBlock take_block() noexcept;

private:
    IrInst make_base_inst(IrOp op) const noexcept;

    IrBlock block_{};
    Addr current_pc_ = 0;
    uint16_t current_insns_so_far_ = 0;
};

}  // namespace prism