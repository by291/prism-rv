// =============================================================================
// ir/ir_builder.cpp — Typed Flat IR Builder Implementation
// =============================================================================

#include "ir/ir_builder.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace prism {

IrBuilder::IrBuilder(Addr start_pc) : current_pc_(start_pc) {
    block_.start_pc = start_pc;
}

void IrBuilder::set_current_guest_pc(Addr pc, uint16_t insns_so_far) {
    current_pc_ = pc;
    current_insns_so_far_ = insns_so_far;
    block_.guest_insn_count = std::max<uint32_t>(block_.guest_insn_count, insns_so_far);
}

void IrBuilder::set_guest_insn_count(uint32_t count) noexcept {
    block_.guest_insn_count = count;
}

IrTemp IrBuilder::alloc_temp() {
    if (block_.temp_count >= kInvalidTemp) {
        throw std::overflow_error("IrBuilder exceeded maximum virtual temporary count");
    }
    return block_.temp_count++;
}

IrInst IrBuilder::make_base_inst(IrOp op) const noexcept {
    IrInst inst{};
    inst.op = op;
    inst.guest_pc = current_pc_;
    inst.insns_so_far = current_insns_so_far_;
    return inst;
}

IrTemp IrBuilder::emit_const(uint64_t value) {
    IrInst inst = make_base_inst(IrOp::ConstI64);
    inst.dst = alloc_temp();
    inst.imm = value;
    block_.insts.push_back(inst);
    return inst.dst;
}

IrTemp IrBuilder::emit_mov(IrTemp src) {
    IrInst inst = make_base_inst(IrOp::Mov);
    inst.dst = alloc_temp();
    inst.src1 = src;
    block_.insts.push_back(inst);
    return inst.dst;
}

IrTemp IrBuilder::emit_read_gpr(RegIdx reg) {
    IrInst inst = make_base_inst(IrOp::ReadGpr);
    inst.dst = alloc_temp();
    inst.subop = reg;
    block_.insts.push_back(inst);
    return inst.dst;
}

void IrBuilder::emit_write_gpr(RegIdx reg, IrTemp val) {
    IrInst inst = make_base_inst(IrOp::WriteGpr);
    inst.src1 = val;
    inst.subop = reg;
    block_.insts.push_back(inst);
}

IrTemp IrBuilder::emit_alu(IrOp op, IrTemp src1, IrTemp src2) {
    IrInst inst = make_base_inst(op);
    inst.dst = alloc_temp();
    inst.src1 = src1;
    inst.src2 = src2;
    block_.insts.push_back(inst);
    return inst.dst;
}

IrTemp IrBuilder::emit_set_cond(CondCode cc, IrTemp src1, IrTemp src2) {
    IrInst inst = make_base_inst(IrOp::SetCond);
    inst.dst = alloc_temp();
    inst.src1 = src1;
    inst.src2 = src2;
    inst.subop = static_cast<uint8_t>(cc);
    block_.insts.push_back(inst);
    return inst.dst;
}

IrTemp IrBuilder::emit_guest_load(MemWidth width, IrTemp vaddr) {
    IrInst inst = make_base_inst(IrOp::GuestLoad);
    inst.dst = alloc_temp();
    inst.src1 = vaddr;
    inst.subop = static_cast<uint8_t>(width);
    block_.insts.push_back(inst);
    return inst.dst;
}

void IrBuilder::emit_guest_store(MemWidth width, IrTemp vaddr, IrTemp val) {
    IrInst inst = make_base_inst(IrOp::GuestStore);
    inst.src1 = vaddr;
    inst.src2 = val;
    inst.subop = static_cast<uint8_t>(width);
    block_.insts.push_back(inst);
}

size_t IrBuilder::emit_branch_cond(CondCode cc, IrTemp src1, IrTemp src2,
                                   uint64_t target_inst_idx) {
    IrInst inst = make_base_inst(IrOp::BranchCond);
    inst.src1 = src1;
    inst.src2 = src2;
    inst.subop = static_cast<uint8_t>(cc);
    inst.imm = target_inst_idx;
    const size_t idx = block_.insts.size();
    block_.insts.push_back(inst);
    return idx;
}

void IrBuilder::patch_branch_target(size_t branch_inst_idx, uint64_t target_inst_idx) {
    if (branch_inst_idx < block_.insts.size()) {
        block_.insts[branch_inst_idx].imm = target_inst_idx;
    }
}

void IrBuilder::emit_exit_direct(uint8_t exit_slot, Addr next_pc, uint16_t insns_executed) {
    IrInst inst = make_base_inst(IrOp::ExitDirect);
    inst.subop = exit_slot;
    inst.imm = next_pc;
    inst.insns_so_far = insns_executed;
    block_.guest_insn_count = std::max<uint32_t>(block_.guest_insn_count, insns_executed);
    block_.insts.push_back(inst);
}

void IrBuilder::emit_exit_indirect(IrTemp next_pc_temp, uint16_t insns_executed) {
    IrInst inst = make_base_inst(IrOp::ExitIndirect);
    inst.src1 = next_pc_temp;
    inst.insns_so_far = insns_executed;
    block_.guest_insn_count = std::max<uint32_t>(block_.guest_insn_count, insns_executed);
    block_.insts.push_back(inst);
}

IrTemp IrBuilder::emit_call_helper(void* fn, std::initializer_list<IrTemp> args, bool has_ret) {
    const uint8_t argc = static_cast<uint8_t>(std::min<size_t>(args.size(), 255));
    return emit_call_helper(fn, args.begin(), argc, has_ret);
}

IrTemp IrBuilder::emit_call_helper(void* fn, const IrTemp* args, uint8_t argc, bool has_ret) {
    IrInst inst = make_base_inst(IrOp::CallHelper);
    inst.imm = reinterpret_cast<uint64_t>(fn);
    inst.helper_argc = argc;

    const uint8_t copy_count = std::min<uint8_t>(argc, 4);
    for (uint8_t i = 0; i < copy_count; ++i) {
        inst.helper_args[i] = args[i];
    }

    if (has_ret) {
        inst.dst = alloc_temp();
    }
    block_.insts.push_back(inst);
    return inst.dst;
}

IrBlock IrBuilder::take_block() noexcept {
    IrBlock taken = std::move(block_);
    block_ = IrBlock{};
    block_.start_pc = taken.start_pc;
    current_pc_ = taken.start_pc;
    current_insns_so_far_ = 0;
    return taken;
}

}  // namespace prism