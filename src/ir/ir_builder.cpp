// =============================================================================
// ir/ir_builder.cpp — Typed Flat IR Builder Implementation
// =============================================================================

#include "ir/ir_builder.hpp"

#include <algorithm>
#include <utility>

namespace prism {

IrBuilder::IrBuilder(Addr start_pc) : current_pc_(start_pc) {
  block_.start_pc = start_pc;
}

void IrBuilder::SetCurrentGuestPc(Addr pc, uint16_t insns_so_far) {
  current_pc_ = pc;
  current_insns_so_far_ = insns_so_far;
  block_.guest_insn_count = std::max<uint32_t>(block_.guest_insn_count, insns_so_far);
}

void IrBuilder::SetGuestInsnCount(uint32_t count) noexcept {
  block_.guest_insn_count = count;
}

IrTemp IrBuilder::AllocTemp() {
  if (block_.temp_count >= kInvalidTemp) {
    block_.temp_overflow = true;
    return kInvalidTemp;
  }
  return block_.temp_count++;
}

IrInst IrBuilder::MakeBaseInst(IrOp op) const noexcept {
  IrInst inst{};
  inst.op = op;
  inst.guest_pc = current_pc_;
  inst.insns_so_far = current_insns_so_far_;
  return inst;
}

IrTemp IrBuilder::EmitConst(uint64_t value) {
  IrInst inst = MakeBaseInst(IrOp::CONST_I64);
  inst.dst = AllocTemp();
  inst.imm = value;
  block_.insts.push_back(inst);
  return inst.dst;
}

IrTemp IrBuilder::EmitMov(IrTemp src) {
  IrInst inst = MakeBaseInst(IrOp::MOV);
  inst.dst = AllocTemp();
  inst.src1 = src;
  block_.insts.push_back(inst);
  return inst.dst;
}

IrTemp IrBuilder::EmitReadGpr(RegIdx reg) {
  IrInst inst = MakeBaseInst(IrOp::READ_GPR);
  inst.dst = AllocTemp();
  inst.subop = reg;
  block_.insts.push_back(inst);
  return inst.dst;
}

void IrBuilder::EmitWriteGpr(RegIdx reg, IrTemp val) {
  IrInst inst = MakeBaseInst(IrOp::WRITE_GPR);
  inst.src1 = val;
  inst.subop = reg;
  block_.insts.push_back(inst);
}

IrTemp IrBuilder::EmitReadFpr(RegIdx reg) {
  IrInst inst = MakeBaseInst(IrOp::READ_FPR);
  inst.dst = AllocTemp();
  inst.subop = reg;
  block_.insts.push_back(inst);
  return inst.dst;
}

void IrBuilder::EmitWriteFpr(RegIdx reg, IrTemp val) {
  IrInst inst = MakeBaseInst(IrOp::WRITE_FPR);
  inst.src1 = val;
  inst.subop = reg;
  block_.insts.push_back(inst);
}

IrTemp IrBuilder::EmitReadPcPageBase() {
  IrInst inst = MakeBaseInst(IrOp::READ_PC_PAGE_BASE);
  inst.dst = AllocTemp();
  block_.insts.push_back(inst);
  return inst.dst;
}

IrTemp IrBuilder::EmitAlu(IrOp op, IrTemp src1, IrTemp src2) {
  IrInst inst = MakeBaseInst(op);
  inst.dst = AllocTemp();
  inst.src1 = src1;
  inst.src2 = src2;
  block_.insts.push_back(inst);
  return inst.dst;
}

IrTemp IrBuilder::EmitSetCond(CondCode cc, IrTemp src1, IrTemp src2) {
  IrInst inst = MakeBaseInst(IrOp::SET_COND);
  inst.dst = AllocTemp();
  inst.src1 = src1;
  inst.src2 = src2;
  inst.subop = static_cast<uint8_t>(cc);
  block_.insts.push_back(inst);
  return inst.dst;
}

IrTemp IrBuilder::EmitGuestLoad(MemWidth width, IrTemp vaddr) {
  IrInst inst = MakeBaseInst(IrOp::GUEST_LOAD);
  inst.dst = AllocTemp();
  inst.src1 = vaddr;
  inst.subop = static_cast<uint8_t>(width);
  block_.insts.push_back(inst);
  return inst.dst;
}

void IrBuilder::EmitGuestStore(MemWidth width, IrTemp vaddr, IrTemp val) {
  IrInst inst = MakeBaseInst(IrOp::GUEST_STORE);
  inst.src1 = vaddr;
  inst.src2 = val;
  inst.subop = static_cast<uint8_t>(width);
  block_.insts.push_back(inst);
}

void IrBuilder::EmitCboZero(IrTemp vaddr) {
  IrInst inst = MakeBaseInst(IrOp::CBO_ZERO);
  inst.src1 = vaddr;
  block_.insts.push_back(inst);
}

size_t IrBuilder::EmitBranchCond(CondCode cc, IrTemp src1, IrTemp src2, uint64_t target_inst_idx) {
  IrInst inst = MakeBaseInst(IrOp::BRANCH_COND);
  inst.src1 = src1;
  inst.src2 = src2;
  inst.subop = static_cast<uint8_t>(cc);
  inst.imm = target_inst_idx;
  const size_t idx = block_.insts.size();
  block_.insts.push_back(inst);
  return idx;
}

void IrBuilder::PatchBranchTarget(size_t branch_inst_idx, uint64_t target_inst_idx) {
  if (branch_inst_idx < block_.insts.size()) {
    block_.insts[branch_inst_idx].imm = target_inst_idx;
  }
}

void IrBuilder::EmitExitDirect(uint8_t exit_slot, Addr next_pc, uint16_t insns_executed) {
  IrInst inst = MakeBaseInst(IrOp::EXIT_DIRECT);
  inst.subop = exit_slot;
  // In PC-relative (`pcrel`) blocks, store the signed two's-complement byte
  // delta relative to `start_pc & ~kPageMask` so every IR consumer (printer,
  // interpreter, JIT backends) computes `pc_page_base + inst.imm` directly
  // without re-deriving page offsets from `block.start_pc`.
  inst.imm = block_.pcrel ? (next_pc - (block_.start_pc & ~kPageMask)) : next_pc;
  inst.insns_so_far = insns_executed;
  block_.guest_insn_count = std::max<uint32_t>(block_.guest_insn_count, insns_executed);
  block_.insts.push_back(inst);
}

void IrBuilder::EmitExitIndirect(IrTemp next_pc_temp, uint16_t insns_executed) {
  IrInst inst = MakeBaseInst(IrOp::EXIT_INDIRECT);
  inst.src1 = next_pc_temp;
  inst.insns_so_far = insns_executed;
  block_.guest_insn_count = std::max<uint32_t>(block_.guest_insn_count, insns_executed);
  block_.insts.push_back(inst);
}

void IrBuilder::EmitExitTrap(uint16_t insns_executed) {
  IrInst inst = MakeBaseInst(IrOp::EXIT_TRAP);
  inst.insns_so_far = insns_executed;
  block_.guest_insn_count = std::max<uint32_t>(block_.guest_insn_count, insns_executed);
  block_.insts.push_back(inst);
}

IrTemp IrBuilder::EmitCallHelper(void* fn, std::initializer_list<IrTemp> args, bool has_ret,
                                 CallHelperEffect effect) {
  const uint8_t argc = static_cast<uint8_t>(std::min<size_t>(args.size(), 255));
  return EmitCallHelper(fn, args.begin(), argc, has_ret, effect);
}

IrTemp IrBuilder::EmitCallHelper(void* fn, const IrTemp* args, uint8_t argc, bool has_ret,
                                 CallHelperEffect effect) {
  IrInst inst = MakeBaseInst(IrOp::CALL_HELPER);
  inst.imm = reinterpret_cast<uint64_t>(fn);
  inst.subop = static_cast<uint8_t>(effect);
  inst.helper_argc = argc;

  const uint8_t copy_count = std::min<uint8_t>(argc, 4);
  for (uint8_t i = 0; i < copy_count; ++i) {
    inst.helper_args[i] = args[i];
  }

  if (has_ret) {
    inst.dst = AllocTemp();
  }
  block_.insts.push_back(inst);
  return inst.dst;
}

void IrBuilder::EmitFence() {
  block_.insts.push_back(MakeBaseInst(IrOp::FENCE));
}

IrBlock IrBuilder::TakeBlock() noexcept {
  IrBlock taken = std::move(block_);
  block_ = IrBlock{};
  block_.start_pc = taken.start_pc;
  current_pc_ = taken.start_pc;
  current_insns_so_far_ = 0;
  return taken;
}

}  // namespace prism