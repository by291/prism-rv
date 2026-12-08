#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_builder.hpp"
#include "ir/ir_interpreter.hpp"
#include "ir/ir_op.hpp"
#include "ir/ir_optimizer.hpp"
#include "ir/ir_printer.hpp"
#include "ir/ir_verifier.hpp"

namespace {

extern "C" uint64_t TestSum4AndMutateX12(prism::CpuState* cpu, uint64_t a0, uint64_t a1,
                                         uint64_t a2, uint64_t a3) {
  if (cpu != nullptr) {
    // Expect prior guest write to x12 to have been flushed before CallHelper.
    EXPECT_EQ(cpu->gpr[12], 0xABCDULL);
    cpu->gpr[12] = 0xDEADULL;
  }
  return a0 + a1 + a2 + a3;
}

extern "C" uint64_t TestFaultingHelper(prism::CpuState* cpu, uint64_t a0, uint64_t /*a1*/,
                                       uint64_t /*a2*/, uint64_t /*a3*/) {
  if (cpu != nullptr) {
    cpu->trap_pending = true;
    cpu->pending_trap = prism::TrapCause::Exception(prism::ExceptionCode::ILLEGAL_INSTRUCTION, a0);
    cpu->pc = 0x80000010ULL;
    cpu->instret += 2;
  }
  return 0;
}

TEST(IrTest, VerifierAcceptsValidBlocksAndRejectsInvalid) {
  // Valid block with BranchCond -> ExitDirect(slot 0) / ExitDirect(slot 1).
  {
    prism::IrBuilder b(0x80000000ULL);
    b.SetCurrentGuestPc(0x80000000ULL, 0);
    const prism::IrTemp t_a = b.EmitReadGpr(5);
    const prism::IrTemp t_b = b.EmitConst(10);
    const prism::IrTemp t_sum = b.EmitAlu(prism::IrOp::ADD, t_a, t_b);
    b.EmitWriteGpr(6, t_sum);

    b.SetCurrentGuestPc(0x80000004ULL, 1);
    const size_t br_idx = b.EmitBranchCond(prism::CondCode::EQ, t_a, t_b, 0);
    b.EmitExitDirect(0, 0x80000008ULL, 2);
    const size_t taken_idx = b.NextInstIndex();
    b.EmitExitDirect(1, 0x80000100ULL, 2);
    b.PatchBranchTarget(br_idx, taken_idx);

    std::string err;
    EXPECT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;
  }

  // Valid block with CallHelper and ExitIndirect.
  {
    prism::IrBuilder b(0x80000000ULL);
    b.SetCurrentGuestPc(0x80000000ULL, 0);
    const prism::IrTemp t0 = b.EmitConst(1);
    const prism::IrTemp t1 = b.EmitConst(2);
    const prism::IrTemp res =
        b.EmitCallHelper(reinterpret_cast<void*>(&TestSum4AndMutateX12), {t0, t1}, true);
    b.EmitExitIndirect(res, 1);

    std::string err;
    EXPECT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;
  }

  // Empty block rejected.
  {
    prism::IrBlock empty{};
    std::string err;
    EXPECT_FALSE(prism::VerifyIr(empty, &err));
    EXPECT_FALSE(err.empty());
  }

  // Missing terminator rejected.
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t0 = b.EmitConst(42);
    b.EmitWriteGpr(10, t0);
    std::string err;
    EXPECT_FALSE(prism::VerifyIr(b.Block(), &err));
    EXPECT_FALSE(err.empty());
  }

  // Use-before-def rejected (temp referenced before its definition).
  {
    prism::IrBlock bad{};
    bad.start_pc = 0x80000000ULL;
    bad.temp_count = 2;
    prism::IrInst add_inst{};
    add_inst.op = prism::IrOp::ADD;
    add_inst.dst = 1;
    add_inst.src1 = 0;  // Not defined yet!
    add_inst.src2 = 0;
    bad.insts.push_back(add_inst);

    prism::IrInst def_inst{};
    def_inst.op = prism::IrOp::CONST_I64;
    def_inst.dst = 0;
    def_inst.imm = 7;
    bad.insts.push_back(def_inst);

    prism::IrInst exit_inst{};
    exit_inst.op = prism::IrOp::EXIT_DIRECT;
    exit_inst.subop = 0;
    exit_inst.imm = 0x80000004ULL;
    exit_inst.insns_so_far = 1;
    bad.insts.push_back(exit_inst);

    std::string err;
    EXPECT_FALSE(prism::VerifyIr(bad, &err));
    EXPECT_FALSE(err.empty());
  }

  // Invalid GPR index rejected.
  {
    prism::IrBuilder b(0x80000000ULL);
    b.EmitReadGpr(32);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    EXPECT_FALSE(prism::VerifyIr(b.Block()));
  }

  // Backward BranchCond target rejected.
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t0 = b.EmitConst(1);
    b.EmitBranchCond(prism::CondCode::EQ, t0, t0, 0);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    EXPECT_FALSE(prism::VerifyIr(b.Block()));
  }

  // Out-of-range BranchCond target, invalid ExitDirect slot, invalid MemWidth,
  // invalid CondCode, null CallHelper, argc > 4, and unreachable tail rejected.
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t0 = b.EmitConst(1);
    b.EmitBranchCond(prism::CondCode::EQ, t0, t0, 99);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    EXPECT_FALSE(prism::VerifyIr(b.Block()));
  }
  {
    prism::IrBuilder b(0x80000000ULL);
    b.EmitExitDirect(2, 0x80000004ULL, 1);
    EXPECT_FALSE(prism::VerifyIr(b.Block()));
  }
  {
    prism::IrBlock bad{};
    bad.temp_count = 1;
    bad.insts.push_back(
        prism::IrInst{prism::IrOp::CONST_I64, 0, prism::kInvalidTemp, prism::kInvalidTemp, 0x1000});
    bad.insts.push_back(
        prism::IrInst{prism::IrOp::GUEST_LOAD, 0, 0, prism::kInvalidTemp, 0, 0, 0, 99});
    bad.insts.push_back(prism::IrInst{prism::IrOp::EXIT_DIRECT, prism::kInvalidTemp,
                                      prism::kInvalidTemp, prism::kInvalidTemp, 0x80000004ULL, 0, 1,
                                      0});
    EXPECT_FALSE(prism::VerifyIr(bad));
  }
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t0 = b.EmitConst(1);
    b.EmitCallHelper(nullptr, {t0}, false);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    EXPECT_FALSE(prism::VerifyIr(b.Block()));
  }
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t0 = b.EmitConst(1);
    const prism::IrTemp args[5] = {t0, t0, t0, t0, t0};
    b.EmitCallHelper(reinterpret_cast<void*>(&TestSum4AndMutateX12), args, 5, false);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    EXPECT_FALSE(prism::VerifyIr(b.Block()));
  }
  {
    prism::IrBuilder b(0x80000000ULL);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    b.EmitExitDirect(1, 0x80000008ULL, 1);
    EXPECT_FALSE(prism::VerifyIr(b.Block()));
  }
  // Virtual temporary overflow records HasOverflow(), returns kInvalidTemp, and fails VerifyIr.
  {
    prism::IrBuilder b(0x80000000ULL);
    for (uint32_t i = 0; i < prism::kInvalidTemp; ++i) {
      EXPECT_EQ(b.AllocTemp(), static_cast<prism::IrTemp>(i));
    }
    EXPECT_FALSE(b.HasOverflow());
    EXPECT_EQ(b.AllocTemp(), prism::kInvalidTemp);
    EXPECT_TRUE(b.HasOverflow());
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    std::string err;
    EXPECT_FALSE(prism::VerifyIr(b.Block(), &err));
    EXPECT_FALSE(err.empty());
  }
}

TEST(IrTest, OptimizerConstantFoldsDceAndCoalescesGprs) {
  prism::IrBuilder b(0x80000000ULL);
  b.SetCurrentGuestPc(0x80000000ULL, 0);
  const prism::IrTemp t_dead = b.EmitConst(9999);
  (void)t_dead;

  // WriteGpr(x5, 10) overwritten by WriteGpr(x5, 10) / folded read into x6 = 10 + 32 = 42.
  const prism::IrTemp t_stale = b.EmitConst(777);
  b.EmitWriteGpr(5, t_stale);  // Dead store overridden before any barrier.

  const prism::IrTemp t10 = b.EmitConst(10);
  b.EmitWriteGpr(5, t10);
  const prism::IrTemp t_read_x5 = b.EmitReadGpr(5);

  b.SetCurrentGuestPc(0x80000004ULL, 1);
  const prism::IrTemp t32 = b.EmitConst(32);
  const prism::IrTemp t_sum = b.EmitAlu(prism::IrOp::ADD, t_read_x5, t32);
  b.EmitWriteGpr(6, t_sum);

  // x0 writes must be dropped and x0 reads folded to 0.
  const prism::IrTemp t_x0 = b.EmitReadGpr(0);
  const prism::IrTemp t_sum_x0 = b.EmitAlu(prism::IrOp::ADD, t_sum, t_x0);
  b.EmitWriteGpr(0, t_sum_x0);
  b.EmitWriteGpr(7, t_sum_x0);

  b.EmitExitDirect(0, 0x80000008ULL, 2);

  prism::IrBlock block = b.TakeBlock();
  ASSERT_TRUE(prism::VerifyIr(block));

  prism::OptimizeIr(block);
  std::string err;
  ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;

  bool saw_const_42 = false;
  bool saw_add = false;
  bool saw_read_gpr = false;
  bool saw_write_x0 = false;
  bool saw_dead_777 = false;
  bool saw_dead_9999 = false;
  for (const auto& inst : block.insts) {
    if (inst.op == prism::IrOp::CONST_I64 && inst.imm == 42) {
      saw_const_42 = true;
    }
    if (inst.op == prism::IrOp::CONST_I64 && inst.imm == 777) {
      saw_dead_777 = true;
    }
    if (inst.op == prism::IrOp::CONST_I64 && inst.imm == 9999) {
      saw_dead_9999 = true;
    }
    if (inst.op == prism::IrOp::ADD) {
      saw_add = true;
    }
    if (inst.op == prism::IrOp::READ_GPR) {
      saw_read_gpr = true;
    }
    if (inst.op == prism::IrOp::WRITE_GPR && inst.subop == 0) {
      saw_write_x0 = true;
    }
  }
  EXPECT_TRUE(saw_const_42);
  EXPECT_FALSE(saw_add);
  EXPECT_FALSE(saw_read_gpr);
  EXPECT_FALSE(saw_write_x0);
  EXPECT_FALSE(saw_dead_777);
  EXPECT_FALSE(saw_dead_9999);

  prism::CpuState cpu{};
  cpu.gpr[0] = 123;  // Even if corrupted before, x0 must stay unperturbed / hardwired.
  prism::IrRuntimeHooks hooks{};
  prism::RunIrBlock(block, cpu, hooks);
  EXPECT_EQ(cpu.gpr[5], 10ULL);
  EXPECT_EQ(cpu.gpr[6], 42ULL);
  EXPECT_EQ(cpu.gpr[7], 42ULL);
  EXPECT_EQ(cpu.pc, 0x80000008ULL);
  EXPECT_EQ(cpu.instret, 2ULL);
}

TEST(IrTest, OptimizerAlgebraicSimplificationPreserves32BitSignExt) {
  prism::IrBuilder b(0x80000000ULL);
  b.SetCurrentGuestPc(0x80000000ULL, 0);
  const prism::IrTemp t_in = b.EmitReadGpr(5);
  const prism::IrTemp t_zero = b.EmitConst(0);
  const prism::IrTemp t_addw = b.EmitAlu(prism::IrOp::ADD_W, t_in, t_zero);
  const prism::IrTemp t_xor_self = b.EmitAlu(prism::IrOp::XOR, t_in, t_in);
  b.EmitWriteGpr(6, t_addw);
  b.EmitWriteGpr(7, t_xor_self);
  b.EmitExitDirect(0, 0x80000004ULL, 1);

  prism::IrBlock block = b.TakeBlock();
  prism::OptimizeIr(block);
  ASSERT_TRUE(prism::VerifyIr(block));

  prism::CpuState cpu{};
  cpu.gpr[5] = 0x0000000080000001ULL;
  cpu.gpr[7] = 0xFFFFFFFFFFFFFFFFULL;
  prism::IrRuntimeHooks hooks{};
  prism::RunIrBlock(block, cpu, hooks);

  EXPECT_EQ(cpu.gpr[6], 0xFFFFFFFF80000001ULL);
  EXPECT_EQ(cpu.gpr[7], 0ULL);
}

TEST(IrTest, PreciseMidTbTrapFlushReviewFocus3) {
  prism::IrBuilder b(0x80000000ULL);

  // Instruction 0 (0x80000000): x10 = 0x1111
  b.SetCurrentGuestPc(0x80000000ULL, 0);
  const prism::IrTemp t_val1 = b.EmitConst(0x1111ULL);
  b.EmitWriteGpr(10, t_val1);

  // Instruction 1 (0x80000004): GuestLoad that faults (1 prior insn retired).
  b.SetCurrentGuestPc(0x80000004ULL, 1);
  const prism::IrTemp t_addr = b.EmitConst(0xdead0000ULL);
  const prism::IrTemp t_loaded = b.EmitGuestLoad(prism::MemWidth::U64, t_addr);
  b.EmitWriteGpr(12, t_loaded);

  // Instruction 2 (0x80000008): x10 = 0x2222
  b.SetCurrentGuestPc(0x80000008ULL, 2);
  const prism::IrTemp t_val2 = b.EmitConst(0x2222ULL);
  b.EmitWriteGpr(10, t_val2);

  // Instruction 3 (0x8000000c): x11 = 0x3333
  b.SetCurrentGuestPc(0x8000000cULL, 3);
  const prism::IrTemp t_val3 = b.EmitConst(0x3333ULL);
  b.EmitWriteGpr(11, t_val3);

  b.EmitExitDirect(0, 0x80000010ULL, 4);

  prism::IrBlock block = b.TakeBlock();
  prism::OptimizeIr(block);
  std::string err;
  ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;

  prism::CpuState cpu{};
  prism::IrRuntimeHooks hooks{};
  hooks.guest_load = [](prism::CpuState& state, prism::Addr vaddr, prism::MemWidth, prism::Addr pc,
                        uint16_t insns, uint64_t&) -> bool {
    state.trap_pending = true;
    state.pending_trap = prism::TrapCause::Exception(prism::ExceptionCode::LOAD_PAGE_FAULT, vaddr);
    state.pc = pc;
    state.instret += insns;
    return false;
  };

  prism::RunIrBlock(block, cpu, hooks);

  EXPECT_EQ(cpu.gpr[10], 0x1111ULL);
  EXPECT_EQ(cpu.gpr[11], 0ULL);
  EXPECT_EQ(cpu.gpr[12], 0ULL);
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_FALSE(cpu.pending_trap.is_interrupt);
  EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(prism::ExceptionCode::LOAD_PAGE_FAULT));
  EXPECT_EQ(cpu.pending_trap.tval, 0xdead0000ULL);
  EXPECT_EQ(cpu.pc, 0x80000004ULL);
  EXPECT_EQ(cpu.instret, 1ULL);
}

TEST(IrTest, OptimizerCallHelperFlushesAndInvalidatesCache) {
  prism::IrBuilder b(0x80000000ULL);
  b.SetCurrentGuestPc(0x80000000ULL, 0);
  const prism::IrTemp t_init = b.EmitConst(0xABCDULL);
  b.EmitWriteGpr(12, t_init);

  b.SetCurrentGuestPc(0x80000004ULL, 1);
  const prism::IrTemp a0 = b.EmitConst(10);
  const prism::IrTemp a1 = b.EmitConst(20);
  const prism::IrTemp a2 = b.EmitConst(30);
  const prism::IrTemp a3 = b.EmitConst(40);
  const prism::IrTemp ret =
      b.EmitCallHelper(reinterpret_cast<void*>(&TestSum4AndMutateX12), {a0, a1, a2, a3}, true);
  b.EmitWriteGpr(14, ret);

  // Must re-read x12 from CpuState instead of reusing cached 0xABCD!
  const prism::IrTemp t_after = b.EmitReadGpr(12);
  b.EmitWriteGpr(13, t_after);
  b.EmitExitDirect(0, 0x80000008ULL, 2);

  prism::IrBlock block = b.TakeBlock();
  prism::OptimizeIr(block);
  ASSERT_TRUE(prism::VerifyIr(block));

  prism::CpuState cpu{};
  prism::IrRuntimeHooks hooks{};
  hooks.invoke_helper = [](void* fn, prism::CpuState& state, const uint64_t args[4]) -> uint64_t {
    using Fn = uint64_t (*)(prism::CpuState*, uint64_t, uint64_t, uint64_t, uint64_t);
    return reinterpret_cast<Fn>(fn)(&state, args[0], args[1], args[2], args[3]);
  };

  prism::RunIrBlock(block, cpu, hooks);
  EXPECT_EQ(cpu.gpr[12], 0xDEADULL);
  EXPECT_EQ(cpu.gpr[13], 0xDEADULL);
  EXPECT_EQ(cpu.gpr[14], 100ULL);

  // Also check faulting CallHelper aborts before post-call writes.
  prism::IrBuilder b2(0x80000000ULL);
  b2.SetCurrentGuestPc(0x80000000ULL, 0);
  b2.EmitWriteGpr(5, b2.EmitConst(0x55ULL));
  b2.SetCurrentGuestPc(0x80000010ULL, 2);
  const prism::IrTemp fault_arg = b2.EmitConst(0x12345678ULL);
  b2.EmitCallHelper(reinterpret_cast<void*>(&TestFaultingHelper), {fault_arg}, false);
  b2.EmitWriteGpr(6, b2.EmitConst(0x66ULL));
  b2.EmitExitDirect(0, 0x80000014ULL, 3);

  prism::IrBlock block2 = b2.TakeBlock();
  prism::OptimizeIr(block2);
  ASSERT_TRUE(prism::VerifyIr(block2));

  prism::CpuState cpu2{};
  prism::RunIrBlock(block2, cpu2, hooks);
  EXPECT_TRUE(cpu2.trap_pending);
  EXPECT_EQ(cpu2.gpr[5], 0x55ULL);
  EXPECT_EQ(cpu2.gpr[6], 0ULL);
  EXPECT_EQ(cpu2.pending_trap.tval, 0x12345678ULL);
  EXPECT_EQ(cpu2.pc, 0x80000010ULL);
  EXPECT_EQ(cpu2.instret, 2ULL);
}

TEST(IrTest, OptimizerRemapsBranchCondTargetsAndKeepsSideEffectingLoads) {
  prism::IrBuilder b(0x80000000ULL);
  b.SetCurrentGuestPc(0x80000000ULL, 0);
  // Dead instructions prior to BranchCond so DCE shifts indices.
  (void)b.EmitConst(111);
  (void)b.EmitConst(222);

  const prism::IrTemp lhs = b.EmitReadGpr(5);
  const prism::IrTemp rhs = b.EmitReadGpr(6);
  // Unused GuestLoad must not be eliminated by DCE (can trap / trigger MMIO).
  const prism::IrTemp mmio_addr = b.EmitConst(0x10000000ULL);
  (void)b.EmitGuestLoad(prism::MemWidth::U8, mmio_addr);

  const size_t br = b.EmitBranchCond(prism::CondCode::LT_U, lhs, rhs, 0);
  b.EmitExitDirect(0, 0x80000004ULL, 1);
  const size_t taken = b.NextInstIndex();
  b.EmitExitDirect(1, 0x80000040ULL, 1);
  b.PatchBranchTarget(br, taken);

  prism::IrBlock block = b.TakeBlock();
  prism::OptimizeIr(block);
  ASSERT_TRUE(prism::VerifyIr(block));

  int load_calls = 0;
  prism::IrRuntimeHooks hooks{};
  hooks.guest_load = [&](prism::CpuState&, prism::Addr vaddr, prism::MemWidth, prism::Addr,
                         uint16_t, uint64_t& out) -> bool {
    EXPECT_EQ(vaddr, 0x10000000ULL);
    ++load_calls;
    out = 0xAA;
    return true;
  };

  // Taken branch: 1 < 5
  prism::CpuState cpu_taken{};
  cpu_taken.gpr[5] = 1;
  cpu_taken.gpr[6] = 5;
  prism::RunIrBlock(block, cpu_taken, hooks);
  EXPECT_EQ(load_calls, 1);
  EXPECT_EQ(cpu_taken.pc, 0x80000040ULL);
  EXPECT_EQ(cpu_taken.instret, 1ULL);

  // Not-taken branch: 10 < 5 is false
  prism::CpuState cpu_fall{};
  cpu_fall.gpr[5] = 10;
  cpu_fall.gpr[6] = 5;
  prism::RunIrBlock(block, cpu_fall, hooks);
  EXPECT_EQ(load_calls, 2);
  EXPECT_EQ(cpu_fall.pc, 0x80000004ULL);
  EXPECT_EQ(cpu_fall.instret, 1ULL);
}

TEST(IrTest, InterpreterAluWOpsAndRv64mSemantics) {
  auto eval_bin = [](prism::IrOp op, uint64_t a, uint64_t b_val) -> uint64_t {
    prism::IrBuilder builder(0x80000000ULL);
    const prism::IrTemp ta = builder.EmitReadGpr(10);
    const prism::IrTemp tb = builder.EmitReadGpr(11);
    const prism::IrTemp res = builder.EmitAlu(op, ta, tb);
    builder.EmitWriteGpr(12, res);
    builder.EmitExitDirect(0, 0x80000004ULL, 1);

    prism::CpuState cpu{};
    cpu.gpr[10] = a;
    cpu.gpr[11] = b_val;
    prism::IrRuntimeHooks hooks{};
    prism::RunIrBlock(builder.Block(), cpu, hooks);
    return cpu.gpr[12];
  };

  constexpr uint64_t kI64Min = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
  constexpr uint64_t kAllOnes = ~uint64_t{0};

  // RV64M signed/unsigned 64-bit div/rem edge cases.
  EXPECT_EQ(eval_bin(prism::IrOp::DIV, kI64Min, kAllOnes), kI64Min);
  EXPECT_EQ(eval_bin(prism::IrOp::REM, kI64Min, kAllOnes), 0ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::DIV, 42ULL, 0ULL), kAllOnes);
  EXPECT_EQ(eval_bin(prism::IrOp::REM, 42ULL, 0ULL), 42ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::DIV_U, 42ULL, 0ULL), kAllOnes);
  EXPECT_EQ(eval_bin(prism::IrOp::REM_U, 42ULL, 0ULL), 42ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::DIV, static_cast<uint64_t>(-100), 7ULL),
            static_cast<uint64_t>(-14));
  EXPECT_EQ(eval_bin(prism::IrOp::REM, static_cast<uint64_t>(-100), 7ULL),
            static_cast<uint64_t>(-2));

  // RV64M 32-bit W-op div/rem edge cases (with sign extension).
  EXPECT_EQ(eval_bin(prism::IrOp::DIV_W, 0x0000000080000000ULL, 0x00000000FFFFFFFFULL),
            0xFFFFFFFF80000000ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::REM_W, 0x0000000080000000ULL, 0x00000000FFFFFFFFULL), 0ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::DIV_W, 0x12345678ULL, 0ULL), kAllOnes);
  EXPECT_EQ(eval_bin(prism::IrOp::REM_W, 0x0000000080000005ULL, 0ULL), 0xFFFFFFFF80000005ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::DIV_UW, 0x0000000080000000ULL, 1ULL), 0xFFFFFFFF80000000ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::DIV_UW, 123ULL, 0ULL), kAllOnes);
  EXPECT_EQ(eval_bin(prism::IrOp::REM_UW, 0x0000000080000005ULL, 0x00000000FFFFFFFFULL),
            0xFFFFFFFF80000005ULL);

  // High 64-bit multiplication products.
  EXPECT_EQ(eval_bin(prism::IrOp::MUL_H, kAllOnes, 2ULL), kAllOnes);
  EXPECT_EQ(eval_bin(prism::IrOp::MUL_H, kI64Min, kI64Min), 0x4000000000000000ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::MUL_HU, kAllOnes, kAllOnes), ~uint64_t{1});
  EXPECT_EQ(eval_bin(prism::IrOp::MUL_HSU, kAllOnes, kAllOnes), kAllOnes);
  EXPECT_EQ(eval_bin(prism::IrOp::MUL_HSU, kI64Min, kI64Min), 0xC000000000000000ULL);

  // 32-bit W-op shifts (5-bit mask) and sign-extension.
  EXPECT_EQ(eval_bin(prism::IrOp::SHL_W, 0x0000000040000001ULL, 1ULL), 0xFFFFFFFF80000002ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::SHL_W, 0x0000000080000001ULL, 32ULL), 0xFFFFFFFF80000001ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::SHR_UW, 0xFFFFFFFF80000000ULL, 1ULL), 0x0000000040000000ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::SHR_UW, 0x0000000080000000ULL, 32ULL), 0xFFFFFFFF80000000ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::SHR_SW, 0x0000000080000000ULL, 1ULL), 0xFFFFFFFFC0000000ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::SHR_SW, 0x0000000080000000ULL, 32ULL), 0xFFFFFFFF80000000ULL);

  // 64-bit shifts (6-bit mask).
  EXPECT_EQ(eval_bin(prism::IrOp::SHR_S, 0x8000000000000000ULL, 4ULL), 0xF800000000000000ULL);
  EXPECT_EQ(eval_bin(prism::IrOp::SHL, 0x1234ULL, 64ULL), 0x1234ULL);

  // SetCond signed/unsigned comparisons + Sext32/Zext32 + ExitIndirect + HeapTemp (>512 temps).
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp neg1 = b.EmitConst(~uint64_t{0});
    const prism::IrTemp pos1 = b.EmitConst(1ULL);
    b.EmitWriteGpr(1, b.EmitSetCond(prism::CondCode::LT, neg1, pos1));    // -1 < 1 => 1
    b.EmitWriteGpr(2, b.EmitSetCond(prism::CondCode::LT_U, neg1, pos1));  // MAX < 1 => 0
    b.EmitWriteGpr(3, b.EmitSetCond(prism::CondCode::GE, neg1, pos1));    // -1 >= 1 => 0
    b.EmitWriteGpr(4, b.EmitSetCond(prism::CondCode::GE_U, neg1, pos1));  // MAX >= 1 => 1

    const prism::IrTemp raw32 = b.EmitConst(0xFFFFFFFF80000001ULL);
    b.EmitWriteGpr(5, b.EmitAlu(prism::IrOp::ZEXT32, raw32));
    const prism::IrTemp raw64 = b.EmitConst(0x0000000080000001ULL);
    b.EmitWriteGpr(6, b.EmitAlu(prism::IrOp::SEXT32, raw64));

    // Exercise >512 temps to cover heap temporary allocation fallback in IrInterpreter.
    prism::IrTemp target = b.EmitConst(0x80001000ULL);
    for (int i = 0; i < 600; ++i) {
      target = b.EmitMov(target);
    }
    b.EmitExitIndirect(target, 7);

    ASSERT_TRUE(prism::VerifyIr(b.Block()));
    prism::CpuState cpu{};
    prism::IrRuntimeHooks hooks{};
    prism::RunIrBlock(b.Block(), cpu, hooks);
    EXPECT_EQ(cpu.gpr[1], 1ULL);
    EXPECT_EQ(cpu.gpr[2], 0ULL);
    EXPECT_EQ(cpu.gpr[3], 0ULL);
    EXPECT_EQ(cpu.gpr[4], 1ULL);
    EXPECT_EQ(cpu.gpr[5], 0x0000000080000001ULL);
    EXPECT_EQ(cpu.gpr[6], 0xFFFFFFFF80000001ULL);
    EXPECT_EQ(cpu.pc, 0x80001000ULL);
    EXPECT_EQ(cpu.next_pc, 0x80001000ULL);
    EXPECT_EQ(cpu.instret, 7ULL);
  }

  // GuestStore and GuestLoad width sign/zero extension normalization.
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp addr = b.EmitConst(0x80002000ULL);
    const prism::IrTemp val = b.EmitConst(0xAABBCCDD80818283ULL);
    b.EmitGuestStore(prism::MemWidth::U64, addr, val);
    b.EmitWriteGpr(10, b.EmitGuestLoad(prism::MemWidth::I8, addr));
    b.EmitWriteGpr(11, b.EmitGuestLoad(prism::MemWidth::U8, addr));
    b.EmitWriteGpr(12, b.EmitGuestLoad(prism::MemWidth::I16, addr));
    b.EmitWriteGpr(13, b.EmitGuestLoad(prism::MemWidth::U16, addr));
    b.EmitWriteGpr(14, b.EmitGuestLoad(prism::MemWidth::I32, addr));
    b.EmitWriteGpr(15, b.EmitGuestLoad(prism::MemWidth::U32, addr));
    b.EmitWriteGpr(16, b.EmitGuestLoad(prism::MemWidth::U64, addr));
    b.EmitExitDirect(0, 0x80000020ULL, 8);

    uint64_t mem_word = 0;
    prism::IrRuntimeHooks hooks{};
    hooks.guest_store = [&](prism::CpuState&, prism::Addr vaddr, uint64_t v, prism::MemWidth w,
                            prism::Addr, uint16_t) -> bool {
      EXPECT_EQ(vaddr, 0x80002000ULL);
      EXPECT_EQ(w, prism::MemWidth::U64);
      mem_word = v;
      return true;
    };
    hooks.guest_load = [&](prism::CpuState&, prism::Addr vaddr, prism::MemWidth, prism::Addr,
                           uint16_t, uint64_t& out) -> bool {
      EXPECT_EQ(vaddr, 0x80002000ULL);
      out = mem_word;
      return true;
    };

    prism::CpuState cpu{};
    prism::RunIrBlock(b.Block(), cpu, hooks);
    EXPECT_EQ(cpu.gpr[10], 0xFFFFFFFFFFFFFF83ULL);
    EXPECT_EQ(cpu.gpr[11], 0x0000000000000083ULL);
    EXPECT_EQ(cpu.gpr[12], 0xFFFFFFFFFFFF8283ULL);
    EXPECT_EQ(cpu.gpr[13], 0x0000000000008283ULL);
    EXPECT_EQ(cpu.gpr[14], 0xFFFFFFFF80818283ULL);
    EXPECT_EQ(cpu.gpr[15], 0x0000000080818283ULL);
    EXPECT_EQ(cpu.gpr[16], 0xAABBCCDD80818283ULL);
  }
}

TEST(IrTest, PrinterDeterministicSnapshot) {
  prism::IrBuilder b(0x80000000ULL);
  b.SetCurrentGuestPc(0x80000000ULL, 0);
  const prism::IrTemp t0 = b.EmitConst(0x10ULL);
  const prism::IrTemp t1 = b.EmitReadGpr(5);
  const prism::IrTemp t2 = b.EmitAlu(prism::IrOp::ADD, t0, t1);
  b.EmitWriteGpr(6, t2);
  b.SetCurrentGuestPc(0x80000004ULL, 1);
  const prism::IrTemp t3 = b.EmitGuestLoad(prism::MemWidth::I32, t2);
  b.EmitGuestStore(prism::MemWidth::U16, t2, t3);
  const size_t br = b.EmitBranchCond(prism::CondCode::NE, t3, t0, 0);
  b.EmitExitDirect(0, 0x80000008ULL, 2);
  const size_t taken = b.NextInstIndex();
  b.EmitExitDirect(1, 0x80000020ULL, 2);
  b.PatchBranchTarget(br, taken);

  const std::string printed = prism::PrintIr(b.Block());
  const std::string expected =
      "block 0x0000000080000000 (insns=2, temps=4):\n"
      "  [0] t0 = const.i64 0x10\n"
      "  [1] t1 = read_gpr x5\n"
      "  [2] t2 = add t0, t1\n"
      "  [3] write_gpr x6, t2\n"
      "  [4] t3 = guest_load.i32 [t2] ; pc=0x80000004 insns=1\n"
      "  [5] guest_store.u16 [t2], t3 ; pc=0x80000004 insns=1\n"
      "  [6] br_cond.ne t3, t0, @8\n"
      "  [7] exit_direct slot=0, next_pc=0x80000008, insns=2\n"
      "  [8] exit_direct slot=1, next_pc=0x80000020, insns=2\n";
  EXPECT_EQ(printed, expected);
  EXPECT_EQ(prism::PrintIr(b.Block()), printed);
}

TEST(IrTest, VerifierEnforcesStrictSsaPathSensitiveBranchDefsUniqueExitSlotsAndPcRelPage) {
  std::string err;

  // 1. Strict SSA: redefining an already-defined temporary (`t0`) must be rejected.
  {
    prism::IrBlock block{};
    block.start_pc = 0x8000'0000ULL;
    block.guest_insn_count = 1;
    block.temp_count = 1;

    prism::IrInst def1{};
    def1.op = prism::IrOp::CONST_I64;
    def1.dst = 0;
    def1.imm = 10;
    block.insts.push_back(def1);

    prism::IrInst def2{};
    def2.op = prism::IrOp::CONST_I64;
    def2.dst = 0;
    def2.imm = 20;
    block.insts.push_back(def2);

    prism::IrInst exit{};
    exit.op = prism::IrOp::EXIT_DIRECT;
    exit.subop = 0;
    exit.imm = 0x8000'0004ULL;
    exit.insns_so_far = 1;
    block.insts.push_back(exit);

    err.clear();
    EXPECT_FALSE(prism::VerifyIr(block, &err));
    EXPECT_NE(err.find("SSA"), std::string::npos);
  }

  // 2. Path-sensitive branch definedness: `t_only_fallthrough` defined strictly
  //    between `BRANCH_COND` and its forward target `@4` is uninitialized along
  //    the taken branch path and must be rejected if used at `@4`.
  {
    prism::IrBuilder b(0x8000'0000ULL);
    const prism::IrTemp a = b.EmitReadGpr(1);
    const prism::IrTemp zero = b.EmitConst(0ULL);
    const size_t br = b.EmitBranchCond(prism::CondCode::EQ, a, zero, 0);
    const prism::IrTemp only_fallthrough = b.EmitConst(99ULL);
    const size_t target = b.NextInstIndex();
    b.EmitWriteGpr(2, only_fallthrough);
    b.EmitExitDirect(0, 0x8000'0004ULL, 1);
    b.PatchBranchTarget(br, target);

    err.clear();
    EXPECT_FALSE(prism::VerifyIr(b.Block(), &err));
  }

  // 3. Valid branch join: a temp defined BEFORE `BRANCH_COND` remains defined on
  //    both the fallthrough and taken paths and passes verification cleanly.
  {
    prism::IrBuilder b(0x8000'0000ULL);
    const prism::IrTemp shared = b.EmitReadGpr(1);
    const prism::IrTemp zero = b.EmitConst(0ULL);
    const size_t br = b.EmitBranchCond(prism::CondCode::EQ, shared, zero, 0);
    b.EmitExitDirect(0, 0x8000'0004ULL, 1);
    const size_t target = b.NextInstIndex();
    b.EmitWriteGpr(2, shared);
    b.EmitExitDirect(1, 0x8000'0010ULL, 1);
    b.PatchBranchTarget(br, target);

    err.clear();
    EXPECT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;
  }

  // 4. Duplicate `EXIT_DIRECT` slot (`slot=0` used twice) must be rejected.
  {
    prism::IrBuilder b(0x8000'0000ULL);
    const prism::IrTemp a = b.EmitReadGpr(1);
    const prism::IrTemp zero = b.EmitConst(0ULL);
    const size_t br = b.EmitBranchCond(prism::CondCode::EQ, a, zero, 0);
    b.EmitExitDirect(0, 0x8000'0004ULL, 1);
    const size_t target = b.NextInstIndex();
    b.EmitExitDirect(0, 0x8000'0010ULL, 1);
    b.PatchBranchTarget(br, target);

    err.clear();
    EXPECT_FALSE(prism::VerifyIr(b.Block(), &err));
  }

  // 5. In a `pcrel` block, every trapping op's `guest_pc` must lie on `start_pc`'s 4 KiB page.
  {
    prism::IrBuilder b(0x1000'0040ULL);
    b.SetPcRel(true);
    b.SetCurrentGuestPc(0x1000'1000ULL, 1);  // Wrong 4 KiB page!
    const prism::IrTemp addr = b.EmitConst(0x2000'0000ULL);
    (void)b.EmitGuestLoad(prism::MemWidth::U64, addr);
    b.EmitExitDirect(0, 0x1000'0044ULL, 1);

    err.clear();
    EXPECT_FALSE(prism::VerifyIr(b.Block(), &err));
  }
}

TEST(IrTest, ExitTrapVerifiesPrintsOptimizesAndExecutes) {
  static auto set_trap_helper =
      +[](prism::CpuState* cpu, uint64_t cause, uint64_t, uint64_t, uint64_t) -> uint64_t {
    cpu->trap_pending = true;
    cpu->pending_trap.code = cause;
    return 0ULL;
  };

  prism::IrBuilder b(0x8000'0000ULL);
  b.SetCurrentGuestPc(0x8000'0000ULL, 1);
  const prism::IrTemp cause = b.EmitConst(2ULL);
  (void)b.EmitCallHelper(reinterpret_cast<void*>(set_trap_helper), {cause}, false);
  b.EmitExitTrap(1);

  std::string err;
  ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;
  EXPECT_NE(prism::PrintIr(b.Block()).find("exit_trap insns=1"), std::string::npos);

  prism::IrBlock opt = b.TakeBlock();
  prism::OptimizeIr(opt);
  ASSERT_TRUE(prism::VerifyIr(opt, &err)) << err;
  ASSERT_FALSE(opt.insts.empty());
  EXPECT_EQ(opt.insts.back().op, prism::IrOp::EXIT_TRAP);

  prism::CpuState cpu{};
  prism::RunIrBlock(opt, cpu, prism::IrRuntimeHooks{});
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.code, 2ULL);
}

TEST(IrTest, ReadWriteFprVerifierPrinterInterpreterAndOptimizerIncludingF0) {
  // 1. Verifier rejects out-of-range FPR indices (>= 32).
  {
    prism::IrBuilder b(0x80000000ULL);
    (void)b.EmitReadFpr(32);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    std::string err;
    EXPECT_FALSE(prism::VerifyIr(b.Block(), &err));
  }
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp v = b.EmitConst(0x1234ULL);
    b.EmitWriteFpr(32, v);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    std::string err;
    EXPECT_FALSE(prism::VerifyIr(b.Block(), &err));
  }

  // 2. Printer, interpreter, and optimizer preserve `f0` as a full read-write register
  //    (unlike `x0`), coalesce `write_fpr f0 -> read_fpr f0`, and flush dirty FPRs before
  //    trapping ops (`GUEST_LOAD`, `CALL_HELPER`) while invalidating read cache across calls.
  static auto mutate_f0_helper =
      +[](prism::CpuState* cpu, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
    // Confirm `f0` was flushed before the helper ran, then mutate `f0` inside the helper.
    EXPECT_EQ(cpu->fpr[0], 0xFFFF'FFFF'3F80'0000ULL);
    cpu->fpr[0] = 0xFFFF'FFFF'4000'0000ULL;
    return 0ULL;
  };

  prism::IrBuilder b(0x80000000ULL);
  const prism::IrTemp c1 = b.EmitConst(0xFFFF'FFFF'3F80'0000ULL);
  b.EmitWriteFpr(0, c1);
  const prism::IrTemp r0_cached = b.EmitReadFpr(0);
  b.EmitWriteFpr(31, r0_cached);
  (void)b.EmitCallHelper(reinterpret_cast<void*>(mutate_f0_helper), {}, false);
  const prism::IrTemp r0_reloaded = b.EmitReadFpr(0);
  b.EmitWriteFpr(1, r0_reloaded);
  b.EmitExitDirect(0, 0x80000010ULL, 4);

  std::string err;
  ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;
  const std::string printed = prism::PrintIr(b.Block());
  EXPECT_NE(printed.find("write_fpr f0"), std::string::npos);
  EXPECT_NE(printed.find("read_fpr f0"), std::string::npos);
  EXPECT_NE(printed.find("write_fpr f31"), std::string::npos);

  prism::IrBlock opt = b.Block();
  prism::OptimizeIr(opt);
  ASSERT_TRUE(prism::VerifyIr(opt, &err)) << err;

  // `r0_cached` before `CallHelper` should be coalesced away, leaving only 1 `READ_FPR` (after
  // call).
  size_t read_fpr_count = 0;
  for (const prism::IrInst& inst : opt.insts) {
    if (inst.op == prism::IrOp::READ_FPR) {
      ++read_fpr_count;
    }
  }
  EXPECT_EQ(read_fpr_count, 1U);

  prism::CpuState cpu_unopt{};
  prism::CpuState cpu_opt{};
  prism::IrRuntimeHooks hooks{};
  prism::RunIrBlock(b.Block(), cpu_unopt, hooks);
  prism::RunIrBlock(opt, cpu_opt, hooks);

  EXPECT_EQ(cpu_unopt.fpr[0], 0xFFFF'FFFF'4000'0000ULL);
  EXPECT_EQ(cpu_unopt.fpr[1], 0xFFFF'FFFF'4000'0000ULL);
  EXPECT_EQ(cpu_unopt.fpr[31], 0xFFFF'FFFF'3F80'0000ULL);
  EXPECT_EQ(cpu_opt.fpr[0], cpu_unopt.fpr[0]);
  EXPECT_EQ(cpu_opt.fpr[1], cpu_unopt.fpr[1]);
  EXPECT_EQ(cpu_opt.fpr[31], cpu_unopt.fpr[31]);

  // 3. Dirty `f0` must flush before trapping `GUEST_LOAD` / `GUEST_STORE` barriers
  //    so a mid-TB memory fault preserves the updated `cpu.fpr[0]` value.
  {
    prism::IrBuilder mb(0x80000000ULL);
    const prism::IrTemp v = mb.EmitConst(0x4009'21FB'5444'2D18ULL);
    mb.EmitWriteFpr(0, v);
    const prism::IrTemp bad_addr = mb.EmitConst(0xDEAD'BEEFULL);
    (void)mb.EmitGuestLoad(prism::MemWidth::U64, bad_addr);
    mb.EmitExitDirect(0, 0x80000008ULL, 2);

    prism::IrBlock mopt = mb.TakeBlock();
    prism::OptimizeIr(mopt);
    ASSERT_TRUE(prism::VerifyIr(mopt, &err)) << err;

    prism::CpuState cpu_fault{};
    prism::RunIrBlock(mopt, cpu_fault, prism::IrRuntimeHooks{});
    EXPECT_TRUE(cpu_fault.trap_pending);
    EXPECT_EQ(cpu_fault.fpr[0], 0x4009'21FB'5444'2D18ULL);
  }
}

TEST(IrTest, FenceOpVerifiesPrintsSurvivesOptimizerAndInterprets) {
  prism::IrBuilder b(0x80000000ULL);
  const prism::IrTemp c = b.EmitConst(42ULL);
  b.EmitWriteGpr(10, c);
  b.EmitFence();
  b.EmitExitDirect(0, 0x80000008ULL, 2);

  std::string err;
  ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;
  EXPECT_NE(prism::PrintIr(b.Block()).find("fence"), std::string::npos);

  // `OptimizeIr` must preserve `IrOp::FENCE` (side-effecting memory barrier).
  prism::IrBlock opt = b.Block();
  prism::OptimizeIr(opt);
  ASSERT_TRUE(prism::VerifyIr(opt, &err)) << err;

  bool has_fence = false;
  for (const prism::IrInst& inst : opt.insts) {
    if (inst.op == prism::IrOp::FENCE) {
      has_fence = true;
    }
  }
  EXPECT_TRUE(has_fence);

  prism::CpuState cpu{};
  prism::RunIrBlock(opt, cpu, prism::IrRuntimeHooks{});
  EXPECT_EQ(cpu.gpr[10], 42ULL);
  EXPECT_EQ(cpu.pc, 0x80000008ULL);
}

TEST(IrTest, ReusableIrOptScratchMatchesFreshOptimizeAcrossDiverseBlocks) {
  prism::IrOptScratch shared_scratch{};

  auto build_block = [](uint64_t seed, bool with_branch) {
    prism::IrBuilder b(0x80000000ULL + seed * 0x100ULL);
    const prism::IrTemp r1 = b.EmitReadGpr(1);
    const prism::IrTemp c1 = b.EmitConst(seed + 7ULL);
    const prism::IrTemp sum = b.EmitAlu(prism::IrOp::ADD, r1, c1);
    b.EmitWriteGpr(2, sum);
    const prism::IrTemp r2 = b.EmitReadGpr(2);
    const prism::IrTemp zero = b.EmitConst(0ULL);
    const prism::IrTemp same = b.EmitAlu(prism::IrOp::ADD, r2, zero);
    b.EmitWriteGpr(3, same);
    if (with_branch) {
      const size_t br = b.EmitBranchCond(prism::CondCode::EQ, same, zero, 0);
      b.EmitExitDirect(0, 0x80000100ULL, 2);
      const size_t taken = b.NextInstIndex();
      b.EmitWriteGpr(4, b.EmitConst(99ULL));
      b.EmitExitDirect(1, 0x80000200ULL, 2);
      b.PatchBranchTarget(br, taken);
    } else {
      b.EmitExitDirect(0, 0x80000040ULL, 2);
    }
    return b.TakeBlock();
  };

  for (uint64_t i = 0; i < 6; ++i) {
    prism::IrBlock fresh = build_block(i, (i % 2U) == 0U);
    prism::IrBlock reused = fresh;

    prism::OptimizeIr(fresh);
    prism::OptimizeIr(reused, shared_scratch);

    ASSERT_TRUE(prism::VerifyIr(fresh));
    ASSERT_TRUE(prism::VerifyIr(reused));
    EXPECT_EQ(prism::PrintIr(reused), prism::PrintIr(fresh));
  }
}

TEST(IrTest, ReadPcPageBaseVerifyPrintOptimizeCseAndRelocatedInterp) {
  // Build a PC-relative block compiled at `VA1 = 0x10000040` with two
  // straight-line `READ_PC_PAGE_BASE` ops (which must CSE into one) plus a
  // cross-page `EXIT_DIRECT` and a faulting `GUEST_LOAD` on the taken path.
  prism::IrBuilder b(0x10000040ULL);
  b.SetPcRel(true);
  b.SetCurrentGuestPc(0x10000040ULL, 0);

  const prism::IrTemp base1 = b.EmitReadPcPageBase();
  const prism::IrTemp auipc_off = b.EmitConst(0x1040ULL);
  const prism::IrTemp auipc_res = b.EmitAlu(prism::IrOp::ADD, base1, auipc_off);
  b.EmitWriteGpr(5, auipc_res);

  b.SetCurrentGuestPc(0x10000044ULL, 1);
  const prism::IrTemp base2 = b.EmitReadPcPageBase();
  const prism::IrTemp link_off = b.EmitConst(0x48ULL);
  const prism::IrTemp link_res = b.EmitAlu(prism::IrOp::ADD, base2, link_off);
  b.EmitWriteGpr(6, link_res);

  const prism::IrTemp trigger = b.EmitReadGpr(7);
  const prism::IrTemp zero = b.EmitConst(0ULL);
  const size_t br = b.EmitBranchCond(prism::CondCode::NE, trigger, zero, 0);

  // Fallthrough: cross-page exit (`+0x2080` relative to `0x10000000`).
  b.EmitExitDirect(0, 0x10002080ULL, 3);

  // Taken path: faulting load at `0x10000048` (offset `0x48`), followed by a
  // backward cross-page exit (`-0x1000` relative to `0x10000000`).
  const size_t taken = b.NextInstIndex();
  b.SetCurrentGuestPc(0x10000048ULL, 2);
  const prism::IrTemp bad_addr = b.EmitConst(0xDEAD0000ULL);
  (void)b.EmitGuestLoad(prism::MemWidth::U64, bad_addr);
  b.EmitExitDirect(1, 0x0FFFF000ULL, 3);
  b.PatchBranchTarget(br, taken);

  prism::IrBlock block = b.TakeBlock();
  std::string err;
  ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;
  const std::string printed = prism::PrintIr(block);
  EXPECT_NE(printed.find(", pcrel"), std::string::npos);
  EXPECT_NE(printed.find("read_pc_page_base"), std::string::npos);
  EXPECT_NE(printed.find("rel=+0x2080"), std::string::npos);
  EXPECT_NE(printed.find("rel=-0x1000"), std::string::npos);

  prism::OptimizeIr(block);
  ASSERT_TRUE(prism::VerifyIr(block, &err)) << err;

  // The two straight-line `READ_PC_PAGE_BASE` ops must CSE down to a single load.
  size_t pc_base_reads = 0;
  for (const prism::IrInst& inst : block.insts) {
    if (inst.op == prism::IrOp::READ_PC_PAGE_BASE) {
      ++pc_base_reads;
    }
  }
  EXPECT_EQ(pc_base_reads, 1U);

  // Execute the SAME `IrBlock` relocated to `VA2 = 0x20000000`: fallthrough path.
  prism::CpuState cpu{};
  cpu.pc_page_base = 0x20000000ULL;
  cpu.gpr[7] = 0ULL;
  prism::RunIrBlock(block, cpu, prism::IrRuntimeHooks{});
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(cpu.gpr[5], 0x20001040ULL);
  EXPECT_EQ(cpu.gpr[6], 0x20000048ULL);
  EXPECT_EQ(cpu.pc, 0x20002080ULL);
  EXPECT_EQ(cpu.next_pc, 0x20002080ULL);

  // Execute relocated to `VA3 = 0x30000000`: taken path faults with exact `VA3 + 0x48`.
  prism::CpuState cpu_fault{};
  cpu_fault.pc_page_base = 0x30000000ULL;
  cpu_fault.gpr[7] = 1ULL;
  prism::RunIrBlock(block, cpu_fault, prism::IrRuntimeHooks{});
  ASSERT_TRUE(cpu_fault.trap_pending);
  EXPECT_EQ(cpu_fault.pc, 0x30000048ULL);
  EXPECT_EQ(cpu_fault.instret, 2ULL);

  // Execute relocated to `VA3 = 0x30000000` with a succeeding load hook:
  // taken path exits via backward cross-page delta `rel=-0x1000` -> `0x2FFFF000`.
  prism::CpuState cpu_back{};
  cpu_back.pc_page_base = 0x30000000ULL;
  cpu_back.gpr[7] = 1ULL;
  prism::IrRuntimeHooks ok_hooks{};
  ok_hooks.guest_load = [](prism::CpuState&, prism::Addr, prism::MemWidth, prism::Addr, uint16_t,
                           uint64_t& out) {
    out = 0ULL;
    return true;
  };
  prism::RunIrBlock(block, cpu_back, ok_hooks);
  EXPECT_FALSE(cpu_back.trap_pending);
  EXPECT_EQ(cpu_back.pc, 0x2FFFF000ULL);
  EXPECT_EQ(cpu_back.next_pc, 0x2FFFF000ULL);
}

TEST(IrTest, TempCountTracksAllocationsAndSaturatesAtInvalidTemp) {
  prism::IrBuilder b(0x8000'0000ULL);
  EXPECT_EQ(b.TempCount(), 0U);
  EXPECT_FALSE(b.HasOverflow());

  (void)b.EmitConst(1ULL);
  (void)b.EmitConst(2ULL);
  EXPECT_EQ(b.TempCount(), 2U);
  EXPECT_FALSE(b.HasOverflow());

  // Drive `AllocTemp()` all the way to `kInvalidTemp` (`65535`) and confirm saturation.
  for (uint32_t i = 2U; i < prism::kInvalidTemp; ++i) {
    ASSERT_NE(b.AllocTemp(), prism::kInvalidTemp);
  }
  EXPECT_EQ(b.TempCount(), prism::kInvalidTemp);
  EXPECT_FALSE(b.HasOverflow());

  EXPECT_EQ(b.AllocTemp(), prism::kInvalidTemp);
  EXPECT_TRUE(b.HasOverflow());
  EXPECT_EQ(b.TempCount(), prism::kInvalidTemp);
}

TEST(IrTest, RunIrBlockSkipsOverflowedBlockWithoutOutOfBoundsAccess) {
  // Simulate a Release-mode `temp_overflow` block whose instruction writes `dst == kInvalidTemp`.
  prism::IrBlock block{};
  block.start_pc = 0x8000'0000ULL;
  block.temp_count = 4U;
  block.temp_overflow = true;

  prism::IrInst bad{};
  bad.op = prism::IrOp::CONST_I64;
  bad.dst = prism::kInvalidTemp;
  bad.imm = 0xDEAD'BEEFULL;
  block.insts.push_back(bad);

  prism::CpuState cpu{};
  cpu.pc = 0x8000'0000ULL;
  cpu.next_pc = 0x8000'0000ULL;
  prism::RunIrBlock(block, cpu, prism::IrRuntimeHooks{});

  EXPECT_EQ(cpu.pc, 0x8000'0000ULL);
  EXPECT_EQ(cpu.instret, 0ULL);
}

TEST(IrTest, OpTableMetadataAndForEachIrUseCoverAllOpcodes) {
  constexpr size_t kOpCount = static_cast<size_t>(prism::IrOp::COUNT);
  EXPECT_GE(kOpCount, 43U);

  for (size_t raw = 0; raw < kOpCount; ++raw) {
    const auto op = static_cast<prism::IrOp>(raw);
    EXPECT_TRUE(prism::IsValidIrOp(op));
    const prism::IrOpDesc& desc = prism::GetIrOpDesc(op);
    EXPECT_FALSE(desc.name.empty());
    EXPECT_EQ(prism::IrOpName(op), desc.name);
    EXPECT_LE(desc.num_srcs, 2U);
  }

  EXPECT_FALSE(prism::IsValidIrOp(prism::IrOp::COUNT));
  EXPECT_TRUE(prism::IrOpIsSext32(prism::IrOp::ADD_W));
  EXPECT_TRUE(prism::IrOpIsSext32(prism::IrOp::SHR_SW));
  EXPECT_TRUE(prism::IrOpIsSext32(prism::IrOp::SEXT32));
  EXPECT_FALSE(prism::IrOpIsSext32(prism::IrOp::ADD));

  auto collect_uses = [](const prism::IrInst& inst) {
    std::vector<prism::IrTemp> uses;
    prism::ForEachIrUse(inst, [&](prism::IrTemp t) { uses.push_back(t); });
    return uses;
  };

  // 0-src ops (`FENCE`, `CONST_I64`) visit no operands.
  prism::IrInst fence{};
  fence.op = prism::IrOp::FENCE;
  EXPECT_TRUE(collect_uses(fence).empty());

  // 1-src op (`GUEST_LOAD`) visits only `src1`.
  prism::IrInst load{};
  load.op = prism::IrOp::GUEST_LOAD;
  load.src1 = 3;
  load.src2 = 9;
  EXPECT_EQ(collect_uses(load), (std::vector<prism::IrTemp>{3}));

  // 2-src op (`BRANCH_COND`) visits `{src1, src2}`.
  prism::IrInst br{};
  br.op = prism::IrOp::BRANCH_COND;
  br.src1 = 4;
  br.src2 = 7;
  EXPECT_EQ(collect_uses(br), (std::vector<prism::IrTemp>{4, 7}));

  // `CALL_HELPER` visits `helper_args[0..min(argc, 4)-1]`.
  prism::IrInst call{};
  call.op = prism::IrOp::CALL_HELPER;
  call.helper_argc = 3;
  call.helper_args[0] = 1;
  call.helper_args[1] = 2;
  call.helper_args[2] = 5;
  EXPECT_EQ(collect_uses(call), (std::vector<prism::IrTemp>{1, 2, 5}));
}

TEST(IrTest, OptimizerPreservesGprCacheAcrossPreservesGprHelperAndTracksLoadSetCondExt) {
  auto dummy_helper =
      +[](prism::CpuState*, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t { return 0ULL; };

  auto count_op = [](const prism::IrBlock& blk, prism::IrOp op) {
    size_t n = 0;
    for (const prism::IrInst& inst : blk.insts) {
      if (inst.op == op) {
        ++n;
      }
    }
    return n;
  };

  // 1. `CallHelperEffect::PRESERVES_GPR` flushes dirty GPRs before the call and
  //    invalidates FPRs, while keeping read-only GPR cache entries warm.
  {
    prism::IrBuilder b(0x8000'1000ULL);
    const prism::IrTemp g5_a = b.EmitReadGpr(5);
    const prism::IrTemp f1_a = b.EmitReadFpr(1);
    b.EmitWriteGpr(7, g5_a);  // Dirty GPR before call -> must flush before helper.
    (void)b.EmitCallHelper(reinterpret_cast<void*>(dummy_helper), {f1_a}, false,
                           prism::CallHelperEffect::PRESERVES_GPR);
    const prism::IrTemp g5_b = b.EmitReadGpr(5);
    const prism::IrTemp f1_b = b.EmitReadFpr(1);
    b.EmitWriteGpr(6, g5_b);
    b.EmitWriteFpr(2, f1_b);
    b.EmitExitDirect(0, 0x8000'1004ULL, 1);

    prism::IrBlock blk = b.TakeBlock();
    prism::OptimizeIr(blk);
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(blk, &err)) << err;

    EXPECT_EQ(count_op(blk, prism::IrOp::READ_GPR), 1U);  // `x5` survived!
    EXPECT_EQ(count_op(blk, prism::IrOp::READ_FPR), 2U);  // `f1` invalidated!
    EXPECT_EQ(count_op(blk, prism::IrOp::WRITE_GPR), 2U);

    // Dirty `x7` must be flushed strictly before `CALL_HELPER`.
    size_t write_x7_idx = blk.insts.size();
    size_t call_idx = blk.insts.size();
    for (size_t i = 0; i < blk.insts.size(); ++i) {
      if (blk.insts[i].op == prism::IrOp::WRITE_GPR && blk.insts[i].subop == 7U) {
        write_x7_idx = i;
      }
      if (blk.insts[i].op == prism::IrOp::CALL_HELPER) {
        call_idx = i;
      }
    }
    EXPECT_LT(write_x7_idx, call_idx);
  }

  // 2. `CallHelperEffect::CLOBBER_ALL` still invalidates the GPR cache.
  {
    prism::IrBuilder b(0x8000'1000ULL);
    const prism::IrTemp g5_a = b.EmitReadGpr(5);
    (void)b.EmitCallHelper(reinterpret_cast<void*>(dummy_helper), {g5_a}, false,
                           prism::CallHelperEffect::CLOBBER_ALL);
    const prism::IrTemp g5_b = b.EmitReadGpr(5);
    b.EmitWriteGpr(6, g5_b);
    b.EmitExitDirect(0, 0x8000'1004ULL, 1);

    prism::IrBlock blk = b.TakeBlock();
    prism::OptimizeIr(blk);
    EXPECT_EQ(count_op(blk, prism::IrOp::READ_GPR), 2U);
  }

  // 3. `GUEST_LOAD` signed/unsigned widths and `SET_COND` propagate `is_sext32`/`is_zext32`.
  {
    prism::IrBuilder b(0x8000'2000ULL);
    const prism::IrTemp addr = b.EmitReadGpr(10);
    const prism::IrTemp s32 = b.EmitGuestLoad(prism::MemWidth::I32, addr);
    const prism::IrTemp u32 = b.EmitGuestLoad(prism::MemWidth::U32, addr);
    const prism::IrTemp cmp = b.EmitSetCond(prism::CondCode::LT, s32, u32);

    // All 4 redundant extensions below must fold away to `MOV` -> DCE:
    b.EmitWriteGpr(5, b.EmitAlu(prism::IrOp::SEXT32, s32));
    b.EmitWriteGpr(6, b.EmitAlu(prism::IrOp::ZEXT32, u32));
    b.EmitWriteGpr(7, b.EmitAlu(prism::IrOp::SEXT32, cmp));
    b.EmitWriteGpr(8, b.EmitAlu(prism::IrOp::ZEXT32, cmp));
    b.EmitExitDirect(0, 0x8000'2004ULL, 1);

    prism::IrBlock blk = b.TakeBlock();
    prism::OptimizeIr(blk);
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(blk, &err)) << err;
    EXPECT_EQ(count_op(blk, prism::IrOp::SEXT32), 0U);
    EXPECT_EQ(count_op(blk, prism::IrOp::ZEXT32), 0U);
  }

  // 4. Negative check: `GUEST_LOAD(U32)` is zero-extended, NOT sign-extended!
  {
    prism::IrBuilder b(0x8000'3000ULL);
    const prism::IrTemp addr = b.EmitReadGpr(10);
    const prism::IrTemp u32 = b.EmitGuestLoad(prism::MemWidth::U32, addr);
    b.EmitWriteGpr(5, b.EmitAlu(prism::IrOp::SEXT32, u32));
    b.EmitExitDirect(0, 0x8000'3004ULL, 1);

    prism::IrBlock blk = b.TakeBlock();
    prism::OptimizeIr(blk);
    EXPECT_EQ(count_op(blk, prism::IrOp::SEXT32), 1U);
  }
}

TEST(IrTest, BitmanipEvalAluVerifyPrintAndConstantFold) {
  using prism::EvalIrAlu;
  using prism::IrOp;

  // Verify exact `EvalIrAlu` edge-case semantics across all 25 new Bitmanip IR ops.
  EXPECT_EQ(EvalIrAlu(IrOp::SEXT8, 0x1234'5680ULL, 0ULL), 0xFFFF'FFFF'FFFF'FF80ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::SEXT8, 0x1234'567FULL, 0ULL), 0x7FULL);
  EXPECT_EQ(EvalIrAlu(IrOp::SEXT16, 0x1234'8001ULL, 0ULL), 0xFFFF'FFFF'FFFF'8001ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::ZEXT16, 0xFFFF'FFFF'FFFF'8001ULL, 0ULL), 0x8001ULL);

  EXPECT_EQ(EvalIrAlu(IrOp::ANDN, 0xF0F0ULL, 0x0FF0ULL), 0xF000ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::ORN, 0xF0F0ULL, 0xFFFF'FFFF'FFFF'0FF0ULL), 0xF0FFULL);
  EXPECT_EQ(EvalIrAlu(IrOp::XNOR, 0xF0F0ULL, 0x0FF0ULL), ~0xFF00ULL);

  EXPECT_EQ(EvalIrAlu(IrOp::MIN, static_cast<uint64_t>(-5), 3ULL), static_cast<uint64_t>(-5));
  EXPECT_EQ(EvalIrAlu(IrOp::MIN_U, static_cast<uint64_t>(-5), 3ULL), 3ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::MAX, static_cast<uint64_t>(-5), 3ULL), 3ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::MAX_U, static_cast<uint64_t>(-5), 3ULL), static_cast<uint64_t>(-5));

  EXPECT_EQ(EvalIrAlu(IrOp::CLZ, 0ULL, 0ULL), 64ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CLZ, 1ULL << 63, 0ULL), 0ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CLZ_W, 0xFFFF'FFFF'0000'0000ULL, 0ULL), 32ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CLZ_W, 0x0080'0000ULL, 0ULL), 8ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CTZ, 0ULL, 0ULL), 64ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CTZ, 1ULL << 40, 0ULL), 40ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CTZ_W, 0xFFFF'FFFF'0000'0000ULL, 0ULL), 32ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CTZ_W, 0x0000'0010ULL, 0ULL), 4ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CPOP, 0xF0F0'5555'AAAA'00FFULL, 0ULL), 32ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CPOP_W, 0xFFFF'FFFF'0000'0007ULL, 0ULL), 3ULL);

  EXPECT_EQ(EvalIrAlu(IrOp::ROL, 0x8000'0000'0000'0001ULL, 1ULL), 0x0000'0000'0000'0003ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::ROR, 0x8000'0000'0000'0001ULL, 1ULL), 0xC000'0000'0000'0000ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::ROL_W, 0x1234'5678'4000'0001ULL, 1ULL), 0xFFFF'FFFF'8000'0002ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::ROR_W, 0x1234'5678'0000'0001ULL, 1ULL), 0xFFFF'FFFF'8000'0000ULL);

  EXPECT_EQ(EvalIrAlu(IrOp::REV8, 0x0123'4567'89AB'CDEFULL, 0ULL), 0xEFCD'AB89'6745'2301ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::ORC_B, 0x0001'0080'0000'FF00ULL, 0ULL), 0x00FF'00FF'0000'FF00ULL);

  // Carry-less multiply identity: `clmulr(a, b) == (clmulh(a, b) << 1) | (clmul(a, b) >> 63)`.
  const uint64_t ca = 0xD3A7'91F5'4C2E'8B03ULL;
  const uint64_t cb = 0x9E37'79B9'7F4A'7C15ULL;
  const uint64_t clo = EvalIrAlu(IrOp::CLMUL, ca, cb);
  const uint64_t chi = EvalIrAlu(IrOp::CLMUL_H, ca, cb);
  const uint64_t crev = EvalIrAlu(IrOp::CLMUL_R, ca, cb);
  EXPECT_EQ(crev, (chi << 1) | (clo >> 63));
  EXPECT_EQ(EvalIrAlu(IrOp::CLMUL, 0x5ULL, 0x3ULL), 0xFULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CLMUL_H, 1ULL << 63, 1ULL << 63), 1ULL << 62);

  // Build an `IrBlock` using representative unary & binary Bitmanip ops,
  // verify `VerifyIr`, `PrintIr`, constant folding, and `RunIrBlock`.
  prism::IrBuilder b(0x8000'4000ULL);
  const prism::IrTemp c1 = b.EmitConst(ca);
  const prism::IrTemp c2 = b.EmitConst(cb);
  const prism::IrTemp t_rev = b.EmitAlu(IrOp::REV8, c1);
  const prism::IrTemp t_clm = b.EmitAlu(IrOp::CLMUL, c1, c2);
  b.EmitWriteGpr(5, t_rev);
  b.EmitWriteGpr(6, t_clm);
  b.EmitExitDirect(0, 0x8000'4008ULL, 2);

  prism::IrBlock blk = b.TakeBlock();
  std::string err;
  ASSERT_TRUE(prism::VerifyIr(blk, &err)) << err;
  const std::string printed = prism::PrintIr(blk);
  EXPECT_NE(printed.find("rev8"), std::string::npos);
  EXPECT_NE(printed.find("clmul"), std::string::npos);

  prism::OptimizeIr(blk);
  ASSERT_TRUE(prism::VerifyIr(blk, &err)) << err;

  prism::CpuState cpu{};
  prism::RunIrBlock(blk, cpu, prism::IrRuntimeHooks{});
  EXPECT_EQ(cpu.gpr[5], EvalIrAlu(IrOp::REV8, ca, 0ULL));
  EXPECT_EQ(cpu.gpr[6], clo);
}

TEST(IrTest, ZicondEvalAluAndCboZeroBarrierOptimizerAndInterpreter) {
  using prism::EvalIrAlu;
  using prism::IrOp;

  EXPECT_EQ(EvalIrAlu(IrOp::CZERO_EQZ, 0xDEAD'BEEFULL, 0ULL), 0ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CZERO_EQZ, 0xDEAD'BEEFULL, 1ULL), 0xDEAD'BEEFULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CZERO_EQZ, 0xDEAD'BEEFULL, ~uint64_t{0}), 0xDEAD'BEEFULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CZERO_NEZ, 0xDEAD'BEEFULL, 0ULL), 0xDEAD'BEEFULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CZERO_NEZ, 0xDEAD'BEEFULL, 1ULL), 0ULL);
  EXPECT_EQ(EvalIrAlu(IrOp::CZERO_NEZ, 0xDEAD'BEEFULL, ~uint64_t{0}), 0ULL);

  // `IrOptimizer::CoalesceGprsAndInsertBarriers` must flush dirty GPR writes
  // BEFORE `IrOp::CBO_ZERO` (preserving precise mid-TB traps) while keeping
  // clean GPR reads cached across it.
  prism::IrBuilder b(0x0000'0000'0000'0100ULL);
  b.SetPcRel(true);
  b.SetCurrentGuestPc(0x0000'0000'0000'0100ULL, 0);
  const prism::IrTemp t_addr = b.EmitReadGpr(10);
  const prism::IrTemp t_val = b.EmitReadGpr(11);
  const prism::IrTemp t_cz = b.EmitAlu(IrOp::CZERO_EQZ, t_val, t_addr);
  b.EmitWriteGpr(12, t_cz);  // Dirty write BEFORE `cbo.zero` -> must flush before `cbo.zero`.
  b.SetCurrentGuestPc(0x0000'0000'0000'0104ULL, 1);
  b.EmitCboZero(t_addr);
  const prism::IrTemp t_addr2 = b.EmitReadGpr(10);  // Clean read -> coalesced across `cbo.zero`.
  b.EmitWriteGpr(13, t_addr2);
  b.EmitExitDirect(0, 0x108ULL, 2);

  prism::IrBlock blk = b.TakeBlock();
  std::string err;
  ASSERT_TRUE(prism::VerifyIr(blk, &err)) << err;
  EXPECT_NE(prism::PrintIr(blk).find("cbo.zero"), std::string::npos);

  prism::OptimizeIr(blk);
  ASSERT_TRUE(prism::VerifyIr(blk, &err)) << err;

  // Verify `write_gpr x12` appears strictly BEFORE `cbo.zero` in the optimized block.
  size_t w12_idx = blk.insts.size();
  size_t cbo_idx = blk.insts.size();
  for (size_t i = 0; i < blk.insts.size(); ++i) {
    if (blk.insts[i].op == IrOp::WRITE_GPR && blk.insts[i].subop == 12U) {
      w12_idx = i;
    } else if (blk.insts[i].op == IrOp::CBO_ZERO) {
      cbo_idx = i;
    }
  }
  ASSERT_LT(w12_idx, blk.insts.size());
  ASSERT_LT(cbo_idx, blk.insts.size());
  EXPECT_LT(w12_idx, cbo_idx);

  // Verify `IrInterpreter` relocates `fault_pc` via `cpu.pc_page_base` on `pcrel` blocks
  // and leaves `x12` committed when `cbo.zero` traps.
  prism::CpuState cpu{};
  cpu.pc_page_base = 0x0000'0012'3456'0000ULL;
  cpu.gpr[10] = 0x8000'2018ULL;
  cpu.gpr[11] = 0x55AA'1122ULL;
  prism::Addr observed_vaddr = 0;
  prism::Addr observed_pc = 0;
  uint16_t observed_insns = 0;
  prism::IrRuntimeHooks hooks{};
  hooks.cbo_zero = [&](prism::CpuState& c, prism::Addr va, uint16_t insns, prism::Addr pc) -> bool {
    observed_vaddr = va;
    observed_pc = pc;
    observed_insns = insns;
    c.trap_pending = true;
    c.pending_trap = prism::TrapCause::Exception(prism::ExceptionCode::STORE_AMO_PAGE_FAULT, va);
    c.pc = pc;
    return false;
  };
  prism::RunIrBlock(blk, cpu, hooks);
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(observed_vaddr, 0x8000'2018ULL);
  EXPECT_EQ(observed_pc, 0x0000'0012'3456'0104ULL);
  EXPECT_EQ(observed_insns, 1U);
  EXPECT_EQ(cpu.gpr[12], 0x55AA'1122ULL);  // Flushed before trap!
  EXPECT_EQ(cpu.gpr[13], 0ULL);            // Post-trap write never ran.

  // Null `hooks.cbo_zero` raises `STORE_AMO_ACCESS_FAULT` with relocated `fault_pc`.
  prism::CpuState cpu_null{};
  cpu_null.pc_page_base = 0x0000'0040'0000'0000ULL;
  cpu_null.gpr[10] = 0x9999ULL;
  prism::RunIrBlock(blk, cpu_null, prism::IrRuntimeHooks{});
  EXPECT_TRUE(cpu_null.trap_pending);
  EXPECT_EQ(cpu_null.pending_trap.code,
            static_cast<uint64_t>(prism::ExceptionCode::STORE_AMO_ACCESS_FAULT));
  EXPECT_EQ(cpu_null.pending_trap.tval, 0x9999ULL);
  EXPECT_EQ(cpu_null.pc, 0x0000'0040'0000'0104ULL);
}

TEST(IrTest, OpTableSemanticFlagCountsAndExtensionPredicates) {
  using prism::IrOp;

  constexpr size_t kOpCount = static_cast<size_t>(IrOp::COUNT);
  EXPECT_EQ(kOpCount, 72U);

  size_t shift_count = 0;
  size_t zext32_count = 0;
  size_t mem_slow_count = 0;
  size_t gpr_barrier_count = 0;

  for (size_t raw = 0; raw < kOpCount; ++raw) {
    const auto op = static_cast<IrOp>(raw);
    if (prism::IrOpIsShift(op)) {
      ++shift_count;
    }
    if (prism::IrOpIsZext32(op)) {
      ++zext32_count;
    }
    if (prism::IrOpIsMemSlow(op)) {
      ++mem_slow_count;
    }
    if (prism::IrOpIsGprBarrier(op)) {
      ++gpr_barrier_count;
    }
  }

  EXPECT_EQ(shift_count, 10U);
  EXPECT_EQ(zext32_count, 9U);
  EXPECT_EQ(mem_slow_count, 3U);
  EXPECT_EQ(gpr_barrier_count, 8U);

  // `SET_COND` yields 0 or 1 (both sign- and zero-extended across [63:32]).
  EXPECT_TRUE(prism::IrOpIsSext32(IrOp::SET_COND));
  EXPECT_TRUE(prism::IrOpIsZext32(IrOp::SET_COND));

  // `ZEXT32` sets ONLY `kZext32` (bit 31 may be 1, so it is NOT `kSext32`).
  EXPECT_TRUE(prism::IrOpIsZext32(IrOp::ZEXT32));
  EXPECT_FALSE(prism::IrOpIsSext32(IrOp::ZEXT32));

  // Narrow unsigned and bit-count ops fit in `[0, 65535]` -> both `kSext32` and `kZext32`.
  for (IrOp op :
       {IrOp::ZEXT16, IrOp::CLZ, IrOp::CLZ_W, IrOp::CTZ, IrOp::CTZ_W, IrOp::CPOP, IrOp::CPOP_W}) {
    EXPECT_TRUE(prism::IrOpIsSext32(op)) << prism::IrOpName(op);
    EXPECT_TRUE(prism::IrOpIsZext32(op)) << prism::IrOpName(op);
  }

  // SoftTLB guest memory ops carry `kMemSlow`.
  for (IrOp op : {IrOp::GUEST_LOAD, IrOp::GUEST_STORE, IrOp::CBO_ZERO}) {
    EXPECT_TRUE(prism::IrOpIsMemSlow(op)) << prism::IrOpName(op);
  }
  EXPECT_FALSE(prism::IrOpIsMemSlow(IrOp::CALL_HELPER));
}

TEST(IrTest, OptimizerEliminatesRedundantZext32ViaFlagsAndKeepsPreservesGprCache) {
  using prism::IrOp;

  auto count_op = [](const prism::IrBlock& blk, IrOp op) {
    size_t n = 0;
    for (const prism::IrInst& inst : blk.insts) {
      if (inst.op == op) {
        ++n;
      }
    }
    return n;
  };

  // 1. Redundant `ZEXT32` after `CLZ`, `ZEXT16`, and `SET_COND` must be folded
  //    to `MOV` and eliminated by DCE, while `SEXT32` after `ZEXT32` must stay.
  {
    prism::IrBuilder b(0x8000'5000ULL);
    const prism::IrTemp a = b.EmitReadGpr(5);
    const prism::IrTemp c = b.EmitReadGpr(6);

    const prism::IrTemp clz_v = b.EmitAlu(IrOp::CLZ, a);
    const prism::IrTemp zext16_v = b.EmitAlu(IrOp::ZEXT16, a);
    const prism::IrTemp cmp_v = b.EmitSetCond(prism::CondCode::LT_U, a, c);
    const prism::IrTemp zext32_v = b.EmitAlu(IrOp::ZEXT32, a);

    b.EmitWriteGpr(10, b.EmitAlu(IrOp::ZEXT32, clz_v));
    b.EmitWriteGpr(11, b.EmitAlu(IrOp::ZEXT32, zext16_v));
    b.EmitWriteGpr(12, b.EmitAlu(IrOp::ZEXT32, cmp_v));
    // Must NOT be eliminated: bit 31 of `zext32_v` can be 1.
    b.EmitWriteGpr(13, b.EmitAlu(IrOp::SEXT32, zext32_v));
    b.EmitExitDirect(0, 0x8000'5004ULL, 1);

    prism::IrBlock blk = b.TakeBlock();
    prism::OptimizeIr(blk);
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(blk, &err)) << err;

    // Only the original `zext32_v` remains; all 3 redundant `ZEXT32` ops vanish.
    EXPECT_EQ(count_op(blk, IrOp::ZEXT32), 1U);
    EXPECT_EQ(count_op(blk, IrOp::SEXT32), 1U);

    prism::CpuState cpu{};
    cpu.gpr[5] = 0x1234'5678'8000'BEEFULL;
    cpu.gpr[6] = 0xFFFF'FFFF'FFFF'FFFFULL;
    prism::RunIrBlock(blk, cpu, prism::IrRuntimeHooks{});
    EXPECT_EQ(cpu.gpr[10], static_cast<uint64_t>(std::countl_zero(cpu.gpr[5])));
    EXPECT_EQ(cpu.gpr[11], 0xBEEFULL);
    EXPECT_EQ(cpu.gpr[12], 1ULL);
    EXPECT_EQ(cpu.gpr[13], 0xFFFF'FFFF'8000'BEEFULL);
  }

  // 2. `CoalesceGprsAndInsertBarriers` handles `CALL_HELPER(PRESERVES_GPR)`
  //    before the `IrOpIsGprBarrier` fallback so read-only GPR caching survives
  //    across `PRESERVES_GPR` helpers while still flushing dirty GPRs beforehand.
  {
    auto preserves_gpr_helper =
        +[](prism::CpuState* cpu, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t {
      EXPECT_EQ(cpu->gpr[8], 0x1234ULL);
      return 0ULL;
    };

    prism::IrBuilder b(0x8000'6000ULL);
    const prism::IrTemp x5_first = b.EmitReadGpr(5);
    b.EmitWriteGpr(8, b.EmitConst(0x1234ULL));
    (void)b.EmitCallHelper(reinterpret_cast<void*>(preserves_gpr_helper), {x5_first}, false,
                           prism::CallHelperEffect::PRESERVES_GPR);
    const prism::IrTemp x5_second = b.EmitReadGpr(5);
    b.EmitWriteGpr(9, x5_second);
    b.EmitExitDirect(0, 0x8000'6004ULL, 1);

    prism::IrBlock blk = b.TakeBlock();
    prism::OptimizeIr(blk);
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(blk, &err)) << err;

    EXPECT_EQ(count_op(blk, IrOp::READ_GPR), 1U);

    prism::CpuState cpu{};
    cpu.gpr[5] = 0xCAFE'BABEULL;
    prism::RunIrBlock(blk, cpu, prism::IrRuntimeHooks{});
    EXPECT_EQ(cpu.gpr[8], 0x1234ULL);
    EXPECT_EQ(cpu.gpr[9], 0xCAFE'BABEULL);
  }
}

}  // namespace
