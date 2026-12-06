#include <gtest/gtest.h>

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

extern "C" uint64_t test_sum4_and_mutate_x12(prism::CpuState* cpu, uint64_t a0, uint64_t a1,
                                             uint64_t a2, uint64_t a3) {
    if (cpu != nullptr) {
        // Expect prior guest write to x12 to have been flushed before CallHelper.
        EXPECT_EQ(cpu->gpr[12], 0xABCDULL);
        cpu->gpr[12] = 0xDEADULL;
    }
    return a0 + a1 + a2 + a3;
}

extern "C" uint64_t test_faulting_helper(prism::CpuState* cpu, uint64_t a0, uint64_t /*a1*/,
                                         uint64_t /*a2*/, uint64_t /*a3*/) {
    if (cpu != nullptr) {
        cpu->trap_pending = true;
        cpu->pending_trap =
            prism::TrapCause::exception(prism::ExceptionCode::IllegalInstruction, a0);
        cpu->pc = 0x80000010ULL;
        cpu->instret += 2;
    }
    return 0;
}

TEST(IrTest, VerifierAcceptsValidBlocksAndRejectsInvalid) {
    // Valid block with BranchCond -> ExitDirect(slot 0) / ExitDirect(slot 1).
    {
        prism::IrBuilder b(0x80000000ULL);
        b.set_current_guest_pc(0x80000000ULL, 0);
        const prism::IrTemp t_a = b.emit_read_gpr(5);
        const prism::IrTemp t_b = b.emit_const(10);
        const prism::IrTemp t_sum = b.emit_alu(prism::IrOp::Add, t_a, t_b);
        b.emit_write_gpr(6, t_sum);

        b.set_current_guest_pc(0x80000004ULL, 1);
        const size_t br_idx = b.emit_branch_cond(prism::CondCode::Eq, t_a, t_b, 0);
        b.emit_exit_direct(0, 0x80000008ULL, 2);
        const size_t taken_idx = b.next_inst_index();
        b.emit_exit_direct(1, 0x80000100ULL, 2);
        b.patch_branch_target(br_idx, taken_idx);

        std::string err;
        EXPECT_TRUE(prism::verify_ir(b.block(), &err)) << err;
    }

    // Valid block with CallHelper and ExitIndirect.
    {
        prism::IrBuilder b(0x80000000ULL);
        b.set_current_guest_pc(0x80000000ULL, 0);
        const prism::IrTemp t0 = b.emit_const(1);
        const prism::IrTemp t1 = b.emit_const(2);
        const prism::IrTemp res =
            b.emit_call_helper(reinterpret_cast<void*>(&test_sum4_and_mutate_x12), {t0, t1}, true);
        b.emit_exit_indirect(res, 1);

        std::string err;
        EXPECT_TRUE(prism::verify_ir(b.block(), &err)) << err;
    }

    // Empty block rejected.
    {
        prism::IrBlock empty{};
        std::string err;
        EXPECT_FALSE(prism::verify_ir(empty, &err));
        EXPECT_FALSE(err.empty());
    }

    // Missing terminator rejected.
    {
        prism::IrBuilder b(0x80000000ULL);
        const prism::IrTemp t0 = b.emit_const(42);
        b.emit_write_gpr(10, t0);
        std::string err;
        EXPECT_FALSE(prism::verify_ir(b.block(), &err));
        EXPECT_FALSE(err.empty());
    }

    // Use-before-def rejected (temp referenced before its definition).
    {
        prism::IrBlock bad{};
        bad.start_pc = 0x80000000ULL;
        bad.temp_count = 2;
        prism::IrInst add_inst{};
        add_inst.op = prism::IrOp::Add;
        add_inst.dst = 1;
        add_inst.src1 = 0;  // Not defined yet!
        add_inst.src2 = 0;
        bad.insts.push_back(add_inst);

        prism::IrInst def_inst{};
        def_inst.op = prism::IrOp::ConstI64;
        def_inst.dst = 0;
        def_inst.imm = 7;
        bad.insts.push_back(def_inst);

        prism::IrInst exit_inst{};
        exit_inst.op = prism::IrOp::ExitDirect;
        exit_inst.subop = 0;
        exit_inst.imm = 0x80000004ULL;
        exit_inst.insns_so_far = 1;
        bad.insts.push_back(exit_inst);

        std::string err;
        EXPECT_FALSE(prism::verify_ir(bad, &err));
        EXPECT_FALSE(err.empty());
    }

    // Invalid GPR index rejected.
    {
        prism::IrBuilder b(0x80000000ULL);
        b.emit_read_gpr(32);
        b.emit_exit_direct(0, 0x80000004ULL, 1);
        EXPECT_FALSE(prism::verify_ir(b.block()));
    }

    // Backward BranchCond target rejected.
    {
        prism::IrBuilder b(0x80000000ULL);
        const prism::IrTemp t0 = b.emit_const(1);
        b.emit_branch_cond(prism::CondCode::Eq, t0, t0, 0);
        b.emit_exit_direct(0, 0x80000004ULL, 1);
        EXPECT_FALSE(prism::verify_ir(b.block()));
    }

    // Out-of-range BranchCond target, invalid ExitDirect slot, invalid MemWidth,
    // invalid CondCode, null CallHelper, argc > 4, and unreachable tail rejected.
    {
        prism::IrBuilder b(0x80000000ULL);
        const prism::IrTemp t0 = b.emit_const(1);
        b.emit_branch_cond(prism::CondCode::Eq, t0, t0, 99);
        b.emit_exit_direct(0, 0x80000004ULL, 1);
        EXPECT_FALSE(prism::verify_ir(b.block()));
    }
    {
        prism::IrBuilder b(0x80000000ULL);
        b.emit_exit_direct(2, 0x80000004ULL, 1);
        EXPECT_FALSE(prism::verify_ir(b.block()));
    }
    {
        prism::IrBlock bad{};
        bad.temp_count = 1;
        bad.insts.push_back(prism::IrInst{prism::IrOp::ConstI64, 0, prism::kInvalidTemp,
                                          prism::kInvalidTemp, 0x1000});
        bad.insts.push_back(
            prism::IrInst{prism::IrOp::GuestLoad, 0, 0, prism::kInvalidTemp, 0, 0, 0, 99});
        bad.insts.push_back(prism::IrInst{prism::IrOp::ExitDirect, prism::kInvalidTemp,
                                          prism::kInvalidTemp, prism::kInvalidTemp, 0x80000004ULL,
                                          0, 1, 0});
        EXPECT_FALSE(prism::verify_ir(bad));
    }
    {
        prism::IrBuilder b(0x80000000ULL);
        const prism::IrTemp t0 = b.emit_const(1);
        b.emit_call_helper(nullptr, {t0}, false);
        b.emit_exit_direct(0, 0x80000004ULL, 1);
        EXPECT_FALSE(prism::verify_ir(b.block()));
    }
    {
        prism::IrBuilder b(0x80000000ULL);
        const prism::IrTemp t0 = b.emit_const(1);
        const prism::IrTemp args[5] = {t0, t0, t0, t0, t0};
        b.emit_call_helper(reinterpret_cast<void*>(&test_sum4_and_mutate_x12), args, 5, false);
        b.emit_exit_direct(0, 0x80000004ULL, 1);
        EXPECT_FALSE(prism::verify_ir(b.block()));
    }
    {
        prism::IrBuilder b(0x80000000ULL);
        b.emit_exit_direct(0, 0x80000004ULL, 1);
        b.emit_exit_direct(1, 0x80000008ULL, 1);
        EXPECT_FALSE(prism::verify_ir(b.block()));
    }
}

TEST(IrTest, OptimizerConstantFoldsDceAndCoalescesGprs) {
    prism::IrBuilder b(0x80000000ULL);
    b.set_current_guest_pc(0x80000000ULL, 0);
    const prism::IrTemp t_dead = b.emit_const(9999);
    (void)t_dead;

    // WriteGpr(x5, 10) overwritten by WriteGpr(x5, 10) / folded read into x6 = 10 + 32 = 42.
    const prism::IrTemp t_stale = b.emit_const(777);
    b.emit_write_gpr(5, t_stale);  // Dead store overridden before any barrier.

    const prism::IrTemp t10 = b.emit_const(10);
    b.emit_write_gpr(5, t10);
    const prism::IrTemp t_read_x5 = b.emit_read_gpr(5);

    b.set_current_guest_pc(0x80000004ULL, 1);
    const prism::IrTemp t32 = b.emit_const(32);
    const prism::IrTemp t_sum = b.emit_alu(prism::IrOp::Add, t_read_x5, t32);
    b.emit_write_gpr(6, t_sum);

    // x0 writes must be dropped and x0 reads folded to 0.
    const prism::IrTemp t_x0 = b.emit_read_gpr(0);
    const prism::IrTemp t_sum_x0 = b.emit_alu(prism::IrOp::Add, t_sum, t_x0);
    b.emit_write_gpr(0, t_sum_x0);
    b.emit_write_gpr(7, t_sum_x0);

    b.emit_exit_direct(0, 0x80000008ULL, 2);

    prism::IrBlock block = b.take_block();
    ASSERT_TRUE(prism::verify_ir(block));

    prism::optimize_ir(block);
    std::string err;
    ASSERT_TRUE(prism::verify_ir(block, &err)) << err;

    bool saw_const_42 = false;
    bool saw_add = false;
    bool saw_read_gpr = false;
    bool saw_write_x0 = false;
    bool saw_dead_777 = false;
    bool saw_dead_9999 = false;
    for (const auto& inst : block.insts) {
        if (inst.op == prism::IrOp::ConstI64 && inst.imm == 42) {
            saw_const_42 = true;
        }
        if (inst.op == prism::IrOp::ConstI64 && inst.imm == 777) {
            saw_dead_777 = true;
        }
        if (inst.op == prism::IrOp::ConstI64 && inst.imm == 9999) {
            saw_dead_9999 = true;
        }
        if (inst.op == prism::IrOp::Add) {
            saw_add = true;
        }
        if (inst.op == prism::IrOp::ReadGpr) {
            saw_read_gpr = true;
        }
        if (inst.op == prism::IrOp::WriteGpr && inst.subop == 0) {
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
    prism::run_ir_block(block, cpu, hooks);
    EXPECT_EQ(cpu.gpr[5], 10ULL);
    EXPECT_EQ(cpu.gpr[6], 42ULL);
    EXPECT_EQ(cpu.gpr[7], 42ULL);
    EXPECT_EQ(cpu.pc, 0x80000008ULL);
    EXPECT_EQ(cpu.instret, 2ULL);
}

TEST(IrTest, OptimizerAlgebraicSimplificationPreserves32BitSignExt) {
    prism::IrBuilder b(0x80000000ULL);
    b.set_current_guest_pc(0x80000000ULL, 0);
    const prism::IrTemp t_in = b.emit_read_gpr(5);
    const prism::IrTemp t_zero = b.emit_const(0);
    const prism::IrTemp t_addw = b.emit_alu(prism::IrOp::AddW, t_in, t_zero);
    const prism::IrTemp t_xor_self = b.emit_alu(prism::IrOp::Xor, t_in, t_in);
    b.emit_write_gpr(6, t_addw);
    b.emit_write_gpr(7, t_xor_self);
    b.emit_exit_direct(0, 0x80000004ULL, 1);

    prism::IrBlock block = b.take_block();
    prism::optimize_ir(block);
    ASSERT_TRUE(prism::verify_ir(block));

    prism::CpuState cpu{};
    cpu.gpr[5] = 0x0000000080000001ULL;
    cpu.gpr[7] = 0xFFFFFFFFFFFFFFFFULL;
    prism::IrRuntimeHooks hooks{};
    prism::run_ir_block(block, cpu, hooks);

    EXPECT_EQ(cpu.gpr[6], 0xFFFFFFFF80000001ULL);
    EXPECT_EQ(cpu.gpr[7], 0ULL);
}

TEST(IrTest, PreciseMidTbTrapFlushReviewFocus3) {
    prism::IrBuilder b(0x80000000ULL);

    // Instruction 0 (0x80000000): x10 = 0x1111
    b.set_current_guest_pc(0x80000000ULL, 0);
    const prism::IrTemp t_val1 = b.emit_const(0x1111ULL);
    b.emit_write_gpr(10, t_val1);

    // Instruction 1 (0x80000004): GuestLoad that faults (1 prior insn retired).
    b.set_current_guest_pc(0x80000004ULL, 1);
    const prism::IrTemp t_addr = b.emit_const(0xdead0000ULL);
    const prism::IrTemp t_loaded = b.emit_guest_load(prism::MemWidth::U64, t_addr);
    b.emit_write_gpr(12, t_loaded);

    // Instruction 2 (0x80000008): x10 = 0x2222
    b.set_current_guest_pc(0x80000008ULL, 2);
    const prism::IrTemp t_val2 = b.emit_const(0x2222ULL);
    b.emit_write_gpr(10, t_val2);

    // Instruction 3 (0x8000000c): x11 = 0x3333
    b.set_current_guest_pc(0x8000000cULL, 3);
    const prism::IrTemp t_val3 = b.emit_const(0x3333ULL);
    b.emit_write_gpr(11, t_val3);

    b.emit_exit_direct(0, 0x80000010ULL, 4);

    prism::IrBlock block = b.take_block();
    prism::optimize_ir(block);
    std::string err;
    ASSERT_TRUE(prism::verify_ir(block, &err)) << err;

    prism::CpuState cpu{};
    prism::IrRuntimeHooks hooks{};
    hooks.guest_load = [](prism::CpuState& state, prism::Addr vaddr, prism::MemWidth,
                          prism::Addr pc, uint16_t insns, uint64_t&) -> bool {
        state.trap_pending = true;
        state.pending_trap =
            prism::TrapCause::exception(prism::ExceptionCode::LoadPageFault, vaddr);
        state.pc = pc;
        state.instret += insns;
        return false;
    };

    prism::run_ir_block(block, cpu, hooks);

    EXPECT_EQ(cpu.gpr[10], 0x1111ULL);
    EXPECT_EQ(cpu.gpr[11], 0ULL);
    EXPECT_EQ(cpu.gpr[12], 0ULL);
    EXPECT_TRUE(cpu.trap_pending);
    EXPECT_FALSE(cpu.pending_trap.is_interrupt);
    EXPECT_EQ(cpu.pending_trap.code, static_cast<uint64_t>(prism::ExceptionCode::LoadPageFault));
    EXPECT_EQ(cpu.pending_trap.tval, 0xdead0000ULL);
    EXPECT_EQ(cpu.pc, 0x80000004ULL);
    EXPECT_EQ(cpu.instret, 1ULL);
}

TEST(IrTest, OptimizerCallHelperFlushesAndInvalidatesCache) {
    prism::IrBuilder b(0x80000000ULL);
    b.set_current_guest_pc(0x80000000ULL, 0);
    const prism::IrTemp t_init = b.emit_const(0xABCDULL);
    b.emit_write_gpr(12, t_init);

    b.set_current_guest_pc(0x80000004ULL, 1);
    const prism::IrTemp a0 = b.emit_const(10);
    const prism::IrTemp a1 = b.emit_const(20);
    const prism::IrTemp a2 = b.emit_const(30);
    const prism::IrTemp a3 = b.emit_const(40);
    const prism::IrTemp ret = b.emit_call_helper(reinterpret_cast<void*>(&test_sum4_and_mutate_x12),
                                                 {a0, a1, a2, a3}, true);
    b.emit_write_gpr(14, ret);

    // Must re-read x12 from CpuState instead of reusing cached 0xABCD!
    const prism::IrTemp t_after = b.emit_read_gpr(12);
    b.emit_write_gpr(13, t_after);
    b.emit_exit_direct(0, 0x80000008ULL, 2);

    prism::IrBlock block = b.take_block();
    prism::optimize_ir(block);
    ASSERT_TRUE(prism::verify_ir(block));

    prism::CpuState cpu{};
    prism::IrRuntimeHooks hooks{};
    hooks.invoke_helper = [](void* fn, prism::CpuState& state, const uint64_t args[4]) -> uint64_t {
        using Fn = uint64_t (*)(prism::CpuState*, uint64_t, uint64_t, uint64_t, uint64_t);
        return reinterpret_cast<Fn>(fn)(&state, args[0], args[1], args[2], args[3]);
    };

    prism::run_ir_block(block, cpu, hooks);
    EXPECT_EQ(cpu.gpr[12], 0xDEADULL);
    EXPECT_EQ(cpu.gpr[13], 0xDEADULL);
    EXPECT_EQ(cpu.gpr[14], 100ULL);

    // Also check faulting CallHelper aborts before post-call writes.
    prism::IrBuilder b2(0x80000000ULL);
    b2.set_current_guest_pc(0x80000000ULL, 0);
    b2.emit_write_gpr(5, b2.emit_const(0x55ULL));
    b2.set_current_guest_pc(0x80000010ULL, 2);
    const prism::IrTemp fault_arg = b2.emit_const(0x12345678ULL);
    b2.emit_call_helper(reinterpret_cast<void*>(&test_faulting_helper), {fault_arg}, false);
    b2.emit_write_gpr(6, b2.emit_const(0x66ULL));
    b2.emit_exit_direct(0, 0x80000014ULL, 3);

    prism::IrBlock block2 = b2.take_block();
    prism::optimize_ir(block2);
    ASSERT_TRUE(prism::verify_ir(block2));

    prism::CpuState cpu2{};
    prism::run_ir_block(block2, cpu2, hooks);
    EXPECT_TRUE(cpu2.trap_pending);
    EXPECT_EQ(cpu2.gpr[5], 0x55ULL);
    EXPECT_EQ(cpu2.gpr[6], 0ULL);
    EXPECT_EQ(cpu2.pending_trap.tval, 0x12345678ULL);
    EXPECT_EQ(cpu2.pc, 0x80000010ULL);
    EXPECT_EQ(cpu2.instret, 2ULL);
}

TEST(IrTest, OptimizerRemapsBranchCondTargetsAndKeepsSideEffectingLoads) {
    prism::IrBuilder b(0x80000000ULL);
    b.set_current_guest_pc(0x80000000ULL, 0);
    // Dead instructions prior to BranchCond so DCE shifts indices.
    (void)b.emit_const(111);
    (void)b.emit_const(222);

    const prism::IrTemp lhs = b.emit_read_gpr(5);
    const prism::IrTemp rhs = b.emit_read_gpr(6);
    // Unused GuestLoad must not be eliminated by DCE (can trap / trigger MMIO).
    const prism::IrTemp mmio_addr = b.emit_const(0x10000000ULL);
    (void)b.emit_guest_load(prism::MemWidth::U8, mmio_addr);

    const size_t br = b.emit_branch_cond(prism::CondCode::LtU, lhs, rhs, 0);
    b.emit_exit_direct(0, 0x80000004ULL, 1);
    const size_t taken = b.next_inst_index();
    b.emit_exit_direct(1, 0x80000040ULL, 1);
    b.patch_branch_target(br, taken);

    prism::IrBlock block = b.take_block();
    prism::optimize_ir(block);
    ASSERT_TRUE(prism::verify_ir(block));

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
    prism::run_ir_block(block, cpu_taken, hooks);
    EXPECT_EQ(load_calls, 1);
    EXPECT_EQ(cpu_taken.pc, 0x80000040ULL);
    EXPECT_EQ(cpu_taken.instret, 1ULL);

    // Not-taken branch: 10 < 5 is false
    prism::CpuState cpu_fall{};
    cpu_fall.gpr[5] = 10;
    cpu_fall.gpr[6] = 5;
    prism::run_ir_block(block, cpu_fall, hooks);
    EXPECT_EQ(load_calls, 2);
    EXPECT_EQ(cpu_fall.pc, 0x80000004ULL);
    EXPECT_EQ(cpu_fall.instret, 1ULL);
}

TEST(IrTest, InterpreterAluWOpsAndRv64mSemantics) {
    auto eval_bin = [](prism::IrOp op, uint64_t a, uint64_t b_val) -> uint64_t {
        prism::IrBuilder builder(0x80000000ULL);
        const prism::IrTemp ta = builder.emit_read_gpr(10);
        const prism::IrTemp tb = builder.emit_read_gpr(11);
        const prism::IrTemp res = builder.emit_alu(op, ta, tb);
        builder.emit_write_gpr(12, res);
        builder.emit_exit_direct(0, 0x80000004ULL, 1);

        prism::CpuState cpu{};
        cpu.gpr[10] = a;
        cpu.gpr[11] = b_val;
        prism::IrRuntimeHooks hooks{};
        prism::run_ir_block(builder.block(), cpu, hooks);
        return cpu.gpr[12];
    };

    constexpr uint64_t kI64Min = static_cast<uint64_t>(std::numeric_limits<int64_t>::min());
    constexpr uint64_t kAllOnes = ~uint64_t{0};

    // RV64M signed/unsigned 64-bit div/rem edge cases.
    EXPECT_EQ(eval_bin(prism::IrOp::Div, kI64Min, kAllOnes), kI64Min);
    EXPECT_EQ(eval_bin(prism::IrOp::Rem, kI64Min, kAllOnes), 0ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::Div, 42ULL, 0ULL), kAllOnes);
    EXPECT_EQ(eval_bin(prism::IrOp::Rem, 42ULL, 0ULL), 42ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::DivU, 42ULL, 0ULL), kAllOnes);
    EXPECT_EQ(eval_bin(prism::IrOp::RemU, 42ULL, 0ULL), 42ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::Div, static_cast<uint64_t>(-100), 7ULL),
              static_cast<uint64_t>(-14));
    EXPECT_EQ(eval_bin(prism::IrOp::Rem, static_cast<uint64_t>(-100), 7ULL),
              static_cast<uint64_t>(-2));

    // RV64M 32-bit W-op div/rem edge cases (with sign extension).
    EXPECT_EQ(eval_bin(prism::IrOp::DivW, 0x0000000080000000ULL, 0x00000000FFFFFFFFULL),
              0xFFFFFFFF80000000ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::RemW, 0x0000000080000000ULL, 0x00000000FFFFFFFFULL), 0ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::DivW, 0x12345678ULL, 0ULL), kAllOnes);
    EXPECT_EQ(eval_bin(prism::IrOp::RemW, 0x0000000080000005ULL, 0ULL), 0xFFFFFFFF80000005ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::DivUW, 0x0000000080000000ULL, 1ULL), 0xFFFFFFFF80000000ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::DivUW, 123ULL, 0ULL), kAllOnes);
    EXPECT_EQ(eval_bin(prism::IrOp::RemUW, 0x0000000080000005ULL, 0x00000000FFFFFFFFULL),
              0xFFFFFFFF80000005ULL);

    // High 64-bit multiplication products.
    EXPECT_EQ(eval_bin(prism::IrOp::MulH, kAllOnes, 2ULL), kAllOnes);
    EXPECT_EQ(eval_bin(prism::IrOp::MulH, kI64Min, kI64Min), 0x4000000000000000ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::MulHU, kAllOnes, kAllOnes), ~uint64_t{1});
    EXPECT_EQ(eval_bin(prism::IrOp::MulHSU, kAllOnes, kAllOnes), kAllOnes);
    EXPECT_EQ(eval_bin(prism::IrOp::MulHSU, kI64Min, kI64Min), 0xC000000000000000ULL);

    // 32-bit W-op shifts (5-bit mask) and sign-extension.
    EXPECT_EQ(eval_bin(prism::IrOp::ShlW, 0x0000000040000001ULL, 1ULL), 0xFFFFFFFF80000002ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::ShlW, 0x0000000080000001ULL, 32ULL), 0xFFFFFFFF80000001ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::ShrUW, 0xFFFFFFFF80000000ULL, 1ULL), 0x0000000040000000ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::ShrUW, 0x0000000080000000ULL, 32ULL), 0xFFFFFFFF80000000ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::ShrSW, 0x0000000080000000ULL, 1ULL), 0xFFFFFFFFC0000000ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::ShrSW, 0x0000000080000000ULL, 32ULL), 0xFFFFFFFF80000000ULL);

    // 64-bit shifts (6-bit mask).
    EXPECT_EQ(eval_bin(prism::IrOp::ShrS, 0x8000000000000000ULL, 4ULL), 0xF800000000000000ULL);
    EXPECT_EQ(eval_bin(prism::IrOp::Shl, 0x1234ULL, 64ULL), 0x1234ULL);

    // SetCond signed/unsigned comparisons + Sext32/Zext32 + ExitIndirect + HeapTemp (>512 temps).
    {
        prism::IrBuilder b(0x80000000ULL);
        const prism::IrTemp neg1 = b.emit_const(~uint64_t{0});
        const prism::IrTemp pos1 = b.emit_const(1ULL);
        b.emit_write_gpr(1, b.emit_set_cond(prism::CondCode::Lt, neg1, pos1));   // -1 < 1 => 1
        b.emit_write_gpr(2, b.emit_set_cond(prism::CondCode::LtU, neg1, pos1));  // MAX < 1 => 0
        b.emit_write_gpr(3, b.emit_set_cond(prism::CondCode::Ge, neg1, pos1));   // -1 >= 1 => 0
        b.emit_write_gpr(4, b.emit_set_cond(prism::CondCode::GeU, neg1, pos1));  // MAX >= 1 => 1

        const prism::IrTemp raw32 = b.emit_const(0xFFFFFFFF80000001ULL);
        b.emit_write_gpr(5, b.emit_alu(prism::IrOp::Zext32, raw32));
        const prism::IrTemp raw64 = b.emit_const(0x0000000080000001ULL);
        b.emit_write_gpr(6, b.emit_alu(prism::IrOp::Sext32, raw64));

        // Exercise >512 temps to cover heap temporary allocation fallback in IrInterpreter.
        prism::IrTemp target = b.emit_const(0x80001000ULL);
        for (int i = 0; i < 600; ++i) {
            target = b.emit_mov(target);
        }
        b.emit_exit_indirect(target, 7);

        ASSERT_TRUE(prism::verify_ir(b.block()));
        prism::CpuState cpu{};
        prism::IrRuntimeHooks hooks{};
        prism::run_ir_block(b.block(), cpu, hooks);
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
        const prism::IrTemp addr = b.emit_const(0x80002000ULL);
        const prism::IrTemp val = b.emit_const(0xAABBCCDD80818283ULL);
        b.emit_guest_store(prism::MemWidth::U64, addr, val);
        b.emit_write_gpr(10, b.emit_guest_load(prism::MemWidth::I8, addr));
        b.emit_write_gpr(11, b.emit_guest_load(prism::MemWidth::U8, addr));
        b.emit_write_gpr(12, b.emit_guest_load(prism::MemWidth::I16, addr));
        b.emit_write_gpr(13, b.emit_guest_load(prism::MemWidth::U16, addr));
        b.emit_write_gpr(14, b.emit_guest_load(prism::MemWidth::I32, addr));
        b.emit_write_gpr(15, b.emit_guest_load(prism::MemWidth::U32, addr));
        b.emit_write_gpr(16, b.emit_guest_load(prism::MemWidth::U64, addr));
        b.emit_exit_direct(0, 0x80000020ULL, 8);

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
        prism::run_ir_block(b.block(), cpu, hooks);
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
    b.set_current_guest_pc(0x80000000ULL, 0);
    const prism::IrTemp t0 = b.emit_const(0x10ULL);
    const prism::IrTemp t1 = b.emit_read_gpr(5);
    const prism::IrTemp t2 = b.emit_alu(prism::IrOp::Add, t0, t1);
    b.emit_write_gpr(6, t2);
    b.set_current_guest_pc(0x80000004ULL, 1);
    const prism::IrTemp t3 = b.emit_guest_load(prism::MemWidth::I32, t2);
    b.emit_guest_store(prism::MemWidth::U16, t2, t3);
    const size_t br = b.emit_branch_cond(prism::CondCode::Ne, t3, t0, 0);
    b.emit_exit_direct(0, 0x80000008ULL, 2);
    const size_t taken = b.next_inst_index();
    b.emit_exit_direct(1, 0x80000020ULL, 2);
    b.patch_branch_target(br, taken);

    const std::string printed = prism::print_ir(b.block());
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
    EXPECT_EQ(prism::print_ir(b.block()), printed);
}

TEST(IrTest, OptimizerHandlesNonSsaTempRedefinitionsSafely) {
    // Case 1: `t0 = read_gpr x5; t0 = const 99; t1 = read_gpr x5; write_gpr x6, t1`
    {
        prism::IrBlock block{};
        block.start_pc = 0x80000000ULL;
        block.guest_insn_count = 2;
        block.temp_count = 2;

        prism::IrInst rd1{};
        rd1.op = prism::IrOp::ReadGpr;
        rd1.dst = 0;
        rd1.subop = 5;
        block.insts.push_back(rd1);

        prism::IrInst redef{};
        redef.op = prism::IrOp::ConstI64;
        redef.dst = 0;
        redef.imm = 99;
        block.insts.push_back(redef);

        prism::IrInst rd2{};
        rd2.op = prism::IrOp::ReadGpr;
        rd2.dst = 1;
        rd2.subop = 5;
        block.insts.push_back(rd2);

        prism::IrInst wr{};
        wr.op = prism::IrOp::WriteGpr;
        wr.src1 = 1;
        wr.subop = 6;
        block.insts.push_back(wr);

        prism::IrInst exit{};
        exit.op = prism::IrOp::ExitDirect;
        exit.subop = 0;
        exit.imm = 0x80000008ULL;
        exit.insns_so_far = 2;
        block.insts.push_back(exit);

        ASSERT_TRUE(prism::verify_ir(block));

        prism::CpuState cpu_before{};
        cpu_before.gpr[5] = 777;
        prism::IrRuntimeHooks hooks{};
        prism::run_ir_block(block, cpu_before, hooks);

        prism::optimize_ir(block);
        std::string err;
        ASSERT_TRUE(prism::verify_ir(block, &err)) << err;

        prism::CpuState cpu_after{};
        cpu_after.gpr[5] = 777;
        prism::run_ir_block(block, cpu_after, hooks);

        EXPECT_EQ(cpu_before.gpr[6], 777ULL);
        EXPECT_EQ(cpu_after.gpr[6], cpu_before.gpr[6]);
        EXPECT_EQ(cpu_after.gpr[5], cpu_before.gpr[5]);
    }

    // Case 2: `t0 = const 10; write_gpr x5, t0; t0 = const 20`
    {
        prism::IrBlock block{};
        block.start_pc = 0x80000000ULL;
        block.guest_insn_count = 2;
        block.temp_count = 1;

        prism::IrInst c10{};
        c10.op = prism::IrOp::ConstI64;
        c10.dst = 0;
        c10.imm = 10;
        block.insts.push_back(c10);

        prism::IrInst wr{};
        wr.op = prism::IrOp::WriteGpr;
        wr.src1 = 0;
        wr.subop = 5;
        block.insts.push_back(wr);

        prism::IrInst c20{};
        c20.op = prism::IrOp::ConstI64;
        c20.dst = 0;
        c20.imm = 20;
        block.insts.push_back(c20);

        prism::IrInst exit{};
        exit.op = prism::IrOp::ExitDirect;
        exit.subop = 0;
        exit.imm = 0x80000008ULL;
        exit.insns_so_far = 2;
        block.insts.push_back(exit);

        ASSERT_TRUE(prism::verify_ir(block));

        prism::CpuState cpu_before{};
        prism::IrRuntimeHooks hooks{};
        prism::run_ir_block(block, cpu_before, hooks);

        prism::optimize_ir(block);
        std::string err;
        ASSERT_TRUE(prism::verify_ir(block, &err)) << err;

        prism::CpuState cpu_after{};
        prism::run_ir_block(block, cpu_after, hooks);

        EXPECT_EQ(cpu_before.gpr[5], 10ULL);
        EXPECT_EQ(cpu_after.gpr[5], cpu_before.gpr[5]);
    }

    // Case 3: `t0 = const 10; write_gpr x5, t0; t0 = read_gpr x5; write_gpr x6, t0`
    {
        prism::IrBlock block{};
        block.start_pc = 0x80000000ULL;
        block.guest_insn_count = 2;
        block.temp_count = 1;

        prism::IrInst c10{};
        c10.op = prism::IrOp::ConstI64;
        c10.dst = 0;
        c10.imm = 10;
        block.insts.push_back(c10);

        prism::IrInst wr5{};
        wr5.op = prism::IrOp::WriteGpr;
        wr5.src1 = 0;
        wr5.subop = 5;
        block.insts.push_back(wr5);

        prism::IrInst rd5{};
        rd5.op = prism::IrOp::ReadGpr;
        rd5.dst = 0;
        rd5.subop = 5;
        block.insts.push_back(rd5);

        prism::IrInst wr6{};
        wr6.op = prism::IrOp::WriteGpr;
        wr6.src1 = 0;
        wr6.subop = 6;
        block.insts.push_back(wr6);

        prism::IrInst exit{};
        exit.op = prism::IrOp::ExitDirect;
        exit.subop = 0;
        exit.imm = 0x80000008ULL;
        exit.insns_so_far = 2;
        block.insts.push_back(exit);

        ASSERT_TRUE(prism::verify_ir(block));

        prism::CpuState cpu_before{};
        prism::IrRuntimeHooks hooks{};
        prism::run_ir_block(block, cpu_before, hooks);

        prism::optimize_ir(block);
        ASSERT_TRUE(prism::verify_ir(block));

        prism::CpuState cpu_after{};
        prism::run_ir_block(block, cpu_after, hooks);

        EXPECT_EQ(cpu_before.gpr[5], 10ULL);
        EXPECT_EQ(cpu_before.gpr[6], 10ULL);
        EXPECT_EQ(cpu_after.gpr[5], cpu_before.gpr[5]);
        EXPECT_EQ(cpu_after.gpr[6], cpu_before.gpr[6]);
    }
}

}  // namespace