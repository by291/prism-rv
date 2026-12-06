// =============================================================================
// tests/unit/test_reg_alloc.cpp — Unit Tests for Linear-Scan Register Allocator
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_builder.hpp"
#include "ir/ir_op.hpp"
#include "ir/ir_verifier.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/target_reg_info.hpp"

namespace {

extern "C" uint64_t DummyHelper(void*, uint64_t, uint64_t, uint64_t, uint64_t) {
    return 0;
}

bool ContainsReg(const std::vector<prism::PhysReg>& pool, prism::PhysReg reg) {
    return std::find(pool.begin(), pool.end(), reg) != pool.end();
}

// General allocation-invariant checker: recomputes exact [first_touch, last_touch]
// intervals and call-crossing flags independently from `block`, then asserts:
//   1. `locations.size() == block.temp_count` and `spill_bytes_needed % 16 == 0`.
//   2. Every referenced temp has a legal pool register or valid aligned spill slot;
//      unreferenced temps consume neither registers nor spill slots.
//   3. Any temp crossing `CallHelper`/`GuestLoad`/`GuestStore` (`start < c < end`)
//      is NEVER placed in a `caller_saved` register.
//   4. At every instruction index `idx`, all simultaneously live temps have
//      pairwise distinct physical registers (if unspilled) and pairwise distinct
//      spill offsets (if spilled).
//   5. `used_callee_saved_mask` matches the exact set of assigned `callee_saved`
//      registers (`< 32`).
void VerifyAllocationInvariants(const prism::IrBlock& block, const prism::TargetRegInfo& target,
                                const prism::RegAllocResult& res) {
    ASSERT_EQ(res.locations.size(), block.temp_count);
    EXPECT_EQ(res.spill_bytes_needed % 16U, 0U);

    const uint32_t slot_bytes = target.spill_slot_bytes == 0 ? 8U : target.spill_slot_bytes;
    const size_t n = block.insts.size();

    struct ExpectedInterval {
        bool referenced = false;
        size_t start = std::numeric_limits<size_t>::max();
        size_t end = 0;
        bool crosses_call = false;
    };
    std::vector<ExpectedInterval> intervals(block.temp_count);
    std::vector<size_t> call_sites;

    auto touch = [&](prism::IrTemp t, size_t idx) {
        if (t == prism::kInvalidTemp || t >= block.temp_count) {
            return;
        }
        ExpectedInterval& iv = intervals[t];
        iv.referenced = true;
        iv.start = std::min(iv.start, idx);
        iv.end = std::max(iv.end, idx);
    };

    for (size_t i = 0; i < n; ++i) {
        const prism::IrInst& inst = block.insts[i];
        if (prism::IrOpCanTrap(inst.op)) {
            call_sites.push_back(i);
        }

        // Record source uses per opcode.
        switch (inst.op) {
            case prism::IrOp::CONST_I64:
            case prism::IrOp::READ_GPR:
            case prism::IrOp::READ_FPR:
            case prism::IrOp::EXIT_DIRECT:
                break;
            case prism::IrOp::MOV:
            case prism::IrOp::SEXT32:
            case prism::IrOp::ZEXT32:
            case prism::IrOp::WRITE_GPR:
            case prism::IrOp::WRITE_FPR:
            case prism::IrOp::GUEST_LOAD:
            case prism::IrOp::EXIT_INDIRECT:
                touch(inst.src1, i);
                break;
            case prism::IrOp::CALL_HELPER: {
                const uint8_t argc = std::min<uint8_t>(inst.helper_argc, 4);
                for (uint8_t a = 0; a < argc; ++a) {
                    touch(inst.helper_args[a], i);
                }
                break;
            }
            default:
                touch(inst.src1, i);
                touch(inst.src2, i);
                break;
        }

        // Record destination definition.
        if (inst.dst != prism::kInvalidTemp) {
            touch(inst.dst, i);
        }
    }

    uint32_t expected_callee_mask = 0;
    for (prism::IrTemp t = 0; t < block.temp_count; ++t) {
        ExpectedInterval& iv = intervals[t];
        const prism::TempLocation& loc = res.locations[t];
        if (!iv.referenced) {
            EXPECT_FALSE(loc.is_spilled) << "unreferenced temp t" << t << " should not spill";
            EXPECT_EQ(loc.reg, prism::kNoPhysReg)
                << "unreferenced temp t" << t << " should not hold a physical register";
            continue;
        }

        for (size_t c : call_sites) {
            if (iv.start < c && c < iv.end) {
                iv.crosses_call = true;
                break;
            }
        }

        if (loc.is_spilled) {
            EXPECT_GE(loc.spill_offset, 0) << "temp t" << t;
            EXPECT_EQ(static_cast<uint32_t>(loc.spill_offset) % slot_bytes, 0U) << "temp t" << t;
            EXPECT_LE(static_cast<uint32_t>(loc.spill_offset) + slot_bytes, res.spill_bytes_needed)
                << "temp t" << t;
        } else {
            const bool in_caller = ContainsReg(target.caller_saved, loc.reg);
            const bool in_callee = ContainsReg(target.callee_saved, loc.reg);
            EXPECT_TRUE(in_caller || in_callee)
                << "temp t" << t << " assigned unknown PhysReg " << static_cast<int>(loc.reg);
            if (iv.crosses_call) {
                EXPECT_TRUE(in_callee) << "call-crossing temp t" << t
                                       << " got non-callee-saved reg " << static_cast<int>(loc.reg);
                EXPECT_FALSE(in_caller) << "call-crossing temp t" << t << " got caller-saved reg "
                                        << static_cast<int>(loc.reg);
            }
            if (in_callee && loc.reg < 32) {
                expected_callee_mask |= (uint32_t{1} << loc.reg);
            }
        }
    }

    EXPECT_EQ(res.used_callee_saved_mask, expected_callee_mask);

    // Check zero register/spill conflicts at every instruction index `idx`.
    for (size_t idx = 0; idx < n; ++idx) {
        std::set<prism::PhysReg> active_regs;
        std::set<int32_t> active_spills;
        for (prism::IrTemp t = 0; t < block.temp_count; ++t) {
            const ExpectedInterval& iv = intervals[t];
            if (!iv.referenced || idx < iv.start || idx > iv.end) {
                continue;
            }
            const prism::TempLocation& loc = res.locations[t];
            if (loc.is_spilled) {
                EXPECT_TRUE(active_spills.insert(loc.spill_offset).second)
                    << "spill slot conflict at inst " << idx << " (temp t" << t
                    << ", offset=" << loc.spill_offset << ")";
            } else {
                EXPECT_TRUE(active_regs.insert(loc.reg).second)
                    << "physical register conflict at inst " << idx << " (temp t" << t
                    << ", reg=" << static_cast<int>(loc.reg) << ")";
            }
        }
    }
}

TEST(RegAllocTest, EmptyBlockAndUnusedTemps) {
    const prism::TargetRegInfo target{
        .caller_saved = {0, 1},
        .callee_saved = {21},
        .spill_slot_bytes = 8,
    };

    // Completely empty block.
    {
        const prism::IrBlock empty{};
        const prism::RegAllocResult res = prism::AllocateRegisters(empty, target);
        EXPECT_TRUE(res.locations.empty());
        EXPECT_EQ(res.spill_bytes_needed, 0U);
        EXPECT_EQ(res.used_callee_saved_mask, 0U);
    }

    // Empty instruction stream with pre-allocated unused temp IDs.
    {
        prism::IrBlock unused{};
        unused.temp_count = 4;
        const prism::RegAllocResult res = prism::AllocateRegisters(unused, target);
        VerifyAllocationInvariants(unused, target, res);
        EXPECT_EQ(res.spill_bytes_needed, 0U);
        EXPECT_EQ(res.used_callee_saved_mask, 0U);
    }

    // Block containing an unreferenced temp hole plus dead defined temps
    // (ConstI64 and GuestLoad with unused dst).
    {
        prism::IrBuilder b(0x80000000ULL);
        const prism::IrTemp t_dead_const = b.EmitConst(42);
        const prism::IrTemp t_unreferenced = b.AllocTemp();
        (void)t_dead_const;
        (void)t_unreferenced;
        const prism::IrTemp t_addr = b.EmitConst(0x1000);
        const prism::IrTemp t_dead_load = b.EmitGuestLoad(prism::MemWidth::U64, t_addr);
        (void)t_dead_load;
        b.EmitExitDirect(0, 0x80000004ULL, 1);

        std::string err;
        ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;
        const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), target);
        VerifyAllocationInvariants(b.Block(), target, res);
        EXPECT_EQ(res.spill_bytes_needed, 0U);
        EXPECT_NE(res.locations[t_dead_const].reg, prism::kNoPhysReg);
        EXPECT_NE(res.locations[t_dead_load].reg, prism::kNoPhysReg);
        EXPECT_EQ(res.locations[t_unreferenced].reg, prism::kNoPhysReg);
    }
}

TEST(RegAllocTest, NonOverlappingIntervalsReusePhysicalRegister) {
    // Single caller-saved register `{5}`, no callee-saved registers: three
    // sequential non-overlapping temps must all reuse PhysReg 5 without spilling.
    const prism::TargetRegInfo single_reg_target{
        .caller_saved = {5},
        .callee_saved = {},
        .spill_slot_bytes = 8,
    };

    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t0 = b.EmitConst(11);
    b.EmitWriteGpr(1, t0);
    const prism::IrTemp t1 = b.EmitConst(22);
    b.EmitWriteGpr(2, t1);
    const prism::IrTemp t2 = b.EmitConst(33);
    b.EmitWriteGpr(3, t2);
    b.EmitExitDirect(0, 0x80000010ULL, 3);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), single_reg_target);
    VerifyAllocationInvariants(b.Block(), single_reg_target, res);

    EXPECT_EQ(res.spill_bytes_needed, 0U);
    EXPECT_EQ(res.used_callee_saved_mask, 0U);
    for (prism::IrTemp t : {t0, t1, t2}) {
        EXPECT_FALSE(res.locations[t].is_spilled);
        EXPECT_EQ(res.locations[t].reg, 5);
    }
}

TEST(RegAllocTest, CallSpanningIntervalsRequireCalleeSavedAcrossAllCallSites) {
    const prism::TargetRegInfo target{
        .caller_saved = {0, 1, 2, 3},
        .callee_saved = {21, 22, 23},
        .spill_slot_bytes = 8,
    };

    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_span_helper = b.EmitConst(1);
    const prism::IrTemp t_span_load = b.EmitConst(2);
    const prism::IrTemp t_span_store = b.EmitConst(3);
    const prism::IrTemp t_short = b.EmitConst(4);
    b.EmitWriteGpr(5, t_short);  // Dies before any call site -> prefers caller-saved.

    // Call site #1: CallHelper.
    const prism::IrTemp t_arg = b.EmitConst(99);
    (void)b.EmitCallHelper(reinterpret_cast<void*>(&DummyHelper), {t_arg}, false);
    b.EmitWriteGpr(6, t_span_helper);  // Ends t_span_helper after CallHelper.

    // Call site #2: GuestLoad (SoftTLB slow path is a C++ call).
    const prism::IrTemp t_vaddr = b.EmitConst(0x2000);
    const prism::IrTemp t_loaded = b.EmitGuestLoad(prism::MemWidth::U64, t_vaddr);
    b.EmitWriteGpr(7, t_loaded);
    b.EmitWriteGpr(8, t_span_load);  // Ends t_span_load after GuestLoad.

    // Call site #3: GuestStore (SoftTLB slow path is a C++ call).
    const prism::IrTemp t_st_addr = b.EmitConst(0x3000);
    const prism::IrTemp t_st_val = b.EmitConst(0xDEAD);
    b.EmitGuestStore(prism::MemWidth::U64, t_st_addr, t_st_val);
    b.EmitWriteGpr(9, t_span_store);  // Ends t_span_store after GuestStore.
    b.EmitExitDirect(0, 0x80000020ULL, 4);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), target);
    VerifyAllocationInvariants(b.Block(), target, res);

    EXPECT_EQ(res.spill_bytes_needed, 0U);
    EXPECT_TRUE(ContainsReg(target.caller_saved, res.locations[t_short].reg));
    for (prism::IrTemp t : {t_span_helper, t_span_load, t_span_store}) {
        EXPECT_FALSE(res.locations[t].is_spilled);
        EXPECT_TRUE(ContainsReg(target.callee_saved, res.locations[t].reg));
    }
}

TEST(RegAllocTest, TempsStartingOrEndingAtCallSiteCanUseCallerSaved) {
    // Empty callee_saved pool ensures that if any boundary temp were falsely
    // treated as crossing the call site, allocation would be forced to spill.
    const prism::TargetRegInfo caller_only_target{
        .caller_saved = {0, 1},
        .callee_saved = {},
        .spill_slot_bytes = 8,
    };

    {
        prism::IrBuilder b(0x80000000ULL);
        // `t_arg` dies AT CallHelper (`last_use == call_idx`).
        const prism::IrTemp t_arg = b.EmitConst(0x1111);
        // `t_ret` is produced AT CallHelper (`first_def == call_idx`).
        const prism::IrTemp t_ret =
            b.EmitCallHelper(reinterpret_cast<void*>(&DummyHelper), {t_arg}, true);
        // `t_ret` dies AT GuestLoad (`last_use == load_idx`), `t_loaded` starts AT GuestLoad.
        const prism::IrTemp t_loaded = b.EmitGuestLoad(prism::MemWidth::U32, t_ret);
        // `t_loaded` dies AT GuestStore (`last_use == store_idx`).
        const prism::IrTemp t_st_addr = b.EmitConst(0x2000);
        b.EmitGuestStore(prism::MemWidth::U32, t_st_addr, t_loaded);
        b.EmitExitDirect(0, 0x80000008ULL, 2);

        std::string err;
        ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

        const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), caller_only_target);
        VerifyAllocationInvariants(b.Block(), caller_only_target, res);
        EXPECT_EQ(res.spill_bytes_needed, 0U);
        EXPECT_EQ(res.used_callee_saved_mask, 0U);
    }

    // Contrast: if `t_arg` is used AFTER CallHelper as well, it strictly spans
    // `CallHelper` and MUST spill when `callee_saved` is empty.
    {
        prism::IrBuilder b(0x80000000ULL);
        const prism::IrTemp t_arg = b.EmitConst(0x1111);
        (void)b.EmitCallHelper(reinterpret_cast<void*>(&DummyHelper), {t_arg}, false);
        b.EmitWriteGpr(10, t_arg);
        b.EmitExitDirect(0, 0x80000008ULL, 1);

        const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), caller_only_target);
        VerifyAllocationInvariants(b.Block(), caller_only_target, res);
        EXPECT_TRUE(res.locations[t_arg].is_spilled);
        EXPECT_EQ(res.locations[t_arg].spill_offset, 0);
        EXPECT_EQ(res.spill_bytes_needed, 16U);
    }
}

TEST(RegAllocTest, ExhaustedCalleeSavedPoolSpillsNeverAssignsCallerSaved) {
    const prism::TargetRegInfo target{
        .caller_saved = {0, 1, 2, 3},
        .callee_saved = {21, 22},
        .spill_slot_bytes = 8,
    };

    prism::IrBuilder b(0x80000000ULL);
    std::vector<prism::IrTemp> live_across;
    for (int i = 0; i < 5; ++i) {
        live_across.push_back(b.EmitConst(static_cast<uint64_t>(i + 1)));
    }
    (void)b.EmitCallHelper(reinterpret_cast<void*>(&DummyHelper), {}, false);
    for (int i = 0; i < 5; ++i) {
        b.EmitWriteGpr(static_cast<prism::RegIdx>(i + 1), live_across[i]);
    }
    b.EmitExitDirect(0, 0x80000010ULL, 2);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), target);
    VerifyAllocationInvariants(b.Block(), target, res);

    int in_callee_saved = 0;
    int spilled = 0;
    for (prism::IrTemp t : live_across) {
        if (res.locations[t].is_spilled) {
            ++spilled;
        } else {
            EXPECT_TRUE(ContainsReg(target.callee_saved, res.locations[t].reg));
            EXPECT_FALSE(ContainsReg(target.caller_saved, res.locations[t].reg));
            ++in_callee_saved;
        }
    }
    EXPECT_EQ(in_callee_saved, 2);
    EXPECT_EQ(spilled, 3);
    EXPECT_EQ(res.used_callee_saved_mask, (uint32_t{1} << 21) | (uint32_t{1} << 22));
    EXPECT_EQ(res.spill_bytes_needed, 32U);
}

TEST(RegAllocTest, HighRegisterPressureTwentyLiveTempsOnFourRegisters) {
    const prism::TargetRegInfo four_reg_target{
        .caller_saved = {0, 1},
        .callee_saved = {21, 22},
        .spill_slot_bytes = 8,
    };

    prism::IrBuilder b(0x80000000ULL);
    std::vector<prism::IrTemp> temps;
    temps.reserve(20);
    for (int i = 0; i < 20; ++i) {
        temps.push_back(b.EmitConst(static_cast<uint64_t>(100 + i)));
    }
    // Keep all 20 temps simultaneously live through index 19 by reading them
    // sequentially afterwards.
    for (int i = 0; i < 20; ++i) {
        b.EmitWriteGpr(static_cast<prism::RegIdx>(1 + (i % 30)), temps[i]);
    }
    b.EmitExitDirect(0, 0x80000050ULL, 20);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), four_reg_target);
    VerifyAllocationInvariants(b.Block(), four_reg_target, res);

    int unspilled_count = 0;
    std::set<int32_t> spill_offsets;
    for (prism::IrTemp t : temps) {
        if (res.locations[t].is_spilled) {
            spill_offsets.insert(res.locations[t].spill_offset);
        } else {
            ++unspilled_count;
        }
    }
    EXPECT_EQ(unspilled_count, 4);
    EXPECT_EQ(spill_offsets.size(), 16U);
    EXPECT_EQ(res.spill_bytes_needed, 128U);
    EXPECT_EQ(res.used_callee_saved_mask, (uint32_t{1} << 21) | (uint32_t{1} << 22));
}

TEST(RegAllocTest, RetroactiveEvictionDoesNotCollideWithExpiredSpillSlot) {
    // Exercises the subtle case where a temp `t_c` spills early and expires at
    // inst 3, while `t_a` [0, 7] is later evicted at inst 4 by `t_b` [4, 5].
    // Because `t_a`'s lifetime [0, 7] overlaps `t_c` [1, 3], `t_a` MUST NOT
    // receive `t_c`'s freed spill slot.
    const prism::TargetRegInfo target{
        .caller_saved = {0},
        .callee_saved = {},
        .spill_slot_bytes = 8,
    };

    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_a = b.EmitConst(1);                                  // [0, 7]
    const prism::IrTemp t_c = b.EmitConst(2);                                  // [1, 3]
    (void)b.EmitCallHelper(reinterpret_cast<void*>(&DummyHelper), {}, false);  // call @ 2
    b.EmitWriteGpr(1, t_c);                                                    // t_c ends @ 3
    const prism::IrTemp t_b = b.EmitConst(3);                                  // [4, 5]
    b.EmitWriteGpr(2, t_b);                                                    // t_b ends @ 5
    (void)b.EmitCallHelper(reinterpret_cast<void*>(&DummyHelper), {}, false);  // call @ 6
    b.EmitWriteGpr(3, t_a);                                                    // t_a ends @ 7
    b.EmitExitDirect(0, 0x80000010ULL, 2);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), target);
    VerifyAllocationInvariants(b.Block(), target, res);
    EXPECT_TRUE(res.locations[t_a].is_spilled);
    EXPECT_TRUE(res.locations[t_c].is_spilled);
    EXPECT_NE(res.locations[t_a].spill_offset, res.locations[t_c].spill_offset);
    EXPECT_FALSE(res.locations[t_b].is_spilled);
    EXPECT_EQ(res.locations[t_b].reg, 0);
    EXPECT_EQ(res.spill_bytes_needed, 16U);
}

TEST(RegAllocTest, Arm64TargetPoolExcludesReservedRegsAndHandlesRealisticBlock) {
    const prism::TargetRegInfo arm64 = prism::MakeArm64TargetRegInfo();
    EXPECT_EQ(arm64.spill_slot_bytes, 8U);
    EXPECT_EQ(arm64.caller_saved.size(), 16U);  // x0..x15
    EXPECT_EQ(arm64.callee_saved.size(), 6U);   // x22..x27

    // Fixed / reserved ARM64 registers must NEVER appear in either pool:
    // x16/x17 (scratch), x18 (Darwin platform reserved), x19 (CpuState*),
    // x20 (exec_budget), x21 (pinned tlb_ptr), x28, x29 (fp), x30 (lr), 31 (sp/xzr).
    for (prism::PhysReg reserved : {16, 17, 18, 19, 20, 21, 28, 29, 30, 31}) {
        EXPECT_FALSE(ContainsReg(arm64.caller_saved, reserved)) << "reg " << int(reserved);
        EXPECT_FALSE(ContainsReg(arm64.callee_saved, reserved)) << "reg " << int(reserved);
    }

    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_rs1 = b.EmitReadGpr(10);
    const prism::IrTemp t_rs2 = b.EmitReadGpr(11);
    const prism::IrTemp t_sum = b.EmitAlu(prism::IrOp::ADD, t_rs1, t_rs2);
    const prism::IrTemp t_loaded = b.EmitGuestLoad(prism::MemWidth::I32, t_sum);
    const prism::IrTemp t_helper = b.EmitCallHelper(reinterpret_cast<void*>(&DummyHelper),
                                                    {t_rs1, t_rs2, t_sum, t_loaded}, true);
    const size_t br = b.EmitBranchCond(prism::CondCode::EQ, t_helper, t_rs1, 0);
    b.EmitWriteGpr(12, t_helper);
    b.EmitExitDirect(0, 0x80000004ULL, 1);
    const size_t taken = b.NextInstIndex();
    b.EmitWriteGpr(13, t_sum);
    b.EmitExitDirect(1, 0x80000100ULL, 1);
    b.PatchBranchTarget(br, taken);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), arm64);
    VerifyAllocationInvariants(b.Block(), arm64, res);
    EXPECT_EQ(res.spill_bytes_needed, 0U);
}

TEST(RegAllocTest, NonSsaRedefinitionAndZeroPoolsAreSafe) {
    // Hand-crafted non-SSA block where `t0` is redefined after its last read, plus
    // an empty-pool target forcing every temp to spill cleanly.
    prism::IrBlock block{};
    block.start_pc = 0x80000000ULL;
    block.temp_count = 3;

    prism::IrInst i0{};
    i0.op = prism::IrOp::CONST_I64;
    i0.dst = 0;
    i0.imm = 10;

    prism::IrInst i1{};
    i1.op = prism::IrOp::WRITE_GPR;
    i1.subop = 1;
    i1.src1 = 0;

    prism::IrInst i2{};
    i2.op = prism::IrOp::CONST_I64;
    i2.dst = 1;
    i2.imm = 20;

    // Redefine t0 at index 3 while t1 [2, 4] is still live!
    prism::IrInst i3{};
    i3.op = prism::IrOp::CONST_I64;
    i3.dst = 0;
    i3.imm = 30;

    prism::IrInst i4{};
    i4.op = prism::IrOp::WRITE_GPR;
    i4.subop = 2;
    i4.src1 = 1;

    prism::IrInst i5{};
    i5.op = prism::IrOp::CONST_I64;
    i5.dst = 2;
    i5.imm = 40;

    prism::IrInst i6{};
    i6.op = prism::IrOp::EXIT_INDIRECT;
    i6.src1 = 2;

    block.insts = {i0, i1, i2, i3, i4, i5, i6};

    const prism::TargetRegInfo one_reg{
        .caller_saved = {7}, .callee_saved = {}, .spill_slot_bytes = 8};
    const prism::RegAllocResult r1 = prism::AllocateRegisters(block, one_reg);
    VerifyAllocationInvariants(block, one_reg, r1);
    // At index 3, both `t0` (redefined) and `t1` (live across 3) must not conflict.
    EXPECT_NE(r1.locations[0].is_spilled, r1.locations[1].is_spilled);

    // Zero registers available: everything spills cleanly with 16-byte alignment.
    const prism::TargetRegInfo zero_regs{};
    const prism::RegAllocResult r0 = prism::AllocateRegisters(block, zero_regs);
    VerifyAllocationInvariants(block, zero_regs, r0);
    EXPECT_TRUE(r0.locations[0].is_spilled);
    EXPECT_TRUE(r0.locations[1].is_spilled);
    EXPECT_TRUE(r0.locations[2].is_spilled);
    EXPECT_EQ(r0.spill_bytes_needed, 16U);
}

TEST(RegAllocTest, OddSpillCountAlignsToSixteenAndSequentialSpillsReuseSlots) {
    const prism::TargetRegInfo four_reg_target{
        .caller_saved = {0, 1, 2, 3},
        .callee_saved = {},
        .spill_slot_bytes = 8,
    };

    // Wave 1: 7 simultaneously live temps -> 3 spill slots (24 bytes -> aligned to 32).
    // Wave 2 (non-overlapping after Wave 1 finishes): 7 simultaneously live temps ->
    // reuses Wave 1's 3 spill slots so `spill_bytes_needed` stays 32, not 64.
    prism::IrBuilder b(0x80000000ULL);
    std::vector<prism::IrTemp> wave1;
    for (int i = 0; i < 7; ++i) {
        wave1.push_back(b.EmitConst(static_cast<uint64_t>(i)));
    }
    for (int i = 0; i < 7; ++i) {
        b.EmitWriteGpr(static_cast<prism::RegIdx>(1 + i), wave1[i]);
    }
    std::vector<prism::IrTemp> wave2;
    for (int i = 0; i < 7; ++i) {
        wave2.push_back(b.EmitConst(static_cast<uint64_t>(100 + i)));
    }
    for (int i = 0; i < 7; ++i) {
        b.EmitWriteGpr(static_cast<prism::RegIdx>(10 + i), wave2[i]);
    }
    b.EmitExitDirect(0, 0x80000020ULL, 14);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), four_reg_target);
    VerifyAllocationInvariants(b.Block(), four_reg_target, res);
    EXPECT_EQ(res.spill_bytes_needed, 32U);
}

TEST(RegAllocTest, ElidedTempsConsumeNoRegistersOrSpillSlots) {
    // A 4-register synthetic pool would normally spill heavily when 10 `CONST_I64`
    // temps are simultaneously live alongside 4 live GPR temps. Marking those 10
    // constants in `elided_temps` must skip allocating registers or spill slots
    // for them so `spill_bytes_needed == 0`.
    const prism::TargetRegInfo four_reg_target{
        .caller_saved = {0, 1},
        .callee_saved = {22, 23},
        .spill_slot_bytes = 8,
    };

    prism::IrBuilder b(0x80000000ULL);
    // Keep 3 GPR temps live across the loop so that together with each `ADD`
    // destination (closed intervals `[start, end]`), peak non-elided live count
    // is exactly 4 — fitting the 4-register pool with 0 spills once constants
    // are elided, while spilling heavily when the 10 constants are not elided.
    std::vector<prism::IrTemp> gpr_temps;
    for (int i = 0; i < 3; ++i) {
        gpr_temps.push_back(b.EmitReadGpr(static_cast<prism::RegIdx>(10 + i)));
    }

    std::vector<prism::IrTemp> const_temps;
    for (int i = 0; i < 10; ++i) {
        const_temps.push_back(b.EmitConst(static_cast<uint64_t>(i + 1)));
    }

    // Consume all 10 constants after all 3 GPR temps are live; if constants were
    // not elided, 13 temps would overlap simultaneously on a 4-register pool.
    for (int i = 0; i < 10; ++i) {
        const prism::IrTemp base = gpr_temps[static_cast<size_t>(i % 3)];
        const prism::IrTemp sum = b.EmitAlu(prism::IrOp::ADD, base, const_temps[i]);
        b.EmitWriteGpr(static_cast<prism::RegIdx>(10 + (i % 3)), sum);
        gpr_temps[static_cast<size_t>(i % 3)] = sum;
    }
    b.EmitExitDirect(0, 0x80000028ULL, 10);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    // Baseline without `elided_temps` must spill on the 4-register pool.
    const prism::RegAllocResult baseline = prism::AllocateRegisters(b.Block(), four_reg_target);
    EXPECT_GT(baseline.spill_bytes_needed, 0U);

    // With all 10 constants marked elided, none receive registers or spill slots.
    std::vector<uint8_t> elided(b.Block().temp_count, 0U);
    for (prism::IrTemp c : const_temps) {
        elided[c] = 1U;
    }

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), four_reg_target, &elided);
    ASSERT_EQ(res.locations.size(), b.Block().temp_count);
    EXPECT_EQ(res.spill_bytes_needed, 0U);
    for (prism::IrTemp c : const_temps) {
        EXPECT_FALSE(res.locations[c].is_spilled) << "elided temp t" << c;
        EXPECT_EQ(res.locations[c].reg, prism::kNoPhysReg) << "elided temp t" << c;
    }
}

TEST(RegAllocTest, ReadWriteFprLiveIntervalsAndCallCrossing) {
    const prism::TargetRegInfo target{
        .caller_saved = {0, 1},
        .callee_saved = {22, 23},
        .spill_slot_bytes = 8,
    };

    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp f0_val = b.EmitReadFpr(0);
    (void)b.EmitCallHelper(reinterpret_cast<void*>(&DummyHelper), {}, false);
    b.EmitWriteFpr(31, f0_val);
    b.EmitExitDirect(0, 0x80000008ULL, 2);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), target);
    VerifyAllocationInvariants(b.Block(), target, res);
    EXPECT_FALSE(res.locations[f0_val].is_spilled);
    EXPECT_TRUE(ContainsReg(target.callee_saved, res.locations[f0_val].reg));
}

}  // namespace
