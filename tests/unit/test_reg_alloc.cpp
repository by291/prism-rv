// =============================================================================
// tests/unit/test_reg_alloc.cpp — Unit Tests for Linear-Scan Register Allocator
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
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

bool IsShiftOp(prism::IrOp op) {
  return op == prism::IrOp::SHL || op == prism::IrOp::SHR_U || op == prism::IrOp::SHR_S ||
         op == prism::IrOp::SHL_W || op == prism::IrOp::SHR_UW || op == prism::IrOp::SHR_SW ||
         op == prism::IrOp::ROL || op == prism::IrOp::ROR || op == prism::IrOp::ROL_W ||
         op == prism::IrOp::ROR_W;
}

uint64_t PhysRegBit(prism::PhysReg reg) {
  return (reg < 64U) ? (uint64_t{1} << reg) : 0ULL;
}

// General allocation-invariant checker: recomputes exact [first_touch, last_touch]
// intervals, read counts, hot call crossings, per-op clobber masks, and cold
// memory-slow live caller-saved masks independently from `block`, then asserts:
//   1. `locations.size() == block.temp_count` and `spill_bytes_needed % 16 == 0`.
//   2. Unreferenced, elided, or never-read dead-destination temps remain
//      `TempLocation::IsUnused()` (no physical register, no spill slot).
//   3. Any live temp strictly crossing a hot call site (`start < c < end`) is
//      NEVER placed in a `caller_saved` register, and any temp strictly crossing
//      an op's `clobber_mask` site is NEVER placed in a clobbered register.
//   4. Under half-open `[start, end)` lifetimes, all physical registers live on
//      `[start, end)` at every instruction `idx` are pairwise distinct, every
//      `early_clobber_dst` op's `dst` differs from all its unspilled sources,
//      and all spilled temps live on closed `[start, end]` are pairwise distinct.
//   5. When `preserve_caller_saved_in_mem_slow_stub` is enabled, every
//      `GUEST_LOAD`/`GUEST_STORE` site reports the exact live caller-saved mask
//      and 16-byte-aligned `max_mem_slow_save_bytes`.
void VerifyAllocationInvariants(const prism::IrBlock& block, const prism::TargetRegInfo& target,
                                const prism::RegAllocResult& res,
                                const std::vector<uint8_t>* elided_temps = nullptr) {
  ASSERT_EQ(res.locations.size(), block.temp_count);
  EXPECT_EQ(res.spill_bytes_needed % 16U, 0U);
  EXPECT_EQ(res.max_mem_slow_save_bytes % 16U, 0U);

  const uint32_t slot_bytes = target.spill_slot_bytes == 0 ? 8U : target.spill_slot_bytes;
  const size_t n = block.insts.size();

  auto is_elided = [&](prism::IrTemp t) -> bool {
    return elided_temps != nullptr && t < elided_temps->size() && (*elided_temps)[t] != 0U;
  };

  struct ExpectedInterval {
    bool referenced = false;
    uint32_t read_count = 0;
    size_t start = std::numeric_limits<size_t>::max();
    size_t end = 0;
    bool crosses_call = false;
    uint64_t forbidden_mask = 0ULL;
  };
  struct ExpectedClobber {
    size_t idx = 0;
    uint64_t mask = 0ULL;
  };

  std::vector<ExpectedInterval> intervals(block.temp_count);
  std::vector<size_t> call_sites;
  std::vector<size_t> mem_slow_sites;
  std::vector<ExpectedClobber> clobber_sites;

  auto touch = [&](prism::IrTemp t, size_t idx) {
    if (t == prism::kInvalidTemp || t >= block.temp_count || is_elided(t)) {
      return;
    }
    ExpectedInterval& iv = intervals[t];
    iv.referenced = true;
    iv.start = std::min(iv.start, idx);
    iv.end = std::max(iv.end, idx);
  };

  for (size_t i = 0; i < n; ++i) {
    const prism::IrInst& inst = block.insts[i];
    const prism::OpRegConstraint& constraint = target.op_constraints[static_cast<size_t>(inst.op)];

    if (inst.op == prism::IrOp::CALL_HELPER) {
      call_sites.push_back(i);
    } else if (inst.op == prism::IrOp::GUEST_LOAD || inst.op == prism::IrOp::GUEST_STORE ||
               inst.op == prism::IrOp::CBO_ZERO) {
      if (target.preserve_caller_saved_in_mem_slow_stub) {
        mem_slow_sites.push_back(i);
      } else {
        call_sites.push_back(i);
      }
    }

    const bool skip_shift_clobber =
        IsShiftOp(inst.op) && inst.src2 != prism::kInvalidTemp && is_elided(inst.src2);
    if (constraint.clobber_mask != 0ULL && !skip_shift_clobber) {
      clobber_sites.push_back(ExpectedClobber{i, constraint.clobber_mask});
    }

    // Record source uses per opcode via the centralized `ForEachIrUse` helper.
    prism::ForEachIrUse(inst, [&](prism::IrTemp src) {
      if (src != prism::kInvalidTemp && src < block.temp_count && !is_elided(src)) {
        ++intervals[src].read_count;
        touch(src, i);
      }
    });

    // Record destination definition.
    if (inst.dst != prism::kInvalidTemp) {
      touch(inst.dst, i);
    }
  }

  for (prism::IrTemp t = 0; t < block.temp_count; ++t) {
    ExpectedInterval& iv = intervals[t];
    const prism::TempLocation& loc = res.locations[t];
    const bool is_live = iv.referenced && iv.read_count > 0U;

    if (!is_live) {
      EXPECT_TRUE(loc.IsUnused()) << "unused/dead/elided temp t" << t
                                  << " should remain IsUnused()";
      continue;
    }

    for (size_t c : call_sites) {
      if (iv.start < c && c < iv.end) {
        iv.crosses_call = true;
        break;
      }
    }

    for (const ExpectedClobber& clobber : clobber_sites) {
      if (iv.start < clobber.idx && clobber.idx < iv.end) {
        iv.forbidden_mask |= clobber.mask;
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
      EXPECT_EQ(iv.forbidden_mask & PhysRegBit(loc.reg), 0ULL)
          << "temp t" << t << " assigned clobbered reg " << static_cast<int>(loc.reg);

      if (iv.crosses_call) {
        EXPECT_TRUE(in_callee) << "call-crossing temp t" << t << " got non-callee-saved reg "
                               << static_cast<int>(loc.reg);
        EXPECT_FALSE(in_caller) << "call-crossing temp t" << t << " got caller-saved reg "
                                << static_cast<int>(loc.reg);
      }
    }
  }

  // Check zero register/spill conflicts at every instruction index `idx`.
  // Physical registers use half-open `[start, end)` semantics (a dying source
  // at `idx == end` may be reused by `dst` at `idx == start`, unless
  // `early_clobber_dst` forbids aliasing). Spill slots remain closed `[start, end]`.
  for (size_t idx = 0; idx < n; ++idx) {
    std::set<prism::PhysReg> active_regs;
    std::set<int32_t> active_spills;

    for (prism::IrTemp t = 0; t < block.temp_count; ++t) {
      const ExpectedInterval& iv = intervals[t];
      if (!iv.referenced || iv.read_count == 0U) {
        continue;
      }

      const prism::TempLocation& loc = res.locations[t];
      if (loc.is_spilled) {
        if (idx >= iv.start && idx <= iv.end) {
          EXPECT_TRUE(active_spills.insert(loc.spill_offset).second)
              << "spill slot conflict at inst " << idx << " (temp t" << t
              << ", offset=" << loc.spill_offset << ")";
        }
      } else {
        const bool reg_live_here =
            (iv.start == iv.end) ? (idx == iv.start) : (idx >= iv.start && idx < iv.end);
        if (reg_live_here) {
          EXPECT_TRUE(active_regs.insert(loc.reg).second)
              << "physical register conflict at inst " << idx << " (temp t" << t
              << ", reg=" << static_cast<int>(loc.reg) << ")";
        }
      }
    }

    // Verify `early_clobber_dst` prevents `dst` from reusing any unspilled source's reg.
    const prism::IrInst& inst = block.insts[idx];
    const prism::OpRegConstraint& constraint = target.op_constraints[static_cast<size_t>(inst.op)];
    if (constraint.early_clobber_dst && inst.dst != prism::kInvalidTemp &&
        inst.dst < block.temp_count && !res.locations[inst.dst].IsUnused() &&
        !res.locations[inst.dst].is_spilled) {
      const prism::PhysReg dst_reg = res.locations[inst.dst].reg;
      prism::ForEachIrUse(inst, [&](prism::IrTemp src) {
        if (src != prism::kInvalidTemp && src < block.temp_count &&
            !res.locations[src].IsUnused() && !res.locations[src].is_spilled) {
          EXPECT_NE(dst_reg, res.locations[src].reg)
              << "early_clobber_dst violated at inst " << idx << " between dst t" << inst.dst
              << " and src t" << src;
        }
      });
    }
  }

  // Verify cold memory-slow caller-saved bitmasks and save-area byte size.
  if (!target.preserve_caller_saved_in_mem_slow_stub || mem_slow_sites.empty()) {
    EXPECT_TRUE(res.mem_slow_live_caller_masks.empty());
    EXPECT_EQ(res.max_mem_slow_save_bytes, 0U);
  } else {
    std::vector<uint64_t> expected_masks(n, 0ULL);
    for (prism::IrTemp t = 0; t < block.temp_count; ++t) {
      const ExpectedInterval& iv = intervals[t];
      if (!iv.referenced || iv.read_count == 0U) {
        continue;
      }
      const prism::TempLocation& loc = res.locations[t];
      if (loc.is_spilled || !ContainsReg(target.caller_saved, loc.reg)) {
        continue;
      }
      for (size_t mem_idx : mem_slow_sites) {
        if (iv.start < mem_idx && mem_idx < iv.end) {
          expected_masks[mem_idx] |= PhysRegBit(loc.reg);
        }
      }
    }

    uint32_t max_regs = 0U;
    for (size_t i = 0; i < n; ++i) {
      const uint64_t actual =
          (i < res.mem_slow_live_caller_masks.size()) ? res.mem_slow_live_caller_masks[i] : 0ULL;
      EXPECT_EQ(actual, expected_masks[i]) << "mem_slow_live_caller_masks mismatch at inst " << i;
      max_regs = std::max(max_regs, static_cast<uint32_t>(std::popcount(expected_masks[i])));
    }

    const uint32_t expected_save_bytes =
        (max_regs == 0U) ? 0U : ((max_regs * slot_bytes + 15U) & ~15U);
    EXPECT_EQ(res.max_mem_slow_save_bytes, expected_save_bytes);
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
  }

  // Empty instruction stream with pre-allocated unused temp IDs.
  {
    prism::IrBlock unused{};
    unused.temp_count = 4;
    const prism::RegAllocResult res = prism::AllocateRegisters(unused, target);
    VerifyAllocationInvariants(unused, target, res);
    EXPECT_EQ(res.spill_bytes_needed, 0U);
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
    EXPECT_TRUE(res.locations[t_dead_const].IsUnused());
    EXPECT_TRUE(res.locations[t_dead_load].IsUnused());
    EXPECT_TRUE(res.locations[t_unreferenced].IsUnused());
    EXPECT_FALSE(res.locations[t_addr].IsUnused());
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
  EXPECT_TRUE(arm64.preserve_caller_saved_in_mem_slow_stub);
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
  VerifyAllocationInvariants(b.Block(), four_reg_target, res, &elided);
  ASSERT_EQ(res.locations.size(), b.Block().temp_count);
  EXPECT_EQ(res.spill_bytes_needed, 0U);
  for (prism::IrTemp c : const_temps) {
    EXPECT_TRUE(res.locations[c].IsUnused()) << "elided temp t" << c;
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

TEST(RegAllocTest, DeadDestinationsDoNotConsumeRegistersOrEvictLiveTemps) {
  // With only 2 registers available, keeping 2 live temps across 5 dead
  // `GUEST_LOAD` / `ADD` destinations must NOT evict or spill the live temps,
  // and every dead destination must remain `IsUnused()`.
  const prism::TargetRegInfo two_reg_target{
      .caller_saved = {0, 1},
      .callee_saved = {},
      .spill_slot_bytes = 8,
      .preserve_caller_saved_in_mem_slow_stub = true,
  };

  prism::IrBuilder b(0x80000000ULL);
  const prism::IrTemp t_live0 = b.EmitReadGpr(10);
  const prism::IrTemp t_live1 = b.EmitReadGpr(11);

  const prism::IrTemp t_dead_add = b.EmitAlu(prism::IrOp::ADD, t_live0, t_live1);
  const prism::IrTemp t_dead_load = b.EmitGuestLoad(prism::MemWidth::U64, t_live0);
  const prism::IrTemp t_dead_sub = b.EmitAlu(prism::IrOp::SUB, t_live1, t_live0);

  b.EmitWriteGpr(12, t_live0);
  b.EmitWriteGpr(13, t_live1);
  b.EmitExitDirect(0, 0x80000010ULL, 5);

  std::string err;
  ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

  const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), two_reg_target);
  VerifyAllocationInvariants(b.Block(), two_reg_target, res);

  EXPECT_EQ(res.spill_bytes_needed, 0U);
  EXPECT_FALSE(res.locations[t_live0].is_spilled);
  EXPECT_FALSE(res.locations[t_live1].is_spilled);
  EXPECT_TRUE(res.locations[t_dead_add].IsUnused());
  EXPECT_TRUE(res.locations[t_dead_load].IsUnused());
  EXPECT_TRUE(res.locations[t_dead_sub].IsUnused());
}

TEST(RegAllocTest, HalfOpenIntervalsReuseDyingSourceUnlessEarlyClobber) {
  // Part 1: On a single-register target `{5}`, a chain of unary ops where each
  // source dies at the next instruction (`t0 -> t1 -> t2`) must reuse PhysReg 5
  // with zero spills under half-open `[start, end)` expiration.
  const prism::TargetRegInfo one_reg_target{
      .caller_saved = {5},
      .callee_saved = {},
      .spill_slot_bytes = 8,
  };

  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t0 = b.EmitReadGpr(10);
    const prism::IrTemp t1 = b.EmitAlu(prism::IrOp::SEXT32, t0);
    const prism::IrTemp t2 = b.EmitAlu(prism::IrOp::SEXT32, t1);
    b.EmitWriteGpr(11, t2);
    b.EmitExitDirect(0, 0x80000010ULL, 3);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), one_reg_target);
    VerifyAllocationInvariants(b.Block(), one_reg_target, res);

    EXPECT_EQ(res.spill_bytes_needed, 0U);
    EXPECT_EQ(res.locations[t0].reg, 5);
    EXPECT_EQ(res.locations[t1].reg, 5);
    EXPECT_EQ(res.locations[t2].reg, 5);
  }

  // Part 2: For ARM64 `DIV` (`early_clobber_dst = true`), `dst` MUST NOT
  // alias either dying `src1` or dying `src2`, even when both sources die at
  // the `DIV` instruction itself.
  {
    prism::TargetRegInfo arm64_div_target = prism::MakeArm64TargetRegInfo();
    arm64_div_target.caller_saved = {0, 1, 2};
    arm64_div_target.callee_saved = {};

    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_lhs = b.EmitReadGpr(10);
    const prism::IrTemp t_rhs = b.EmitReadGpr(11);
    const prism::IrTemp t_quo = b.EmitAlu(prism::IrOp::DIV, t_lhs, t_rhs);
    b.EmitWriteGpr(12, t_quo);
    b.EmitExitDirect(0, 0x80000004ULL, 1);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), arm64_div_target);
    VerifyAllocationInvariants(b.Block(), arm64_div_target, res);

    EXPECT_EQ(res.spill_bytes_needed, 0U);
    EXPECT_NE(res.locations[t_quo].reg, res.locations[t_lhs].reg);
    EXPECT_NE(res.locations[t_quo].reg, res.locations[t_rhs].reg);
  }
}

TEST(RegAllocTest, X86_64TargetConstraintsTwoAddressCoalescingClobbersAndColdMemSlowMasks) {
  const prism::TargetRegInfo x64 = prism::MakeX86_64TargetRegInfo();
  constexpr prism::PhysReg kRax = 0;
  constexpr prism::PhysReg kRcx = 1;
  constexpr prism::PhysReg kRdx = 2;

  EXPECT_TRUE(x64.preserve_caller_saved_in_mem_slow_stub);
  EXPECT_EQ(x64.caller_saved.size(), 7U);
  EXPECT_EQ(x64.callee_saved.size(), 2U);

  // Reserved SysV x86_64 registers (RSP=4, RBP=5, R10/R11 scratch, R12..R14
  // fixed VM state) must never appear in either allocatable pool.
  for (prism::PhysReg reserved : {4, 5, 10, 11, 12, 13, 14}) {
    EXPECT_FALSE(ContainsReg(x64.caller_saved, reserved)) << "reg " << int(reserved);
    EXPECT_FALSE(ContainsReg(x64.callee_saved, reserved)) << "reg " << int(reserved);
  }

  // Case 1: 2-address `tie_dst_to_src1` coalescing — when `src1` dies at `ADD`,
  // `dst` should coalesce into `src1`'s physical register.
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_a = b.EmitReadGpr(10);
    const prism::IrTemp t_b = b.EmitReadGpr(11);
    const prism::IrTemp t_sum = b.EmitAlu(prism::IrOp::ADD, t_a, t_b);
    b.EmitWriteGpr(12, t_sum);
    b.EmitWriteGpr(13, t_b);  // Keep `t_b` live so only `t_a` dies at `ADD`.
    b.EmitExitDirect(0, 0x80000004ULL, 1);

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), x64);
    VerifyAllocationInvariants(b.Block(), x64, res);
    EXPECT_EQ(res.spill_bytes_needed, 0U);
    EXPECT_EQ(res.locations[t_sum].reg, res.locations[t_a].reg);
  }

  // Case 2: `DIV` clobbers `RAX|RDX`, and variable `SHL` clobbers `RCX`.
  // Any live value crossing `DIV` must avoid `RAX` and `RDX`, and any live
  // value crossing a variable `SHL` must avoid `RCX`; conversely, when `SHL`'s
  // `src2` is elided (immediate shift), `RCX` is NOT clobbered.
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_keep_div = b.EmitReadGpr(10);
    const prism::IrTemp t_keep_shl = b.EmitReadGpr(11);
    const prism::IrTemp t_lhs = b.EmitReadGpr(12);
    const prism::IrTemp t_rhs = b.EmitReadGpr(13);
    const prism::IrTemp t_quo = b.EmitAlu(prism::IrOp::DIV, t_lhs, t_rhs);
    const prism::IrTemp t_shamt = b.EmitReadGpr(14);
    const prism::IrTemp t_shifted = b.EmitAlu(prism::IrOp::SHL, t_quo, t_shamt);
    b.EmitWriteGpr(15, t_shifted);
    b.EmitWriteGpr(16, t_keep_div);
    b.EmitWriteGpr(17, t_keep_shl);
    b.EmitExitDirect(0, 0x80000008ULL, 2);

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), x64);
    VerifyAllocationInvariants(b.Block(), x64, res);
    EXPECT_EQ(res.spill_bytes_needed, 0U);
    EXPECT_NE(res.locations[t_keep_div].reg, kRax);
    EXPECT_NE(res.locations[t_keep_div].reg, kRdx);
    EXPECT_NE(res.locations[t_keep_shl].reg, kRcx);

    // Elided immediate shift: on a 2-register `{RCX, RAX}` pool, `t_cross`
    // strictly spans an immediate `SHL` while `t_imm_val` occupies the other
    // register. If `SHL` clobbered `RCX`, `t_cross` could not use `RCX` and
    // would be forced to spill; with `src2` elided, `RCX` is NOT clobbered and
    // zero spills occur.
    prism::TargetRegInfo two_reg_x64 = x64;
    two_reg_x64.caller_saved = {kRcx, kRax};
    two_reg_x64.callee_saved = {};

    prism::IrBuilder b_imm(0x80000000ULL);
    const prism::IrTemp t_cross = b_imm.EmitReadGpr(9);
    const prism::IrTemp t_imm_val = b_imm.EmitReadGpr(10);
    const prism::IrTemp t_imm_amt = b_imm.EmitConst(3);
    const prism::IrTemp t_imm_res = b_imm.EmitAlu(prism::IrOp::SHL, t_imm_val, t_imm_amt);
    b_imm.EmitWriteGpr(11, t_imm_res);
    b_imm.EmitWriteGpr(12, t_cross);
    b_imm.EmitExitDirect(0, 0x80000004ULL, 1);

    std::vector<uint8_t> elided(b_imm.Block().temp_count, 0U);
    elided[t_imm_amt] = 1U;
    const prism::RegAllocResult res_imm =
        prism::AllocateRegisters(b_imm.Block(), two_reg_x64, &elided);
    VerifyAllocationInvariants(b_imm.Block(), two_reg_x64, res_imm, &elided);
    EXPECT_EQ(res_imm.spill_bytes_needed, 0U);
    EXPECT_EQ(res_imm.locations[t_cross].reg, kRcx);
    EXPECT_EQ(res_imm.locations[t_imm_val].reg, kRax);
    EXPECT_EQ(res_imm.locations[t_imm_res].reg, kRax);
  }

  // Case 3: Cold-path `GUEST_LOAD`/`GUEST_STORE` separation on x86_64.
  // Keeping 5 temps live across `GUEST_LOAD` and `GUEST_STORE` (more than the
  // 2 callee-saved registers `{RBX, R15}`) must still achieve ZERO spills by
  // keeping them in `caller_saved` registers and recording exact per-site
  // `mem_slow_live_caller_masks` and `max_mem_slow_save_bytes`.
  {
    prism::IrBuilder b(0x80000000ULL);
    std::vector<prism::IrTemp> live;
    for (int i = 0; i < 5; ++i) {
      live.push_back(b.EmitReadGpr(static_cast<prism::RegIdx>(10 + i)));
    }

    const size_t load_idx = b.NextInstIndex();
    const prism::IrTemp t_loaded = b.EmitGuestLoad(prism::MemWidth::U64, live[0]);
    const size_t store_idx = b.NextInstIndex();
    b.EmitGuestStore(prism::MemWidth::U64, live[1], t_loaded);

    for (int i = 0; i < 5; ++i) {
      b.EmitWriteGpr(static_cast<prism::RegIdx>(20 + i), live[static_cast<size_t>(i)]);
    }
    b.EmitExitDirect(0, 0x80000010ULL, 2);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), x64);
    VerifyAllocationInvariants(b.Block(), x64, res);

    EXPECT_EQ(res.spill_bytes_needed, 0U);
    ASSERT_EQ(res.mem_slow_live_caller_masks.size(), b.Block().insts.size());
    EXPECT_EQ(std::popcount(res.mem_slow_live_caller_masks[load_idx]), 5);
    EXPECT_EQ(std::popcount(res.mem_slow_live_caller_masks[store_idx]), 5);
    EXPECT_EQ(res.max_mem_slow_save_bytes, 48U);  // 5 * 8 = 40 -> 16B aligned = 48.
  }

  // Case 4: `DIV` (`fixed_src1 = RAX`, `fixed_dst = RAX`) coalesces `dst` into
  // `RAX` when `src1` dies in `RAX`, and `MUL_H` places `dst` in `RDX`.
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_lhs = b.EmitReadGpr(10);
    const prism::IrTemp t_rhs = b.EmitReadGpr(11);
    const prism::IrTemp t_quo = b.EmitAlu(prism::IrOp::DIV, t_lhs, t_rhs);
    const prism::IrTemp t_mul_rhs = b.EmitReadGpr(12);
    const prism::IrTemp t_hi = b.EmitAlu(prism::IrOp::MUL_H, t_quo, t_mul_rhs);
    b.EmitWriteGpr(13, t_hi);
    b.EmitExitDirect(0, 0x80000008ULL, 2);

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), x64);
    VerifyAllocationInvariants(b.Block(), x64, res);
    EXPECT_EQ(res.spill_bytes_needed, 0U);
    EXPECT_EQ(res.locations[t_lhs].reg, kRax);
    EXPECT_EQ(res.locations[t_quo].reg, kRax);
    EXPECT_EQ(res.locations[t_hi].reg, kRdx);
  }

  // Case 5: Secondary `tie_dst_to_src1` fallback + `MOV` coalescing.
  // When `t_sum = ADD(t_a, t_b)` has a downstream `fixed_src1 = RAX` hint from
  // `DIV` while `RAX` is currently occupied by `t_hold_rax`, `t_sum` must fall
  // back to `t_a`'s just-expired register instead of picking an arbitrary free
  // register; and `MOV` must coalesce with a dying `src1`.
  {
    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_hold_rax = b.EmitReadGpr(9);                  // Takes `RAX` (pool[0]).
    const prism::IrTemp t_a = b.EmitReadGpr(10);                        // Takes `RCX` (pool[1]).
    const prism::IrTemp t_b = b.EmitReadGpr(11);                        // Takes `RDX` (pool[2]).
    const prism::IrTemp t_sum = b.EmitAlu(prism::IrOp::ADD, t_a, t_b);  // `t_a` dies; `RAX` busy!
    b.EmitWriteGpr(12, t_hold_rax);  // Release `RAX` before `DIV`.
    const prism::IrTemp t_quo = b.EmitAlu(prism::IrOp::DIV, t_sum, t_b);
    const prism::IrTemp t_moved = b.EmitMov(t_quo);
    b.EmitWriteGpr(13, t_moved);
    b.EmitExitDirect(0, 0x80000008ULL, 2);

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), x64);
    VerifyAllocationInvariants(b.Block(), x64, res);
    EXPECT_EQ(res.spill_bytes_needed, 0U);
    EXPECT_EQ(res.locations[t_hold_rax].reg, kRax);
    EXPECT_EQ(res.locations[t_sum].reg, res.locations[t_a].reg);
    EXPECT_EQ(res.locations[t_moved].reg, res.locations[t_quo].reg);
  }
}

TEST(RegAllocTest, SpillOrEvictSkipsForbiddenVictimsAndEarlyClobberSpillsWhenExhausted) {
  // Part 1: `SpillOrEvict` with `early_clobber_dst`:
  // 2-register pool `{0, 1}` with ARM64 `DIV` (`early_clobber_dst = true`).
  //   - `t_a` (`reg 0`) ends at inst 6 (furthest!) and is `src1` of `DIV` at inst 2.
  //   - `t_b` (`reg 1`) ends at inst 5 (second furthest) and is NOT an operand of `DIV`.
  //   - `t_c = DIV(t_a, t_a)` at inst 2 ends at inst 4 (`< 5 < 6`).
  // Because `t_a` is a source of `DIV`, `early_clobber_dst` forbids `reg 0`
  // for `t_c`. `SpillOrEvict` must skip `t_a` (even though `t_a` ends furthest
  // at 6) and evict `t_b` (`reg 1`, ending at 5 > 4), giving `reg 1` to `t_c`!
  {
    prism::TargetRegInfo two_reg = prism::MakeArm64TargetRegInfo();
    two_reg.caller_saved = {0, 1};
    two_reg.callee_saved = {};

    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_a = b.EmitReadGpr(10);                      // idx 0 -> reg 0, ends @ 5
    const prism::IrTemp t_b = b.EmitReadGpr(11);                      // idx 1 -> reg 1, ends @ 4
    const prism::IrTemp t_c = b.EmitAlu(prism::IrOp::DIV, t_a, t_a);  // idx 2, ends @ 3
    b.EmitWriteGpr(12, t_c);                                          // idx 3
    b.EmitWriteGpr(13, t_b);                                          // idx 4
    b.EmitWriteGpr(14, t_a);                                          // idx 5
    b.EmitExitDirect(0, 0x80000010ULL, 3);

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), two_reg);
    VerifyAllocationInvariants(b.Block(), two_reg, res);
    EXPECT_FALSE(res.locations[t_a].is_spilled);
    EXPECT_EQ(res.locations[t_a].reg, 0);
    EXPECT_TRUE(res.locations[t_b].is_spilled);
    EXPECT_FALSE(res.locations[t_c].is_spilled);
    EXPECT_EQ(res.locations[t_c].reg, 1);
  }

  // Part 2: `early_clobber_dst` forces a spill when ALL pool registers are
  // occupied by the op's dying sources (`{0, 1}` held by `t_lhs`, `t_rhs`).
  {
    prism::TargetRegInfo two_reg = prism::MakeArm64TargetRegInfo();
    two_reg.caller_saved = {0, 1};
    two_reg.callee_saved = {};

    prism::IrBuilder b(0x80000000ULL);
    const prism::IrTemp t_lhs = b.EmitReadGpr(10);
    const prism::IrTemp t_rhs = b.EmitReadGpr(11);
    const prism::IrTemp t_quo = b.EmitAlu(prism::IrOp::DIV, t_lhs, t_rhs);
    b.EmitWriteGpr(12, t_quo);
    b.EmitExitDirect(0, 0x80000004ULL, 1);

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), two_reg);
    VerifyAllocationInvariants(b.Block(), two_reg, res);
    EXPECT_FALSE(res.locations[t_lhs].is_spilled);
    EXPECT_FALSE(res.locations[t_rhs].is_spilled);
    EXPECT_TRUE(res.locations[t_quo].is_spilled);
    EXPECT_EQ(res.spill_bytes_needed, 16U);
  }
}

TEST(RegAllocTest, X86_64BitmanipRotateAndClmulConstraints) {
  const prism::TargetRegInfo x64 = prism::MakeX86_64TargetRegInfo();
  const prism::TargetRegInfo a64 = prism::MakeArm64TargetRegInfo();
  constexpr prism::PhysReg kRax = 0;
  constexpr prism::PhysReg kRcx = 1;

  // Part 1: Variable rotates (`ROL`, `ROR`, `ROL_W`, `ROR_W`) on x86_64 clobber
  // `RCX` (for `CL`) and hint `src2` into `RCX`; an elided immediate rotate on a
  // 2-register `{RCX, RAX}` pool skips the `RCX` clobber so zero spills occur.
  const prism::IrOp rotate_ops[] = {
      prism::IrOp::ROL,
      prism::IrOp::ROR,
      prism::IrOp::ROL_W,
      prism::IrOp::ROR_W,
  };
  for (const prism::IrOp op : rotate_ops) {
    // Variable rotate: `t_val` takes `RAX`, `t_cross` spans the rotate so it
    // skips `RCX` (taking `RDX`), and `t_amt` takes `RCX` via `fixed_src2`.
    {
      prism::IrBuilder b(0x80000000ULL);
      const prism::IrTemp t_val = b.EmitReadGpr(10);
      const prism::IrTemp t_cross = b.EmitReadGpr(9);
      const prism::IrTemp t_amt = b.EmitReadGpr(11);
      const prism::IrTemp t_res = b.EmitAlu(op, t_val, t_amt);
      b.EmitWriteGpr(12, t_res);
      b.EmitWriteGpr(13, t_cross);
      b.EmitExitDirect(0, 0x80000004ULL, 1);

      const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), x64);
      VerifyAllocationInvariants(b.Block(), x64, res);
      EXPECT_EQ(res.spill_bytes_needed, 0U);
      EXPECT_EQ(res.locations[t_amt].reg, kRcx);
      EXPECT_NE(res.locations[t_cross].reg, kRcx);
    }

    // Elided immediate rotate: `RCX` is not clobbered.
    {
      prism::TargetRegInfo two_reg_x64 = x64;
      two_reg_x64.caller_saved = {kRcx, kRax};
      two_reg_x64.callee_saved = {};

      prism::IrBuilder b_imm(0x80000000ULL);
      const prism::IrTemp t_cross = b_imm.EmitReadGpr(9);
      const prism::IrTemp t_val = b_imm.EmitReadGpr(10);
      const prism::IrTemp t_amt = b_imm.EmitConst(7);
      const prism::IrTemp t_res = b_imm.EmitAlu(op, t_val, t_amt);
      b_imm.EmitWriteGpr(11, t_res);
      b_imm.EmitWriteGpr(12, t_cross);
      b_imm.EmitExitDirect(0, 0x80000004ULL, 1);

      std::vector<uint8_t> elided(b_imm.Block().temp_count, 0U);
      elided[t_amt] = 1U;
      const prism::RegAllocResult res =
          prism::AllocateRegisters(b_imm.Block(), two_reg_x64, &elided);
      VerifyAllocationInvariants(b_imm.Block(), two_reg_x64, res, &elided);
      EXPECT_EQ(res.spill_bytes_needed, 0U);
      EXPECT_EQ(res.locations[t_cross].reg, kRcx);
      EXPECT_EQ(res.locations[t_val].reg, kRax);
      EXPECT_EQ(res.locations[t_res].reg, kRax);
    }
  }

  // Part 2: `CLMUL`, `CLMUL_H`, `CLMUL_R` mark `early_clobber_dst` on both
  // ARM64 and x86_64 so `dst` never aliases a dying source in scalar fallback
  // loops. With a 2-register pool holding both sources, `dst` must spill.
  const prism::IrOp clmul_ops[] = {
      prism::IrOp::CLMUL,
      prism::IrOp::CLMUL_H,
      prism::IrOp::CLMUL_R,
  };
  for (const prism::IrOp op : clmul_ops) {
    for (prism::TargetRegInfo target : {x64, a64}) {
      target.caller_saved = {0, 1};
      target.callee_saved = {};

      prism::IrBuilder b(0x80000000ULL);
      const prism::IrTemp t_lhs = b.EmitReadGpr(10);
      const prism::IrTemp t_rhs = b.EmitReadGpr(11);
      const prism::IrTemp t_prod = b.EmitAlu(op, t_lhs, t_rhs);
      b.EmitWriteGpr(12, t_prod);
      b.EmitExitDirect(0, 0x80000004ULL, 1);

      const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), target);
      VerifyAllocationInvariants(b.Block(), target, res);
      EXPECT_FALSE(res.locations[t_lhs].is_spilled);
      EXPECT_FALSE(res.locations[t_rhs].is_spilled);
      EXPECT_TRUE(res.locations[t_prod].is_spilled);
      EXPECT_EQ(res.spill_bytes_needed, 16U);
    }
  }
}

TEST(RegAllocTest, CboZeroTracksMemSlowLiveCallerMasksAndCzeroCoalesces) {
  const prism::TargetRegInfo x64 = prism::MakeX86_64TargetRegInfo();
  const prism::TargetRegInfo a64 = prism::MakeArm64TargetRegInfo();

  // 1. `CBO_ZERO` behaves identically to `GUEST_STORE` for cold-path caller-saved
  //    preservation: 5 live temps across `CBO_ZERO` on x86_64 achieve 0 spills
  //    and record exact `mem_slow_live_caller_masks`.
  for (const prism::TargetRegInfo& target : {x64, a64}) {
    prism::IrBuilder b(0x8000'0000ULL);
    std::vector<prism::IrTemp> live;
    for (int i = 0; i < 5; ++i) {
      live.push_back(b.EmitReadGpr(static_cast<prism::RegIdx>(10 + i)));
    }
    const size_t cbo_idx = b.NextInstIndex();
    b.EmitCboZero(live[0]);
    for (int i = 0; i < 5; ++i) {
      b.EmitWriteGpr(static_cast<prism::RegIdx>(20 + i), live[static_cast<size_t>(i)]);
    }
    b.EmitExitDirect(0, 0x8000'0004ULL, 1);

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), target);
    VerifyAllocationInvariants(b.Block(), target, res);
    EXPECT_EQ(res.spill_bytes_needed, 0U);
    ASSERT_EQ(res.mem_slow_live_caller_masks.size(), b.Block().insts.size());
    EXPECT_EQ(std::popcount(res.mem_slow_live_caller_masks[cbo_idx]), 5);
  }

  // 2. `CZERO_EQZ` / `CZERO_NEZ` coalesce `dst` into dying `src1` on x86_64.
  for (const prism::IrOp op : {prism::IrOp::CZERO_EQZ, prism::IrOp::CZERO_NEZ}) {
    prism::IrBuilder b(0x8000'0000ULL);
    const prism::IrTemp t_a = b.EmitReadGpr(10);
    const prism::IrTemp t_b = b.EmitReadGpr(11);
    const prism::IrTemp t_r = b.EmitAlu(op, t_a, t_b);
    b.EmitWriteGpr(12, t_r);
    b.EmitExitDirect(0, 0x8000'0004ULL, 1);

    const prism::RegAllocResult res = prism::AllocateRegisters(b.Block(), x64);
    VerifyAllocationInvariants(b.Block(), x64, res);
    EXPECT_EQ(res.locations[t_r].reg, res.locations[t_a].reg);
  }
}

}  // namespace
