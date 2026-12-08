// =============================================================================
// ir/ir_optimizer.cpp — Intra-TB Flat IR Optimizer Implementation
// =============================================================================

#include "ir/ir_optimizer.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism {
namespace {

// Marks all instruction indices targeted by any `BranchCond` inside `block`.
void FindBranchTargets(const IrBlock& block, std::vector<uint8_t>& targets) {
  const size_t n = block.insts.size();
  targets.assign(n, 0U);
  for (const IrInst& inst : block.insts) {
    if (inst.op == IrOp::BRANCH_COND && inst.imm < n) {
      targets[static_cast<size_t>(inst.imm)] = 1U;
    }
  }
}

void MakeConstInst(IrInst& inst, uint64_t val) noexcept {
  inst.op = IrOp::CONST_I64;
  inst.src1 = kInvalidTemp;
  inst.src2 = kInvalidTemp;
  inst.subop = 0;
  inst.imm = val;
}

void MakeUnaryInst(IrInst& inst, IrOp op, IrTemp src) noexcept {
  inst.op = op;
  inst.src1 = src;
  inst.src2 = kInvalidTemp;
  inst.subop = 0;
  inst.imm = 0;
}

// Attempts algebraic simplification on a single pure ALU / `SetCond` op.
// Returns true if `inst` was rewritten to `ConstI64`, `Mov`, or `Sext32`.
bool TryAlgebraicSimplify(IrInst& inst, const IrOptScratch& s) noexcept {
  const bool has_c1 = inst.src1 < s.is_const.size() && s.is_const[inst.src1] != 0U;
  const bool has_c2 = inst.src2 < s.is_const.size() && s.is_const[inst.src2] != 0U;
  const uint64_t c1 = has_c1 ? s.const_val[inst.src1] : 0ULL;
  const uint64_t c2 = has_c2 ? s.const_val[inst.src2] : 0ULL;

  auto has_sext32 = [&](IrTemp t) noexcept {
    return t < s.is_sext32.size() && s.is_sext32[t] != 0U;
  };
  auto has_zext32 = [&](IrTemp t) noexcept {
    return t < s.is_zext32.size() && s.is_zext32[t] != 0U;
  };
  auto simplify_to_sext32 = [&](IrTemp src) noexcept {
    MakeUnaryInst(inst, has_sext32(src) ? IrOp::MOV : IrOp::SEXT32, src);
    return true;
  };

  switch (inst.op) {
    case IrOp::ADD:
      if (has_c2 && c2 == 0ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      if (has_c1 && c1 == 0ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src2);
        return true;
      }
      return false;

    case IrOp::SUB:
      if (has_c2 && c2 == 0ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      if (inst.src1 == inst.src2) {
        MakeConstInst(inst, 0ULL);
        return true;
      }
      return false;

    case IrOp::MUL:
      if ((has_c1 && c1 == 0ULL) || (has_c2 && c2 == 0ULL)) {
        MakeConstInst(inst, 0ULL);
        return true;
      }
      if (has_c2 && c2 == 1ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      if (has_c1 && c1 == 1ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src2);
        return true;
      }
      return false;

    case IrOp::AND:
      if ((has_c1 && c1 == 0ULL) || (has_c2 && c2 == 0ULL)) {
        MakeConstInst(inst, 0ULL);
        return true;
      }
      if ((has_c2 && c2 == ~uint64_t{0}) || inst.src1 == inst.src2) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      if (has_c1 && c1 == ~uint64_t{0}) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src2);
        return true;
      }
      return false;

    case IrOp::OR:
      if ((has_c1 && c1 == ~uint64_t{0}) || (has_c2 && c2 == ~uint64_t{0})) {
        MakeConstInst(inst, ~uint64_t{0});
        return true;
      }
      if ((has_c2 && c2 == 0ULL) || inst.src1 == inst.src2) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      if (has_c1 && c1 == 0ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src2);
        return true;
      }
      return false;

    case IrOp::XOR:
      if (has_c2 && c2 == 0ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      if (has_c1 && c1 == 0ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src2);
        return true;
      }
      if (inst.src1 == inst.src2) {
        MakeConstInst(inst, 0ULL);
        return true;
      }
      return false;

    case IrOp::SHL:
    case IrOp::SHR_U:
    case IrOp::SHR_S:
      if (has_c2 && (c2 & 63ULL) == 0ULL) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      return false;

    case IrOp::ADD_W:
      // 32-bit identity must preserve sign extension from bit 31 into [63:32].
      if (has_c2 && static_cast<uint32_t>(c2) == 0U) {
        return simplify_to_sext32(inst.src1);
      }
      if (has_c1 && static_cast<uint32_t>(c1) == 0U) {
        return simplify_to_sext32(inst.src2);
      }
      return false;

    case IrOp::SUB_W:
      if (has_c2 && static_cast<uint32_t>(c2) == 0U) {
        return simplify_to_sext32(inst.src1);
      }
      if (inst.src1 == inst.src2) {
        MakeConstInst(inst, 0ULL);
        return true;
      }
      return false;

    case IrOp::MUL_W:
      if ((has_c1 && static_cast<uint32_t>(c1) == 0U) ||
          (has_c2 && static_cast<uint32_t>(c2) == 0U)) {
        MakeConstInst(inst, 0ULL);
        return true;
      }
      if (has_c2 && static_cast<uint32_t>(c2) == 1U) {
        return simplify_to_sext32(inst.src1);
      }
      if (has_c1 && static_cast<uint32_t>(c1) == 1U) {
        return simplify_to_sext32(inst.src2);
      }
      return false;

    case IrOp::SHL_W:
    case IrOp::SHR_UW:
    case IrOp::SHR_SW:
      if (has_c2 && (c2 & 31ULL) == 0ULL) {
        return simplify_to_sext32(inst.src1);
      }
      return false;

    case IrOp::SEXT32:
      if (has_sext32(inst.src1)) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      return false;

    case IrOp::ZEXT32:
      if (has_zext32(inst.src1)) {
        MakeUnaryInst(inst, IrOp::MOV, inst.src1);
        return true;
      }
      return false;

    case IrOp::SET_COND:
      if (inst.src1 == inst.src2) {
        const CondCode cc = static_cast<CondCode>(inst.subop);
        const bool always_true = (cc == CondCode::EQ || cc == CondCode::GE || cc == CondCode::GE_U);
        MakeConstInst(inst, always_true ? 1ULL : 0ULL);
        return true;
      }
      return false;

    default:
      return false;
  }
}

// Pass 1/3: Pure-SSA copy propagation, constant folding, algebraic
// simplification, and 32-bit sign/zero-extension fact tracking.
void FoldAndSimplifyPass(IrBlock& block, IrOptScratch& s) {
  const size_t tc = block.temp_count;

  s.copy_of.resize(tc);
  for (uint16_t t = 0; t < tc; ++t) {
    s.copy_of[t] = t;
  }
  s.const_val.resize(tc);
  s.is_const.assign(tc, 0U);
  s.is_sext32.assign(tc, 0U);
  s.is_zext32.assign(tc, 0U);

  auto rewrite_src = [&](IrTemp& temp) noexcept {
    if (temp != kInvalidTemp && temp < tc) {
      temp = s.copy_of[temp];
    }
  };

  for (IrInst& inst : block.insts) {
    rewrite_src(inst.src1);
    rewrite_src(inst.src2);
    for (uint8_t i = 0; i < inst.helper_argc && i < 4U; ++i) {
      rewrite_src(inst.helper_args[i]);
    }

    const bool has_dst = inst.dst != kInvalidTemp && inst.dst < tc;

    if (inst.op == IrOp::CONST_I64 && has_dst) {
      s.is_const[inst.dst] = 1U;
      s.const_val[inst.dst] = inst.imm;
      s.is_sext32[inst.dst] = (inst.imm == Sext32(static_cast<uint32_t>(inst.imm))) ? 1U : 0U;
      s.is_zext32[inst.dst] = (inst.imm <= 0xFFFFFFFFULL) ? 1U : 0U;
      continue;
    }

    // Fold unary, binary ALU, or SetCond ops when all operands are constant or
    // simplify algebraically; repeat propagation if reduced to Mov/ConstI64.
    if (IrOpIsBinaryAlu(inst.op) || IrOpIsUnaryAlu(inst.op) || inst.op == IrOp::SET_COND) {
      const bool has_c1 = inst.src1 < tc && s.is_const[inst.src1] != 0U;
      const bool has_c2 = inst.src2 < tc && s.is_const[inst.src2] != 0U;

      if (IrOpIsUnaryAlu(inst.op) && has_c1) {
        MakeConstInst(inst, EvalIrAlu(inst.op, s.const_val[inst.src1], 0ULL));
      } else if (IrOpIsBinaryAlu(inst.op) && has_c1 && has_c2) {
        MakeConstInst(inst, EvalIrAlu(inst.op, s.const_val[inst.src1], s.const_val[inst.src2]));
      } else if (inst.op == IrOp::SET_COND && has_c1 && has_c2) {
        const uint64_t res = EvalIrCond(static_cast<CondCode>(inst.subop), s.const_val[inst.src1],
                                        s.const_val[inst.src2])
                                 ? 1ULL
                                 : 0ULL;
        MakeConstInst(inst, res);
      } else {
        (void)TryAlgebraicSimplify(inst, s);
      }
    }

    if (!has_dst) {
      continue;
    }

    if (inst.op == IrOp::CONST_I64) {
      s.is_const[inst.dst] = 1U;
      s.const_val[inst.dst] = inst.imm;
      s.is_sext32[inst.dst] = (inst.imm == Sext32(static_cast<uint32_t>(inst.imm))) ? 1U : 0U;
      s.is_zext32[inst.dst] = (inst.imm <= 0xFFFFFFFFULL) ? 1U : 0U;
    } else if (inst.op == IrOp::MOV && inst.src1 < tc) {
      s.copy_of[inst.dst] = s.copy_of[inst.src1];
      s.is_const[inst.dst] = s.is_const[inst.src1];
      s.const_val[inst.dst] = s.const_val[inst.src1];
      s.is_sext32[inst.dst] = s.is_sext32[inst.src1];
      s.is_zext32[inst.dst] = s.is_zext32[inst.src1];
    } else if (inst.op == IrOp::GUEST_LOAD) {
      switch (static_cast<MemWidth>(inst.subop)) {
        case MemWidth::I8:
        case MemWidth::I16:
        case MemWidth::I32:
          s.is_sext32[inst.dst] = 1U;
          break;
        case MemWidth::U8:
        case MemWidth::U16:
          // Narrow unsigned loads fit in `[0, 65535]`, so bit 31 and bits
          // `[63:32]` are all zero (both sign- and zero-extended).
          s.is_sext32[inst.dst] = 1U;
          s.is_zext32[inst.dst] = 1U;
          break;
        case MemWidth::U32:
          s.is_zext32[inst.dst] = 1U;
          break;
        case MemWidth::U64:
          break;
      }
    } else {
      // Independently propagate 32-bit sign-extension and zero-extension facts
      // from `kIrOpTable` so ops whose output lies in `[0, 65535]` (e.g.,
      // `ZEXT16`, `CLZ*`, `CTZ*`, `CPOP*`, `SET_COND`) set both flags while
      // `ZEXT32` sets only `is_zext32`.
      if (IrOpIsSext32(inst.op)) {
        s.is_sext32[inst.dst] = 1U;
      }
      if (IrOpIsZext32(inst.op)) {
        s.is_zext32[inst.dst] = 1U;
      }
    }
  }
}

// Unified 32-register intra-TB cache bank shared by GPR (`skip_reg0 = true`)
// and FPR (`skip_reg0 = false`). Uses O(1) 32-bit bitmasks so trap/branch
// barriers flush only dirty registers via `std::countr_zero`.
struct RegCacheBank {
  static_assert(kNumGprs == 32U && kNumFprs == 32U, "RegCacheBank bitmask assumes 32 regs");

  IrOp write_op = IrOp::WRITE_GPR;
  bool skip_reg0 = false;
  std::array<IrTemp, 32> cached{};
  std::array<Addr, 32> dirty_pc{};
  std::array<uint16_t, 32> dirty_insns{};
  uint32_t cached_mask = 0U;
  uint32_t dirty_mask = 0U;

  void FlushReg(RegIdx reg, std::vector<IrInst>& out) {
    const uint32_t bit = uint32_t{1} << reg;
    if ((dirty_mask & bit) == 0U) {
      return;
    }

    IrInst wr{};
    wr.op = write_op;
    wr.src1 = cached[reg];
    wr.subop = reg;
    wr.guest_pc = dirty_pc[reg];
    wr.insns_so_far = dirty_insns[reg];
    out.push_back(wr);
    dirty_mask &= ~bit;
  }

  void FlushDirty(std::vector<IrInst>& out) {
    uint32_t mask = dirty_mask;
    while (mask != 0U) {
      const RegIdx reg = static_cast<RegIdx>(std::countr_zero(mask));
      FlushReg(reg, out);
      mask &= (mask - 1U);
    }
  }

  void Invalidate() noexcept {
    cached_mask = 0U;
    dirty_mask = 0U;
  }

  void HandleRead(IrInst& inst, std::vector<IrInst>& out) {
    if (skip_reg0 && inst.subop == 0U) {
      MakeConstInst(inst, 0ULL);
      out.push_back(inst);
      return;
    }

    if (inst.subop >= 32U) {
      out.push_back(inst);
      return;
    }

    const uint32_t bit = uint32_t{1} << inst.subop;
    if ((cached_mask & bit) != 0U) {
      MakeUnaryInst(inst, IrOp::MOV, cached[inst.subop]);
      out.push_back(inst);
      return;
    }

    out.push_back(inst);
    cached[inst.subop] = inst.dst;
    cached_mask |= bit;
    dirty_mask &= ~bit;
  }

  void HandleWrite(const IrInst& inst) noexcept {
    if ((skip_reg0 && inst.subop == 0U) || inst.subop >= 32U) {
      return;
    }

    const uint32_t bit = uint32_t{1} << inst.subop;
    // Writing back the exact temp already resident in `CpuState` is a no-op.
    if ((cached_mask & bit) != 0U && (dirty_mask & bit) == 0U && cached[inst.subop] == inst.src1) {
      return;
    }

    cached[inst.subop] = inst.src1;
    cached_mask |= bit;
    dirty_mask |= bit;
    dirty_pc[inst.subop] = inst.guest_pc;
    dirty_insns[inst.subop] = inst.insns_so_far;
  }
};

// Pass 2: Intra-TB guest GPR & FPR read/write caching with strict trap-precision
// flush barriers before `GuestLoad`, `GuestStore`, `CallHelper`, `BranchCond`,
// and block exits, plus effect-aware cache invalidation after `CallHelper`.
void CoalesceGprsAndInsertBarriers(IrBlock& block, IrOptScratch& s) {
  const size_t n = block.insts.size();
  FindBranchTargets(block, s.branch_targets);

  RegCacheBank gpr_bank{IrOp::WRITE_GPR, /*skip_reg0=*/true};
  RegCacheBank fpr_bank{IrOp::WRITE_FPR, /*skip_reg0=*/false};

  // `cpu.pc_page_base` is constant across a TB; CSE repeated reads within each
  // straight-line segment so `AUIPC`/`JAL`/traps share one `[x19, #off]` load.
  IrTemp cached_pc_page_base = kInvalidTemp;

  s.out_insts.clear();
  if (s.out_insts.capacity() < n) {
    s.out_insts.reserve(n);
  }
  s.old_to_new.resize(n + 1U);

  auto flush_dirty = [&]() {
    gpr_bank.FlushDirty(s.out_insts);
    fpr_bank.FlushDirty(s.out_insts);
  };

  auto invalidate_all = [&]() noexcept {
    gpr_bank.Invalidate();
    fpr_bank.Invalidate();
    cached_pc_page_base = kInvalidTemp;
  };

  for (size_t i = 0; i < n; ++i) {
    // At any branch-target label, flush fallthrough writes BEFORE the label and
    // reset register caches so the taken control-flow path sees a clean slate.
    if (s.branch_targets[i] != 0U) {
      flush_dirty();
      invalidate_all();
    }

    s.old_to_new[i] = s.out_insts.size();
    IrInst inst = block.insts[i];

    switch (inst.op) {
      case IrOp::READ_GPR:
        gpr_bank.HandleRead(inst, s.out_insts);
        break;

      case IrOp::WRITE_GPR:
        gpr_bank.HandleWrite(inst);
        break;

      case IrOp::READ_FPR:
        fpr_bank.HandleRead(inst, s.out_insts);
        break;

      case IrOp::WRITE_FPR:
        fpr_bank.HandleWrite(inst);
        break;

      case IrOp::READ_PC_PAGE_BASE:
        if (cached_pc_page_base != kInvalidTemp) {
          MakeUnaryInst(inst, IrOp::MOV, cached_pc_page_base);
          s.out_insts.push_back(inst);
        } else {
          s.out_insts.push_back(inst);
          cached_pc_page_base = inst.dst;
        }
        break;

      case IrOp::CALL_HELPER:
        // Always flush dirty architectural state before a C helper call so any
        // trap or helper inspection sees exact state. After the call, preserve
        // the read-only GPR cache when the helper promises `PRESERVES_GPR`
        // (e.g., SoftFloat FP helpers), while always invalidating FPRs.
        // Handled explicitly before the `IrOpIsGprBarrier` fallback so
        // `PRESERVES_GPR` keeps the read-only GPR cache warm.
        flush_dirty();
        s.out_insts.push_back(inst);
        if (static_cast<CallHelperEffect>(inst.subop) == CallHelperEffect::PRESERVES_GPR) {
          fpr_bank.Invalidate();
        } else {
          gpr_bank.Invalidate();
          fpr_bank.Invalidate();
        }
        break;

      default:
        if (IrOpIsMemSlow(inst.op)) {
          // Flush all modified GPRs/FPRs before potentially trapping memory ops;
          // cached read values remain valid if no trap occurs.
          flush_dirty();
          s.out_insts.push_back(inst);
        } else if (IrOpIsGprBarrier(inst.op)) {
          // Control-flow and TB-exit barriers (`BRANCH_COND`, `EXIT_*`) flush
          // dirty state and invalidate all cached guest registers.
          flush_dirty();
          invalidate_all();
          s.out_insts.push_back(inst);
        } else {
          s.out_insts.push_back(inst);
        }
        break;
    }
  }
  s.old_to_new[n] = s.out_insts.size();

  for (IrInst& inst : s.out_insts) {
    if (inst.op == IrOp::BRANCH_COND && inst.imm <= n) {
      inst.imm = s.old_to_new[static_cast<size_t>(inst.imm)];
    }
  }

  block.insts.swap(s.out_insts);
}

// Pass 4: Pure-SSA backward dead code elimination (preserving all side-effecting
// ops) followed by dense virtual temporary compaction.
void EliminateDeadCodeAndCompactTemps(IrBlock& block, IrOptScratch& s) {
  const size_t n = block.insts.size();
  const size_t tc = block.temp_count;

  s.keep.assign(n, 0U);
  s.live_temp.assign(tc, 0U);

  auto mark_live = [&](IrTemp temp) noexcept {
    if (temp != kInvalidTemp && temp < tc) {
      s.live_temp[temp] = 1U;
    }
  };

  for (size_t idx = n; idx-- > 0;) {
    const IrInst& inst = block.insts[idx];
    const bool dst_live =
        (inst.dst != kInvalidTemp && inst.dst < tc && s.live_temp[inst.dst] != 0U);
    if (!IrOpHasSideEffects(inst.op) && !dst_live) {
      continue;
    }

    s.keep[idx] = 1U;
    if (inst.dst != kInvalidTemp && inst.dst < tc) {
      s.live_temp[inst.dst] = 0U;
    }

    ForEachIrUse(inst, mark_live);
  }

  // Compute old -> compacted instruction index mapping so `BranchCond` targets
  // land on the first surviving instruction at or after their original target.
  s.old_to_new.resize(n + 1U);
  size_t write_pos = 0U;
  for (size_t i = 0; i < n; ++i) {
    s.old_to_new[i] = write_pos;
    if (s.keep[i] != 0U) {
      ++write_pos;
    }
  }
  s.old_to_new[n] = write_pos;

  s.out_insts.clear();
  if (s.out_insts.capacity() < write_pos) {
    s.out_insts.reserve(write_pos);
  }
  for (size_t i = 0; i < n; ++i) {
    if (s.keep[i] == 0U) {
      continue;
    }
    IrInst inst = block.insts[i];
    if (inst.op == IrOp::BRANCH_COND && inst.imm <= n) {
      inst.imm = s.old_to_new[static_cast<size_t>(inst.imm)];
    }
    s.out_insts.push_back(inst);
  }

  // Compact surviving `IrTemp` IDs into dense `[0..next_temp - 1]`.
  s.temp_remap.assign(tc, kInvalidTemp);
  uint16_t next_temp = 0U;
  auto map_temp = [&](IrTemp& temp) noexcept {
    if (temp != kInvalidTemp && temp < tc) {
      if (s.temp_remap[temp] == kInvalidTemp) {
        s.temp_remap[temp] = next_temp++;
      }
      temp = s.temp_remap[temp];
    }
  };

  for (IrInst& inst : s.out_insts) {
    map_temp(inst.src1);
    map_temp(inst.src2);
    for (uint8_t a = 0; a < inst.helper_argc && a < 4U; ++a) {
      map_temp(inst.helper_args[a]);
    }
    map_temp(inst.dst);
  }

  block.insts.swap(s.out_insts);
  block.temp_count = next_temp;
}

}  // namespace

void OptimizeIr(IrBlock& block, IrOptScratch& scratch) {
  if (block.insts.empty()) {
    return;
  }

  FoldAndSimplifyPass(block, scratch);
  CoalesceGprsAndInsertBarriers(block, scratch);
  FoldAndSimplifyPass(block, scratch);
  EliminateDeadCodeAndCompactTemps(block, scratch);
}

void OptimizeIr(IrBlock& block) {
  IrOptScratch scratch{};
  OptimizeIr(block, scratch);
}

}  // namespace prism
