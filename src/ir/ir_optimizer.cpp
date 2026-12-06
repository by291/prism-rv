// =============================================================================
// ir/ir_optimizer.cpp — Intra-TB Flat IR Optimizer Implementation
// =============================================================================

#include "ir/ir_optimizer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism {

namespace {

// Counts how many times each `IrTemp` is assigned so copy/constant propagation
// operates strictly on SSA (single-definition) temporaries. Returns `true` iff
// every defined temporary has `def_count <= 1` (pure SSA block).
bool CountTempDefs(const IrBlock& block, std::vector<uint32_t>& defs) {
  defs.assign(block.temp_count, 0U);
  bool all_ssa = true;
  for (const IrInst& inst : block.insts) {
    if (inst.dst != kInvalidTemp && inst.dst < block.temp_count) {
      if (++defs[inst.dst] > 1U) {
        all_ssa = false;
      }
    }
  }
  return all_ssa;
}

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

// Pass 1/3: Copy propagation, constant folding, and algebraic simplification.
// Returns `true` iff the block is pure SSA (`def_count[t] <= 1` for all `t`).
bool FoldAndSimplifyPass(IrBlock& block, IrOptScratch& s) {
  const bool all_ssa = CountTempDefs(block, s.def_count);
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
    if (temp != kInvalidTemp && temp < tc && s.def_count[temp] == 1U) {
      temp = s.copy_of[temp];
    }
  };

  for (IrInst& inst : block.insts) {
    rewrite_src(inst.src1);
    rewrite_src(inst.src2);
    for (uint8_t i = 0; i < inst.helper_argc && i < 4U; ++i) {
      rewrite_src(inst.helper_args[i]);
    }

    const bool is_ssa = inst.dst != kInvalidTemp && inst.dst < tc && s.def_count[inst.dst] == 1U;

    if (inst.op == IrOp::CONST_I64 && is_ssa) {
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

    if (!is_ssa) {
      continue;
    }

    if (inst.op == IrOp::CONST_I64) {
      s.is_const[inst.dst] = 1U;
      s.const_val[inst.dst] = inst.imm;
      s.is_sext32[inst.dst] = (inst.imm == Sext32(static_cast<uint32_t>(inst.imm))) ? 1U : 0U;
      s.is_zext32[inst.dst] = (inst.imm <= 0xFFFFFFFFULL) ? 1U : 0U;
    } else if (inst.op == IrOp::MOV && inst.src1 < tc && s.def_count[inst.src1] == 1U) {
      s.copy_of[inst.dst] = s.copy_of[inst.src1];
      s.is_const[inst.dst] = s.is_const[inst.src1];
      s.const_val[inst.dst] = s.const_val[inst.src1];
      s.is_sext32[inst.dst] = s.is_sext32[inst.src1];
      s.is_zext32[inst.dst] = s.is_zext32[inst.src1];
    } else if ((inst.op >= IrOp::ADD_W && inst.op <= IrOp::SHR_SW) || inst.op == IrOp::SEXT32) {
      s.is_sext32[inst.dst] = 1U;
    } else if (inst.op == IrOp::ZEXT32) {
      s.is_zext32[inst.dst] = 1U;
    }
  }

  return all_ssa;
}

// Pass 2: Intra-TB guest GPR & FPR read/write caching with strict trap-precision
// flush barriers before `GuestLoad`, `GuestStore`, `CallHelper`, `BranchCond`,
// and block exits, plus cache invalidation after `CallHelper`.
// Uses 32-bit bitmasks (`cached_*_mask`, `dirty_*_mask`) so barriers flush ONLY
// dirty registers via `std::countr_zero` instead of scanning all 63 slots.
void CoalesceGprsAndInsertBarriers(IrBlock& block, IrOptScratch& s, bool all_ssa) {
  const size_t n = block.insts.size();
  FindBranchTargets(block, s.branch_targets);

  std::array<IrTemp, kNumGprs> cached_gpr{};
  std::array<Addr, kNumGprs> dirty_gpr_pc{};
  std::array<uint16_t, kNumGprs> dirty_gpr_insns{};
  uint32_t cached_gpr_mask = 0U;
  uint32_t dirty_gpr_mask = 0U;

  std::array<IrTemp, kNumFprs> cached_fpr{};
  std::array<Addr, kNumFprs> dirty_fpr_pc{};
  std::array<uint16_t, kNumFprs> dirty_fpr_insns{};
  uint32_t cached_fpr_mask = 0U;
  uint32_t dirty_fpr_mask = 0U;

  // `cpu.pc_page_base` is constant across a TB; CSE repeated reads within each
  // straight-line segment so `AUIPC`/`JAL`/traps share one `[x19, #off]` load.
  IrTemp cached_pc_page_base = kInvalidTemp;

  s.out_insts.clear();
  if (s.out_insts.capacity() < n) {
    s.out_insts.reserve(n);
  }
  s.old_to_new.resize(n + 1U);

  auto flush_gpr = [&](RegIdx reg) {
    const uint32_t bit = uint32_t{1} << reg;
    if ((dirty_gpr_mask & bit) == 0U) {
      return;
    }
    IrInst wr{};
    wr.op = IrOp::WRITE_GPR;
    wr.src1 = cached_gpr[reg];
    wr.subop = reg;
    wr.guest_pc = dirty_gpr_pc[reg];
    wr.insns_so_far = dirty_gpr_insns[reg];
    s.out_insts.push_back(wr);
    dirty_gpr_mask &= ~bit;
  };

  auto flush_fpr = [&](RegIdx reg) {
    const uint32_t bit = uint32_t{1} << reg;
    if ((dirty_fpr_mask & bit) == 0U) {
      return;
    }
    IrInst wr{};
    wr.op = IrOp::WRITE_FPR;
    wr.src1 = cached_fpr[reg];
    wr.subop = reg;
    wr.guest_pc = dirty_fpr_pc[reg];
    wr.insns_so_far = dirty_fpr_insns[reg];
    s.out_insts.push_back(wr);
    dirty_fpr_mask &= ~bit;
  };

  auto flush_dirty = [&]() {
    uint32_t gmask = dirty_gpr_mask;
    while (gmask != 0U) {
      const RegIdx reg = static_cast<RegIdx>(std::countr_zero(gmask));
      flush_gpr(reg);
      gmask &= (gmask - 1U);
    }

    uint32_t fmask = dirty_fpr_mask;
    while (fmask != 0U) {
      const RegIdx reg = static_cast<RegIdx>(std::countr_zero(fmask));
      flush_fpr(reg);
      fmask &= (fmask - 1U);
    }
  };

  auto invalidate_cache = [&]() noexcept {
    cached_gpr_mask = 0U;
    dirty_gpr_mask = 0U;
    cached_fpr_mask = 0U;
    dirty_fpr_mask = 0U;
    cached_pc_page_base = kInvalidTemp;
  };

  // Only needed for hand-built non-SSA blocks where an `IrTemp` is redefined;
  // Translator-generated blocks are pure SSA (`all_ssa == true`) and skip this.
  auto flush_and_invalidate_temp = [&](IrTemp temp) {
    if (temp == kInvalidTemp) {
      return;
    }

    uint32_t gmask = cached_gpr_mask;
    while (gmask != 0U) {
      const RegIdx reg = static_cast<RegIdx>(std::countr_zero(gmask));
      if (cached_gpr[reg] == temp) {
        flush_gpr(reg);
        cached_gpr_mask &= ~(uint32_t{1} << reg);
      }
      gmask &= (gmask - 1U);
    }

    uint32_t fmask = cached_fpr_mask;
    while (fmask != 0U) {
      const RegIdx reg = static_cast<RegIdx>(std::countr_zero(fmask));
      if (cached_fpr[reg] == temp) {
        flush_fpr(reg);
        cached_fpr_mask &= ~(uint32_t{1} << reg);
      }
      fmask &= (fmask - 1U);
    }
    if (cached_pc_page_base == temp) {
      cached_pc_page_base = kInvalidTemp;
    }
  };

  for (size_t i = 0; i < n; ++i) {
    // At any branch-target label, flush fallthrough writes BEFORE the label and
    // reset the register caches so the taken control-flow path observes a clean slate.
    if (s.branch_targets[i] != 0U) {
      flush_dirty();
      invalidate_cache();
    }

    s.old_to_new[i] = s.out_insts.size();
    IrInst inst = block.insts[i];
    if (!all_ssa &&
        ((cached_gpr_mask | cached_fpr_mask) != 0U || cached_pc_page_base != kInvalidTemp)) {
      flush_and_invalidate_temp(inst.dst);
    }

    switch (inst.op) {
      case IrOp::READ_GPR:
        if (inst.subop == 0U) {
          MakeConstInst(inst, 0ULL);
          s.out_insts.push_back(inst);
        } else if (inst.subop < kNumGprs) {
          const uint32_t bit = uint32_t{1} << inst.subop;
          if ((cached_gpr_mask & bit) != 0U) {
            MakeUnaryInst(inst, IrOp::MOV, cached_gpr[inst.subop]);
            s.out_insts.push_back(inst);
          } else {
            s.out_insts.push_back(inst);
            cached_gpr[inst.subop] = inst.dst;
            cached_gpr_mask |= bit;
            dirty_gpr_mask &= ~bit;
          }
        } else {
          s.out_insts.push_back(inst);
        }
        break;

      case IrOp::WRITE_GPR:
        if (inst.subop == 0U || inst.subop >= kNumGprs) {
          break;
        }
        {
          const uint32_t bit = uint32_t{1} << inst.subop;
          // Writing back the exact temp already resident in `cpu.gpr[reg]` is a no-op.
          if ((cached_gpr_mask & bit) != 0U && (dirty_gpr_mask & bit) == 0U &&
              cached_gpr[inst.subop] == inst.src1) {
            break;
          }
          cached_gpr[inst.subop] = inst.src1;
          cached_gpr_mask |= bit;
          dirty_gpr_mask |= bit;
          dirty_gpr_pc[inst.subop] = inst.guest_pc;
          dirty_gpr_insns[inst.subop] = inst.insns_so_far;
        }
        break;

      case IrOp::READ_FPR:
        if (inst.subop < kNumFprs) {
          const uint32_t bit = uint32_t{1} << inst.subop;
          if ((cached_fpr_mask & bit) != 0U) {
            MakeUnaryInst(inst, IrOp::MOV, cached_fpr[inst.subop]);
            s.out_insts.push_back(inst);
          } else {
            s.out_insts.push_back(inst);
            cached_fpr[inst.subop] = inst.dst;
            cached_fpr_mask |= bit;
            dirty_fpr_mask &= ~bit;
          }
        } else {
          s.out_insts.push_back(inst);
        }
        break;

      case IrOp::WRITE_FPR:
        if (inst.subop >= kNumFprs) {
          break;
        }
        {
          const uint32_t bit = uint32_t{1} << inst.subop;
          // Writing back the exact temp already resident in `cpu.fpr[reg]` is a no-op.
          if ((cached_fpr_mask & bit) != 0U && (dirty_fpr_mask & bit) == 0U &&
              cached_fpr[inst.subop] == inst.src1) {
            break;
          }
          cached_fpr[inst.subop] = inst.src1;
          cached_fpr_mask |= bit;
          dirty_fpr_mask |= bit;
          dirty_fpr_pc[inst.subop] = inst.guest_pc;
          dirty_fpr_insns[inst.subop] = inst.insns_so_far;
        }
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

      case IrOp::GUEST_LOAD:
      case IrOp::GUEST_STORE:
        // Flush all modified GPRs/FPRs before potentially trapping memory ops;
        // cached read values remain valid if no trap occurs.
        flush_dirty();
        s.out_insts.push_back(inst);
        break;

      case IrOp::CALL_HELPER:
        // Helpers can both inspect and mutate arbitrary `CpuState::{gpr,fpr}` slots.
        flush_dirty();
        s.out_insts.push_back(inst);
        invalidate_cache();
        break;

      case IrOp::BRANCH_COND:
      case IrOp::EXIT_DIRECT:
      case IrOp::EXIT_INDIRECT:
      case IrOp::EXIT_TRAP:
        flush_dirty();
        invalidate_cache();
        s.out_insts.push_back(inst);
        break;

      default:
        s.out_insts.push_back(inst);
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

// Pass 4: Backward dead code elimination (preserving all side-effecting ops)
// followed by dense virtual temporary compaction.
void EliminateDeadCodeAndCompactTemps(IrBlock& block, IrOptScratch& s) {
  const size_t n = block.insts.size();
  const size_t tc = block.temp_count;
  (void)CountTempDefs(block, s.def_count);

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
    if (inst.dst != kInvalidTemp && inst.dst < tc && s.def_count[inst.dst] == 1U) {
      s.live_temp[inst.dst] = 0U;
    }

    mark_live(inst.src1);
    mark_live(inst.src2);
    for (uint8_t a = 0; a < inst.helper_argc && a < 4U; ++a) {
      mark_live(inst.helper_args[a]);
    }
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

  const bool all_ssa = FoldAndSimplifyPass(block, scratch);
  CoalesceGprsAndInsertBarriers(block, scratch, all_ssa);
  (void)FoldAndSimplifyPass(block, scratch);
  EliminateDeadCodeAndCompactTemps(block, scratch);
}

void OptimizeIr(IrBlock& block) {
  IrOptScratch scratch{};
  OptimizeIr(block, scratch);
}

}  // namespace prism
