// =============================================================================
// jit/reg_alloc.cpp — Target-Agnostic Linear-Scan Register Allocator
// =============================================================================
//
// Implements Poletto & Sarkar linear-scan register allocation with:
//   - Dead-destination omission (`read_count == 0` -> `TempLocation::IsUnused()`).
//   - Folding & fusion-aware liveness via `RegAllocHints` and
//     `ForEachEffectiveUse` (skipping elided `SHL`, extending fused `f.scaled`
//     to `i + 1`, skipping per-instruction folded immediate reads & spurious
//     shift-count `RCX` clobbers).
//   - Half-open `[start, end)` expiration with `early_clobber_dst` protection.
//   - Per-op `clobber_mask` exclusion and `fixed_dst` / `tie_dst_to_src1` (with
//     `commutative_2addr` fallback to dying `src2`) / `fixed_src*` hints.
//   - Two-tier caller-saved-first victim selection for `!crosses_call` temps
//     to protect scarce callee-saved registers while keeping farthest-end order.
//   - Hot (`CALL_HELPER`) vs cold (`GUEST_LOAD`/`GUEST_STORE`) call-site
//     separation with exact per-instruction `mem_slow_live_caller_masks`.
// =============================================================================

#include "jit/reg_alloc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ir/ir_op.hpp"

namespace prism {

namespace {

using LiveInterval = RegAllocScratch::LiveInterval;
using ClobberSite = RegAllocScratch::ClobberSite;
using ActiveEntry = RegAllocScratch::ActiveEntry;
using IntervalAssignment = RegAllocScratch::IntervalAssignment;

constexpr size_t kNoIntervalIdx = ~size_t{0};

constexpr bool IsShiftOp(IrOp op) noexcept {
  return op == IrOp::SHL || op == IrOp::SHR_U || op == IrOp::SHR_S || op == IrOp::SHL_W ||
         op == IrOp::SHR_UW || op == IrOp::SHR_SW || op == IrOp::ROL || op == IrOp::ROR ||
         op == IrOp::ROL_W || op == IrOp::ROR_W;
}

constexpr uint64_t PhysRegBit(PhysReg reg) noexcept {
  return (reg < 64U) ? (uint64_t{1} << reg) : 0ULL;
}

constexpr bool IsRegForbidden(uint64_t forbidden_mask, PhysReg reg) noexcept {
  return (forbidden_mask & PhysRegBit(reg)) != 0ULL;
}

// Computes live intervals, hot call crossings, cold memory-slow sites, per-op
// clobber exclusions, and fixed-register hints for all non-elided live temps.
void BuildLiveIntervals(const IrBlock& block, const TargetRegInfo& target,
                        const RegAllocHints& hints, RegAllocScratch& s) {
  s.intervals.clear();
  s.call_sites.clear();
  s.mem_slow_sites.clear();
  s.clobber_sites.clear();

  if (block.temp_count == 0U || block.insts.empty()) {
    return;
  }

  s.per_temp.resize(block.temp_count);
  s.referenced.assign(block.temp_count, 0U);
  s.read_counts.assign(block.temp_count, 0U);
  s.temp_pref_hint.assign(block.temp_count, kNoPhysReg);
  s.temp_to_interval.assign(block.temp_count, kNoIntervalIdx);

  auto is_elided_temp = [&](IrTemp temp) noexcept -> bool {
    return temp < hints.elided_temps.size() && hints.elided_temps[temp] != 0U;
  };
  auto is_elided_shl = [&](size_t idx) noexcept -> bool {
    return idx < hints.elided_shl.size() && hints.elided_shl[idx] != 0U;
  };
  auto has_shifted_add = [&](size_t idx) noexcept -> bool {
    return idx < hints.shifted_add.size() && hints.shifted_add[idx].shift != 0U;
  };

  auto touch = [&](IrTemp temp, size_t idx) noexcept {
    if (temp == kInvalidTemp || temp >= block.temp_count || is_elided_temp(temp)) {
      return;
    }

    if (s.referenced[temp] == 0U) {
      s.referenced[temp] = 1U;
      s.per_temp[temp] = LiveInterval{temp, idx, idx, false, 0ULL, kNoPhysReg};
    } else {
      LiveInterval& iv = s.per_temp[temp];
      iv.start = std::min(iv.start, idx);
      iv.end = std::max(iv.end, idx);
    }
  };

  auto record_pref = [&](IrTemp temp, PhysReg pref) noexcept {
    if (temp != kInvalidTemp && temp < block.temp_count && pref != kNoPhysReg &&
        s.temp_pref_hint[temp] == kNoPhysReg) {
      s.temp_pref_hint[temp] = pref;
    }
  };

  // Pass 1: collect read counts, def/use spans, call/slow-mem sites, clobber
  // sites, and fixed-register preference hints in one linear scan over `block`.
  const size_t inst_count = block.insts.size();
  for (size_t i = 0; i < inst_count; ++i) {
    // An elided `SHL(x, 1..3)` fused into `shifted_add[i + 1]` emits zero
    // machine instructions: skip it completely so its phantom destination
    // (`shl.dst`) stays `TempLocation::IsUnused()`, `x` (`f.scaled`) is
    // extended to `i + 1` via `ForEachEffectiveUse`, and no `RCX` clobber or
    // `fixed_src2` hint is recorded.
    if (is_elided_shl(i)) {
      continue;
    }

    const IrInst& inst = block.insts[i];
    const OpRegConstraint& constraint = target.op_constraints[static_cast<size_t>(inst.op)];

    if (inst.op == IrOp::CALL_HELPER) {
      s.call_sites.push_back(i);
    } else if (inst.op == IrOp::GUEST_LOAD || inst.op == IrOp::GUEST_STORE ||
               inst.op == IrOp::CBO_ZERO) {
      if (target.preserve_caller_saved_in_mem_slow_stub) {
        s.mem_slow_sites.push_back(i);
      } else {
        s.call_sites.push_back(i);
      }
    }

    const FoldSlot fold = (i < hints.fold_slot.size()) ? hints.fold_slot[i] : FoldSlot::NONE;

    // Immediate shifts whose shift count (`src2`) is folded at this instruction
    // (`fold == FoldSlot::SRC2`) or globally elided emit an immediate shift
    // without touching `CL`/`RCX` on x86_64, so skip recording a clobber even
    // when a shared constant is still materialized for another instruction.
    const bool skip_shift_clobber =
        IsShiftOp(inst.op) &&
        (fold == FoldSlot::SRC2 || (inst.src2 != kInvalidTemp && is_elided_temp(inst.src2)));
    if (constraint.clobber_mask != 0ULL && !skip_shift_clobber) {
      s.clobber_sites.push_back(ClobberSite{i, constraint.clobber_mask});
    }

    ForEachEffectiveUse(inst, i, hints, [&](IrTemp src) {
      if (src < block.temp_count) {
        ++s.read_counts[src];
        touch(src, i);
      }
    });

    if (inst.dst != kInvalidTemp && inst.dst < block.temp_count && !is_elided_temp(inst.dst)) {
      touch(inst.dst, i);
      record_pref(inst.dst, constraint.fixed_dst);
    }

    if (!has_shifted_add(i)) {
      if (constraint.fixed_src1 != kNoPhysReg && fold != FoldSlot::SRC1 &&
          inst.src1 != kInvalidTemp && !is_elided_temp(inst.src1)) {
        record_pref(inst.src1, constraint.fixed_src1);
      }
      if (constraint.fixed_src2 != kNoPhysReg && !skip_shift_clobber && fold != FoldSlot::SRC2 &&
          inst.src2 != kInvalidTemp && !is_elided_temp(inst.src2)) {
        record_pref(inst.src2, constraint.fixed_src2);
      }
    }
  }

  if (s.intervals.capacity() < block.temp_count) {
    s.intervals.reserve(block.temp_count);
  }

  // Pass 2: materialize intervals ONLY for temps that are actually read at
  // least once (`read_counts[t] > 0`); never-read dead destinations remain
  // `TempLocation::IsUnused()` and steal zero registers.
  for (IrTemp t = 0; t < block.temp_count; ++t) {
    if (s.referenced[t] == 0U || s.read_counts[t] == 0U) {
      continue;
    }

    LiveInterval iv = s.per_temp[t];
    iv.preferred_reg = s.temp_pref_hint[t];

    // Strictly `start < c < end`: values defined AT `c` (written after `c`
    // returns) or consumed AT `c` and never read later do not cross `c`.
    if (iv.start < iv.end) {
      if (!s.call_sites.empty()) {
        const auto it = std::lower_bound(s.call_sites.begin(), s.call_sites.end(), iv.start + 1U);
        iv.crosses_call = (it != s.call_sites.end() && *it < iv.end);
      }

      if (!s.clobber_sites.empty()) {
        const auto it = std::lower_bound(
            s.clobber_sites.begin(), s.clobber_sites.end(), iv.start + 1U,
            [](const ClobberSite& site, size_t target_idx) { return site.idx < target_idx; });
        for (auto cur = it; cur != s.clobber_sites.end() && cur->idx < iv.end; ++cur) {
          iv.forbidden_reg_mask |= cur->mask;
        }
      }
    }

    if (iv.preferred_reg != kNoPhysReg && IsRegForbidden(iv.forbidden_reg_mask, iv.preferred_reg)) {
      iv.preferred_reg = kNoPhysReg;
    }

    s.intervals.push_back(iv);
  }

  std::sort(s.intervals.begin(), s.intervals.end(),
            [](const LiveInterval& a, const LiveInterval& b) {
              if (a.start != b.start) {
                return a.start < b.start;
              }
              if (a.end != b.end) {
                return a.end < b.end;
              }
              return a.temp < b.temp;
            });

  for (size_t i = 0; i < s.intervals.size(); ++i) {
    s.temp_to_interval[s.intervals[i].temp] = i;
  }
}

// Encapsulates free-register tracking and Poletto & Sarkar active-list state
// backed by caller-owned `RegAllocScratch` vectors.
class LinearScanState {
 public:
  LinearScanState(const TargetRegInfo& target, RegAllocScratch& scratch)
      : target_(target),
        caller_in_use_(scratch.caller_in_use),
        callee_in_use_(scratch.callee_in_use),
        active_(scratch.active) {
    caller_in_use_.assign(target.caller_saved.size(), 0U);
    callee_in_use_.assign(target.callee_saved.size(), 0U);
    active_.clear();
  }

  void ExpireOldIntervals(size_t current_start) {
    // Half-open `[start, end)` expiration: any interval from an earlier
    // instruction (`entry.start < current_start`) whose last read is at or
    // before `current_start` (`entry.end <= current_start`) expires now so
    // `inst.dst` may reuse a dying source register. Guarding `entry.start <
    // current_start` prevents two temps starting at the same index from
    // expiring each other.
    size_t write = 0;
    for (size_t i = 0; i < active_.size(); ++i) {
      const ActiveEntry& entry = active_[i];
      if (entry.end <= current_start && entry.start < current_start) {
        ReleaseSlot(entry);
      } else {
        if (write != i) {
          active_[write] = entry;
        }
        ++write;
      }
    }
    active_.resize(write);
  }

  bool TryAllocateFree(bool crosses_call, uint64_t forbidden_mask, PhysReg preferred_reg,
                       PhysReg secondary_preferred_reg, size_t interval_idx, size_t start,
                       size_t end, IntervalAssignment& out) {
    // Attempt primary preference (fixed-reg hint) first, then secondary
    // preference (2-address `tie_dst_to_src1` coalescing fallback when the
    // primary fixed-reg hint is currently occupied).
    for (PhysReg pref : {preferred_reg, secondary_preferred_reg}) {
      if (pref == kNoPhysReg || IsRegForbidden(forbidden_mask, pref)) {
        continue;
      }
      if (crosses_call) {
        if (TryTakeSpecific(/*use_callee=*/true, pref, interval_idx, start, end, out)) {
          return true;
        }
      } else {
        if (TryTakeSpecific(/*use_callee=*/false, pref, interval_idx, start, end, out)) {
          return true;
        }
        if (TryTakeSpecific(/*use_callee=*/true, pref, interval_idx, start, end, out)) {
          return true;
        }
      }
    }

    // Call-crossing temporaries MUST NOT use `caller_saved` registers.
    if (crosses_call) {
      return TryTakeFromPool(/*use_callee=*/true, forbidden_mask, interval_idx, start, end, out);
    }

    // Short-lived temporaries prefer `caller_saved` first to preserve scarce
    // `callee_saved` registers for call-crossing temporaries.
    if (TryTakeFromPool(/*use_callee=*/false, forbidden_mask, interval_idx, start, end, out)) {
      return true;
    }
    return TryTakeFromPool(/*use_callee=*/true, forbidden_mask, interval_idx, start, end, out);
  }

  void SpillOrEvict(const LiveInterval& current, uint64_t effective_forbidden, size_t current_idx,
                    std::vector<IntervalAssignment>& assignments) {
    const auto victim_it =
        FindEvictionVictim(current.crosses_call, effective_forbidden, current.end);
    if (victim_it == active_.end() || victim_it->end <= current.end) {
      assignments[current_idx] = IntervalAssignment{.is_spilled = true};
      return;
    }

    // Evict the active victim (whose interval ends strictly later and whose
    // register is legal for `current`) and hand its register directly to `current`.
    const ActiveEntry evicted = *victim_it;
    active_.erase(victim_it);

    assignments[evicted.interval_idx] = IntervalAssignment{.is_spilled = true};
    assignments[current_idx] = IntervalAssignment{
        .is_spilled = false,
        .reg = evicted.reg,
        .is_callee_pool = evicted.is_callee_pool,
    };
    InsertActive(ActiveEntry{
        .interval_idx = current_idx,
        .reg = evicted.reg,
        .is_callee_pool = evicted.is_callee_pool,
        .pool_slot = evicted.pool_slot,
        .start = current.start,
        .end = current.end,
    });
  }

 private:
  bool TryTakeSpecific(bool use_callee, PhysReg target_reg, size_t interval_idx, size_t start,
                       size_t end, IntervalAssignment& out) {
    if (reg_in_use_[target_reg] != 0U) {
      return false;
    }

    const std::vector<PhysReg>& pool = use_callee ? target_.callee_saved : target_.caller_saved;
    std::vector<uint8_t>& in_use = use_callee ? callee_in_use_ : caller_in_use_;
    for (size_t slot = 0; slot < pool.size(); ++slot) {
      if (pool[slot] == target_reg && in_use[slot] == 0U) {
        in_use[slot] = 1U;
        reg_in_use_[target_reg] = 1U;
        out = IntervalAssignment{
            .is_spilled = false,
            .reg = target_reg,
            .is_callee_pool = use_callee,
        };
        InsertActive(ActiveEntry{
            .interval_idx = interval_idx,
            .reg = target_reg,
            .is_callee_pool = use_callee,
            .pool_slot = slot,
            .start = start,
            .end = end,
        });
        return true;
      }
    }
    return false;
  }

  bool TryTakeFromPool(bool use_callee, uint64_t forbidden_mask, size_t interval_idx, size_t start,
                       size_t end, IntervalAssignment& out) {
    const std::vector<PhysReg>& pool = use_callee ? target_.callee_saved : target_.caller_saved;
    std::vector<uint8_t>& in_use = use_callee ? callee_in_use_ : caller_in_use_;
    for (size_t slot = 0; slot < pool.size(); ++slot) {
      const PhysReg reg = pool[slot];
      if (in_use[slot] == 0U && reg != kNoPhysReg && reg_in_use_[reg] == 0U &&
          !IsRegForbidden(forbidden_mask, reg)) {
        in_use[slot] = 1U;
        reg_in_use_[reg] = 1U;
        out = IntervalAssignment{
            .is_spilled = false,
            .reg = reg,
            .is_callee_pool = use_callee,
        };
        InsertActive(ActiveEntry{
            .interval_idx = interval_idx,
            .reg = reg,
            .is_callee_pool = use_callee,
            .pool_slot = slot,
            .start = start,
            .end = end,
        });
        return true;
      }
    }
    return false;
  }

  void ReleaseSlot(const ActiveEntry& entry) {
    std::vector<uint8_t>& in_use = entry.is_callee_pool ? callee_in_use_ : caller_in_use_;
    if (entry.pool_slot < in_use.size()) {
      in_use[entry.pool_slot] = 0U;
    }
    if (entry.reg != kNoPhysReg) {
      reg_in_use_[entry.reg] = 0U;
    }
  }

  void InsertActive(const ActiveEntry& entry) {
    const auto pos = std::lower_bound(active_.begin(), active_.end(), entry,
                                      [](const ActiveEntry& a, const ActiveEntry& b) {
                                        if (a.end != b.end) {
                                          return a.end < b.end;
                                        }
                                        // Keep caller-saved entries after callee-saved
                                        // entries on equal `end` so non-call-crossing
                                        // evictions prefer taking a caller-saved reg.
                                        if (a.is_callee_pool != b.is_callee_pool) {
                                          return a.is_callee_pool;
                                        }
                                        return a.interval_idx < b.interval_idx;
                                      });
    active_.insert(pos, entry);
  }

  std::vector<ActiveEntry>::iterator FindEvictionVictim(bool require_callee_pool,
                                                        uint64_t forbidden_mask,
                                                        size_t current_end) {
    if (require_callee_pool) {
      for (auto it = active_.end(); it != active_.begin();) {
        --it;
        if (it->end <= current_end) {
          break;
        }
        if (!it->is_callee_pool || IsRegForbidden(forbidden_mask, it->reg)) {
          continue;
        }
        return it;
      }
      return active_.end();
    }

    // Two-tier pool preference for `!crosses_call` temporaries: prefer the
    // furthest-ending eligible `caller_saved` victim (`end > current_end`) so
    // short non-call-crossing temps do not evict call-crossing temps out of
    // scarce `callee_saved` registers (e.g., only 2 on SysV x86_64). Only if
    // no eligible `caller_saved` victim ends strictly later, fall back to the
    // furthest-ending eligible `callee_saved` victim. Strict farthest-end
    // ordering is preserved inside each tier.
    auto callee_fallback = active_.end();
    for (auto it = active_.end(); it != active_.begin();) {
      --it;
      if (it->end <= current_end) {
        break;
      }
      if (IsRegForbidden(forbidden_mask, it->reg)) {
        continue;
      }
      if (!it->is_callee_pool) {
        return it;
      }
      if (callee_fallback == active_.end()) {
        callee_fallback = it;
      }
    }
    return callee_fallback;
  }

  const TargetRegInfo& target_;
  std::vector<uint8_t>& caller_in_use_;
  std::vector<uint8_t>& callee_in_use_;
  std::array<uint8_t, 256> reg_in_use_{};
  std::vector<ActiveEntry>& active_;
};

// Colors all spilled intervals (already sorted by `start` ascending) with stack
// slots so non-overlapping spilled intervals safely share stack memory while
// overlapping ones (including retroactively evicted temps) never collide.
// Conservatively retains strict `slot_ends[slot] < iv.start` so spilled sources
// and destinations at the same instruction never alias one stack slot.
uint32_t AssignSpillSlots(const std::vector<LiveInterval>& intervals,
                          const std::vector<IntervalAssignment>& assignments, uint32_t slot_bytes,
                          std::vector<size_t>& slot_ends, std::vector<TempLocation>& locations) {
  slot_ends.clear();
  for (size_t i = 0; i < intervals.size(); ++i) {
    if (!assignments[i].is_spilled) {
      continue;
    }
    const LiveInterval& iv = intervals[i];
    size_t chosen_slot = slot_ends.size();
    for (size_t slot = 0; slot < slot_ends.size(); ++slot) {
      if (slot_ends[slot] < iv.start) {
        chosen_slot = slot;
        break;
      }
    }
    if (chosen_slot == slot_ends.size()) {
      slot_ends.push_back(iv.end);
    } else {
      slot_ends[chosen_slot] = iv.end;
    }

    locations[iv.temp] = TempLocation{
        .is_spilled = true,
        .reg = kNoPhysReg,
        .spill_offset = static_cast<int32_t>(chosen_slot * slot_bytes),
    };
  }

  if (slot_ends.empty()) {
    return 0U;
  }
  const uint32_t raw_bytes = static_cast<uint32_t>(slot_ends.size()) * slot_bytes;
  // Align spill frame size to 16 bytes for AAPCS64 / SysV x86_64 SP alignment.
  return (raw_bytes + 15U) & ~15U;
}

}  // namespace

void AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                       const RegAllocHints& hints, RegAllocScratch& scratch,
                       RegAllocResult& out_result) {
  out_result.locations.assign(block.temp_count, TempLocation{});
  out_result.spill_bytes_needed = 0U;
  out_result.mem_slow_live_caller_masks.clear();
  out_result.max_mem_slow_save_bytes = 0U;

  BuildLiveIntervals(block, target, hints, scratch);
  const std::vector<LiveInterval>& intervals = scratch.intervals;
  if (intervals.empty()) {
    return;
  }

  LinearScanState state(target, scratch);
  scratch.assignments.assign(intervals.size(), IntervalAssignment{});

  for (size_t i = 0; i < intervals.size(); ++i) {
    const LiveInterval& iv = intervals[i];
    state.ExpireOldIntervals(iv.start);

    uint64_t effective_forbidden = iv.forbidden_reg_mask;
    PhysReg effective_preferred = iv.preferred_reg;
    PhysReg secondary_preferred = kNoPhysReg;

    // Apply definition-site `early_clobber_dst` and 2-address `tie_dst_to_src1`
    // (plus `commutative_2addr` fallback to dying `src2`) rules using the
    // already-assigned registers of `inst`'s effective dying sources.
    if (iv.start < block.insts.size()) {
      const IrInst& def_inst = block.insts[iv.start];
      if (def_inst.dst == iv.temp) {
        const OpRegConstraint& constraint = target.op_constraints[static_cast<size_t>(def_inst.op)];
        const bool is_shifted_add =
            iv.start < hints.shifted_add.size() && hints.shifted_add[iv.start].shift != 0U;

        if (constraint.early_clobber_dst) {
          ForEachEffectiveUse(def_inst, iv.start, hints, [&](IrTemp src) {
            if (src < scratch.temp_to_interval.size()) {
              const size_t src_iv_idx = scratch.temp_to_interval[src];
              if (src_iv_idx < i && !scratch.assignments[src_iv_idx].is_spilled) {
                effective_forbidden |= PhysRegBit(scratch.assignments[src_iv_idx].reg);
              }
            }
          });
        } else if (constraint.tie_dst_to_src1 && !is_shifted_add) {
          const FoldSlot fold =
              (iv.start < hints.fold_slot.size()) ? hints.fold_slot[iv.start] : FoldSlot::NONE;

          // Returns a dying operand's physical register iff it is legal for
          // `iv` (non-spilled, not forbidden, and in the callee-saved pool
          // when `iv.crosses_call` is true). Checking pool legality here lets
          // a call-crossing commutative op fall back cleanly from an
          // ineligible caller-saved dying `src1` to a legal callee-saved `src2`.
          auto try_tie_operand = [&](IrTemp cand) noexcept -> PhysReg {
            if (cand == kInvalidTemp || cand >= scratch.temp_to_interval.size()) {
              return kNoPhysReg;
            }
            const size_t cand_iv_idx = scratch.temp_to_interval[cand];
            if (cand_iv_idx >= i || intervals[cand_iv_idx].end != iv.start) {
              return kNoPhysReg;
            }
            const IntervalAssignment& cand_asgn = scratch.assignments[cand_iv_idx];
            if (cand_asgn.is_spilled || cand_asgn.reg == kNoPhysReg ||
                IsRegForbidden(effective_forbidden, cand_asgn.reg)) {
              return kNoPhysReg;
            }
            if (iv.crosses_call && !cand_asgn.is_callee_pool) {
              return kNoPhysReg;
            }
            return cand_asgn.reg;
          };

          PhysReg tie_hint = kNoPhysReg;
          if (fold != FoldSlot::SRC1) {
            tie_hint = try_tie_operand(def_inst.src1);
          }
          if (tie_hint == kNoPhysReg && constraint.commutative_2addr && fold != FoldSlot::SRC2) {
            tie_hint = try_tie_operand(def_inst.src2);
          }

          if (tie_hint != kNoPhysReg) {
            if (effective_preferred == kNoPhysReg) {
              effective_preferred = tie_hint;
            } else if (tie_hint != effective_preferred) {
              secondary_preferred = tie_hint;
            }
          }
        }
      }
    }

    if (effective_preferred != kNoPhysReg &&
        IsRegForbidden(effective_forbidden, effective_preferred)) {
      effective_preferred = kNoPhysReg;
    }

    if (!state.TryAllocateFree(iv.crosses_call, effective_forbidden, effective_preferred,
                               secondary_preferred, i, iv.start, iv.end, scratch.assignments[i])) {
      state.SpillOrEvict(iv, effective_forbidden, i, scratch.assignments);
    }
  }

  for (size_t i = 0; i < intervals.size(); ++i) {
    const IntervalAssignment& assign = scratch.assignments[i];
    if (assign.is_spilled) {
      continue;
    }
    const LiveInterval& iv = intervals[i];
    out_result.locations[iv.temp] = TempLocation{
        .is_spilled = false,
        .reg = assign.reg,
        .spill_offset = 0,
    };
  }

  const uint32_t slot_bytes = target.spill_slot_bytes == 0 ? 8U : target.spill_slot_bytes;
  out_result.spill_bytes_needed = AssignSpillSlots(intervals, scratch.assignments, slot_bytes,
                                                   scratch.slot_ends, out_result.locations);

  // Compute exact per-instruction live caller-saved register bitmasks for cold
  // `GUEST_LOAD`/`GUEST_STORE` slow-path stubs (`iv.start < mem_idx < iv.end`).
  if (target.preserve_caller_saved_in_mem_slow_stub && !scratch.mem_slow_sites.empty()) {
    out_result.mem_slow_live_caller_masks.assign(block.insts.size(), 0ULL);

    for (size_t i = 0; i < intervals.size(); ++i) {
      const IntervalAssignment& assign = scratch.assignments[i];
      if (assign.is_spilled || assign.is_callee_pool) {
        continue;
      }

      const LiveInterval& iv = intervals[i];
      if (iv.start + 1U >= iv.end) {
        continue;
      }

      const uint64_t reg_bit = PhysRegBit(assign.reg);
      const auto it = std::lower_bound(scratch.mem_slow_sites.begin(), scratch.mem_slow_sites.end(),
                                       iv.start + 1U);
      for (auto cur = it; cur != scratch.mem_slow_sites.end() && *cur < iv.end; ++cur) {
        out_result.mem_slow_live_caller_masks[*cur] |= reg_bit;
      }
    }

    uint32_t max_saved_regs = 0U;
    for (size_t mem_idx : scratch.mem_slow_sites) {
      const uint32_t count =
          static_cast<uint32_t>(std::popcount(out_result.mem_slow_live_caller_masks[mem_idx]));
      max_saved_regs = std::max(max_saved_regs, count);
    }

    if (max_saved_regs > 0U) {
      const uint32_t raw_save_bytes = max_saved_regs * slot_bytes;
      out_result.max_mem_slow_save_bytes = (raw_save_bytes + 15U) & ~15U;
    }
  }
}

RegAllocResult AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                                 const RegAllocHints& hints) {
  RegAllocScratch scratch{};
  RegAllocResult result{};
  AllocateRegisters(block, target, hints, scratch, result);
  return result;
}

void AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                       const std::vector<uint8_t>* elided_temps, RegAllocScratch& scratch,
                       RegAllocResult& out_result) {
  RegAllocHints hints{};
  if (elided_temps != nullptr) {
    hints.elided_temps = *elided_temps;
  }
  AllocateRegisters(block, target, hints, scratch, out_result);
}

RegAllocResult AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                                 const std::vector<uint8_t>* elided_temps) {
  RegAllocScratch scratch{};
  RegAllocResult result{};
  AllocateRegisters(block, target, elided_temps, scratch, result);
  return result;
}

}  // namespace prism
