// =============================================================================
// jit/reg_alloc.cpp — Target-Agnostic Linear-Scan Register Allocator
// =============================================================================

#include "jit/reg_alloc.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "ir/ir_op.hpp"

namespace prism {

namespace {

using LiveInterval = RegAllocScratch::LiveInterval;
using ActiveEntry = RegAllocScratch::ActiveEntry;
using IntervalAssignment = RegAllocScratch::IntervalAssignment;

// Invokes `fn(temp)` for every source `IrTemp` operand read by `inst`.
template <typename Fn>
void ForEachUse(const IrInst& inst, Fn&& fn) {
  switch (inst.op) {
    case IrOp::CONST_I64:
    case IrOp::READ_GPR:
    case IrOp::READ_FPR:
    case IrOp::READ_PC_PAGE_BASE:
    case IrOp::EXIT_DIRECT:
      return;

    case IrOp::MOV:
    case IrOp::SEXT32:
    case IrOp::ZEXT32:
    case IrOp::WRITE_GPR:
    case IrOp::WRITE_FPR:
    case IrOp::GUEST_LOAD:
    case IrOp::EXIT_INDIRECT:
      fn(inst.src1);
      return;

    case IrOp::ADD:
    case IrOp::SUB:
    case IrOp::MUL:
    case IrOp::MUL_H:
    case IrOp::MUL_HU:
    case IrOp::MUL_HSU:
    case IrOp::DIV:
    case IrOp::DIV_U:
    case IrOp::REM:
    case IrOp::REM_U:
    case IrOp::AND:
    case IrOp::OR:
    case IrOp::XOR:
    case IrOp::SHL:
    case IrOp::SHR_U:
    case IrOp::SHR_S:
    case IrOp::ADD_W:
    case IrOp::SUB_W:
    case IrOp::MUL_W:
    case IrOp::DIV_W:
    case IrOp::DIV_UW:
    case IrOp::REM_W:
    case IrOp::REM_UW:
    case IrOp::SHL_W:
    case IrOp::SHR_UW:
    case IrOp::SHR_SW:
    case IrOp::SET_COND:
    case IrOp::GUEST_STORE:
    case IrOp::BRANCH_COND:
      fn(inst.src1);
      fn(inst.src2);
      return;

    case IrOp::CALL_HELPER: {
      const uint8_t argc = std::min<uint8_t>(inst.helper_argc, 4);
      for (uint8_t i = 0; i < argc; ++i) {
        fn(inst.helper_args[i]);
      }
      return;
    }

    case IrOp::FENCE:
      return;
  }
}

// Computes closed `[first_touch, last_touch]` intervals and `crosses_call`
// flags for all referenced non-elided temporaries, sorted by `(start, end, temp)`.
void BuildLiveIntervals(const IrBlock& block, const std::vector<uint8_t>* elided_temps,
                        RegAllocScratch& s) {
  s.intervals.clear();
  if (block.temp_count == 0U || block.insts.empty()) {
    return;
  }

  s.per_temp.resize(block.temp_count);
  s.referenced.assign(block.temp_count, 0U);
  s.call_sites.clear();

  auto touch = [&](IrTemp temp, size_t idx) noexcept {
    if (temp == kInvalidTemp || temp >= block.temp_count) {
      return;
    }
    // Elided temporaries are materialized inline by the backend (e.g., as
    // folded immediates) and never require a register or stack spill slot.
    if (elided_temps != nullptr && temp < elided_temps->size() && (*elided_temps)[temp] != 0U) {
      return;
    }
    if (s.referenced[temp] == 0U) {
      s.referenced[temp] = 1U;
      s.per_temp[temp] = LiveInterval{temp, idx, idx, false};
    } else {
      LiveInterval& iv = s.per_temp[temp];
      iv.start = std::min(iv.start, idx);
      iv.end = std::max(iv.end, idx);
    }
  };

  const size_t inst_count = block.insts.size();
  for (size_t i = 0; i < inst_count; ++i) {
    const IrInst& inst = block.insts[i];

    // `CallHelper`, `GuestLoad`, and `GuestStore` can invoke C++ helpers
    // (SoftTLB misses call `helper_load_slow`/`helper_store_slow`), clobbering
    // all caller-saved host registers.
    if (IrOpCanTrap(inst.op)) {
      s.call_sites.push_back(i);
    }

    ForEachUse(inst, [&](IrTemp src) { touch(src, i); });
    touch(inst.dst, i);
  }

  if (s.intervals.capacity() < block.temp_count) {
    s.intervals.reserve(block.temp_count);
  }

  for (IrTemp t = 0; t < block.temp_count; ++t) {
    if (s.referenced[t] == 0U) {
      continue;
    }
    LiveInterval iv = s.per_temp[t];
    // Strictly `start < c < end`: values defined AT `c` (written after call
    // returns) or consumed AT `c` and never read later (read before call) do
    // not need to survive across `c`.
    if (iv.start < iv.end && !s.call_sites.empty()) {
      const auto it = std::lower_bound(s.call_sites.begin(), s.call_sites.end(), iv.start + 1U);
      iv.crosses_call = (it != s.call_sites.end() && *it < iv.end);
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
    // Intervals are closed `[start, end]`, so an active interval expires only
    // when `entry.end < current_start`.
    size_t keep_from = 0;
    while (keep_from < active_.size() && active_[keep_from].end < current_start) {
      ReleaseSlot(active_[keep_from]);
      ++keep_from;
    }
    if (keep_from > 0) {
      active_.erase(active_.begin(), active_.begin() + static_cast<std::ptrdiff_t>(keep_from));
    }
  }

  bool TryAllocateFree(bool crosses_call, size_t interval_idx, size_t end,
                       IntervalAssignment& out) {
    // Call-crossing temporaries MUST NOT use `caller_saved` registers.
    if (crosses_call) {
      return TryTakeFromPool(/*use_callee=*/true, interval_idx, end, out);
    }
    // Short-lived temporaries prefer `caller_saved` first to preserve scarce
    // `callee_saved` registers for call-crossing temporaries.
    if (TryTakeFromPool(/*use_callee=*/false, interval_idx, end, out)) {
      return true;
    }
    return TryTakeFromPool(/*use_callee=*/true, interval_idx, end, out);
  }

  void SpillOrEvict(const LiveInterval& current, size_t current_idx,
                    std::vector<IntervalAssignment>& assignments) {
    const auto victim_it = FindEvictionVictim(current.crosses_call);
    if (victim_it == active_.end() || victim_it->end <= current.end) {
      assignments[current_idx] = IntervalAssignment{.is_spilled = true};
      return;
    }

    // Evict the active victim (whose interval ends strictly later) and hand its
    // register directly to `current` without altering `is_callee_pool`/`pool_slot`.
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
        .end = current.end,
    });
  }

 private:
  bool TryTakeFromPool(bool use_callee, size_t interval_idx, size_t end, IntervalAssignment& out) {
    const std::vector<PhysReg>& pool = use_callee ? target_.callee_saved : target_.caller_saved;
    std::vector<uint8_t>& in_use = use_callee ? callee_in_use_ : caller_in_use_;
    for (size_t slot = 0; slot < pool.size(); ++slot) {
      const PhysReg reg = pool[slot];
      if (in_use[slot] == 0U && reg != kNoPhysReg && reg_in_use_[reg] == 0U) {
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

  std::vector<ActiveEntry>::iterator FindEvictionVictim(bool require_callee_pool) {
    if (active_.empty()) {
      return active_.end();
    }
    if (!require_callee_pool) {
      return std::prev(active_.end());
    }
    for (auto it = active_.end(); it != active_.begin();) {
      --it;
      if (it->is_callee_pool) {
        return it;
      }
    }
    return active_.end();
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
  // Align spill frame size to 16 bytes for AAPCS64 stack pointer discipline.
  return (raw_bytes + 15U) & ~15U;
}

}  // namespace

void AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                       const std::vector<uint8_t>* elided_temps, RegAllocScratch& scratch,
                       RegAllocResult& out_result) {
  out_result.locations.assign(block.temp_count, TempLocation{});
  out_result.spill_bytes_needed = 0U;
  out_result.used_callee_saved_mask = 0U;

  BuildLiveIntervals(block, elided_temps, scratch);
  const std::vector<LiveInterval>& intervals = scratch.intervals;
  if (intervals.empty()) {
    return;
  }

  LinearScanState state(target, scratch);
  scratch.assignments.assign(intervals.size(), IntervalAssignment{});

  for (size_t i = 0; i < intervals.size(); ++i) {
    const LiveInterval& iv = intervals[i];
    state.ExpireOldIntervals(iv.start);
    if (!state.TryAllocateFree(iv.crosses_call, i, iv.end, scratch.assignments[i])) {
      state.SpillOrEvict(iv, i, scratch.assignments);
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
    if (assign.is_callee_pool && assign.reg < 32) {
      out_result.used_callee_saved_mask |= (uint32_t{1} << assign.reg);
    }
  }

  const uint32_t slot_bytes = target.spill_slot_bytes == 0 ? 8U : target.spill_slot_bytes;
  out_result.spill_bytes_needed = AssignSpillSlots(intervals, scratch.assignments, slot_bytes,
                                                   scratch.slot_ends, out_result.locations);
}

RegAllocResult AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                                 const std::vector<uint8_t>* elided_temps) {
  RegAllocScratch scratch{};
  RegAllocResult result{};
  AllocateRegisters(block, target, elided_temps, scratch, result);
  return result;
}

}  // namespace prism
