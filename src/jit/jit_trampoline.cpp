// =============================================================================
// jit/jit_trampoline.cpp — Shared Lazy `instret` Accounting for `JitTrampoline`
// =============================================================================

#include "jit/jit_trampoline.hpp"

#include <cstdint>

#include "core/cpu_state.hpp"

namespace prism {

Status JitTrampoline::Enter(CpuState& cpu, void* tb_entry) const {
  if (EnterEntryAddr() == nullptr) {
    return Status::Error(ErrorCode::JIT_ERROR,
                         "JitTrampoline::Enter: trampoline has been moved from");
  }
  if (tb_entry == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "JitTrampoline::Enter: tb_entry must not be null");
  }

  // Anchor `slice_start_budget` before entering JIT code so hot TB exits only
  // decrement the pinned budget register and lazy `instret` delta is folded
  // once on return (or before cold C-ABI helper calls).
  if (cpu.exec_budget < 0) {
    cpu.exec_budget = 0;
  }
  cpu.slice_start_budget = cpu.exec_budget;

  EnterRaw(cpu, tb_entry);

  if (cpu.slice_start_budget > cpu.exec_budget) {
    // Use unsigned subtraction to avoid signed overflow UB even on synthetic
    // extreme inputs (e.g. `slice_start_budget == INT64_MAX` overshooting < 0).
    const uint64_t delta =
        static_cast<uint64_t>(cpu.slice_start_budget) - static_cast<uint64_t>(cpu.exec_budget);
    cpu.instret += delta;
  }

  if (cpu.exec_budget < 0) {
    cpu.exec_budget = 0;
  }
  cpu.slice_start_budget = cpu.exec_budget;
  return Status::Ok();
}

}  // namespace prism
