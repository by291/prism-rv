#pragma once

#include <cstdint>
#include <type_traits>

namespace prism {

// Synchronous exception cause codes matching RISC-V Privileged Spec Table 3.6
// (`mcause` / `scause` values when interrupt bit [63] is 0).
enum class ExceptionCode : uint64_t {
  InstructionAddressMisaligned = 0,
  InstructionAccessFault = 1,
  IllegalInstruction = 2,
  Breakpoint = 3,
  LoadAddressMisaligned = 4,
  LoadAccessFault = 5,
  StoreAmoAddressMisaligned = 6,
  StoreAmoAccessFault = 7,
  EnvironmentCallFromU = 8,
  EnvironmentCallFromS = 9,
  EnvironmentCallFromM = 11,
  InstructionPageFault = 12,
  LoadPageFault = 13,
  StoreAmoPageFault = 15,
};

// Asynchronous interrupt cause codes matching RISC-V Privileged Spec Table 3.6
// (`mcause` / `scause` values when interrupt bit [63] is 1).
enum class InterruptCode : uint64_t {
  SupervisorSoftware = 1,
  MachineSoftware = 3,
  SupervisorTimer = 5,
  MachineTimer = 7,
  SupervisorExternal = 9,
  MachineExternal = 11,
};

// Architectural trap payload passed between MMU/helpers, JIT exit stubs, and
// privilege transition handlers (`take_trap` declared in Task 2).
//
// Kept strictly standard-layout and trivially copyable because `TrapCause` is
// embedded directly inside `CpuState` for offset-based ARM64 JIT inspection.
struct TrapCause {
  bool is_interrupt = false;
  uint64_t code = 0;
  uint64_t tval = 0;

  static constexpr TrapCause exception(ExceptionCode exc, uint64_t trap_val = 0) noexcept {
    return TrapCause{false, static_cast<uint64_t>(exc), trap_val};
  }

  static constexpr TrapCause interrupt(InterruptCode irq) noexcept {
    return TrapCause{true, static_cast<uint64_t>(irq), 0};
  }

  // Encodes the RV64 `mcause` / `scause` register value: bit 63 indicates an
  // interrupt, and bits [62:0] carry the exception or interrupt code.
  constexpr uint64_t encoded_cause() const noexcept {
    return (is_interrupt ? (uint64_t{1} << 63) : 0ULL) | code;
  }
};

static_assert(std::is_standard_layout_v<TrapCause>,
              "TrapCause must remain standard-layout for embedding in CpuState");
static_assert(std::is_trivially_copyable_v<TrapCause>, "TrapCause must remain trivially copyable");

}  // namespace prism
