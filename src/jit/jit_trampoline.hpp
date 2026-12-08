#pragma once

// =============================================================================
// jit/jit_trampoline.hpp — Target-Independent C++ <-> JIT Execution Trampoline
// =============================================================================
//
// Defines the abstract `JitTrampoline` interface shared across all host JIT
// backends (`Arm64Trampoline`, future `X86Trampoline`):
//   - Non-virtual `Enter(CpuState&, void* tb_entry)` centralizes the
//     architecture-independent lazy `instret` accounting:
//       1. Clamps any negative `cpu.exec_budget` to 0 and anchors
//          `cpu.slice_start_budget = cpu.exec_budget`.
//       2. Invokes the host-specific `EnterRaw(cpu, tb_entry)` stub.
//       3. Folds unsigned delta `slice_start_budget - exec_budget` into
//          `cpu.instret`, clamps negative overshoot on `exec_budget` to 0,
//          and re-anchors `slice_start_budget`.
//   - Subclasses contain strictly immutable machine code so a single process-
//     wide trampoline instance can be shared safely across all SMP hart threads.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"
#include "core/types.hpp"

namespace prism {

struct CpuState;

// Abstract base for host-specific C++ <-> JIT execution trampolines.
class JitTrampoline {
 public:
  // Default 16-byte-aligned stack spill area reserved by every host trampoline
  // (`64` 8-byte slots at `[sp/rsp + 0 .. + 504]`). Normal TBs with
  // `total_frame_bytes <= kDefaultSpillFrameBytes` emit zero prologue or
  // epilogue stack adjustments.
  static constexpr uint32_t kDefaultSpillFrameBytes = 512;

  // Hard upper bound for frame-pointer-anchored dynamic spill + slow-stub save
  // frames (`32 KiB`, matching ARM64 unsigned 12-bit scaled-by-8 `ldr`/`str`
  // `[sp, #off]` addressing up to offset `32760` and mirrored on x86_64).
  static constexpr uint32_t kMaxDynamicSpillFrameBytes = 32768;

  virtual ~JitTrampoline() = default;

  // Prevent slicing through base references; concrete subclasses may opt into
  // move semantics via the protected move constructor/assignment below.
  JitTrampoline(const JitTrampoline&) = delete;
  JitTrampoline& operator=(const JitTrampoline&) = delete;

  // Enters compiled JIT machine code at `tb_entry`, folding retired guest
  // instructions into `cpu.instret` and clamping negative budget overshoot.
  Status Enter(CpuState& cpu, void* tb_entry) const;

  // Host address of the shared `exit_jit` epilogue branched to by exiting TBs.
  virtual void* ExitEpilogueAddr() const noexcept = 0;

  // Host address of the `enter_jit` stub and its total emitted byte size.
  virtual void* EnterEntryAddr() const noexcept = 0;
  virtual size_t CodeSize() const noexcept = 0;

  // Native host ISA targeted by this trampoline.
  virtual HostArch Arch() const noexcept = 0;

 protected:
  JitTrampoline() = default;
  JitTrampoline(JitTrampoline&&) noexcept = default;
  JitTrampoline& operator=(JitTrampoline&&) noexcept = default;

  // Host-specific ABI transition into `tb_entry` (implemented by subclasses).
  virtual void EnterRaw(CpuState& cpu, void* tb_entry) const noexcept = 0;
};

}  // namespace prism
