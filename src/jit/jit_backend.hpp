// =============================================================================
// jit/jit_backend.hpp — Abstract JIT Compilation Backend & Compiled TB Metadata
// =============================================================================
//
// Defines the target-independent backend contract consumed by `TbCache` and
// `Machine`:
//   - `CompiledTb` records the native code span (`entry`, `code_size`), guest
//     origin (`start_pc`, `guest_insns`), and up to two direct-branch chaining
//     patch slots (`exit_patch_addrs[2]`, `exit_targets[2]`).
//   - `JitBackend` compiles a verified/optimized `IrBlock` into a `CodeCache`
//     and patches direct exit branches in place for zero-dispatcher chaining.
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "jit/code_cache.hpp"

namespace prism {

// Reason code written to `CpuState::exit_reason` by compiled TBs before
// branching to the shared trampoline exit epilogue.
enum class JitExitReason : uint64_t {
  None = 0,
  BudgetExpired = 1,
  DirectUnchained = 2,
  IndirectMiss = 3,
  Trap = 4,
};

// Host machine code descriptor produced by `JitBackend::compile`.
struct CompiledTb {
  void* entry = nullptr;                           // Host entry pointer (starts with budget check).
  size_t code_size = 0;                            // Total emitted host bytes in `CodeCache`.
  Addr start_pc = 0;                               // Guest virtual start PC of this TB.
  uint32_t guest_insns = 0;                        // Retired guest instruction budget cost.
  void* exit_patch_addrs[2] = {nullptr, nullptr};  // Host `B` patch slots for direct exits.
  Addr exit_targets[2] = {0, 0};  // Corresponding guest target PCs (`0` if unused).
};

// Target-specific JIT compiler backend interface.
class JitBackend {
 public:
  virtual ~JitBackend() = default;

  // Lowers `block` into executable host machine code inside `cache`.
  virtual CompiledTb compile(const IrBlock& block, CodeCache& cache) = 0;

  // Overwrites the direct exit slot at `patch_addr` in `cache` with an
  // unconditional direct jump to `target_entry`.
  virtual void patch_direct_jump(CodeCache& cache, void* patch_addr, void* target_entry) = 0;
};

}  // namespace prism
