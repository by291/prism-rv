#pragma once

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

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"
#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "jit/code_cache.hpp"

namespace prism {

// Reason code written to `CpuState::exit_reason` by compiled TBs before
// branching to the shared trampoline exit epilogue.
enum class JitExitReason : uint64_t {
  NONE = 0,
  BUDGET_EXPIRED = 1,
  DIRECT_UNCHAINED = 2,
  INDIRECT_MISS = 3,
  TRAP = 4,
};

// Sentinel physical page address indicating no second physical page is spanned.
inline constexpr uint64_t kInvalidPhysPage = ~uint64_t{0};

// Host machine code descriptor produced by `JitBackend::Compile`.
struct CompiledTb {
  void* entry = nullptr;                           // Host entry pointer (starts with budget check)
  size_t code_size = 0;                            // Total emitted host bytes in `CodeCache`
  Addr start_pc = 0;                               // Guest virtual start PC of this TB
  uint32_t guest_insns = 0;                        // Retired guest instruction budget cost
  void* exit_patch_addrs[2] = {nullptr, nullptr};  // Host `B` patch slots for direct exits
  Addr exit_targets[2] = {0, 0};                   // Corresponding guest target PCs (`0` if unused)
  uint64_t phys_page0 = kInvalidPhysPage;          // Primary 4 KiB physical page of this TB
  uint64_t phys_page1 = kInvalidPhysPage;          // Secondary page for `0x...FFE` straddling TBs
  uint64_t key_phys_pc = 0;                        // Physical PC key embedded by `TbCache::Insert`
  uint32_t key_flags = 0;                          // Specialization flags key (`TbKey::flags`)
  PrivMode key_priv = PrivMode::MACHINE;           // Privilege mode key (`TbKey::priv`)
  bool pcrel = false;        // True when TB is VA-page-independent (`pc_page_base`)
  bool invalidated = false;  // True once evicted by `InvalidatePhysPage`
};

// Target-specific JIT compiler backend interface.
class JitBackend {
 public:
  virtual ~JitBackend() = default;

  // Lowers `block` into executable host machine code inside `cache`.
  virtual Result<CompiledTb> Compile(const IrBlock& block, CodeCache& cache) = 0;

  // Overwrites the direct exit slot at `patch_addr` in `cache` with an
  // unconditional direct jump to `target_entry`.
  virtual Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry) = 0;
};

}  // namespace prism
