#pragma once

// =============================================================================
// jit/jit_backend.hpp — Abstract JIT Compilation Backend & Compiled TB Metadata
// =============================================================================
//
// Defines the host-architecture-independent backend contract consumed by
// `TbCache`, `Disassembler`, and `JitExecutionEngine`:
//   - `HostArch`: identifies the native host ISA emitted by a `JitBackend`.
//   - `PatchBackup`: target-opaque fixed-capacity buffer storing original
//     direct-exit bytes captured before chaining (4B on ARM64, 5B on x86_64).
//   - `CompiledTb`: pure output of `JitBackend::Compile` containing ONLY code
//     emission metadata (`entry`, `code_size`, `start_pc`, `guest_insns`,
//     direct-exit patch slots, and `pcrel` flag) with zero `TbCache` state.
//   - `JitBackend`: compiles verified/optimized `IrBlock` instances into a
//     `CodeCache` and owns both `PatchDirectJump` and `UnpatchDirectJump`.
// =============================================================================

#include <array>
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

// Target-opaque backup of unpatched machine-code bytes at a direct-chaining
// exit slot (4 bytes on ARM64, 5 bytes on x86_64, up to 16 bytes max).
struct PatchBackup {
  static constexpr size_t kMaxBytes = 16;

  std::array<uint8_t, kMaxBytes> bytes{};
  uint8_t size = 0;

  bool Empty() const noexcept { return size == 0U; }
};

// Pure host machine-code descriptor produced by `JitBackend::Compile`.
// Cache-residency state (`phys_page0/1`, `TbKey`, `invalidated`, O(1) list
// indices) lives exclusively in `CachedTb` inside `TbCache`.
struct CompiledTb {
  void* entry = nullptr;                           // Host entry pointer (starts with budget check).
  size_t code_size = 0;                            // Total emitted host bytes in `CodeCache`.
  Addr start_pc = 0;                               // Guest virtual start PC of this TB.
  uint32_t guest_insns = 0;                        // Retired guest instruction budget cost.
  void* exit_patch_addrs[2] = {nullptr, nullptr};  // Host patch slots for direct exit chaining.
  Addr exit_targets[2] = {0, 0};  // Corresponding guest target PCs (`0` if unused).
  bool pcrel = false;             // True when TB is VA-page-independent.
};

// Target-specific JIT compiler backend interface.
class JitBackend {
 public:
  virtual ~JitBackend() = default;

  JitBackend(const JitBackend&) = delete;
  JitBackend& operator=(const JitBackend&) = delete;
  JitBackend(JitBackend&&) = delete;
  JitBackend& operator=(JitBackend&&) = delete;

  // Returns the native host ISA emitted by this backend.
  virtual HostArch Arch() const noexcept = 0;

  // Lowers `block` into executable host machine code inside `cache`.
  // Returns `CompiledTb{}` with `entry == nullptr` if `cache` lacks capacity.
  virtual Result<CompiledTb> Compile(const IrBlock& block, CodeCache& cache) = 0;

  // Overwrites the direct-exit slot at `patch_addr` in `cache` with an
  // unconditional direct jump to `target_entry`. When `out_backup != nullptr`
  // and `out_backup->Empty()`, captures the original unpatched bytes before
  // modifying `cache` so `UnpatchDirectJump` can later restore them.
  virtual Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                                 PatchBackup* out_backup = nullptr) = 0;

  // Restores a direct-exit slot previously overwritten by `PatchDirectJump`
  // using the target-opaque `backup` bytes captured during chaining.
  virtual Status UnpatchDirectJump(CodeCache& cache, void* patch_addr, const PatchBackup& backup);

 protected:
  JitBackend() = default;
};

}  // namespace prism
