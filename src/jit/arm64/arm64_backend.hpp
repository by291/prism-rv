#pragma once

// =============================================================================
// jit/arm64/arm64_backend.hpp — ARM64 JIT Compilation Backend (AsmJit)
// =============================================================================
//
// Lowers verified/optimized flat `IrBlock` instances into Apple Silicon ARM64
// machine code via `asmjit::a64::Assembler` + `asmjit::CodeHolder`:
//   - Consumes register assignments from `allocate_registers(block,
//     make_arm64_target_reg_info())` using `x19` (`CpuState*`), `x20`
//     (`exec_budget`), `x16`/`x17`/`x28` scratch registers, and the shared
//     512-byte trampoline stack spill frame (`[sp, #0..#504]`).
//   - Emits an inline ~8-instruction SoftTLB fast path on `GuestLoad` and
//     `GuestStore` with out-of-line slow-path stubs calling `load_slow` /
//     `store_slow` and precise mid-TB trap exit checks (`cpu->trap_pending`).
//   - Emits TB entry budget checks (`cbz x20, exit_budget`) and single-insn
//     patchable `B` exit slots (`exit_patch_addrs[0..1]`) patched in place by
//     `patch_direct_jump` for zero-dispatcher direct block chaining.
// =============================================================================

#include <memory>

#include "core/runtime_helpers.hpp"
#include "core/status.hpp"
#include "ir/ir_block.hpp"
#include "jit/arm64/trampoline.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"

namespace prism {

// Optional codegen toggles for `Arm64Backend`.
struct Arm64BackendConfig {
  bool enable_inline_stats = false;  // Emit inline `tlb_hits++` / `indirect_cache_hits++`.
  bool verify_ir = true;  // Run `VerifyIr` inside `Compile` (disabled in production JIT).
};

// Apple Silicon / Darwin AAPCS64 JIT compilation backend.
class Arm64Backend final : public JitBackend {
 public:
  Arm64Backend(const Arm64Trampoline& trampoline, const RuntimeHelperTable& helpers,
               Arm64BackendConfig cfg = {});
  ~Arm64Backend() override;

  HostArch Arch() const noexcept override { return HostArch::ARM64; }

  // Compiles `block` into executable ARM64 machine code inside `cache`.
  // Returns `CompiledTb{}` with `entry == nullptr` if `cache` lacks capacity.
  Result<CompiledTb> Compile(const IrBlock& block, CodeCache& cache) override;

  // Overwrites the 32-bit `B` instruction at `patch_addr` inside `cache` with
  // an unconditional direct branch to `target_entry` (validating +-128 MiB),
  // optionally capturing the original 4 bytes into `out_backup`.
  Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                         PatchBackup* out_backup = nullptr) override;

 private:
  // Opaque per-hart reusable compilation scratch (`asmjit::CodeHolder`,
  // folding plan, `RegAllocScratch`, and output buffer) keeping AsmJit headers
  // private to `arm64_backend.cpp`.
  struct CompileScratch;

  const Arm64Trampoline& trampoline_;
  RuntimeHelperTable helpers_;
  Arm64BackendConfig cfg_;
  std::unique_ptr<CompileScratch> scratch_;
};

}  // namespace prism
