#pragma once

// =============================================================================
// jit/arm64/arm64_backend.hpp — ARM64 JIT Compilation Backend (AsmJit)
// =============================================================================
//
// Lowers verified/optimized flat `IrBlock` instances into ARM64 (AAPCS64)
// machine code via `asmjit::a64::Assembler` + `asmjit::CodeHolder`:
//   - Consumes register assignments from `AllocateRegisters(block,
//     MakeArm64TargetRegInfo())` using `x19` (`CpuState*`), `x20`
//     (`exec_budget`), `x21` (`tlb_ptr`), `x16`/`x17`/`x28` scratch registers,
//     and the trampoline's 512-byte default spill frame (expanding dynamically
//     off `x29`/`fp` up to `Arm64Trampoline::kMaxDynamicSpillFrameBytes`).
//   - Emits an inline ~8-instruction SoftTLB fast path on `GUEST_LOAD` and
//     `GUEST_STORE` with out-of-line slow-path stubs (`MemSlowStub`) saving
//     live `caller_saved` registers, calling `load_slow`/`store_slow`, and
//     checking `cpu->trap_pending` for precise mid-TB traps.
//   - Emits TB entry budget checks (`cmp x20, #0; b.le exit_budget`) and
//     single-insn patchable `B` exit slots (`exit_patch_addrs[0..1]`) patched
//     and restored in place via `PatchDirectJump` / `UnpatchDirectJump`.
// =============================================================================

#include <memory>

#include "core/runtime_helpers.hpp"
#include "core/status.hpp"
#include "ir/ir_block.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
#include "jit/jit_trampoline.hpp"

namespace prism {

// Optional codegen toggles for `Arm64Backend`.
struct Arm64BackendConfig {
  bool enable_inline_stats = false;  // Emit inline `tlb_hits++` / `indirect_cache_hits++`.
  bool verify_ir = true;            // Run `VerifyIr` inside `Compile` (disabled in production JIT).
  bool force_scalar_clmul = false;  // Force scalar `CLMUL*` fallback (for unit/diff test coverage).
};

// Apple Silicon / Darwin AAPCS64 JIT compilation backend.
class Arm64Backend final : public JitBackend {
 public:
  Arm64Backend(const JitTrampoline& trampoline, const RuntimeHelperTable& helpers,
               Arm64BackendConfig cfg = {});
  ~Arm64Backend() override;

  HostArch Arch() const noexcept override { return HostArch::ARM64; }

  // Lowers `block` into position-independent ARM64 machine code in scratch memory.
  Result<PreparedTb> CompileToBuffer(const IrBlock& block) override;

  // Overwrites the 32-bit `B` instruction at `patch_addr` inside `cache`
  // atomically (`PatchU32Atomic`) with an unconditional direct branch to
  // `target_entry` (validating +-128 MiB), optionally capturing the original 4 bytes.
  Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                         PatchBackup* out_backup = nullptr) override;

  // Atomically restores the original 32-bit `B` instruction via `PatchU32Atomic`.
  Status UnpatchDirectJump(CodeCache& cache, void* patch_addr, const PatchBackup& backup) override;

 private:
  // Opaque per-hart reusable compilation scratch (`asmjit::CodeHolder`,
  // folding plan, `RegAllocScratch`, and output buffer) keeping AsmJit headers
  // private to `arm64_backend.cpp`.
  struct CompileScratch;

  const JitTrampoline& trampoline_;
  RuntimeHelperTable helpers_;
  Arm64BackendConfig cfg_;
  std::unique_ptr<CompileScratch> scratch_;
};

}  // namespace prism
