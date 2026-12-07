#pragma once

// =============================================================================
// jit/x86_64/x86_64_backend.hpp — SysV x86_64 JIT Compilation Backend (AsmJit)
// =============================================================================
//
// Lowers verified/optimized flat `IrBlock` instances into SysV AMD64 machine
// code via `asmjit::x86::Assembler` + `asmjit::CodeHolder`:
//   - Consumes register assignments from `AllocateRegisters(block,
//     MakeX86_64TargetRegInfo())` using `r12` (`CpuState*`), `r13`
//     (`exec_budget`), `r14` (`tlb_ptr`), `r10`/`r11` scratch registers, and
//     the trampoline's 512-byte default spill frame (expanding dynamically off
//     `rbp` up to `X86_64Trampoline::kMaxDynamicSpillFrameBytes`).
//   - Emits an inline SoftTLB fast path on `GUEST_LOAD` and `GUEST_STORE` with
//     out-of-line slow-path stubs (`MemSlowStub`) saving live `caller_saved`
//     registers (`RAX..R9`), calling `load_slow`/`store_slow`, and checking
//     `cpu->trap_pending` for precise mid-TB traps.
//   - Emits TB entry budget checks (`test r13, r13; jle exit_budget`) and
//     forced 5-byte `0xE9 rel32` direct-chaining exit slots (`exit_patch_addrs`)
//     patched and restored in place via `PatchDirectJump` / `UnpatchDirectJump`.
// =============================================================================

#include <memory>

#include "core/runtime_helpers.hpp"
#include "core/status.hpp"
#include "ir/ir_block.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
#include "jit/jit_trampoline.hpp"

namespace prism {

// Optional codegen toggles for `X86_64Backend`.
struct X86_64BackendConfig {
  bool enable_inline_stats = false;  // Emit inline `tlb_hits++` / `indirect_cache_hits++`.
  bool verify_ir = true;  // Run `VerifyIr` inside `Compile` (disabled in production JIT).
  bool force_baseline_bitmanip =
      false;  // Disable optional BMI1/LZCNT/POPCNT/PCLMULQDQ (for unit/diff test coverage).
};

// System V AMD64 (Linux x86_64) JIT compilation backend.
class X86_64Backend final : public JitBackend {
 public:
  X86_64Backend(const JitTrampoline& trampoline, const RuntimeHelperTable& helpers,
                X86_64BackendConfig cfg = {});
  ~X86_64Backend() override;

  HostArch Arch() const noexcept override { return HostArch::X86_64; }

  // Lowers `block` into position-independent SysV x86_64 code in scratch memory.
  Result<PreparedTb> CompileToBuffer(const IrBlock& block) override;

  // Overwrites the 5-byte `0xE9 rel32` jump at `patch_addr` inside `cache`
  // with a direct jump to `target_entry` (updating `disp32` atomically via
  // `PatchU32Atomic` when `patch_addr + 1` is 4-byte aligned), optionally
  // capturing the original 5 bytes into `out_backup`.
  Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                         PatchBackup* out_backup = nullptr) override;

  // Restores the 5-byte `0xE9 rel32` jump using `PatchU32Atomic` on `disp32`
  // when `patch_addr + 1` is 4-byte aligned.
  Status UnpatchDirectJump(CodeCache& cache, void* patch_addr, const PatchBackup& backup) override;

 private:
  // Opaque per-hart reusable compilation scratch (`asmjit::CodeHolder`,
  // folding plan, `RegAllocScratch`, and output buffer) keeping AsmJit headers
  // private to `x86_64_backend.cpp`.
  struct CompileScratch;

  const JitTrampoline& trampoline_;
  RuntimeHelperTable helpers_;
  X86_64BackendConfig cfg_;
  std::unique_ptr<CompileScratch> scratch_;
};

}  // namespace prism
