#pragma once

// =============================================================================
// jit/trampoline_common.hpp — Internal Shared JIT Trampoline Helpers
// =============================================================================
//
// Private implementation header shared exclusively by `arm64/trampoline.cpp`
// and `x86_64/trampoline.cpp` (kept out of public `trampoline.hpp` headers so
// callers never pull in `<asmjit/core.h>`):
//   - `kTrampolineAllocHintBytes`: minimum dedicated `JitMemory` request.
//   - `NullTlbFallback()`: single process-wide 32 KiB all-invalid `SoftTlbEntry`
//     table pinned when `cpu.tlb_ptr == nullptr`.
//   - `FinalizeTrampolineMemory(...)`: shared `JitMemory` allocation, AsmJit
//     flatten/resolve/relocate/copy, W^X `WriteScope`, I-cache invalidation,
//     and entry/exit label address extraction.
// =============================================================================

#include <asmjit/core.h>

#include <cstddef>

#include "core/status.hpp"
#include "jit/jit_memory.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism::jit_trampoline_detail {

// Minimum allocation request for a trampoline's dedicated `JitMemory` region
// (rounded up to one host OS page: 4 KiB on Linux x86_64, 16 KiB on Apple Silicon).
inline constexpr size_t kTrampolineAllocHintBytes = 4096;

// Finalized immutable trampoline memory and resolved stub entry points.
struct FinalizedTrampoline {
  JitMemory memory;
  void* enter_addr = nullptr;
  void* exit_addr = nullptr;
  size_t code_size = 0;
};

// Returns the single process-wide 32 KiB all-invalid `SoftTlbEntry` table
// loaded into the pinned TLB base register whenever `cpu.tlb_ptr == nullptr`.
// Because every entry's tags default to `kInvalidTlbTag`, inline SoftTLB fast
// paths miss cleanly into the C++ slow path without a per-access null check.
const SoftTlbEntry* NullTlbFallback() noexcept;

// Allocates a dedicated `JitMemory` page, flattens/relocates `code`, copies the
// bytes under `WriteScope`, invalidates the host I-cache, and resolves
// `enter_label` and `exit_label` against `memory.ExecBase()`.
Result<FinalizedTrampoline> FinalizeTrampolineMemory(asmjit::CodeHolder& code,
                                                     const asmjit::Label& enter_label,
                                                     const asmjit::Label& exit_label,
                                                     const char* component);

}  // namespace prism::jit_trampoline_detail
