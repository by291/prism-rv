#pragma once

// =============================================================================
// jit/jit_target.hpp — Host Architecture JIT Trampoline & Backend Factory
// =============================================================================
//
// Centralizes all host-architecture selection behind a single target-agnostic
// factory so upper layers (`JitExecutionEngine`, `Machine`) never include
// `jit/arm64/...` or `jit/x86_64/...` headers directly:
//   - `CurrentHostArch()`: compile-time host ISA (`ARM64` or `X86_64`).
//   - `HostHasJitBackend()`: compile-time flag indicating whether a native JIT
//     backend is enabled for the active host ISA (`IR_INTERP` works on all).
//   - `GetSharedHostTrampoline()`: returns the process-wide immutable
//     `JitTrampoline` initialized once via `std::call_once` and safely shared
//     across all SMP hart threads.
//   - `CreateHostJitBackend(...)`: creates a per-hart `JitBackend` matching
//     the current host ISA.
// =============================================================================

#include <memory>

#include "core/runtime_helpers.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "jit/jit_backend.hpp"
#include "jit/jit_trampoline.hpp"

namespace prism {

// Host-agnostic codegen configuration forwarded to the active `JitBackend`.
struct JitBackendOptions {
  bool enable_inline_stats = false;  // Emit inline `tlb_hits++` / `indirect_cache_hits++`.
  bool verify_ir = true;             // Run `VerifyIr` inside `Compile` (disabled in production).
};

// Returns the host ISA selected at configure/compile time.
HostArch CurrentHostArch() noexcept;

// Returns true iff this build includes a native JIT backend for the active
// host architecture (`ARM64` and `X86_64`). Hosts returning `false` remain
// fully functional in `IR_INTERP` mode.
inline constexpr bool HostHasJitBackend() noexcept {
#if defined(PRISM_HOST_ARM64) || defined(PRISM_HOST_X86_64)
  return true;
#else
  return false;
#endif
}

// Returns the lazily created, process-wide shared immutable `JitTrampoline`
// for the current host ISA (zero per-hart `JitMemory` duplication).
Result<const JitTrampoline*> GetSharedHostTrampoline();

// Creates a per-hart `JitBackend` bound to `trampoline` and `helpers`.
Result<std::unique_ptr<JitBackend>> CreateHostJitBackend(const JitTrampoline& trampoline,
                                                         const RuntimeHelperTable& helpers,
                                                         JitBackendOptions opts = {});

}  // namespace prism
