#pragma once

// =============================================================================
// jit/jit_memory.hpp — Cross-Platform Dual-View Executable JIT Memory & W^X
// =============================================================================
//
// Abstracts host virtual memory allocated for JIT machine code across OSes:
//   - Exposes separate executable (`ExecBase()`) and writable (`WritableBase()`)
//     views plus `ToWritable(exec_ptr)` translation so callers never write
//     through an execute-only mapping on Linux while staying zero-overhead on
//     macOS Apple Silicon `MAP_JIT`.
//   - Provides `JitMemory::WriteScope(JitMemory&)`, an RAII guard bracketing
//     writes:
//       * macOS Apple Silicon (`MAP_JIT`): toggles per-thread W^X protection
//         (`pthread_jit_write_protect_np`) with safe `thread_local` nesting.
//       * Linux dual-mapping (`memfd_create` RX + RW): zero-cost no-op.
//   - Exposes `InvalidateIcache(exec_ptr, len)` to synchronize D-cache/I-cache
//     on architectures with non-coherent instruction caches (`ARM64`).
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"

namespace prism {

// Owns a page-aligned executable JIT memory region with explicit RX/RW views.
class JitMemory {
 public:
  // RAII guard enabling writes to `mem` while in scope and restoring execute
  // protection when the outermost scope exits (no-op on dual-mapped Linux).
  class WriteScope {
   public:
    explicit WriteScope(JitMemory& mem) noexcept;
    ~WriteScope() noexcept;

    WriteScope(const WriteScope&) = delete;
    WriteScope& operator=(const WriteScope&) = delete;
    WriteScope(WriteScope&&) = delete;
    WriteScope& operator=(WriteScope&&) = delete;
  };

  // Allocates an executable JIT region rounded up to host OS page size (`0`
  // yields an empty null region). Returns an error `Status` on failure.
  static Result<JitMemory> Create(size_t size_bytes);

  JitMemory() noexcept = default;
  ~JitMemory();

  JitMemory(const JitMemory&) = delete;
  JitMemory& operator=(const JitMemory&) = delete;
  JitMemory(JitMemory&& other) noexcept;
  JitMemory& operator=(JitMemory&& other) noexcept;

  // Executable base pointer (entry points, branch targets, I-cache flushes).
  uint8_t* ExecBase() const noexcept { return exec_base_; }

  // Writable base pointer (equals `ExecBase()` on macOS `MAP_JIT`; separate
  // `PROT_READ | PROT_WRITE` alias on Linux dual-mapping).
  uint8_t* WritableBase() const noexcept { return write_base_; }

  // Page-aligned byte size of the mapping.
  size_t Size() const noexcept { return size_; }

  // Translates an executable pointer inside `[ExecBase(), ExecBase() + Size())`
  // to its writable alias, or returns `nullptr` if `exec_ptr` is out of range.
  uint8_t* ToWritable(void* exec_ptr) const noexcept;

  // Synchronizes D-cache and invalidates I-cache over `[exec_ptr, exec_ptr + len)`.
  static void InvalidateIcache(void* exec_ptr, size_t len) noexcept;

 private:
  JitMemory(uint8_t* exec_base, uint8_t* write_base, size_t size) noexcept
      : exec_base_(exec_base), write_base_(write_base), size_(size) {}

  uint8_t* exec_base_ = nullptr;   // Executable view (`RX` on Linux, `MAP_JIT` on macOS).
  uint8_t* write_base_ = nullptr;  // Writable view (`RW` on Linux, equals `exec_base_` on macOS).
  size_t size_ = 0;                // Page-aligned byte size of the mapping.
};

}  // namespace prism
