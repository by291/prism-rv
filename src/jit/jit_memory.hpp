#pragma once

// =============================================================================
// jit/jit_memory.hpp — Executable MAP_JIT Memory & W^X Scope Abstraction
// =============================================================================
//
// Abstracts host virtual memory allocated for JIT machine code on Apple
// Silicon (`MAP_JIT` with per-thread `W^X` protection):
//   - Allocates page-aligned `PROT_READ | PROT_WRITE | PROT_EXEC` memory via
//     `mmap(..., MAP_JIT, ...)` and frees it automatically on destruction.
//   - Provides `JitMemory::WriteScope`, an RAII guard toggling macOS per-thread
//     JIT write protection (`pthread_jit_write_protect_np`) with safe nesting
//     via a `thread_local` recursion depth counter.
//   - Exposes `invalidate_icache` wrapping `sys_icache_invalidate` so modified
//     instructions become visible to instruction fetch immediately.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"

namespace prism {

// Owns a page-aligned `MAP_JIT` executable memory region.
class JitMemory {
  public:
    // RAII guard disabling per-thread JIT write protection while in scope and
    // restoring execute-only protection when the outermost scope exits.
    class WriteScope {
      public:
        WriteScope() noexcept;
        ~WriteScope() noexcept;

        WriteScope(const WriteScope&) = delete;
        WriteScope& operator=(const WriteScope&) = delete;
        WriteScope(WriteScope&&) = delete;
        WriteScope& operator=(WriteScope&&) = delete;
    };

    // Allocates a `MAP_JIT` region rounded up to host OS page size (`0` yields
    // an empty null region). Returns an error `Status` on allocation failure.
    static Result<JitMemory> Create(size_t size_bytes);

    JitMemory() noexcept = default;
    ~JitMemory();

    JitMemory(const JitMemory&) = delete;
    JitMemory& operator=(const JitMemory&) = delete;
    JitMemory(JitMemory&& other) noexcept;
    JitMemory& operator=(JitMemory&& other) noexcept;

    uint8_t* Base() const noexcept { return base_; }
    size_t Size() const noexcept { return size_; }

    // Synchronizes D-cache and invalidates I-cache over `[ptr, ptr + len)`.
    static void InvalidateIcache(void* ptr, size_t len) noexcept;

  private:
    JitMemory(uint8_t* base, size_t size) noexcept : base_(base), size_(size) {}

    uint8_t* base_ = nullptr;  // Base virtual address of the `MAP_JIT` mapping.
    size_t size_ = 0;          // Page-aligned byte size of the mapping.
};

}  // namespace prism
