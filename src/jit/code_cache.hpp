#pragma once

// =============================================================================
// jit/code_cache.hpp — Bump-Allocated Executable JIT Code Cache
// =============================================================================
//
// Manages a contiguous dual-view executable code buffer (`JitMemory`) for
// compiled Translation Blocks (TBs):
//   - Default capacity is 64 MiB, guaranteeing every direct branch between two
//     TBs inside the cache fits in ARM64's +-128 MiB `B` and x86_64's +-2 GiB
//     `jmp rel32` instruction ranges.
//   - `Emit` and `PatchBytes` translate executable addresses through
//     `JitMemory::WritableBase()` / `ToWritable()`, bracket writes inside
//     `JitMemory::WriteScope`, and flush instruction caches on the executable
//     address span.
//   - `BeginBatchPatch()` lets `TbCache` coalesce W^X toggles across multi-edge
//     unchaining loops without touching `JitMemory` directly.
//   - `Reset()` rewinds the bump cursor to 0 on `fence.i` / SMC invalidation;
//     the shared `JitTrampoline` owns separate `JitMemory` and is never affected.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"
#include "jit/jit_memory.hpp"

namespace prism {

// Contiguous bump-allocated executable code buffer for compiled TBs.
class CodeCache {
 public:
  // RAII guard coalescing per-thread W^X transitions across batched `PatchBytes`
  // calls (no-op on dual-mapped Linux; nested `WriteScope` on macOS `MAP_JIT`).
  class BatchPatchScope {
   public:
    explicit BatchPatchScope(JitMemory& mem) noexcept : scope_(mem) {}

    BatchPatchScope(const BatchPatchScope&) = delete;
    BatchPatchScope& operator=(const BatchPatchScope&) = delete;
    BatchPatchScope(BatchPatchScope&&) = delete;
    BatchPatchScope& operator=(BatchPatchScope&&) = delete;

   private:
    JitMemory::WriteScope scope_;
  };

  static constexpr size_t kDefaultCapacityBytes = 64ULL * 1024ULL * 1024ULL;

  static Result<CodeCache> Create(size_t capacity_bytes = kDefaultCapacityBytes);

  CodeCache(const CodeCache&) = delete;
  CodeCache& operator=(const CodeCache&) = delete;
  CodeCache(CodeCache&& other) noexcept;
  CodeCache& operator=(CodeCache&& other) noexcept;

  // Appends `len` bytes of machine code aligned to `align` bytes. Returns the
  // executable start pointer inside the cache, or `nullptr` if full.
  uint8_t* Emit(const uint8_t* bytes, size_t len, size_t align = 16);

  // Overwrites `len` arbitrary bytes at executable address `exec_addr` inside
  // the active emitted range under W^X and flushes I-cache on `[exec_addr, +len)`.
  // Imposes no instruction-alignment restriction (supports 4B ARM64 & 5B x86_64).
  Status PatchBytes(void* exec_addr, const void* data, size_t len);

  // Atomically overwrites one 4-byte-aligned 32-bit word at `exec_addr` inside
  // the active emitted range using `std::atomic_ref<uint32_t>` (release) under
  // W^X and flushes I-cache. Used for concurrent-safe SMP direct-jump patching
  // (ARM64 4-byte `B` and x86_64 4-byte-aligned `jmp rel32` displacement).
  Status PatchU32Atomic(void* exec_addr, uint32_t value);

  // Copies `len` bytes from executable address `exec_addr` inside the active
  // emitted range into `out` (used by `JitBackend` to capture `PatchBackup`).
  Status ReadBytes(const void* exec_addr, void* out, size_t len) const;

  // Opens a batched W^X write scope for bulk patching/unchaining in `TbCache`.
  BatchPatchScope BeginBatchPatch() noexcept { return BatchPatchScope(memory_); }

  // Rewinds the bump allocator cursor to 0 without unmapping backing memory.
  void Reset() noexcept { used_ = 0; }

  uint8_t* Base() const noexcept { return memory_.ExecBase(); }
  size_t UsedBytes() const noexcept { return used_; }
  size_t CapacityBytes() const noexcept { return capacity_; }
  size_t RemainingBytes() const noexcept { return capacity_ - used_; }

  // Returns `true` iff `exec_addr` falls within `[Base(), Base() + CapacityBytes())`.
  bool Contains(const void* exec_addr) const noexcept;

  // Returns `true` iff `[exec_addr, exec_addr + len)` lies completely within
  // the active emitted range `[Base(), Base() + UsedBytes())`.
  bool ContainsActiveSpan(const void* exec_addr, size_t len) const noexcept;

 private:
  CodeCache(JitMemory memory, size_t capacity_bytes) noexcept
      : memory_(std::move(memory)), capacity_(capacity_bytes) {}

  JitMemory memory_;     // Underlying dual-view executable buffer.
  size_t capacity_ = 0;  // Requested logical capacity in bytes (`<= memory_.Size()`).
  size_t used_ = 0;      // Current bump offset in bytes.
};

}  // namespace prism
