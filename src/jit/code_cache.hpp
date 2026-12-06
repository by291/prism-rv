#pragma once

// =============================================================================
// jit/code_cache.hpp — Bump-Allocated Executable JIT Code Cache
// =============================================================================
//
// Manages a contiguous `MAP_JIT` code buffer (`JitMemory`) for compiled
// Translation Blocks (TBs):
//   - Default capacity is 64 MiB, guaranteeing every direct branch between two
//     TBs inside the cache fits in ARM64's +-128 MiB `B` instruction range.
//   - `emit` and `patch_u32` automatically bracket writes inside
//     `JitMemory::WriteScope` and flush instruction caches via
//     `JitMemory::invalidate_icache`.
//   - `reset` rewinds the bump cursor to 0 on `fence.i` / SMC invalidation;
//     `Arm64Trampoline` owns separate `JitMemory` and is never affected.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"
#include "jit/jit_memory.hpp"

namespace prism {

// Contiguous bump-allocated executable code buffer for compiled TBs.
class CodeCache {
  public:
    static constexpr size_t kDefaultCapacityBytes = 64ULL * 1024ULL * 1024ULL;

    static Result<CodeCache> Create(size_t capacity_bytes = kDefaultCapacityBytes);

    CodeCache(const CodeCache&) = delete;
    CodeCache& operator=(const CodeCache&) = delete;
    CodeCache(CodeCache&& other) noexcept;
    CodeCache& operator=(CodeCache&& other) noexcept;

    // Appends `len` bytes of machine code aligned to `align` bytes. Returns the
    // start pointer inside the cache, or `nullptr` if capacity would be exceeded.
    uint8_t* Emit(const uint8_t* bytes, size_t len, size_t align = 16);

    // Atomically overwrites one 4-byte aligned instruction at `target_addr`
    // inside the active cache region under `W^X` and flushes I-cache.
    Status PatchU32(void* target_addr, uint32_t insn);

    // Rewinds the bump allocator cursor to 0 without unmapping backing memory.
    void Reset() noexcept { used_ = 0; }

    uint8_t* Base() const noexcept { return memory_.Base(); }
    size_t UsedBytes() const noexcept { return used_; }
    size_t CapacityBytes() const noexcept { return capacity_; }
    size_t RemainingBytes() const noexcept { return capacity_ - used_; }

    // Returns `true` iff `addr` falls within `[base(), base() + capacity_bytes())`.
    bool Contains(const void* addr) const noexcept;

  private:
    CodeCache(JitMemory memory, size_t capacity_bytes) noexcept
        : memory_(std::move(memory)), capacity_(capacity_bytes) {}

    JitMemory memory_;     // Underlying `MAP_JIT` executable buffer.
    size_t capacity_ = 0;  // Requested logical capacity in bytes (`<= memory_.size()`).
    size_t used_ = 0;      // Current bump offset in bytes.
};

}  // namespace prism
