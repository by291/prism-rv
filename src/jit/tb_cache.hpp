#pragma once

// =============================================================================
// jit/tb_cache.hpp — Translation Block Cache, Direct Chaining, & JumpCache
// =============================================================================
//
// Coordinates compiled Translation Block (`CompiledTb`) lookup, direct branch
// patching (`chain`), inline indirect jump caching (`JumpCache`), and
// address-space / SMC invalidation (`flush_vaddr_cache`, `flush_all`):
//
//   - `JumpCacheEntry`: 16-byte, 16-byte-aligned `{vaddr, tb_entry}` slot
//     forming the 2048-entry direct-mapped array pointed to by
//     `CpuState::jump_cache_ptr`. Probed directly in ARM64 assembly on
//     `ExitIndirect` using `(vaddr >> 1) & 0x7FF` + `ldp` + `lsl #4`.
//   - `TbKey`: `{phys_pc, priv, flags}` physical translation cache key so shared
//     code pages (e.g., kernel text across Sv39 `satp` switches) retain their
//     compiled machine code across `flush_vaddr_cache()`.
//   - `TbCache`:
//       * `lookup_vaddr` / `lookup_phys` / `insert` / `bind_vaddr`
//       * `chain`: overwrites `from_tb.exit_patch_addrs[slot]` in place with a
//         direct ARM64 `B` to `to_tb.entry`, tracking cross-4 KiB-page edges so
//         `flush_vaddr_cache()` restores their original exit stubs without
//         flushing the entire `CodeCache`.
//       * `flush_vaddr_cache()`: clears `vaddr_slots_`, invalidates `jump_cache_`,
//         and unchains cross-page direct branches (called on `satp`/`sfence.vma`).
//       * `flush_all()`: resets `CodeCache`, clears `phys_map_`, `vaddr_slots_`,
//         and `jump_cache_` (called on `fence.i`, SMC, or cache exhaustion).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "core/status.hpp"
#include "core/types.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"

namespace prism {

struct ExecStats;

// Sentinel `vaddr` with low bit set; even RISC-V instruction PCs (`bit 0 == 0`)
// can never match it (including valid address `0`).
inline constexpr uint64_t kInvalidJumpVaddr = ~uint64_t{0};

// Fixed capacity of the direct-mapped inline `JumpCache` (must be power of 2
// matching `ubfx x17, x0, #1, #11` in `Arm64Backend`).
inline constexpr size_t kJumpCacheSize = 2048;
inline constexpr size_t kJumpCacheIndexMask = kJumpCacheSize - 1U;

// Direct-mapped indirect-branch cache entry read inline by ARM64 `ExitIndirect`.
struct alignas(16) JumpCacheEntry {
    uint64_t vaddr = kInvalidJumpVaddr;
    void* tb_entry = nullptr;
};

static_assert(std::is_standard_layout_v<JumpCacheEntry>,
              "JumpCacheEntry must remain standard-layout for ARM64 JIT offsetof");
static_assert(std::is_trivially_copyable_v<JumpCacheEntry>,
              "JumpCacheEntry must remain trivially copyable");
static_assert(sizeof(JumpCacheEntry) == 16,
              "JumpCacheEntry must be 16 bytes for ARM64 ldp + lsl #4 indexing");
static_assert(alignof(JumpCacheEntry) == 16, "JumpCacheEntry must be 16-byte aligned");
static_assert(offsetof(JumpCacheEntry, vaddr) == 0);
static_assert(offsetof(JumpCacheEntry, tb_entry) == 8);

// Physical Translation Block cache key identifying code independent of VA alias.
struct TbKey {
    uint64_t phys_pc = 0;
    PrivMode priv = PrivMode::MACHINE;
    uint32_t flags = 0;

    bool operator==(const TbKey&) const noexcept = default;
};

// Hash functor for `TbKey` used by `TbCache::phys_map_`.
struct TbKeyHash {
    size_t operator()(const TbKey& key) const noexcept {
        uint64_t h = key.phys_pc;
        h ^= (static_cast<uint64_t>(key.priv) << 56) | static_cast<uint64_t>(key.flags);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return static_cast<size_t>(h);
    }
};

// Manages compiled Translation Blocks, direct branch chaining, and `JumpCache`.
class TbCache {
  public:
    explicit TbCache(CodeCache& code_cache, JitBackend& backend, ExecStats* stats = nullptr);

    TbCache(const TbCache&) = delete;
    TbCache& operator=(const TbCache&) = delete;

    // Fast virtual-address lookup cleared on `flush_vaddr_cache()` / `flush_all()`.
    CompiledTb* LookupVaddr(uint64_t vaddr) const;

    // Physical-address lookup preserved across `satp` switches / `sfence.vma`.
    CompiledTb* LookupPhys(const TbKey& key) const;

    // Stores `tb` under `key` and binds `vaddr` in both `vaddr_slots_` and `jump_cache_`.
    // When `tb` is a `0x...FFE` page-straddling 32-bit instruction, pass `phys_page1`
    // (the second physical page) so `InvalidatePhysPage` on either page evicts it.
    // Returns `nullptr` if `tb.entry == nullptr`.
    CompiledTb* Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb,
                       uint64_t phys_page1 = kInvalidPhysPage);

    // Binds `vaddr` -> `tb` in `vaddr_slots_` and `jump_cache_` (e.g., after a `lookup_phys` hit).
    void BindVaddr(uint64_t vaddr, CompiledTb& tb);

    // Patches `from_tb.exit_patch_addrs[slot]` to jump directly to `to_tb.entry`.
    // Records cross-page patches so `flush_vaddr_cache()` can unchain them safely.
    Status Chain(CompiledTb& from_tb, uint8_t slot, const CompiledTb& to_tb);

    // Clears virtual-address mappings, invalidates `jump_cache_`, and unchains any
    // cross-4 KiB-page direct jumps (called on `satp` write or `sfence.vma`).
    void FlushVaddrCache();

    // Invalidates and unchains ONLY the TBs whose physical bytes reside on the
    // 4 KiB physical page containing `paddr`, leaving all other pages cached and
    // chained in `CodeCache`. Returns the number of TBs invalidated.
    size_t InvalidatePhysPage(uint64_t paddr);

    // Resets `CodeCache` and clears all TB maps, patch records, and `jump_cache_`
    // (called on `CodeCache` exhaustion or explicit full reset).
    void FlushAll();

    JumpCacheEntry* JumpCacheData() noexcept { return jump_cache_.data(); }
    const JumpCacheEntry* JumpCacheData() const noexcept { return jump_cache_.data(); }

    size_t TbCount() const noexcept { return phys_map_.size(); }
    uint64_t ChainCount() const noexcept { return chain_count_; }
    uint64_t FlushCount() const noexcept { return flush_count_; }
    uint64_t VaddrFlushCount() const noexcept { return vaddr_flush_count_; }
    uint64_t PageInvalidationCount() const noexcept { return page_invalidation_count_; }

    static constexpr size_t JumpCacheIndex(uint64_t vaddr) noexcept {
        return static_cast<size_t>((vaddr >> 1) & kJumpCacheIndexMask);
    }

  private:
    struct VaddrSlot {
        uint64_t vaddr = 0;
        uint64_t gen = 0;
        CompiledTb* tb = nullptr;
    };

    struct PatchedEdge {
        uint32_t orig_insn = 0;
        void* target_entry = nullptr;
        bool cross_page = false;
    };

    void ClearJumpCache() noexcept;
    void InvalidateVaddrSlots() noexcept;
    void RehashVaddrSlots(size_t new_capacity);
    void DetachIncomingPatch(void* target_entry, void* patch_addr);
    void DetachTbFromPage(uint64_t page_base, const CompiledTb* tb);

    CodeCache& code_cache_;
    JitBackend& backend_;
    ExecStats* stats_ = nullptr;

    // Arena owning `CompiledTb` descriptors so pointers remain stable across inserts.
    std::deque<CompiledTb> tbs_;
    std::unordered_map<const CompiledTb*, TbKey> tb_keys_;
    std::unordered_map<TbKey, CompiledTb*, TbKeyHash> phys_map_;
    std::unordered_map<uint64_t, std::vector<CompiledTb*>> page_tbs_;
    std::vector<TbKey> straddle_phys_keys_;
    std::vector<VaddrSlot> vaddr_slots_;
    uint64_t vaddr_gen_ = 1;
    size_t vaddr_count_ = 0;

    // Tracks patched direct-exit slots (forward) and incoming edges per target
    // entry (reverse) so both `FlushVaddrCache` and `InvalidatePhysPage` can
    // restore original exit stubs without flushing the entire `CodeCache`.
    std::unordered_map<void*, PatchedEdge> active_patches_;
    std::unordered_map<void*, std::vector<void*>> incoming_patches_;
    std::vector<void*> cross_page_addrs_;

    alignas(16) std::array<JumpCacheEntry, kJumpCacheSize> jump_cache_{};
    bool jump_cache_dirty_ = true;

    uint64_t chain_count_ = 0;
    uint64_t flush_count_ = 0;
    uint64_t vaddr_flush_count_ = 0;
    uint64_t page_invalidation_count_ = 0;
};

}  // namespace prism
