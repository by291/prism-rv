#pragma once

// =============================================================================
// jit/tb_types.hpp — Pure Data Types for Translation Block Caches & Chaining
// =============================================================================
//
// Acyclic foundation header shared by `LocalVaddrCache`, `PhysTbIndex`,
// `TbCache`, `SharedTbStore`, and `JitExecutionEngine`:
//   - Inline `JumpCache` geometry (`kJumpCacheSize`, `JumpCacheEntry`, and its
//     ABI layout `static_assert`s consumed by ARM64/x86_64 indirect-exit stubs).
//   - Unified physical `TbKey` (incorporating `phys_page1` so `0x...FFE`
//     page-straddling TBs across distinct COW/AS second pages never collide),
//     canonicalization (`NormalizeTbKey`), and padding-free `TbKeyHash`
//     (`is_avalanching = void` for `ankerl::unordered_dense::map`).
//   - Pointer-stable `CachedTb` descriptor separating backend `CompiledTb`
//     metadata from physical-page residency, atomic SMP invalidation state, and
//     private O(1) swap-and-pop reverse indices.
//   - `TbChainKind` & `ClassifyTbChain`: single source of truth determining
//     direct-branch chaining legality and cross-page unchaining requirements.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/tb_spec_flags.hpp"
#include "core/types.hpp"
#include "jit/jit_backend.hpp"

namespace prism {

// Sentinel `vaddr` with low bit set; even RISC-V instruction PCs (`bit 0 == 0`)
// can never match it (including valid address `0`).
inline constexpr uint64_t kInvalidJumpVaddr = ~uint64_t{0};

// Fixed capacity of each direct-mapped inline `JumpCache` (must be power of 2
// matching `(vaddr >> 1) & 0x7FF` inline JIT probing).
inline constexpr size_t kJumpCacheSize = 2048;
inline constexpr size_t kJumpCacheIndexMask = kJumpCacheSize - 1U;

// Number of independent privilege-mode vaddr/`JumpCache` banks (`U`, `S`, `M`).
inline constexpr size_t kNumPrivBanks = 3;

// Direct-mapped indirect-branch cache index for guest PC `vaddr`.
constexpr size_t JumpCacheIndex(uint64_t vaddr) noexcept {
  return static_cast<size_t>((vaddr >> 1) & kJumpCacheIndexMask);
}

// Maps architectural `PrivMode` (`U=0`, `S=1`, `M=3`) onto dense bank `[0..2]`.
constexpr size_t PrivBankIndex(PrivMode priv) noexcept {
  if (priv == PrivMode::USER) {
    return 0U;
  }
  if (priv == PrivMode::SUPERVISOR) {
    return 1U;
  }
  return 2U;
}

// Direct-mapped indirect-branch cache entry read inline by JIT `ExitIndirect`.
struct alignas(16) JumpCacheEntry {
  uint64_t vaddr = kInvalidJumpVaddr;
  void* tb_entry = nullptr;
};

static_assert(std::is_standard_layout_v<JumpCacheEntry>,
              "JumpCacheEntry must remain standard-layout for JIT offsetof");
static_assert(std::is_trivially_copyable_v<JumpCacheEntry>,
              "JumpCacheEntry must remain trivially copyable");
static_assert(sizeof(JumpCacheEntry) == 16,
              "JumpCacheEntry must be 16 bytes for JIT lsl #4 indexing");
static_assert(alignof(JumpCacheEntry) == 16, "JumpCacheEntry must be 16-byte aligned");
static_assert(offsetof(JumpCacheEntry, vaddr) == 0);
static_assert(offsetof(JumpCacheEntry, tb_entry) == 8);

// Unified physical Translation Block cache key identifying compiled code
// independent of VA alias. Includes normalized `phys_page1` (`kInvalidPhysPage`
// for non-straddling TBs) so `0x...FFE` straddles spanning distinct second
// physical pages (e.g., COW or separate address spaces) never collide.
struct TbKey {
  uint64_t phys_pc = 0;
  PrivMode priv = PrivMode::MACHINE;
  uint32_t flags = 0;
  uint64_t phys_page1 = kInvalidPhysPage;

  bool operator==(const TbKey&) const noexcept = default;
};

// Canonicalizes `key.phys_page1` to a 4 KiB page base, collapsing it to
// `kInvalidPhysPage` whenever absent or identical to `key.phys_pc & ~kPageMask`.
// All `PhysTbIndex` lookups and insertions normalize through this function so
// non-aligned or redundant `phys_page1` arguments map to the exact same key.
constexpr TbKey NormalizeTbKey(const TbKey& key) noexcept {
  const uint64_t page0 = key.phys_pc & ~kPageMask;
  uint64_t norm_page1 = kInvalidPhysPage;

  if (key.phys_page1 != kInvalidPhysPage) {
    const uint64_t page1 = key.phys_page1 & ~kPageMask;
    if (page1 != page0) {
      norm_page1 = page1;
    }
  }

  return TbKey{key.phys_pc, key.priv, key.flags, norm_page1};
}

// Full-avalanche hash functor for `TbKey` used by `PhysTbIndex::phys_table_`.
// Hashes fields explicitly (never reading uninitialized struct padding bytes)
// and declares `is_avalanching` so `ankerl::unordered_dense::map` skips
// redundant inner mixing.
struct TbKeyHash {
  using is_avalanching = void;

  size_t operator()(const TbKey& key) const noexcept {
    uint64_t h = key.phys_pc;
    h ^= (static_cast<uint64_t>(key.priv) << 56) | static_cast<uint64_t>(key.flags);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;

    if (key.phys_page1 != kInvalidPhysPage) {
      h ^= key.phys_page1 * 0x9e3779b97f4a7c15ULL;
      h ^= h >> 30;
      h *= 0xbf58476d1ce4e5b9ULL;
      h ^= h >> 27;
      h *= 0x94d049bb133111ebULL;
      h ^= h >> 31;
    }

    return static_cast<size_t>(h);
  }
};

// Classification of a direct-chaining edge between two `CachedTb`s, shared
// across `PhysTbIndex::Chain`, `TbCache`, `SharedTbStore`, and `JitExecutionEngine`.
enum class TbChainKind : uint8_t {
  DISALLOWED = 0,  // Cannot direct-chain (invalidated, pcrel mismatch, or cross-page pcrel).
  SAME_PAGE = 1,   // Safe to preserve across `FlushVaddrCache()`.
  CROSS_PAGE = 2,  // Must be unchained on `FlushVaddrCache()` (cross-page or `0xFFE` straddle).
};

// Cache-resident Translation Block descriptor owned inside pointer-stable
// `std::deque<CachedTb>` storage (`PhysTbIndex::tbs_`). Separates pure backend
// output (`code`) from physical-page residency, atomic invalidation state, and
// private O(1) swap-and-pop reverse-index bookkeeping.
struct CachedTb {
  CompiledTb code{};
  uint64_t phys_page0 = kInvalidPhysPage;
  uint64_t phys_page1 = kInvalidPhysPage;
  // Atomic so lock-free per-hart readers (`LocalVaddrCache`, `RunSlice`) never
  // data-race with concurrent `SharedTbStore::InvalidatePhysPage` writers.
  std::atomic<bool> invalidated{false};

  bool IsInvalidated() const noexcept { return invalidated.load(std::memory_order_acquire); }
  void MarkInvalidated() noexcept { invalidated.store(true, std::memory_order_release); }

 private:
  friend class PhysTbIndex;
  friend class TbCache;
  friend class SharedTbStore;

  static constexpr uint32_t kInvalidListIdx = ~uint32_t{0};

  TbKey key_{};
  uint32_t page0_idx_ = kInvalidListIdx;
  uint32_t page1_idx_ = kInvalidListIdx;
  uint32_t straddle_idx_ = kInvalidListIdx;
};

// Single source of truth determining whether `from_tb -> to_tb` may be
// direct-chained and whether the patched edge requires unchaining on vaddr flush.
inline TbChainKind ClassifyTbChain(const CachedTb& from_tb, const CachedTb& to_tb) noexcept {
  if (from_tb.IsInvalidated() || to_tb.IsInvalidated() || from_tb.code.entry == nullptr ||
      to_tb.code.entry == nullptr) {
    return TbChainKind::DISALLOWED;
  }

  // Never direct-chain between a PC-relative TB and a non-PC-relative TB (e.g.
  // a `0x...FFE` straddle TB) or across distinct physical pages for PC-relative
  // TBs: direct jump bypasses `pc_page_base` updates and would feed a stale
  // virtual page base into `to_tb`.
  if (from_tb.code.pcrel != to_tb.code.pcrel) {
    return TbChainKind::DISALLOWED;
  }

  const bool from_straddle = ((from_tb.code.start_pc & kPageMask) == kStraddlePageOffset);
  const bool to_straddle = ((to_tb.code.start_pc & kPageMask) == kStraddlePageOffset);

  if (from_tb.code.pcrel) {
    if (from_tb.phys_page0 == kInvalidPhysPage || from_tb.phys_page0 != to_tb.phys_page0) {
      return TbChainKind::DISALLOWED;
    }

    // Same-page PC-relative edges depend only on the shared 4 KiB physical page
    // (`phys_page0`) and survive `FlushVaddrCache()` across ASLR mappings.
    return (from_straddle || to_straddle) ? TbChainKind::CROSS_PAGE : TbChainKind::SAME_PAGE;
  }

  // Non-`pcrel` edges crossing a 4 KiB VA page or touching a `0x...FFE` straddle
  // TB must be unchained on `satp` / `sfence.vma` flushes.
  const bool cross_page =
      ((from_tb.code.start_pc & ~kPageMask) != (to_tb.code.start_pc & ~kPageMask)) ||
      from_straddle || to_straddle;
  return cross_page ? TbChainKind::CROSS_PAGE : TbChainKind::SAME_PAGE;
}

}  // namespace prism
