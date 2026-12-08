#pragma once

// =============================================================================
// jit/tb_cache.hpp — Single-Hart Translation Block Cache Façade
// =============================================================================
//
// Composes `LocalVaddrCache` (3-bank O(1) generation-stamped virtual-address
// tables + 2048-entry inline `JumpCache`) with `PhysTbIndex` (pointer-stable
// `std::deque<CachedTb>` + `ankerl::unordered_dense::map` physical indices and
// direct-branch patch graph) to provide the complete single-hart TB cache:
//
//   - Zero-Overhead Composition:
//     No mutexes or atomic generation barriers on the single-hart hot path;
//     vaddr lookup, privilege-bank switching, and inline `JumpCache` updates
//     delegate directly to `LocalVaddrCache`, while physical lookup, reverse
//     page tracking, and direct chaining delegate to `PhysTbIndex`.
//   - Unified `TbKey` (`phys_page1` Included):
//     `0x...FFE` page-straddling TBs encode their second 4 KiB physical page
//     directly inside `TbKey`, so `FlushVaddrCache()` clears vaddr mappings and
//     unchains cross-page jumps WITHOUT purging valid physical straddle TBs.
//   - Exact Stats & Flush-Counter Semantics:
//     - `FlushVaddrCache()` increments `VaddrFlushCount()` via `LocalVaddrCache`.
//     - `InvalidatePhysPage()` and `FlushAll()` clear vaddr entries via
//       `LocalVaddrCache::ClearEntries()` WITHOUT inflating `VaddrFlushCount()`.
//     - `Chain()` increments `ChainCount()` and `stats_->direct_chain_hits` only
//       when a new or re-targeted patch is actually applied.
//     - `Insert()` never modifies `stats_->tbs_compiled` (callers count compiles).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <utility>

#include "core/status.hpp"
#include "core/types.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
#include "jit/local_vaddr_cache.hpp"
#include "jit/phys_tb_index.hpp"
#include "jit/tb_types.hpp"

namespace prism {

struct ExecStats;

// Single-hart Translation Block cache composing `LocalVaddrCache` and `PhysTbIndex`.
class TbCache {
 public:
  static constexpr size_t kNumPrivBanks = prism::kNumPrivBanks;

  // Forwarding alias to shared `TbChainKind` for source compatibility.
  using ChainKind = TbChainKind;

  explicit TbCache(CodeCache& code_cache, JitBackend& backend, ExecStats* stats = nullptr);

  TbCache(const TbCache&) = delete;
  TbCache& operator=(const TbCache&) = delete;

  // Single source of truth determining whether `from_tb -> to_tb` may be
  // direct-chained and whether the patched edge requires unchaining on vaddr flush.
  static ChainKind ClassifyChain(const CachedTb& from_tb, const CachedTb& to_tb) noexcept;

  // Selects the active privilege bank (`USER`, `SUPERVISOR`, `MACHINE`) used by
  // `LookupVaddr`, `BindVaddr`, and `JumpCacheData()` without flushing any bank.
  void SetActivePriv(PrivMode priv) noexcept { vaddr_cache_.SetActivePriv(priv); }
  PrivMode ActivePriv() const noexcept { return vaddr_cache_.ActivePriv(); }

  // Fast virtual-address lookup in the active privilege bank.
  CachedTb* LookupVaddr(uint64_t vaddr) const noexcept { return vaddr_cache_.LookupVaddr(vaddr); }

  // Physical-address lookup preserved across `satp` switches / `sfence.vma`.
  CachedTb* LookupPhys(const TbKey& key) const noexcept { return phys_index_.LookupPhys(key); }

  // Looks up the owning `(CachedTb*, exit_slot)` for a direct-branch patch
  // address emitted by `JitBackend` (returns `{nullptr, 0}` if absent).
  std::pair<CachedTb*, uint8_t> LookupPatchOwner(void* patch_addr) const noexcept {
    return phys_index_.LookupPatchOwner(patch_addr);
  }

  // Stores `tb` under `key` (promoting optional `phys_page1` into `key.phys_page1`
  // when not already set on `key`), registers its patch slots and physical page(s)
  // in `PhysTbIndex`, and binds `vaddr` in the active `LocalVaddrCache` bank.
  // Returns `nullptr` if `tb.entry == nullptr`.
  CachedTb* Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb,
                   uint64_t phys_page1 = kInvalidPhysPage);

  // Binds `vaddr` -> `tb` in the active privilege bank's `vaddr_slots` and `jump_cache`.
  void BindVaddr(uint64_t vaddr, CachedTb& tb) { vaddr_cache_.BindVaddr(vaddr, tb); }

  // Refreshes the active privilege bank's inline `JumpCache` slot for `vaddr`
  // (e.g., after a `JumpCache` hash-collision eviction on a `vaddr_slots` hit).
  void UpdateJumpCache(uint64_t vaddr, const CachedTb& tb) noexcept {
    vaddr_cache_.UpdateJumpCache(vaddr, tb);
  }

  // Patches `from_tb.code.exit_patch_addrs[slot]` to jump directly to `to_tb.code.entry`.
  // Captures the original unpatched bytes via `PatchBackup` so `FlushVaddrCache()`
  // and `InvalidatePhysPage()` can restore them through `JitBackend::UnpatchDirectJump`.
  Status Chain(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb);

  // Clears virtual-address mappings across all 3 privilege banks (incrementing
  // `VaddrFlushCount()`), wipes dirty `JumpCache`s, and unchains cross-page
  // direct jumps while preserving valid physical TBs (including `0x...FFE` straddles).
  void FlushVaddrCache();

  // Invalidates and unchains ONLY the TBs whose physical bytes reside on the
  // 4 KiB physical page containing `paddr`, leaving all other pages cached and
  // chained in `CodeCache`. Returns the number of TBs invalidated.
  size_t InvalidatePhysPage(uint64_t paddr);

  // Clears all physical indices, vaddr/`JumpCache` banks, and resets `CodeCache`.
  void FlushAll();

  JumpCacheEntry* JumpCacheData() noexcept { return vaddr_cache_.JumpCacheData(); }
  const JumpCacheEntry* JumpCacheData() const noexcept { return vaddr_cache_.JumpCacheData(); }

  JumpCacheEntry* JumpCacheData(PrivMode priv) noexcept { return vaddr_cache_.JumpCacheData(priv); }
  const JumpCacheEntry* JumpCacheData(PrivMode priv) const noexcept {
    return vaddr_cache_.JumpCacheData(priv);
  }

  // Exact count of live (non-invalidated) `CachedTb` instances in the cache,
  // including multiple non-`pcrel` VA aliases that share a `TbKey`.
  size_t TbCount() const noexcept { return phys_index_.LiveTbCount(); }

  // Active number of live patch-owner slots tracked in `PhysTbIndex`.
  size_t PatchOwnerCount() const noexcept { return phys_index_.PatchOwnerCount(); }

  uint64_t ChainCount() const noexcept { return chain_count_; }
  uint64_t FlushCount() const noexcept { return flush_count_; }
  uint64_t VaddrFlushCount() const noexcept { return vaddr_cache_.VaddrFlushCount(); }
  uint64_t PageInvalidationCount() const noexcept { return page_invalidation_count_; }

  static constexpr size_t JumpCacheIndex(uint64_t vaddr) noexcept {
    return prism::JumpCacheIndex(vaddr);
  }

  static constexpr size_t PrivBankIndex(PrivMode priv) noexcept {
    return prism::PrivBankIndex(priv);
  }

 private:
  CodeCache& code_cache_;
  JitBackend& backend_;
  ExecStats* stats_ = nullptr;

  LocalVaddrCache vaddr_cache_;
  PhysTbIndex phys_index_;

  uint64_t chain_count_ = 0;
  uint64_t flush_count_ = 0;
  uint64_t page_invalidation_count_ = 0;
};

}  // namespace prism
