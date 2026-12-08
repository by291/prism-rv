#pragma once

// =============================================================================
// jit/phys_tb_index.hpp — Shared Physical TB Index & Direct-Branch Patch Graph
// =============================================================================
//
// Non-locking physical Translation Block index shared by single-hart `TbCache`
// (zero mutex overhead) and multi-hart `SharedTbStore` (guarded by `mu_`):
//
//   - Pointer-Stable Storage (`std::deque<CachedTb>`):
//     `CachedTb` holds a non-movable `std::atomic<bool> invalidated` and raw
//     `CachedTb*` pointers are cached in `LocalVaddrCache`, `page_tbs_`, and
//     `patch_owner_table_`. `std::deque::emplace_back()` never invalidates
//     element addresses; only `Clear()` (on full code-cache flush / safepoint)
//     destroys elements.
//   - Contiguous Dense Hashing (`ankerl::unordered_dense::map`):
//     Replaces four hand-rolled open-addressed tables and six node-allocating
//     `std::unordered_map`s with five flat dense maps (`phys_table_`,
//     `patch_owner_table_`, `page_tbs_`, `active_patches_`, `incoming_patches_`)
//     keyed on normalized `TbKey` (including `phys_page1`) and host pointers.
//   - O(1) Page-Granular SMC Invalidation & Direct-Branch Unchaining:
//     Every `CachedTb` stores its exact slot index inside `page_tbs_[phys_page0]`
//     and optional `page_tbs_[phys_page1]`, and every `PatchedEdge` stores its
//     exact slot index inside `incoming_patches_[target_entry]`, enabling strict
//     O(1) swap-and-pop removal without linear scans or dangling patch pointers.
// =============================================================================

#include <ankerl/unordered_dense.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

#include "core/status.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
#include "jit/tb_types.hpp"

namespace prism {

// Non-locking physical TB store, reverse page index, and direct-branch patch graph.
class PhysTbIndex {
 public:
  PhysTbIndex();

  PhysTbIndex(const PhysTbIndex&) = delete;
  PhysTbIndex& operator=(const PhysTbIndex&) = delete;

  // Normalizes `key` and returns the live `CachedTb*` currently indexed under it,
  // or `nullptr` if absent or already invalidated.
  CachedTb* LookupPhys(const TbKey& key) const noexcept;

  // Looks up the live `(CachedTb*, exit_slot)` owning direct-branch `patch_addr`.
  // Returns `{nullptr, 0}` if absent or already invalidated.
  std::pair<CachedTb*, uint8_t> LookupPatchOwner(void* patch_addr) const noexcept;

  // Stores `tb` under `NormalizeTbKey(key)`, registers its 4 KiB physical page(s)
  // and direct-exit patch slots, and returns the pointer-stable `CachedTb*`.
  //
  // Idempotent when an already-live entry at `NormalizeTbKey(key)` has the exact
  // same `tb.entry`. When a distinct `tb.entry` shares the same `TbKey` (e.g., a
  // second non-`pcrel` VA alias), both `CachedTb` records coexist cleanly in
  // `tbs_`, `page_tbs_`, and `patch_owner_table_`, while `phys_table_[norm_key]`
  // points to the newest entry. Returns `nullptr` if `tb.entry == nullptr`.
  CachedTb* Insert(const TbKey& key, const CompiledTb& tb);

  // Patches `from_tb.code.exit_patch_addrs[slot]` to jump directly to
  // `to_tb.code.entry`. Validates `ClassifyTbChain(from_tb, to_tb)` and rejects
  // `TbChainKind::CROSS_PAGE` edges when `!allow_cross_page`.
  //
  // Preserves the original unpatched `PatchBackup` across re-targeting so
  // subsequent `UnchainCrossPage()` or `InvalidatePhysPage()` restores the true
  // unchained stub bytes. Sets `*newly_chained_out = true` iff a patch was
  // applied (new edge or re-targeted edge), and `false` on no-op or error.
  Status Chain(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb, bool allow_cross_page,
               JitBackend& backend, CodeCache& code_cache, bool* newly_chained_out = nullptr);

  // Restores every active cross-page direct-branch patch inside a single batched
  // `CodeCache::BatchPatchScope`, detaches their incoming reverse-index entries,
  // and clears `cross_page_addrs_`.
  void UnchainCrossPage(JitBackend& backend, CodeCache& code_cache);

  // Invalidates and unchains all live TBs spanning the 4 KiB physical page
  // containing `paddr`, leaving TBs on unaffected pages cached and chained.
  //
  // If `emptied_pages_out != nullptr`, appends `paddr & ~kPageMask` (when it had
  // live TBs) and every sibling page whose reverse index becomes completely empty
  // after detaching straddling victims. Returns the number of TBs invalidated.
  size_t InvalidatePhysPage(uint64_t paddr, JitBackend& backend, CodeCache& code_cache,
                            std::vector<uint64_t>* emptied_pages_out = nullptr);

  // Clears all hash tables, patch graphs, and `std::deque<CachedTb>` storage.
  // Callers must guarantee no active JIT frame or vaddr cache holds `CachedTb*`.
  void Clear();

  // Exact count of live (non-invalidated) `CachedTb` records, including multiple
  // non-`pcrel` VA aliases that share an identical `TbKey`.
  size_t LiveTbCount() const noexcept { return live_tb_count_; }

  // Active number of live patch-owner entries tracked in `patch_owner_table_`.
  size_t PatchOwnerCount() const noexcept { return patch_owner_table_.size(); }

  // Diagnostic counts for unit testing patch-graph and page-index hygiene.
  size_t ActivePatchCount() const noexcept { return active_patches_.size(); }
  size_t IncomingTargetCount() const noexcept { return incoming_patches_.size(); }
  size_t TrackedPageCount() const noexcept { return page_tbs_.size(); }

 private:
  struct PatchOwner {
    CachedTb* tb = nullptr;
    uint8_t slot = 0;
  };

  struct PatchedEdge {
    PatchBackup backup{};
    void* target_entry = nullptr;
    size_t incoming_idx = 0;  // O(1) index inside `incoming_patches_[target_entry]`.
    bool cross_page = false;
  };

  bool PhysEraseIfMatches(const TbKey& norm_key, const CachedTb* expected_tb) noexcept;
  void EraseTbPatchOwners(const CachedTb& tb) noexcept;
  void DetachIncomingPatch(void* target_entry, void* patch_addr, size_t incoming_idx);
  void DetachTbFromPage(uint64_t page_base, CachedTb& rec,
                        std::vector<uint64_t>* emptied_pages_out);

  // Pointer-stable TB storage (`std::deque` never invalidates element addresses
  // across `emplace_back`; only `Clear()` destroys elements).
  std::deque<CachedTb> tbs_;
  size_t live_tb_count_ = 0;

  // Normalized `TbKey` -> newest live `CachedTb*`.
  ankerl::unordered_dense::map<TbKey, CachedTb*, TbKeyHash> phys_table_;

  // Direct-exit `patch_addr` -> owning `(CachedTb*, exit_slot)`.
  ankerl::unordered_dense::map<void*, PatchOwner> patch_owner_table_;

  // 4 KiB physical page base -> live `CachedTb*`s whose bytes touch that page.
  ankerl::unordered_dense::map<uint64_t, std::vector<CachedTb*>> page_tbs_;

  // Active patched direct-exit slots and their reverse target -> incoming lists.
  ankerl::unordered_dense::map<void*, PatchedEdge> active_patches_;
  ankerl::unordered_dense::map<void*, std::vector<void*>> incoming_patches_;
  std::vector<void*> cross_page_addrs_;
};

}  // namespace prism
