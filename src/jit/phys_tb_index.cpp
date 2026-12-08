// =============================================================================
// jit/phys_tb_index.cpp — Shared Physical TB Index & Direct-Branch Patch Graph
// =============================================================================

#include "jit/phys_tb_index.hpp"

#include <algorithm>
#include <cassert>

namespace prism {
namespace {

constexpr size_t kInitialPhysBuckets = 1024;
constexpr size_t kInitialPatchOwnerBuckets = 1024;
constexpr size_t kInitialPageBuckets = 256;

}  // namespace

PhysTbIndex::PhysTbIndex() {
  phys_table_.reserve(kInitialPhysBuckets);
  patch_owner_table_.reserve(kInitialPatchOwnerBuckets);
  page_tbs_.reserve(kInitialPageBuckets);
}

CachedTb* PhysTbIndex::LookupPhys(const TbKey& key) const noexcept {
  const TbKey norm_key = NormalizeTbKey(key);
  const auto it = phys_table_.find(norm_key);
  if (it == phys_table_.end() || it->second == nullptr || it->second->IsInvalidated()) {
    return nullptr;
  }
  return it->second;
}

std::pair<CachedTb*, uint8_t> PhysTbIndex::LookupPatchOwner(void* patch_addr) const noexcept {
  if (patch_addr == nullptr) {
    return {nullptr, 0U};
  }

  const auto it = patch_owner_table_.find(patch_addr);
  if (it == patch_owner_table_.end() || it->second.tb == nullptr ||
      it->second.tb->IsInvalidated()) {
    return {nullptr, 0U};
  }
  return {it->second.tb, it->second.slot};
}

CachedTb* PhysTbIndex::Insert(const TbKey& key, const CompiledTb& tb) {
  if (tb.entry == nullptr) {
    return nullptr;
  }

  const TbKey norm_key = NormalizeTbKey(key);

  // Idempotency guard: re-inserting the exact same `(norm_key, tb.entry)`
  // returns the existing descriptor without duplicating `tbs_` / `page_tbs_`
  // entries or inflating `live_tb_count_`.
  if (CachedTb* const existing = LookupPhys(norm_key);
      existing != nullptr && existing->code.entry == tb.entry) {
    return existing;
  }

  // Emplace directly into pointer-stable `std::deque<CachedTb>` storage
  // (`CachedTb` contains a non-movable `std::atomic<bool>`). Raw pointers to
  // `rec` remain valid until `Clear()`.
  CachedTb& rec = tbs_.emplace_back();
  rec.code = tb;
  rec.phys_page0 = norm_key.phys_pc & ~kPageMask;
  rec.phys_page1 = norm_key.phys_page1;
  rec.invalidated.store(false, std::memory_order_relaxed);
  rec.key_ = norm_key;

  CachedTb* const stored = &rec;

  // Register `phys_page0` and optional `phys_page1` in SEPARATE statements so
  // no reference into `page_tbs_` is held across a potential `unordered_dense`
  // vector reallocation when inserting the second page bucket.
  {
    auto& list0 = page_tbs_[stored->phys_page0];
    stored->page0_idx_ = static_cast<uint32_t>(list0.size());
    list0.push_back(stored);
  }

  if (stored->phys_page1 != kInvalidPhysPage) {
    auto& list1 = page_tbs_[stored->phys_page1];
    stored->page1_idx_ = static_cast<uint32_t>(list1.size());
    list1.push_back(stored);
  }

  // Insert or overwrite `phys_table_[norm_key]`. When a second non-`pcrel` VA
  // alias shares the exact same `TbKey`, the older `CachedTb` remains live in
  // `tbs_`, `page_tbs_`, and `patch_owner_table_`, and `PhysEraseIfMatches`
  // prevents invalidating the older alias from erasing the newer alias's slot.
  phys_table_[norm_key] = stored;

  // Index direct-chaining patch slots back to `(stored, slot)` for O(1) lookup
  // when chaining from an unchained direct-exit stub.
  for (uint8_t slot = 0U; slot < 2U; ++slot) {
    if (stored->code.exit_patch_addrs[slot] != nullptr) {
      patch_owner_table_[stored->code.exit_patch_addrs[slot]] = PatchOwner{stored, slot};
    }
  }

  ++live_tb_count_;
  return stored;
}

bool PhysTbIndex::PhysEraseIfMatches(const TbKey& norm_key, const CachedTb* expected_tb) noexcept {
  const auto it = phys_table_.find(norm_key);
  if (it == phys_table_.end() || it->second != expected_tb) {
    return false;
  }
  phys_table_.erase(it);
  return true;
}

void PhysTbIndex::EraseTbPatchOwners(const CachedTb& tb) noexcept {
  for (uint8_t slot = 0U; slot < 2U; ++slot) {
    void* const patch_addr = tb.code.exit_patch_addrs[slot];
    if (patch_addr == nullptr) {
      continue;
    }
    const auto it = patch_owner_table_.find(patch_addr);
    if (it != patch_owner_table_.end() && it->second.tb == &tb) {
      patch_owner_table_.erase(it);
    }
  }
}

void PhysTbIndex::DetachIncomingPatch(void* target_entry, void* patch_addr, size_t incoming_idx) {
  const auto it = incoming_patches_.find(target_entry);
  if (it == incoming_patches_.end()) {
    return;
  }

  auto& list = it->second;
  assert(incoming_idx < list.size() && list[incoming_idx] == patch_addr);
  (void)patch_addr;

  // O(1) swap-and-pop inside `incoming_patches_[target_entry]`.
  // IMPORTANT: Only mutates `moved_it->second.incoming_idx` in place via
  // `.find()` — never inserts into or erases from `active_patches_`, so any
  // `active_patches_` iterator held by the caller stays completely valid.
  if (incoming_idx + 1U < list.size()) {
    void* const moved_patch = list.back();
    list[incoming_idx] = moved_patch;
    const auto moved_it = active_patches_.find(moved_patch);
    assert(moved_it != active_patches_.end());
    moved_it->second.incoming_idx = incoming_idx;
  }
  list.pop_back();

  if (list.empty()) {
    incoming_patches_.erase(it);
  }
}

void PhysTbIndex::DetachTbFromPage(uint64_t page_base, CachedTb& rec,
                                   std::vector<uint64_t>* emptied_pages_out) {
  uint32_t* idx_slot = nullptr;
  if (rec.phys_page0 == page_base) {
    idx_slot = &rec.page0_idx_;
  } else if (rec.phys_page1 == page_base) {
    idx_slot = &rec.page1_idx_;
  } else {
    return;
  }

  if (*idx_slot == CachedTb::kInvalidListIdx) {
    return;
  }

  const uint32_t idx = *idx_slot;
  *idx_slot = CachedTb::kInvalidListIdx;

  const auto it = page_tbs_.find(page_base);
  if (it == page_tbs_.end()) {
    return;
  }

  auto& list = it->second;
  assert(idx < list.size() && list[idx] == &rec);

  // O(1) swap-and-pop while keeping the relocated TB's reverse-index slot exact.
  if (static_cast<size_t>(idx) + 1U < list.size()) {
    CachedTb* const moved = list.back();
    list[idx] = moved;
    if (moved->phys_page0 == page_base) {
      moved->page0_idx_ = idx;
    } else {
      assert(moved->phys_page1 == page_base);
      moved->page1_idx_ = idx;
    }
  }
  list.pop_back();

  if (list.empty()) {
    page_tbs_.erase(it);
    if (emptied_pages_out != nullptr) {
      emptied_pages_out->push_back(page_base);
    }
  }
}

Status PhysTbIndex::Chain(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb,
                          bool allow_cross_page, JitBackend& backend, CodeCache& code_cache,
                          bool* newly_chained_out) {
  if (newly_chained_out != nullptr) {
    *newly_chained_out = false;
  }

  if (slot >= 2U) {
    return Status::Error(ErrorCode::OUT_OF_RANGE, "PhysTbIndex::Chain: exit slot must be 0 or 1");
  }

  void* const patch_addr = from_tb.code.exit_patch_addrs[slot];
  if (patch_addr == nullptr || to_tb.code.entry == nullptr) {
    return Status::Ok();
  }

  const TbChainKind kind = ClassifyTbChain(from_tb, to_tb);
  if (kind == TbChainKind::DISALLOWED) {
    return Status::Ok();
  }
  if (kind == TbChainKind::CROSS_PAGE && !allow_cross_page) {
    return Status::Ok();
  }

  const auto existing = active_patches_.find(patch_addr);
  if (existing != active_patches_.end() && existing->second.target_entry == to_tb.code.entry) {
    return Status::Ok();
  }

  // Only capture the original unpatched stub bytes on the FIRST patch of
  // `patch_addr`; re-targeting an active edge preserves its original backup.
  PatchBackup captured_backup{};
  PatchBackup* const backup_out = (existing == active_patches_.end()) ? &captured_backup : nullptr;

  const Status patch_status =
      backend.PatchDirectJump(code_cache, patch_addr, to_tb.code.entry, backup_out);
  if (!patch_status.IsOk()) {
    return patch_status;
  }

  const bool cross_page = (kind == TbChainKind::CROSS_PAGE);
  if (existing != active_patches_.end()) {
    void* const old_target = existing->second.target_entry;
    const size_t old_inc_idx = existing->second.incoming_idx;
    const bool was_cross_page = existing->second.cross_page;

    // `DetachIncomingPatch` never inserts into or erases from `active_patches_`,
    // so `existing` remains valid for the in-place updates below.
    DetachIncomingPatch(old_target, patch_addr, old_inc_idx);

    auto& new_list = incoming_patches_[to_tb.code.entry];
    const size_t new_inc_idx = new_list.size();
    new_list.push_back(patch_addr);

    existing->second.target_entry = to_tb.code.entry;
    existing->second.incoming_idx = new_inc_idx;
    existing->second.cross_page = cross_page;
    if (!was_cross_page && cross_page) {
      cross_page_addrs_.push_back(patch_addr);
    }
  } else {
    if (captured_backup.Empty()) {
      assert(false && "JitBackend::PatchDirectJump succeeded without populating PatchBackup");
      return Status::Error(ErrorCode::INTERNAL_ERROR,
                           "PhysTbIndex::Chain: backend succeeded without capturing PatchBackup");
    }

    auto& new_list = incoming_patches_[to_tb.code.entry];
    const size_t new_inc_idx = new_list.size();
    new_list.push_back(patch_addr);

    active_patches_.emplace(
        patch_addr, PatchedEdge{captured_backup, to_tb.code.entry, new_inc_idx, cross_page});
    if (cross_page) {
      cross_page_addrs_.push_back(patch_addr);
    }
  }

  if (newly_chained_out != nullptr) {
    *newly_chained_out = true;
  }
  return Status::Ok();
}

void PhysTbIndex::UnchainCrossPage(JitBackend& backend, CodeCache& code_cache) {
  if (cross_page_addrs_.empty()) {
    return;
  }

  // Coalesce host W^X transitions across all restored cross-page patches.
  auto batch_scope = code_cache.BeginBatchPatch();

  for (void* const patch_addr : cross_page_addrs_) {
    const auto it = active_patches_.find(patch_addr);
    if (it == active_patches_.end() || !it->second.cross_page) {
      continue;
    }

    if (code_cache.ContainsActiveSpan(patch_addr, it->second.backup.size)) {
      const Status unchain_st =
          backend.UnpatchDirectJump(code_cache, patch_addr, it->second.backup);
      assert(unchain_st.IsOk());
      (void)unchain_st;
    }

    // `DetachIncomingPatch` does not mutate `active_patches_` structure, so
    // `it` remains valid for the immediate `erase(it)` call.
    DetachIncomingPatch(it->second.target_entry, patch_addr, it->second.incoming_idx);
    active_patches_.erase(it);
  }

  cross_page_addrs_.clear();
}

size_t PhysTbIndex::InvalidatePhysPage(uint64_t paddr, JitBackend& backend, CodeCache& code_cache,
                                       std::vector<uint64_t>* emptied_pages_out) {
  const uint64_t page_base = paddr & ~kPageMask;
  const auto page_it = page_tbs_.find(page_base);
  if (page_it == page_tbs_.end()) {
    return 0U;
  }

  // Move out the victim vector and erase `page_it` BEFORE iterating `victims`:
  // `ankerl::unordered_dense::map::erase()` swaps the back bucket into the
  // erased slot, so sibling-page detaches for straddling TBs would otherwise
  // invalidate any iterator or reference into `page_tbs_`.
  std::vector<CachedTb*> victims = std::move(page_it->second);
  page_tbs_.erase(page_it);
  if (emptied_pages_out != nullptr) {
    emptied_pages_out->push_back(page_base);
  }

  size_t invalidated_count = 0U;

  {
    // Coalesce host W^X transitions across all unpatched incoming & outgoing edges.
    auto batch_scope = code_cache.BeginBatchPatch();

    for (CachedTb* const rec : victims) {
      if (rec == nullptr) {
        continue;
      }

      if (rec->phys_page0 == page_base) {
        rec->page0_idx_ = CachedTb::kInvalidListIdx;
      }
      if (rec->phys_page1 == page_base) {
        rec->page1_idx_ = CachedTb::kInvalidListIdx;
      }
      if (rec->IsInvalidated()) {
        continue;
      }

      rec->MarkInvalidated();
      --live_tb_count_;
      ++invalidated_count;

      // Reclaim patch-owner entries and conditionally erase `phys_table_` only
      // when `rec` is still the active representative for `rec->key_`.
      EraseTbPatchOwners(*rec);
      (void)PhysEraseIfMatches(rec->key_, rec);

      // For `0x...FFE` straddling TBs, detach from the sibling 4 KiB page in O(1)
      // and report the sibling page in `emptied_pages_out` if it becomes empty.
      if (rec->phys_page0 != page_base && rec->phys_page0 != kInvalidPhysPage) {
        DetachTbFromPage(rec->phys_page0, *rec, emptied_pages_out);
      }
      if (rec->phys_page1 != page_base && rec->phys_page1 != kInvalidPhysPage) {
        DetachTbFromPage(rec->phys_page1, *rec, emptied_pages_out);
      }

      // Unchain every incoming direct branch targeting `rec->code.entry` so live
      // TBs on unaffected pages fall back to their exit stub instead of jumping
      // into stale machine code. Move `incoming` out and erase `inc_it` first.
      if (const auto inc_it = incoming_patches_.find(rec->code.entry);
          inc_it != incoming_patches_.end()) {
        std::vector<void*> incoming = std::move(inc_it->second);
        incoming_patches_.erase(inc_it);

        for (void* const patch_addr : incoming) {
          const auto act_it = active_patches_.find(patch_addr);
          if (act_it == active_patches_.end()) {
            continue;
          }
          if (code_cache.ContainsActiveSpan(patch_addr, act_it->second.backup.size)) {
            const Status st =
                backend.UnpatchDirectJump(code_cache, patch_addr, act_it->second.backup);
            assert(st.IsOk());
            (void)st;
          }
          active_patches_.erase(act_it);
        }
      }

      // Restore and detach `rec`'s own outgoing direct patches so invalidated
      // TBs uniformly return to their unchained stubs and target reverse lists
      // contain zero dangling patch addresses.
      for (uint8_t slot = 0U; slot < 2U; ++slot) {
        void* const out_patch = rec->code.exit_patch_addrs[slot];
        if (out_patch == nullptr) {
          continue;
        }
        if (const auto act_it = active_patches_.find(out_patch); act_it != active_patches_.end()) {
          if (code_cache.ContainsActiveSpan(out_patch, act_it->second.backup.size)) {
            const Status st =
                backend.UnpatchDirectJump(code_cache, out_patch, act_it->second.backup);
            assert(st.IsOk());
            (void)st;
          }
          DetachIncomingPatch(act_it->second.target_entry, out_patch, act_it->second.incoming_idx);
          active_patches_.erase(act_it);
        }
      }
    }
  }

  // Lazily prune dead or non-cross-page entries from `cross_page_addrs_` so
  // SMC-heavy workloads without `sfence.vma` do not accumulate stale pointers.
  if (cross_page_addrs_.size() > active_patches_.size() * 2U + 64U) {
    cross_page_addrs_.erase(std::remove_if(cross_page_addrs_.begin(), cross_page_addrs_.end(),
                                           [this](void* addr) {
                                             const auto it = active_patches_.find(addr);
                                             return it == active_patches_.end() ||
                                                    !it->second.cross_page;
                                           }),
                            cross_page_addrs_.end());
  }

  return invalidated_count;
}

void PhysTbIndex::Clear() {
  phys_table_.clear();
  patch_owner_table_.clear();
  page_tbs_.clear();
  active_patches_.clear();
  incoming_patches_.clear();
  cross_page_addrs_.clear();
  tbs_.clear();
  live_tb_count_ = 0U;
}

}  // namespace prism
