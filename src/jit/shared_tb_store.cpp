// =============================================================================
// jit/shared_tb_store.cpp — Thread-Safe Shared CodeCache & Physical TB Pool
// =============================================================================

#include "jit/shared_tb_store.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

#include "mmu/address_space.hpp"

namespace prism {
namespace {

constexpr size_t kInitialPhysSlots = 16384;
constexpr size_t kInitialPatchOwnerSlots = 16384;

constexpr uint8_t kSlotEmpty = 0U;
constexpr uint8_t kSlotOccupied = 1U;
constexpr uint8_t kSlotTombstone = 2U;

// Byte-granular pointer avalanche hash suitable for both 4-byte aligned ARM64
// instructions and arbitrary 1-byte aligned x86_64 patch slots.
size_t PtrHash(const void* ptr, size_t mask) noexcept {
  uint64_t v = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  v ^= v >> 16;
  return static_cast<size_t>(((v * 0x9e3779b97f4a7c15ULL) >> 32) & mask);
}

}  // namespace

SharedTbStore::SharedTbStore(CodeCache code_cache, std::unique_ptr<JitBackend> patch_backend,
                             AddressSpace& bus)
    : code_cache_(std::move(code_cache)),
      patch_backend_(std::move(patch_backend)),
      bus_(bus),
      phys_table_(kInitialPhysSlots),
      patch_owner_table_(kInitialPatchOwnerSlots) {
  assert(patch_backend_ != nullptr && "SharedTbStore requires a non-null patch backend");
}

size_t SharedTbStore::CodeCacheUsed() const {
  std::lock_guard<std::mutex> lock(mu_);
  return code_cache_.UsedBytes();
}

SharedTbKey SharedTbStore::NormalizeKey(const SharedTbKey& key) noexcept {
  const uint64_t norm_page1 =
      (key.phys_page1 != kInvalidPhysPage) ? (key.phys_page1 & ~kPageMask) : kInvalidPhysPage;
  return SharedTbKey{key.base, norm_page1};
}

CachedTb* SharedTbStore::LookupPhysLocked(const SharedTbKey& norm_key) const noexcept {
  const size_t mask = phys_table_.size() - 1U;
  size_t idx = SharedTbKeyHash{}(norm_key)&mask;

  while (true) {
    const PhysSlot& slot = phys_table_[idx];
    if (slot.state == kSlotEmpty) {
      return nullptr;
    }
    if (slot.state == kSlotOccupied && slot.key == norm_key) {
      return slot.tb;
    }
    idx = (idx + 1U) & mask;
  }
}

void SharedTbStore::RehashPhysTableLocked(size_t new_capacity) {
  std::vector<PhysSlot> next(new_capacity);
  const size_t mask = new_capacity - 1U;

  for (const PhysSlot& old : phys_table_) {
    if (old.state != kSlotOccupied) {
      continue;
    }
    size_t idx = SharedTbKeyHash{}(old.key) & mask;
    while (next[idx].state == kSlotOccupied) {
      idx = (idx + 1U) & mask;
    }
    next[idx] = old;
  }

  phys_table_ = std::move(next);
  phys_tombstones_ = 0U;
}

void SharedTbStore::PhysInsertOrReplaceLocked(const SharedTbKey& norm_key, CachedTb* tb) {
  if ((phys_count_ + phys_tombstones_ + 1U) * 2U >= phys_table_.size()) {
    const size_t next_cap =
        (phys_count_ * 2U >= phys_table_.size()) ? (phys_table_.size() * 2U) : phys_table_.size();
    RehashPhysTableLocked(next_cap);
  }

  const size_t mask = phys_table_.size() - 1U;
  size_t idx = SharedTbKeyHash{}(norm_key)&mask;
  size_t first_tombstone = phys_table_.size();

  while (true) {
    PhysSlot& slot = phys_table_[idx];
    if (slot.state == kSlotEmpty) {
      const size_t dst = (first_tombstone < phys_table_.size()) ? first_tombstone : idx;
      if (phys_table_[dst].state == kSlotTombstone) {
        --phys_tombstones_;
      }
      phys_table_[dst] = PhysSlot{norm_key, tb, kSlotOccupied};
      ++phys_count_;
      return;
    }

    if (slot.state == kSlotOccupied && slot.key == norm_key) {
      slot.tb = tb;
      return;
    }

    if (slot.state == kSlotTombstone && first_tombstone == phys_table_.size()) {
      first_tombstone = idx;
    }

    idx = (idx + 1U) & mask;
  }
}

bool SharedTbStore::PhysEraseIfMatchesLocked(const SharedTbKey& norm_key,
                                             const CachedTb* expected_tb) noexcept {
  const size_t mask = phys_table_.size() - 1U;
  size_t idx = SharedTbKeyHash{}(norm_key)&mask;

  while (true) {
    PhysSlot& slot = phys_table_[idx];
    if (slot.state == kSlotEmpty) {
      return false;
    }
    if (slot.state == kSlotOccupied && slot.key == norm_key) {
      if (slot.tb != expected_tb) {
        return false;
      }
      slot.tb = nullptr;
      slot.state = kSlotTombstone;
      --phys_count_;
      ++phys_tombstones_;
      return true;
    }
    idx = (idx + 1U) & mask;
  }
}

void SharedTbStore::RehashPatchOwnersLocked(size_t new_capacity) {
  std::vector<PatchOwnerSlot> next(new_capacity);
  const size_t mask = new_capacity - 1U;

  for (const PatchOwnerSlot& old : patch_owner_table_) {
    if (old.state != kSlotOccupied) {
      continue;
    }
    size_t idx = PtrHash(old.patch_addr, mask);
    while (next[idx].state == kSlotOccupied) {
      idx = (idx + 1U) & mask;
    }
    next[idx] = old;
  }

  patch_owner_table_ = std::move(next);
  patch_owner_tombstones_ = 0U;
}

void SharedTbStore::RegisterPatchOwnerLocked(void* patch_addr, CachedTb* tb, uint8_t slot) {
  if (patch_addr == nullptr) {
    return;
  }

  // Keep `occupied + tombstones` below 50% capacity so linear probing always
  // stays short without growing monotonically under SMC-heavy workloads.
  if ((patch_owner_count_ + patch_owner_tombstones_ + 1U) * 2U >= patch_owner_table_.size()) {
    const size_t next_cap = (patch_owner_count_ * 2U >= patch_owner_table_.size())
                                ? (patch_owner_table_.size() * 2U)
                                : patch_owner_table_.size();
    RehashPatchOwnersLocked(next_cap);
  }

  const size_t mask = patch_owner_table_.size() - 1U;
  size_t idx = PtrHash(patch_addr, mask);
  size_t first_tombstone = patch_owner_table_.size();

  while (true) {
    PatchOwnerSlot& entry = patch_owner_table_[idx];
    if (entry.state == kSlotEmpty) {
      const size_t dst = (first_tombstone < patch_owner_table_.size()) ? first_tombstone : idx;
      if (patch_owner_table_[dst].state == kSlotTombstone) {
        --patch_owner_tombstones_;
      }
      patch_owner_table_[dst] = PatchOwnerSlot{patch_addr, tb, slot, kSlotOccupied};
      ++patch_owner_count_;
      return;
    }

    if (entry.state == kSlotOccupied && entry.patch_addr == patch_addr) {
      entry.tb = tb;
      entry.slot = slot;
      return;
    }

    if (entry.state == kSlotTombstone && first_tombstone == patch_owner_table_.size()) {
      first_tombstone = idx;
    }

    idx = (idx + 1U) & mask;
  }
}

void SharedTbStore::ErasePatchOwnerLocked(void* patch_addr, const CachedTb* expected_tb) noexcept {
  if (patch_addr == nullptr) {
    return;
  }

  const size_t mask = patch_owner_table_.size() - 1U;
  size_t idx = PtrHash(patch_addr, mask);

  while (true) {
    PatchOwnerSlot& entry = patch_owner_table_[idx];
    if (entry.state == kSlotEmpty) {
      return;
    }
    if (entry.state == kSlotOccupied && entry.patch_addr == patch_addr) {
      if (entry.tb == expected_tb) {
        entry.patch_addr = nullptr;
        entry.tb = nullptr;
        entry.slot = 0U;
        entry.state = kSlotTombstone;
        --patch_owner_count_;
        ++patch_owner_tombstones_;
      }
      return;
    }
    idx = (idx + 1U) & mask;
  }
}

void SharedTbStore::EraseTbPatchOwnersLocked(const CachedTb& tb) noexcept {
  for (uint8_t slot = 0U; slot < 2U; ++slot) {
    if (tb.code.exit_patch_addrs[slot] != nullptr) {
      ErasePatchOwnerLocked(tb.code.exit_patch_addrs[slot], &tb);
    }
  }
}

void SharedTbStore::DetachIncomingPatchLocked(void* target_entry, void* patch_addr,
                                              size_t incoming_idx) {
  const auto it = incoming_patches_.find(target_entry);
  if (it == incoming_patches_.end()) {
    return;
  }

  auto& list = it->second;
  assert(incoming_idx < list.size() && list[incoming_idx] == patch_addr);
  (void)patch_addr;

  // O(1) swap-and-pop while keeping the relocated patch's `incoming_idx` in sync.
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

void SharedTbStore::DetachTbFromPageLocked(uint64_t page_base, CachedTb& rec) {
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

  // O(1) swap-and-pop while preserving the moved TB's reverse-index slot.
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

  // Clear the shared residency bit once the last live TB on `page_base` detaches
  // so subsequent normal data writes to that page restore full SoftTLB speed.
  if (list.empty()) {
    page_tbs_.erase(it);
    bus_.UnmarkCodePage(page_base, AddressSpace::kSharedCodePageBit);
  }
}

CachedTb* SharedTbStore::LookupPhys(const SharedTbKey& key, uint64_t vaddr,
                                    bool allow_pcrel) const {
  const SharedTbKey norm_key = NormalizeKey(key);

  std::lock_guard<std::mutex> lock(mu_);
  CachedTb* const hit = LookupPhysLocked(norm_key);
  if (hit == nullptr || hit->IsInvalidated()) {
    return nullptr;
  }
  if (!allow_pcrel && hit->code.start_pc != vaddr) {
    return nullptr;
  }
  return hit;
}

std::pair<CachedTb*, uint8_t> SharedTbStore::LookupPatchOwner(void* patch_addr) const {
  if (patch_addr == nullptr) {
    return {nullptr, 0U};
  }

  std::lock_guard<std::mutex> lock(mu_);
  const size_t mask = patch_owner_table_.size() - 1U;
  size_t idx = PtrHash(patch_addr, mask);

  while (true) {
    const PatchOwnerSlot& entry = patch_owner_table_[idx];
    if (entry.state == kSlotEmpty) {
      return {nullptr, 0U};
    }
    if (entry.state == kSlotOccupied && entry.patch_addr == patch_addr) {
      if (entry.tb == nullptr || entry.tb->IsInvalidated()) {
        return {nullptr, 0U};
      }
      return {entry.tb, entry.slot};
    }
    idx = (idx + 1U) & mask;
  }
}

EmitResult SharedTbStore::EmitAndInsert(const SharedTbKey& key, const PreparedTb& prepared,
                                        uint64_t expected_flush_gen, uint64_t expected_smc_seq) {
  const SharedTbKey norm_key = NormalizeKey(key);

  std::lock_guard<std::mutex> lock(mu_);

  // Reject compilations whose guest bytes may predate a concurrent `FlushAll()`
  // or `InvalidatePhysPage()`. The caller will re-mark code pages and translate
  // fresh guest instructions rather than publishing stale machine code.
  if (flush_gen_.load(std::memory_order_relaxed) != expected_flush_gen ||
      smc_write_seq_.load(std::memory_order_relaxed) != expected_smc_seq) {
    return EmitResult{EmitStatus::RETRY_STALE, nullptr};
  }

  // Deduplicate concurrent cold compilations of the same physical TB across
  // sibling harts without consuming additional `CodeCache` bytes.
  if (CachedTb* const existing = LookupPhysLocked(norm_key);
      existing != nullptr && !existing->IsInvalidated() &&
      (prepared.pcrel || existing->code.start_pc == prepared.start_pc)) {
    return EmitResult{EmitStatus::HIT_EXISTING, existing};
  }

  const CompiledTb compiled = JitBackend::Materialize(prepared, code_cache_);
  if (compiled.entry == nullptr) {
    return EmitResult{EmitStatus::CACHE_FULL, nullptr};
  }

  CachedTb& rec = tbs_.emplace_back();
  rec.code = compiled;
  rec.phys_page0 = norm_key.base.phys_pc & ~kPageMask;
  rec.phys_page1 = norm_key.phys_page1;
  rec.invalidated.store(false, std::memory_order_relaxed);
  rec.key_ = norm_key.base;

  live_tb_count_.fetch_add(1U, std::memory_order_relaxed);
  compiled_count_.fetch_add(1U, std::memory_order_relaxed);
  PhysInsertOrReplaceLocked(norm_key, &rec);

  // Register reverse physical-page indices and mark `kSharedCodePageBit` under
  // `mu_` so `AddressSpace::IsCodePage(P)` remains true while any live TB on
  // `P` lives in `SharedTbStore`.
  auto& list0 = page_tbs_[rec.phys_page0];
  rec.page0_idx_ = static_cast<uint32_t>(list0.size());
  list0.push_back(&rec);
  bus_.MarkCodePage(rec.phys_page0, AddressSpace::kSharedCodePageBit);

  if (rec.phys_page1 != kInvalidPhysPage && rec.phys_page1 != rec.phys_page0) {
    auto& list1 = page_tbs_[rec.phys_page1];
    rec.page1_idx_ = static_cast<uint32_t>(list1.size());
    list1.push_back(&rec);
    bus_.MarkCodePage(rec.phys_page1, AddressSpace::kSharedCodePageBit);
  }

  for (uint8_t slot = 0U; slot < 2U; ++slot) {
    if (rec.code.exit_patch_addrs[slot] != nullptr) {
      RegisterPatchOwnerLocked(rec.code.exit_patch_addrs[slot], &rec, slot);
    }
  }

  return EmitResult{EmitStatus::INSERTED, &rec};
}

Status SharedTbStore::ChainSamePage(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb,
                                    uint64_t expected_flush_gen) {
  if (slot >= 2U) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "SharedTbStore::ChainSamePage: exit slot must be 0 or 1");
  }

  std::lock_guard<std::mutex> lock(mu_);

  // Silently ignore stale chaining requests after a flush or concurrent SMC
  // invalidation, and strictly forbid cross-page edges in shared SMP mode.
  if (flush_gen_.load(std::memory_order_relaxed) != expected_flush_gen) {
    return Status::Ok();
  }
  if (TbCache::ClassifyChain(from_tb, to_tb) != TbCache::ChainKind::SAME_PAGE) {
    return Status::Ok();
  }

  void* const patch_addr = from_tb.code.exit_patch_addrs[slot];
  if (patch_addr == nullptr || to_tb.code.entry == nullptr) {
    return Status::Ok();
  }

  const auto existing = active_patches_.find(patch_addr);
  if (existing != active_patches_.end() && existing->second.target_entry == to_tb.code.entry) {
    return Status::Ok();
  }

  // Capture the original unpatched bytes only on the first patch of `patch_addr`.
  PatchBackup captured_backup{};
  PatchBackup* const backup_out = (existing == active_patches_.end()) ? &captured_backup : nullptr;

  const Status patch_st =
      patch_backend_->PatchDirectJump(code_cache_, patch_addr, to_tb.code.entry, backup_out);
  if (!patch_st.IsOk()) {
    return patch_st;
  }

  if (existing != active_patches_.end()) {
    DetachIncomingPatchLocked(existing->second.target_entry, patch_addr,
                              existing->second.incoming_idx);

    auto& new_list = incoming_patches_[to_tb.code.entry];
    const size_t new_inc_idx = new_list.size();
    new_list.push_back(patch_addr);

    existing->second.target_entry = to_tb.code.entry;
    existing->second.incoming_idx = new_inc_idx;
  } else {
    if (captured_backup.Empty()) {
      assert(false && "JitBackend::PatchDirectJump succeeded without populating PatchBackup");
      return Status::Error(
          ErrorCode::INTERNAL_ERROR,
          "SharedTbStore::ChainSamePage: backend succeeded without capturing PatchBackup");
    }

    auto& new_list = incoming_patches_[to_tb.code.entry];
    const size_t new_inc_idx = new_list.size();
    new_list.push_back(patch_addr);

    active_patches_.emplace(patch_addr,
                            PatchedEdge{captured_backup, to_tb.code.entry, new_inc_idx});
  }

  chain_count_.fetch_add(1U, std::memory_order_relaxed);
  return Status::Ok();
}

size_t SharedTbStore::InvalidatePhysPage(uint64_t paddr) {
  const uint64_t page = paddr & ~kPageMask;

  std::lock_guard<std::mutex> lock(mu_);

  // CRITICAL: Unconditionally advance `smc_write_seq_` under `mu_` even when
  // zero TBs currently reside on `page`, so any sibling hart performing a
  // lock-free `TranslateBlock` + `CompileToBuffer` on `page` right now will
  // observe `RETRY_STALE` in `EmitAndInsert()` instead of publishing stale code.
  smc_write_seq_.fetch_add(1U, std::memory_order_release);

  const auto page_it = page_tbs_.find(page);
  if (page_it == page_tbs_.end()) {
    bus_.UnmarkCodePage(page, AddressSpace::kSharedCodePageBit);
    return 0U;
  }

  std::vector<CachedTb*> victims = std::move(page_it->second);
  page_tbs_.erase(page_it);

  size_t invalidated_count = 0U;

  {
    auto batch_scope = code_cache_.BeginBatchPatch();

    for (CachedTb* const rec : victims) {
      if (rec == nullptr) {
        continue;
      }
      if (rec->phys_page0 == page) {
        rec->page0_idx_ = CachedTb::kInvalidListIdx;
      }
      if (rec->phys_page1 == page) {
        rec->page1_idx_ = CachedTb::kInvalidListIdx;
      }
      if (rec->IsInvalidated()) {
        continue;
      }

      rec->MarkInvalidated();
      live_tb_count_.fetch_sub(1U, std::memory_order_relaxed);
      ++invalidated_count;

      EraseTbPatchOwnersLocked(*rec);
      (void)PhysEraseIfMatchesLocked(SharedTbKey{rec->key_, rec->phys_page1}, rec);

      // Detach straddling TBs from their sibling page as well.
      if (rec->phys_page0 != page && rec->phys_page0 != kInvalidPhysPage) {
        DetachTbFromPageLocked(rec->phys_page0, *rec);
      }
      if (rec->phys_page1 != page && rec->phys_page1 != kInvalidPhysPage &&
          rec->phys_page1 != rec->phys_page0) {
        DetachTbFromPageLocked(rec->phys_page1, *rec);
      }

      // Atomically unchain all incoming direct branches targeting `rec`.
      if (const auto inc_it = incoming_patches_.find(rec->code.entry);
          inc_it != incoming_patches_.end()) {
        std::vector<void*> incoming = std::move(inc_it->second);
        incoming_patches_.erase(inc_it);

        for (void* const patch_addr : incoming) {
          const auto act_it = active_patches_.find(patch_addr);
          if (act_it == active_patches_.end()) {
            continue;
          }
          if (code_cache_.ContainsActiveSpan(patch_addr, act_it->second.backup.size)) {
            const Status st =
                patch_backend_->UnpatchDirectJump(code_cache_, patch_addr, act_it->second.backup);
            assert(st.IsOk());
            (void)st;
          }
          active_patches_.erase(act_it);
        }
      }

      // Atomically restore and detach `rec`'s own outgoing direct patches.
      for (uint8_t slot = 0U; slot < 2U; ++slot) {
        void* const out_patch = rec->code.exit_patch_addrs[slot];
        if (out_patch == nullptr) {
          continue;
        }
        if (const auto act_it = active_patches_.find(out_patch); act_it != active_patches_.end()) {
          if (code_cache_.ContainsActiveSpan(out_patch, act_it->second.backup.size)) {
            const Status st =
                patch_backend_->UnpatchDirectJump(code_cache_, out_patch, act_it->second.backup);
            assert(st.IsOk());
            (void)st;
          }
          DetachIncomingPatchLocked(act_it->second.target_entry, out_patch,
                                    act_it->second.incoming_idx);
          active_patches_.erase(act_it);
        }
      }
    }
  }

  // Zero live TBs remain on `page` inside `SharedTbStore`.
  bus_.UnmarkCodePage(page, AddressSpace::kSharedCodePageBit);

  if (invalidated_count > 0U) {
    page_inv_gen_.fetch_add(1U, std::memory_order_release);
    page_invalidation_count_.fetch_add(1U, std::memory_order_relaxed);
  }

  // Note: `tbs_` storage and `code_cache_` bytes stay alive until a global
  // safepoint `FlushAll()` so sibling harts mid-execution finish safely.
  return invalidated_count;
}

void SharedTbStore::FlushAll() {
  std::lock_guard<std::mutex> lock(mu_);

  code_cache_.Reset();

  std::fill(phys_table_.begin(), phys_table_.end(), PhysSlot{});
  phys_count_ = 0U;
  phys_tombstones_ = 0U;

  std::fill(patch_owner_table_.begin(), patch_owner_table_.end(), PatchOwnerSlot{});
  patch_owner_count_ = 0U;
  patch_owner_tombstones_ = 0U;

  page_tbs_.clear();
  tbs_.clear();
  live_tb_count_.store(0U, std::memory_order_relaxed);
  active_patches_.clear();
  incoming_patches_.clear();

  bus_.ClearAllCodePages(AddressSpace::kSharedCodePageBit);

  flush_gen_.fetch_add(1U, std::memory_order_release);
  smc_write_seq_.fetch_add(1U, std::memory_order_release);
  flush_count_.fetch_add(1U, std::memory_order_relaxed);
}

}  // namespace prism
