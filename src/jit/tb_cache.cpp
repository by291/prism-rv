// =============================================================================
// jit/tb_cache.cpp — 3-Bank Translation Block Cache, Chaining, & JumpCache
// =============================================================================

#include "jit/tb_cache.hpp"

#include <algorithm>
#include <cassert>

#include "core/stats.hpp"
#include "core/tb_spec_flags.hpp"

namespace prism {
namespace {

constexpr size_t kInitialVaddrSlots = 4096;
constexpr size_t kInitialPhysSlots = 16384;
constexpr size_t kInitialPatchOwnerSlots = 16384;

constexpr uint8_t kSlotEmpty = 0U;
constexpr uint8_t kSlotOccupied = 1U;
constexpr uint8_t kSlotTombstone = 2U;

size_t VaddrHash(uint64_t vaddr, size_t mask) noexcept {
  return static_cast<size_t>(((vaddr * 0x9e3779b97f4a7c15ULL) >> 32) & mask);
}

// Byte-granular pointer avalanche hash suitable for both 4-byte aligned ARM64
// instructions and arbitrary 1-byte aligned x86_64 patch slots.
size_t PtrHash(const void* ptr, size_t mask) noexcept {
  uint64_t v = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  v ^= v >> 16;
  return static_cast<size_t>(((v * 0x9e3779b97f4a7c15ULL) >> 32) & mask);
}

}  // namespace

TbCache::TbCache(CodeCache& code_cache, JitBackend& backend, ExecStats* stats)
    : code_cache_(code_cache),
      backend_(backend),
      stats_(stats),
      phys_table_(kInitialPhysSlots),
      patch_owner_table_(kInitialPatchOwnerSlots) {
  for (PrivVaddrBank& bank : priv_banks_) {
    bank.vaddr_slots.resize(kInitialVaddrSlots);
    bank.vaddr_gen = 1ULL;
    bank.vaddr_count = 0U;
    bank.jump_cache_dirty = true;
    ClearJumpCache(bank);
  }
}

TbCache::ChainKind TbCache::ClassifyChain(const CachedTb& from_tb, const CachedTb& to_tb) noexcept {
  if (from_tb.IsInvalidated() || to_tb.IsInvalidated() || from_tb.code.entry == nullptr ||
      to_tb.code.entry == nullptr) {
    return ChainKind::DISALLOWED;
  }

  // Never direct-chain between a PC-relative TB and a non-PC-relative TB (e.g.
  // a `0x...FFE` straddle TB) or across distinct physical pages for PC-relative
  // TBs: direct jump bypasses `pc_page_base` updates and would feed a stale
  // virtual page base into `to_tb`.
  if (from_tb.code.pcrel != to_tb.code.pcrel) {
    return ChainKind::DISALLOWED;
  }

  const bool from_straddle = ((from_tb.code.start_pc & kPageMask) == kStraddlePageOffset);
  const bool to_straddle = ((to_tb.code.start_pc & kPageMask) == kStraddlePageOffset);

  if (from_tb.code.pcrel) {
    if (from_tb.phys_page0 == kInvalidPhysPage || from_tb.phys_page0 != to_tb.phys_page0) {
      return ChainKind::DISALLOWED;
    }

    // Same-page PC-relative edges depend only on the shared 4 KiB physical page
    // (`phys_page0`) and survive `FlushVaddrCache()` across ASLR mappings.
    return (from_straddle || to_straddle) ? ChainKind::CROSS_PAGE : ChainKind::SAME_PAGE;
  }

  // Non-`pcrel` edges crossing a 4 KiB VA page or touching a `0x...FFE` straddle
  // TB must be unchained on `satp` / `sfence.vma` flushes.
  const bool cross_page =
      ((from_tb.code.start_pc & ~kPageMask) != (to_tb.code.start_pc & ~kPageMask)) ||
      from_straddle || to_straddle;
  return cross_page ? ChainKind::CROSS_PAGE : ChainKind::SAME_PAGE;
}

PrivMode TbCache::ActivePriv() const noexcept {
  if (active_priv_idx_ == 0U) {
    return PrivMode::USER;
  }
  if (active_priv_idx_ == 1U) {
    return PrivMode::SUPERVISOR;
  }
  return PrivMode::MACHINE;
}

CachedTb* TbCache::LookupVaddr(uint64_t vaddr) const {
  const PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
  const size_t mask = bank.vaddr_slots.size() - 1U;
  size_t idx = VaddrHash(vaddr, mask);

  while (true) {
    const VaddrSlot& slot = bank.vaddr_slots[idx];
    if (slot.gen != bank.vaddr_gen) {
      return nullptr;
    }
    if (slot.vaddr == vaddr) {
      return slot.tb;
    }
    idx = (idx + 1U) & mask;
  }
}

CachedTb* TbCache::LookupPhys(const TbKey& key) const {
  const size_t mask = phys_table_.size() - 1U;
  size_t idx = TbKeyHash{}(key)&mask;

  while (true) {
    const PhysSlot& slot = phys_table_[idx];
    if (slot.state == kSlotEmpty) {
      return nullptr;
    }
    if (slot.state == kSlotOccupied && slot.key == key) {
      return slot.tb;
    }
    idx = (idx + 1U) & mask;
  }
}

void TbCache::RehashPhysTable(size_t new_capacity) {
  std::vector<PhysSlot> next(new_capacity);
  const size_t mask = new_capacity - 1U;

  for (const PhysSlot& old : phys_table_) {
    if (old.state != kSlotOccupied) {
      continue;
    }
    size_t idx = TbKeyHash{}(old.key) & mask;
    while (next[idx].state == kSlotOccupied) {
      idx = (idx + 1U) & mask;
    }
    next[idx] = old;
  }

  phys_table_ = std::move(next);
  phys_tombstones_ = 0U;
}

void TbCache::PhysInsertOrReplace(const TbKey& key, CachedTb* tb) {
  if ((phys_count_ + phys_tombstones_ + 1U) * 2U >= phys_table_.size()) {
    const size_t next_cap =
        (phys_count_ * 2U >= phys_table_.size()) ? (phys_table_.size() * 2U) : phys_table_.size();
    RehashPhysTable(next_cap);
  }

  const size_t mask = phys_table_.size() - 1U;
  size_t idx = TbKeyHash{}(key)&mask;
  size_t first_tombstone = phys_table_.size();

  while (true) {
    PhysSlot& slot = phys_table_[idx];
    if (slot.state == kSlotEmpty) {
      const size_t dst = (first_tombstone < phys_table_.size()) ? first_tombstone : idx;
      if (phys_table_[dst].state == kSlotTombstone) {
        --phys_tombstones_;
      }
      phys_table_[dst] = PhysSlot{key, tb, kSlotOccupied};
      ++phys_count_;
      return;
    }

    if (slot.state == kSlotOccupied && slot.key == key) {
      slot.tb = tb;
      return;
    }

    if (slot.state == kSlotTombstone && first_tombstone == phys_table_.size()) {
      first_tombstone = idx;
    }

    idx = (idx + 1U) & mask;
  }
}

bool TbCache::PhysEraseIfMatches(const TbKey& key, const CachedTb* expected_tb) noexcept {
  const size_t mask = phys_table_.size() - 1U;
  size_t idx = TbKeyHash{}(key)&mask;

  while (true) {
    PhysSlot& slot = phys_table_[idx];
    if (slot.state == kSlotEmpty) {
      return false;
    }
    if (slot.state == kSlotOccupied && slot.key == key) {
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

void TbCache::RehashPatchOwners(size_t new_capacity) {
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

void TbCache::RegisterPatchOwner(void* patch_addr, CachedTb* tb, uint8_t slot) {
  if (patch_addr == nullptr) {
    return;
  }

  // Keep `occupied + tombstones` strictly below 50% capacity so linear probing
  // always terminates quickly. When live entries alone are below 50%, rehash
  // in place to drop tombstones without doubling `patch_owner_table_`.
  if ((patch_owner_count_ + patch_owner_tombstones_ + 1U) * 2U >= patch_owner_table_.size()) {
    const size_t next_cap = (patch_owner_count_ * 2U >= patch_owner_table_.size())
                                ? (patch_owner_table_.size() * 2U)
                                : patch_owner_table_.size();
    RehashPatchOwners(next_cap);
  }

  const size_t mask = patch_owner_table_.size() - 1U;
  size_t idx = PtrHash(patch_addr, mask);
  size_t first_tombstone = patch_owner_table_.size();

  // Three-state linear probe: update in place if `patch_addr` already exists;
  // otherwise reuse the earliest tombstone seen along the probe chain once an
  // empty slot confirms the key is absent.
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

void TbCache::ErasePatchOwner(void* patch_addr, const CachedTb* expected_tb) noexcept {
  if (patch_addr == nullptr) {
    return;
  }

  const size_t mask = patch_owner_table_.size() - 1U;
  size_t idx = PtrHash(patch_addr, mask);

  // Convert the matching occupied slot into a tombstone so subsequent probes
  // across the same cluster never terminate prematurely.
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

void TbCache::EraseTbPatchOwners(const CachedTb& tb) noexcept {
  for (uint8_t slot = 0U; slot < 2U; ++slot) {
    if (tb.code.exit_patch_addrs[slot] != nullptr) {
      ErasePatchOwner(tb.code.exit_patch_addrs[slot], &tb);
    }
  }
}

std::pair<CachedTb*, uint8_t> TbCache::LookupPatchOwner(void* patch_addr) const noexcept {
  if (patch_addr == nullptr) {
    return {nullptr, 0U};
  }

  const size_t mask = patch_owner_table_.size() - 1U;
  size_t idx = PtrHash(patch_addr, mask);

  while (true) {
    const PatchOwnerSlot& entry = patch_owner_table_[idx];
    if (entry.state == kSlotEmpty) {
      return {nullptr, 0U};
    }
    if (entry.state == kSlotOccupied && entry.patch_addr == patch_addr) {
      return {entry.tb, entry.slot};
    }
    idx = (idx + 1U) & mask;
  }
}

void TbCache::RehashVaddrSlots(PrivVaddrBank& bank, size_t new_capacity) {
  std::vector<VaddrSlot> next(new_capacity);
  const size_t mask = new_capacity - 1U;

  for (const VaddrSlot& old : bank.vaddr_slots) {
    if (old.gen != bank.vaddr_gen) {
      continue;
    }
    size_t idx = VaddrHash(old.vaddr, mask);
    while (next[idx].gen == bank.vaddr_gen) {
      idx = (idx + 1U) & mask;
    }
    next[idx] = old;
  }

  bank.vaddr_slots = std::move(next);
}

void TbCache::InvalidateVaddrSlots(PrivVaddrBank& bank) noexcept {
  bank.vaddr_count = 0U;
  ++bank.vaddr_gen;
  if (bank.vaddr_gen == 0ULL) {
    for (VaddrSlot& slot : bank.vaddr_slots) {
      slot.gen = 0ULL;
    }
    bank.vaddr_gen = 1ULL;
  }
}

void TbCache::InvalidateAllVaddrSlots() noexcept {
  for (PrivVaddrBank& bank : priv_banks_) {
    InvalidateVaddrSlots(bank);
  }
}

void TbCache::BindVaddr(uint64_t vaddr, CachedTb& tb) {
  if (tb.code.entry == nullptr) {
    return;
  }

  PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
  if ((bank.vaddr_count + 1U) * 2U >= bank.vaddr_slots.size()) {
    RehashVaddrSlots(bank, bank.vaddr_slots.size() * 2U);
  }

  const size_t mask = bank.vaddr_slots.size() - 1U;
  size_t idx = VaddrHash(vaddr, mask);
  while (true) {
    VaddrSlot& slot = bank.vaddr_slots[idx];
    if (slot.gen != bank.vaddr_gen) {
      slot.vaddr = vaddr;
      slot.gen = bank.vaddr_gen;
      slot.tb = &tb;
      ++bank.vaddr_count;
      break;
    }
    if (slot.vaddr == vaddr) {
      slot.tb = &tb;
      break;
    }
    idx = (idx + 1U) & mask;
  }

  bank.jump_cache[JumpCacheIndex(vaddr)] = JumpCacheEntry{vaddr, tb.code.entry};
  bank.jump_cache_dirty = true;
}

void TbCache::UpdateJumpCache(uint64_t vaddr, const CachedTb& tb) noexcept {
  if (tb.code.entry == nullptr) {
    return;
  }

  PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
  bank.jump_cache[JumpCacheIndex(vaddr)] = JumpCacheEntry{vaddr, tb.code.entry};
  bank.jump_cache_dirty = true;
}

CachedTb* TbCache::Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb,
                          uint64_t phys_page1) {
  if (tb.entry == nullptr) {
    return nullptr;
  }

  CachedTb* stored = nullptr;
  CachedTb* const existing = LookupPhys(key);
  if (existing != nullptr && existing->code.entry == tb.entry) {
    stored = existing;
  } else {
    // Emplace directly into pointer-stable `std::deque<CachedTb>` storage
    // (`CachedTb` holds a non-copyable `std::atomic<bool>`), recording its
    // 4 KiB physical page(s) and private `TbKey` for O(1) invalidation.
    // Multiple non-`pcrel` VA aliases (e.g. `0x...FFE` straddle TBs spanning
    // different second physical pages) intentionally coexist, so `live_tb_count_`
    // tracks every non-invalidated record independently of `phys_count_`.
    CachedTb& rec = tbs_.emplace_back();
    rec.code = tb;
    rec.phys_page0 = key.phys_pc & ~kPageMask;
    rec.phys_page1 = (phys_page1 != kInvalidPhysPage && (phys_page1 & ~kPageMask) != rec.phys_page0)
                         ? (phys_page1 & ~kPageMask)
                         : kInvalidPhysPage;
    rec.invalidated.store(false, std::memory_order_relaxed);
    rec.key_ = key;

    stored = &rec;
    ++live_tb_count_;
    PhysInsertOrReplace(key, stored);

    // Register reverse indices (`page0_idx_`, optional `page1_idx_`, optional
    // `straddle_idx_`) so subsequent invalidations detach in strict O(1).
    auto& list0 = page_tbs_[stored->phys_page0];
    stored->page0_idx_ = static_cast<uint32_t>(list0.size());
    list0.push_back(stored);

    if (stored->phys_page1 != kInvalidPhysPage) {
      auto& list1 = page_tbs_[stored->phys_page1];
      stored->page1_idx_ = static_cast<uint32_t>(list1.size());
      list1.push_back(stored);
    }

    if ((tb.start_pc & kPageMask) == kStraddlePageOffset) {
      stored->straddle_idx_ = static_cast<uint32_t>(straddle_tbs_.size());
      straddle_tbs_.push_back(stored);
    }

    // Index direct-chaining patch addresses back to `(stored, slot)` for O(1)
    // lookup when chaining from an unchained direct-exit stub.
    for (uint8_t slot = 0U; slot < 2U; ++slot) {
      if (stored->code.exit_patch_addrs[slot] != nullptr) {
        RegisterPatchOwner(stored->code.exit_patch_addrs[slot], stored, slot);
      }
    }
  }

  BindVaddr(vaddr, *stored);
  return stored;
}

void TbCache::DetachIncomingPatch(void* target_entry, void* patch_addr, size_t incoming_idx) {
  const auto it = incoming_patches_.find(target_entry);
  if (it == incoming_patches_.end()) {
    return;
  }

  auto& list = it->second;
  assert(incoming_idx < list.size() && list[incoming_idx] == patch_addr);
  (void)patch_addr;

  // O(1) swap-and-pop while updating the relocated patch's `incoming_idx`.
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

void TbCache::DetachTbFromPage(uint64_t page_base, CachedTb& rec) {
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

  // O(1) swap-and-pop while keeping the moved record's page index consistent.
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
  }
}

void TbCache::DetachStraddle(CachedTb& rec) noexcept {
  if (rec.straddle_idx_ == CachedTb::kInvalidListIdx) {
    return;
  }

  const uint32_t idx = rec.straddle_idx_;
  rec.straddle_idx_ = CachedTb::kInvalidListIdx;
  assert(idx < straddle_tbs_.size() && straddle_tbs_[idx] == &rec);

  // O(1) swap-and-pop in `straddle_tbs_`.
  if (static_cast<size_t>(idx) + 1U < straddle_tbs_.size()) {
    CachedTb* const moved = straddle_tbs_.back();
    straddle_tbs_[idx] = moved;
    moved->straddle_idx_ = idx;
  }
  straddle_tbs_.pop_back();
}

Status TbCache::Chain(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb) {
  if (slot >= 2U) {
    return Status::Error(ErrorCode::OUT_OF_RANGE, "TbCache::Chain: exit slot must be 0 or 1");
  }

  void* const patch_addr = from_tb.code.exit_patch_addrs[slot];
  if (patch_addr == nullptr || to_tb.code.entry == nullptr) {
    return Status::Ok();
  }

  const ChainKind kind = ClassifyChain(from_tb, to_tb);
  if (kind == ChainKind::DISALLOWED) {
    return Status::Ok();
  }

  const auto existing = active_patches_.find(patch_addr);
  if (existing != active_patches_.end() && existing->second.target_entry == to_tb.code.entry) {
    return Status::Ok();
  }

  // Only capture the original unpatched bytes on the FIRST patch of `patch_addr`;
  // re-chaining an already patched slot preserves its original `PatchBackup`.
  PatchBackup captured_backup{};
  PatchBackup* const backup_out = (existing == active_patches_.end()) ? &captured_backup : nullptr;

  const Status patch_status =
      backend_.PatchDirectJump(code_cache_, patch_addr, to_tb.code.entry, backup_out);
  if (!patch_status.IsOk()) {
    return patch_status;
  }

  const bool cross_page = (kind == ChainKind::CROSS_PAGE);
  if (existing != active_patches_.end()) {
    void* const old_target = existing->second.target_entry;
    const size_t old_inc_idx = existing->second.incoming_idx;
    const bool was_cross_page = existing->second.cross_page;
    DetachIncomingPatch(old_target, patch_addr, old_inc_idx);

    auto& new_list = incoming_patches_[to_tb.code.entry];
    const size_t new_inc_idx = new_list.size();
    new_list.push_back(patch_addr);

    existing->second.target_entry = to_tb.code.entry;
    existing->second.incoming_idx = new_inc_idx;
    existing->second.cross_page = was_cross_page || cross_page;
    if (!was_cross_page && cross_page) {
      cross_page_addrs_.push_back(patch_addr);
    }
  } else {
    if (captured_backup.Empty()) {
      assert(false && "JitBackend::PatchDirectJump succeeded without populating PatchBackup");
      return Status::Error(ErrorCode::INTERNAL_ERROR,
                           "TbCache::Chain: backend succeeded without capturing PatchBackup");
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

  ++chain_count_;
  if (stats_ != nullptr) {
    ++stats_->direct_chain_hits;
  }
  return Status::Ok();
}

void TbCache::FlushVaddrCache() {
  InvalidateAllVaddrSlots();
  ClearAllJumpCaches();

  // Page-straddling TBs starting at `0x...FFE` fetch their upper 16 bits from
  // the next virtual page (`P + 1`), so `phys_pc` of byte 0 alone cannot validate
  // them across Sv39 `satp` / `sfence.vma` switches.
  if (!straddle_tbs_.empty()) {
    for (CachedTb* const rec : straddle_tbs_) {
      if (rec == nullptr) {
        continue;
      }
      rec->straddle_idx_ = CachedTb::kInvalidListIdx;
      if (rec->IsInvalidated()) {
        continue;
      }

      rec->MarkInvalidated();
      --live_tb_count_;
      EraseTbPatchOwners(*rec);
      DetachTbFromPage(rec->phys_page0, *rec);
      if (rec->phys_page1 != kInvalidPhysPage) {
        DetachTbFromPage(rec->phys_page1, *rec);
      }
      (void)PhysEraseIfMatches(rec->key_, rec);
    }
    straddle_tbs_.clear();
  }

  if (!cross_page_addrs_.empty()) {
    // Coalesce host W^X transitions across all restored cross-page patches.
    auto batch_scope = code_cache_.BeginBatchPatch();
    for (void* const patch_addr : cross_page_addrs_) {
      const auto it = active_patches_.find(patch_addr);
      if (it == active_patches_.end()) {
        continue;
      }
      if (code_cache_.ContainsActiveSpan(patch_addr, it->second.backup.size)) {
        const Status unchain_st =
            backend_.UnpatchDirectJump(code_cache_, patch_addr, it->second.backup);
        assert(unchain_st.IsOk());
        (void)unchain_st;
      }
      DetachIncomingPatch(it->second.target_entry, patch_addr, it->second.incoming_idx);
      active_patches_.erase(it);
    }
    cross_page_addrs_.clear();
  }

  ++vaddr_flush_count_;
}

size_t TbCache::InvalidatePhysPage(uint64_t paddr) {
  const uint64_t page = paddr & ~kPageMask;
  const auto page_it = page_tbs_.find(page);
  if (page_it == page_tbs_.end()) {
    return 0U;
  }

  // Move out the victim list before mutating `page_tbs_` so sibling-page
  // detaches for straddling TBs never invalidate our iterator.
  std::vector<CachedTb*> victims = std::move(page_it->second);
  page_tbs_.erase(page_it);

  size_t invalidated_count = 0;

  {
    // Coalesce host W^X transitions across all restored edges.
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
      --live_tb_count_;
      ++invalidated_count;

      // Reclaim `patch_owner_table_` slots so SMC workloads never leak entries.
      EraseTbPatchOwners(*rec);

      // Remove from physical lookup table and straddle tracking using private key.
      (void)PhysEraseIfMatches(rec->key_, rec);
      DetachStraddle(*rec);

      // If this was a `0x...FFE` straddling TB, detach it from its sibling page in O(1).
      if (rec->phys_page0 != page && rec->phys_page0 != kInvalidPhysPage) {
        DetachTbFromPage(rec->phys_page0, *rec);
      }
      if (rec->phys_page1 != page && rec->phys_page1 != kInvalidPhysPage) {
        DetachTbFromPage(rec->phys_page1, *rec);
      }

      // Unchain every incoming direct branch targeting `rec->code.entry` so live
      // TBs on other pages fall back to their exit stub instead of jumping into
      // stale machine code.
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
                backend_.UnpatchDirectJump(code_cache_, patch_addr, act_it->second.backup);
            assert(st.IsOk());
            (void)st;
          }
          active_patches_.erase(act_it);
        }
      }

      // Restore and detach `rec`'s own outgoing patches so every invalidated
      // TB's exit slot returns to its unchained stub uniformly regardless of
      // victim iteration order, and target reverse lists stay clean.
      for (uint8_t slot = 0; slot < 2U; ++slot) {
        void* const out_patch = rec->code.exit_patch_addrs[slot];
        if (out_patch == nullptr) {
          continue;
        }
        if (const auto act_it = active_patches_.find(out_patch); act_it != active_patches_.end()) {
          if (code_cache_.ContainsActiveSpan(out_patch, act_it->second.backup.size)) {
            const Status st =
                backend_.UnpatchDirectJump(code_cache_, out_patch, act_it->second.backup);
            assert(st.IsOk());
            (void)st;
          }
          DetachIncomingPatch(act_it->second.target_entry, out_patch, act_it->second.incoming_idx);
          active_patches_.erase(act_it);
        }
      }
    }
  }

  // Periodically prune dead entries from `cross_page_addrs_` so SMC-heavy
  // workloads without `sfence.vma` do not accumulate stale patch pointers.
  if (cross_page_addrs_.size() > active_patches_.size() * 2U + 64U) {
    cross_page_addrs_.erase(
        std::remove_if(
            cross_page_addrs_.begin(), cross_page_addrs_.end(),
            [this](void* addr) { return active_patches_.find(addr) == active_patches_.end(); }),
        cross_page_addrs_.end());
  }

  if (invalidated_count > 0U) {
    // O(1) generation bump across all 3 privilege banks + dirty `JumpCache` wipes
    // ensures no stale VA alias or indirect jump can reach an evicted TB.
    InvalidateAllVaddrSlots();
    ClearAllJumpCaches();

    ++page_invalidation_count_;
    if (stats_ != nullptr) {
      ++stats_->page_invalidations;
    }
  }

  return invalidated_count;
}

void TbCache::FlushAll() {
  code_cache_.Reset();
  std::fill(phys_table_.begin(), phys_table_.end(), PhysSlot{});
  phys_count_ = 0U;
  phys_tombstones_ = 0U;

  std::fill(patch_owner_table_.begin(), patch_owner_table_.end(), PatchOwnerSlot{});
  patch_owner_count_ = 0U;
  patch_owner_tombstones_ = 0U;

  page_tbs_.clear();
  straddle_tbs_.clear();
  InvalidateAllVaddrSlots();
  tbs_.clear();
  live_tb_count_ = 0U;
  active_patches_.clear();
  incoming_patches_.clear();
  cross_page_addrs_.clear();
  ClearAllJumpCaches();

  ++flush_count_;
  if (stats_ != nullptr) {
    ++stats_->code_cache_flushes;
  }
}

void TbCache::ClearJumpCache(PrivVaddrBank& bank) noexcept {
  if (!bank.jump_cache_dirty) {
    return;
  }
  bank.jump_cache.fill(JumpCacheEntry{kInvalidJumpVaddr, nullptr});
  bank.jump_cache_dirty = false;
}

void TbCache::ClearAllJumpCaches() noexcept {
  for (PrivVaddrBank& bank : priv_banks_) {
    ClearJumpCache(bank);
  }
}

}  // namespace prism
