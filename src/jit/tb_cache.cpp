// =============================================================================
// jit/tb_cache.cpp — 3-Bank Translation Block Cache, Chaining, & JumpCache
// =============================================================================

#include "jit/tb_cache.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>

#include "core/stats.hpp"
#include "jit/jit_memory.hpp"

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

size_t PtrHash(const void* ptr, size_t mask) noexcept {
  const uint64_t v = reinterpret_cast<uintptr_t>(ptr);
  return static_cast<size_t>((((v >> 2) * 0x9e3779b97f4a7c15ULL) >> 32) & mask);
}

bool IsActiveCodeU32(const CodeCache& cache, const void* addr) noexcept {
  if (!cache.Contains(addr) || cache.Base() == nullptr) {
    return false;
  }
  const uintptr_t p = reinterpret_cast<uintptr_t>(addr);
  const uintptr_t base = reinterpret_cast<uintptr_t>(cache.Base());
  if ((p % sizeof(uint32_t)) != 0U) {
    return false;
  }
  const size_t offset = static_cast<size_t>(p - base);
  return offset <= cache.UsedBytes() && sizeof(uint32_t) <= (cache.UsedBytes() - offset);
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

PrivMode TbCache::ActivePriv() const noexcept {
  if (active_priv_idx_ == 0U) {
    return PrivMode::USER;
  }
  if (active_priv_idx_ == 1U) {
    return PrivMode::SUPERVISOR;
  }
  return PrivMode::MACHINE;
}

CompiledTb* TbCache::LookupVaddr(uint64_t vaddr) const {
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

CompiledTb* TbCache::LookupPhys(const TbKey& key) const {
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

void TbCache::PhysInsertOrReplace(const TbKey& key, CompiledTb* tb) {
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

bool TbCache::PhysEraseIfMatches(const TbKey& key, const CompiledTb* expected_tb) noexcept {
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
    if (old.patch_addr == nullptr) {
      continue;
    }
    size_t idx = PtrHash(old.patch_addr, mask);
    while (next[idx].patch_addr != nullptr) {
      idx = (idx + 1U) & mask;
    }
    next[idx] = old;
  }

  patch_owner_table_ = std::move(next);
}

void TbCache::RegisterPatchOwner(void* patch_addr, CompiledTb* tb, uint8_t slot) {
  if (patch_addr == nullptr) {
    return;
  }

  if ((patch_owner_count_ + 1U) * 2U >= patch_owner_table_.size()) {
    RehashPatchOwners(patch_owner_table_.size() * 2U);
  }

  const size_t mask = patch_owner_table_.size() - 1U;
  size_t idx = PtrHash(patch_addr, mask);
  while (true) {
    PatchOwnerSlot& entry = patch_owner_table_[idx];
    if (entry.patch_addr == nullptr) {
      entry = PatchOwnerSlot{patch_addr, tb, slot};
      ++patch_owner_count_;
      return;
    }
    if (entry.patch_addr == patch_addr) {
      entry.tb = tb;
      entry.slot = slot;
      return;
    }
    idx = (idx + 1U) & mask;
  }
}

std::pair<CompiledTb*, uint8_t> TbCache::LookupPatchOwner(void* patch_addr) const noexcept {
  if (patch_addr == nullptr) {
    return {nullptr, 0U};
  }

  const size_t mask = patch_owner_table_.size() - 1U;
  size_t idx = PtrHash(patch_addr, mask);
  while (true) {
    const PatchOwnerSlot& entry = patch_owner_table_[idx];
    if (entry.patch_addr == nullptr) {
      return {nullptr, 0U};
    }
    if (entry.patch_addr == patch_addr) {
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

void TbCache::BindVaddr(uint64_t vaddr, CompiledTb& tb) {
  if (tb.entry == nullptr) {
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

  bank.jump_cache[JumpCacheIndex(vaddr)] = JumpCacheEntry{vaddr, tb.entry};
  bank.jump_cache_dirty = true;
}

void TbCache::UpdateJumpCache(uint64_t vaddr, const CompiledTb& tb) noexcept {
  if (tb.entry == nullptr) {
    return;
  }
  PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
  bank.jump_cache[JumpCacheIndex(vaddr)] = JumpCacheEntry{vaddr, tb.entry};
  bank.jump_cache_dirty = true;
}

CompiledTb* TbCache::Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb,
                            uint64_t phys_page1) {
  if (tb.entry == nullptr) {
    return nullptr;
  }

  CompiledTb* stored = nullptr;
  CompiledTb* const existing = LookupPhys(key);
  if (existing != nullptr && existing->entry == tb.entry) {
    stored = existing;
  } else {
    // Compute the 4 KiB physical page(s) covered by this TB and embed `key`
    // directly inside `CompiledTb` so `InvalidatePhysPage` needs no side map.
    CompiledTb copy = tb;
    copy.phys_page0 = key.phys_pc & ~kPageMask;
    copy.phys_page1 =
        (phys_page1 != kInvalidPhysPage && (phys_page1 & ~kPageMask) != copy.phys_page0)
            ? (phys_page1 & ~kPageMask)
            : kInvalidPhysPage;
    copy.key_phys_pc = key.phys_pc;
    copy.key_flags = key.flags;
    copy.key_priv = key.priv;
    copy.invalidated = false;

    tbs_.push_back(copy);
    stored = &tbs_.back();
    PhysInsertOrReplace(key, stored);

    page_tbs_[stored->phys_page0].push_back(stored);
    if (stored->phys_page1 != kInvalidPhysPage) {
      page_tbs_[stored->phys_page1].push_back(stored);
    }

    if ((tb.start_pc & kPageMask) == (kPageSize - 2ULL)) {
      straddle_tbs_.push_back(stored);
    }

    for (uint8_t slot = 0U; slot < 2U; ++slot) {
      if (stored->exit_patch_addrs[slot] != nullptr) {
        RegisterPatchOwner(stored->exit_patch_addrs[slot], stored, slot);
      }
    }
  }

  BindVaddr(vaddr, *stored);
  return stored;
}

void TbCache::DetachIncomingPatch(void* target_entry, void* patch_addr) {
  const auto it = incoming_patches_.find(target_entry);
  if (it == incoming_patches_.end()) {
    return;
  }

  auto& list = it->second;
  list.erase(std::remove(list.begin(), list.end(), patch_addr), list.end());
  if (list.empty()) {
    incoming_patches_.erase(it);
  }
}

void TbCache::DetachTbFromPage(uint64_t page_base, const CompiledTb* tb) {
  const auto it = page_tbs_.find(page_base);
  if (it == page_tbs_.end()) {
    return;
  }

  auto& list = it->second;
  list.erase(std::remove(list.begin(), list.end(), tb), list.end());
  if (list.empty()) {
    page_tbs_.erase(it);
  }
}

Status TbCache::Chain(CompiledTb& from_tb, uint8_t slot, const CompiledTb& to_tb) {
  if (slot >= 2U) {
    return Status::Error(ErrorCode::OUT_OF_RANGE, "TbCache::Chain: exit slot must be 0 or 1");
  }

  void* const patch_addr = from_tb.exit_patch_addrs[slot];
  if (patch_addr == nullptr || to_tb.entry == nullptr) {
    return Status::Ok();
  }

  // Never direct-chain between a PC-relative TB and a non-PC-relative TB (e.g.
  // a `0x...FFE` straddle TB) or across distinct physical pages for PC-relative
  // TBs: direct `B` bypasses `pc_page_base` updates and would feed a stale page
  // base into `to_tb`.
  if (from_tb.pcrel != to_tb.pcrel || (from_tb.pcrel && (from_tb.phys_page0 == kInvalidPhysPage ||
                                                         from_tb.phys_page0 != to_tb.phys_page0))) {
    return Status::Ok();
  }

  const auto existing = active_patches_.find(patch_addr);
  if (existing != active_patches_.end() && existing->second.target_entry == to_tb.entry) {
    return Status::Ok();
  }

  // Capture the original unpatched `B direct_stub` word before overwriting so
  // `FlushVaddrCache()` can restore cross-page exits without a full reset.
  uint32_t orig_insn = 0;
  bool have_orig = false;
  if (existing != active_patches_.end()) {
    orig_insn = existing->second.orig_insn;
    have_orig = true;
  } else if (IsActiveCodeU32(code_cache_, patch_addr)) {
    std::memcpy(&orig_insn, patch_addr, sizeof(orig_insn));
    have_orig = true;
  }

  const Status patch_status = backend_.PatchDirectJump(code_cache_, patch_addr, to_tb.entry);
  if (!patch_status.IsOk()) {
    return patch_status;
  }

  // Same-page PC-relative direct edges depend only on the shared 4 KiB physical
  // page (`phys_page0`), never on virtual base addresses, so they survive
  // `FlushVaddrCache()` across ASLR processes. Any cross-page edge, pcrel/
  // non-pcrel mismatch, or `0x...FFE` straddle edge must be unchained on
  // `satp` / `sfence.vma` flushes.
  const bool from_straddle = ((from_tb.start_pc & kPageMask) == (kPageSize - 2ULL));
  const bool to_straddle = ((to_tb.start_pc & kPageMask) == (kPageSize - 2ULL));
  const bool same_pcrel_page =
      from_tb.pcrel && to_tb.pcrel && from_tb.phys_page0 != kInvalidPhysPage &&
      from_tb.phys_page0 == to_tb.phys_page0 && !from_straddle && !to_straddle;
  const bool cross_page =
      same_pcrel_page ? false
                      : (((from_tb.start_pc & ~kPageMask) != (to_tb.start_pc & ~kPageMask)) ||
                         (from_tb.pcrel != to_tb.pcrel) || from_straddle || to_straddle);
  if (have_orig) {
    if (existing != active_patches_.end()) {
      void* const old_target = existing->second.target_entry;
      const bool was_cross_page = existing->second.cross_page;
      DetachIncomingPatch(old_target, patch_addr);

      existing->second.target_entry = to_tb.entry;
      existing->second.cross_page = was_cross_page || cross_page;
      incoming_patches_[to_tb.entry].push_back(patch_addr);
      if (!was_cross_page && cross_page) {
        cross_page_addrs_.push_back(patch_addr);
      }
    } else {
      active_patches_.emplace(patch_addr, PatchedEdge{orig_insn, to_tb.entry, cross_page});
      incoming_patches_[to_tb.entry].push_back(patch_addr);
      if (cross_page) {
        cross_page_addrs_.push_back(patch_addr);
      }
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
    for (CompiledTb* const tb : straddle_tbs_) {
      if (tb == nullptr || tb->invalidated) {
        continue;
      }
      tb->invalidated = true;
      DetachTbFromPage(tb->phys_page0, tb);
      if (tb->phys_page1 != kInvalidPhysPage) {
        DetachTbFromPage(tb->phys_page1, tb);
      }
      const TbKey key{tb->key_phys_pc, tb->key_priv, tb->key_flags};
      (void)PhysEraseIfMatches(key, tb);
    }
    straddle_tbs_.clear();
  }

  if (!cross_page_addrs_.empty()) {
    // Coalesce `MAP_JIT` write-protection toggles across all restored patches.
    JitMemory::WriteScope write_scope;
    for (void* const patch_addr : cross_page_addrs_) {
      const auto it = active_patches_.find(patch_addr);
      if (it == active_patches_.end()) {
        continue;
      }
      if (IsActiveCodeU32(code_cache_, patch_addr)) {
        const Status unchain_st = code_cache_.PatchU32(patch_addr, it->second.orig_insn);
        assert(unchain_st.IsOk());
        (void)unchain_st;
      }
      DetachIncomingPatch(it->second.target_entry, patch_addr);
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
  std::vector<CompiledTb*> victims = std::move(page_it->second);
  page_tbs_.erase(page_it);

  size_t invalidated_count = 0;

  {
    // Coalesce `MAP_JIT` write-protection toggles across all restored edges.
    JitMemory::WriteScope write_scope;

    for (CompiledTb* const tb : victims) {
      if (tb == nullptr || tb->invalidated) {
        continue;
      }

      tb->invalidated = true;
      ++invalidated_count;

      // Remove from physical lookup table and straddle tracking using embedded key.
      const TbKey key{tb->key_phys_pc, tb->key_priv, tb->key_flags};
      (void)PhysEraseIfMatches(key, tb);
      if ((tb->start_pc & kPageMask) == (kPageSize - 2ULL)) {
        straddle_tbs_.erase(std::remove(straddle_tbs_.begin(), straddle_tbs_.end(), tb),
                            straddle_tbs_.end());
      }

      // If this was a `0x...FFE` straddling TB, detach it from its sibling page.
      if (tb->phys_page0 != page && tb->phys_page0 != kInvalidPhysPage) {
        DetachTbFromPage(tb->phys_page0, tb);
      }
      if (tb->phys_page1 != page && tb->phys_page1 != kInvalidPhysPage) {
        DetachTbFromPage(tb->phys_page1, tb);
      }

      // Unchain every incoming direct branch targeting `tb->entry` so live
      // TBs on other pages fall back to their exit stub instead of jumping
      // into stale machine code.
      if (const auto inc_it = incoming_patches_.find(tb->entry);
          inc_it != incoming_patches_.end()) {
        std::vector<void*> incoming = std::move(inc_it->second);
        incoming_patches_.erase(inc_it);

        for (void* const patch_addr : incoming) {
          const auto act_it = active_patches_.find(patch_addr);
          if (act_it == active_patches_.end()) {
            continue;
          }
          if (IsActiveCodeU32(code_cache_, patch_addr)) {
            const Status st = code_cache_.PatchU32(patch_addr, act_it->second.orig_insn);
            assert(st.IsOk());
            (void)st;
          }
          active_patches_.erase(act_it);
        }
      }

      // Restore and detach `tb`'s own outgoing patches so every invalidated
      // TB's exit slot returns to its unchained stub uniformly regardless
      // of victim iteration order, and target reverse lists stay clean.
      for (uint8_t slot = 0; slot < 2U; ++slot) {
        void* const out_patch = tb->exit_patch_addrs[slot];
        if (out_patch == nullptr) {
          continue;
        }
        if (const auto act_it = active_patches_.find(out_patch); act_it != active_patches_.end()) {
          if (IsActiveCodeU32(code_cache_, out_patch)) {
            const Status st = code_cache_.PatchU32(out_patch, act_it->second.orig_insn);
            assert(st.IsOk());
            (void)st;
          }
          DetachIncomingPatch(act_it->second.target_entry, out_patch);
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

  page_tbs_.clear();
  straddle_tbs_.clear();
  InvalidateAllVaddrSlots();
  tbs_.clear();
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
