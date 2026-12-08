#pragma once

// =============================================================================
// jit/local_vaddr_cache.hpp — Per-Hart Lock-Free 3-Bank Vaddr & JumpCache
// =============================================================================
//
// Provides the hart-private virtual-address lookup layer used when `--smp > 1`
// executes against a machine-wide `SharedTbStore`. Every hot-path operation
// (`LookupVaddr`, `BindVaddr`, `UpdateJumpCache`, `SetActivePriv`, `FlushAll`)
// runs 100% lock-free on the owning hart thread with zero cross-hart
// contention:
//
//   - 3 Independent Privilege Banks (`0=USER`, `1=SUPERVISOR`, `2=MACHINE`):
//     Privilege transitions (`ecall`, `sret`, `mret`, traps) switch banks in
//     O(1) by updating `active_priv_idx_` and `cpu.jump_cache_ptr` without
//     flushing any bank.
//   - Generation-Stamped Open-Addressed `vaddr_slots`:
//     `FlushAll()` invalidates all 3 virtual-address tables in O(1) via a
//     generation increment and wipes only dirty 2048-entry `JumpCache` arrays.
//   - Concurrent SMC Safety:
//     `LookupVaddr()` checks `!slot.tb->IsInvalidated()` (acquire load) so a
//     shared TB invalidated by a remote hart's SMC write is never returned as
//     a valid virtual-address hit even before `pending_smc_pages` drains.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/types.hpp"
#include "jit/tb_types.hpp"

namespace prism {

// Per-hart lock-free 3-bank virtual-address table and inline `JumpCache`.
class LocalVaddrCache {
 public:
  static constexpr size_t kNumPrivBanks = prism::kNumPrivBanks;
  static constexpr size_t kInitialVaddrSlots = 4096;

  LocalVaddrCache() {
    for (PrivVaddrBank& bank : priv_banks_) {
      bank.vaddr_slots.resize(kInitialVaddrSlots);
      bank.vaddr_gen = 1ULL;
      bank.vaddr_count = 0U;
      bank.jump_cache_dirty = true;
      ClearJumpCache(bank);
    }
  }

  LocalVaddrCache(const LocalVaddrCache&) = delete;
  LocalVaddrCache& operator=(const LocalVaddrCache&) = delete;

  // Selects the active privilege bank (`USER`, `SUPERVISOR`, `MACHINE`) without
  // flushing any bank.
  void SetActivePriv(PrivMode priv) noexcept { active_priv_idx_ = prism::PrivBankIndex(priv); }

  PrivMode ActivePriv() const noexcept {
    if (active_priv_idx_ == 0U) {
      return PrivMode::USER;
    }
    if (active_priv_idx_ == 1U) {
      return PrivMode::SUPERVISOR;
    }
    return PrivMode::MACHINE;
  }

  // Fast virtual-address lookup in the active privilege bank. Returns `nullptr`
  // on miss or if the referenced shared `CachedTb` has already been invalidated.
  CachedTb* LookupVaddr(uint64_t vaddr) const noexcept {
    const PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
    const size_t mask = bank.vaddr_slots.size() - 1U;
    size_t idx = VaddrHash(vaddr, mask);

    while (true) {
      const VaddrSlot& slot = bank.vaddr_slots[idx];
      if (slot.gen != bank.vaddr_gen) {
        return nullptr;
      }
      if (slot.vaddr == vaddr) {
        if (slot.tb == nullptr || slot.tb->IsInvalidated()) {
          return nullptr;
        }
        return slot.tb;
      }
      idx = (idx + 1U) & mask;
    }
  }

  // Binds `vaddr` -> `tb` in the active privilege bank's `vaddr_slots` and
  // inline `JumpCache`.
  void BindVaddr(uint64_t vaddr, CachedTb& tb) {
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

    bank.jump_cache[prism::JumpCacheIndex(vaddr)] = JumpCacheEntry{vaddr, tb.code.entry};
    bank.jump_cache_dirty = true;
  }

  // Refreshes the active privilege bank's inline `JumpCache` entry for `vaddr`.
  void UpdateJumpCache(uint64_t vaddr, const CachedTb& tb) noexcept {
    if (tb.code.entry == nullptr || tb.IsInvalidated()) {
      return;
    }

    PrivVaddrBank& bank = priv_banks_[active_priv_idx_];
    bank.jump_cache[prism::JumpCacheIndex(vaddr)] = JumpCacheEntry{vaddr, tb.code.entry};
    bank.jump_cache_dirty = true;
  }

  // Invalidates all 3 virtual-address tables in O(1) and wipes dirty
  // `JumpCache`s WITHOUT incrementing `vaddr_flush_count_` (used by `TbCache`
  // on page-granular SMC invalidation and full code-cache flushes).
  void ClearEntries() noexcept {
    for (PrivVaddrBank& bank : priv_banks_) {
      InvalidateVaddrSlots(bank);
      ClearJumpCache(bank);
    }
  }

  // Invalidates all 3 virtual-address tables in O(1), wipes dirty `JumpCache`s,
  // and increments `vaddr_flush_count_`.
  void FlushAll() noexcept {
    ClearEntries();
    ++vaddr_flush_count_;
  }

  JumpCacheEntry* JumpCacheData() noexcept {
    return priv_banks_[active_priv_idx_].jump_cache.data();
  }
  const JumpCacheEntry* JumpCacheData() const noexcept {
    return priv_banks_[active_priv_idx_].jump_cache.data();
  }

  JumpCacheEntry* JumpCacheData(PrivMode priv) noexcept {
    return priv_banks_[prism::PrivBankIndex(priv)].jump_cache.data();
  }
  const JumpCacheEntry* JumpCacheData(PrivMode priv) const noexcept {
    return priv_banks_[prism::PrivBankIndex(priv)].jump_cache.data();
  }

  uint64_t VaddrFlushCount() const noexcept { return vaddr_flush_count_; }

 private:
  struct VaddrSlot {
    uint64_t vaddr = 0;
    uint64_t gen = 0;
    CachedTb* tb = nullptr;
  };

  struct PrivVaddrBank {
    std::vector<VaddrSlot> vaddr_slots;
    uint64_t vaddr_gen = 1;
    size_t vaddr_count = 0;
    alignas(16) std::array<JumpCacheEntry, kJumpCacheSize> jump_cache{};
    bool jump_cache_dirty = true;
  };

  static size_t VaddrHash(uint64_t vaddr, size_t mask) noexcept {
    return static_cast<size_t>(((vaddr * 0x9e3779b97f4a7c15ULL) >> 32) & mask);
  }

  static void ClearJumpCache(PrivVaddrBank& bank) noexcept {
    if (!bank.jump_cache_dirty) {
      return;
    }
    bank.jump_cache.fill(JumpCacheEntry{kInvalidJumpVaddr, nullptr});
    bank.jump_cache_dirty = false;
  }

  static void InvalidateVaddrSlots(PrivVaddrBank& bank) noexcept {
    bank.vaddr_count = 0U;
    ++bank.vaddr_gen;
    if (bank.vaddr_gen == 0ULL) {
      for (VaddrSlot& slot : bank.vaddr_slots) {
        slot.gen = 0ULL;
      }
      bank.vaddr_gen = 1ULL;
    }
  }

  static void RehashVaddrSlots(PrivVaddrBank& bank, size_t new_capacity) {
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

  std::array<PrivVaddrBank, kNumPrivBanks> priv_banks_{};
  size_t active_priv_idx_ = 2U;  // Starts in Machine mode.
  uint64_t vaddr_flush_count_ = 0;
};

}  // namespace prism
