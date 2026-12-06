#pragma once

// =============================================================================
// jit/tb_cache.hpp — 3-Bank Translation Block Cache, Chaining, & JumpCache
// =============================================================================
//
// Coordinates compiled Translation Block (`CompiledTb`) lookup, direct branch
// patching (`Chain`), per-privilege inline indirect jump caching (`JumpCache`),
// and address-space / SMC invalidation (`FlushVaddrCache`, `InvalidatePhysPage`,
// `FlushAll`):
//
//   - 3 Privilege Vaddr / `JumpCache` Banks (`USER`, `SUPERVISOR`, `MACHINE`):
//     Each privilege mode owns an independent open-addressed `vaddr_slots`
//     table and 2048-entry `JumpCache`. Switching privilege on `ecall`, `sret`,
//     `mret`, or traps updates `SetActivePriv(priv)` + `cpu.jump_cache_ptr` in
//     O(1) with ZERO vaddr/JumpCache flushes and ZERO cross-page unchaining.
//   - Flat Open-Addressed `phys_table_` & `patch_owner_table_`:
//     Both tables use 3-state open addressing (empty/occupied/tombstone) so
//     invalidated TBs reclaim their patch-owner slots cleanly under SMC-heavy
//     workloads without monotonic table growth.
//   - O(1) Metadata Detachment:
//     Private `TbRecord` indices (`page0_idx`, `page1_idx`, `straddle_idx`)
//     and `PatchedEdge::incoming_idx` keep `DetachTbFromPage`, `DetachStraddle`,
//     and `DetachIncomingPatch` strictly O(1) swap-and-pop.
//   - `JumpCacheEntry`: 16-byte, 16-byte-aligned `{vaddr, tb_entry}` slot
//     probed directly in ARM64 assembly on `ExitIndirect` via `(vaddr >> 1) & 0x7FF`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <type_traits>
#include <unordered_map>
#include <utility>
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

// Fixed capacity of each direct-mapped inline `JumpCache` (must be power of 2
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

// Hash functor for `TbKey` used by `TbCache::phys_table_`.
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

// Manages compiled Translation Blocks, direct branch chaining, and 3-bank `JumpCache`.
class TbCache {
 public:
  static constexpr size_t kNumPrivBanks = 3;

  // Classification of a direct-chaining edge between two `CompiledTb`s, shared
  // between `TbCache::Chain` and `JitExecutionEngine`'s `edge_hot` heuristic.
  enum class ChainKind : uint8_t {
    DISALLOWED = 0,  // Cannot direct-chain (invalidated, pcrel mismatch, or cross-page pcrel).
    SAME_PAGE = 1,   // Safe to preserve across `FlushVaddrCache()`.
    CROSS_PAGE = 2,  // Must be unchained on `FlushVaddrCache()` (cross-page or `0xFFE` straddle).
  };

  explicit TbCache(CodeCache& code_cache, JitBackend& backend, ExecStats* stats = nullptr);

  TbCache(const TbCache&) = delete;
  TbCache& operator=(const TbCache&) = delete;

  // Single source of truth determining whether `from_tb -> to_tb` may be
  // direct-chained and whether the patched edge requires unchaining on vaddr flush.
  static ChainKind ClassifyChain(const CompiledTb& from_tb, const CompiledTb& to_tb) noexcept;

  // Selects the active privilege bank (`USER`, `SUPERVISOR`, `MACHINE`) used by
  // `LookupVaddr`, `BindVaddr`, and `JumpCacheData()` without flushing any bank.
  void SetActivePriv(PrivMode priv) noexcept { active_priv_idx_ = PrivBankIndex(priv); }
  PrivMode ActivePriv() const noexcept;

  // Fast virtual-address lookup in the active privilege bank.
  CompiledTb* LookupVaddr(uint64_t vaddr) const;

  // Physical-address lookup preserved across `satp` switches / `sfence.vma`.
  CompiledTb* LookupPhys(const TbKey& key) const;

  // Looks up the owning `(CompiledTb*, exit_slot)` for a direct-branch patch
  // address emitted by `Arm64Backend` (returns `{nullptr, 0}` if absent).
  std::pair<CompiledTb*, uint8_t> LookupPatchOwner(void* patch_addr) const noexcept;

  // Stores `tb` under `key`, registers its patch slots, and binds `vaddr` in
  // the active privilege bank's `vaddr_slots` and `jump_cache`.
  // When `tb` is a `0x...FFE` page-straddling 32-bit instruction, pass `phys_page1`
  // (the second physical page) so `InvalidatePhysPage` on either page evicts it.
  // Returns `nullptr` if `tb.entry == nullptr`.
  CompiledTb* Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb,
                     uint64_t phys_page1 = kInvalidPhysPage);

  // Binds `vaddr` -> `tb` in the active privilege bank's `vaddr_slots` and `jump_cache`.
  void BindVaddr(uint64_t vaddr, CompiledTb& tb);

  // Refreshes the active privilege bank's inline `JumpCache` slot for `vaddr`
  // (e.g., after a `JumpCache` hash-collision eviction on a `vaddr_slots` hit).
  void UpdateJumpCache(uint64_t vaddr, const CompiledTb& tb) noexcept;

  // Patches `from_tb.exit_patch_addrs[slot]` to jump directly to `to_tb.entry`.
  // Records cross-page patches so `FlushVaddrCache()` can unchain them safely.
  Status Chain(CompiledTb& from_tb, uint8_t slot, const CompiledTb& to_tb);

  // Clears virtual-address mappings across all 3 privilege banks, invalidates
  // dirty `jump_cache`s, and unchains any cross-4 KiB-page direct jumps.
  void FlushVaddrCache();

  // Invalidates and unchains ONLY the TBs whose physical bytes reside on the
  // 4 KiB physical page containing `paddr`, leaving all other pages cached and
  // chained in `CodeCache`. Returns the number of TBs invalidated.
  size_t InvalidatePhysPage(uint64_t paddr);

  // Resets `CodeCache` and clears all TB maps, patch records, and `jump_cache`s.
  void FlushAll();

  JumpCacheEntry* JumpCacheData() noexcept {
    return priv_banks_[active_priv_idx_].jump_cache.data();
  }
  const JumpCacheEntry* JumpCacheData() const noexcept {
    return priv_banks_[active_priv_idx_].jump_cache.data();
  }

  JumpCacheEntry* JumpCacheData(PrivMode priv) noexcept {
    return priv_banks_[PrivBankIndex(priv)].jump_cache.data();
  }
  const JumpCacheEntry* JumpCacheData(PrivMode priv) const noexcept {
    return priv_banks_[PrivBankIndex(priv)].jump_cache.data();
  }

  // Exact count of live (non-invalidated) `CompiledTb` instances in the cache,
  // including multiple non-`pcrel` VA aliases that share a `TbKey`.
  size_t TbCount() const noexcept { return live_tb_count_; }

  // Active number of live patch-owner slots tracked in `patch_owner_table_`.
  size_t PatchOwnerCount() const noexcept { return patch_owner_count_; }

  uint64_t ChainCount() const noexcept { return chain_count_; }
  uint64_t FlushCount() const noexcept { return flush_count_; }
  uint64_t VaddrFlushCount() const noexcept { return vaddr_flush_count_; }
  uint64_t PageInvalidationCount() const noexcept { return page_invalidation_count_; }

  static constexpr size_t JumpCacheIndex(uint64_t vaddr) noexcept {
    return static_cast<size_t>((vaddr >> 1) & kJumpCacheIndexMask);
  }

  static constexpr size_t PrivBankIndex(PrivMode priv) noexcept {
    if (priv == PrivMode::USER) {
      return 0U;
    }
    if (priv == PrivMode::SUPERVISOR) {
      return 1U;
    }
    return 2U;
  }

 private:
  static constexpr uint32_t kInvalidListIdx = ~uint32_t{0};

  // Internal wrapper storing `TbCache`-private list indices alongside each
  // `CompiledTb` for O(1) swap-and-pop removal from `page_tbs_` and `straddle_tbs_`.
  struct TbRecord {
    CompiledTb tb{};
    uint32_t page0_idx = kInvalidListIdx;
    uint32_t page1_idx = kInvalidListIdx;
    uint32_t straddle_idx = kInvalidListIdx;
  };

  struct VaddrSlot {
    uint64_t vaddr = 0;
    uint64_t gen = 0;
    CompiledTb* tb = nullptr;
  };

  struct PrivVaddrBank {
    std::vector<VaddrSlot> vaddr_slots;
    uint64_t vaddr_gen = 1;
    size_t vaddr_count = 0;
    alignas(16) std::array<JumpCacheEntry, kJumpCacheSize> jump_cache{};
    bool jump_cache_dirty = true;
  };

  struct PhysSlot {
    TbKey key{};
    CompiledTb* tb = nullptr;
    uint8_t state = 0;  // `0 = empty`, `1 = occupied`, `2 = tombstone`
  };

  struct PatchOwnerSlot {
    void* patch_addr = nullptr;
    CompiledTb* tb = nullptr;
    uint8_t slot = 0;
    uint8_t state = 0;  // `0 = empty`, `1 = occupied`, `2 = tombstone`
  };

  struct PatchedEdge {
    uint32_t orig_insn = 0;
    void* target_entry = nullptr;
    size_t incoming_idx = 0;  // O(1) index inside `incoming_patches_[target_entry]`.
    bool cross_page = false;
  };

  void ClearJumpCache(PrivVaddrBank& bank) noexcept;
  void ClearAllJumpCaches() noexcept;
  void InvalidateVaddrSlots(PrivVaddrBank& bank) noexcept;
  void InvalidateAllVaddrSlots() noexcept;
  void RehashVaddrSlots(PrivVaddrBank& bank, size_t new_capacity);

  void PhysInsertOrReplace(const TbKey& key, CompiledTb* tb);
  bool PhysEraseIfMatches(const TbKey& key, const CompiledTb* expected_tb) noexcept;
  void RehashPhysTable(size_t new_capacity);

  void RegisterPatchOwner(void* patch_addr, CompiledTb* tb, uint8_t slot);
  void ErasePatchOwner(void* patch_addr, const CompiledTb* expected_tb) noexcept;
  void EraseTbPatchOwners(const CompiledTb& tb) noexcept;
  void RehashPatchOwners(size_t new_capacity);

  void DetachIncomingPatch(void* target_entry, void* patch_addr, size_t incoming_idx);
  void DetachTbFromPage(uint64_t page_base, TbRecord& rec);
  void DetachStraddle(TbRecord& rec) noexcept;

  CodeCache& code_cache_;
  JitBackend& backend_;
  ExecStats* stats_ = nullptr;

  // Arena owning `TbRecord` descriptors so `CompiledTb*` pointers stay stable across inserts.
  std::deque<TbRecord> tbs_;
  size_t live_tb_count_ = 0;

  // Flat open-addressed physical TB lookup table (`TbKey -> CompiledTb*`).
  std::vector<PhysSlot> phys_table_;
  size_t phys_count_ = 0;
  size_t phys_tombstones_ = 0;

  // Flat 3-state open-addressed direct-exit patch slot owner table (`patch_addr -> {tb, slot}`).
  std::vector<PatchOwnerSlot> patch_owner_table_;
  size_t patch_owner_count_ = 0;
  size_t patch_owner_tombstones_ = 0;

  std::unordered_map<uint64_t, std::vector<TbRecord*>> page_tbs_;
  // Tracks individual `0x...FFE` straddling `TbRecord*` instances rather than
  // `TbKey`s so multi-VA aliases to the same physical `0x...FFE` page are each
  // invalidated independently without erasing a sibling alias.
  std::vector<TbRecord*> straddle_tbs_;

  // Per-privilege vaddr lookup tables and inline `JumpCache`s (`U`, `S`, `M`).
  std::array<PrivVaddrBank, kNumPrivBanks> priv_banks_{};
  size_t active_priv_idx_ = 2U;  // Defaults to `PrivMode::MACHINE`.

  // Tracks patched direct-exit slots (forward) and incoming edges per target
  // entry (reverse) so both `FlushVaddrCache` and `InvalidatePhysPage` can
  // restore original exit stubs without flushing the entire `CodeCache`.
  std::unordered_map<void*, PatchedEdge> active_patches_;
  std::unordered_map<void*, std::vector<void*>> incoming_patches_;
  std::vector<void*> cross_page_addrs_;

  uint64_t chain_count_ = 0;
  uint64_t flush_count_ = 0;
  uint64_t vaddr_flush_count_ = 0;
  uint64_t page_invalidation_count_ = 0;
};

}  // namespace prism
