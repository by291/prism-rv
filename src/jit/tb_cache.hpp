#pragma once

// =============================================================================
// jit/tb_cache.hpp — 3-Bank Translation Block Cache, Chaining, & JumpCache
// =============================================================================
//
// Coordinates cache-resident Translation Blocks (`CachedTb`), variable-length
// direct branch patching (`Chain` / `JitBackend::UnpatchDirectJump`),
// per-privilege inline indirect jump caching (`JumpCache`), and address-space
// / SMC invalidation (`FlushVaddrCache`, `InvalidatePhysPage`, `FlushAll`):
//
//   - Clean `CompiledTb` / `CachedTb` Separation:
//     `JitBackend::Compile` returns a pure `CompiledTb` (entry, code_size,
//     start_pc, guest_insns, patch slots, pcrel). `TbCache` wraps each inserted
//     TB in a `CachedTb` owning physical page residency (`phys_page0/1`),
//     `invalidated`, and private O(1) swap-and-pop indices.
//   - 3 Privilege Vaddr / `JumpCache` Banks (`USER`, `SUPERVISOR`, `MACHINE`):
//     Each privilege mode owns an independent open-addressed `vaddr_slots`
//     table and 2048-entry `JumpCache`. Switching privilege on `ecall`, `sret`,
//     `mret`, or traps updates `SetActivePriv(priv)` + `cpu.jump_cache_ptr` in
//     O(1) with ZERO vaddr/JumpCache flushes and ZERO cross-page unchaining.
//   - Flat Open-Addressed `phys_table_` & `patch_owner_table_`:
//     Both tables use 3-state open addressing (empty/occupied/tombstone) so
//     invalidated TBs reclaim their patch-owner slots cleanly under SMC-heavy
//     workloads without monotonic table growth.
//   - Architecture-Neutral Chaining:
//     All patch capture/overwrite/restore flows through `JitBackend` and
//     `PatchBackup` + `CodeCache::BeginBatchPatch()`, with zero host ISA or
//     4-byte alignment assumptions.
// =============================================================================

#include <array>
#include <atomic>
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
// matching `(vaddr >> 1) & 0x7FF` inline JIT probing).
inline constexpr size_t kJumpCacheSize = 2048;
inline constexpr size_t kJumpCacheIndexMask = kJumpCacheSize - 1U;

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

// Cache-resident Translation Block descriptor owned by `TbCache` or
// `SharedTbStore` inside pointer-stable `std::deque<CachedTb>` storage.
// Separates pure backend output (`code`) from physical-page residency, atomic
// invalidation state, and private O(1) reverse-index bookkeeping.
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
  friend class TbCache;
  friend class SharedTbStore;

  static constexpr uint32_t kInvalidListIdx = ~uint32_t{0};

  TbKey key_{};
  uint32_t page0_idx_ = kInvalidListIdx;
  uint32_t page1_idx_ = kInvalidListIdx;
  uint32_t straddle_idx_ = kInvalidListIdx;
};

// Manages cached Translation Blocks, direct branch chaining, and 3-bank `JumpCache`.
class TbCache {
 public:
  static constexpr size_t kNumPrivBanks = 3;

  // Classification of a direct-chaining edge between two `CachedTb`s, shared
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
  static ChainKind ClassifyChain(const CachedTb& from_tb, const CachedTb& to_tb) noexcept;

  // Selects the active privilege bank (`USER`, `SUPERVISOR`, `MACHINE`) used by
  // `LookupVaddr`, `BindVaddr`, and `JumpCacheData()` without flushing any bank.
  void SetActivePriv(PrivMode priv) noexcept { active_priv_idx_ = PrivBankIndex(priv); }
  PrivMode ActivePriv() const noexcept;

  // Fast virtual-address lookup in the active privilege bank.
  CachedTb* LookupVaddr(uint64_t vaddr) const;

  // Physical-address lookup preserved across `satp` switches / `sfence.vma`.
  CachedTb* LookupPhys(const TbKey& key) const;

  // Looks up the owning `(CachedTb*, exit_slot)` for a direct-branch patch
  // address emitted by `JitBackend` (returns `{nullptr, 0}` if absent).
  std::pair<CachedTb*, uint8_t> LookupPatchOwner(void* patch_addr) const noexcept;

  // Stores `tb` under `key`, registers its patch slots, and binds `vaddr` in
  // the active privilege bank's `vaddr_slots` and `jump_cache`.
  // When `tb` is a `0x...FFE` page-straddling 32-bit instruction, pass `phys_page1`
  // (the second physical page) so `InvalidatePhysPage` on either page evicts it.
  // Returns `nullptr` if `tb.entry == nullptr`.
  CachedTb* Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb,
                   uint64_t phys_page1 = kInvalidPhysPage);

  // Binds `vaddr` -> `tb` in the active privilege bank's `vaddr_slots` and `jump_cache`.
  void BindVaddr(uint64_t vaddr, CachedTb& tb);

  // Refreshes the active privilege bank's inline `JumpCache` slot for `vaddr`
  // (e.g., after a `JumpCache` hash-collision eviction on a `vaddr_slots` hit).
  void UpdateJumpCache(uint64_t vaddr, const CachedTb& tb) noexcept;

  // Patches `from_tb.code.exit_patch_addrs[slot]` to jump directly to `to_tb.code.entry`.
  // Captures the original unpatched bytes via `PatchBackup` so `FlushVaddrCache()`
  // and `InvalidatePhysPage()` can restore them through `JitBackend::UnpatchDirectJump`.
  Status Chain(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb);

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

  // Exact count of live (non-invalidated) `CachedTb` instances in the cache,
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

  struct PhysSlot {
    TbKey key{};
    CachedTb* tb = nullptr;
    uint8_t state = 0;  // `0 = empty`, `1 = occupied`, `2 = tombstone`
  };

  struct PatchOwnerSlot {
    void* patch_addr = nullptr;
    CachedTb* tb = nullptr;
    uint8_t slot = 0;
    uint8_t state = 0;  // `0 = empty`, `1 = occupied`, `2 = tombstone`
  };

  struct PatchedEdge {
    PatchBackup backup{};
    void* target_entry = nullptr;
    size_t incoming_idx = 0;  // O(1) index inside `incoming_patches_[target_entry]`.
    bool cross_page = false;
  };

  void ClearJumpCache(PrivVaddrBank& bank) noexcept;
  void ClearAllJumpCaches() noexcept;
  void InvalidateVaddrSlots(PrivVaddrBank& bank) noexcept;
  void InvalidateAllVaddrSlots() noexcept;
  void RehashVaddrSlots(PrivVaddrBank& bank, size_t new_capacity);

  void PhysInsertOrReplace(const TbKey& key, CachedTb* tb);
  bool PhysEraseIfMatches(const TbKey& key, const CachedTb* expected_tb) noexcept;
  void RehashPhysTable(size_t new_capacity);

  void RegisterPatchOwner(void* patch_addr, CachedTb* tb, uint8_t slot);
  void ErasePatchOwner(void* patch_addr, const CachedTb* expected_tb) noexcept;
  void EraseTbPatchOwners(const CachedTb& tb) noexcept;
  void RehashPatchOwners(size_t new_capacity);

  void DetachIncomingPatch(void* target_entry, void* patch_addr, size_t incoming_idx);
  void DetachTbFromPage(uint64_t page_base, CachedTb& rec);
  void DetachStraddle(CachedTb& rec) noexcept;

  CodeCache& code_cache_;
  JitBackend& backend_;
  ExecStats* stats_ = nullptr;

  // Stable storage owning every cached TB (`std::deque` never invalidates pointers).
  std::deque<CachedTb> tbs_;
  size_t live_tb_count_ = 0;

  // Flat open-addressed physical TB lookup table (`TbKey` -> `CachedTb*`).
  std::vector<PhysSlot> phys_table_;
  size_t phys_count_ = 0;
  size_t phys_tombstones_ = 0;

  // Flat 3-state open-addressed patch owner map (`patch_addr` -> `(CachedTb*, slot)`).
  std::vector<PatchOwnerSlot> patch_owner_table_;
  size_t patch_owner_count_ = 0;
  size_t patch_owner_tombstones_ = 0;

  // 3 independent privilege banks (`0=U`, `1=S`, `2=M`).
  std::array<PrivVaddrBank, kNumPrivBanks> priv_banks_{};
  size_t active_priv_idx_ = 2U;  // Starts in Machine mode.

  // Physical-page reverse index (`phys_page_base` -> live TBs spanning that page)
  // and list of live `0x...FFE` straddling TBs for O(1) swap-and-pop removal.
  std::unordered_map<uint64_t, std::vector<CachedTb*>> page_tbs_;
  std::vector<CachedTb*> straddle_tbs_;

  // Direct-branch patch tracking for O(1) cross-page unchaining and SMC invalidation.
  std::unordered_map<void*, PatchedEdge> active_patches_;
  std::unordered_map<void*, std::vector<void*>> incoming_patches_;
  std::vector<void*> cross_page_addrs_;

  uint64_t chain_count_ = 0;
  uint64_t flush_count_ = 0;
  uint64_t vaddr_flush_count_ = 0;
  uint64_t page_invalidation_count_ = 0;
};

}  // namespace prism
