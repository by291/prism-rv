// =============================================================================
// jit/shared_tb_store.cpp — Thread-Safe Shared CodeCache & Physical TB Pool
// =============================================================================

#include "jit/shared_tb_store.hpp"

#include <cassert>
#include <utility>
#include <vector>

#include "mmu/address_space.hpp"

namespace prism {

SharedTbStore::SharedTbStore(CodeCache code_cache, std::unique_ptr<JitBackend> patch_backend,
                             AddressSpace& bus)
    : code_cache_(std::move(code_cache)), patch_backend_(std::move(patch_backend)), bus_(bus) {
  assert(patch_backend_ != nullptr && "SharedTbStore requires a non-null patch backend");
}

size_t SharedTbStore::CodeCacheUsed() const {
  std::lock_guard<std::mutex> lock(mu_);
  return code_cache_.UsedBytes();
}

CachedTb* SharedTbStore::LookupPhys(const TbKey& key, uint64_t vaddr, bool allow_pcrel) const {
  std::lock_guard<std::mutex> lock(mu_);

  CachedTb* const hit = phys_index_.LookupPhys(key);
  if (hit == nullptr) {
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
  return phys_index_.LookupPatchOwner(patch_addr);
}

EmitResult SharedTbStore::EmitAndInsert(const TbKey& key, const PreparedTb& prepared,
                                        uint64_t expected_flush_gen, uint64_t expected_smc_seq) {
  const TbKey norm_key = NormalizeTbKey(key);

  std::lock_guard<std::mutex> lock(mu_);

  // Reject compilations whose guest bytes may predate a concurrent `FlushAll()`
  // or `InvalidatePhysPage()`. Acquire ordering pairs with the release
  // increments in `InvalidatePhysPage()` and `FlushAll()` so the caller
  // re-marks code pages and translates fresh guest instructions instead of
  // publishing stale machine code.
  if (flush_gen_.load(std::memory_order_acquire) != expected_flush_gen ||
      smc_write_seq_.load(std::memory_order_acquire) != expected_smc_seq) {
    return EmitResult{EmitStatus::RETRY_STALE, nullptr};
  }

  // Deduplicate concurrent cold compilations of the same physical TB across
  // sibling harts without consuming additional `CodeCache` bytes.
  if (CachedTb* const existing = phys_index_.LookupPhys(norm_key);
      existing != nullptr && (prepared.pcrel || existing->code.start_pc == prepared.start_pc)) {
    return EmitResult{EmitStatus::HIT_EXISTING, existing};
  }

  const CompiledTb compiled = JitBackend::Materialize(prepared, code_cache_);
  if (compiled.entry == nullptr) {
    return EmitResult{EmitStatus::CACHE_FULL, nullptr};
  }

  CachedTb* const stored = phys_index_.Insert(norm_key, compiled);
  assert(stored != nullptr && "PhysTbIndex::Insert must succeed for non-null entry");

  // Mark `AddressSpace::kSharedCodePageBit` (bit 31) under `mu_` via the
  // dedicated shared-page API so `AddressSpace::IsCodePage(P)` remains true
  // while any live TB on `P` lives in `SharedTbStore`, even if individual
  // harts clear their own per-hart bits during `DrainPendingSmc()`.
  bus_.MarkSharedCodePage(stored->phys_page0);
  if (stored->phys_page1 != kInvalidPhysPage) {
    bus_.MarkSharedCodePage(stored->phys_page1);
  }

  live_tb_count_.store(phys_index_.LiveTbCount(), std::memory_order_relaxed);
  compiled_count_.fetch_add(1U, std::memory_order_relaxed);

  return EmitResult{EmitStatus::INSERTED, stored};
}

Status SharedTbStore::ChainSamePage(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb,
                                    uint64_t expected_flush_gen) {
  if (slot >= 2U) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "SharedTbStore::ChainSamePage: exit slot must be 0 or 1");
  }

  std::lock_guard<std::mutex> lock(mu_);

  // Silently ignore stale chaining requests after a global safepoint flush.
  if (flush_gen_.load(std::memory_order_acquire) != expected_flush_gen) {
    return Status::Ok();
  }

  // Strictly forbid cross-page edges (`allow_cross_page = false`) so per-hart
  // `sfence.vma` / `satp` vaddr flushes never require global code unpatching.
  bool newly_chained = false;
  const Status status = phys_index_.Chain(from_tb, slot, to_tb, /*allow_cross_page=*/false,
                                          *patch_backend_, code_cache_, &newly_chained);
  if (!status.IsOk()) {
    return status;
  }

  if (newly_chained) {
    chain_count_.fetch_add(1U, std::memory_order_relaxed);
  }

  return Status::Ok();
}

size_t SharedTbStore::InvalidatePhysPage(uint64_t paddr) {
  const uint64_t page = paddr & ~kPageMask;

  std::lock_guard<std::mutex> lock(mu_);

  // CRITICAL: Unconditionally advance `smc_write_seq_` with release ordering
  // under `mu_` even when zero TBs currently reside on `page`, so any sibling
  // hart performing a lock-free `TranslateBlock` + `CompileToBuffer` on `page`
  // right now will observe `RETRY_STALE` in `EmitAndInsert()` instead of
  // publishing stale pre-SMC machine code.
  smc_write_seq_.fetch_add(1U, std::memory_order_release);

  std::vector<uint64_t> emptied_pages;
  const size_t invalidated_count =
      phys_index_.InvalidatePhysPage(paddr, *patch_backend_, code_cache_, &emptied_pages);

  // Unconditionally clear `kSharedCodePageBit` on `page` (even when zero live
  // TBs resided on it) plus every sibling 4 KiB page whose reverse index became
  // empty after detaching `0x...FFE` straddling victims, restoring full SoftTLB
  // store speed on pages that no longer host shared JIT code.
  bus_.UnmarkSharedCodePage(page);
  for (const uint64_t emptied_page : emptied_pages) {
    if (emptied_page != page) {
      bus_.UnmarkSharedCodePage(emptied_page);
    }
  }

  live_tb_count_.store(phys_index_.LiveTbCount(), std::memory_order_relaxed);

  if (invalidated_count > 0U) {
    page_inv_gen_.fetch_add(1U, std::memory_order_release);
    page_invalidation_count_.fetch_add(1U, std::memory_order_relaxed);
  }

  // Note: `phys_index_` TB descriptors (`std::deque<CachedTb>`) and
  // `code_cache_` machine code bytes stay alive until a global safepoint
  // `FlushAll()` so sibling harts mid-execution finish safely without UAF.
  return invalidated_count;
}

void SharedTbStore::FlushAll() {
  std::lock_guard<std::mutex> lock(mu_);

  // Tear down physical TB descriptors and patch graphs before resetting
  // `CodeCache` so no metadata outlives its backing machine code. Safe because
  // `FlushAll()` runs exclusively at a global safepoint (all sibling harts
  // parked outside JIT code) or while single-threaded.
  phys_index_.Clear();
  code_cache_.Reset();
  bus_.ClearAllSharedCodePages();

  live_tb_count_.store(0U, std::memory_order_relaxed);

  // Publish the new generation and SMC sequence with release ordering so
  // lock-free readers observing `FlushGen()` / `SmcWriteSeq()` via acquire
  // see the cleared store state and invalidate their local vaddr caches.
  flush_gen_.fetch_add(1U, std::memory_order_release);
  smc_write_seq_.fetch_add(1U, std::memory_order_release);
  flush_count_.fetch_add(1U, std::memory_order_relaxed);
}

}  // namespace prism
