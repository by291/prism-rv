#pragma once

// =============================================================================
// jit/shared_tb_store.hpp — Thread-Safe Shared CodeCache & Physical TB Pool
// =============================================================================
//
// Shared Translation Block store owned by `Machine` when `--smp > 1` so all
// guest harts reuse compiled host machine code instead of compiling identical
// kernel and user-space TBs once per core:
//
//   - Lock-Free Parallel Compilation:
//     Each hart runs `Translator::TranslateBlock` and `JitBackend::CompileToBuffer`
//     outside `SharedTbStore::mu_` into its thread-private scratch buffer.
//     `EmitAndInsert()` takes `mu_` only for sub-microsecond deduplication,
//     `CodeCache` emission, and `PhysTbIndex` registration.
//   - Lock-Free Compile vs. SMC Race Prevention:
//     Callers snapshot `(FlushGen(), SmcWriteSeq())` BEFORE translating guest
//     bytes. `InvalidatePhysPage()` unconditionally increments `smc_write_seq_`
//     with release ordering under `mu_` (even when 0 TBs currently reside on
//     that page), causing any concurrent compile to receive
//     `EmitStatus::RETRY_STALE` instead of publishing stale pre-SMC guest code.
//   - Dedicated Shared Code-Page Residency Bit:
//     `EmitAndInsert()` marks `AddressSpace::kSharedCodePageBit` (bit 31) under
//     `mu_` via `AddressSpace::MarkSharedCodePage()`, and only
//     `InvalidatePhysPage()` / `FlushAll()` clear it under `mu_` via
//     `UnmarkSharedCodePage()` / `ClearAllSharedCodePages()`. This guarantees
//     `AddressSpace::IsCodePage(P)` remains true whenever any live TB resides
//     on `P` in `SharedTbStore`, even if individual harts clear their own
//     per-hart bits during `DrainPendingSmc()`.
//   - `0x...FFE` Page-Straddle COW Isolation:
//     `phys_index_` keys on unified `TbKey` (including normalized `phys_page1`)
//     so two processes sharing page `P` at `0x...FFE` with different second
//     physical pages (`Q1` vs `Q2`) never collide, allowing per-hart
//     `FlushVaddr()` to stay 100% lock-free.
//   - Atomic Same-Page Direct Chaining Only:
//     `ChainSamePage()` permits only `TbChainKind::SAME_PAGE` edges and patches
//     them via `JitBackend::PatchDirectJump` (4-byte atomic store on both ARM64
//     and `x86_64`). Cross-page chaining is rejected so virtual-address flushes
//     never require global unpatching.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

#include "core/status.hpp"
#include "core/types.hpp"
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
#include "jit/phys_tb_index.hpp"
#include "jit/tb_types.hpp"

namespace prism {

class AddressSpace;

// Outcome of `SharedTbStore::EmitAndInsert()`.
enum class EmitStatus : uint8_t {
  INSERTED = 0,      // Materialized and published a new `CachedTb` into the shared cache.
  HIT_EXISTING = 1,  // Another hart published an equivalent TB first; returned existing TB.
  RETRY_STALE = 2,   // `FlushAll()` or `InvalidatePhysPage()` raced with compile; re-translate.
  CACHE_FULL = 3,    // Shared `CodeCache` lacks space; caller must run a safepoint `FlushAll()`.
};

struct EmitResult {
  EmitStatus status = EmitStatus::CACHE_FULL;
  CachedTb* tb = nullptr;
};

// Thread-safe shared `CodeCache` and physical Translation Block store for SMP.
// Composes a non-locking `PhysTbIndex` guarded by `mu_` with cache-line-isolated
// lock-free generation and diagnostic atomics.
class SharedTbStore {
 public:
  // Default shared `CodeCache` size (`64 MiB`), matching QEMU's `ram_size / 4`
  // heuristic for 256 MiB guests while staying inside ARM64 `±128 MiB` `B` range.
  static constexpr size_t kDefaultCapacityBytes = 64ULL * 1024ULL * 1024ULL;

  // Constructs a shared store owning `code_cache` and a stateless `patch_backend`
  // used strictly for atomic direct-jump patching/unpatching under `mu_`.
  SharedTbStore(CodeCache code_cache, std::unique_ptr<JitBackend> patch_backend, AddressSpace& bus);

  SharedTbStore(const SharedTbStore&) = delete;
  SharedTbStore& operator=(const SharedTbStore&) = delete;

  // Lock-free atomic sequence/generation accessors (acquire pairs with release
  // increments in `InvalidatePhysPage()` and `FlushAll()`).
  uint64_t FlushGen() const noexcept { return flush_gen_.load(std::memory_order_acquire); }
  uint64_t SmcWriteSeq() const noexcept { return smc_write_seq_.load(std::memory_order_acquire); }
  uint64_t PageInvalidationGen() const noexcept {
    return page_inv_gen_.load(std::memory_order_acquire);
  }

  // Lock-free counters for `--stats` and unit testing.
  size_t LiveTbCount() const noexcept { return live_tb_count_.load(std::memory_order_relaxed); }
  uint64_t CompiledCount() const noexcept {
    return compiled_count_.load(std::memory_order_relaxed);
  }
  uint64_t ChainCount() const noexcept { return chain_count_.load(std::memory_order_relaxed); }
  uint64_t FlushCount() const noexcept { return flush_count_.load(std::memory_order_relaxed); }
  uint64_t PageInvalidationCount() const noexcept {
    return page_invalidation_count_.load(std::memory_order_relaxed);
  }
  size_t CodeCacheCapacity() const noexcept { return code_cache_.CapacityBytes(); }
  size_t CodeCacheUsed() const;

  // Thread-safe physical TB lookup. Returns a live matching `CachedTb*` if
  // present and compatible with `(vaddr, allow_pcrel)`, or `nullptr`.
  CachedTb* LookupPhys(const TbKey& key, uint64_t vaddr, bool allow_pcrel) const;

  // Thread-safe lookup of the live `(CachedTb*, exit_slot)` owning `patch_addr`.
  // Returns `{nullptr, 0}` if absent or already invalidated.
  std::pair<CachedTb*, uint8_t> LookupPatchOwner(void* patch_addr) const;

  // Publishes `prepared` into the shared `CodeCache` under `mu_`:
  //   - Returns `RETRY_STALE` if `FlushGen()` or `SmcWriteSeq()` changed since
  //     translation began.
  //   - Returns `HIT_EXISTING` if a peer hart already published an equivalent TB.
  //   - Returns `CACHE_FULL` if `CodeCache` lacks capacity (caller triggers a
  //     global safepoint `FlushAll()`).
  //   - Otherwise materializes `prepared`, marks `AddressSpace::kSharedCodePageBit`
  //     on its physical page(s), indexes it in `phys_index_`, and returns `INSERTED`.
  EmitResult EmitAndInsert(const TbKey& key, const PreparedTb& prepared,
                           uint64_t expected_flush_gen, uint64_t expected_smc_seq);

  // Atomically patches `from_tb`'s direct exit `slot` to jump to `to_tb` iff
  // `FlushGen() == expected_flush_gen`, neither TB has been invalidated, and
  // `ClassifyTbChain(from_tb, to_tb) == TbChainKind::SAME_PAGE`. Disallowed or
  // stale requests return `Status::Ok()` as a harmless no-op.
  Status ChainSamePage(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb,
                       uint64_t expected_flush_gen);

  // Invalidates all shared TBs spanning the 4 KiB physical page containing
  // `paddr`. Unconditionally increments `SmcWriteSeq()` under `mu_` (even if
  // zero TBs currently reside on that page), atomically unchains incoming and
  // outgoing direct edges, marks victims invalidated, clears
  // `AddressSpace::kSharedCodePageBit` on `paddr`'s page and any emptied
  // sibling pages, and leaves code bytes intact so remote harts mid-execution
  // finish safely.
  size_t InvalidatePhysPage(uint64_t paddr);

  // Clears `phys_index_`, resets the shared `CodeCache`, clears
  // `AddressSpace::kSharedCodePageBit` across all pages, and increments both
  // `FlushGen()` and `SmcWriteSeq()`.
  //
  // PRECONDITION: Must ONLY be called at a global safepoint (all sibling harts
  // parked outside JIT code) or while single-threaded (e.g., warm reboot).
  void FlushAll();

 private:
  mutable std::mutex mu_;

  // Protected by `mu_` (only `code_cache_.CapacityBytes()` is immutable and
  // safe to read lock-free).
  CodeCache code_cache_;
  std::unique_ptr<JitBackend> patch_backend_;
  AddressSpace& bus_;
  PhysTbIndex phys_index_;

  // Relaxed mirror of `phys_index_.LiveTbCount()` updated under `mu_` so
  // `--stats` and tests can read live residency without contending on `mu_`.
  std::atomic<size_t> live_tb_count_{0};

  // Read-mostly generation counters isolated onto their own cache line so
  // concurrent `compiled_count_` / `chain_count_` updates never false-share
  // with hot per-slice `FlushGen()` / `PageInvalidationGen()` reads.
  alignas(64) std::atomic<uint64_t> flush_gen_{0};
  std::atomic<uint64_t> smc_write_seq_{0};
  std::atomic<uint64_t> page_inv_gen_{0};

  // Write-frequent diagnostic counters separated from read-mostly sequences.
  alignas(64) std::atomic<uint64_t> compiled_count_{0};
  std::atomic<uint64_t> chain_count_{0};
  std::atomic<uint64_t> flush_count_{0};
  std::atomic<uint64_t> page_invalidation_count_{0};
};

}  // namespace prism
