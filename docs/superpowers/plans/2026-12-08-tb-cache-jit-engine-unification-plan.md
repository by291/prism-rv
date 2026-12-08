# Unified TB Cache (`unordered-dense`) & Single JIT Execution Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate three-way TB cache duplication (`TbCache`, `SharedTbStore`, `LocalVaddrCache`) by extracting a unified `TbKey` + `ankerl::unordered_dense::map`-backed `PhysTbIndex`, and merge `JitExecutionEngine` + `SharedJitExecutionEngine` into one zero-overhead compile-time policy-parameterized `JitExecutionEngine<StorePolicy>` while fixing `IrInterpExecutionEngine::RunSlice` to honor `slice_budget`.

**Architecture:**
- **`src/jit/tb_types.hpp`:** Pure-data acyclic header owning `JumpCacheEntry`, `kJumpCacheSize`, `kNumPrivBanks`, `JumpCacheIndex`, `PrivBankIndex`, unified `TbKey` (including `uint64_t phys_page1 = kInvalidPhysPage`), `NormalizeTbKey`, `TbKeyHash` (`is_avalanching = void`), `TbChainKind`, `CachedTb`, and `ClassifyTbChain`.
- **`src/jit/local_vaddr_cache.hpp`:** Includes `jit/tb_types.hpp` (no cycle), preserves O(1) generation-stamped `vaddr_slots` + dirty-tracked 2048-entry `JumpCache`, and exposes non-counting `ClearEntries()`.
- **`src/jit/phys_tb_index.{hpp,cpp}`:** Owns pointer-stable `std::deque<CachedTb>` + five `ankerl::unordered_dense::map` tables (`phys_table_`, `patch_owner_table_`, `page_tbs_`, `active_patches_`, `incoming_patches_`) + `cross_page_addrs_`, replacing 4 hand-rolled open-addressed tables and 6 node-based `std::unordered_map`s across `TbCache` and `SharedTbStore`.
- **`src/jit/tb_cache.{hpp,cpp}` & `src/jit/shared_tb_store.{hpp,cpp}`:** Thin façades composing `LocalVaddrCache` + `PhysTbIndex` (single-hart) and `mu_`-guarded `PhysTbIndex` + cache-line-isolated SMP atomics (multi-hart), retiring `SharedTbKey`, `straddle_tbs_`, and `CachedTb::straddle_idx_`.
- **`src/machine/execution_engine.cpp`:** Shared `ResolveTbFrontend(...)` + single `template <typename StorePolicy> class JitExecutionEngine` instantiated with `PrivateTbPolicy` and `SharedTbPolicy` (zero virtual dispatch / zero runtime `if (shared_)` overhead in the 256-hop hot loop), plus `slice_budget` clamping in `IrInterpExecutionEngine::RunSlice`.

**Tech Stack:** C++20, CMake + Ninja + `vcpkg` manifest mode (`unordered-dense 5.3.3` via `unordered_dense::unordered_dense`), GoogleTest, `clang-format`, macOS ARM64 & Linux ARM64/x86_64, ASan/UBSan & TSan.

**Spec:** `docs/superpowers/specs/2026-12-08-tb-cache-jit-engine-unification-design.md`

---

## Global Constraints

1. **Zero intermediate broken commits:** Every single task commit (Tasks 1–4) MUST compile with `-Wall -Wextra -Wpedantic -Werror` (`-DPRISM_WARNINGS_AS_ERRORS=ON`) and pass the full CTest suite.
2. **Code style & readability:**
   - Strictly match `.clang-format` (`clang-format --dry-run --Werror` on every modified/created file).
   - Use **logical blank lines** separating distinct logical blocks (declarations, locking phases, setup, error paths, cleanup).
   - Write **detailed comments** explaining pointer stability, SMP memory ordering, O(1) invalidation invariants, and lock discipline.
3. **Never regress core performance/SMP invariants:**
   - NEVER replace `LocalVaddrCache::vaddr_slots` with `unordered_dense::map` (must remain O(1) generation-stamped).
   - NEVER move `CachedTb` out of `std::deque<CachedTb>` (raw `CachedTb*` stability required).
   - `SharedTbStore` MUST call `bus_.MarkSharedCodePage(...)`, `bus_.UnmarkSharedCodePage(...)`, and `bus_.ClearAllSharedCodePages()` (NEVER `MarkCodePage(..., kSharedCodePageBit)` which rejects `hart_id >= 31`!).
   - Keep `src/jit/arm64/*`, `src/jit/x86_64/*`, and `src/jit/reg_alloc.*` untouched (those belong to the next cycle).
4. **Build & test execution note:** `VCPKG_ROOT` (`/Users/by291/vcpkg`) and loopback tests require running `cmake` and `ctest --timeout 120` with `BypassSandbox: true`. Always pass `--timeout 120` to `ctest`.
5. **Commit hygiene:** One clean, logically grouped Conventional Commit per task (4 implementation commits total). Never use `phase*` or `track*` labels in commit messages or code comments.

## Review Focus

- **Task 1 (`tb_types.hpp` & `PhysTbIndex`):** Acyclic header graph; `TbKey` normalization & `TbKeyHash` (`using is_avalanching = void;`, no padding bytes hashed); `PhysTbIndex::Insert` same-`entry` idempotency guard & separate `page_tbs_` lookups; `InvalidatePhysPage` moves `victims`/`incoming` vectors out and erases map entries before mutating sibling entries; `emptied_pages_out` reports both primary and emptied sibling pages; `LocalVaddrCache::ClearEntries()` does not bump `vaddr_flush_count_`.
- **Task 2 (`TbCache` composition):** Zero hand-rolled `phys_table_`/`patch_owner_table_`/`priv_banks_`/`straddle_tbs_` left in `tb_cache.{hpp,cpp}`; `CachedTb::straddle_idx_` removed; `ExecStats` updates use exact existing fields (`page_invalidations`, `code_cache_flushes`, `direct_chain_hits` only on `newly_chained`, NO `tbs_compiled` double-count); `InvalidatePhysPage` and `FlushAll` call `vaddr_cache_.ClearEntries()` (not `FlushAll()`); `JitHarness::ResolveTb` and `test_chaining.cpp` cover both distinct `phys_page1` COW straddles and same-`TbKey` non-`pcrel` VA aliases.
- **Task 3 (`SharedTbStore` composition):** `SharedTbKey` retired completely; `SharedTbStore` uses `bus_.MarkSharedCodePage`/`UnmarkSharedCodePage` (unconditionally on `paddr & ~kPageMask` even when `count == 0`, plus emptied sibling pages)/`ClearAllSharedCodePages`; `alignas(64)` cache-line isolation preserved; unconditional `smc_write_seq_` increment on `InvalidatePhysPage`; `ChainSamePage` rejects cross-page edges and increments `chain_count_` only when `newly_chained`; `test_shared_tb_store.cpp` uses unified `TbKey` and `prism::JumpCacheIndex`.
- **Task 4 (Unified `JitExecutionEngine<StorePolicy>` & `IrInterp` budget):** `ResolveTbFrontend` preserves exact `allow_pcrel` gating (`!has_bps && priv == USER && satp.MODE != 0`), SMP `mark_code_page` before reading `0x...FFE` `lo16` (and before `LookupPhys` / `(FlushGen, SmcWriteSeq)` snapshot in `SharedTbPolicy`), and `TbSpecFlags::Capture(hart.csrs, hart.cpu, pc, allow_pcrel)`; `SharedTbPolicy` runs `SyncBeforeHop()` per hop and retries `ResolveTbFrontend` inside `ResolveMiss` on `RETRY_STALE`/`CACHE_FULL`; `PrivateTbPolicy` re-runs `ResolveTbFrontend` after `CodeCache`-full flush; `IrInterpExecutionEngine::RunSlice` clamps `max_insns` and `max_expected_insns` to `slice_budget` while keeping `HasExecTriggerOnPage` `1U` override.

---

## Task 1: Extract Unified `TbKey` (`tb_types.hpp`) & `unordered_dense`-Backed `PhysTbIndex`

**Files:**
- Create: `src/jit/tb_types.hpp`
- Create: `src/jit/phys_tb_index.hpp`
- Create: `src/jit/phys_tb_index.cpp`
- Modify: `src/jit/local_vaddr_cache.hpp` (include `jit/tb_types.hpp`, add `ClearEntries() noexcept`)
- Modify: `src/jit/tb_cache.hpp` (include `jit/tb_types.hpp`, remove duplicated `JumpCacheEntry`/`TbKey`/`TbKeyHash`/`CachedTb` definitions while keeping forwarding `using ChainKind = TbChainKind;`, `kNumPrivBanks`, `JumpCacheIndex`, `PrivBankIndex`, `ClassifyChain`)
- Modify: `src/jit/tb_cache.cpp` (delegate `TbCache::ClassifyChain` to `ClassifyTbChain` if moved)
- Modify: `CMakeLists.txt` (`prism_jit`: add `src/jit/phys_tb_index.cpp`, link `unordered_dense::unordered_dense` under `PUBLIC`)
- Modify: `tests/unit/test_chaining.cpp` (add dedicated `PhysTbIndex` unit tests covering insert idempotency, COW `phys_page1` isolation, non-`pcrel` VA-alias coexistence, same-page & cross-page chaining/unchaining, `emptied_pages_out`, and heavy insert/rehash/SMC churn)

**Steps:**

- [ ] **Step 1: Create `src/jit/tb_types.hpp` with unified `TbKey` and pure TB value types**
  - Move `kInvalidJumpVaddr`, `kJumpCacheSize`, `kJumpCacheIndexMask`, `kNumPrivBanks = 3`, `JumpCacheIndex(uint64_t)`, `PrivBankIndex(PrivMode)`, and `JumpCacheEntry` (with all 6 `static_assert`s) into `src/jit/tb_types.hpp`.
  - Define unified `TbKey`:
    ```cpp
    struct TbKey {
      uint64_t phys_pc = 0;
      PrivMode priv = PrivMode::MACHINE;
      uint32_t flags = 0;
      uint64_t phys_page1 = kInvalidPhysPage;

      bool operator==(const TbKey&) const noexcept = default;
    };
    ```
  - Define `NormalizeTbKey(const TbKey& key) noexcept`:
    - `const uint64_t page0 = key.phys_pc & ~kPageMask;`
    - If `key.phys_page1 == kInvalidPhysPage`, keep `kInvalidPhysPage`; else compute `page1 = key.phys_page1 & ~kPageMask` and collapse to `kInvalidPhysPage` when `page1 == page0`.
  - Define `TbKeyHash`:
    - Include `using is_avalanching = void;` so `ankerl::unordered_dense::map` skips redundant inner mixing.
    - Mix `phys_pc`, `priv`, `flags` (never hashing struct padding bytes) and mix `phys_page1` when `!= kInvalidPhysPage`.
  - Define `enum class TbChainKind : uint8_t { DISALLOWED = 0, SAME_PAGE = 1, CROSS_PAGE = 2 };` and inline/free `ClassifyTbChain(const CachedTb& from_tb, const CachedTb& to_tb) noexcept` matching existing `TbCache::ClassifyChain` logic verbatim.
  - Define `CachedTb` with `code`, `phys_page0`, `phys_page1`, `std::atomic<bool> invalidated{false}`, `IsInvalidated()`, `MarkInvalidated()`, and private `key_`, `page0_idx_`, `page1_idx_` (temporarily retaining `straddle_idx_` and `friend class TbCache; friend class SharedTbStore;` alongside `friend class PhysTbIndex;` so Task 1 compiles and passes 100% of existing tests before Tasks 2 and 3 migrate `TbCache` and `SharedTbStore`!).

- [ ] **Step 2: Update `src/jit/local_vaddr_cache.hpp` and `src/jit/tb_cache.{hpp,cpp}`**
  - In `src/jit/local_vaddr_cache.hpp`: include `"jit/tb_types.hpp"` instead of `"jit/tb_cache.hpp"`, use `prism::kNumPrivBanks`, `prism::PrivBankIndex`, `prism::JumpCacheIndex`, and add:
    ```cpp
    // Invalidates all 3 virtual-address tables and wipes dirty `JumpCache`s
    // WITHOUT incrementing `vaddr_flush_count_` (used by `TbCache` on
    // page-granular SMC invalidation and full code-cache flushes).
    void ClearEntries() noexcept {
      for (PrivVaddrBank& bank : priv_banks_) {
        InvalidateVaddrSlots(bank);
        ClearJumpCache(bank);
      }
    }
    ```
    and have `FlushAll()` call `ClearEntries(); ++vaddr_flush_count_;`.
  - In `src/jit/tb_cache.hpp`: include `"jit/tb_types.hpp"`, remove the moved definitions, and keep forwarding aliases (`using ChainKind = TbChainKind;`, `static constexpr size_t kNumPrivBanks = prism::kNumPrivBanks;`, `JumpCacheIndex`, `PrivBankIndex`, `ClassifyChain` delegating to `ClassifyTbChain`).

- [ ] **Step 3: Implement `src/jit/phys_tb_index.{hpp,cpp}` backed by `ankerl::unordered_dense::map` & wire `CMakeLists.txt`**
  - In `CMakeLists.txt` (`prism_jit`): add `src/jit/phys_tb_index.cpp` and link `unordered_dense::unordered_dense` under `PUBLIC`.
  - In `src/jit/phys_tb_index.{hpp,cpp}`:
    - Include `<ankerl/unordered_dense.h>` and `"jit/tb_types.hpp"`.
    - Data members: `std::deque<CachedTb> tbs_;`, `size_t live_tb_count_ = 0;`, `ankerl::unordered_dense::map<TbKey, CachedTb*, TbKeyHash> phys_table_;`, `ankerl::unordered_dense::map<void*, PatchOwner> patch_owner_table_;`, `ankerl::unordered_dense::map<uint64_t, std::vector<CachedTb*>> page_tbs_;`, `ankerl::unordered_dense::map<void*, PatchedEdge> active_patches_;`, `ankerl::unordered_dense::map<void*, std::vector<void*>> incoming_patches_;`, `std::vector<void*> cross_page_addrs_;`.
    - Reserve reasonable initial capacities in constructor (`phys_table_.reserve(1024)`, `patch_owner_table_.reserve(1024)`).
    - Implement `LookupPhys`, `LookupPatchOwner`, `Insert` (with `existing->code.entry == tb.entry` idempotency guard, separate `page_tbs_[phys_page0]` and `page_tbs_[phys_page1]` registrations so no reference is held across potential rehash, overwrite `phys_table_[norm_key] = stored` for non-`pcrel` VA aliases, register `exit_patch_addrs[0..1]`), `Chain` (with `allow_cross_page` parameter and `bool* newly_chained_out`), `UnchainCrossPage` (using `CodeCache::BatchPatchScope`), `InvalidatePhysPage` (moving `victims` out & erasing `page_it` first, `CodeCache::BatchPatchScope`, detaching sibling pages and populating `emptied_pages_out`, `PhysEraseIfMatches`, erasing patch owners, moving `incoming` out & erasing `inc_it` before unpatching, unpatching outgoing slots, lazily pruning `cross_page_addrs_`), and `Clear`.
    - Ensure `DetachIncomingPatch` only updates `moved_it->second.incoming_idx` via `.find()` (never mutating `active_patches_` structure while caller holds an iterator) and handles swap-and-pop cleanly.

- [ ] **Step 4: Write unit tests for `PhysTbIndex` in `tests/unit/test_chaining.cpp`**
  - Add a dedicated `PhysTbIndexTest` suite in `tests/unit/test_chaining.cpp` covering:
    1. `InsertIdempotencyAndCowStraddleIsolation`: verifies re-inserting the exact same `(key, entry)` is idempotent (`LiveTbCount()` unchanged), verifies two `0x...FFE` straddles sharing `phys_page0` with distinct `phys_page1` coexist cleanly in `phys_table_`, and verifies `InvalidatePhysPage(p1)` evicts only the matching straddle and reports `emptied_pages_out` accurately (both `p1` and `p0` when `p0` becomes empty).
    2. `VaAliasCoexistenceAndPatchGraphChurn`: verifies two non-`pcrel` TBs sharing an identical `TbKey` coexist, evicting the newer alias preserves the older alias's `LiveTbCount()` and `PatchOwnerCount()`, and exercises 500+ insert/chain/re-target/cross-page-unchain/SMC-invalidate cycles verifying `LiveTbCount() == 0` and `PatchOwnerCount() == 0` at the end under ASan/UBSan.

- [ ] **Step 5: Build, format-check, and verify across `default`, `asan-ubsan`, and `tsan`**
  - Run `clang-format --dry-run --Werror` on all touched/created files.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run `ctest --output-on-failure --timeout 120` on `default`, `asan-ubsan`, and `tsan` (`BypassSandbox: true`).

- [ ] **Step 6: Commit**
  - Stage only Task 1 files and commit:
    ```bash
    git commit -m "refactor(jit): extract unified TbKey and unordered_dense PhysTbIndex"
    ```

---

## Task 2: Compose `LocalVaddrCache` and `PhysTbIndex` in `TbCache`

**Files:**
- Modify: `src/jit/tb_types.hpp` (remove retired `straddle_idx_` and `friend class TbCache;` from `CachedTb`)
- Modify: `src/jit/tb_cache.hpp` (compose `LocalVaddrCache vaddr_cache_` + `PhysTbIndex phys_index_`; delete all duplicated `VaddrSlot`, `PrivVaddrBank`, `PhysSlot`, `PatchOwnerSlot`, `PatchedEdge`, `straddle_tbs_`, and hand-rolled table members/helpers)
- Modify: `src/jit/tb_cache.cpp` (thin façade delegating to `vaddr_cache_` and `phys_index_`)
- Modify: `src/machine/execution_engine.cpp` (in single-hart `JitExecutionEngine::ResolveTb`, populate unified `TbKey{tr.paddr, hart.cpu.priv, spec.ToRaw(), straddle_paddr2.value_or(kInvalidPhysPage)}` so `LookupPhys` and `Insert` both carry `phys_page1`)
- Modify: `tests/unit/test_chaining.cpp` (update `JitHarness::ResolveTb` to populate `phys_page1` in `TbKey` for `0x...FFE` straddles; update `L1139-1148`, `L1339-1361`, `L1632-1655` to test unified `TbKey` `phys_page1` COW isolation + `FlushVaddrCache()` preserving valid physical straddle TBs; add/retain dedicated same-`TbKey` non-`pcrel` VA-alias test)

**Steps:**

- [ ] **Step 1: Refactor `src/jit/tb_cache.{hpp,cpp}` and clean `CachedTb` in `src/jit/tb_types.hpp`**
  - Remove `straddle_idx_` and `friend class TbCache;` from `CachedTb` in `src/jit/tb_types.hpp`.
  - In `src/jit/tb_cache.hpp`: include `"jit/local_vaddr_cache.hpp"` and `"jit/phys_tb_index.hpp"`; keep 100% of `TbCache`'s public methods intact (`ClassifyChain`, `SetActivePriv`, `ActivePriv`, `LookupVaddr`, `LookupPhys`, `LookupPatchOwner`, `Insert`, `BindVaddr`, `UpdateJumpCache`, `Chain`, `FlushVaddrCache`, `InvalidatePhysPage`, `FlushAll`, `JumpCacheData()`, `JumpCacheData(PrivMode)`, `TbCount`, `PatchOwnerCount`, `ChainCount`, `FlushCount`, `VaddrFlushCount`, `PageInvalidationCount`, `JumpCacheIndex`, `PrivBankIndex`).
  - In `src/jit/tb_cache.cpp`:
    - `Insert(key, vaddr, tb, phys_page1)`: construct `effective_key = key;` (filling `effective_key.phys_page1 = phys_page1` if `key.phys_page1 == kInvalidPhysPage && phys_page1 != kInvalidPhysPage`), call `phys_index_.Insert(effective_key, tb)`, call `vaddr_cache_.BindVaddr(vaddr, *stored)`. Do **NOT** touch `stats_->tbs_compiled`.
    - `Chain(from_tb, slot, to_tb)`: call `phys_index_.Chain(from_tb, slot, to_tb, /*allow_cross_page=*/true, backend_, code_cache_, &newly_chained)`. If `newly_chained`, increment `chain_count_` and (if `stats_ != nullptr`) `++stats_->direct_chain_hits`.
    - `FlushVaddrCache()`: call `vaddr_cache_.FlushAll()` (bumps `VaddrFlushCount()`) and `phys_index_.UnchainCrossPage(backend_, code_cache_)`.
    - `InvalidatePhysPage(paddr)`: call `const size_t count = phys_index_.InvalidatePhysPage(paddr, backend_, code_cache_);`. If `count > 0`, call `vaddr_cache_.ClearEntries()` (WITHOUT bumping `VaddrFlushCount()`), increment `page_invalidation_count_`, and if `stats_ != nullptr` increment `stats_->page_invalidations`.
    - `FlushAll()`: call `phys_index_.Clear()`, `vaddr_cache_.ClearEntries()` (WITHOUT bumping `VaddrFlushCount()`), `code_cache_.Reset()`, increment `flush_count_`, and if `stats_ != nullptr` increment `stats_->code_cache_flushes`.

- [ ] **Step 2: Update single-hart `JitExecutionEngine::ResolveTb` (`src/machine/execution_engine.cpp`) and `tests/unit/test_chaining.cpp`**
  - In `src/machine/execution_engine.cpp:521-524`, pass `straddle_paddr2.value_or(kInvalidPhysPage)` into `TbKey` so `tb_cache_.LookupPhys(key)` and `tb_cache_.Insert(key, pc, compiled)` use identical normalized keys.
  - In `tests/unit/test_chaining.cpp`:
    - Update `JitHarness::ResolveTb` (`L224-270`) to detect `0x...FFE` 32-bit straddles and populate `phys_page1` in `TbKey` (matching `execution_engine.cpp`) so `CrossPageDirectChainsUnchainedOnFlushVaddrCache` distinguishes AS1 vs AS2 physical pages via `TbKey`.
    - Update `PageGranularInvalidationHandlesStraddleTbReviewFocus2` (`L1139-1148`) to use `TbKey{straddle_pc, PrivMode::MACHINE, 0, p1}`.
    - Update the two straddle-alias tests (`L1339-1361` and `L1632-1655`) to verify:
      1. Two straddles with distinct `phys_page1` (`kP1` vs `kP2`) have distinct `TbKey`s and coexist cleanly without overwriting each other; `FlushVaddrCache()` clears vaddr mappings (`LookupVaddr == nullptr`) while preserving the valid physical straddle TB (`LookupPhys != nullptr`), and `InvalidatePhysPage(kP1)` evicts it cleanly dropping `TbCount()` and `PatchOwnerCount()` to `0`.
      2. Two non-`pcrel` VA aliases (`kVa1`, `kVa2`) sharing the exact same non-straddling `TbKey{kP0, PrivMode::USER, 0U}` coexist in `tbs_`/`page_tbs_`/`patch_owner_table_`, and evicting `kP0` evicts both cleanly without leaving dangling patch owners.

- [ ] **Step 3: Build, format-check, and verify across `default`, `asan-ubsan`, and `tsan`**
  - Run `clang-format --dry-run --Werror` on all touched files.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run `ChainingTest|PhysTbIndexTest|MachineElfTest|SmpTest` + full `default`, `asan-ubsan`, and `tsan` suites (`BypassSandbox: true`, `--timeout 120`).

- [ ] **Step 4: Commit**
  - Stage only Task 2 files and commit:
    ```bash
    git commit -m "refactor(jit): compose LocalVaddrCache and PhysTbIndex in TbCache"
    ```

---

## Task 3: Back `SharedTbStore` with `PhysTbIndex` and Unified `TbKey`

**Files:**
- Modify: `src/jit/tb_types.hpp` (remove remaining `friend class SharedTbStore;` from `CachedTb` — only `friend class PhysTbIndex;` remains!)
- Modify: `src/jit/shared_tb_store.hpp` (remove `SharedTbKey`, `SharedTbKeyHash`, `PhysSlot`, `PatchOwnerSlot`, `PatchedEdge`, and 5 duplicate map/table members; compose `PhysTbIndex phys_index_`; replace `SharedTbKey` parameters with `const TbKey&`; keep `alignas(64)` atomics and exact public API intact)
- Modify: `src/jit/shared_tb_store.cpp` (thin thread-safe façade over `phys_index_` under `mu_`)
- Modify: `src/machine/execution_engine.cpp` (update `SharedJitExecutionEngine::ResolveTb` to construct unified `TbKey` instead of `SharedTbKey`)
- Modify: `tests/unit/test_shared_tb_store.cpp` (migrate 8 `SharedTbKey` sites to unified `TbKey`, update 4 `prism::TbCache::JumpCacheIndex(...)` calls at `L372, L377, L382, L395` to `prism::JumpCacheIndex(...)`)

**Steps:**

- [ ] **Step 1: Refactor `src/jit/shared_tb_store.{hpp,cpp}` onto `PhysTbIndex` + unified `TbKey`**
  - Remove `friend class SharedTbStore;` from `CachedTb` in `src/jit/tb_types.hpp`.
  - In `src/jit/shared_tb_store.hpp`: include `"jit/tb_types.hpp"` and `"jit/phys_tb_index.hpp"` (remove `#include "jit/tb_cache.hpp"` and `#include <unordered_map>` and `#include <deque>`). Delete `SharedTbKey` and `SharedTbKeyHash`. Change `LookupPhys` and `EmitAndInsert` to take `const TbKey& key`. Keep `alignas(64)` `flush_gen_`/`smc_write_seq_`/`page_inv_gen_` and `compiled_count_`/`chain_count_`/`flush_count_`/`page_invalidation_count_` untouched.
  - In `src/jit/shared_tb_store.cpp`:
    - `LookupPhys(const TbKey& key, uint64_t vaddr, bool allow_pcrel)`: lock `mu_`, call `CachedTb* tb = phys_index_.LookupPhys(key);`, return `(tb != nullptr && (allow_pcrel || tb->code.start_pc == vaddr)) ? tb : nullptr;`.
    - `LookupPatchOwner(void* patch_addr)`: lock `mu_`, return `phys_index_.LookupPatchOwner(patch_addr)`.
    - `EmitAndInsert(const TbKey& key, const PreparedTb& prepared, uint64_t expected_flush_gen, uint64_t expected_smc_seq)`:
      - Lock `mu_`.
      - If `flush_gen_.load(acquire) != expected_flush_gen || smc_write_seq_.load(acquire) != expected_smc_seq`, return `{RETRY_STALE, nullptr}`.
      - Normalize key (`const TbKey norm_key = NormalizeTbKey(key);`).
      - If `CachedTb* existing = phys_index_.LookupPhys(norm_key); existing != nullptr && (prepared.pcrel || existing->code.start_pc == prepared.start_pc)`, return `{HIT_EXISTING, existing}`.
      - Materialize `prepared` via `patch_backend_->Materialize(prepared, code_cache_)`; if code-cache full (check exact existing error/capacity handling in `shared_tb_store.cpp:374-396`), return `{CACHE_FULL, nullptr}`.
      - Insert into `phys_index_.Insert(norm_key, compiled)`.
      - Mark `bus_.MarkSharedCodePage(stored->phys_page0)` and (if `stored->phys_page1 != kInvalidPhysPage`) `bus_.MarkSharedCodePage(stored->phys_page1)`.
      - Store `live_tb_count_.store(phys_index_.LiveTbCount(), relaxed)`, increment `compiled_count_`, return `{INSERTED, stored}`.
    - `ChainSamePage(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb, uint64_t expected_flush_gen)`:
      - Lock `mu_`. If `flush_gen_.load(acquire) != expected_flush_gen`, return `Status::Ok()`.
      - Delegate to `phys_index_.Chain(from_tb, slot, to_tb, /*allow_cross_page=*/false, *patch_backend_, code_cache_, &newly_chained)`.
      - If `newly_chained`, `chain_count_.fetch_add(1U, relaxed)`.
    - `InvalidatePhysPage(uint64_t paddr)`:
      - Lock `mu_`.
      - **Unconditionally** `smc_write_seq_.fetch_add(1U, std::memory_order_release);`.
      - Collect `std::vector<uint64_t> emptied_pages;` and call `const size_t invalidated = phys_index_.InvalidatePhysPage(paddr, *patch_backend_, code_cache_, &emptied_pages);`.
      - **Unconditionally** call `bus_.UnmarkSharedCodePage(paddr & ~kPageMask);` (even when `invalidated == 0`), AND call `bus_.UnmarkSharedCodePage(page)` for every sibling page in `emptied_pages` (skipping duplicate `paddr & ~kPageMask`).
      - Update `live_tb_count_.store(phys_index_.LiveTbCount(), relaxed)`.
      - If `invalidated > 0`, increment `page_inv_gen_` (release) and `page_invalidation_count_` (relaxed).
      - Return `invalidated`.
    - `FlushAll()`:
      - Lock `mu_`, call `phys_index_.Clear()`, `code_cache_.Reset()`, `bus_.ClearAllSharedCodePages()`, set `live_tb_count_.store(0U, relaxed)`, increment `flush_gen_` (release), `smc_write_seq_` (release), and `flush_count_` (relaxed).

- [ ] **Step 2: Update `SharedJitExecutionEngine` (`src/machine/execution_engine.cpp`) and `tests/unit/test_shared_tb_store.cpp`**
  - In `src/machine/execution_engine.cpp:980-985`, construct unified `TbKey{tr.paddr, hart.cpu.priv, spec.ToRaw(), straddle_paddr2.value_or(kInvalidPhysPage)}` directly.
  - In `tests/unit/test_shared_tb_store.cpp`, replace all `SharedTbKey` usages with `TbKey` and update lines `372, 377, 382, 395` from `prism::TbCache::JumpCacheIndex(...)` to `prism::JumpCacheIndex(...)`.
  - Verify `grep -rn "SharedTbKey" src/ tests/` returns zero matches.

- [ ] **Step 3: Build, format-check, and verify across `default`, `asan-ubsan`, and `tsan`**
  - Run `clang-format --dry-run --Werror` on all touched files.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run `SharedTbStoreTest|SmpTest|ChainingTest` + full `default`, `asan-ubsan`, and `tsan` suites (`BypassSandbox: true`, `--timeout 120`).

- [ ] **Step 4: Commit**
  - Stage only Task 3 files and commit:
    ```bash
    git commit -m "refactor(jit): back SharedTbStore with PhysTbIndex and unified TbKey"
    ```

---

## Task 4: Unify `JitExecutionEngine` & `SharedJitExecutionEngine` and Enforce `IrInterp` `slice_budget`

**Files:**
- Modify: `src/machine/execution_engine.cpp` (extract `ResolveTbFrontend`, merge `JitExecutionEngine` + `SharedJitExecutionEngine` into `template <typename StorePolicy> class JitExecutionEngine` with `PrivateTbPolicy` and `SharedTbPolicy`, fix `IrInterpExecutionEngine::RunSlice` to honor `slice_budget`)
- Modify: `tests/unit/test_machine_components.cpp` (add regression test for `IrInterpExecutionEngine::RunSlice` honoring `slice_budget` and `HasExecTriggerOnPage` override)

**Steps:**

- [ ] **Step 1: Write failing regression test for `IrInterpExecutionEngine::RunSlice` `slice_budget` (TDD RED)**
  - In `tests/unit/test_machine_components.cpp`, add a test (`MachineComponentsTest.IrInterpRunSliceHonorsSliceBudget`) that places a 10-instruction linear RV64 program in DRAM, calls `IrInterpExecutionEngine::RunSlice(hart, /*slice_budget=*/2ULL, nullptr)`, and verifies:
    - `hart.cpu.instret` advances by **at most 2** (exact `2` on a 10-insn linear sequence),
    - `slice_res.Value().max_expected_insns == 2U`,
    - a subsequent call with `slice_budget == 0ULL` (unlimited) or `slice_budget == 64ULL` executes the remaining instructions cleanly.

- [ ] **Step 2: Fix `IrInterpExecutionEngine::RunSlice` in `src/machine/execution_engine.cpp`**
  - Clamp `max_insns` by `slice_budget` while keeping `HasExecTriggerOnPage` `1U` override:
    ```cpp
    uint32_t max_insns = hart.translator.MaxTbInsns();
    if (slice_budget > 0ULL && slice_budget < static_cast<uint64_t>(max_insns)) {
      max_insns = static_cast<uint32_t>(slice_budget);
    }
    if (hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)) {
      max_insns = 1U;
    }

    const bool hit_watch = RunIrInterpBlock(hart, opts_, breakpoints, max_insns);
    return SliceOutcome{
        .hit_breakpoint = false,
        .hit_watchpoint = hit_watch,
        .max_expected_insns = max_insns,
    };
    ```

- [ ] **Step 3: Extract `ResolveTbFrontend(...)` and merge `JitExecutionEngine` + `SharedJitExecutionEngine` into `JitExecutionEngine<StorePolicy>`**
  - Extract `ResolvedTbFrontend` + `ResolveTbFrontend(HartContext& hart, const IsaConfig& isa, AddressSpace& bus, const ExecutionOptions& opts, const ExecutionCallbacks& callbacks, uint64_t pc, bool has_bps, bool mark_before_lookup)`:
    - Preserve exact alignment trap, `mmu.Translate(pc, FETCH)`, `bus.IsPhysMapped`, `0x...FFE` straddle `mark_code_page(tr.paddr)` BEFORE reading `lo16`, `tr2` translation + `mark_code_page(tr2.paddr)`, `mark_before_lookup` unconditional `mark_code_page(tr.paddr)` for `SharedTbPolicy`, `CheckPmpPageUniform` -> `PMP_SUBPAGE_FALLBACK`, exact `allow_pcrel = !has_bps && (hart.cpu.priv == PrivMode::USER) && ((hart.csrs.Satp() >> csr::kSatpModeShift) != 0ULL)`, `TbSpecFlags::Capture(hart.csrs, hart.cpu, pc, allow_pcrel)`, and unified `TbKey{tr.paddr, hart.cpu.priv, spec.ToRaw(), straddle_paddr2.value_or(kInvalidPhysPage)}`.
  - Implement `PrivateTbPolicy` and `SharedTbPolicy` as small, non-virtual structs in the anonymous namespace of `src/machine/execution_engine.cpp`, preserving 100% of every subtle difference:
    - `SyncBeforeHop()` (`SharedTbPolicy` syncs `seen_shared_flush_gen_` -> `local_vaddr_.FlushAll()`; `PrivateTbPolicy` no-op).
    - `LookupVaddr(pc)`, `BindVaddr(pc, *tb)`, `UpdateJumpCache(pc, *tb)`, `SetActivePriv(priv)`, `JumpCacheData()`, `FlushGen()`, `VaddrFlushGen()`.
    - `ResolveMiss(hart, backend, isa, bus, opts, callbacks, pc, has_bps, hit_watch_out)`:
      - `PrivateTbPolicy`: runs `ResolveTbFrontend(..., /*mark_before_lookup=*/false)` -> `tb_cache_.LookupPhys(key)` -> marks code page(s) before `TranslateBlock` -> compiles via `backend.Compile(block, code_cache_)`, flushes & re-runs `ResolveTbFrontend` on `CodeCache`-full -> `tb_cache_.Insert(...)` -> increments `stats_->tbs_compiled`.
      - `SharedTbPolicy`: retry loop calling `drain_pending_smc` -> `SyncBeforeHop()` -> `ResolveTbFrontend(..., /*mark_before_lookup=*/true)` -> snapshots `(expected_flush_gen, expected_smc_seq)` BEFORE `shared_store_.LookupPhys(key, pc, spec.pcrel)` -> compiles lock-free via `TranslateBlock` + `backend.CompileToBuffer(block)` -> `shared_store_.EmitAndInsert(...)` -> retries on `RETRY_STALE` / `CACHE_FULL` (invoking `callbacks.request_shared_flush(hart)` on `CACHE_FULL`) -> `local_vaddr_.BindVaddr(pc, *tb)`.
    - `TryChainEdge(from_slot_addr, target_tb, edge_hot_entry, callbacks)`:
      - `PrivateTbPolicy`: checks `vflush_gen` + `flush_gen`, `SAME_PAGE` threshold 2 / `CROSS_PAGE` threshold 4, `tb_cache_.LookupPatchOwner` + `tb_cache_.Chain`.
      - `SharedTbPolicy`: checks `flush_gen`, caches `kEdgeNotChainable` (`~uint32_t{0}`) for cross-page edges to avoid acquiring `SharedTbStore::mu_`, `SAME_PAGE` threshold 2, `shared_store_.LookupPatchOwner` + `shared_store_.ChainSamePage`.
    - `ShouldAbortChainingOnSafepoint()` (`true` for `SharedTbPolicy`, `false` for `PrivateTbPolicy`), `OnInvalidatePhysPage`, `OnFlushAll`, `OnFlushVaddr`.
  - Implement single `template <typename StorePolicy> class JitExecutionEngine final : public ExecutionEngine` sharing 100% of `RunSlice`, `ResolveTb`, `StepOne`, `InvalidatePhysPage`, `FlushAll`, `FlushVaddr`, `SyncPriv`.
  - Update `CreateJitExecutionEngine(...)` to instantiate `JitExecutionEngine<PrivateTbPolicy>` when `shared_store == nullptr` and `JitExecutionEngine<SharedTbPolicy>` when `shared_store != nullptr` (keeping `src/machine/execution_engine.hpp` unchanged).

- [ ] **Step 4: Build, format-check, and verify across `default`, `asan-ubsan`, and `tsan`**
  - Run `clang-format --dry-run --Werror` on `src/machine/execution_engine.cpp` and `tests/unit/test_machine_components.cpp`.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run `MachineComponentsTest|MachineElfTest|SmpTest|ChainingTest|SharedTbStoreTest` + full `default`, `asan-ubsan`, `tsan` CTest suites + `prism_diff_tests` (`BypassSandbox: true`, `--timeout 120`).

- [ ] **Step 5: Commit**
  - Stage only Task 4 files and commit:
    ```bash
    git commit -m "refactor(machine): unify JIT execution engines and enforce IrInterp slice budget"
    ```

---

## Final Verification Gate (After All 4 Tasks + Whole-Branch Review)

- [ ] Run `clang-format --dry-run --Werror` across all `src/` and `tests/` files.
- [ ] Configure, build (`-DPRISM_WARNINGS_AS_ERRORS=ON`), and run full `ctest --output-on-failure --timeout 120 -j 8` across all 4 presets:
  1. `default`
  2. `debug`
  3. `asan-ubsan`
  4. `tsan`
- [ ] Verify `git status` is clean, zero leftover files exist, `git log --oneline -n 6` shows clean Conventional Commits, and check net LOC reduction across `src/jit/` and `src/machine/execution_engine.cpp`.

---

## Self-Review

- **Spec coverage:** Every item in `docs/superpowers/specs/2026-12-08-tb-cache-jit-engine-unification-design.md` (§5.1–§5.4, §6.1–§6.3, §7, including all 6 builder-check catches) maps cleanly to Tasks 1–4.
- **Standalone compilability:** Task 1 keeps temporary `friend`s / `straddle_idx_` on `CachedTb` until Tasks 2 & 3 migrate `TbCache` and `SharedTbStore`, guaranteeing every single intermediate commit compiles with `-Werror` and passes 100% of CTest.
- **No scope creep:** `src/jit/arm64/*`, `src/jit/x86_64/*`, and `src/jit/reg_alloc.*` are untouched (deferred to Cycle 2).
