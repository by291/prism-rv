# Unified TB Cache (`unordered-dense`) & Single JIT Execution Engine Design

## 1. Intent & Why

Two closely coupled runtime subsystems in `prism-rv` carry heavy structural duplication and avoidable heap/maintenance overhead:

1. **Three-way TB cache duplication (`src/jit/tb_cache.{hpp,cpp}` 1,172 LOC, `src/jit/shared_tb_store.{hpp,cpp}` 877 LOC, `src/jit/local_vaddr_cache.hpp` 222 LOC):**
   - `LocalVaddrCache` is a near-verbatim copy of `TbCache`'s 3-bank virtual-address table + 2048-entry inline `JumpCache`.
   - `TbCache` and `SharedTbStore` duplicate **four** hand-rolled 3-state open-addressed hash tables (`phys_table_` and `patch_owner_table_` in each class, ~420 LOC of manual tombstone probing/rehashing), **six** node-allocating `std::unordered_map`s (`page_tbs_`, `active_patches_`, `incoming_patches_`), and ~180 LOC of identical incoming-patch / page-detach / SMC-unchain bookkeeping.
   - Because `TbKey` lacked `phys_page1`, `TbCache` also maintained a separate `straddle_tbs_` vector + `CachedTb::straddle_idx_` and purged valid `0x...FFE` straddle TBs on every `FlushVaddrCache()`, while `SharedTbStore` invented a second `SharedTbKey` wrapper.
2. **Duplicate JIT execution engines (`src/machine/execution_engine.cpp` 1,155 LOC):**
   - `JitExecutionEngine` (436 LOC) and `SharedJitExecutionEngine` (458 LOC) duplicate ~75% of their code across `RunSlice` (256-hop dispatch, `edge_hot` heuristic, `Sdtrig` single-step fallback, breakpoint/watchpoint handling, `JumpCache` refresh) and `ResolveTb` (alignment traps, MMU translation, `0x...FFE` straddle handling, sub-page PMP fallback, `allow_pcrel` / `TbSpecFlags`).
   - `IrInterpExecutionEngine::RunSlice` ignores `slice_budget`, letting `--max-insns` overshoot by up to `MaxTbInsns() - 1` instructions in `ir-interp` mode.

Replacing the four hand-rolled open-addressed tables and six `std::unordered_map`s with a single `PhysTbIndex` backed by `ankerl::unordered_dense::map` (v5.3.3, already provisioned in `vcpkg.json`), composing `LocalVaddrCache` + `PhysTbIndex` in `TbCache` and `SharedTbStore`, and merging the two JIT execution engines into one zero-overhead policy-parameterized `JitExecutionEngine` eliminates **~1,000+ LOC** of duplicate runtime infrastructure while preserving full SMP lock-free hot paths and zero-cost `sfence.vma` flushing.

---

## 2. Goals, Non-Goals, & Anti-Goals

### Goals
- **Unified `TbKey` & Acyclic `tb_types.hpp`:** Move shared TB types (`JumpCacheEntry`, `TbKey`, `TbKeyHash`, `CachedTb`, `TbChainKind`, `ClassifyTbChain`) into `src/jit/tb_types.hpp`, add `uint64_t phys_page1 = kInvalidPhysPage` directly to `TbKey`, retire `SharedTbKey` / `SharedTbKeyHash`, and remove `TbCache::straddle_tbs_` and `CachedTb::straddle_idx_`.
- **Single `PhysTbIndex` on `ankerl::unordered_dense::map`:** Link `unordered_dense::unordered_dense` `PUBLIC` on `prism_jit`; create `src/jit/phys_tb_index.{hpp,cpp}` backed by `std::deque<CachedTb>` (pointer-stable) + five `ankerl::unordered_dense::map` tables (`phys_table_`, `patch_owner_table_`, `page_tbs_`, `active_patches_`, `incoming_patches_`) shared by both `TbCache` and `SharedTbStore`.
- **Compose `LocalVaddrCache` in `TbCache`:** Delete `TbCache`'s duplicated 3-bank vaddr/`JumpCache` implementation and compose `LocalVaddrCache` directly while keeping `TbCache`'s public API intact.
- **Unify `JitExecutionEngine` & `SharedJitExecutionEngine`:** Extract shared `ResolveTbFrontend(...)` and merge both classes into a single compile-time policy-parameterized `JitExecutionEngine<StorePolicy>` inside `src/machine/execution_engine.cpp` with zero virtual dispatch overhead in the hot hop loop.
- **Honor `slice_budget` in `IrInterpExecutionEngine::RunSlice`:** Clamp single-block translation budget to `slice_budget` without changing `CreateIrInterpExecutionEngine(ExecutionOptions)` or single-slice timer/WFI responsiveness.

### Non-Goals
- **JIT backend deduplication & `RegAlloc` fixes (`3C`):** Deferred to its own dedicated design/implementation cycle (`jit_abi_offsets`, `trampoline_common`, `folding`, `c_abi_moves`, `RegAlloc` fixes, `EmitInstBody` split, x86_64 `xmm0` stack hygiene). Zero changes to `src/jit/arm64/*`, `src/jit/x86_64/*`, or `src/jit/reg_alloc.*`.
- **Other `std::unordered_map`/`std::unordered_set` sites:** Do not migrate `FuseServer` (slated for a dedicated inode-table split later), `GdbAdapter` breakpoints (short-circuited to zero cost when empty; avoids leaking `unordered_dense` into `prism_core`), or cold control-plane maps (`gdb_stub`, `async_io_pool`, `share_config`).
- **CMake visibility / test splitting:** Leaving `asmjit::asmjit` visibility and `prism_unit_tests` splitting to the dedicated architecture-layering track.

### Anti-Goals
- **Never replace `LocalVaddrCache::vaddr_slots` with `unordered_dense::map`:** `vaddr_slots` uses O(1) generation-stamped clearing (`++vaddr_gen`, zero bucket writes) on `FlushVaddrCache()` / `FlushAll()`, whereas `unordered_dense::map::clear()` is O(capacity) and would regress `sfence.vma` / context-switch throughput.
- **Never store `CachedTb` by value in a flat/rehashable container:** `CachedTb` contains `std::atomic<bool> invalidated` (non-movable) and raw `CachedTb*` pointers are cached across `LocalVaddrCache::vaddr_slots`, `page_tbs_`, and `patch_owner_table_`. `tbs_` MUST remain `std::deque<CachedTb>`.
- **Never weaken `SharedTbStore`'s SMP invariants:** `kSharedCodePageBit` persistence under `mu_`, unconditional `smc_write_seq_` increment on `InvalidatePhysPage` (even when 0 TBs reside on the page), same-page-only chaining (`ChainSamePage`), and `alignas(64)` separation of read-mostly generation counters from write-frequent stats counters MUST be preserved verbatim.

---

## 3. Global Constraints

- **C++20 & Style:** Strictly `.clang-format` compliant (`clang-format --dry-run --Werror`), logical blank lines separating logical blocks, detailed comments explaining pointer stability, SMP ordering, and O(1) invalidation invariants.
- **Platforms & Warnings:** Zero warnings under `-Wall -Wextra -Wpedantic -Werror` (`-DPRISM_WARNINGS_AS_ERRORS=ON`) on macOS ARM64 and Linux ARM64/x86_64.
- **Verification:** Full `default`, `debug`, `asan-ubsan`, and `tsan` CTest suites (`--timeout 120`) + `prism_diff_tests` 100% green.
- **Commit Hygiene:** Small, logically grouped Conventional Commits (`refactor(jit): ...`, `refactor(machine): ...`), zero `phase*`/`track*` filler.

---

## 4. Approaches Considered

### TB Index Architecture
- **Shared `PhysTbIndex` (composed by `TbCache` and `SharedTbStore`) + shared `LocalVaddrCache` (Chosen):**
  - Clean acyclic header graph (`tb_types.hpp` -> `local_vaddr_cache.hpp` & `phys_tb_index.hpp` -> `tb_cache.hpp` & `shared_tb_store.hpp`).
  - Zero runtime lock overhead in single-hart `TbCache` (no dummy mutex); `SharedTbStore` guards its `PhysTbIndex` member with `mu_`.
  - Preserves exact existing public contracts for `TbCache`, `SharedTbStore`, and `LocalVaddrCache`.
- **Single polymorphic `TbStoreBase` with virtual methods (Rejected):**
  - Adds virtual calls on `LookupPhys` / `LookupPatchOwner` and forces single-hart `TbCache` to pay for SMP-only synchronization/metadata.

### Dual JIT Execution Engine Merging
- **Compile-time policy-parameterized `JitExecutionEngine<StorePolicy>` inside `src/machine/execution_engine.cpp` (Chosen):**
  - `PrivateTbPolicy` and `SharedTbPolicy` are small concrete structs inside the anonymous namespace of `execution_engine.cpp`.
  - Zero virtual dispatch inside the 256-hop `RunSlice` hot loop; zero runtime `if (shared_)` branches; eliminates ~400 LOC of duplicated `RunSlice` + `ResolveTb` code while keeping `execution_engine.hpp`'s factory functions (`CreateSharedTbStore`, `CreateJitExecutionEngine`, `CreateIrInterpExecutionEngine`) 100% unchanged.
- **Runtime `if (shared_store_ != nullptr)` branching inside one concrete `JitExecutionEngine` (Rejected):**
  - Forces single-hart instances to allocate unused `LocalVaddrCache` or duplicate vaddr routing and sprinkles `if (shared_)` checks across every hop and edge-chaining path.

---

## 5. Part A — Unified TB Types, `LocalVaddrCache`, & `PhysTbIndex` (`src/jit/`)

### 5.1 Acyclic Header Layout & Build Wiring
```
jit/tb_types.hpp           (pure data: JumpCacheEntry, TbKey, TbKeyHash, CachedTb, TbChainKind, ClassifyTbChain)
  ├── jit/local_vaddr_cache.hpp   (O(1) 3-bank generation-stamped vaddr_slots + 2048-entry JumpCache)
  └── jit/phys_tb_index.hpp       (std::deque<CachedTb> + 5 ankerl::unordered_dense::map indices)
        ├── jit/tb_cache.hpp          (composes LocalVaddrCache + PhysTbIndex)
        └── jit/shared_tb_store.hpp   (composes PhysTbIndex under mu_ + SMP atomics)
```
- In `CMakeLists.txt`:
  - Add `src/jit/phys_tb_index.cpp` to `prism_jit`.
  - Link `unordered_dense::unordered_dense` under `PUBLIC` on `prism_jit` (required because `phys_tb_index.hpp`, included transitively by `tb_cache.hpp` and `shared_tb_store.hpp`, declares `ankerl::unordered_dense::map` members).

### 5.2 Unified `TbKey` & `CachedTb` (`src/jit/tb_types.hpp`)
- Move `kInvalidJumpVaddr`, `kJumpCacheSize`, `kJumpCacheIndexMask`, `kNumPrivBanks = 3`, `JumpCacheIndex(uint64_t)`, `PrivBankIndex(PrivMode)`, and `JumpCacheEntry` (with all 6 existing `static_assert`s) out of `tb_cache.hpp` into `tb_types.hpp` (keep forwarding `static constexpr` / `using` aliases on `TbCache` so all existing `TbCache::kNumPrivBanks`, `TbCache::ChainKind`, `TbCache::PrivBankIndex`, `TbCache::JumpCacheIndex`, `TbCache::ClassifyChain` call sites remain source-compatible).
- Unified `TbKey`:
  ```cpp
  struct TbKey {
    uint64_t phys_pc = 0;
    PrivMode priv = PrivMode::MACHINE;
    uint32_t flags = 0;
    uint64_t phys_page1 = kInvalidPhysPage;

    bool operator==(const TbKey&) const noexcept = default;
  };
  ```
  - Default `phys_page1 = kInvalidPhysPage` keeps 3-argument aggregate initializers `TbKey{phys_pc, priv, flags}` valid for non-straddling TBs.
  - `NormalizeTbKey(const TbKey& key) noexcept`: canonicalizes `phys_page1` to `kInvalidPhysPage` whenever `key.phys_page1 == kInvalidPhysPage` or `(key.phys_page1 & ~kPageMask) == (key.phys_pc & ~kPageMask)`; otherwise masks `phys_page1 &= ~kPageMask`.
  - `TbKeyHash`: declares `using is_avalanching = void;` (tells `ankerl::unordered_dense::map` to skip redundant inner mixing), hashes `phys_pc`, `priv`, `flags`, and mixes `phys_page1` when `!= kInvalidPhysPage` (never hashes raw struct padding bytes).
- `CachedTb`:
  - Retains `CompiledTb code{}`, `uint64_t phys_page0`, `uint64_t phys_page1`, `std::atomic<bool> invalidated{false}`, `IsInvalidated()`, `MarkInvalidated()`, and private `key_`, `page0_idx_`, `page1_idx_` (with `friend class PhysTbIndex;`).
  - Removes `straddle_idx_` completely.
- `ClassifyTbChain(const CachedTb& from_tb, const CachedTb& to_tb) noexcept`:
  - Preserves exact current classification rules (`DISALLOWED` on invalidated / `pcrel` mismatch / cross-page `pcrel`; `CROSS_PAGE` when `from` or `to` is a `0x...FFE` straddle or crosses a 4 KiB page; `SAME_PAGE` otherwise).

### 5.3 `PhysTbIndex` (`src/jit/phys_tb_index.{hpp,cpp}`)
Owns all non-locking physical-TB storage, lookup tables, reverse page indices, and direct-branch patch graphs:
- **Containers:**
  - `std::deque<CachedTb> tbs_;` (pointer-stable storage; only cleared in `Clear()`).
  - `size_t live_tb_count_ = 0;`
  - `ankerl::unordered_dense::map<TbKey, CachedTb*, TbKeyHash> phys_table_;`
  - `ankerl::unordered_dense::map<void*, PatchOwner> patch_owner_table_;` (`struct PatchOwner { CachedTb* tb = nullptr; uint8_t slot = 0; };`)
  - `ankerl::unordered_dense::map<uint64_t, std::vector<CachedTb*>> page_tbs_;`
  - `ankerl::unordered_dense::map<void*, PatchedEdge> active_patches_;`
  - `ankerl::unordered_dense::map<void*, std::vector<void*>> incoming_patches_;`
  - `std::vector<void*> cross_page_addrs_;`
- **Value/iterator safety verified for `ankerl::unordered_dense::map`:**
  - `Insert(const TbKey& key, const CompiledTb& tb)`:
    - Normalizes `key` (`norm_key = NormalizeTbKey(key)`). Rejects `tb.entry == nullptr`.
    - Idempotency guard: if `CachedTb* existing = LookupPhys(norm_key); existing != nullptr && existing->code.entry == tb.entry`, returns `existing` immediately without duplicating `tbs_`/`page_tbs_` or inflating `live_tb_count_`.
    - Appends `CachedTb` to `tbs_`, populates `phys_page0 = norm_key.phys_pc & ~kPageMask`, `phys_page1 = norm_key.phys_page1`, `key_ = norm_key`.
    - Registers `page0_idx_` into `page_tbs_[phys_page0]` and (when `phys_page1 != kInvalidPhysPage`) `page1_idx_` into `page_tbs_[phys_page1]` in separate statements (never holding a reference to `page_tbs_[phys_page0]` across `page_tbs_[phys_page1]` insertion!).
    - Inserts or overwrites `phys_table_[norm_key] = stored` (preserving coexistence of multiple non-`pcrel` VA aliases that share an identical `TbKey`, all live in `tbs_`, `page_tbs_`, and `patch_owner_table_`).
    - Registers non-null `tb.exit_patch_addrs[0..1]` into `patch_owner_table_`.
    - Increments `live_tb_count_` and returns `stored`.
  - `LookupPhys(const TbKey& key) const noexcept`: normalizes `key`, probes `phys_table_`, returns `nullptr` if absent or `tb->IsInvalidated()`.
  - `LookupPatchOwner(void* patch_addr) const noexcept`: probes `patch_owner_table_`, returns `{nullptr, 0}` if absent or `owner.tb->IsInvalidated()`.
  - `Chain(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb, bool allow_cross_page, JitBackend& backend, CodeCache& code_cache, bool* newly_chained_out)`:
    - Validates `slot < 2`, non-null `patch_addr` and `to_tb.code.entry`, and `ClassifyTbChain(from_tb, to_tb)`: rejects `DISALLOWED`, and rejects `CROSS_PAGE` when `!allow_cross_page`.
    - Checks existing `active_patches_.find(patch_addr)`: if already targeting `to_tb.code.entry`, returns `Status::Ok()` with `*newly_chained_out = false`.
    - Patches via `backend.PatchDirectJump(code_cache, patch_addr, to_tb.code.entry, backup_ptr)` (preserving original `PatchBackup` on re-target).
    - Detaches any prior `incoming_patches_` entry via swap-and-pop (`DetachIncomingPatch` only updates `moved_it->second.incoming_idx` in `active_patches_`, never inserting or erasing `active_patches_`).
    - Appends `patch_addr` to `incoming_patches_[to_tb.code.entry]` and inserts/updates `active_patches_[patch_addr]`; pushes `patch_addr` into `cross_page_addrs_` when `kind == CROSS_PAGE`. Sets `*newly_chained_out = true`.
  - `UnchainCrossPage(JitBackend& backend, CodeCache& code_cache)`:
    - Opens one `CodeCache::BatchPatchScope` via `code_cache.BeginBatchPatch()` if `!cross_page_addrs_.empty()`.
    - Iterates `cross_page_addrs_`: for each `patch_addr` still present in `active_patches_` with `edge.cross_page == true`, unpatches via `backend.UnpatchDirectJump`, detaches from `incoming_patches_`, and erases from `active_patches_`. Clears `cross_page_addrs_`.
  - `InvalidatePhysPage(uint64_t paddr, JitBackend& backend, CodeCache& code_cache, std::vector<uint64_t>* emptied_pages_out = nullptr)`:
    - Computes `page_base = paddr & ~kPageMask`. Looks up `page_it = page_tbs_.find(page_base)`. If absent, returns `0`.
    - Moves `std::vector<CachedTb*> victims = std::move(page_it->second);` and calls `page_tbs_.erase(page_it);` BEFORE iterating `victims` (completely safe against rehash/swap-with-back!). If `emptied_pages_out != nullptr`, pushes `page_base`.
    - Opens one `CodeCache::BatchPatchScope` via `code_cache.BeginBatchPatch()`.
    - For each `rec` in `victims`:
      - Marks `rec->MarkInvalidated()`, decrements `live_tb_count_`.
      - Detaches `rec` from sibling page (`phys_page1` if `page_base == phys_page0`, or `phys_page0` if `page_base == phys_page1`); if the sibling page's `page_tbs_` bucket becomes empty, erases it and (if `emptied_pages_out != nullptr`) pushes the sibling page base!
      - Erases `rec->key_` from `phys_table_` ONLY if `phys_table_[rec->key_] == rec` (preserving newer non-`pcrel` VA aliases).
      - Erases `rec`'s `exit_patch_addrs[0..1]` from `patch_owner_table_` (only if matching `rec`).
      - Unchains all incoming patches (`incoming_patches_.find(rec->code.entry)` -> move vector out, erase entry, unpatch + erase from `active_patches_`).
      - Unchains all outgoing patches (`rec->code.exit_patch_addrs[0..1]` -> find in `active_patches_`, unpatch, detach from `incoming_patches_`, erase from `active_patches_`).
    - Prunes stale entries from `cross_page_addrs_` lazily when `cross_page_addrs_.size() > active_patches_.size() * 2U + 64U`.
    - Returns `victims.size()`.
  - `Clear()`: clears all 5 maps, `cross_page_addrs_`, `tbs_`, and sets `live_tb_count_ = 0`.

### 5.4 `TbCache` & `SharedTbStore` Façades
- **`LocalVaddrCache` (`src/jit/local_vaddr_cache.hpp`):**
  - Add a non-counting `ClearEntries() noexcept` helper (called by `FlushAll()` right before `++vaddr_flush_count_`) so `TbCache::InvalidatePhysPage()` and `TbCache::FlushAll()` can wipe vaddr slots and dirty `JumpCache`s without inflating `VaddrFlushCount()`.
- **`TbCache` (`src/jit/tb_cache.{hpp,cpp}`):**
  - Composes `LocalVaddrCache vaddr_cache_;` + `PhysTbIndex phys_index_;`.
  - Delegates `SetActivePriv`, `ActivePriv`, `LookupVaddr`, `BindVaddr`, `UpdateJumpCache`, `JumpCacheData()`, `JumpCacheData(PrivMode)`, `VaddrFlushCount()` directly to `vaddr_cache_`.
  - `Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb, uint64_t phys_page1 = kInvalidPhysPage)`:
    - Builds `TbKey effective_key = key;` and if `effective_key.phys_page1 == kInvalidPhysPage && phys_page1 != kInvalidPhysPage`, sets `effective_key.phys_page1 = phys_page1;` (keeping 3-arg and 4-arg call sites both seamless!).
    - Calls `phys_index_.Insert(effective_key, tb)` and binds `vaddr` in `vaddr_cache_`. Does **NOT** touch `stats_->tbs_compiled` (callers increment `stats_->tbs_compiled` directly, matching existing behavior).
  - `Chain(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb)`: delegates to `phys_index_.Chain(..., /*allow_cross_page=*/true, ..., &newly_chained)`; increments `chain_count_` and `stats_->direct_chain_hits` only when `newly_chained == true`.
  - `FlushVaddrCache()`: calls `vaddr_cache_.FlushAll()` (incrementing `VaddrFlushCount()`) + `phys_index_.UnchainCrossPage(backend_, code_cache_)`. Does **NOT** destroy valid straddling physical TBs anymore because `TbKey` includes `phys_page1`!
  - `InvalidatePhysPage(uint64_t paddr)`: calls `phys_index_.InvalidatePhysPage(paddr, backend_, code_cache_)`; if `count > 0`, calls `vaddr_cache_.ClearEntries()` (preserving exact prior behavior: wipes vaddr slots & `JumpCache`s without incrementing `VaddrFlushCount()`) and increments `page_invalidation_count_` + `stats_->page_invalidations`.
  - `FlushAll()`: calls `phys_index_.Clear()`, `vaddr_cache_.ClearEntries()` (without incrementing `VaddrFlushCount()`), `code_cache_.Reset()`, increments `flush_count_` + `stats_->code_cache_flushes`.
- **`SharedTbStore` (`src/jit/shared_tb_store.{hpp,cpp}`):**
  - Replaces `SharedTbKey` parameters with unified `const TbKey&` on `LookupPhys` and `EmitAndInsert`.
  - Composes `PhysTbIndex phys_index_;` protected by `mu_`, keeping `alignas(64)` `flush_gen_`/`smc_write_seq_`/`page_inv_gen_` and `compiled_count_`/`chain_count_`/`flush_count_`/`page_invalidation_count_` atomics completely intact.
  - `LookupPhys(const TbKey& key, uint64_t vaddr, bool allow_pcrel)`: locks `mu_`, queries `phys_index_.LookupPhys(key)`, checks `allow_pcrel || tb->code.start_pc == vaddr`.
  - `EmitAndInsert(const TbKey& key, const PreparedTb& prepared, uint64_t expected_flush_gen, uint64_t expected_smc_seq)`: locks `mu_`, checks `FlushGen()`/`SmcWriteSeq()` -> `RETRY_STALE`, checks `phys_index_.LookupPhys(key)` for compatible existing TB -> `HIT_EXISTING`, materializes `prepared` into `code_cache_` (or `CACHE_FULL`), inserts into `phys_index_`, marks `bus_.MarkSharedCodePage(phys_page0)` (and `bus_.MarkSharedCodePage(phys_page1)` when `!= kInvalidPhysPage`), updates `live_tb_count_` & `compiled_count_`, returns `INSERTED`.
  - `ChainSamePage`: locks `mu_`, checks `FlushGen() == expected_flush_gen`, delegates to `phys_index_.Chain(..., /*allow_cross_page=*/false, ...)`, increments `chain_count_` only when `newly_chained == true`.
  - `InvalidatePhysPage`: locks `mu_`, **unconditionally** increments `smc_write_seq_` (release), delegates to `phys_index_.InvalidatePhysPage(paddr, *patch_backend_, code_cache_, &emptied_pages)`, calls `bus_.UnmarkSharedCodePage(paddr & ~kPageMask)` unconditionally (even when `count == 0`, matching existing behavior) plus `bus_.UnmarkSharedCodePage(page)` for every sibling page in `emptied_pages`, updates `live_tb_count_`, and if `count > 0` increments `page_inv_gen_` & `page_invalidation_count_`.
  - `FlushAll`: locks `mu_`, clears `phys_index_`, resets `code_cache_`, calls `bus_.ClearAllSharedCodePages()`, sets `live_tb_count_ = 0`, increments `flush_gen_`, `smc_write_seq_`, and `flush_count_`.

---

## 6. Part B — Unified `JitExecutionEngine` & `IrInterpExecutionEngine` Budget (`src/machine/execution_engine.cpp`)

### 6.1 Shared `ResolveTbFrontend(...)`
Extract the ~100 lines duplicated between `JitExecutionEngine::ResolveTb` and `SharedJitExecutionEngine::ResolveTb` into one free helper in `src/machine/execution_engine.cpp`:
```cpp
struct ResolvedTbFrontend {
  enum class Outcome : uint8_t {
    READY = 0,          // Physical address(es), TbKey, and spec ready for cache lookup/compile.
    TRAP_DELIVERED = 1, // Misaligned PC or fetch page/access fault already delivered to hart.
    PMP_SUBPAGE_FALLBACK = 2, // Sub-page PMP granularity; caller executes 1 insn via IR interp.
  };

  Outcome outcome = Outcome::TRAP_DELIVERED;
  uint64_t paddr = 0;
  std::optional<uint64_t> straddle_paddr2;
  TbSpecFlags spec{};
  TbKey key{};
  bool is_straddle = false;
};
```
Handles in one place (receiving `hart`, `isa`, `bus`, `opts`, `callbacks`, `pc`, `has_bps`):
1. `IalignMask` instruction-address-misaligned trap delivery.
2. `mmu.Translate(pc, AccessType::FETCH, ...)` + `bus.IsPhysMapped(tr.paddr)` access fault delivery.
3. **SMP-ordered `mark_code_page` + `0x...FFE` straddle detection:**
   - When `(pc & kPageMask) == kStraddlePageOffset`: calls `callbacks.mark_code_page(hart, tr.paddr)` **before** reading `lo16` at `tr.paddr` (preserving the exact SMP SMC ordering barrier so concurrent writes to `lo16` cannot race unnoticed), checks `(lo16 & 0x3U) == 0x3U`, translates `pc + 2ULL` (`tr2`), validates `bus.IsPhysMapped(tr2.paddr)`, marks `callbacks.mark_code_page(hart, tr2.paddr)`, and populates `straddle_paddr2` (`tr2.paddr & ~kPageMask` when distinct from `tr.paddr & ~kPageMask`).
   - When non-straddle and `mark_before_lookup` is true (used by `SharedTbPolicy` to preserve exact SMP ordering before `LookupPhys` and `(FlushGen, SmcWriteSeq)` snapshot): calls `callbacks.mark_code_page(hart, tr.paddr)` immediately.
4. `CheckPmpPageUniform(hart.csrs, tr.paddr, straddle_paddr2)` -> returns `PMP_SUBPAGE_FALLBACK`.
5. Computes `allow_pcrel` using the exact existing rule:
   ```cpp
   const bool allow_pcrel = !has_bps && (hart.cpu.priv == PrivMode::USER) &&
                            ((hart.csrs.Satp() >> csr::kSatpModeShift) != 0ULL);
   ```
   (preserving cross-page direct chaining in `SUPERVISOR` / `MACHINE` mode and bare `satp.MODE == 0`), captures `TbSpecFlags::Capture(hart.csrs, hart.cpu, pc, allow_pcrel)`, and builds unified `TbKey{tr.paddr, hart.cpu.priv, spec.ToRaw(), straddle_paddr2.value_or(kInvalidPhysPage)}`.

### 6.2 Policy-Parameterized `JitExecutionEngine<StorePolicy>`
Merge `JitExecutionEngine` and `SharedJitExecutionEngine` into ONE `template <typename StorePolicy> class JitExecutionEngine final : public ExecutionEngine` inside `src/machine/execution_engine.cpp`:
- **Shared across both policies (written once):**
  - `RunSlice`: 256-hop loop, `should_stop` / `safepoint_requested` / `has_pending_smc` checks, per-hop `policy_.SyncBeforeHop()`, breakpoint & `Sdtrig` `HasExecTriggerOnPage` single-step fallback, `pc_page_base` anchor + `trampoline_.Enter`, `trap_pending` / `gdb_watch_hit` / `DeliverTrapToHart`, `DIRECT_UNCHAINED` edge-hotness heuristic + chaining trigger, `INDIRECT_MISS` `JumpCache` refresh, and `SliceOutcome`.
  - `ResolveTb`: calls `policy_.SyncBeforeHop()`, fast `policy_.LookupVaddr(pc)`, then delegates the miss/compile/retry path to `policy_.ResolveMiss(...)` which invokes `ResolveTbFrontend(...)` inside its retry/overflow loop (handling `PMP_SUBPAGE_FALLBACK` -> `RunIrInterpBlock(..., 1U)` and `hit_watch_out`).
  - `StepOne`: delegates to `RunIrInterpBlock(..., /*max_insns_override=*/1U)`.
  - `SyncPriv`: calls `policy_.SetActivePriv(priv)` + updates `hart.cpu.jump_cache_ptr = policy_.JumpCacheData()`.
- **Two tiny concrete policy adapters (~75–110 LOC each):**
  - **`PrivateTbPolicy`:** owns `CodeCache` + `TbCache`; `SyncBeforeHop()` is a no-op; `ResolveMiss(...)` runs `ResolveTbFrontend` -> `tb_cache_.LookupPhys(key)` -> marks code page(s) before `TranslateBlock` -> compiles via `backend.Compile(block, code_cache_)`; if `CodeCache` is full, runs `tb_cache_.FlushAll()` + `clear_all_code_pages`, re-runs `ResolveTbFrontend` (re-marking code pages and refreshing `key.phys_page1` after flush), re-compiles, and inserts via `tb_cache_.Insert(...)` + increments `stats_->tbs_compiled`; allows `SAME_PAGE` (threshold 2) and `CROSS_PAGE` (threshold 4, tracked by `vflush_gen`); `OnInvalidatePhysPage` calls `tb_cache_.InvalidatePhysPage`; `OnFlushAll` calls `tb_cache_.FlushAll()` + `clear_all_code_pages`; `OnFlushVaddr` calls `tb_cache_.FlushVaddrCache()`.
  - **`SharedTbPolicy`:** borrows `SharedTbStore&` + owns `LocalVaddrCache`; caches `seen_shared_flush_gen_`; `SyncBeforeHop()` runs per hop in `RunSlice` and at `ResolveTb` / retry-loop entry (`local_vaddr_.FlushAll()` whenever `shared_store_.FlushGen()` advances); `ResolveMiss(...)` runs a retry loop that drains `pending_smc`, calls `SyncBeforeHop()`, runs `ResolveTbFrontend(..., /*mark_before_lookup=*/true)`, snapshots `(expected_flush_gen, expected_smc_seq)` BEFORE `shared_store_.LookupPhys(key, pc, spec.pcrel)`, compiles lock-free via `TranslateBlock` + `backend.CompileToBuffer(block)`, publishes via `shared_store_.EmitAndInsert(...)`, loops on `RETRY_STALE` and `CACHE_FULL` (invoking `callbacks_.request_shared_flush(hart)` on `CACHE_FULL`), and binds via `local_vaddr_.BindVaddr(pc, *tb)`; allows `SAME_PAGE` chaining only (threshold 2), caching `kEdgeNotChainable` in `edge_hot_` on cross-page edges to avoid acquiring `SharedTbStore::mu_`; checks `safepoint_requested` on `DIRECT_UNCHAINED` / `INDIRECT_MISS`; `OnInvalidatePhysPage` / `OnFlushVaddr` / `OnFlushAll` flush `local_vaddr_` (global `SharedTbStore` invalidation is coordinated by `SmpCoordinator`).
- `CreateJitExecutionEngine(...)` preserves its exact signature and constructs `JitExecutionEngine<PrivateTbPolicy>` when `shared_store == nullptr` and `JitExecutionEngine<SharedTbPolicy>` when `shared_store != nullptr`.

### 6.3 `IrInterpExecutionEngine::RunSlice` Budget Compliance
In `IrInterpExecutionEngine::RunSlice(HartContext& hart, uint64_t slice_budget, const std::unordered_set<Addr>* breakpoints)`:
- Compute effective block instruction limit:
  ```cpp
  uint32_t max_insns = hart.translator.MaxTbInsns();
  if (slice_budget > 0ULL && slice_budget < static_cast<uint64_t>(max_insns)) {
    max_insns = static_cast<uint32_t>(slice_budget);
  }
  if (hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)) {
    max_insns = 1U;
  }
  ```
- Pass `max_insns` into `RunIrInterpBlock(...)` and return `.max_expected_insns = max_insns` in `SliceOutcome`, ensuring `--max-insns` never overshoots in `ir-interp` mode while keeping single-block responsiveness for timers, WFI, and GDB stops unchanged.

---

## 7. Verification & Test Plan

1. **Updated unit tests:**
   - `tests/unit/test_shared_tb_store.cpp`: migrate `SharedTbKey` usages to unified `TbKey{phys_pc, priv, flags, phys_page1}` (8 call sites), and update the 4 `prism::TbCache::JumpCacheIndex(kSharedVa)` calls (`L372, L377, L382, L395`) to `prism::JumpCacheIndex(kSharedVa)` (since `local_vaddr_cache.hpp` and `shared_tb_store.hpp` now include `jit/tb_types.hpp` instead of `jit/tb_cache.hpp`); verify `EmitDeduplicationAndLookupPhys`, `RetryStaleOnZeroTbInvalidate`, `SharedCodePageBitPersistence`, `StraddleCowPhysPage1Isolation`, `ChainSamePageAndRejectCrossPage`, `CacheFullAndFlushAll`, and `LocalVaddrCache` tests all pass.
   - `tests/unit/test_chaining.cpp`:
     - Update `JitHarness::ResolveTb` (`L224-270`) to populate `phys_page1` in `TbKey` for `0x...FFE` 32-bit straddles so `CrossPageDirectChainsUnchainedOnFlushVaddrCache` (`L711-765`) distinguishes distinct COW/AS physical pages via `TbKey` without relying on `FlushVaddrCache()` purging straddles.
     - Update `PageGranularInvalidationHandlesStraddleTbReviewFocus2` (`L1139-1148`) and the two straddle-key tests (`L1339-1361`, `L1632-1655`) to pass `phys_page1` in `TbKey` and assert the stronger unified invariant: distinct `phys_page1` straddles coexist without colliding, `FlushVaddrCache()` clears vaddr mappings and unchains cross-page jumps while preserving valid physical straddle TBs, and `InvalidatePhysPage(p0)` / `InvalidatePhysPage(p1)` evict cleanly.
     - Keep a dedicated non-`pcrel` same-`TbKey` VA-alias collision test (two VAs mapped to the exact same physical `TbKey`) verifying `TbCount()`, `PatchOwnerCount()`, and `PhysEraseIfMatches` correctness.
2. **New regression tests:**
   - `tests/unit/test_chaining.cpp`: add targeted `PhysTbIndex` stress test (heavy insert/chain/SMC-invalidate/rehash churn validating `TbCount()`, `PatchOwnerCount()`, `active_patches_`, and `incoming_patches_` stay exact under ASan/UBSan).
   - `tests/unit/test_machine_components.cpp`: add regression test proving `IrInterpExecutionEngine::RunSlice(hart, /*slice_budget=*/2, ...)` retires at most 2 instructions on a 10-instruction linear block (`max_expected_insns == 2`).
3. **Full verification matrix (all with `-DPRISM_WARNINGS_AS_ERRORS=ON`, `--timeout 120`):**
   - `clang-format --dry-run --Werror` across all `src/` and `tests/`.
   - `default`, `debug`, `asan-ubsan`, and `tsan` full CTest suites (including `test_chaining`, `test_shared_tb_store`, `test_smp`, `test_machine_components`, `test_machine_elf`, and `prism_diff_tests`).

---

## 8. Left to the Builder

- Exact private helper names inside `src/jit/phys_tb_index.cpp` and `src/machine/execution_engine.cpp` (`PrivateTbPolicy` / `SharedTbPolicy` method names).
- Exact initial bucket reservation counts (`reserve(...)`) on `PhysTbIndex`'s `ankerl::unordered_dense::map` members to match steady-state footprint without unnecessary rehashes.
- Exact test helper placement in `tests/unit/test_chaining.cpp` and `tests/unit/test_machine_components.cpp`.
