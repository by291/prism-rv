# Tier 1 Track 5: `TbCache` Leak/Complexity Fixes & `Arm64Backend` Hardening

> **Branch:** `main` (direct incremental commits)
> **Scope:** Track 5 of `architecture_debt_and_extensibility_review.md` (P1 #6, P1 #7, Disassembler handle reuse)
> **Style:** `.clang-format` clean, logical blank lines separating conceptual blocks, detailed explanatory comments, zero C++ exceptions in `src/`, zero warnings under `-Wall -Wextra -Wpedantic`.

---

## 1. Goals & Design Decisions

### Part A — `TbCache` Leak Prevention, $O(1)$ Detach, & Unified Chaining Classification

1. **Tombstone reclamation for `patch_owner_table_` (SMC leak fix)**
   - Upgrade `PatchOwnerSlot` to 3-state open addressing (`kSlotEmpty = 0`, `kSlotOccupied = 1`, `kSlotTombstone = 2`), mirroring `PhysSlot`, with `patch_owner_count_` and `patch_owner_tombstones_`.
   - Add `ErasePatchOwner(void* patch_addr, const CompiledTb* expected_tb)` called for `tb->exit_patch_addrs[0..1]` whenever a TB is invalidated in `InvalidatePhysPage()` or `FlushVaddrCache()` (for `straddle_tbs_`).
   - Rehash in place (at same capacity) when `(count + tombstones + 1) * 2 >= size`, only doubling when `count * 2 >= size`, eliminating unbounded table growth under SMC-heavy workloads.
   - Expose `PatchOwnerCount()` for deterministic regression testing.

2. **Exact `TbCount()` under non-`pcrel` multi-VA aliasing**
   - Track `live_tb_count_` explicitly (incremented when a new `TbRecord` is inserted; decremented whenever `tb.invalidated` transitions `false -> true` in `InvalidatePhysPage()` or `FlushVaddrCache()`; reset to 0 in `FlushAll()`), and return `live_tb_count_` from `TbCount()`.
   - Preserves existing multi-VA `0x...FFE` straddle alias coexistence (`ChainingTest`) while eliminating the `TbCount()` drift when two non-`pcrel` VAs share one `TbKey`.

3. **$O(1)$ swap-and-pop for `DetachIncomingPatch`, `DetachTbFromPage`, and `straddle_tbs_`**
   - Wrap stored TBs in a `TbCache`-private `TbRecord` (`CompiledTb tb` + `page0_idx`, `page1_idx`, `straddle_idx`) inside `std::deque<TbRecord> tbs_`, storing `TbRecord*` in `page_tbs_` and `straddle_tbs_`.
   - Store `size_t incoming_idx` inside `PatchedEdge` so `DetachIncomingPatch` swaps with `back()`, updates the swapped edge's `incoming_idx` in `active_patches_`, and pops in strict $O(1)$.
   - `DetachTbFromPage` and `DetachStraddle` perform $O(1)$ swap-and-pop while updating the swapped `TbRecord`'s matching index (`page0_idx` / `page1_idx` / `straddle_idx`), eliminating all $O(N)$ `std::remove` scans.

4. **Single source of truth for direct-chaining eligibility & `cross_page` classification**
   - Add `TbCache::ChainKind` (`DISALLOWED`, `SAME_PAGE`, `CROSS_PAGE`) and `TbCache::ClassifyChain(const CompiledTb& from_tb, const CompiledTb& to_tb) noexcept`.
   - Both `TbCache::Chain()` and `JitExecutionEngine::RunSlice()` (`src/machine/execution_engine.cpp`) delegate to `TbCache::ClassifyChain()`, removing duplicated `pcrel`/`straddle`/`cross_page` logic.

---

### Part B — Split & Harden `Arm64Backend` (1,852 LOC) + Cleanup

1. **Modular file split under `src/jit/arm64/`**
   - `src/jit/arm64/arm64_emitter.hpp` (backend-private internal header): verified `CpuState`/`SoftTlbEntry` offsets & `static_assert`s, `FoldSlot`, `Arm64FoldingPlan`, `LiveNzcv`, `MemSlowStub`, `SoftTlbFastRegs`, `EmitCtx`, and internal function declarations.
   - `src/jit/arm64/arm64_folding.cpp`: ARM64 immediate-encodability predicates and `AnalyzeArm64Folding`.
   - `src/jit/arm64/arm64_lower.cpp`: condition-code helpers, immediate ALU/compare emitters, `EmitSignedDivRem` / `EmitUnsignedDivRem`, and `EmitInst`.
   - `src/jit/arm64/arm64_stubs.cpp`: `EmitMoveArgsToCAbi`, `EmitConsumeBudget`, `EmitIndirectJumpCacheProbe`, `EmitHelperBlrAndTrapCheck`, `EmitSoftTlbFastPath`, and `EmitOutOfLineStubs`.
   - `src/jit/arm64/arm64_backend.cpp`: `CompileScratch`, `Arm64Backend` lifecycle, `Compile`, and `PatchDirectJump`.

2. **Fail-safe default-clear `LiveNzcv` state machine**
   - Replace manual opt-out `ctx.live_nzcv.Clear()` scattered across 40+ `switch` cases with an explicit `constexpr bool IrOpPreservesArm64Nzcv(IrOp op) noexcept` whitelist.
   - `SET_COND` records `ctx.live_nzcv = {inst.dst, arm_cc}`; `BRANCH_COND` consumes it (when matching) and clears it; every other opcode automatically clears `ctx.live_nzcv` unless whitelisted AND not redefining `ctx.live_nzcv.temp`. Newly added `IrOp`s default to clearing NZCV.

3. **Explicit debug assertion for the `x21` (`tlb_ptr`) reload contract**
   - In `EmitHelperBlrAndTrapCheck`, under `#ifndef NDEBUG`, when `x20 > 0` after a helper returns (no slice exit requested), verify `x21 == [x19, #offsetof(CpuState, tlb_ptr)]` and trap with `brk #0x544C` on mismatch. Zero overhead in Release (`NDEBUG`) builds.

4. **Eliminate `EmitSoftTlbFastPath` double spill reload & explicit register result**
   - Return `struct SoftTlbFastRegs { asmjit::a64::GpX vaddr; asmjit::a64::GpX host_addend; }` instead of implicitly passing `host_addend` in magic `x17`.
   - When `inst.src1` (`vaddr`) is spilled into `x28`, validate the SoftTLB tag without clobbering `x28`:
     1. `tbnz x17, #0, slow_label` (rejects `kInvalidTlbTag = ~0ULL`; guarantees valid tag bits `[11:0] == 0`),
     2. `eor x17, x17, x28`,
     3. `tst x17, #~0xFFF; b.ne slow_label` (checks bits `[63:12]` match).
     This preserves `x28` intact and removes the second stack spill `ldr x28, [sp, #offset]`. The hot register-resident path keeps its 3-instruction `and x28 + cmp + b.ne`.

5. **Eliminate dead code & redundant stub zeroing**
   - Remove unused `RegAllocResult::used_callee_saved_mask` (`src/jit/reg_alloc.{hpp,cpp}` and update `tests/unit/test_reg_alloc.cpp`).
   - Add `bool zero_unused = true` to `EmitMoveArgsToCAbi` so `EmitOutOfLineStubs` passes `zero_unused = false` for `GUEST_LOAD`/`GUEST_STORE` (avoiding 2–3 dead `movz` instructions immediately overwritten by `packed_arg` / `guest_pc`).

6. **Reuse Capstone handles in `Disassembler`**
   - Cache `thread_local` RAII `CapstoneHandleGuard` handles per `(arch, mode)` inside `src/debug/disassembler.cpp` (one for RV64+RVC, one for ARM64), eliminating repeated `cs_open`/`cs_close` cycles under `--dump-asm` with zero lock contention under SMP.

---

## 2. Verification Criteria

- `clang-format --dry-run --Werror` clean on all added and modified files.
- New unit tests covering:
  - `TbCache`: `patch_owner_table_` zero-leak tombstone recycling across repeated `InvalidatePhysPage` / `FlushVaddrCache` cycles, exact `TbCount()` across multi-VA alias eviction in either order, $O(1)$ detach correctness for `incoming_patches_`/`page_tbs_`/`straddle_tbs_`, and `ClassifyChain` cases.
  - `Arm64Backend`: spilled-`vaddr` `GUEST_LOAD`/`GUEST_STORE` single-reload fast path (including `kInvalidTlbTag`, valid page hit, high-canonical VA `0xFFFF_FFFF_FFFF_Fxxx` miss, and page-alias miss), `LiveNzcv` default-clear / whitelist preservation, and `Disassembler` repeated calls + multi-threaded safety.
- Release (`build/`) and ASan+UBSan (`build-asan/`): 0 warnings, 100% unit tests pass.
- Fast system suite: 430/430 pass; full SMP xv6 (`test_xv6_smp.py`): 1/1 pass.
- Fresh `pro` whole-branch code review returns `APPROVED`.
