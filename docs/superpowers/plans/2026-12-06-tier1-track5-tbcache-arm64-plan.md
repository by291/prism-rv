# Tier 1 Track 5 Implementation Plan

> **Execution Mode:** Native inline execution directly on `main`, one atomic commit per task, strict TDD, `.clang-format` + logical blank lines + detailed explanatory comments.

## Task 1: Harden `TbCache` (`patch_owner_table_` Tombstones, Exact `TbCount`, $O(1)$ Detach, `ClassifyChain`)
- Upgrade `PatchOwnerSlot` to 3-state open addressing with tombstones, `ErasePatchOwner`, and `PatchOwnerCount()`.
- Introduce `TbRecord` inside `TbCache` (`page0_idx`, `page1_idx`, `straddle_idx`) and `PatchedEdge::incoming_idx` for strict $O(1)$ swap-and-pop in `DetachIncomingPatch`, `DetachTbFromPage`, and `DetachStraddle`.
- Track `live_tb_count_` explicitly for exact `TbCount()` under multi-VA non-`pcrel` aliasing.
- Add `TbCache::ChainKind` / `TbCache::ClassifyChain` and switch both `TbCache::Chain` and `JitExecutionEngine::RunSlice` to call it.
- Add targeted unit tests in `tests/unit/test_chaining.cpp`.
- Verify & commit.

## Task 2: Split `Arm64Backend` into 4 Focused Units + `arm64_emitter.hpp`
- Extract `src/jit/arm64/arm64_emitter.hpp`, `src/jit/arm64/arm64_folding.cpp`, `src/jit/arm64/arm64_lower.cpp`, `src/jit/arm64/arm64_stubs.cpp`, keeping `src/jit/arm64/arm64_backend.cpp` slim (`CompileScratch`, `Compile`, `PatchDirectJump`).
- Update `CMakeLists.txt` (`prism_jit`).
- Verify pure structural split builds and passes all tests before hardening edits, then commit.

## Task 3: Harden `Arm64Backend` (`LiveNzcv` Whitelist, `x21` Debug Assert, Spilled SoftTLB Single-Reload, Dead Stub Cleanup) & Remove `used_callee_saved_mask`
- Replace opt-out `LiveNzcv` clearing in `arm64_lower.cpp` with `IrOpPreservesArm64Nzcv` whitelist + automatic default-clear.
- Add `#ifndef NDEBUG` `x21 == cpu->tlb_ptr` invariant check in `EmitHelperBlrAndTrapCheck`.
- Refactor `EmitSoftTlbFastPath` to return explicit `SoftTlbFastRegs` and avoid clobbering spilled `x28` (eliminating double stack reload).
- Add `zero_unused` flag to `EmitMoveArgsToCAbi` to remove redundant `movz` in `EmitOutOfLineStubs`.
- Remove unused `RegAllocResult::used_callee_saved_mask` from `src/jit/reg_alloc.{hpp,cpp}` and update `tests/unit/test_reg_alloc.cpp`.
- Add unit tests in `tests/unit/test_jit_runtime.cpp` covering spilled-`vaddr` SoftTLB hit/miss/high-VA edge cases and `LiveNzcv` behavior.
- Verify & commit.

## Task 4: Reuse `thread_local` Capstone Handles in `Disassembler`
- Cache `thread_local` RAII Capstone handles per `(arch, mode)` inside `src/debug/disassembler.cpp`.
- Add unit test in `tests/unit/test_jit_runtime.cpp` (or `test_ir_vs_jit.cpp`) exercising repeated and concurrent `DisassembleRv64` / `DisassembleArm64` calls.
- Verify & commit.

## Task 5: Full Verification & Fresh `pro` Whole-Branch Review
- Run `clang-format --dry-run --Werror`, Release CTest, ASan+UBSan CTest, 430 fast system tests, and `test_xv6_smp.py`.
- Dispatch fresh `pro` whole-branch reviewer across all Track 5 commits.
- Report results and STOP awaiting user confirmation.
