# Tier 1 — Track 2: Frontend & IR Architectural Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate Frontend & IR architectural rot through table-driven `IrOp` metadata, `IrOp::EXIT_TRAP`, strict-SSA path-sensitive verification, shared `TbSpecFlags` + explicit `pcrel` offsets, side-effect-free 4B `Mmu::FetchNoTrap`, 32-bucket `DecodeRv32`, deduplicated FP lowering/helpers, and a simplified SSA `IrOptimizer`.

**Architecture:** Seven self-contained refactoring tasks layered bottom-up from `src/ir/ir_op.hpp` through verifier, `TbSpecFlags`/translator, MMU fetch, decoder, FP translators/helpers, and optimizer—keeping every commit independently compilable and green on the full unit/diff suite.

**Tech Stack:** C++20, CMake + Ninja + vcpkg, GoogleTest, AsmJit ARM64, Berkeley SoftFloat-3.

**Spec:** `docs/superpowers/specs/2026-12-06-tier1-track2-frontend-ir-design.md`

## Global Constraints

- Execute directly on `main` (per user instruction); do not switch branches.
- Zero C++ exceptions in `src/`; zero warnings under `-Wall -Wextra -Wpedantic`.
- Strict code style: `clang-format` clean, logical blank lines between blocks, detailed comments explaining invariants.
- Full verification gate at end: `ctest` (default + `asan-ubsan`), `riscv-tests`, `test_gdb_stub.py`, `test_linux_boot.py`, `test_xv6_smp.py`, and fresh whole-branch code review.

## Review Focus

- `ForEachIrUse` must handle `CALL_HELPER` with `helper_argc > 4` defensively (clamped to `4`) and visit `src1`/`src2` strictly according to `IrOpDesc::num_srcs`.
- Path-sensitive `VerifyIr` must handle multiple `BRANCH_COND` edges converging onto the same target instruction (taking the intersection of `defined` sets across all incoming paths, including fallthrough from the previous instruction iff it is not a terminator).
- `IrBuilder::EmitExitDirect` in `pcrel` mode must correctly handle signed negative cross-page deltas (e.g., jumping backward from `0x1000_2000` to `0x1000_1000` -> signed `-0x1000`, stored in `uint64_t imm` as two's complement) so `pc_page_base + imm` wraps identically in 64-bit unsigned arithmetic.
- Single 4-byte `Mmu::FetchNoTrap` fast path at `(pc & kPageMask) <= 0xFFC` must still fall back to 2-byte fetch if a compressed 16-bit instruction sits at the exact last 2 bytes of a non-page-aligned DRAM end in synthetic unit tests (e.g. `near_end = kDramBase + kDramSize - 2`).
- `CallHelperEffect::PRESERVES_GPR` must ONLY be set on helpers guaranteed never to read/write `cpu.gpr` (`fp_arith`, `fp_fma`, `fp_cmp`, `fp_cvt`, `fp_mark_dirty`), and must still flush dirty GPRs before the call (for precise mid-TB trap/debugger state) while preserving the read-only GPR cache afterward.

---

### Task 1: Table-Driven `IrOp` Metadata & Unified `ForEachIrUse`

**Files:**
- Modify: `src/ir/ir_op.hpp:59-325`
- Modify: `src/ir/ir_block.hpp:1-71`
- Modify: `src/jit/reg_alloc.cpp:24-95`
- Modify: `src/jit/arm64/arm64_backend.cpp:195-240`
- Test: `tests/unit/test_ir.cpp`

**Interfaces:**
- Produces: `IrOp::COUNT`, `IrOpDstKind`, `IrOpFlags`, `IrOpDesc`, `GetIrOpDesc(IrOp)`, `IrOpIsSext32(IrOp)`, `CallHelperEffect`, and `ForEachIrUse(const IrInst&, Fn&&)` in `src/ir/ir_block.hpp`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_ir.cpp`**

Add `IrTest.OpTableMetadataAndForEachIrUseCoverAllOpcodes`: assert `static_cast<size_t>(IrOp::COUNT) == 43` (before Task 2 adds `EXIT_TRAP`), every `op` in `[0, COUNT)` has `IsValidIrOp(op) == true`, non-empty `IrOpName(op)`, `GetIrOpDesc(op).num_srcs <= 2`, `IrOpIsSext32(IrOp::ADD_W) == true`, `IrOpIsSext32(IrOp::ADD) == false`, and `ForEachIrUse` visits exact expected operands for 0-src (`FENCE`, `CONST_I64`), 1-src (`MOV`, `GUEST_LOAD`), 2-src (`ADD`, `BRANCH_COND`), and `CALL_HELPER`.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compilation failure (`IrOp::COUNT`, `GetIrOpDesc`, `ForEachIrUse` undefined).

- [ ] **Step 3: Implement `kIrOpTable`, `GetIrOpDesc`, `CallHelperEffect`, and `ForEachIrUse`; deduplicate `reg_alloc.cpp` and `arm64_backend.cpp`**

- `src/ir/ir_op.hpp`: Add `COUNT` at end of `enum class IrOp`, define `IrOpDstKind`, `IrOpFlags`, `IrOpDesc`, `CallHelperEffect`, and `constexpr std::array<IrOpDesc, static_cast<size_t>(IrOp::COUNT)> kIrOpTable`. Derive `IrOpName`, `IsValidIrOp`, `IrOpIsBinaryAlu`, `IrOpIsUnaryAlu`, `IrOpIsSext32`, `IrOpRequiresDst`, `IrOpCanTrap`, `IrOpIsTerminator`, `IrOpIsGprBarrier`, and `IrOpHasSideEffects` directly from `kIrOpTable`!
- `src/ir/ir_block.hpp`: Update header operand invariants (adding `READ_FPR`/`WRITE_FPR`/`FENCE`) and add `template <typename Fn> inline void ForEachIrUse(const IrInst& inst, Fn&& fn)`.
- `src/jit/reg_alloc.cpp` & `src/jit/arm64/arm64_backend.cpp`: Replace local duplicated `ForEachUse` / operand `switch`es with `ForEachIrUse`.

- [ ] **Step 4: Run tests to verify pass and commit**

Run: `cmake --build build --target prism_unit_tests prism_diff_tests && ./build/prism_unit_tests --gtest_filter="Ir*:RegAlloc*:JitRuntime*" && ./build/prism_diff_tests`
Expected: PASS. Commit with `refactor(ir,jit): centralize IrOp metadata table and unify ForEachIrUse`.

---

### Task 2: `IrOp::EXIT_TRAP` Terminator + Strict-SSA Path-Sensitive `IrVerifier`

**Files:**
- Modify: `src/ir/ir_op.hpp`, `src/ir/ir_block.hpp`, `src/ir/ir_builder.hpp`, `src/ir/ir_builder.cpp`
- Modify: `src/ir/ir_printer.cpp`, `src/ir/ir_interpreter.cpp`, `src/ir/ir_optimizer.cpp`, `src/ir/ir_verifier.cpp`
- Modify: `src/jit/arm64/arm64_backend.cpp`
- Modify: `src/frontend/trans_context.hpp`
- Test: `tests/unit/test_ir.cpp`, `tests/unit/test_jit_runtime.cpp`

**Interfaces:**
- Produces: `IrOp::EXIT_TRAP`, `IrBuilder::EmitExitTrap(uint16_t insns_executed)`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_ir.cpp`**

1. Replace `IrTest.OptimizerHandlesNonSsaTempRedefinitionsSafely` with `IrTest.VerifierEnforcesStrictSsaPathSensitiveBranchDefsUniqueExitSlotsAndPcRelPage`:
   - Rejects duplicate `dst` def of the same `IrTemp` (`t0` defined twice).
   - Rejects use of a temp defined only between `BRANCH_COND` and its forward target (uninitialized along the taken branch path).
   - Accepts a temp defined *before* `BRANCH_COND` and used after the target.
   - Rejects two `EXIT_DIRECT` instructions sharing slot `0`.
   - Rejects `GUEST_LOAD` in a `pcrel` block whose `guest_pc` is on a different 4 KiB page than `start_pc`.
2. Add `IrTest.ExitTrapVerifiesPrintsOptimizesAndExecutes`: emit `CALL_HELPER(trap)` + `EmitExitTrap(2)`, verify `VerifyIr`, `PrintIr` contains `"exit_trap"`, `OptimizeIr` preserves it, and `Arm64Backend::Compile` emits `exit_patch_addrs[0] == nullptr` and `exit_patch_addrs[1] == nullptr` (zero dead patch slots!).

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compilation failure (`EXIT_TRAP` / `EmitExitTrap` undefined).

- [ ] **Step 3: Implement `IrOp::EXIT_TRAP`, update `EmitTrapExit`, and harden `VerifyIr`**

- Add `EXIT_TRAP` to `IrOp` (before `COUNT`) and `kIrOpTable` (`"exit_trap"`, `0` srcs, `NONE`, `TERMINATOR | GPR_BARRIER | SIDE_EFFECT`).
- `IrBuilder::EmitExitTrap(uint16_t insns_executed)`: emits `IrOp::EXIT_TRAP` with `insns_so_far = insns_executed`.
- `IrPrinter`: prints `"exit_trap insns={}\n"`.
- `RunIrBlock`: on `EXIT_TRAP`, if `!cpu.trap_pending`, advance `cpu.instret += inst.insns_so_far; cpu.next_pc = cpu.pc;` and return (when `helpers.trap` already set `trap_pending`, `CALL_HELPER` already exited!).
- `Arm64Backend`: on `EXIT_TRAP`, emit `EmitConsumeBudget` (only if reached when a synthetic helper didn't set `trap_pending`) + `JitExitReason::TRAP_PENDING` + `b(ctx.exit_epilogue_stub_label)` — NO patch slot, NO `direct_stub_labels`!
- `trans_context.hpp`: change `EmitTrapExit` to emit `ctx.ir.EmitExitTrap(ctx.insns_so_far)`.
- `src/ir/ir_verifier.cpp`:
  - Remove dead `if (block.temp_count > kInvalidTemp)` check.
  - Use `ForEachIrUse` for source checks.
  - Track `ever_defined` (for strict SSA duplicate-def rejection) AND per-instruction `path_defined` (intersecting `cur_defined` into `incoming_defined[target]` at `BRANCH_COND`, merging fallthrough from `i-1` iff `i-1` is not a terminator).
  - Track `exit_direct_slot_used[2]` to reject duplicate slots.
  - Validate `(inst.guest_pc & ~kPageMask) == (block.start_pc & ~kPageMask)` for `GUEST_LOAD`/`GUEST_STORE`/`CALL_HELPER` when `block.pcrel == true` (when `inst.guest_pc != 0`? Actually `Translator` always stamps `guest_pc` on the same page; verify for all `IrOpCanTrap` when `block.pcrel == true` — check existing `pcrel` tests to ensure every `IrOpCanTrap` stamps `guest_pc` on `start_pc`'s page!).

- [ ] **Step 4: Run tests to verify pass and commit**

Run: `cmake --build build --target prism_unit_tests prism_diff_tests && ./build/prism_unit_tests --gtest_filter="Ir*:Translator*:JitRuntime*:Chaining*" && ./build/prism_diff_tests`
Expected: PASS. Commit with `refactor(ir,frontend,jit): add EXIT_TRAP terminator and enforce strict-SSA path-sensitive VerifyIr`.

---

### Task 3: Shared `TbSpecFlags` Contract & Explicit Page-Relative `pcrel` Offsets

**Files:**
- Create: `src/core/tb_spec_flags.hpp`
- Modify: `src/frontend/translator.hpp`, `src/frontend/translator.cpp`
- Modify: `src/core/machine.cpp`, `src/core/runtime_helpers.cpp`
- Modify: `src/ir/ir_builder.cpp`, `src/ir/ir_printer.cpp`, `src/ir/ir_interpreter.cpp`, `src/jit/arm64/arm64_backend.cpp`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_ir.cpp`, `tests/unit/test_chaining.cpp`

**Interfaces:**
- Produces: `struct TbSpecFlags` (`Build`, `IsFrmInvalid`, `IsStraddlePc`, `ToRaw`, `FromRaw`) in `src/core/tb_spec_flags.hpp`; `IrBuilder::EmitExitDirect` stores signed delta from `start_pc & ~kPageMask` when `block_.pcrel == true`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_core.cpp` and `tests/unit/test_ir.cpp`**

1. `TbSpecFlagsTest.RoundTripAndFrmStraddlePredicates`: test `TbSpecFlags::ToRaw()`/`FromRaw()`, `IsFrmInvalid(fcsr)` for `frm = 0..7`, `IsStraddlePc(0x8000'0FFE)` vs `0x8000'0FFC`, and `TbSpecFlags::Build(...)`.
2. In `IrTest.ReadPcPageBaseVerifyPrintOptimizeCseAndRelocatedInterp` (plus negative backward cross-page jump test): verify `EXIT_DIRECT` in a `pcrel` block stores signed delta `0x2080` (and `-0x1000` for backward cross-page exit), `PrintIr` prints `rel=+0x2080` / `rel=-0x1000`, and relocated execution computes exact target VA.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compilation failure (`tb_spec_flags.hpp` does not exist yet).

- [ ] **Step 3: Implement `TbSpecFlags`, wire `Machine`/`Translator`/`runtime_helpers`, and convert `pcrel` `EXIT_DIRECT::imm` to explicit signed page delta**

- Create `src/core/tb_spec_flags.hpp` with clean bit layout matching existing `TbKey::flags` (`bit 0`: `satp_active`, `bits 2:1`: `fs_state`, `bit 3`: `frm_invalid`, `bit 4`: `pcrel`, `bit 5`: `straddle`).
- Update `machine.cpp` (`BuildTbFlags`, `GdbAdapter::WriteReg`, `ResolveTb`), `runtime_helpers.cpp` (`HelperCsr`), and `translator.cpp` (`TranslateBlock`) to use `TbSpecFlags`.
- Update `IrBuilder::EmitExitDirect`: if `block_.pcrel`, store `next_pc - (block_.start_pc & ~kPageMask)` into `inst.imm`.
- Update `IrPrinter`, `RunIrBlock`, and `Arm64Backend` (`EXIT_DIRECT` & `EmitOutOfLineStubs`) to use `inst.imm` directly as the signed delta from `pc_page_base` (`same_page = (inst.imm & ~kPageMask) == 0ULL`)! Note: `CompiledTb::exit_targets[slot]` in `Arm64Backend` should still record `(ctx.block.start_pc & ~kPageMask) + inst.imm` (or keep `exit_targets` consistent with `TbCache`/tests — check `test_chaining.cpp`!).

- [ ] **Step 4: Run tests to verify pass and commit**

Run: `cmake --build build --target prism_unit_tests prism_diff_tests && ./build/prism_unit_tests --gtest_filter="TbSpecFlags*:Ir*:Chaining*:Translator*:MachineElf*" && ./build/prism_diff_tests`
Expected: PASS. Commit with `refactor(core,ir,frontend): unify TbSpecFlags and store explicit signed deltas in pcrel EXIT_DIRECT`.

---

### Task 4: Side-Effect-Free `Mmu::FetchNoTrap` & Single 4B Non-Straddle Fetch Fast Path

**Files:**
- Modify: `src/mmu/mmu.hpp:60-95`, `src/mmu/mmu.cpp:395-505`
- Modify: `src/frontend/translator.hpp:50-62`, `src/frontend/translator.cpp:25-145`
- Test: `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_translator_tb.cpp`

**Interfaces:**
- Produces: `struct FetchResult { bool ok = false; uint64_t value = 0; TrapCause fault{}; }`, `FetchResult Mmu::FetchNoTrap(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size)`, and `Translator::TranslateBlock(const CpuState& cpu, ...)`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mmu_tlb.cpp`**

Add `MmuTlbTest.FetchNoTrapReturnsFaultWithoutMutatingCpuState`: call `mmu.FetchNoTrap(cpu, csrs, unmapped_addr, 4)` and on an X=0 Sv39 page; assert `!res.ok`, `res.fault.code` matches `INSTRUCTION_ACCESS_FAULT` / `INSTRUCTION_PAGE_FAULT`, AND `cpu.trap_pending == false` and `cpu.pending_trap.code == 0`. Also verify successful 2B and 4B fetches return exact bytes.

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compilation failure (`FetchNoTrap` / `FetchResult` undefined).

- [ ] **Step 3: Implement `Mmu::FetchNoTrap` and update `Translator::TranslateBlock` to `const CpuState&` + single 4B fast path**

- `src/mmu/mmu.{hpp,cpp}`: Factor `ReadMemCore(const CpuState&, const CsrBank&, uint64_t vaddr, uint8_t size, AccessType, uint64_t& out, TrapCause& fault_out)` so `FetchNoTrap` returns `FetchResult` without mutating `CpuState`, while `Load`/`Fetch` delegate to it and stamp `cpu.trap_pending`/`cpu.pending_trap` on failure.
- `src/frontend/translator.{hpp,cpp}`: Change `CpuState& cpu` -> `const CpuState& cpu`. When `(pc & kPageMask) <= kPageSize - 4ULL`, call `FetchNoTrap(..., pc, 4)`; if `!ok` (e.g., synthetic DRAM ending at `pc + 2`), retry `FetchNoTrap(..., pc, 2)` and only emit a fetch fault if the 2-byte parcel fails or if `(lo16 & 0x3U) == 0x3U` needs the upper 2 bytes. At `0xFFE`, keep exact 2B + 2B straddle logic!

- [ ] **Step 4: Run tests to verify pass and commit**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="MmuTlbTest.*:Translator*"`
Expected: PASS. Commit with `refactor(mmu,frontend): add side-effect-free Mmu::FetchNoTrap and single 4B non-straddle fetch`.

---

### Task 5: 32-Bucket Major-Opcode Dispatch in `DecodeRv32`

**Files:**
- Modify: `src/frontend/decode_table.cpp:150-198`
- Test: `tests/unit/test_decoder.cpp`

**Interfaces:**
- Preserves `DecodeRv32(uint32_t)` and `DecodeInstruction(uint32_t, const IsaConfig&)` signatures; replaces 160-entry linear scan with O(1) 32-bucket lookup by `(word >> 2) & 0x1FU`.

- [ ] **Step 1: Write equivalence & regression test in `tests/unit/test_decoder.cpp`**

Add `DecoderTest.MajorOpcodeBucketsMatchEveryTableEntryAndPriority`: iterate over all `kExtensionTables`, synthesize a canonical matching word for every entry (`entry.match`), verify `DecodeRv32` resolves every single entry to the exact same `RvOpcode`, and verify illegal words across all 32 major opcodes return `RvOpcode::ILLEGAL`.

- [ ] **Step 2: Run test (passes as baseline) and implement static `constexpr` 32-bucket index table in `src/frontend/decode_table.cpp`**

- Build a compile-time `constexpr MajorOpBuckets` struct (`std::array<const DecodeEntry*, 192> entries{}; std::array<uint16_t, 32> offsets{}; std::array<uint16_t, 32> counts{};`) asserting every entry in `kExtensionTables` has `(entry.mask & 0x7FU) == 0x7FU` (so its 5-bit major opcode `(entry.match >> 2) & 0x1FU` is fixed!) and preserving exact declaration order within each bucket.
- Update `DecodeRv32` to index directly into bucket `(word >> 2) & 0x1FU`!

- [ ] **Step 3: Run tests to verify pass and commit**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="DecoderTest.*:TranslatorExtTest.*"`
Expected: PASS. Commit with `perf(frontend): index DecodeRv32 by 32-bucket major opcode table`.

---

### Task 6: Deduplicate `trans_rvf.cpp`/`trans_rvd.cpp` & Templatize `fp_helpers.cpp`

**Files:**
- Create: `src/frontend/trans_fp_common.hpp`
- Modify: `src/frontend/trans_rvf.cpp`, `src/frontend/trans_rvd.cpp`
- Modify: `src/core/fp_helpers.cpp`
- Test: `tests/unit/test_translators.cpp`, `tests/unit/test_fp_helpers.cpp`, `tests/diff/test_ir_vs_jit.cpp`

**Interfaces:**
- Produces internal header `src/frontend/trans_fp_common.hpp` (`IsInvalidRm`, `EmitFpEffectiveAddr`, `FinishFprWrite`, `EmitFpArith`, `EmitFpFma`, `EmitFpCmp`, `EmitFpCvt`) passing `CallHelperEffect::PRESERVES_GPR` for pure SoftFloat FP calls.

- [ ] **Step 1: Add targeted test in `tests/unit/test_translators.cpp` verifying `imm == 0` address elision on `FLW`/`FLD` and `rd == 0` elision on `FMV.X.W`/`FMV.X.D`/`FEQ.S`/`FCVT.W.S`**

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="TranslatorExtTest.*"`
Expected: FAIL on `imm == 0` / `rd == 0` IR count assertions.

- [ ] **Step 3: Create `trans_fp_common.hpp`, refactor `trans_rvf.cpp`/`trans_rvd.cpp`, and templatize `fp_helpers.cpp` via `FpTraits<float>` / `FpTraits<double>`**

- `trans_fp_common.hpp`: centralize `IsInvalidRm`, `EmitFpEffectiveAddr` (returns `base` directly when `inst.imm == 0`), `FinishFprWrite`, `EmitFpArith`, `EmitFpFma`, `EmitFpCmp` (guard `if (inst.rd != 0)`), `EmitFpCvt` (guard `if (inst.rd != 0)` when `!dst_is_fpr`), tagging SoftFloat calls (`fp_arith`, `fp_fma`, `fp_cmp`, `fp_cvt`, `fp_mark_dirty`) with `CallHelperEffect::PRESERVES_GPR`.
- `fp_helpers.cpp`: replace duplicated F32/F64 `IsNan`/`IsSnan`/`IsFinite`/`IsNormal`/`IsNotNan`/`HostSqrt`/`HostFma`/`TryHardFloatArith`/`EvalFminMax`/`Classify` pairs with `FpTraits<float>` / `FpTraits<double>` template specializations while keeping identical NaN-boxing, canonical NaN, and IEEE-754 exception flag semantics!

- [ ] **Step 4: Run tests to verify pass and commit**

Run: `cmake --build build --target prism_unit_tests prism_diff_tests && ./build/prism_unit_tests --gtest_filter="FpHelpersTest.*:Translator*" && ./build/prism_diff_tests`
Expected: PASS. Commit with `refactor(frontend,runtime): deduplicate RV64F/D translators and templatize fp_helpers`.

---

### Task 7: Pure-SSA `IrOptimizer` Cleanup & `CallHelperEffect::PRESERVES_GPR`

**Files:**
- Modify: `src/ir/ir_optimizer.hpp`, `src/ir/ir_optimizer.cpp`
- Modify: `src/ir/ir_builder.hpp`, `src/ir/ir_builder.cpp` (overload/default `CallHelperEffect effect = CallHelperEffect::CLOBBER_ALL`)
- Modify: `src/jit/arm64/arm64_backend.cpp` (remove `def_count` non-SSA check in `AnalyzeArm64Folding`)
- Test: `tests/unit/test_ir.cpp`

**Interfaces:**
- Produces `IrBuilder::EmitCallHelper(..., CallHelperEffect effect = CallHelperEffect::CLOBBER_ALL)` (defaulting to `CLOBBER_ALL` so existing callers need zero changes).

- [ ] **Step 1: Write failing unit test in `tests/unit/test_ir.cpp`**

Add `IrTest.OptimizerPreservesGprCacheAcrossPreservesGprHelperAndTracksLoadSetCondExt`:
1. Emit `READ_GPR x5`, `CALL_HELPER(..., CallHelperEffect::PRESERVES_GPR)`, `READ_GPR x5`, `WRITE_GPR x6`; after `OptimizeIr`, assert only **1** `READ_GPR` remains (GPR cache survived the `PRESERVES_GPR` helper call!), while a `CLOBBER_ALL` helper still forces a reload (2 `READ_GPR`s).
2. Emit `GUEST_LOAD(I32)` -> `SEXT32` and `SET_COND` -> `ZEXT32`; assert `OptimizeIr` eliminates the redundant `SEXT32`/`ZEXT32`!

- [ ] **Step 2: Run test to verify failure**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="IrTest.OptimizerPreservesGprCache*"`
Expected: FAIL (currently `CALL_HELPER` invalidates GPR cache and `GUEST_LOAD`/`SET_COND` do not mark `is_sext32`/`is_zext32`).

- [ ] **Step 3: Refactor `IrOptimizer` and remove `def_count` from `Arm64Backend::AnalyzeArm64Folding`**

- Remove `CountTempDefs` and `IrOptScratch::def_count`; simplify `FoldAndSimplifyPass` and `EliminateDeadCodeAndCompactTemps` under strict SSA invariant.
- Unify GPR and FPR cache state in `CoalesceGprsAndInsertBarriers` via a clean local `RegCacheBank` struct (`FlushReg`, `FlushDirty`, `Invalidate`, `Read`, `Write`).
- On `IrOp::CALL_HELPER`: always `flush_dirty()` before call; if `inst.subop == static_cast<uint8_t>(CallHelperEffect::PRESERVES_GPR)`, invalidate ONLY `fpr_bank` (keeping `gpr_bank` read cache warm!), else invalidate both banks + `cached_pc_page_base` (actually `cpu.pc_page_base` is TB-constant so only invalidate on `BRANCH_COND`).
- Track `is_sext32` via `IrOpIsSext32(inst.op)` + `GUEST_LOAD(I8/I16/I32)` + `SET_COND`; track `is_zext32` via `ZEXT32` + `GUEST_LOAD(U8/U16/U32)` + `SET_COND`.
- Remove `def_count` scan from `AnalyzeArm64Folding` in `src/jit/arm64/arm64_backend.cpp`.

- [ ] **Step 4: Run full verification suite and commit**

Run:
1. `clang-format --dry-run --Werror` on all modified files.
2. `cmake --build build && ctest --test-dir build --output-on-failure -j8`
3. `cmake --build --preset asan-ubsan && ctest --preset asan-ubsan -j8`
4. `RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/pytest tests/system/test_riscv_tests.py tests/system/test_gdb_stub.py tests/system/test_linux_boot.py -n auto -q`
5. `XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/pytest tests/system/test_xv6_smp.py -v`
6. Dispatch fresh whole-branch code reviewer (`pro` model) on `base..HEAD`.
