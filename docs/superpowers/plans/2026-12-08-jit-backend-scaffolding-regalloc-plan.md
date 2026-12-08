# Shared ARM64 / x86_64 JIT Scaffolding, `RegAlloc` Fixes, & Lowering Hygiene Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deduplicate ARM64 and x86_64 JIT backend scaffolding (`jit_abi_offsets.hpp`, `trampoline_common.{hpp,cpp}`, `c_abi_moves.hpp`, `folding.{hpp,cpp}`), cache host CPU features, fix 4 concrete `RegAlloc` defects (phantom `SHL+ADD` liveness, shared shift-constant spurious `RCX` clobbers, `!crosses_call` callee-saved eviction, and x86_64 commutative `src2` coalescing), replace x86_64 TB-body `push/pop rax` with baseline SSE2 `movq xmm0, rax`, and split monolithic `EmitInstBody` into 5 clean domain helpers per backend.

**Architecture:**
- **`src/jit/jit_abi_offsets.hpp`:** Single source of truth for all 15 `CpuState` + 3 `SoftTlbEntry` `offsetof` constants, complete alignment (`% 8 == 0` on all 13 8-byte fields) and ARM64 immediate-range (`+ 8 <= 4096`, `<= 4095` on 2 `bool` fields) `static_assert`s, and `MakeJitAsmError(...)`.
- **`src/jit/jit_trampoline.hpp` + `src/jit/trampoline_common.{hpp,cpp}`:** AsmJit-free frame constants on `JitTrampoline` (`kDefaultSpillFrameBytes = 512`, `kMaxDynamicSpillFrameBytes = 32768`), single 32 KiB `NullTlbFallback()`, and shared `FinalizeTrampolineMemory(...)` used by both `arm64/trampoline.cpp` and `x86_64/trampoline.cpp`.
- **`src/jit/c_abi_moves.hpp`:** Shared 3-phase parallel-move & cycle-breaking template `ResolveCAbiMoves(...)` used by both `arm64_stubs.cpp` and `x86_64_stubs.cpp`.
- **`src/jit/folding.{hpp,cpp}`:** Unified `FoldSlot`, `ShiftedAddFusion`, `FoldingPlan`, and parameterized `AnalyzeFolding(block, policy, plan)` shared by thin arch policies in `arm64_folding.cpp` and `x86_64_folding.cpp`.
- **`src/jit/reg_alloc.{hpp,cpp}` & `src/jit/target_reg_info.hpp`:** Lightweight `RegAllocHints` + shared `ForEachEffectiveUse` (used in `BuildLiveIntervals`, `early_clobber_dst`, and `VerifyAllocationInvariants`), two-tier caller-saved-first victim preference in `FindEvictionVictim`, and `commutative_2addr` for the exact 8 x86_64 ops (`ADD`, `MUL`, `AND`, `OR`, `XOR`, `ADD_W`, `MUL_W`, `XNOR`).
- **`src/jit/{arm64,x86_64}/*_lower.cpp`:** Replace `push/pop rax` with `movq xmm0, rax` / `movq rax, xmm0` in `EmitX86Cpop` and `EmitX86Clmul`, and split `EmitInstBody` into 5 static domain helpers in each lowerer file.

**Tech Stack:** C++20, CMake + Ninja + `vcpkg`, AsmJit (ARM64 + x86_64), GoogleTest, `clang-format`, macOS ARM64 & Linux ARM64/x86_64, ASan/UBSan & TSan.

**Spec:** `docs/superpowers/specs/2026-12-08-jit-backend-scaffolding-regalloc-design.md`

---

## Global Constraints

1. **Zero intermediate broken commits:** Every task commit (Tasks 1–4) MUST compile with `-Wall -Wextra -Wpedantic -Werror` (`-DPRISM_WARNINGS_AS_ERRORS=ON`) and pass the full CTest suite.
2. **x86_64 static verification discipline:** This host is macOS ARM64 (so `src/jit/x86_64/*.cpp` is not compiled locally, while `MakeX86_64TargetRegInfo()` in `test_reg_alloc.cpp` DOES compile and run locally!). Every single edit to `src/jit/x86_64/*` MUST be carefully checked line-by-line for headers, types, AsmJit overloads, namespaces, and formatting so Linux x86_64 CI builds with zero warnings on the first push.
3. **Code style & readability:**
   - Strictly match `.clang-format` (`clang-format --dry-run --Werror` on every modified/created file).
   - Use **logical blank lines** separating distinct logical blocks.
   - Write **detailed comments** explaining ABI invariants, liveness/clobber rules, and arch-specific nuances.
4. **Build & test execution note:** `VCPKG_ROOT` (`/Users/by291/vcpkg`) and loopback tests require running `cmake` and `ctest --timeout 120` with `BypassSandbox: true`. Always pass `--timeout 120` to `ctest`.
5. **Commit hygiene:** One clean, logically grouped Conventional Commit per task (4 implementation commits total). Never use `phase*` or `track*` labels in commit messages or code comments.

## Review Focus

- **Task 1 (ABI offsets, trampoline finalizer, C-ABI moves, cached CPU caps):** All 13 64-bit `CpuState` fields asserted `% 8 == 0 && + 8 <= 4096` + 2 `bool` fields `<= 4095`; `jit_abi_offsets.hpp` includes `"jit/tb_types.hpp"` (not `"jit/tb_cache.hpp"`); public `arm64/trampoline.hpp` and `x86_64/trampoline.hpp` stay AsmJit-free (constants on `JitTrampoline`); single `NullTlbFallback()` in `trampoline_common.cpp`; `ResolveCAbiMoves` pins `CpuState*` LAST; cached `has_pmull` / `X86_64BitmanipCaps` stored inside `CompileScratch` Pimpl (zero emitter headers in `x86_64_backend.hpp`); explicit `Environment(Arch::kAArch64)` on ARM64.
- **Task 2 (Unified `folding.{hpp,cpp}`):** `FoldSlot`, `ShiftedAddFusion`, `FoldingPlan` moved to `src/jit/folding.hpp` (AsmJit-free) and imported into `arm64_detail`/`x86_64_detail`; `AnalyzeFolding` shares Pass 1, Pass 2a, Pass 2b (`SHL+ADD`), and Pass 3 (`use_count[t] > 0U` consistent on both arches); zero per-TB heap allocations; exact arch immediate predicates preserved in `arm64_folding.cpp` and `x86_64_folding.cpp`.
- **Task 3 (`RegAlloc` 4 fixes):** Exact `AllocateRegisters` overloads (`void` canonical zero-alloc with `RegAllocHints` + `out_result`, returning `RegAllocHints` overload with no default arg, exact legacy `const std::vector<uint8_t>*` overloads); shared `ForEachEffectiveUse` used in `BuildLiveIntervals`, `early_clobber_dst`, and `VerifyAllocationInvariants`; `SHL+ADD` leaves `t_s` `IsUnused()` and extends `t_x` to `i+1`; `fold_slot[i] == SRC2` skips shift `RCX` clobber and `fixed_src2`; `FindEvictionVictim` prefers eligible `caller_saved` before `callee_saved` when `!require_callee_pool` while keeping farthest-end ordering inside each pool; `commutative_2addr` set ONLY on the exact 8 x86_64 ops (`ADD`, `MUL`, `AND`, `OR`, `XOR`, `ADD_W`, `MUL_W`, `XNOR`, NOT `MIN`/`MAX`); `try_tie_operand` queries `s.temp_to_interval[cand]` & `s.assignments[cand_iv_idx]` and checks pool legality; both `Arm64Backend` and `X86_64Backend` pass `RegAllocHints::FromFoldingPlan(s.folding)`.
- **Task 4 (x86_64 `xmm0` & `EmitInstBody` split):** Zero `push`/`pop` remaining in `x86_64_lower.cpp` (`EmitX86Cpop` and `EmitX86Clmul` use `movq xmm0, rax` / `movq rax, xmm0`); 5 clean domain helpers inside `arm64_lower.cpp` and `x86_64_lower.cpp` with zero behavioral drift (every `IrOp` case preserved verbatim, including `EmitInst` live-flags invalidation & whitelist tracking!).

---

## Task 1: Share ABI Offsets, Trampoline Finalizer, C-ABI Move Resolver, & Cached Host CPU Caps

**Files:**
- Create: `src/jit/jit_abi_offsets.hpp`
- Create: `src/jit/trampoline_common.hpp`
- Create: `src/jit/trampoline_common.cpp`
- Create: `src/jit/c_abi_moves.hpp`
- Modify: `src/jit/jit_trampoline.hpp` (add AsmJit-free `kDefaultSpillFrameBytes = 512` and `kMaxDynamicSpillFrameBytes = 32768`)
- Modify: `src/jit/arm64/arm64_emitter.hpp` (use `jit_abi_offsets.hpp`, delete duplicated offsets/asserts/`MakeAsmError`)
- Modify: `src/jit/x86_64/x86_64_emitter.hpp` (use `jit_abi_offsets.hpp`, delete duplicated offsets/asserts/`MakeAsmError`)
- Modify: `src/jit/arm64/trampoline.hpp` & `src/jit/arm64/trampoline.cpp` (forward constants to `JitTrampoline`, use `jit_abi_offsets.hpp`, `trampoline_common.hpp`, and explicit `Environment(Arch::kAArch64)`)
- Modify: `src/jit/x86_64/trampoline.hpp` & `src/jit/x86_64/trampoline.cpp` (forward constants to `JitTrampoline`, use `jit_abi_offsets.hpp` and `trampoline_common.hpp`)
- Modify: `src/jit/arm64/arm64_stubs.cpp` (replace `EmitMoveArgsToCAbi` body with `ResolveCAbiMoves`)
- Modify: `src/jit/x86_64/x86_64_stubs.cpp` (replace `EmitMoveArgsToCAbi` body with `ResolveCAbiMoves`)
- Modify: `src/jit/arm64/arm64_backend.cpp` (cache `has_pmull` in `CompileScratch` ctor; use `Environment(Arch::kAArch64)`)
- Modify: `src/jit/x86_64/x86_64_backend.cpp` (cache `X86_64BitmanipCaps host_caps` in `CompileScratch` ctor — do NOT touch `x86_64_backend.hpp`!)
- Modify: `CMakeLists.txt` (add `src/jit/trampoline_common.cpp` to common `prism_jit` sources)

**Steps:**

- [ ] **Step 1: Create `src/jit/jit_abi_offsets.hpp`, update `src/jit/jit_trampoline.hpp`, and create `src/jit/trampoline_common.{hpp,cpp}`**
  - In `src/jit/jit_abi_offsets.hpp` (`namespace prism::jit_abi`):
    - Include `"core/cpu_state.hpp"`, `"core/status.hpp"`, `"jit/tb_types.hpp"`, `"mmu/soft_tlb.hpp"`, `<asmjit/core.h>`, `<cstddef>`, `<cstdint>`.
    - Declare all 15 `CpuState` `offsetof` constants and 3 `SoftTlbEntry` `offsetof` constants.
    - Add full `static_assert`s:
      - `sizeof(SoftTlbEntry) == 32 && SoftTlb::kSize == 1024`
      - `sizeof(JumpCacheEntry) == 16 && kJumpCacheSize == 2048 && offsetof(JumpCacheEntry, vaddr) == 0 && offsetof(JumpCacheEntry, tb_entry) == 8`
      - `offsetof(CpuState, gpr) == 0`
      - `% 8 == 0 && + 8 <= 4096` on all **13** 8-byte fields (`kPcOffset`, `kExecBudgetOffset`, `kSliceStartBudgetOffset`, `kInstretOffset`, `kTlbPtrOffset`, `kJumpCachePtrOffset`, `kExitReasonOffset`, `kExitSlotAddrOffset`, `kNextPcOffset`, `kPcPageBaseOffset`, `kTlbHitsOffset`, `kIndirectCacheHitsOffset`, `kFprOffset`) plus `kFprOffset + static_cast<int32_t>(kNumFprs) * 8 <= 4096`.
      - `<= 4095` on the 2 `bool` fields (`kReservationValidOffset`, `kTrapPendingOffset`).
    - Define `inline Status MakeJitAsmError(const char* component, asmjit::Error err, const char* op)`.
  - In `src/jit/jit_trampoline.hpp`: add `static constexpr uint32_t kDefaultSpillFrameBytes = 512;` and `static constexpr uint32_t kMaxDynamicSpillFrameBytes = 32768;` on `JitTrampoline` (AsmJit-free).
  - In `src/jit/trampoline_common.{hpp,cpp}` (`namespace prism::jit_trampoline_detail`):
    - Define `kTrampolineAllocHintBytes = 4096`, `NullTlbFallback()` (single 32 KiB `alignas(32)` static `std::array<SoftTlbEntry, SoftTlb::kSize>` in `.cpp`), `struct FinalizedTrampoline`, and `FinalizeTrampolineMemory(asmjit::CodeHolder&, const asmjit::Label& enter_label, const asmjit::Label& exit_label, const char* component)`.
  - Add `src/jit/trampoline_common.cpp` to `prism_jit` in `CMakeLists.txt`.

- [ ] **Step 2: Create `src/jit/c_abi_moves.hpp`**
  - Define `CAbiMoveSpec` and `ResolveCAbiMoves(...)` in `namespace prism` (3-phase parallel move resolver with cycle breaking via `spec.cycle_scratch`, spill loads, optional unused-arg zeroing, and pinning `CpuState*` LAST via `emit_mov(spec.cpu_arg_reg, spec.cpu_base_reg, "mov c-abi cpu")`).

- [ ] **Step 3: Wire both ARM64 and x86_64 emitters, trampolines, stubs, and backends**
  - Update `arm64_emitter.hpp` and `x86_64_emitter.hpp` to include `"jit/jit_abi_offsets.hpp"`, import `using namespace prism::jit_abi;`, and wrap `MakeAsmError(err, op)` as a 1-line forward to `MakeJitAsmError("Arm64Backend" / "X86_64Backend", err, op)`.
  - Update `arm64/trampoline.{hpp,cpp}` and `x86_64/trampoline.{hpp,cpp}` to forward `kSpillFrameBytes`/`kMaxDynamicSpillFrameBytes` to `JitTrampoline::...`, delete local `NullTlbFallback()` and finalization boilerplate, call `FinalizeTrampolineMemory(...)` + `NullTlbFallback()`, and switch `arm64/trampoline.cpp` to `asmjit::Environment(asmjit::Arch::kAArch64)`.
  - Update `arm64_stubs.cpp` and `x86_64_stubs.cpp` to delegate `EmitMoveArgsToCAbi` to `ResolveCAbiMoves(...)` with arch `CAbiMoveSpec` (`{1,2,3,4}, 16, 0, 19` on ARM64; `{6,2,1,8}, 10, 7, 12` on x86_64).
  - Update `arm64_backend.cpp` (`CompileScratch::has_pmull` cached in ctor + `Environment(Arch::kAArch64)`) and `x86_64_backend.cpp` (`CompileScratch::host_caps` cached in ctor; leave `x86_64_backend.hpp` untouched).

- [ ] **Step 4: Format-check, build, verify across `default`, `asan-ubsan`, and `tsan`, and commit**
  - Run `clang-format --dry-run --Werror` on all touched/created files.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run full `default`, `asan-ubsan`, and `tsan` CTest suites (`BypassSandbox: true`, `--timeout 120`).
  - Commit ONLY Task 1 files with exact message:
    ```bash
    git commit -m "refactor(jit): share ABI offsets, trampoline finalizer, and C-ABI move resolver"
    ```

---

## Task 2: Unify Immediate Folding & Shifted-Add Fusion (`src/jit/folding.{hpp,cpp}`)

**Files:**
- Create: `src/jit/folding.hpp`
- Create: `src/jit/folding.cpp`
- Modify: `src/jit/arm64/arm64_emitter.hpp` (include `"jit/folding.hpp"`, import `FoldSlot`/`ShiftedAddFusion`/`FoldingPlan` into `arm64_detail`, remove duplicate definitions)
- Modify: `src/jit/x86_64/x86_64_emitter.hpp` (include `"jit/folding.hpp"`, import `FoldSlot`/`ShiftedAddFusion`/`FoldingPlan` into `x86_64_detail`, remove duplicate definitions)
- Modify: `src/jit/arm64/arm64_folding.cpp` (shrink to ARM64 immediate-encodability policy + `AnalyzeFolding` call)
- Modify: `src/jit/x86_64/x86_64_folding.cpp` (shrink to x86_64 immediate-encodability policy + `AnalyzeFolding` call)
- Modify: `CMakeLists.txt` (add `src/jit/folding.cpp` to common `prism_jit` sources)

**Steps:**

- [ ] **Step 1: Create `src/jit/folding.hpp` and `src/jit/folding.cpp`**
  - Keep `src/jit/folding.hpp` strictly AsmJit-free (depends only on `<cstdint>`, `<vector>`, `"ir/ir_block.hpp"`, `"ir/ir_op.hpp"`).
  - Define `enum class FoldSlot : uint8_t { NONE = 0, SRC1 = 1, SRC2 = 2 }`, `struct ShiftedAddFusion`, `struct FoldingPlan`, `struct FoldingPolicy`, and `void AnalyzeFolding(const IrBlock& block, const FoldingPolicy& policy, FoldingPlan& plan)`.
  - Implement Pass 1 (const capture, `ForEachIrUse` `use_count`, `BRANCH_COND` `is_branch_target`), Pass 2a (`policy.select_imm_fold`), Pass 2b (`SHL(x, 1..3) + ADD` fusion), and Pass 3 (`elided_temps[t] = (is_const[t] && use_count[t] > 0U && folded_use_count[t] == use_count[t])`, consistent across both arches) in `src/jit/folding.cpp` with zero steady-state heap allocations (reusing `plan`'s vectors via `.assign(...)`).
  - Add `src/jit/folding.cpp` to `prism_jit` in `CMakeLists.txt`.

- [ ] **Step 2: Shrink `arm64_emitter.hpp`, `x86_64_emitter.hpp`, `arm64_folding.cpp`, and `x86_64_folding.cpp`**
  - Replace duplicated `FoldSlot` / `ShiftedAddFusion` / `FoldingPlan` structs in `arm64_emitter.hpp` and `x86_64_emitter.hpp` with `#include "jit/folding.hpp"` + `using prism::FoldSlot; using prism::ShiftedAddFusion; using prism::FoldingPlan;`.
  - Refactor `arm64_folding.cpp` (`AnalyzeArm64Folding`) to supply only `SelectArm64ImmFold` (preserving exact `IsArm64LogicalImm64`, `CanFoldAddSub64/32`, `CanFoldCmp64`, `ADD`/`SUB`/`AND`/`OR`/`XOR`/`SHL`/`SHR_U`/`SHR_S`/`ROL`/`ROR`/`ADD_W`/`SUB_W`/`SHL_W`/`SHR_UW`/`SHR_SW`/`ROL_W`/`ROR_W`/`SET_COND`/`BRANCH_COND` behavior).
  - Refactor `x86_64_folding.cpp` (`AnalyzeX86_64Folding`) to supply only `SelectX86_64ImmFold` (preserving exact `IsX86_64Imm32`, any-32-bit `ADD_W`/`SUB_W`, `0`-first preference on `SET_COND`/`BRANCH_COND`, and all 10 shift/rotate ops).

- [ ] **Step 3: Format-check, build, verify across `default`, `asan-ubsan`, and `tsan`, and commit**
  - Run `clang-format --dry-run --Werror` on all touched/created files.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run full `default`, `asan-ubsan`, and `tsan` CTest suites (`BypassSandbox: true`, `--timeout 120`).
  - Commit ONLY Task 2 files with exact message:
    ```bash
    git commit -m "refactor(jit): unify immediate folding and shifted-add fusion across backends"
    ```

---

## Task 3: Fix `RegAlloc` Fused Liveness, Spurious `RCX` Clobbers, Callee-Saved Spills, & `src2` Coalescing

**Files:**
- Modify: `src/jit/target_reg_info.hpp` (add `bool commutative_2addr = false;` to `OpRegConstraint`; set `true` on exact 8 x86_64 ops: `ADD`, `MUL`, `AND`, `OR`, `XOR`, `ADD_W`, `MUL_W`, `XNOR`)
- Modify: `src/jit/reg_alloc.hpp` (add `RegAllocHints`, `ForEachEffectiveUse`, canonical `AllocateRegisters(..., const RegAllocHints&, ...)`, returning `RegAllocHints` overload, and preserve exact legacy `const std::vector<uint8_t>* elided_temps` overloads)
- Modify: `src/jit/reg_alloc.cpp` (implement all 4 fixes cleanly)
- Modify: `src/jit/arm64/arm64_backend.cpp` (pass `RegAllocHints::FromFoldingPlan(s.folding)` to `AllocateRegisters`)
- Modify: `src/jit/x86_64/x86_64_backend.cpp` (pass `RegAllocHints::FromFoldingPlan(s.folding)` to `AllocateRegisters`)
- Modify: `tests/unit/test_reg_alloc.cpp` (extend `VerifyAllocationInvariants` with optional `const RegAllocHints* hints = nullptr` using `ForEachEffectiveUse`, and add 4 targeted tests covering both ARM64 & x86_64 `TargetRegInfo`)

**Steps:**

- [ ] **Step 1: Add `RegAllocHints`, `ForEachEffectiveUse`, `commutative_2addr`, and TDD RED unit tests**
  - In `src/jit/target_reg_info.hpp`: add `bool commutative_2addr = false;` to `OpRegConstraint`, and in `MakeX86_64TargetRegInfo()` set `commutative_2addr = true` ONLY on `ADD`, `MUL`, `AND`, `OR`, `XOR`, `ADD_W`, `MUL_W`, `XNOR` (explicitly NOT `MIN`, `MIN_U`, `MAX`, `MAX_U`).
  - In `src/jit/reg_alloc.hpp`: include `<span>` and `"jit/folding.hpp"`; declare `RegAllocHints` (`FromFoldingPlan`), inline `ForEachEffectiveUse(inst, idx, hints, fn)`, and all 4 exact `AllocateRegisters` overloads.
  - In `tests/unit/test_reg_alloc.cpp`:
    - Extend `VerifyAllocationInvariants` with an optional `const RegAllocHints* hints = nullptr` overload (keeping legacy `const std::vector<uint8_t>* elided_temps = nullptr` working) using `ForEachEffectiveUse` and `fold_slot[i] == FoldSlot::SRC2` shift-clobber skipping.
    - Add 4 targeted tests (running directly on macOS ARM64 against BOTH `MakeArm64TargetRegInfo()` and `MakeX86_64TargetRegInfo()`):
      1. `ShiftedAddFusionElidesPhantomShlAndExtendsScaledOperand` (verifies `t_s` is `IsUnused()`, `t_x` stays live through `i+1`, respects `early_clobber_dst` on `i+1`, and zero phantom eviction occurs).
      2. `SharedShiftConstantFoldSkipsSpuriousRcxClobber` (x86_64: `t_c = CONST(3)` folded into `SHL(x, t_c)` AND used non-folded in `CALL_HELPER` -> `elided_temps[t_c] == 0`, `fold_slot[shl] == SRC2`; proves a live value across `SHL` can hold `RCX` cleanly without clobber conflict and `t_c` is not forced into `RCX`).
      3. `NonCallCrossingTempPrefersEvictingCallerSavedOverCalleeSaved` (custom/x86_64-like pool where a call-crossing temp in `callee_saved` has larger `end` than a non-call-crossing temp in `caller_saved`; proves a new short `!crosses_call` temp evicts the `caller_saved` victim and keeps the call-crossing temp unspilled in `callee_saved`).
      4. `X86_64CommutativeOpsCoalesceDyingSrc2WhenSrc1FoldedOrLive` (verifies all 8 `commutative_2addr` ops coalesce `dst` to dying `src2` when `src1` is folded or remains live or is an ineligible caller-saved reg on a call-crossing `dst`, while `SUB`/`MIN`/`MAX` do NOT coalesce to `src2`).

- [ ] **Step 2: Implement all 4 fixes in `src/jit/reg_alloc.cpp` and wire backends (TDD GREEN)**
  - **Fix #1 (`SHL+ADD`):** Skip `elided_shl[i]` completely in `BuildLiveIntervals`; use `ForEachEffectiveUse` in both `BuildLiveIntervals` and `AllocateRegisters`'s `early_clobber_dst` loop so `shifted_add` reads `f.base` and `f.scaled` at `i+1`.
  - **Fix #2 (Shared shift constant `RCX` clobber & per-inst folded reads):** `skip_shift_clobber = IsShiftOp(inst.op) && (fold == FoldSlot::SRC2 || (inst.src2 != kInvalidTemp && is_elided(inst.src2)))`; skip `fixed_src1` when `fold == FoldSlot::SRC1` and `fixed_src2` when `skip_shift_clobber || fold == FoldSlot::SRC2`; `ForEachEffectiveUse` skips folded slots while preserving `src1` on self-operand `ADD(c, c)`.
  - **Fix #3 (`FindEvictionVictim` two-tier pool preference):** When `!require_callee_pool`, scan backwards for the furthest-ending eligible `!is_callee_pool` victim with `end > current_end` FIRST; only if none exists, fall back to the furthest-ending eligible `is_callee_pool` victim with `end > current_end`. Preserve exact farthest-end ordering inside each tier.
  - **Fix #4 (Commutative `src2` coalescing):** In `tie_dst_to_src1` coalescing block, use `try_tie_operand(cand)` querying `cand_iv_idx = s.temp_to_interval[cand]` (`cand_iv_idx < i && s.intervals[cand_iv_idx].end == iv.start`) and `s.assignments[cand_iv_idx]` (`!is_spilled`, `reg != kNoPhysReg`, `!IsRegForbidden(effective_forbidden, reg)`, `(!iv.crosses_call || is_callee_pool)`). Try `src1` iff `fold != FoldSlot::SRC1`, then if `tie_hint == kNoPhysReg && constraint.commutative_2addr` try `src2` iff `fold != FoldSlot::SRC2`.
  - Update `arm64_backend.cpp:81` and `x86_64_backend.cpp:84` to pass `RegAllocHints::FromFoldingPlan(s.folding)` to `AllocateRegisters`.

- [ ] **Step 3: Format-check, build, verify across `default`, `asan-ubsan`, and `tsan`, and commit**
  - Run `clang-format --dry-run --Werror` on all touched files.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run `RegAllocTest|JitRuntimeTest|ChainingTest|IrVsJitDiffTest` + full `default`, `asan-ubsan`, and `tsan` suites (`BypassSandbox: true`, `--timeout 120`).
  - Commit ONLY Task 3 files with exact message:
    ```bash
    git commit -m "fix(jit): fix RegAlloc fused liveness, RCX clobbers, callee-saved spills, and src2 coalescing"
    ```

---

## Task 4: Replace x86_64 `push/pop rax` with `xmm0` and Split `EmitInstBody` by Domain

**Files:**
- Modify: `src/jit/x86_64/x86_64_lower.cpp` (replace `push rax` / `pop rax` in `EmitX86Cpop` and `EmitX86Clmul` with `a.movq(x86::xmm0, x86::rax)` / `a.movq(x86::rax, x86::xmm0)`, and split `EmitInstBody` into 5 static domain helpers)
- Modify: `src/jit/arm64/arm64_lower.cpp` (split `EmitInstBody` into 5 matching static domain helpers)

**Steps:**

- [ ] **Step 1: Replace `push rax` / `pop rax` in `src/jit/x86_64/x86_64_lower.cpp`**
  - In `EmitX86Cpop` (`L129-178`): replace `a.push(x86::rax)` with `a.movq(x86::xmm0, x86::rax)` and `a.pop(x86::rax)` with `a.movq(x86::rax, x86::xmm0)`. Update the comment to document why `xmm0` is safe (SysV caller-saved, never live across IR instructions, baseline SSE2 on all x86_64 CPUs, zero `rsp` shift).
  - In `EmitX86Clmul` (`L212-265`): replace `a.push(x86::rax)` with `a.movq(x86::xmm0, x86::rax)` and `a.pop(x86::rax)` with `a.movq(x86::rax, x86::xmm0)`.
  - Verify `grep -rnE "a\.(push|pop)\(" src/jit/x86_64/x86_64_lower.cpp` returns ZERO matches!

- [ ] **Step 2: Split `EmitInstBody` into 5 domain helpers inside both `arm64_lower.cpp` and `x86_64_lower.cpp`**
  - Extract 5 clean static helper functions in each file (pure structural refactor — zero behavioral change to any emitted instruction):
    1. `EmitStateAndMoveInst` (`CONST_I64`, `MOV`, `READ_GPR`, `WRITE_GPR`, `READ_FPR`, `WRITE_FPR`, `READ_PC_PAGE_BASE`)
    2. `EmitAluAndShiftInst` (64-bit & 32-bit ALU, shifts/rotates, multiply, div/rem)
    3. `EmitBitmanipAndExtInst` (`SEXT*`/`ZEXT*`, `ANDN`/`ORN`/`XNOR`, `MIN*`/`MAX*`, `CLZ*`/`CTZ*`/`CPOP*`/`REV8`/`ORC_B`, `CLMUL*`, `CZERO_*`)
    4. `EmitMemoryInst` (`GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO`)
    5. `EmitControlAndExitInst` (`SET_COND`, `BRANCH_COND`, `EXIT_DIRECT`, `EXIT_INDIRECT`, `EXIT_TRAP`, `CALL_HELPER`, `FENCE`)
  - Keep `EmitInstBody` as a concise ~45-line domain router and keep `EmitInst` (label binding, live-flags invalidation, dead-dst/elided skip, whitelist flag tracking) verbatim.
  - Carefully audit every single `IrOp` enum value so not a single case is dropped or duplicated in either `arm64_lower.cpp` or `x86_64_lower.cpp` (`-Wswitch -Werror` catches missing cases on ARM64; manually verify all cases in `x86_64_lower.cpp` against `src/ir/ir_op.hpp`!).

- [ ] **Step 3: Format-check, build, verify across `default`, `asan-ubsan`, and `tsan`, and commit**
  - Run `clang-format --dry-run --Werror` on `src/jit/arm64/arm64_lower.cpp` and `src/jit/x86_64/x86_64_lower.cpp`.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run full `default`, `asan-ubsan`, and `tsan` suites (`BypassSandbox: true`, `--timeout 120`, including `IrVsJitDiffTest`).
  - Commit ONLY Task 4 files with exact message:
    ```bash
    git commit -m "refactor(jit): replace x86_64 push/pop rax with xmm0 and split EmitInstBody by domain"
    ```

---

## Final Verification Gate (After All 4 Tasks + Whole-Branch Review)

- [ ] Run `clang-format --dry-run --Werror` across all `src/` and `tests/` files.
- [ ] Configure, build (`-DPRISM_WARNINGS_AS_ERRORS=ON`), and run full `ctest --output-on-failure --timeout 120 -j 8` across all 4 presets:
  1. `default`
  2. `debug`
  3. `asan-ubsan`
  4. `tsan`
- [ ] Verify `git status` is clean, zero leftover files exist, and `git log --oneline -n 6` shows clean Conventional Commits.

---

## Self-Review

- **Spec coverage:** Every item in `docs/superpowers/specs/2026-12-08-jit-backend-scaffolding-regalloc-design.md` (§4.1–§4.5, §5, including all 4 builder-check catches and 3 hygiene improvements) maps cleanly to Tasks 1–4.
- **Standalone compilability:** Every single task commit compiles cleanly with `-Werror` and passes 100% of CTest.
- **Cross-arch safety:** `MakeX86_64TargetRegInfo()` tests execute natively on macOS ARM64; all `src/jit/x86_64/*.cpp` edits undergo dedicated line-by-line static verification in both per-task reviews and the `pro` whole-branch final review.
