# Shared ARM64 / x86_64 JIT Scaffolding, `RegAlloc` Fixes, & Lowering Hygiene Design

## 1. Intent & Why

After unifying the TB cache and JIT execution engine in Cycle 1 (`392e3fb..aa01632`), the remaining high-leverage duplication and compiler defects in `src/jit/` live inside the ARM64 and x86_64 JIT backends and the shared linear-scan register allocator:

1. **Duplicated backend scaffolding across `src/jit/arm64/` (3,000 LOC) and `src/jit/x86_64/` (3,101 LOC):**
   - `arm64_emitter.hpp` and `x86_64_emitter.hpp` duplicate all 18 `CpuState` / `SoftTlbEntry` `offsetof` constants, and `x86_64_emitter.hpp` omits the 8-byte alignment and range `static_assert`s present on ARM64 (while neither checks `kPcOffset`, `kExecBudgetOffset`, `kInstretOffset`, `kExitSlotAddrOffset`, or `kNextPcOffset`).
   - `arm64/trampoline.{hpp,cpp}` and `x86_64/trampoline.{hpp,cpp}` duplicate `NullTlbFallback()` (32 KiB static table), stack frame constants (`512 B` / `32 KiB`), and the entire `JitMemory` + AsmJit flatten/relocate/copy/icache finalization pipeline.
   - `arm64_folding.cpp` (219 LOC) and `x86_64_folding.cpp` (207 LOC) duplicate ~75% of their code (`FoldSlot`, `ShiftedAddFusion`, `FoldingPlan`, Pass 1 const/use/branch-target analysis, Pass 2b `SHL+ADD` fusion verbatim, and Pass 3 `elided_temps`, where x86_64 already drifted by omitting `use_count[t] > 0U`).
   - `arm64_stubs.cpp` and `x86_64_stubs.cpp` duplicate the ~83-line 3-phase parallel-move & cycle-breaking C-ABI argument mover (`EmitMoveArgsToCAbi`).
   - Both backends query `asmjit::CpuInfo::host()` on every TB compile instead of caching host CPU capabilities, and ARM64 uses `Environment::host()` while x86_64 uses explicit `Environment(Arch::kX64)`.
2. **Four concrete `RegAlloc` defects (`src/jit/reg_alloc.{hpp,cpp}`):**
   - `SHL+ADD` fusion (`elided_shl[i]` / `shifted_add[i+1]`) allocates a phantom register/spill slot for never-emitted `shl.dst` (`t_s`) while failing to extend `shl.src1` (`t_x`) to `i+1`.
   - Shared shift constants folded at a shift instruction (`fold_slot[i] == FoldSlot::SRC2`) but also used non-folded elsewhere (`elided_temps[src2] == 0`) still inject spurious x86_64 `RCX` clobbers and `fixed_src2 = RCX` hints, and per-instruction folded immediates stretch constant live ranges unnecessarily.
   - `SpillOrEvict` for `!current.crosses_call` temps scans purely by furthest `end`, stealing scarce `callee_saved` registers (only 2 on x86_64: `rbx`, `r15`) from call-crossing temps even when an eligible `caller_saved` victim exists.
   - On x86_64, commutative 2-address ops (`ADD`, `MUL`, `AND`, `OR`, `XOR`, `ADD_W`, `MUL_W`, `XNOR`) only coalesce `dst` into dying `src1`, missing 1-instruction `op d, a1` coalescing when `src1` is folded or remains live while `src2` dies.
3. **x86_64 TB-body stack mutation & monolithic `EmitInstBody`:**
   - `EmitX86Cpop` and `EmitX86Clmul` scalar fallbacks are the ONLY two sites in x86_64 TB codegen that mutate `rsp` mid-body (`push rax` / `pop rax` when `dst` is spilled), requiring fragile pre-staging before `rsp` shifts.
   - Both `arm64_lower.cpp` and `x86_64_lower.cpp` pack ~750–850 lines into a single `EmitInstBody` `switch`.

---

## 2. Goals, Non-Goals, & Anti-Goals

### Goals
- **Extract 4 shared arch-neutral JIT modules under `src/jit/`:**
  1. `src/jit/jit_abi_offsets.hpp`: single source of truth for all 15 `CpuState` + 3 `SoftTlbEntry` `offsetof` constants, complete alignment & range `static_assert`s, and `MakeJitAsmError(...)`.
  2. `src/jit/trampoline_common.{hpp,cpp}`: single `NullTlbFallback()`, shared frame constants (`kDefaultSpillFrameBytes = 512`, `kMaxDynamicSpillFrameBytes = 32768`, `kTrampolineAllocHintBytes = 4096`), and `FinalizeTrampolineMemory(...)`.
  3. `src/jit/folding.{hpp,cpp}`: unified `FoldSlot`, `ShiftedAddFusion`, `FoldingPlan`, and parameterized `AnalyzeFolding(block, policy, plan)` shared by `arm64_folding.cpp` and `x86_64_folding.cpp`.
  4. `src/jit/c_abi_moves.hpp`: shared `CAbiMoveSpec` + `ResolveCAbiMoves(...)` 3-phase parallel-move & cycle-breaking template used by both `arm64_stubs.cpp` and `x86_64_stubs.cpp`.
- **Backend hygiene:** Cache host CPU capabilities once in `Arm64Backend` and `X86_64Backend` constructors; use explicit `asmjit::Environment(asmjit::Arch::kAArch64)` in `arm64_backend.cpp` and `arm64/trampoline.cpp`.
- **Fix all 4 `RegAlloc` defects** via a lightweight `RegAllocHints` view (preserving the existing `const std::vector<uint8_t>* elided_temps` overloads for full source compatibility), unify effective-use iteration via a shared `ForEachEffectiveUse` helper across `BuildLiveIntervals`, `early_clobber_dst`, and `VerifyAllocationInvariants`, update `TargetRegInfo` with `commutative_2addr` for the exact 8 x86_64 ops, and expand `test_reg_alloc.cpp`.
- **Eliminate x86_64 `push rax` / `pop rax`** in `EmitX86Cpop` and `EmitX86Clmul` using baseline SSE2 `movq xmm0, rax` / `movq rax, xmm0`, and split `EmitInstBody` in both `arm64_lower.cpp` and `x86_64_lower.cpp` into 5 clean domain helpers inside each file.

### Non-Goals
- **Do NOT force CRTP / template unification over `arm64_backend.cpp` and `x86_64_backend.cpp`:** Each `CompileToBuffer` is ~135 lines tightly coupled to its AsmJit assembler and patch encoding; keeping them separate avoids unnecessary template complexity.
- **Do NOT change `SpillOrEvict` from farthest-end to a use-count/density heuristic:** Existing tests (`test_jit_runtime.cpp:979-1008`, `test_jit_runtime.cpp:2408-2439`, `test_chaining.cpp:908-933`) explicitly depend on farthest-end spill selection. Only add caller-saved-before-callee-saved pool preference for `!current.crosses_call`.
- **Do NOT mark `MIN` / `MIN_U` / `MAX` / `MAX_U` as `commutative_2addr`:** `x86_64_lower.cpp:946` uses scratch `r10` when `d == a2` instead of swapping operands; marking them commutative would regress codegen by +2 `mov`s.
- **Do NOT modify `TbCache`, `SharedTbStore`, `PhysTbIndex`, `ExecutionEngine`, or `CMakeLists.txt` `asmjit` visibility** (those belong to Cycle 1 / Track 4).

### Anti-Goals
- Never break x86_64 compilation or ABI invariants: since this development host is macOS ARM64, every x86_64 edit MUST be statically verified line-by-line (includes, AsmJit overloads, `TargetRegInfo`, `MakeX86_64TargetRegInfo` tests which DO run on ARM64 in `test_reg_alloc.cpp`!).
- Never introduce per-TB heap allocations into `FoldingPlan` or `RegAllocScratch` (all vectors remain reused via caller-owned scratch buffers).

---

## 3. Global Constraints

- **C++20 & Style:** Strictly `.clang-format` compliant (`clang-format --dry-run --Werror`), logical blank lines separating distinct blocks, detailed comments explaining invariants, ABI constraints, and register-allocation liveness rules.
- **Platforms & Warnings:** Zero warnings under `-Wall -Wextra -Wpedantic -Werror` (`-DPRISM_WARNINGS_AS_ERRORS=ON`) on macOS ARM64 and Linux ARM64/x86_64.
- **Verification:** Full `default`, `debug`, `asan-ubsan`, and `tsan` CTest suites (`--timeout 120`, including `RegAllocTest`, `JitRuntimeTest`, `ChainingTest`, `IrVsJitDiffTest`) 100% green, plus dedicated cross-target `MakeX86_64TargetRegInfo()` `RegAllocTest` coverage executing directly on macOS ARM64.
- **Commit Hygiene:** Small, logically grouped Conventional Commits (`refactor(jit): ...`, `fix(jit): ...`), zero `phase*`/`track*` filler.

---

## 4. Detailed Design

### 4.1 `src/jit/jit_abi_offsets.hpp` & `src/jit/trampoline_common.{hpp,cpp}`
- **`src/jit/jit_abi_offsets.hpp` (`namespace prism::jit_abi`):**
  - Includes `"jit/tb_types.hpp"` (not `"jit/tb_cache.hpp"`), `"core/cpu_state.hpp"`, `"mmu/soft_tlb.hpp"`, `"core/status.hpp"`, and `<asmjit/core.h>` (used only by internal emitter/trampoline headers/sources).
  - Centralizes all 15 `CpuState` `offsetof` constants (`kPcOffset`, `kExecBudgetOffset`, `kSliceStartBudgetOffset`, `kInstretOffset`, `kReservationValidOffset`, `kTrapPendingOffset`, `kTlbPtrOffset`, `kJumpCachePtrOffset`, `kExitReasonOffset`, `kExitSlotAddrOffset`, `kNextPcOffset`, `kPcPageBaseOffset`, `kTlbHitsOffset`, `kIndirectCacheHitsOffset`, `kFprOffset`) and all 3 `SoftTlbEntry` `offsetof` constants (`kReadTagOffset`, `kWriteTagOffset`, `kHostAddendOffset`).
  - Enforces **complete** `static_assert`s for both architectures:
    - `sizeof(SoftTlbEntry) == 32 && SoftTlb::kSize == 1024`
    - `sizeof(JumpCacheEntry) == 16 && kJumpCacheSize == 2048 && offsetof(JumpCacheEntry, vaddr) == 0 && offsetof(JumpCacheEntry, tb_entry) == 8`
    - `offsetof(CpuState, gpr) == 0`
    - 8-byte alignment (`% 8 == 0`) AND ARM64 64-bit single-instruction immediate range (`+ 8 <= 4096`) on ALL **13** 64-bit/pointer/array `CpuState` fields (`kPcOffset`, `kExecBudgetOffset`, `kSliceStartBudgetOffset`, `kInstretOffset`, `kTlbPtrOffset`, `kJumpCachePtrOffset`, `kExitReasonOffset`, `kExitSlotAddrOffset`, `kNextPcOffset`, `kPcPageBaseOffset`, `kTlbHitsOffset`, `kIndirectCacheHitsOffset`, `kFprOffset`), plus `kFprOffset + static_cast<int32_t>(kNumFprs) * 8 <= 4096`.
    - ARM64 byte single-instruction immediate range (`<= 4095`) on the 2 `bool` fields (`kReservationValidOffset`, `kTrapPendingOffset`).
  - Provides shared `inline Status MakeJitAsmError(const char* component, asmjit::Error err, const char* op)` formatting `"{}: {} failed ({})"` with `asmjit::DebugUtils::errorAsString(err)`.
  - Both `arm64_emitter.hpp` and `x86_64_emitter.hpp` (plus both `trampoline.cpp` files) pull all offsets via `using namespace prism::jit_abi;` inside `namespace prism::arm64_detail` / `namespace prism::x86_64_detail`, deleting ~110 duplicated lines.
- **`src/jit/jit_trampoline.hpp` & `src/jit/trampoline_common.{hpp,cpp}`:**
  - Define AsmJit-free shared frame constants on `JitTrampoline` in `src/jit/jit_trampoline.hpp`: `static constexpr uint32_t kDefaultSpillFrameBytes = 512;` and `static constexpr uint32_t kMaxDynamicSpillFrameBytes = 32768;` (existing `Arm64Trampoline::kSpillFrameBytes` / `X86_64Trampoline::kSpillFrameBytes` / `kMaxDynamicSpillFrameBytes` forward to `JitTrampoline::...` so public trampoline headers never pull `<asmjit/core.h>`!).
  - In internal `src/jit/trampoline_common.{hpp,cpp}` (`namespace prism::jit_trampoline_detail`, included only by `arm64/trampoline.cpp` and `x86_64/trampoline.cpp`):
    - `inline constexpr size_t kTrampolineAllocHintBytes = 4096;`
    - Single process-wide `const SoftTlbEntry* NullTlbFallback() noexcept` (defined out-of-line in `trampoline_common.cpp` so only ONE 32 KiB `alignas(32)` table exists across the binary).
    - Shared struct `FinalizedTrampoline { JitMemory memory; void* enter_addr = nullptr; void* exit_addr = nullptr; size_t code_size = 0; };` and helper:
      ```cpp
      Result<FinalizedTrampoline> FinalizeTrampolineMemory(
          asmjit::CodeHolder& code, const asmjit::Label& enter_label,
          const asmjit::Label& exit_label, const char* component);
      ```
      Handles `JitMemory::Create(kTrampolineAllocHintBytes)`, `flatten()`, `resolveUnresolvedLinks()`, non-empty & bounds check, `relocateToBase(ExecBase)`, `copyFlattenedData`, `WriteScope` + `memcpy`, `InvalidateIcache`, and `labelOffsetFromBase` extraction in one place.
  - Add `src/jit/trampoline_common.cpp` to common `prism_jit` sources in `CMakeLists.txt`.

### 4.2 `src/jit/c_abi_moves.hpp`
- Header-only template in `namespace prism`:
  ```cpp
  struct CAbiMoveSpec {
    std::array<PhysReg, 4> arg_regs{};  // ARM64: {1,2,3,4}; x86_64: {6,2,1,8}
    PhysReg cycle_scratch = kNoPhysReg; // ARM64: 16 (x16); x86_64: 10 (r10)
    PhysReg cpu_arg_reg = kNoPhysReg;   // ARM64: 0 (x0);   x86_64: 7 (rdi)
    PhysReg cpu_base_reg = kNoPhysReg;  // ARM64: 19 (x19); x86_64: 12 (r12)
  };

  template <typename EmitMov, typename EmitLoadSpill, typename EmitZero>
  void ResolveCAbiMoves(std::span<const TempLocation> locations,
                        const IrTemp* args, uint8_t argc, bool zero_unused,
                        const CAbiMoveSpec& spec,
                        EmitMov&& emit_mov,
                        EmitLoadSpill&& emit_load_spill,
                        EmitZero&& emit_zero);
  ```
- Implements the exact 3-phase parallel-move resolution:
  1. Phase 1: Iteratively emit ready register-to-register moves (`target` not read by any other pending move); if a permutation cycle blocks progress, spill one cycle member into `spec.cycle_scratch` and rewrite all pending `cur_reg[j] == broken_reg` to `spec.cycle_scratch`.
  2. Phase 2: Load spilled arguments directly into `spec.arg_regs[i]` via `emit_load_spill`.
  3. Phase 3: If `zero_unused`, zero `spec.arg_regs[count..3]` via `emit_zero`; finally pin `CpuState*` via `emit_mov(spec.cpu_arg_reg, spec.cpu_base_reg, "mov c-abi cpu")` **last** (in case a guest argument resided in `x0` / `rdi`).
- `arm64_stubs.cpp` and `x86_64_stubs.cpp` each replace ~83 lines of `EmitMoveArgsToCAbi` with a ~15-line wrapper delegating to `ResolveCAbiMoves`.

### 4.3 Unified `src/jit/folding.{hpp,cpp}`
- Moves `FoldSlot`, `ShiftedAddFusion`, and `FoldingPlan` into `src/jit/folding.hpp` (`namespace prism`), with `using prism::FoldSlot; using prism::ShiftedAddFusion; using prism::FoldingPlan;` imported into `arm64_detail` and `x86_64_detail` so existing lowerers keep concise unqualified names.
- Defines a lightweight arch policy struct `FoldingPolicy` with tiny pure predicates (zero virtual calls, simple function pointers):
  ```cpp
  struct FoldingPolicy {
    // Attempts to select `FoldSlot::SRC1` or `FoldSlot::SRC2` for `inst` given
    // constant availability (`s1_const`/`s1_val`, `s2_const`/`s2_val`).
    FoldSlot (*select_imm_fold)(const IrInst& inst,
                                bool s1_const, uint64_t s1_val,
                                bool s2_const, uint64_t s2_val) noexcept = nullptr;
  };
  ```
- `AnalyzeFolding(const IrBlock& block, const FoldingPolicy& policy, FoldingPlan& plan)` in `src/jit/folding.cpp` executes the shared 4 passes cleanly:
  1. **Pass 1:** Collect `is_const`, `const_val`, `use_count` (via `ForEachIrUse`), and `is_branch_target` (from `BRANCH_COND` targets).
  2. **Pass 2a:** Invoke `policy.select_imm_fold(...)` per instruction; when a slot is folded, record `fold_slot[i]` and increment `folded_use_count[folded_temp]`.
  3. **Pass 2b (`SHL + ADD` fusion):** Identical on both ARM64 (`add d, base, scaled, lsl #1..3`) and x86_64 (`lea d, [base + scaled * (2|4|8)]`): fuse adjacent `i: SHL(x, 1..3)` + `i+1: ADD(t_s, base)` when `!is_branch_target[i+1]`, `fold_slot[i] == SRC2`, `fold_slot[i+1] == NONE`, `use_count[t_s] == 1`, and `!is_const[x]`, setting `elided_shl[i] = 1` and `shifted_add[i+1] = {base, x, shamt}`.
  4. **Pass 3 (`elided_temps`):** Mark `elided_temps[t] = 1` iff `is_const[t] != 0 && use_count[t] > 0U && folded_use_count[t] == use_count[t]` (consistently requiring `use_count[t] > 0U` on both ARM64 and x86_64, eliminating the existing x86_64 drift).
- `arm64_folding.cpp` (~75 LOC, down from 219) and `x86_64_folding.cpp` (~65 LOC, down from 207) shrink to just their immediate-encodability helpers (`IsArm64LogicalImm64`, `CanFoldAddSub64/32`, `CanFoldCmp64` vs `IsX86_64Imm32`, preferring `0` first on `SET_COND`/`BRANCH_COND`) + a 1-line `AnalyzeFolding(block, kPolicy, plan)` wrapper.
- Added `src/jit/folding.cpp` to common `prism_jit` sources in `CMakeLists.txt`.

### 4.4 `RegAlloc` Fixes (`src/jit/reg_alloc.{hpp,cpp}`, `src/jit/target_reg_info.hpp`)
1. **Lightweight `RegAllocHints` view & exact `AllocateRegisters` overloads (`src/jit/reg_alloc.hpp`):**
   - `reg_alloc.hpp` includes `<span>` and `"jit/folding.hpp"` (both acyclic and AsmJit-free).
   ```cpp
   struct RegAllocHints {
     std::span<const uint8_t> elided_temps{};
     std::span<const FoldSlot> fold_slot{};
     std::span<const uint8_t> elided_shl{};
     std::span<const ShiftedAddFusion> shifted_add{};

     static RegAllocHints FromFoldingPlan(const FoldingPlan& plan) noexcept;
   };

   // Canonical zero-allocation entry point used by `Arm64Backend` and `X86_64Backend`.
   void AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                          const RegAllocHints& hints, RegAllocScratch& scratch,
                          RegAllocResult& out_result);

   // Convenience returning overload for hints-aware callers/tests (no default arg
   // so 2-arg `AllocateRegisters(block, target)` calls remain unambiguous).
   RegAllocResult AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                                    const RegAllocHints& hints);

   // Legacy forwarding overloads preserving exact existing `elided_temps` signatures.
   void AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                          const std::vector<uint8_t>* elided_temps, RegAllocScratch& scratch,
                          RegAllocResult& out_result);
   RegAllocResult AllocateRegisters(const IrBlock& block, const TargetRegInfo& target,
                                    const std::vector<uint8_t>* elided_temps = nullptr);
   ```
   - Also expose a tiny header-inline helper `ForEachEffectiveUse(const IrInst& inst, size_t idx, const RegAllocHints& hints, Fn&& fn)` shared by `BuildLiveIntervals`, `AllocateRegisters`'s `early_clobber_dst` block, AND `VerifyAllocationInvariants`:
     - If `idx < hints.elided_shl.size() && hints.elided_shl[idx] != 0U`: emits nothing.
     - Else if `idx < hints.shifted_add.size() && hints.shifted_add[idx].shift != 0U`: emits `f.base` and `f.scaled` (when valid and not in `hints.elided_temps`).
     - Else for `CALL_HELPER`: emits `helper_args[0..helper_argc-1]` (skipping elided temps); for all other ops: emits `inst.src1` iff `num_srcs >= 1 && fold != FoldSlot::SRC1` and `inst.src2` iff `num_srcs >= 2 && fold != FoldSlot::SRC2` (skipping elided temps; filtering strictly by slot so self-operand `ADD(c, c)` with `fold == SRC2` still emits `src1 = c`!).
2. **Fix #1 — `SHL+ADD` fusion liveness & `early_clobber_dst` (`elided_shl` / `shifted_add`):**
   - In Pass 1 (`BuildLiveIntervals`): if `is_elided_shl(i)`, skip instruction `i` completely (no `clobber_sites`, no `touch`/`read_counts` for `shl.src1`/`shl.src2`/`shl.dst`, no `fixed_src2` hint) so phantom `t_s` (`shl.dst`) stays `TempLocation::IsUnused()`. At `i+1` (`shifted_add[i+1].shift != 0`), `ForEachEffectiveUse` touches `f.base` and `f.scaled` (`t_x`) directly at `i+1`, extending `t_x`'s live interval to `i+1`.
   - In `AllocateRegisters`'s `early_clobber_dst` block (`reg_alloc.cpp:485-493`) and `VerifyAllocationInvariants` (`test_reg_alloc.cpp:222`): replace `ForEachIrUse(def_inst, ...)` with `ForEachEffectiveUse(def_inst, iv.start, hints, ...)` so `early_clobber_dst` on a fused `shifted_add` forbids aliasing BOTH `f.base` AND `f.scaled`!
3. **Fix #2 — Shared shift constant spurious `RCX` clobber & per-instruction folded immediate reads (`reg_alloc.cpp`):**
   - When `inst` is NOT `elided_shl` and NOT `shifted_add`:
     - Compute `const FoldSlot fold = (i < hints.fold_slot.size()) ? hints.fold_slot[i] : FoldSlot::NONE;`.
     - `const bool skip_shift_clobber = IsShiftOp(inst.op) && (fold == FoldSlot::SRC2 || (inst.src2 != kInvalidTemp && is_elided(inst.src2)));`
     - `ForEachEffectiveUse` automatically skips `src1` when `fold == FoldSlot::SRC1` and `src2` when `fold == FoldSlot::SRC2`.
     - Skip `fixed_src1` preference hint if `fold == FoldSlot::SRC1`, and skip `fixed_src2` preference hint if `skip_shift_clobber || fold == FoldSlot::SRC2`.
4. **Fix #3 — `SpillOrEvict` protects `callee_saved` for `!current.crosses_call` (`reg_alloc.cpp:387-400`):**
   - In `FindEvictionVictim(bool require_callee_pool, uint64_t forbidden_mask, size_t current_end)`:
     - When `require_callee_pool == true`: unchanged — scan `active_` backwards for the furthest-ending `is_callee_pool` victim not forbidden by `forbidden_mask`.
     - When `require_callee_pool == false`: perform a two-tier preference scan (preserving farthest-end within each tier!):
       1. First look for the furthest-ending eligible `!is_callee_pool` (`caller_saved`) victim with `victim.end > current_end` and `!IsRegForbidden(forbidden_mask, victim.reg)`.
       2. Only if NO eligible `caller_saved` victim has `end > current_end`, fall back to the furthest-ending eligible `is_callee_pool` victim with `victim.end > current_end` (preserving soundness if all `caller_saved` regs are forbidden or end earlier).
   - Verified safe against all existing farthest-end tests (`test_jit_runtime.cpp:1007, 2438-2439`, `test_chaining.cpp:932`, `test_reg_alloc.cpp:1060-1064`) because `caller_saved` vs `callee_saved` pools remain strictly farthest-end ordered within each pool.
5. **Fix #4 — Commutative `src2` coalescing on x86_64 (`target_reg_info.hpp`, `reg_alloc.cpp:494-508`):**
   - Add `bool commutative_2addr = false;` to `OpRegConstraint` in `src/jit/target_reg_info.hpp`.
   - In `MakeX86_64TargetRegInfo()`, set `commutative_2addr = true` on the **exact 8 ops** verified in `x86_64_lower.cpp` to emit 1-instruction `op d, a1` when `d == a2`: `ADD`, `MUL`, `AND`, `OR`, `XOR`, `ADD_W`, `MUL_W`, `XNOR`. (Explicitly NOT `MIN`/`MIN_U`/`MAX`/`MAX_U`.)
   - In `AllocateRegisters`'s `tie_dst_to_src1` coalescing block (`reg_alloc.cpp:494-508`):
     - Define a small local lambda `try_tie_operand(IrTemp cand)` that looks up `cand_iv_idx = s.temp_to_interval[cand]` (requiring `cand != kInvalidTemp && cand < block.temp_count && cand_iv_idx < i && s.intervals[cand_iv_idx].end == iv.start`), reads `const IntervalAssignment& cand_asgn = s.assignments[cand_iv_idx]`, and verifies `!cand_asgn.is_spilled && cand_asgn.reg != kNoPhysReg && !IsRegForbidden(effective_forbidden, cand_asgn.reg) && (!iv.crosses_call || cand_asgn.is_callee_pool)`.
     - When `constraint.tie_dst_to_src1 && !has_shifted_add(iv.start)`:
       - First try `try_tie_operand(def_inst.src1)` iff `fold != FoldSlot::SRC1`.
       - If `tie_hint == kNoPhysReg && constraint.commutative_2addr`, try `try_tie_operand(def_inst.src2)` iff `fold != FoldSlot::SRC2`.
     - Checking pool legality (`!iv.crosses_call || is_callee_saved_reg`) inside `try_tie_operand` ensures an ineligible caller-saved dying `src1` on a call-crossing commutative op cleanly falls back to a legal callee-saved dying `src2`.

### 4.5 Backend Hygiene, x86_64 `xmm0` Stack Safety, & `EmitInstBody` Split
1. **Cached host CPU features & explicit ARM64 `Environment`:**
   - `Arm64Backend`: store `bool has_pmull = false;` inside `Arm64Backend::CompileScratch` (populated once in `Arm64Backend`'s constructor from `!cfg_.force_scalar_clmul && asmjit::CpuInfo::host().features().has(asmjit::CpuFeatures::ARM::kPMULL)`), and initialize `CodeHolder` with `asmjit::Environment(asmjit::Arch::kAArch64)` in both `arm64_backend.cpp` and `arm64/trampoline.cpp`.
   - `X86_64Backend`: store `x86_64_detail::X86_64BitmanipCaps host_caps{};` inside `X86_64Backend::CompileScratch` (populated once in `X86_64Backend`'s constructor, keeping `x86_64_backend.hpp` completely free of `x86_64_emitter.hpp` / AsmJit types!).
2. **Eliminate x86_64 `push rax` / `pop rax` (`src/jit/x86_64/x86_64_lower.cpp`):**
   - In `EmitX86Cpop` (`L129-178`) and `EmitX86Clmul` (`L212-265`) scalar fallbacks when `spill_rax` is true:
     - Replace `a.push(x86::rax)` with `a.movq(x86::xmm0, x86::rax)` and `a.pop(x86::rax)` with `a.movq(x86::rax, x86::xmm0)`.
     - Confirmed `xmm0` is strictly caller-saved, never live across IR instructions on x86_64, unused in both scalar fallback paths, and SSE2 `movq` is guaranteed on 100% of x86_64 CPUs (and already compiled in `x86_64_lower.cpp:192-205, 1046-1051`).
     - Zero `rsp` mutations remain anywhere inside x86_64 TB codegen!
3. **Domain split of `EmitInstBody` inside `arm64_lower.cpp` and `x86_64_lower.cpp`:**
   - Keep each backend's lowering inside its existing `.cpp` file (zero CMake churn) and split the ~750–850 line `EmitInstBody` switch into 5 focused static helper functions:
     1. `EmitStateAndMoveInst` (`CONST_I64`, `MOV`, `READ/WRITE_GPR`, `READ/WRITE_FPR`, `READ_PC_PAGE_BASE`)
     2. `EmitAluAndShiftInst` (64-bit & 32-bit ALU, shifts/rotates, multiply, div/rem)
     3. `EmitBitmanipAndExtInst` (`SEXT*`/`ZEXT*`, `ANDN`/`ORN`/`XNOR`, `MIN*`/`MAX*`, `CLZ*`/`CTZ*`/`CPOP*`/`REV8`/`ORC_B`, `CLMUL*`, `CZERO_*`)
     4. `EmitMemoryInst` (`GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO`)
     5. `EmitControlAndExitInst` (`SET_COND`, `BRANCH_COND`, `EXIT_DIRECT`, `EXIT_INDIRECT`, `EXIT_TRAP`, `CALL_HELPER`, `FENCE`)
   - Top-level `EmitInstBody` becomes a concise ~45-line domain router.

---

## 5. Verification & Test Plan

1. **Updated & new unit tests in `tests/unit/test_reg_alloc.cpp`:**
   - Extend `VerifyAllocationInvariants` with an optional `const RegAllocHints* hints = nullptr` parameter (mirroring `elided_shl`, `shifted_add`, per-inst `fold_slot` operand skipping, and `fold_slot[i] == SRC2` shift-clobber skipping).
   - Add targeted unit tests executing on **both** `MakeArm64TargetRegInfo()` and `MakeX86_64TargetRegInfo()` (both run natively on macOS ARM64!):
     1. `ShiftedAddFusionElidesPhantomShlAndExtendsScaledOperand`: verifies `t_s` (`shl.dst`) is `IsUnused()`, `t_x` (`shl.src1`) stays live through `i+1` (does NOT alias `add.dst` if `early_clobber` or another reg allocated at `i`), and zero phantom register pressure evicts live temps.
     2. `SharedShiftConstantFoldSkipsSpuriousRcxClobber`: constructs an x86_64 block where `t_c = CONST(3)` is folded into `SHL(x, t_c)` AND also used non-folded in a later `CALL_HELPER` (`elided_temps[t_c] == 0`, `fold_slot[shl] == SRC2`), verifying a value live across `SHL` may reside in `RCX` without conflict and `t_c` is not hinted to `RCX`.
     3. `NonCallCrossingTempPrefersEvictingCallerSavedOverCalleeSaved`: constructs an x86_64-like pool where a call-crossing temp in `callee_saved` ends later than a non-call-crossing temp in `caller_saved`, verifying a new short `!crosses_call` temp evicts the `caller_saved` victim and leaves the call-crossing temp unspilled in `callee_saved`.
     4. `X86_64CommutativeOpsCoalesceDyingSrc2WhenSrc1FoldedOrLive`: verifies `ADD`/`MUL`/`AND`/`OR`/`XOR`/`ADD_W`/`MUL_W`/`XNOR` coalesce `dst` into dying `src2` on x86_64 when `src1` is folded or remains live, while `MIN`/`MAX`/`SUB` do NOT coalesce into `src2`.
2. **Existing end-to-end JIT & diff tests:**
   - `test_jit_runtime.cpp`, `test_chaining.cpp`, `test_shared_tb_store.cpp`, `test_machine_elf.cpp`, `test_smp.cpp`, and `IrVsJitDiffTest` (including `ARM64` `SHL+ADD`, `force_scalar_clmul`, dynamic spill frames, C-ABI 4-arg cycle moves, and `MemSlowStub` caller-save).
3. **Full verification matrix (all `-DPRISM_WARNINGS_AS_ERRORS=ON`, `--timeout 120`):**
   - `clang-format --dry-run --Werror` across all `src/` and `tests/`.
   - `default`, `debug`, `asan-ubsan`, and `tsan` full CTest suites 100% green.
   - Strict static audit of all x86_64 edits (`x86_64_emitter.hpp`, `x86_64_folding.cpp`, `x86_64_stubs.cpp`, `x86_64_backend.cpp`, `x86_64_lower.cpp`, `x86_64/trampoline.{hpp,cpp}`) since x86_64 compiles on Linux CI.

---

## 6. Left to the Builder

- Exact placement of `MakeJitAsmError` (either in `jit_abi_offsets.hpp` or `trampoline_common.hpp`, whichever minimizes includes).
- Exact naming of the 5 static domain helpers inside `arm64_lower.cpp` and `x86_64_lower.cpp`.
- Whether `AllocateRegisters` re-checks `shifted_add` operands for `tie_dst_to_src1` coalescing (optional minor win; keep simple and verified by `VerifyAllocationInvariants`).
