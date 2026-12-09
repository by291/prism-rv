# Flat SSA IR, Shared JIT Scaffolding & Native ARM64 / `x86_64` Backends

This document describes the `prism-rv` dynamic binary translation compiler pipeline: the table-driven flat SSA IR (`src/ir/`), optimizer and verifier, target-agnostic folding, register allocator, trampoline ABI, and the native ARM64 (AAPCS64) and SysV `x86_64` lowering backends (`src/jit/`).

---

## 1. Flat SSA IR Pipeline (`src/ir/`)

### Table-Driven Op Schema (`src/ir/ir_ops.def` & `src/ir/ir_op.hpp`)

All **72** IR opcodes (`CONST_I64 = 0` .. `FENCE = 71`, `IrOp::COUNT = 72`) are defined once in `src/ir/ir_ops.def` via the X-macro `PRISM_IR_OP(ENUM_NAME, "mnemonic", num_srcs, DST_KIND, FLAGS)`, expanded into both `enum class IrOp : uint8_t` and `constexpr std::array<IrOpDesc, 72> kIrOpTable`, and validated at compile time by `consteval ValidateIrOpTable()`.

- **Data model (`src/ir/ir_block.hpp`):** Every `IrTemp` (`uint16_t`, sentinel `0xFFFF`) is an untyped 64-bit value. RV64 32-bit `W`-variants (`ADD_W`..`SHR_SW`, `ROL_W`, `ROR_W`) explicitly sign-extend bit 31 into `[63:32]`. Each `IrBlock` is a single-entry, multi-exit flat sequence (`start_pc`, `guest_insn_count`, `temp_count`, `pcrel`, `insts`) with per-instruction `(guest_pc, insns_so_far)` stamped by `IrBuilder` for precise mid-TB traps.
- **Semantic property flags (`namespace prism::ir_op_flag`):**
  - `kBinaryAlu` (42 ops) / `kUnaryAlu` (14 ops): Pure integer ALU ops evaluated uniformly by `constexpr EvalIrAlu` / `EvalIrCond` (portable 128-bit `Mulhu64` without `__int128`, exact RV64 division-by-0 and `INT_MIN / -1` semantics) across both `IrOptimizer` and `IrInterpreter`.
  - `kSext32` / `kZext32` (9 ops): Bit-extension postconditions driving redundant `SEXT32`/`ZEXT32` elision.
  - `kShift` (10 ops): Shift/rotate ops whose `src2` is a shift count (drives `x86_64` `RCX` clobber exclusion on folded immediates and folding policies).
  - `kMemSlow` (3 ops: `GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO`): SoftTLB-backed guest memory ops with cold `MemSlowStub` slow paths (carry `kCanTrap | kGprBarrier | kSideEffect`).
  - `kCanTrap`, `kTerminator`, `kGprBarrier` (8 ops), `kSideEffect`.
- **`CallHelperEffect` (`CALL_HELPER` `subop`):** Uniform C-ABI helper signature `uint64_t fn(CpuState*, uint64_t a0, a1, a2, a3)`, annotated as `CLOBBER_ALL` or `PRESERVES_GPR` (pure FP/SoftFloat & `Zicbom` helpers that leave cached guest GPRs valid).

### 4-Pass `IrOptimizer` (`src/ir/ir_optimizer.{hpp,cpp}`)

Operates in place using reusable `IrOptScratch` (zero steady-state heap allocations per TB):
1. **Pass 1 & Pass 3 — `FoldAndSimplifyPass`:** Copy propagation on `MOV`, constant folding via `EvalIrAlu`/`EvalIrCond`, algebraic identities (`x + 0`, `x ^ x`, `x & ~0`, shift by 0, preserving bit-31 sign extension on `W`-ops), and independent `is_sext32[t]` / `is_zext32[t]` tracking to rewrite redundant `SEXT32`/`ZEXT32` to `MOV`.
2. **Pass 2 — `CoalesceGprsAndInsertBarriers`:** Unified `RegCacheBank` (32-bit `cached_mask` / `dirty_mask`, `std::countr_zero` flush) for GPRs (`x0` hardwired `0`) and FPRs (`f0` normal R/W), plus straight-line `READ_PC_PAGE_BASE` CSE. Enforces strict trap-precision barriers:
   - Before `BRANCH_COND` targets: flush dirty GPRs+FPRs and invalidate all caches.
   - `IrOpIsMemSlow`: flush dirty GPRs+FPRs beforehand; keep read-only caches warm on the non-trapping continuation.
   - `CALL_HELPER`: flush dirty GPRs+FPRs beforehand; `PRESERVES_GPR` invalidates only FPRs while `CLOBBER_ALL` invalidates both.
   - `FENCE` leaves private register caches intact.
3. **Pass 4 — `EliminateDeadCodeAndCompactTemps`:** Backward liveness sweep retaining all `IrOpHasSideEffects` ops (including unused `GUEST_LOAD`s for fault/MMIO fidelity), remapping `BRANCH_COND` targets, and compacting surviving temporaries into dense `[0..temp_count-1]`.

### `IrVerifier` & `IrInterpreter`

- **`IrVerifier` (`ir_verifier.{hpp,cpp}`):** Verifies non-empty block, valid terminator, zero unreachable ops, strict single-definition SSA, path-sensitive def-before-use across strictly forward `BRANCH_COND` edges (`i < target < n`, intersecting defined sets across incoming edges), unique `EXIT_DIRECT` slots (`0..1`), and same-4-KiB-page faulting `guest_pc`s for `pcrel` blocks.
- **`IrInterpreter` (`ir_interpreter.{hpp,cpp}`):** Reference oracle (`--exec ir-interp` and `prism_diff_tests`) dispatching all 56 ALU ops via `EvalIrAlu`, lowering `FENCE` to `atomic_thread_fence(seq_cst)`, and stopping immediately on `cpu.HasPendingExit()` (`trap_pending || debug_exit_pending`).

---

## 2. Shared JIT Scaffolding (`src/jit/`)

### `CpuState` ABI Offsets (`src/jit/jit_abi_offsets.hpp`)

`CpuState` (`src/core/cpu_state.hpp`) is standard-layout, trivially copyable, with `offsetof(gpr) == 0` and `sizeof(CpuState) <= 4096`. `namespace prism::jit_abi` provides a single set of `static_assert`-checked byte offsets shared by ARM64 and `x86_64`:
- 13 8-byte/array fields (`pc`, `exec_budget`, `slice_start_budget`, `instret`, `tlb_ptr`, `jump_cache_ptr`, `exit_reason`, `exit_slot_addr`, `next_pc`, `pc_page_base`, `tlb_hits`, `indirect_cache_hits`, `fpr` — all 8-byte aligned and `<= 4096` for single-instruction ARM64 `[x19, #off]`).
- 3 1-byte `bool` flags (`reservation_valid`, `trap_pending`, `debug_exit_pending`).
- `SoftTlbEntry` (`sizeof == 32`, `alignof == 32`, `kSize == 1024`) and `JumpCacheEntry` (`sizeof == 16`, `alignof == 16`, `kJumpCacheSize == 2048`) layout assertions.

### Shared Immediate Folding & `SHL + ADD` Fusion (`src/jit/folding.{hpp,cpp}`)

AsmJit-free 4-pass pre-scan parameterized by `FoldingPolicy::select_imm_fold` (reusing `FoldingPlan` inside each backend's `CompileScratch`):
1. Records `CONST_I64` values, use counts (`ForEachIrUse`), and `BRANCH_COND` targets.
2. Selects at most one immediate-folded slot (`FoldSlot::SRC1`/`SRC2`) per op via the backend policy.
3. Fuses adjacent `SHL(x, 1..3)` + `ADD(shl_dst, base)` (RV64 `Zba` `sh{1,2,3}add` & scaled indexing) when `!is_branch_target[i+1]` and `use_count[shl_dst] == 1` into `elided_shl[i] = 1` + `ShiftedAddFusion{base, scaled, shift}` (lowering to ARM64 `add d, base, scaled, lsl #k` / `x86_64` `lea d, [base + scaled*(2|4|8)]`).
4. Marks fully-folded constants in `elided_temps[t] = 1` so `RegAlloc` allocates zero registers for them.

### Linear-Scan Register Allocator (`src/jit/reg_alloc.{hpp,cpp}`, `target_reg_info.hpp`)

Poletto & Sarkar linear-scan allocator parameterized by `TargetRegInfo` (`caller_saved`, `callee_saved`, `preserve_caller_saved_in_mem_slow_stub`, per-op `OpRegConstraint`):
- **Unified use view (`RegAllocHints` + `ForEachEffectiveUse`):** Consumes `FoldingPlan` via non-owning `std::span`s, skipping `elided_shl`, substituting `{base, scaled}` on `shifted_add`, and skipping folded slots by slot index (preserving self-operand `ADD(c, c)`). Shared identically by liveness, `early_clobber_dst`, and allocator verification tests.
- **Half-open intervals `[start, end)` & spill coloring:** Register intervals expire at `end <= start` (enabling 2-address coalescing); spill slots use conservative `slot_ends[s] < start` so spilled sources and destinations never alias one stack slot. Dead definitions (`read_count == 0`) receive `TempLocation::IsUnused()`.
- **2-address coalescing & clobbers:** `tie_dst_to_src1` coalesces `dst` into dying `src1`, falling back to dying `src2` on `commutative_2addr` ops (`ADD`, `MUL`, `AND`, `OR`, `XOR`, `ADD_W`, `MUL_W`, `XNOR`). On `IrOpIsShift` ops whose `src2` is folded (`fold_slot == SRC2` or `elided_temps[src2]`), `x86_64`'s `RCX` clobber and `fixed_src2` constraint are skipped.
- **Two-tier eviction:** For `!crosses_call`, evicts the furthest-ending `caller_saved` register before touching scarce `callee_saved` registers.
- **Cold `MemSlowStub` live caller-save masks:** When `preserve_caller_saved_in_mem_slow_stub == true` (both ARM64 and `x86_64`), temps crossing `IrOpIsMemSlow` ops may live in `caller_saved` registers on the inline SoftTLB fast path; `mem_slow_live_caller_masks[idx]` records the exact bitmask of crossing `caller_saved` regs saved/restored only in the out-of-line slow stub.

### Shared Trampoline, Lazy `instret`, & C-ABI Parallel Moves

- **Process-wide immutable trampoline (`jit_trampoline.{hpp,cpp}`, `trampoline_common.{hpp,cpp}`):** Initialized once via `std::call_once` in `GetSharedHostTrampoline()` on its own `JitMemory` page (unaffected by `CodeCache::Reset()`, shared across all SMP harts). Provides `NullTlbFallback()` (32 KiB all-`kInvalidTlbTag` table pinned whenever `cpu.tlb_ptr == nullptr`).
- **Frame geometry:** `kDefaultSpillFrameBytes = 512` (zero TB prologue/epilogue for normal TBs) and `kMaxDynamicSpillFrameBytes = 32768` (dynamic frame setup for mega-TBs, unwound in 1 instruction on `exit_jit` via `fp`/`rbp`).
- **Lazy `instret` accounting (`JitTrampoline::Enter`):** Anchors `slice_start_budget = exec_budget`, executes host TBs that only decrement the pinned budget register, and folds unsigned `uint64_t(slice_start_budget) - uint64_t(exec_budget)` into `cpu.instret` on return (and around every C-ABI helper call so CSR helpers reading/writing `minstret` or zeroing `exec_budget` stay bit-exact).
- **`ResolveCAbiMoves` (`src/jit/c_abi_moves.hpp`):** Resolves up to 4 C-ABI helper arguments (`a0..a3`) breaking register permutation cycles via `cycle_scratch` (`x16` / `r10`), loading spilled args, and copying `cpu_base` → `cpu_arg` (`x19 → x0` / `r12 → rdi`) strictly last.

---

## 3. Native Host Backends (`src/jit/arm64/` & `src/jit/x86_64/`)

### Register & ABI Summary

| Role | ARM64 (AAPCS64) | SysV `x86_64` |
|---|---|---|
| **Pinned `CpuState*`** | `x19` | `r12` |
| **Pinned `exec_budget`** | `x20` | `r13` |
| **Pinned `SoftTlbEntry*`** | `x21` | `r14` |
| **Allocatable caller-saved** | `x0`–`x15` (16 GPRs) | `rax, rcx, rdx, rsi, rdi, r8, r9` (7 GPRs) |
| **Allocatable callee-saved** | `x22`–`x27` (6 GPRs) | `rbx, r15` (2 GPRs) |
| **Intra-op scratch** | `x16`, `x17`, `x28` (`x18` never touched on Darwin) | `r10`, `r11` |
| **Frame / stack** | `x29` (`fp`), `sp = x29 - 512` (default) | `rbp` (16B-aligned), `rsp = rbp - 560` (48B saved + 512B spill) |
| **Direct chain instruction** | 4B `B #imm26` (`±128 MiB`, atomic `u32`) | 5B `0xE9 rel32` (`±2 GiB`, `disp32` 4B-aligned via 0–3 `nop`s, atomic `u32` at `+1`) |
| **Memory fence (`FENCE`)** | `dmb ish` | `mfence` |
| **Optional ISA probing** | `ARM::kPMULL` (cached in `CompileScratch`) | `BMI1`, `LZCNT`, `POPCNT`, `PCLMULQDQ` (cached via `CpuInfo::host()`) |

### Backend Highlights & Safety Invariants

- **W^X `JitMemory` & I-cache:**
  - **macOS (`jit_memory_macos.cpp`):** Single `MAP_JIT` mapping (`exec_base == write_base`) with `thread_local` nested-depth `WriteScope` coalescing per-thread `pthread_jit_write_protect_np(0/1)` + `sys_icache_invalidate`.
  - **Linux (`jit_memory_linux.cpp`):** Dual-mapped `RX` + `RW` `MAP_SHARED` aliases over one anonymous `memfd_create("prism-jit", MFD_CLOEXEC)` fd (fallback: `shm_open` + immediate `shm_unlink`), zero `mprotect` syscalls or RWX windows; `__builtin___clear_cache` on AArch64.
- **Zero mid-TB `rsp` mutation on `x86_64`:** Scalar `CPOP`/`CLMUL` fallbacks save/restore `rax` via baseline SSE2 `movq xmm0, rax` / `movq rax, xmm0`, keeping `rsp` strictly 16-byte aligned and invariant throughout every TB body.
- **Inline `SoftTLB` fast path:** Diverts stores to slow path when `reservation_valid != 0` or on unaligned cross-page accesses (`(vaddr & 0xFFF) > 4096 - size`), indexes `tlb_ptr + (((vaddr >> 12) & 0x3FF) << 5)`, verifies `read_tag` / `write_tag`, and loads/stores via `vaddr + host_addend`. Cold `MemSlowStub` saves only `mem_slow_live_caller_masks[idx]`, invokes `load_slow`/`store_slow`/`cbo_zero`, checks `trap_pending | debug_exit_pending`, and asserts `tlb_reg == cpu->tlb_ptr` in Debug builds.
- **Inline `JumpCache` fast path (`EXIT_INDIRECT`):** Decrements `exec_budget` and exits if `<= 0` *before* probing `JumpCache` (guaranteeing serializing helpers that set `exec_budget = 0` always return to C++), indexes `jump_cache_ptr + (((next_pc >> 1) & 0x7FF) << 4)`, refreshes `cpu.pc_page_base = next_pc & ~0xFFF`, restores the default 512 B frame on mega-TBs, and tail-jumps directly to `tb_entry`.
- **Fail-safe flag reuse:** ARM64 (`LiveNzcv`) and `x86_64` (`LiveFlags`) reuse comparison flags across `SET_COND` → whitelisted flag-preserving ops → `BRANCH_COND` without redundant re-compares.
