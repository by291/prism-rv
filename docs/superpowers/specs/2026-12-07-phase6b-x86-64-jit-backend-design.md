# Phase 6B — SysV `x86_64` Host JIT Backend Design

**Date:** 2026-12-07  
**Status:** Approved  
**Scope:** Complete SysV `x86_64` JIT trampoline and modular `X86_64Backend` (`asmjit::x86::Assembler`), host-agnostic `prism_diff_tests` & `test_chaining`/`test_jit_runtime` enablement on `x86_64`, `HostHasJitBackend()` flip, `linux-x86_64` CI upgrade to full JIT + diff tests, and full end-to-end verification in a dedicated `x86_64` Lima VM (`prism-linux-x64`).

---

## 1. Intent & Goals

Tracks 6–7 and Phase 6A prepared every host-agnostic JIT pillar (`JitMemory` Linux dual-mapping, `PatchBackup` + `CodeCache::PatchBytes`, `JitTrampoline` base class, `JitTarget` factory, Capstone `x86` disassembly, `MakeX86_64TargetRegInfo()` with half-open intervals, 2-address `tie_dst_to_src1`, `RCX`/`RAX|RDX` clobber masks, and cold `MemSlowStub` live caller-saved masks). Phase 6B delivers the native `x86_64` JIT backend at feature and optimization parity with `Arm64Backend`.

### Goals
1. **Complete SysV `x86_64` Trampoline (`src/jit/x86_64/trampoline.{hpp,cpp}`)**:
   - Dedicated isolated 1-page `JitMemory` buffer (survives `CodeCache::Reset()`).
   - Fixed VM register pinning (`R12 = CpuState*`, `R13 = exec_budget`, `R14 = non-null SoftTlbEntry*` with static all-invalid fallback).
   - Strict SysV 16-byte stack alignment (`RSP % 16 == 0` at TB entry and before every `call r10`).
   - `RBP`-anchored stack unwinding (`lea rsp, [rbp - 48]` in `exit_jit`) supporting both the default `512 B` spill frame and dynamic mega-TB frames up to `32 KiB`.
2. **Modular `X86_64Backend` (Parity with `Arm64Backend` — Option A)**:
   - Mirror the clean 5-unit architecture under `src/jit/x86_64/`:
     - `x86_64_emitter.hpp` (shared offsets, `X86_64FoldingPlan`, `LiveFlags`, `MemSlowStub`, `EmitCtx`)
     - `x86_64_folding.cpp` (signed 32-bit immediate folding for ALU/CMP, 6-bit/5-bit immediate shift folding, `elided_temps`, branch-target join map)
     - `x86_64_lower.cpp` (full flat-IR lowering across all ~40 `IrOp`s, 2-address non-aliasing lowering, exact RISC-V `DIV*`/`REM*`/`MUL_HSU` semantics without `#DE`, fail-safe `LiveFlags` EFLAGS reuse, `mfence` for `FENCE`)
     - `x86_64_stubs.cpp` (parallel-move-safe SysV 5-arg C-ABI marshaling `rdi/rsi/rdx/rcx/r8`, lazy `instret` sync + `call r10` + `#ifndef NDEBUG` `r14 == cpu->tlb_ptr` check, inline SoftTLB fast path, cold `MemSlowStub` live caller-saved save/restore with `RAX` return-value staging, 2048-entry `JumpCache` probe, RIP-relative `lea` unchained direct stubs)
     - `x86_64_backend.{hpp,cpp}` (compilation driver, `total_frame_bytes` validation `<= 32 KiB`, 5-byte `0xE9 rel32` `PatchDirectJump` with `PatchBackup` + ±2 GiB range check)
3. **Full Integration & Cross-Architecture Test Reuse**:
   - Wire `src/jit/x86_64/*` in `CMakeLists.txt`, `src/jit/jit_target.hpp` (`HostHasJitBackend() == true` on `PRISM_HOST_X86_64`), and `src/jit/jit_target.cpp`.
   - Generalize `tests/diff/test_ir_vs_jit.cpp` (`prism_diff_tests`) and core chaining/runtime tests in `tests/unit/test_chaining.cpp` / `tests/unit/test_jit_runtime.cpp` to run through `GetSharedHostTrampoline()` + `CreateHostJitBackend()` + `Disassembler::DisassembleHost()` on **both ARM64 and `x86_64`**, plus add dedicated `x86_64` runtime tests (cold `MemSlowStub` preserving `RAX..R9`, dynamic `> 512 B` & `> 4096 B` spill frames with direct/indirect chaining and mid-TB traps, 5-byte unaligned `JMP rel32` chaining/unchaining).
   - Enable `prism_diff_tests` on `x86_64` in `CMakeLists.txt` and upgrade `.github/workflows/ci.yml` `linux-x86_64` job to Release + Debug + ASan/UBSan full JIT + diff CTest.
4. **Full End-to-End Verification in Dedicated `x86_64` Lima VM (`prism-linux-x64`)**:
   - Boot a dedicated Ubuntu `x86_64` Lima VM (`prism-linux-x64` via official `limactl start --arch=x86_64 --vm-type=qemu`, without touching `coro-http` or `prism-linux`) and build/run natively on VM ext4:
     - Release, Debug (`#ifndef NDEBUG`), and ASan+UBSan full CTest (all unit + diff tests, 0 GCC warnings).
     - `test_riscv_tests.py` (427/427 `jit` + `ir-interp`), `test_gdb_stub.py` (`gdb-multiarch`), `test_linux_boot.py` (`--smp 1` & `--smp 3`), and `test_xv6_smp.py` (or `test_xv6.py` + SMP unit/integration checks as timing allows under QEMU x86_64).

### Non-Goals
- Windows x64 ABI (`RCX/RDX/R8/R9` + shadow space) — Phase 6B targets SysV AMD64 ABI (Linux x86_64 and macOS x86_64).
- AVX2/SSE native FP lowering — `RV64F`/`RV64D` continue using the existing SoftFloat-3 C-ABI helpers and GPR-width `READ_FPR`/`WRITE_FPR` paths (matching `Arm64Backend`).
- New RISC-V extensions (`Zba`/`Zbb`/`Zbc`/`Zbs` is Phase 6C).

---

## 2. SysV `x86_64` Register & Stack Frame Architecture

### 2.1 Register Map (Coordinated with `MakeX86_64TargetRegInfo()`)

| Register | Encoding | Role inside Compiled TB |
|---|---|---|
| `RAX`, `RCX`, `RDX`, `RSI`, `RDI`, `R8`, `R9` | `0, 1, 2, 6, 7, 8, 9` | `TargetRegInfo::caller_saved` (7 allocatable GPRs; saved only in cold `MemSlowStub`s if live across guest memory ops) |
| `RBX`, `R15` | `3, 15` | `TargetRegInfo::callee_saved` (2 allocatable GPRs; preserved across `CALL_HELPER`) |
| `R10`, `R11` | `10, 11` | Backend intra-instruction scratch registers (never allocated by `RegAlloc`) |
| `R12` | `12` | Fixed `CpuState*` base pointer (`gpr[32]` at `[r12 + 0]`, `fpr[32]` at `[r12 + kFprOffset]`) |
| `R13` | `13` | Fixed signed remaining `exec_budget` (`int64_t`) |
| `R14` | `14` | Fixed non-null `SoftTlbEntry*` table pointer (fallback to static all-invalid table when `cpu.tlb_ptr == nullptr`) |
| `RBP` | `5` | Fixed frame pointer anchored to `{saved_rbp}` for O(1) dynamic frame unwind |
| `RSP` | `4` | 16-byte-aligned stack pointer (`RSP % 16 == 0` on TB entry & before every `call r10`) |

### 2.2 Trampoline & Dynamic Spill Frame Layout

```text
High addresses
+-----------------------------------------------------+ <-- Caller RSP before `call enter_jit` (RSP % 16 == 0)
| Return address pushed by `call enter_jit` (8 B)     |
+-----------------------------------------------------+ <-- RSP on entry to `enter_jit` (RSP % 16 == 8)
| [rbp + 0]   saved rbp (8 B)                         | <-- RBP (`push rbp; mov rbp, rsp` -> RBP % 16 == 0)
| [rbp - 8]   saved rbx                               |
| [rbp - 16]  saved r12                               |  kSavedRegsFrameBytes = 48 B
| [rbp - 24]  saved r13                               |  (5 callee-saved GPRs = 40 B + 8 B alignment pad)
| [rbp - 32]  saved r14                               |
| [rbp - 40]  saved r15                               |
| [rbp - 48]  8-byte alignment pad                    | <-- `exit_jit` restores `lea rsp, [rbp - 48]`
+-----------------------------------------------------+
| [rsp + spill .. rsp + spill + save - 8]             |  Cold `MemSlowStub` live caller-saved area (<= 64 B)
| [rsp + 0     .. rsp + spill - 8]                    |  Spill slots (default frame = 512 B -> RSP = RBP - 560;
|                                                     |  mega-TB dynamic frame <= 32768 B -> RSP = RBP - (48 + N))
+-----------------------------------------------------+ <-- RSP during TB & before `call r10` (RSP % 16 == 0!)
Low addresses
```

- **Constants in `X86_64Trampoline`:**
  - `kSavedRegsFrameBytes = 48` (40 B saved regs + 8 B pad; keeps `RBP - 48` 16-byte aligned).
  - `kSpillFrameBytes = 512` (default frame; `kDefaultRspFromRbp = 560`).
  - `kMaxDynamicSpillFrameBytes = 32768` (`32 KiB`, matching `Arm64Trampoline`).
- **Normal TB (`total_frame_bytes <= 512`):** Zero prologue and zero epilogue stack instructions.
- **Mega-TB (`512 < total_frame_bytes <= 32768`):**
  - After entry budget guard (`test r13, r13; jle exit_budget_label`), emit `lea rsp, [rbp - (48 + total_frame_bytes)]` (single instruction, zero scratch regs, preserves `EFLAGS` and 16-byte alignment).
  - Immediately before any tail-chaining transfer (`EXIT_DIRECT` 5-byte `jmp rel32`, or `JumpCache` hit `jmp r11`), emit `lea rsp, [rbp - 560]` (single instruction, preserves `rax`, `r11`, and `EFLAGS`).
  - All exits returning to `exit_jit` (budget, unchained direct, indirect miss, traps) need zero stack adjustment because `exit_jit` runs `lea rsp, [rbp - 48]`.

---

## 3. Codegen Details & Hazard Prevention

### 3.1 Immediate Folding (`x86_64_folding.cpp`)
- `IsX86_64Imm32(uint64_t val)`: true iff `static_cast<int64_t>(val)` fits in signed `int32_t` (`INT32_MIN..INT32_MAX`).
- Folded ops:
  - 64-bit `ADD`, `SUB`, `AND`, `OR`, `XOR`, `SET_COND`, `BRANCH_COND`: fold `int32_t` immediate (`SRC2` preferred, or `SRC1` for commutative ops and swapped comparisons).
  - 32-bit `ADD_W`, `SUB_W`: fold any constant (`static_cast<int32_t>(static_cast<uint32_t>(val))` always fits `imm32`!).
  - Shifts `SHL`, `SHR_U`, `SHR_S` (mask `& 63`) and `SHL_W`, `SHR_UW`, `SHR_SW` (mask `& 31`): always fold `SRC2` constant into `shl/shr/sar reg, imm8` (eliding `src2` so `RegAlloc` automatically skips the `RCX` clobber!).
- `CONST_I64` temps whose uses are 100% folded are marked in `elided_temps` (zero register/spill cost).

### 3.2 Two-Address & Fixed-Register Lowering (`x86_64_lower.cpp`)
- **Two-address ALU (`ADD`, `SUB`, `MUL`, `AND`, `OR`, `XOR`, `*_W`):**
  - If `dst == src1`: emit `op dst, src2` directly (zero moves — the common case via `tie_dst_to_src1`).
  - Else if commutative and `dst == src2`: emit `op dst, src1` directly (zero moves).
  - Else if non-commutative (`SUB`/`SUB_W`) and `dst == src2`: stage via `r10` (`mov r10, src1; sub r10, src2; mov dst, r10`) so `src2` is never clobbered before use.
  - Else: `mov dst, src1; op dst, src2`.
  - For 32-bit `*_W` ops: compute on 32-bit sub-registers (`d.r32()`) and finish with `movsxd d, d.r32()`.
- **Variable Shifts (`SHL*`/`SHR*` when `src2` not folded):**
  - Move `src1` into `w = (!dst_spilled && !dst_unused && dst != rcx && dst != src2) ? dst : r10`.
  - Move `src2` into `rcx` (guaranteed unaliased with live crossing temps by `clobber_mask = (1ULL << kRcx)`).
  - Emit `shl/shr/sar w, cl` (or `w.r32(), cl` + `movsxd w, w.r32()`), then `CommitDst`.
- **Division, Remainder, & High Multiply (`DIV*`, `REM*`, `MUL_H*`):**
  - `clobber_mask = (1ULL << kRax) | (1ULL << kRdx)` guarantees `RAX`/`RDX` are free of live crossing temps.
  - Stage `src2` into `r11` FIRST, then `src1` into `rax` (immune to `src2 == RAX`/`RDX` or `src1 == RDX`).
  - Explicit RISC-V edge guards before `idiv`/`div`:
    - `DIV`/`REM`/`DIV_W`/`REM_W`: `test r11, r11; jz zero_case` (returns `-1` / `dividend`), plus `INT_MIN / -1` check (returns `INT_MIN` / `0`), then `cqo`/`cdq` + `idiv r11` (32-bit `r11d` + `movsxd`).
    - `DIV_U`/`REM_U`/`DIV_UW`/`REM_UW`: `test r11, r11; jz zero_case` (returns `~0ULL` / `dividend`), then `xor edx, edx` + `div r11` (32-bit `r11d` + `movsxd`).
    - `MUL_H`: `imul r11` -> result in `rdx`. `MUL_HU`: `mul r11` -> result in `rdx`.
    - `MUL_HSU`: save `r10 = rax` before `mul r11` (`rdx = high64(u64(a)*u64(b))`), then `sar r10, 63; and r10, r11; sub rdx, r10` -> branchless exact `high64(i64(a)*u64(b))`.
- **Fail-Safe `LiveFlags` (EFLAGS Reuse):**
  - `SET_COND` emits `cmp` + `set<cc> d.r8(); movzx d.r32(), d.r8()` (note: `movzx` does NOT touch `EFLAGS`!) and records `ctx.live_flags = {inst.dst, x86_cc}`.
  - Whitelist `IrOpPreservesX86_64Flags`: `WRITE_GPR`, `WRITE_FPR`, `READ_GPR`, `READ_FPR`, `MOV` (specifically excludes `CONST_I64` so `CONST_I64(0)` can safely emit compact `xor r32, r32`).
  - Cleared automatically at every branch join target (`is_branch_target[idx] != 0`) and after every non-whitelisted instruction.
- **Memory Barrier:** `IrOp::FENCE` lowers to `mfence`.
- **Dead Destinations (`loc.IsUnused()`):** Pure ops return early (zero code emitted); `GUEST_LOAD` and `CALL_HELPER` still execute for trap/MMIO/architectural side effects and drop their result.

### 3.3 Runtime Boundaries & Stubs (`x86_64_stubs.cpp`)
- **SysV C-ABI Argument Marshaling (`EmitMoveArgsToCAbi`):**
  - Maps `{CpuState*, a0, a1, a2, a3}` -> `{rdi, rsi, rdx, rcx, r8}`.
  - Parallel-move cycle breaker uses `r10` to break any permutation cycle across `{rsi, rdx, rcx, r8}`, loads spilled args next, optionally zeroes unused arg slots, and sets `mov rdi, r12` last (so `rdi` can still serve as an argument source during phase 1!).
- **Inline SoftTLB Fast Path (`EmitSoftTlbFastPath`):**
  - Uses only `r10` and `r11`, returning a single host address register (`host_ptr` = `vaddr + host_addend`) so `GUEST_STORE` has the other scratch register free even when BOTH `vaddr` and `val` are spilled.
  - Preserves all `caller_saved` registers (`RAX..R9`) before any branch to `slow_label`.
- **Cold `MemSlowStub` Live `caller_saved` Preservation:**
  - Saves every reg in `mem_slow_live_caller_masks[stub.inst_idx]` to `[rsp + spill_bytes + k*8]` BEFORE `EmitMoveArgsToCAbi`.
  - On `GUEST_LOAD`, if `(live_mask & (1ULL << kRax)) != 0ULL`, stages `mov r10, rax` BEFORE restoring `live_mask`, then commits `r10`; otherwise restores `live_mask` first and commits `rax`.
  - On `GUEST_STORE`, restores `live_mask` immediately after `EmitHelperBlrAndTrapCheck`.
- **Debug `r14` (`tlb_ptr`) Invariant (`#ifndef NDEBUG`):**
  - After every non-trapping helper call (`trap_pending == 0`) with `r13 > 0`, verify `cpu->tlb_ptr == nullptr || cpu->tlb_ptr == r14`, triggering `int3` on violation (mirroring ARM64's `brk #0x544C`).
- **Direct Patching (`EXIT_DIRECT` + `PatchDirectJump`):**
  - `EXIT_DIRECT` binds `direct_patch_labels[slot]` and emits `a.long_().jmp(ctx.direct_stub_labels[slot])` (strictly 5-byte `0xE9 rel32`).
  - `X86_64Backend::PatchDirectJump` checks `int64_t delta = dst - (src + 5)` fits in `[INT32_MIN, INT32_MAX]`, captures 5 original bytes into `PatchBackup` (atomic on error), and writes `{0xE9, disp32_le}` via `CodeCache::PatchBytes` (no alignment restriction!).
  - Unchained `direct_stub_labels[slot]` computes `exit_slot_addr` via RIP-relative `lea r10, [rip + direct_patch_labels[slot]]`.

---

## 4. Verification Plan

1. **Host-Agnostic Test Upgrades:**
   - Refactor `tests/diff/test_ir_vs_jit.cpp` (`prism_diff_tests`) to use `GetSharedHostTrampoline()`, `CreateHostJitBackend()`, and `Disassembler::DisassembleHost()`, adding an `x86_64` immediate-folding & `LiveFlags` disassembly check parallel to ARM64's.
   - Refactor host-agnostic tests in `tests/unit/test_chaining.cpp` and `tests/unit/test_jit_runtime.cpp`, and add dedicated `X86_64Backend` unit tests (cold `MemSlowStub` clobbering `RAX..R9` via x86_64 inline asm, dynamic spill frames `> 512 B` & `> 4096 B` with direct/indirect chaining & mid-TB traps, 5-byte unaligned `PatchDirectJump`/`UnpatchDirectJump`, `mfence` emission check, `> 32 KiB` rejection).
2. **Dedicated `x86_64` Lima VM (`prism-linux-x64`):**
   - Create `prism-linux-x64` (`limactl start --tty=false --name=prism-linux-x64 --arch=x86_64 --vm-type=qemu`, Ubuntu `x86_64`), install build tools + persistent `~/vcpkg` on native ext4 (zero host-mount building).
   - Run Release, Debug (`#ifndef NDEBUG`), and ASan+UBSan builds + full `ctest` (all unit + diff tests, 0 GCC warnings).
   - Run `test_riscv_tests.py` (427/427 `jit` + `ir-interp`), `test_gdb_stub.py` (`gdb-multiarch`), `test_linux_boot.py` (`--smp 1` & `--smp 3`), and `test_xv6.py` / `test_xv6_smp.py` (`--smp 3` as feasible under QEMU emulation).
   - Stop and preserve `prism-linux-x64` (never touch `coro-http` or `prism-linux`).
3. **macOS ARM64 Regression + CI Update + Fresh `pro` Review:**
   - Re-verify macOS ARM64 Release / Debug / ASan+UBSan CTest + 430 fast system tests + `clang-format --dry-run --Werror`.
   - Upgrade `.github/workflows/ci.yml` `linux-x86_64` job to run Release + Debug + ASan+UBSan with full JIT + `prism_diff_tests`.
   - Run fresh `pro` whole-branch review and fix all Critical/Important findings.
