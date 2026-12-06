# Phase 6B — SysV `x86_64` Host JIT Backend Implementation Plan

**Design Spec:** `docs/superpowers/specs/2026-12-07-phase6b-x86-64-jit-backend-design.md`  
**Target Branch:** `main` (direct commits, zero branch creation)  
**Code Style:** `.clang-format` clean, logical blank lines separating conceptual blocks, detailed explanatory comments, zero C++ exceptions in `src/`, zero warnings under `-Wall -Wextra -Wpedantic`.

---

## Task 1 — `X86_64Trampoline`, Shared Emitter Context, & Immediate Folding
- **`src/jit/x86_64/trampoline.{hpp,cpp}`**:
  - Implement `X86_64Trampoline final : public JitTrampoline` owning an isolated 1-page `JitMemory` buffer.
  - Constants: `kSavedRegsFrameBytes = 48`, `kSpillFrameBytes = 512`, `kDefaultRspFromRbp = 560`, `kMaxDynamicSpillFrameBytes = 32768`.
  - `enter_jit(CpuState* /* rdi */, void* /* rsi */)`: `push rbp; mov rbp, rsp`, save `rbx, r12..r15` into `[rbp - 8 .. rbp - 40]` with 8-byte alignment pad, `sub rsp, 560` (`RSP % 16 == 0`), pin `r12 = rdi`, `r13 = [r12 + kExecBudgetOffset]`, `r14 = non-null tlb_ptr` (fallback to static all-invalid `SoftTlbEntry` array), `jmp rsi`.
  - `exit_jit`: flush `r13` to `[r12 + kExecBudgetOffset]`, `lea rsp, [rbp - 48]` (O(1) unwind for both 512B and dynamic mega-TBs), restore `r15..r12, rbx`, `pop rbp`, `ret`.
- **`src/jit/x86_64/x86_64_emitter.hpp`**:
  - Verified `CpuState`, `SoftTlbEntry`, `JumpCacheEntry` offset constants + `static_assert`s.
  - `FoldSlot`, `X86_64FoldingPlan`, `LiveFlags`, `MemSlowStub`, `EmitCtx` (with `ReadTemp`, `DstReg`, `CommitDst`, `UsesDynamicFrame`, `PhysReg` -> `asmjit::x86::Gp` mapping).
- **`src/jit/x86_64/x86_64_folding.cpp`**:
  - `IsX86_64Imm32(uint64_t)` and `AnalyzeX86_64Folding(block, plan)` folding signed 32-bit immediates for 64-bit/32-bit ALU & CMP ops and 6-bit/5-bit immediate shifts, computing `elided_temps` and `is_branch_target`.

## Task 2 — `X86_64Backend` Lowering, Stubs, Direct Patching, & Target Wiring
- **`src/jit/x86_64/x86_64_lower.cpp`**:
  - Lower all ~40 `IrOp`s with dead-destination omission on pure ops (`loc.IsUnused()`).
  - Two-address non-aliasing binary ALU (`ADD`/`SUB`/`MUL`/`AND`/`OR`/`XOR`/`*_W` with `movsxd`), variable & immediate shifts (`SHL*`/`SHR*`), exact RISC-V `DIV*`/`REM*`/`MUL_H*`/`MUL_HSU` without `#DE`, `SEXT32`/`ZEXT32`, `SET_COND` + fail-safe `LiveFlags` EFLAGS reuse (`IrOpPreservesX86_64Flags` whitelisting `WRITE_GPR`/`WRITE_FPR`/`READ_GPR`/`READ_FPR`/`MOV`), `BRANCH_COND`, `GUEST_LOAD`/`GUEST_STORE`, `EXIT_DIRECT` (strict 5-byte `a.long_().jmp(...)` + `EmitRestoreDefaultSp` for mega-TBs), `EXIT_INDIRECT`, `EXIT_TRAP`, `CALL_HELPER`, and `FENCE` (`mfence`).
- **`src/jit/x86_64/x86_64_stubs.cpp`**:
  - Parallel-move-safe SysV 5-arg `EmitMoveArgsToCAbi` (`rdi=r12`, `rsi..r8`, cycle breaker `r10`).
  - `EmitConsumeBudget`, `EmitAllocateDynamicSp` (`lea rsp, [rbp - (48 + total_frame_bytes)]`), `EmitRestoreDefaultSp` (`lea rsp, [rbp - 560]`).
  - `EmitIndirectJumpCacheProbe` (2048-entry direct-mapped probe, `pc_page_base` refresh, optional stats, dynamic SP restore before `jmp r11`).
  - `EmitHelperCallAndTrapCheck` (lazy `instret` flush/re-anchor, `call r10`, `trap_pending` check, `#ifndef NDEBUG` `r14 == cpu->tlb_ptr` check with `int3`).
  - `EmitSoftTlbFastPath` (uses only `r10`/`r11`, returns single `host_ptr` register so `GUEST_STORE` has the other scratch reg free even when both `vaddr` and `val` are spilled).
  - `EmitOutOfLineStubs`: cold `MemSlowStub` live `caller_saved` (`RAX..R9`) save/restore with `RAX` return-value staging in `r10` when `RAX` is live across `GUEST_LOAD`; RIP-relative `lea` unchained direct stubs; budget, indirect, trap, and shared `exit_jit` tail stubs.
- **`src/jit/x86_64/x86_64_backend.{hpp,cpp}`**:
  - `X86_64Backend final : public JitBackend` compilation driver validating `aligned_frame_bytes <= kMaxDynamicSpillFrameBytes`, emitting entry budget guard + optional dynamic SP expansion + body + out-of-line stubs, relocating to base 0, and copying into `CodeCache`.
  - `PatchDirectJump`: validates ±2 GiB `int32_t` displacement from `patch_addr + 5`, atomically captures 5-byte `PatchBackup`, and patches `{0xE9, disp32_le}` via `CodeCache::PatchBytes` (unaligned-safe).
- **`CMakeLists.txt`**, **`src/jit/jit_target.hpp`**, **`src/jit/jit_target.cpp`**:
  - Register all 6 `src/jit/x86_64/*.cpp` sources under `x86_64|amd64`; enable `prism_diff_tests` on both `arm64|aarch64` and `x86_64|amd64`.
  - Flip `HostHasJitBackend()` to `true` for `PRISM_HOST_X86_64` and wire `X86_64Trampoline` + `X86_64Backend` in `jit_target.cpp`.
  - Commit Tasks 1–2 once formatted and clean.

## Task 3 — Host-Agnostic Test Reuse, Dedicated `x86_64` Tests, & CI Upgrade
- **`tests/diff/test_ir_vs_jit.cpp`**:
  - Replace direct `Arm64Trampoline`/`Arm64Backend`/`DisassembleArm64` uses with `GetSharedHostTrampoline()`, `CreateHostJitBackend()`, `Disassembler::DisassembleHost()`, and `HostTargetRegInfo()` helper so all 15 differential tests execute identically on ARM64 and `x86_64`; add an `x86_64` immediate-folding + `LiveFlags` disassembly check under `#elif defined(PRISM_HOST_X86_64)`.
- **`tests/unit/test_chaining.cpp`** & **`tests/unit/test_jit_runtime.cpp`**:
  - Generalize host-agnostic chaining tests in `test_chaining.cpp` to run on both ARM64 and `x86_64` via `JitTarget`.
  - Enable `SharedHostTrampolineAndBackendFactoryCompileAndRun` on both ARM64 and `x86_64`, and add dedicated `#elif defined(PRISM_HOST_X86_64)` unit tests in `test_jit_runtime.cpp`:
    1. Trampoline SysV ABI 16-byte alignment, spill slots, `r14` null fallback, and lazy `instret` overshoot.
    2. Cold `MemSlowStub` preserving all live `caller_saved` (`RAX..R9`, aggressively poisoned via x86_64 inline asm) including `RAX` live across `GUEST_LOAD`, fast-path SoftTLB hit, and dead-`dst` trapping load.
    3. Dynamic spill frames `> 512 B` and `> 4096 B` with `CALL_HELPER` 16B alignment, direct 5-byte `JMP rel32` chaining, indirect `JumpCache` chaining, `pcrel` cross-page exit, mid-TB trap unwind via `lea rsp, [rbp - 48]`, entry budget expiry, and `> 32 KiB` `JIT_ERROR` rejection.
    4. `mfence` lowering (`0F AE F0`) and 5-byte unaligned `PatchDirectJump` / `UnpatchDirectJump` + `PatchBackup` error atomicity.
- **`.github/workflows/ci.yml`**:
  - Upgrade `linux-x86_64` job (`ubuntu-26.04`) to build and run full Release + Debug + ASan+UBSan CTest (unit + `prism_diff_tests`).
- Format, verify macOS ARM64 build & CTest cleanly, commit Task 3.

## Task 4 — Native `x86_64` Lima VM (`prism-linux-x64`) Full-Stack Verification
- Create dedicated `prism-linux-x64` VM (`limactl start --tty=false --name=prism-linux-x64 --arch=x86_64 --vm-type=qemu`) without touching `coro-http` or `prism-linux`.
- Provision build tools (`build-essential cmake ninja-build pkg-config curl zip unzip tar git device-tree-compiler gdb-multiarch python3-pytest python3-pytest-xdist opensbi`) and persistent `~/vcpkg` on native VM ext4.
- Copy clean source archive & guest workloads to native `~/prism-rv` and `~/prism-rv-workloads`.
- Build Release, Debug (`#ifndef NDEBUG`), and ASan+UBSan (`0` GCC warnings) and pass 100% of `ctest` (all unit tests + all 15 `prism_diff_tests` + `dtc` validation).
- Run `test_riscv_tests.py` (427/427 `jit` + `ir-interp`), `test_gdb_stub.py` (`gdb-multiarch`), `test_linux_boot.py` (`--smp 1` & `--smp 3`), and `test_xv6.py` / `test_xv6_smp.py` (`--smp 3` as feasible under QEMU emulation).
- Fix and commit any x86_64 findings, re-sync & re-verify, then stop (do NOT delete) `prism-linux-x64`.

## Task 5 — macOS ARM64 Regression & Fresh `pro` Whole-Branch Code Review
- Run `clang-format --dry-run --Werror` across all Phase 6B touched files.
- Run macOS ARM64 Release / Debug / ASan+UBSan CTest + 430 fast system tests (confirm zero ARM64 regressions).
- Dispatch a fresh `pro` `research` subagent to audit the entire Phase 6B diff against the spec; fix any Critical/Important findings, re-verify on macOS (and in `prism-linux-x64` if x86_64 code changed), and present the final report.
