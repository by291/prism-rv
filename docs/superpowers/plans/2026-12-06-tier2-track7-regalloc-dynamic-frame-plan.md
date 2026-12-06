# Tier 2 Track 7 Implementation Plan — Cross-Architecture `RegAlloc` Upgrade & Dynamic Spill Frame

> **Spec:** `docs/superpowers/specs/2026-12-06-tier2-cross-platform-jit-design.md` (Part B)
> **Branch:** Direct on `main` (never create/switch branches)
> **Code Style:** `.clang-format` clean, logical blank lines separating conceptual blocks, detailed explanatory comments, zero C++ exceptions in `src/`, zero warnings under `-Wall -Wextra -Wpedantic`.

---

## Task 1 — `TargetRegInfo` (`OpRegConstraint` + `MakeX86_64TargetRegInfo`) & Upgraded `RegAlloc`

**Files:**
- Modify: `src/jit/target_reg_info.hpp`:
  - Add `OpRegConstraint` (`clobber_mask`, `fixed_dst`, `fixed_src1`, `fixed_src2`, `tie_dst_to_src1`, `early_clobber_dst`).
  - Add `preserve_caller_saved_in_mem_slow_stub` (default `false` so synthetic tests without slow-stub support remain conservative) and `std::array<OpRegConstraint, static_cast<size_t>(IrOp::COUNT)> op_constraints{}` to `TargetRegInfo`.
  - Update `MakeArm64TargetRegInfo()` (`preserve_caller_saved_in_mem_slow_stub = false` initially until Task 2 wires `Arm64Backend`'s slow-stub save/restore, `early_clobber_dst = true` on `DIV*`/`REM*`).
  - Add `MakeX86_64TargetRegInfo()` (SysV `x86_64` register pools + 2-addr `tie_dst_to_src1` + `RAX|RDX` `DIV`/`REM`/`MUL_H` + `RCX` shifts + `preserve_caller_saved_in_mem_slow_stub = true`).
- Modify: `src/jit/reg_alloc.hpp`, `src/jit/reg_alloc.cpp`:
  - Add `TempLocation::IsUnused() const noexcept` (`!is_spilled && reg == kNoPhysReg`).
  - Add `mem_slow_live_caller_masks` (`std::vector<uint64_t>`) and `max_mem_slow_save_bytes` (`uint32_t`) to `RegAllocResult`.
  - Implement dead-destination omission (`read_count[t] == 0` -> no interval), half-open `[start, end)` expiration with `early_clobber_dst` guard, `clobber_mask` exclusion (ignoring `RCX` clobber on elided immediate shifts), `preferred_reg` (`fixed_dst` / `tie_dst_to_src1` / `fixed_src*`), and cold-path `mem_slow_live_caller_masks` computation.
- Modify: `src/jit/arm64/arm64_emitter.hpp`, `src/jit/arm64/arm64_lower.cpp` (guard `loc.IsUnused()` in `DstReg`, `CommitDst`, and pure-op early skip so dead definitions emitted before Task 2 remain 100% safe).
- Modify: `tests/unit/test_reg_alloc.cpp`:
  - Upgrade `VerifyAllocationInvariants` to validate half-open intervals, `early_clobber_dst`, `clobber_mask`, dead-dst `IsUnused()`, and exact `mem_slow_live_caller_masks`.
  - Update `EmptyBlockAndUnusedTemps` for dead-dst `IsUnused()`.
  - Add targeted unit tests for:
    1. Dead-destination omission (never steals regs or evicts live temps).
    2. Half-open `[start, end)` source reuse vs `early_clobber_dst` protection.
    3. `MakeX86_64TargetRegInfo()`: `tie_dst_to_src1` (`dst == src1`), `RAX|RDX` clobber avoidance across `DIV`/`REM`/`MUL_H`, `RCX` clobber avoidance on variable shift vs no clobber when shift amount is elided, and cold-path `GUEST_LOAD`/`GUEST_STORE` keeping crossing temps in `caller_saved` with exact `mem_slow_live_caller_masks`.

**Verification:** `clang-format`, Release CTest.

---

## Task 2 — `Arm64Backend` Cold-Path `MemSlowStub` Caller-Save Preservation & Dynamic Spill Frame (`> 512B`)

**Files:**
- Modify: `src/jit/target_reg_info.hpp`:
  - Enable `preserve_caller_saved_in_mem_slow_stub = true` in `MakeArm64TargetRegInfo()`.
- Modify: `src/jit/arm64/trampoline.hpp`, `src/jit/arm64/trampoline.cpp`:
  - Document `kSpillFrameBytes = 512` as the default trampoline frame; add `kMaxDynamicSpillFrameBytes = 32768`.
  - Replace `add sp, sp, kSpillFrameBytes` in `exit_jit` with `mov sp, x29` so any dynamic TB spill frame unwinds cleanly (including mid-TB traps).
- Modify: `src/jit/arm64/arm64_emitter.hpp`:
  - Add `size_t inst_idx = 0;` to `MemSlowStub`.
  - Add `uint32_t total_frame_bytes = 0;` and `bool uses_dynamic_frame() const noexcept` (`total_frame_bytes > Arm64Trampoline::kSpillFrameBytes`) to `EmitCtx`.
  - Add helper `EmitRestoreDefaultSp(EmitCtx& ctx)` (emits `sub sp, x29, #512` iff `uses_dynamic_frame()`).
- Modify: `src/jit/arm64/arm64_backend.cpp`:
  - Compute `total_frame_bytes = AlignUp16(regalloc.spill_bytes_needed + regalloc.max_mem_slow_save_bytes)` and validate `<= kMaxDynamicSpillFrameBytes` (32 KiB) instead of `<= 512`.
  - After entry budget check, if `total_frame_bytes > 512`, emit `sub sp, x29, #total_frame_bytes` (handling both 12-bit imm and general `movz + sub`).
- Modify: `src/jit/arm64/arm64_lower.cpp`, `src/jit/arm64/arm64_stubs.cpp`:
  - Record `idx` on each `MemSlowStub`.
  - Before `EXIT_DIRECT` patchable `B` and `EmitIndirectJumpCacheProbe` `br x28` hit, call `EmitRestoreDefaultSp(ctx)` (zero instructions on normal `<= 512B` TBs!).
  - In `EmitOutOfLineStubs`: save/restore `live_mask = regalloc.mem_slow_live_caller_masks[stub.inst_idx]` at `[sp, #spill_bytes + k*8]` using `stp`/`ldp` for `off <= 504` and `str`/`ldr` for `504 < off <= 32760`, preserving `load_slow`'s `x0` return value via `x16` whenever bit 0 (`x0`) is live across `GUEST_LOAD`.
- Modify: `tests/unit/test_jit_runtime.cpp`:
  - Add `Arm64BackendColdMemSlowStubPreservesLiveCallerSavedIncludingX0`: 12 live temps crossing `GUEST_LOAD` + `GUEST_STORE` (asserting live caller-saved mask includes `x0`!), verifying fast-path hit, aggressive caller-clobbering slow-path miss, dead-`dst` faulting load, and mid-TB trap unwinding.
  - Add `Arm64BackendDynamicSpillFrameExceeds512BytesAndChainsCleanly`: synthetic mega-TB forcing `> 70` simultaneous spilled temps (`spill_bytes > 560B`), verifying compilation without `JIT_ERROR`, `CALL_HELPER` ABI alignment, exact preservation of all 70+ values, and direct chaining into a normal TB.

**Verification:** `clang-format`, Release CTest, Debug CTest.

---

## Task 3 — Full Verification & Fresh `pro` Whole-Branch Code Review

1. Run `clang-format --dry-run --Werror` across all Track 7 files.
2. Run Release CTest, Debug CTest (`#ifndef NDEBUG` active), ASan+UBSan CTest, 430 fast system tests (`riscv-tests` + GDB + Linux boot), and `test_xv6_smp.py`.
3. Dispatch a fresh `pro` whole-branch code reviewer across all Track 7 commits against Part B of `docs/superpowers/specs/2026-12-06-tier2-cross-platform-jit-design.md`.
4. Fix any Critical/Important findings immediately and re-verify, then present Track 7 completion report + any Minor items to the user and **STOP** awaiting explicit confirmation.
