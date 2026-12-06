# Tier 2 Track 6 Implementation Plan — JIT Host OS & Host ISA Decoupling

> **Spec:** `docs/superpowers/specs/2026-12-06-tier2-cross-platform-jit-design.md` (Part A)
> **Branch:** Direct on `main` (never create/switch branches)
> **Code Style:** `.clang-format` clean, logical blank lines separating conceptual blocks, detailed explanatory comments, zero C++ exceptions in `src/`, zero warnings under `-Wall -Wextra -Wpedantic`.

---

## Task 1 — Dual-View `JitMemory` + `jit_memory_linux.cpp` + Generalized `CodeCache::PatchBytes`

**Files:**
- Modify: `src/jit/jit_memory.hpp`, `src/jit/jit_memory_macos.cpp`
- Create: `src/jit/jit_memory_linux.cpp`
- Modify: `src/jit/code_cache.hpp`, `src/jit/code_cache.cpp`
- Modify: `src/jit/arm64/trampoline.cpp`, `src/jit/arm64/arm64_backend.cpp`, `src/jit/tb_cache.cpp` (temporary bridge for `PatchBytes` / `WriteScope` until Task 2 completes `UnpatchDirectJump`)
- Modify: `CMakeLists.txt` (OS dispatch for `jit_memory_macos.cpp` vs `jit_memory_linux.cpp` + host arch detection `PRISM_HOST_ARM64` / `PRISM_HOST_X86_64`)
- Modify: `tests/unit/test_jit_runtime.cpp` (update `JitMemory` & `CodeCache` tests for `ExecBase()`/`WritableBase()`/`ToWritable()`, `WriteScope(mem)`, `PatchBytes`/`ReadBytes` at 1B/4B/5B unaligned/aligned offsets, `BeginBatchPatch()`)

**Verification:** `clang-format`, Release CTest (218+ pass).

---

## Task 2 — Variable-Length `PatchBackup` + `JitBackend::UnpatchDirectJump` + `CompiledTb` / `CachedTb` Separation

**Files:**
- Modify: `src/jit/jit_backend.hpp` (add `HostArch`, `PatchBackup`, `JitBackend::Arch()`, `PatchDirectJump(..., PatchBackup*)`, `UnpatchDirectJump(...)`; strip `TbCache`-internal fields from `CompiledTb`)
- Create: `src/jit/jit_backend.cpp` (default `JitBackend::UnpatchDirectJump` implementation)
- Modify: `src/jit/arm64/arm64_backend.hpp`, `src/jit/arm64/arm64_backend.cpp` (`Arch()`, `PatchDirectJump` with `PatchBackup` capture via `CodeCache::ReadBytes` + `PatchBytes`)
- Modify: `src/jit/tb_cache.hpp`, `src/jit/tb_cache.cpp` (introduce `CachedTb` replacing `TbRecord`; replace `orig_insn` + `CodeCache::PatchU32` + `JitMemory::WriteScope` with `PatchBackup` + `backend_.PatchDirectJump/UnpatchDirectJump` + `code_cache_.BeginBatchPatch()`; replace `>> 2` in `PtrHash` with byte-granular avalanche hash)
- Modify: `src/machine/execution_engine.cpp` (update `CompiledTb*` cache pointers to `CachedTb*`; replace `>> 2` in `edge_hot_` with byte-granular avalanche hash)
- Modify: `CMakeLists.txt` (add `src/jit/jit_backend.cpp`)
- Modify: `tests/unit/test_chaining.cpp`, `tests/unit/test_jit_runtime.cpp` (update for `CachedTb` + `PatchBackup`, add mock 5-byte unaligned `x86_64`-style `jmp rel32` chaining/unchaining unit test in `test_chaining.cpp`)

**Verification:** `clang-format`, Release CTest.

---

## Task 3 — `JitTrampoline` Abstraction, Shared Process-Wide Instance, `JitTarget` Factory, & `Disassembler::DisassembleHost`

**Files:**
- Create: `src/jit/jit_trampoline.hpp`, `src/jit/jit_trampoline.cpp` (`JitTrampoline` base with non-virtual `Enter()` `instret` accounting + pure-virtual `EnterRaw()` / accessors)
- Modify: `src/jit/arm64/trampoline.hpp`, `src/jit/arm64/trampoline.cpp` (`Arm64Trampoline final : public JitTrampoline`)
- Modify: `src/jit/arm64/arm64_backend.hpp`, `src/jit/arm64/arm64_backend.cpp` (accept `const JitTrampoline&`)
- Create: `src/jit/jit_target.hpp`, `src/jit/jit_target.cpp` (`CurrentHostArch()`, `JitBackendOptions`, `GetSharedHostTrampoline()`, `CreateHostJitBackend(...)`)
- Modify: `vcpkg.json` (add `"x86"` to Capstone features)
- Modify: `src/debug/disassembler.hpp`, `src/debug/disassembler.cpp` (add `DisassembleX86_64` and `DisassembleHost(HostArch, ...)`)
- Modify: `src/machine/execution_engine.cpp` (remove all `#include "jit/arm64/..."`, use `GetSharedHostTrampoline()`, `CreateHostJitBackend()`, and `Disassembler::DisassembleHost(backend_->Arch(), ...)`)
- Modify: `CMakeLists.txt` (add `src/jit/jit_trampoline.cpp`, `src/jit/jit_target.cpp`, link `prism_debug` to `HostArch` header cleanly)
- Modify: `tests/unit/test_core.cpp`, `tests/unit/test_jit_runtime.cpp` (add `DisassembleX86_64` / `DisassembleHost` tests, `GetSharedHostTrampoline()` identity & multi-call tests)

**Verification:** `clang-format`, Release CTest.

---

## Task 4 — Native Linux Lima VM Verification (`jit_memory_linux.cpp`) + Full macOS Verification + Fresh `pro` Code Review

1. Create a dedicated Lima Linux VM (`prism-linux`, leaving existing user VMs untouched), natively compile & run a Linux verification test against `src/jit/jit_memory_linux.cpp` + `src/jit/code_cache.cpp` (verifying `memfd_create` dual `RX`/`RW` mapping, `ExecBase() != WritableBase()`, `ToWritable()`, `PatchBytes`/`ReadBytes`, I-cache flush, and direct execution of emitted Linux host code), then stop and retain `prism-linux` for future Linux / Phase 6 testing.
2. Run `clang-format --dry-run --Werror`, Release CTest, Debug CTest, ASan+UBSan CTest, 430 fast system tests, and `test_xv6_smp.py`.
3. Dispatch a fresh `pro` whole-branch code reviewer across Track 6 commits against `docs/superpowers/specs/2026-12-06-tier2-cross-platform-jit-design.md`, fix any Critical/Important issues immediately, re-verify, report completion + any Minor items to the user, and **STOP** awaiting explicit confirmation before Track 7.
