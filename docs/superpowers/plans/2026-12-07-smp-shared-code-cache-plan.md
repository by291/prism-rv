# SMP Shared `CodeCache` & Physical TB Pool (`SharedTbStore`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Share one `CodeCache` and physical Translation Block pool (`SharedTbStore`) across all harts under `--smp > 1` so multi-hart Linux/xv6 workloads compile each physical TB once instead of $N$ times, while keeping per-hart virtual-address/`JumpCache` execution lock-free and `--smp 1` untouched.

**Architecture:** Split compilation into lock-free `JitBackend::CompileToBuffer` + short-lock `SharedTbStore::EmitAndInsert` guarded by `(flush_gen_, smc_write_seq_)` and `SharedTbKey{TbKey, phys_page1}`. Use 4-byte aligned `std::atomic_ref<uint32_t>` patching on both ARM64 (`B imm26`) and `x86_64` (`0xE9 <disp32>`), reserve bit `31` in `AddressSpace::code_page_harts_` for shared-store residency, and coordinate full `CodeCache` exhaustion resets via a disjoint-mutex `SmpCoordinator` safepoint barrier.

**Tech Stack:** C++20, `std::atomic_ref<uint32_t>`, AsmJit (ARM64 + `x86_64`), GoogleTest, macOS `MAP_JIT` & Linux dual-mapped `memfd_create`.

**Spec:** [2026-12-07-smp-shared-code-cache-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-07-smp-shared-code-cache-design.md)

## Global Constraints

- Follow `.clang-format` (0 diff under `clang-format --dry-run --Werror`), logical blank lines, and detailed comments.
- Zero compiler warnings across Release (`default`), Debug (`debug`), and ASan+UBSan (`asan-ubsan`).
- Avoid `std::vector<int>` in `tests/unit/*.cpp` (ASan COMDAT collision with vcpkg `libgtest.a`).
- Grouped commits per logical component; never include `phaseXXX` wording in commit messages.
- Keep `--smp 1` on its existing unshared lock-free `TbCache` path with zero overhead.

## Review Focus

1. **Lock-Free Compile Racing Concurrent SMC Write:** Hart 0 translates old bytes `v1` outside `SharedTbStore::mu_` while Hart 1 writes `v2` and runs `InvalidatePhysPage(P)` (even when `page_tbs_` had 0 TBs on `P`). Expected: unconditional `smc_write_seq_` bump rejects Hart 0's `EmitAndInsert` with `RETRY_STALE` so stale `TB(v1)` is never published. (Pinned in Task 2.)
2. **`AddressSpace::IsCodePage` Dropping While `SharedTbStore` Holds Live TBs:** Hart 0 drains `pending_smc_pages` and unmarks bit `0` while `SharedTbStore` still has live TBs on page `P`. Expected: bit `31` (`kSharedCodePageBit`) remains set until `SharedTbStore::InvalidatePhysPage(P)` empties `page_tbs_[P]`. (Pinned in Tasks 1 & 2.)
3. **Cross-Process `0x...FFE` Straddle COW Aliasing:** Two processes share `(vaddr, phys_page0)` while `vaddr + 2` maps to different `phys_page1_A` vs. `phys_page1_B`. Expected: `SharedTbKey{TbKey, phys_page1}` keeps them distinct and `InvalidatePhysPage` on either page evicts cleanly. (Pinned in Task 2.)
4. **Atomic 4-Byte Direct-Jump Patching on ARM64 & `x86_64`:** Patching and unpatching an exit slot while another hart concurrently fetches it. Expected: ARM64 4-byte `B` and `x86_64` 4-byte aligned `patch_addr + 1` (`disp32`) both update via `CodeCache::PatchU32Atomic`. (Pinned in Task 1.)
5. **Multi-Hart Tiny-Cache Safepoint Deadlock Freedom:** 4 harts hit a tiny `64 KiB` `SharedTbStore` simultaneously while another hart is in `WFI` or calls `RequestStop`. Expected: zero deadlocks, zero UAF, zero ASan/UBSan findings. (Pinned in Task 3.)

---

### Task 1: Atomic Patching, `CompileToBuffer`, and `AddressSpace::kSharedCodePageBit`

**Files:**
- Modify: `CMakeLists.txt` (add `-fno-strict-aliasing` to `prism_jit`)
- Modify: `src/mmu/address_space.hpp`, `src/mmu/address_space.cpp` (support bit `0..31` with `kSharedCodePageBit = 31U`)
- Modify: `src/jit/code_cache.hpp`, `src/jit/code_cache.cpp` (`PatchU32Atomic`)
- Modify: `src/jit/jit_backend.hpp`, `src/jit/jit_backend.cpp` (`PreparedTb`, `CompileToBuffer`, `Materialize`)
- Modify: `src/jit/arm64/arm64_backend.hpp`, `src/jit/arm64/arm64_backend.cpp` (`CompileToBuffer`, atomic `PatchDirectJump` / `UnpatchDirectJump`)
- Modify: `src/jit/x86_64/x86_64_lower.cpp`, `src/jit/x86_64/x86_64_backend.hpp`, `src/jit/x86_64/x86_64_backend.cpp` (align `patch_addr + 1` to 4 bytes, `CompileToBuffer`, atomic `PatchDirectJump` / `UnpatchDirectJump`)
- Modify: `tests/unit/test_chaining.cpp`, `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Produces:
  - `AddressSpace::kSharedCodePageBit = 31U`
  - `Status CodeCache::PatchU32Atomic(void* exec_addr, uint32_t value)`
  - `struct PreparedTb` + `Result<PreparedTb> JitBackend::CompileToBuffer(const IrBlock&)` + `static CompiledTb JitBackend::Materialize(const PreparedTb&, CodeCache&)`

- [ ] **Step 1:** Extend `AddressSpace` code-page bitmask methods to accept bit `0..31` (`kSharedCodePageBit = 31U`).
- [ ] **Step 2:** Add `CodeCache::PatchU32Atomic` and `-fno-strict-aliasing` on `prism_jit`.
- [ ] **Step 3:** Split `JitBackend::CompileToBuffer` + `Materialize` and upgrade ARM64 & `x86_64` `PatchDirectJump`/`UnpatchDirectJump` to `PatchU32Atomic` (aligning `x86_64` `jmp+1` to 4 bytes).
- [ ] **Step 4:** Add unit tests covering `PatchU32Atomic`, `CompileToBuffer`/`Materialize`, and `kSharedCodePageBit`.
- [ ] **Step 5:** Build and run `ctest --preset default -R "ChainingTest|MmuTlbTest|IrVsJitDiffTest" --output-on-failure`.
- [ ] **Step 6:** Commit (`feat(jit): add atomic direct-jump patching, CompileToBuffer, and shared code-page bit`).

---

### Task 2: Thread-Safe `SharedTbStore` & Per-Hart `LocalVaddrCache`

**Files:**
- Modify: `src/jit/tb_cache.hpp`, `src/jit/tb_cache.cpp` (make `CachedTb::invalidated` atomic with `IsInvalidated()` / `MarkInvalidated()`)
- Create: `src/jit/local_vaddr_cache.hpp` (3-bank lock-free per-hart `vaddr_slots` + `JumpCacheEntry[2048]`)
- Create: `src/jit/shared_tb_store.hpp`, `src/jit/shared_tb_store.cpp`
- Modify: `CMakeLists.txt` (add `src/jit/shared_tb_store.cpp` to `prism_jit`, add `tests/unit/test_shared_tb_store.cpp`)
- Create: `tests/unit/test_shared_tb_store.cpp`

**Interfaces:**
- Consumes: `CodeCache`, `JitBackend`, `PreparedTb`, `CachedTb`, `TbCache::ClassifyChain`, `AddressSpace::kSharedCodePageBit`.
- Produces:
  - `class LocalVaddrCache`
  - `struct SharedTbKey { TbKey base; uint64_t phys_page1 = kInvalidPhysPage; };`
  - `class SharedTbStore` (`LookupPhys`, `LookupPatchOwner`, `EmitAndInsert`, `ChainSamePage`, `InvalidatePhysPage`, `FlushAll`, `FlushGen`, `SmcWriteSeq`, `PageInvGen`).

- [ ] **Step 1:** Upgrade `CachedTb::invalidated` to `std::atomic<bool>` (preserving `TbCache` compatibility via clean helper accessors).
- [ ] **Step 2:** Implement `src/jit/local_vaddr_cache.hpp` and `src/jit/shared_tb_store.{hpp,cpp}`.
- [ ] **Step 3:** Wire into `CMakeLists.txt` and write `tests/unit/test_shared_tb_store.cpp` covering dedup, `RETRY_STALE` on concurrent SMC write (even with 0 existing TBs), `kSharedCodePageBit` residency, `phys_page1` COW straddle isolation, `SAME_PAGE` chaining vs `CROSS_PAGE` rejection, `InvalidatePhysPage`, and `FlushAll`.
- [ ] **Step 4:** Build and run `ctest --preset default -R "SharedTbStoreTest|ChainingTest" --output-on-failure`.
- [ ] **Step 5:** Commit (`feat(jit): add thread-safe SharedTbStore and per-hart LocalVaddrCache`).

---

### Task 3: Wire `SharedTbStore` & Safepoint Flush into `SmpCoordinator`, `ExecutionEngine`, and `Machine`

**Files:**
- Modify: `src/machine/smp_coordinator.hpp`, `src/machine/smp_coordinator.cpp` (disjoint-mutex safepoint barrier `CheckSafepoint`, `EnterWfiSafepoint`, `LeaveWfiSafepoint`, `MarkHartExited`, `RunAtSafepoint`, `AttachSharedTbStore`, post-invalidate `hart_mask` reload in `BroadcastCodePageWrite`)
- Modify: `src/machine/execution_engine.hpp`, `src/machine/execution_engine.cpp` (`SharedTbStore*` optional parameter, shared-mode `JitExecutionEngine` path with `LocalVaddrCache` + `CompileToBuffer` + `RETRY_STALE`/`CACHE_FULL` retry loop)
- Modify: `src/machine/machine.hpp`, `src/machine/machine.cpp` (create `SharedTbStore` when `num_harts > 1`, wire safepoint checks & `HartExitGuard` in `RunHartLoop`, reset `SharedTbStore` in `PerformWarmReboot`, aggregate shared `code_cache_flushes`/`page_invalidations` stats)
- Modify: `tests/unit/test_smp.cpp` (add 4-hart 64 KiB tiny-cache safepoint & SMC stress test)

**Interfaces:**
- Consumes: `SharedTbStore`, `LocalVaddrCache`.
- Produces: Transparent shared SMP JIT execution under `--smp 2..8`.

- [ ] **Step 1:** Implement `SmpCoordinator` safepoint barrier and shared-store SMC coordination.
- [ ] **Step 2:** Extend `JitExecutionEngine` to support `SharedTbStore*` alongside untouched `--smp 1` private `TbCache`.
- [ ] **Step 3:** Wire `SharedTbStore` lifecycle, safepoint hooks, and warm-reboot reset in `Machine`.
- [ ] **Step 4:** Add 4-hart tiny-cache (`64 KiB`) safepoint + SMC stress test in `tests/unit/test_smp.cpp`.
- [ ] **Step 5:** Build and run `ctest --preset default -R "Smp|SharedTbStore|Machine" --output-on-failure`.
- [ ] **Step 6:** Commit (`feat(smp): wire SharedTbStore and safepoint flush into SmpCoordinator and Machine`).

---

### Task 4: Full Verification Gate, `--stats` / Benchmark Check, and `QEMU_GAPS.md` Update

**Files:**
- Modify: `docs/QEMU_GAPS.md`

- [ ] **Step 1:** Run `clang-format --dry-run --Werror` across `src/` and `tests/`.
- [ ] **Step 2:** Build and run full CTest across Release (`default`), Debug (`debug`), and ASan+UBSan (`asan-ubsan`).
- [ ] **Step 3:** Run full system tests (`427 riscv-tests`, `test_gdb_stub.py`, `8/8 test_linux_boot.py`, `xv6 --smp 3`).
- [ ] **Step 4:** Run `./scripts/bench-qemu.sh --stats boot3` (verify `tbs_compiled` drops from `139k` → `~72k`!) and `./scripts/bench-qemu.sh --only boot1,boot3`.
- [ ] **Step 5:** Update `docs/QEMU_GAPS.md` and commit (`docs(gaps): record SMP shared CodeCache implementation and results`).
