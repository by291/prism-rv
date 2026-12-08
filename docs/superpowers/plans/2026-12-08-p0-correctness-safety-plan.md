# Core, MMU, GDB, Devices, & FUSE Correctness and Safety Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate all 14 verified correctness, concurrency, sandbox, and host-OOM bugs across `src/core/`, `src/mmu/`, `src/debug/`, `src/machine/`, `src/fs/`, and `src/devices/` with deterministic TDD regression tests verified under `-Werror`, ASan/UBSan, and TSan.

**Architecture:** Six surgical, independently mergeable tasks split into Part 1A (Tasks 1–3: CSR/privilege, MMU/DRAM atomics, GDB/SMP/PMP watchpoints) and Part 1B (Tasks 4–6: `FuseServer` confinement & caps, 4 device OOM caps, and CLINT/RTC/VirtIO-MMIO/AsyncIoPool concurrency & validation). No unrelated classes (`IoEventLoop`, `HostConsole`, `src/net/`) are touched.

**Tech Stack:** C++20, CMake + Ninja, GoogleTest, Apple Clang / GCC / Clang (`-Wall -Wextra -Wpedantic -Werror`), ASan/UBSan, TSan, `clang-format`.

**Spec:** `docs/superpowers/specs/2026-12-08-p0-correctness-safety-design.md`

## Global Constraints

- **C++20 & Formatting:** Strictly formatted with `.clang-format` (`clang-format --dry-run --Werror`). Maintain logical blank lines separating distinct logical blocks and write detailed comments explaining invariants, spec rules, and OS-specific behavior.
- **Commit Hygiene:** Commit incrementally per task (small grouped commits; split Task 2 into 2 focused commits if clearer). Use meaningful Conventional Commits (`fix(core): ...`, `fix(mmu): ...`, `fix(gdb): ...`, `fix(fuse): ...`, `fix(devices): ...`). **Never** use `phase*` or `track*` filler in commits or comments.
- **Cross-Platform:** Compiles cleanly under `-DPRISM_WARNINGS_AS_ERRORS=ON` on macOS ARM64 (Apple Clang + libc++ + APFS) and Linux ARM64/x86_64 (GCC/Clang + libstdc++).
- **Verification:** Every task passes `default`, `asan-ubsan`, and `tsan` CTest suites (`--timeout 120`) with zero warnings and zero sanitizer errors.

## Review Focus

1. **M-only ISA `MPRV=1, MPP=0` edge case (`CsrBank::Reset` + `EffectiveDataPriv`):** If `CsrBank::Reset()` leaves `MPP=0` on `!HasUser()`, `WriteMstatusValue` preserves illegal `old_mpp=0` and `MatchDataTrigger` / `ResolveEffectivePriv` could misclassify M-mode accesses as U-mode. -> Pinned by Task 1 unit test.
2. **Cross-page store spanning two 4 KiB pages of the same 2 MiB superpage PTE:** `walk1.pte_addr == walk2.pte_addr` must commit A/D once and fire `on_code_page_write_` at most once, while a PMP-read-only page-2 PTE must leave page-1 PTE untouched. -> Pinned by Task 2 unit test.
3. **Linux `fstat(dir_fd)` via `FUSE_GETATTR_FH` & `FUSE_READDIRPLUS` hitting `FuseServerLimits`:** Strict `fh->nodeid` checking must inspect `dir_handles_` for directory inodes so `fstat(dir_fd)` succeeds, and `READDIRPLUS` must emit `dp.entry_out.nodeid = 0` on `-EMFILE`/`-ENOMEM` without losing dirents or leaking `nlookup`. -> Pinned by Task 4 unit tests.
4. **Non-clamped `GoldfishRtc` unit tests firing `pending_fire()` without advancing `mock_now_ns`:** `OnAlarmTimerFired` must only re-arm when `clamped == true && CurrentGuestTimeNsLocked() < alarm_next_ns_`; non-clamped alarms fire immediately. -> Pinned by Task 6 unit tests.
5. **Moved-from `AddressSpace` (`AlignedDramBuffer`) safety:** `AddressSpace::Create()` returns `Result<AddressSpace>` by move; moving must null/zero the source buffer pointer and size cleanly under ASan/UBSan. -> Pinned by Task 2 unit tests.

---

### Task 1: Unify `MPP` Data Privilege Decoding & Drop Spurious `kFlushVaddr` on `stimecmp` / `menvcfg.STCE`

**Files:**
- Modify: `src/core/csr.hpp`
- Modify: `src/core/csr.cpp:285-295, 1188-1205, 1369-1415`
- Modify: `src/core/trap.cpp:106-135`
- Modify: `src/core/runtime_helpers.cpp:60-80, 100-112, 255-265`
- Modify: `src/mmu/mmu.cpp:168-190`
- Test: `tests/unit/test_csr_trap.cpp:115-140, 975-995` (plus new M-only `EffectiveDataPriv` test)

**Interfaces:**
- Consumes: `CpuState`, `CsrBank`, `IsaConfig`, `csr::kMstatusMprv`, `csr::kMstatusMppShift`, `csr::kMstatusMppMask`, `csr_effect::kExitSlice`.
- Produces:
  - `prism::DecodeMpp(uint64_t mstatus, const IsaConfig& isa) noexcept -> PrivMode` in `src/core/csr.hpp`.
  - `prism::EffectiveDataPriv(const CpuState& cpu, const CsrBank& csrs) noexcept -> PrivMode` in `src/core/csr.hpp`.

- [ ] **Step 1: Write failing unit tests & update the 3 legacy `stimecmp`/`menvcfg.STCE` flush assertions in `tests/unit/test_csr_trap.cpp`**

Add `TEST(CsrTrapTest, DecodeMppAndEffectiveDataPrivRespectIsaAndMprv)` asserting:
- On M-only ISA (`rv64imac` — `!HasUser()`): `CsrBank::Reset()` initializes `MPP` to `PrivMode::MACHINE`; `DecodeMpp(0ULL, isa)` and `EffectiveDataPriv(cpu, csrs)` with `MPRV=1, MPP=0` return `PrivMode::MACHINE`; `DecodeMpp(1ULL << kMstatusMppShift, isa)` returns `PrivMode::MACHINE`.
- On M+U and M+S+U ISAs: `MPRV=1` maps `MPP={0,1,2,3}` accurately (`USER`, `SUPERVISOR` iff `HasSupervisor()`, `USER` for reserved `2`, `MACHINE` for `3`), and `MPRV=0` or `cpu.priv != MACHINE` returns `cpu.priv`.
Update the 3 assertions in `tests/unit/test_csr_trap.cpp` (`L121-122`, `L133-134`, `L983-988`) to expect `context_changed == false` and `effects == prism::csr_effect::kExitSlice` for `stimecmp` and `menvcfg.STCE` (while verifying `menvcfg.CBZE` still produces `kFlushVaddr | kExitSlice`).

- [ ] **Step 2: Run targeted test to verify RED**

Run: `cmake --build --preset default --target prism_unit_tests --parallel && ./build/prism_unit_tests --gtest_filter="CsrTrapTest.*"`
Expected: FAIL (`DecodeMpp`/`EffectiveDataPriv` not declared and `stimecmp`/`menvcfg.STCE` return `kFlushVaddr | kExitSlice`).

- [ ] **Step 3: Implement canonical `DecodeMpp` / `EffectiveDataPriv` and tighten `stimecmp`/`menvcfg` effects**

1. In `src/core/csr.hpp`, define `DecodeMpp(uint64_t mstatus, const IsaConfig& isa) noexcept` and `EffectiveDataPriv(const CpuState& cpu, const CsrBank& csrs) noexcept` with clear doc comments.
2. In `src/core/csr.cpp`:
   - In `CsrBank::Reset()`, set `mstatus_` `MPP` bits to `PrivMode::MACHINE` when `!isa_.HasUser()`.
   - Change `stimecmp`'s `.write_effects` to `csr_effect::kExitSlice`.
   - Split `menvcfg`'s `kEnvcfgCbze` (`kFlushVaddr | kExitSlice`) from `kMenvcfgStce` (`kExitSlice` only); update comment at L1369.
3. Replace local MPP/data-priv decoding in `src/mmu/mmu.cpp:168-188`, `src/core/runtime_helpers.cpp:64-76, 105`, and `src/core/trap.cpp:112-123` with `EffectiveDataPriv` / `DecodeMpp`; update stale comment at `src/core/runtime_helpers.cpp:259`.

- [ ] **Step 4: Run formatting and full test suite to verify GREEN**

Run:
```bash
clang-format -i src/core/csr.hpp src/core/csr.cpp src/core/trap.cpp src/core/runtime_helpers.cpp src/mmu/mmu.cpp tests/unit/test_csr_trap.cpp
cmake --build --preset default --parallel
ctest --preset default --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
```
Expected: Zero warnings under `-Werror`, 100% tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/core/csr.hpp src/core/csr.cpp src/core/trap.cpp src/core/runtime_helpers.cpp src/mmu/mmu.cpp tests/unit/test_csr_trap.cpp
git commit -m "fix(core): unify MPP privilege decoding and drop spurious stimecmp vaddr flush"
```

---

### Task 2: Harden `AddressSpace` Alignment/Atomics/Shared-Bit & MMU Cross-Page A/D / `Svnapot` Propagation

**Files:**
- Modify: `src/mmu/address_space.hpp`
- Modify: `src/mmu/address_space.cpp`
- Modify: `src/mmu/mmu.hpp:63-67, 127-128`
- Modify: `src/mmu/mmu.cpp:190-210, 310-420, 515-555, 610-620, 861-910, 942-1016`
- Modify: `src/core/runtime_helpers.cpp:525-533, 685-693`
- Modify: `src/jit/shared_tb_store.cpp:314-320, 400-412, 500-505, 585-590, 615-622`
- Modify: `src/machine/virt_board.cpp` (add `static_assert(virt_map::kMaxHarts <= AddressSpace::kMaxHartBits)`)
- Test: `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Consumes: `kPageSize`, `kPageMask`, `virt_map::kMaxHarts`.
- Produces:
  - `AddressSpace::kMaxHartBits` (`31U`), `MarkSharedCodePage(uint64_t)`, `UnmarkSharedCodePage(uint64_t) noexcept`, `ClearAllSharedCodePages()`.
  - 4 KiB-aligned `AlignedDramBuffer` in `AddressSpace` + relaxed-atomic DRAM load/store helpers (`DramLoadRelaxed` / `DramStoreRelaxed`) used by `AddressSpace` and `Mmu`.
  - `TranslateResult::is_napot` (`bool = false`) and `Mmu::StoreTranslatedPhys(..., bool is_napot = false)`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mmu_tlb.cpp`**

Add 3 focused tests:
1. `TEST(MmuTlbTest, DramBufferIsPageAlignedAndSharedCodePageBitIsIsolated)`: verifies `(reinterpret_cast<uintptr_t>(bus.DramHostPtr(base, 1)) % kPageSize) == 0` (including on a non-page-multiple size like `4096 + 17`), `MarkCodePage(p, 31)` returns `false` without setting bit 31, `MarkSharedCodePage(p)` sets `kSharedCodePageBit` independently of hart 0, and `ClearAllSharedCodePages()` leaves hart 0's bit intact; plus a concurrent `WritePhys`/`ReadPhys` vs `std::atomic_ref<uint64_t>` thread pair for TSan.
2. `TEST(MmuTlbTest, CrossPageStorePrechecksSecondPtePmpAndDeduplicatesSuperpageSmc)`: verifies (a) when page 2's PTE is PMP read-only, cross-page `Mmu::Store` traps with `STORE_AMO_ACCESS_FAULT` and `tval == vaddr2` while leaving page 1's PTE `A|D` bits cleanly cleared; (b) cross-4KiB store inside a single 2 MiB superpage whose PTE sits on a marked code page triggers `on_code_page_write_` exactly once.
3. `TEST(MmuTlbTest, StoreTranslatedPhysPropagatesSvnapotFlagForVaddrFlush)`: translates a 64 KiB `Svnapot` page with `Mmu::Translate`, verifies `tr.is_napot == true`, calls `StoreTranslatedPhys(..., tr.is_napot)`, installs a second 4 KiB slot in the same 64 KiB region, calls `FlushTlbVaddr` on a different 4 KiB offset in that 64 KiB region, and asserts all 16 slots are invalidated.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `cmake --build --preset default --target prism_unit_tests --parallel && ./build/prism_unit_tests --gtest_filter="MmuTlbTest.DramBuffer*:MmuTlbTest.CrossPageStorePrechecks*:MmuTlbTest.StoreTranslatedPhysPropagates*"`
Expected: FAIL (missing `MarkSharedCodePage`, missing `TranslateResult::is_napot`, premature page-1 A/D mutation).

- [ ] **Step 3: Implement `AddressSpace` shared bit isolation, page-aligned `AlignedDramBuffer`, and relaxed atomic DRAM helpers**

1. In `src/mmu/address_space.hpp` / `.cpp`:
   - Add move-only `AlignedDramBuffer` allocating via `::operator new(size, std::align_val_t{kPageSize})` and freeing via `::operator delete(ptr, std::align_val_t{kPageSize})`, zero-initializing bytes and clearing `ptr_`/`size_` on move.
   - Add `kMaxHartBits = kSharedCodePageBit`, tighten `MarkCodePage`/`UnmarkCodePage`/`ClearAllCodePages` to `hart_id >= kMaxHartBits`, add `MarkSharedCodePage`/`UnmarkSharedCodePage`/`ClearAllSharedCodePages`.
   - Add `DramLoadRelaxed(const uint8_t* ptr, uint8_t size) noexcept -> uint64_t` and `DramStoreRelaxed(uint8_t* ptr, uint8_t size, uint64_t val) noexcept` using `std::atomic_ref<T>(...).load/store(std::memory_order_relaxed)` for naturally aligned 1/2/4/8-byte accesses and byte-wise relaxed atomic `uint8_t` loop for unaligned accesses. Route `AddressSpace::ReadPhysCore` and `AddressSpace::WritePhys` through them.
2. Update the 6 `kSharedCodePageBit` sites in `src/jit/shared_tb_store.cpp` to call `MarkSharedCodePage`/`UnmarkSharedCodePage`/`ClearAllSharedCodePages`, and add `static_assert(virt_map::kMaxHarts <= AddressSpace::kMaxHartBits);` in `src/machine/virt_board.cpp`.
3. Route `Mmu::ReadPhysBytes`, `Mmu::WritePhysBytes` (for 1/2/4/8B slices), and `Mmu`'s SoftTLB-hit `Load`/`Store` (`src/mmu/mmu.cpp:519, 545, 614, 898`) through `DramLoadRelaxed` / `DramStoreRelaxed`.

- [ ] **Step 4: Implement cross-page `Mmu::Store` A/D precheck, `did_write` + Dekker fence, and `Svnapot` propagation**

1. In `src/mmu/mmu.hpp` / `.cpp`:
   - Add `bool is_napot = false;` to `TranslateResult`, populate in `WalkPagedCore` / `TranslateInternal`, drop redundant `bool* is_napot_out`.
   - Add defaulted `bool is_napot = false` to `StoreTranslatedPhys` and forward to `HandleStoreTlbAndSmc`; update `HelperAmo` (`runtime_helpers.cpp:529`) and `HelperSc` (`runtime_helpers.cpp:689`) to pass `tr.is_napot`.
   - In `CommitAdUpdate`, track `bool did_write = false;`, emit `if (smp_mode_) { std::atomic_thread_fence(std::memory_order_seq_cst); }` before `bus_.IsCodePage(...)` only when `did_write` is `true`.
   - In `Mmu::Store` cross-page path, precheck S-mode PMP write permission and `bus_.IsPhysMapped(..., 8U)` for both `walk1` and `walk2` before committing either, and skip `CommitAdUpdate(walk2)` when `walk1.needs_ad_write && walk2.needs_ad_write && walk1.pte_addr == walk2.pte_addr`.

- [ ] **Step 5: Verify formatting and full `default`, `asan-ubsan`, and `tsan` suites**

Run:
```bash
clang-format -i src/mmu/address_space.hpp src/mmu/address_space.cpp src/mmu/mmu.hpp src/mmu/mmu.cpp src/core/runtime_helpers.cpp src/jit/shared_tb_store.cpp src/machine/virt_board.cpp tests/unit/test_mmu_tlb.cpp
cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset asan-ubsan --parallel && ctest --preset asan-ubsan --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset tsan --parallel && ctest --preset tsan --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
```
Expected: 100% pass across all 3 presets, zero warnings, zero ASan/TSan reports.

- [ ] **Step 6: Commit (2 clean commits: AddressSpace & MMU semantics)**

```bash
git add src/mmu/address_space.hpp src/mmu/address_space.cpp src/jit/shared_tb_store.cpp src/machine/virt_board.cpp
git commit -m "fix(mmu): isolate shared code-page bit, page-align DRAM, and use relaxed atomics"
git add src/mmu/mmu.hpp src/mmu/mmu.cpp src/core/runtime_helpers.cpp tests/unit/test_mmu_tlb.cpp
git commit -m "fix(mmu): precheck cross-page A/D commits and propagate Svnapot write tags"
```

---

### Task 3: Fix `GdbStub::client_fd_` WFI Race, PMP Execute Fallback Watchpoints, & Multi-Hart `CONTINUE` Step-Over

**Files:**
- Modify: `src/debug/gdb_stub.hpp:55-65, 135-145`
- Modify: `src/debug/gdb_stub.cpp` (all `client_fd_` accesses)
- Modify: `src/machine/execution_engine.cpp:230-245, 305-320, 375-390, 430-520, 675-690, 735-750, 800-820, 869-970`
- Modify: `src/machine/machine.cpp:784-815`
- Test: `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Consumes: `RunIrInterpBlock`, `ServeGdbSession` `step_over_if_bp_or_watch`.
- Produces:
  - Lock-free thread-safe `GdbStub::HasClient()` / `GdbStub::PollFd()` via `std::atomic<int> client_fd_`.
  - `ResolveTb(..., bool& hit_watch_out)` in both `JitExecutionEngine` and `SharedJitExecutionEngine`.

- [ ] **Step 1: Write failing regression tests in `tests/unit/test_gdb_stub.cpp`**

Add 3 tests:
1. `TEST(GdbStubTest, ConcurrentPollFdAndHasClientWithAcceptCloseIsRaceFree)`: spawns a reader thread hammering `stub->PollFd()` / `stub->HasClient()` while the main thread repeatedly accepts and closes loopback clients via `PollRunning()` (fails under TSan before atomic `client_fd_`).
2. `TEST(GdbMachineReviewFixesTest, WatchpointFiresAcrossSubPagePmpExecuteBoundaryInJit)`: configures a sub-page PMP NAPOT execute region covering a guest store instruction in S-mode (forcing `!pmp_exec_uniform` fallback in `ResolveTb`), arms `Z2` on the store target address, runs in both 1-hart and 2-hart JIT modes, and asserts GDB receives `T05watch:...` rather than dropping the watchpoint or hanging.
3. `TEST(GdbMachineReviewFixesTest, MultiHartContinueStepsOverWatchpointOnNonCurrentSiblingHart)`: 2-hart program where Hart 1 executes a watched store; user steps Hart 1 (`vCont;s:2`) to hit `watch:`, then steps Hart 0 (`vCont;s:1`), then issues `c` — asserts Hart 1 completes the watched store and does not re-trigger the already-reported pre-access watchpoint.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `cmake --build --preset default --target prism_unit_tests --parallel && ./build/prism_unit_tests --gtest_filter="GdbMachineReviewFixesTest.WatchpointFiresAcrossSubPage*:GdbMachineReviewFixesTest.MultiHartContinueStepsOver*"`
Expected: FAIL (PMP fallback drops watchpoint / hangs until `max_insns`; multi-hart `c` re-triggers Hart 1's watchpoint).

- [ ] **Step 3: Implement the 3 fixes**

1. `src/debug/gdb_stub.hpp` / `.cpp`: convert `client_fd_` to `std::atomic<int>{-1}`; use `acquire` in `HasClient()`/`PollFd()` (single load into local `fd`) and internal helpers, `release` in `TryAcceptClient()`, and `exchange(-1, memory_order_acq_rel)` **before** `::close(fd)` in `CloseClient()` and `~GdbStub()`.
2. `src/machine/execution_engine.cpp`: add `bool& hit_watch_out` to `JitExecutionEngine::ResolveTb` and `SharedJitExecutionEngine::ResolveTb`, assign `hit_watch_out = RunIrInterpBlock(...)` in both `!pmp_exec_uniform` branches, and pass `hit_watch` at all 6 `ResolveTb` call sites.
3. `src/machine/machine.cpp:784-815`: on `GdbAction::CONTINUE`, after stepping `cur_hart`, loop over all `hid < harts_.size()` (`hid != cur_hart`), stepping every hart where `reported_bp_harts[hid] || is_at_reported_watch(hid)` and re-entering `ServeUntilResume` on any newly hit co-located watchpoint.

- [ ] **Step 4: Verify formatting and full `default`, `asan-ubsan`, and `tsan` suites**

Run:
```bash
clang-format -i src/debug/gdb_stub.hpp src/debug/gdb_stub.cpp src/machine/execution_engine.cpp src/machine/machine.cpp tests/unit/test_gdb_stub.cpp
cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset tsan --parallel && ctest --preset tsan --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
```
Expected: 100% pass across both presets, zero TSan warnings.

- [ ] **Step 5: Commit**

```bash
git add src/debug/gdb_stub.hpp src/debug/gdb_stub.cpp src/machine/execution_engine.cpp src/machine/machine.cpp tests/unit/test_gdb_stub.cpp
git commit -m "fix(gdb): make client_fd atomic and preserve watchpoints across PMP and SMP resume"
```

---

### Task 4: Harden `FuseServer` Rename, `pwrite`, `RENAME_NOREPLACE`, Root `".."`, `fh->nodeid`, `0000` `chmod`, & `FuseServerLimits`

**Files:**
- Modify: `src/fs/fuse_server.hpp`
- Modify: `src/fs/fuse_server.cpp`
- Test: `tests/unit/test_virtio_fs.cpp`

**Interfaces:**
- Consumes: `ShareConfig`, `fuse::*` constants.
- Produces:
  - `struct prism::FuseServerLimits { size_t max_open_handles = 1024U; size_t max_open_dir_inodes = 1024U; size_t max_live_inodes = 65536U; size_t max_total_dir_snapshot_bytes = 16U * 1024U * 1024U; };`
  - `FuseServer::Create(ShareConfig cfg, FuseServerLimits limits = {})`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_virtio_fs.cpp`**

Add tests exercising every single 1B.1 fix:
1. `TEST(FuseServerTest, SelfRenameAndSameInodeHardlinkRenamePreserveInodeAnchors)`: tests file self-rename (`mv a a`), directory self-rename (`mv dir dir`), and hardlink same-inode rename (`ln a b; mv a b`) -> `GETATTR`/`OPEN`/`LOOKUP` continue to succeed with the same `nodeid` and intact data.
2. `TEST(FuseServerTest, FhNodeidMismatchRejectedAcrossAllHandleOpcodesAndDirGetattrFhWorks)`: creates two files `a` and `b` + one dir `d`; verifies using `a`'s `fh` against `b`'s `nodeid` returns `-EBADF` on `GETATTR(FUSE_GETATTR_FH)`, `SETATTR(FATTR_FH)`, `READ`, `WRITE`, `FLUSH`, `FSYNC`, `RELEASE` (without closing `a`'s `fh` or mutating `b`!), using `d`'s `dir_fh` against `root` returns `-EBADF` on `READDIR`/`RELEASEDIR`, and `FUSE_GETATTR` with `FUSE_GETATTR_FH` on `d` carrying `d`'s valid `dir_fh` succeeds (preserving Linux `fstat(dir_fd)`).
3. `TEST(FuseServerTest, ChmodOnZeroModeFileAndRootDotDotInoConfinement)`: `chmod 0000` a file, close `fh`, then `chmod 0644` via `FUSE_SETATTR` without `fh` -> succeeds and file is readable again; `OPENDIR` + `READDIR` on `kRootNodeId` returns `ino == kRootNodeId` and `type == DT_DIR` for both `.` and `..`.
4. `TEST(FuseServerTest, ResourceLimitsCapDirInodesLiveInodesSnapshotsAndPreventOrphans)`: creates `FuseServer` with small `FuseServerLimits` (`max_open_dir_inodes = 2`, `max_live_inodes = 4`, `max_total_dir_snapshot_bytes = 128`), asserts:
   - Creating a 3rd dir fails with `-EMFILE` and leaves **no orphaned directory** on host;
   - Creating past `max_live_inodes` fails with `-ENOMEM` and leaves **no orphaned file** on host;
   - `READDIRPLUS` when limits are saturated still emits dirents with `dp.entry_out.nodeid = 0` (no vanished entries, no `nlookup` leak);
   - Opening directories past `max_total_dir_snapshot_bytes` returns `-ENOMEM` and succeeds again after `RELEASEDIR`;
   - `WRITE` with `offset > INT64_MAX` returns `-EFBIG`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `cmake --build --preset default --target prism_unit_tests --parallel && ./build/prism_unit_tests --gtest_filter="FuseServerTest.SelfRename*:FuseServerTest.FhNodeidMismatch*:FuseServerTest.ChmodOnZeroMode*:FuseServerTest.ResourceLimits*"`
Expected: FAIL (missing `FuseServerLimits`, self-rename returns `-ENOENT`, `fh` mismatch succeeds, `0000` chmod returns `-EACCES`).

- [ ] **Step 3: Implement all 7 `FuseServer` fixes in `src/fs/fuse_server.{hpp,cpp}`**

1. Add `FuseServerLimits` struct, `limits_`, `open_dir_inodes_`, `total_dir_snapshot_bytes_` accounting (maintained across insert, `DecrementLookup`, `HandleOpendir`, `HandleReleasedir`, `ResetLocked`).
2. Pre-check limits in `HandleMkdir`, `HandleMknod`, `HandleSymlink`, `HandleLink`, and `HandleCreate` (when target does not already exist in `host_ino_to_nodeid_`) before mutating host syscalls; emit `dp.entry_out.nodeid = 0` in `READDIRPLUS` when `LookupOrInsertChild` returns `-EMFILE`/`-ENOMEM`.
3. Fix `HandleRename` + `MoveChildLink` (stat both `src` and `dst`, skip cache erase/move on `same_path || same_inode`, add `RenameNoReplaceAt` using macOS `renameatx_np(..., RENAME_EXCL)` and Linux `syscall(SYS_renameat2, ..., 1U)`).
4. Add `off_t` overflow check (`-EFBIG`) and `if (n == 0)` exit guard (`-EIO` if `total == 0`, else `break`) in `HandleWrite`.
5. Fix `HandleOpendir` so `.` and `..` never call `fstatat` and always get `kLinuxDtDir`, and root `.`/`..` emit `ino = fuse::kRootNodeId`.
6. Enforce strict `fh -> nodeid` validation across all 9 handle operations (`StatInode`, `HandleSetattr`, `HandleRead`, `HandleWrite`, `HandleFlush`, `HandleFsync`, `HandleRelease`, `HandleReaddir`, `HandleReleasedir`), checking `dir_handles_` for directory inodes in `StatInode` and `HandleSetattr`.
7. Fix `chmod` on `0000` non-dir files (`fstatat` symlink reject + `fchmodat(..., AT_SYMLINK_NOFOLLOW)` on macOS; `openat(O_PATH|O_NOFOLLOW)` + `fstat` + `chmod("/proc/self/fd/...")` on Linux).

- [ ] **Step 4: Verify formatting and full `default`, `asan-ubsan`, and `tsan` suites**

Run:
```bash
clang-format -i src/fs/fuse_server.hpp src/fs/fuse_server.cpp tests/unit/test_virtio_fs.cpp
cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset asan-ubsan --parallel && ctest --preset asan-ubsan --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset tsan --parallel && ctest --preset tsan --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
```
Expected: 100% pass across all 3 presets.

- [ ] **Step 5: Commit**

```bash
git add src/fs/fuse_server.hpp src/fs/fuse_server.cpp tests/unit/test_virtio_fs.cpp
git commit -m "fix(fuse): enforce fh-nodeid binding, atomic noreplace, self-rename safety, and resource caps"
```

---

### Task 5: Enforce Guest-Triggered Host OOM Caps Across VirtIO Console, Blk, Fs, and UART16550

**Files:**
- Modify: `src/devices/virtio_console.hpp`, `src/devices/virtio_console.cpp:128-161`
- Modify: `src/devices/virtio_blk.hpp`, `src/devices/virtio_blk.cpp:240-280, 395-445`
- Modify: `src/devices/virtio_fs.hpp`, `src/devices/virtio_fs.cpp:164-230, 347-415`
- Modify: `src/fs/fuse_server.hpp`, `src/fs/fuse_server.cpp:1383-1437, 1635-1655`
- Modify: `src/devices/uart16550.hpp`, `src/devices/uart16550.cpp:20-30, 137-155`
- Test: `tests/unit/test_devices.cpp`, `tests/unit/test_virtio_fs.cpp`

**Interfaces:**
- Produces:
  - `VirtioConsoleBackend::kMaxTxBytesPerChain = 64U * 1024U`
  - `VirtioBlkBackend::kMaxRequestBytes = 4U * 1024U * 1024U`
  - `VirtioFsBackend::kMaxResponseBytes = 256U * 1024U + 4096U`
  - `FuseServer::kMaxReadBytes = 256U * 1024U`
  - `Uart16550::kMaxRxFifoBytes = 4096U`

- [ ] **Step 1: Write failing OOM-cap unit tests in `tests/unit/test_devices.cpp` and `tests/unit/test_virtio_fs.cpp`**

1. In `tests/unit/test_devices.cpp`, add `TEST(DevicesTest, GuestBufferCapsPreventHostOomInConsoleBlkAndUart)`:
   - `VirtioConsoleBackend`: crafts a TX descriptor with `len = 0xFFFF'FFFFU` (unmapped/huge) -> completes cleanly without throwing/OOMing; crafts a valid descriptor exceeding `kMaxTxBytesPerChain` -> emits at most `kMaxTxBytesPerChain` bytes.
   - `VirtioBlkBackend` (sync & async): crafts a multi-descriptor chain aliasing DRAM to exceed `kMaxRequestBytes` (4 MiB) -> returns `kVirtioBlkSIoerr` without allocating > 4 MiB.
   - `Uart16550`: writes `kMaxRxFifoBytes + 512` bytes via `MCR_LOOP` and via `PushRxByte` -> `RxPendingCount()` (or readable bytes) is capped at `kMaxRxFifoBytes`.
2. In `tests/unit/test_virtio_fs.cpp`, add `TEST(VirtioFsTest, ClampsHugeGuestReadAndResponseBuffers)`:
   - Direct `FuseServer::HandleRequest` with `FUSE_READ` requesting `in.size = 0x8000'0000U` and `max_out_bytes = 0x8000'0000U` on a small file -> returns cleanly without OOM and `out_buf.size() <= sizeof(FuseOutHeader) + kMaxReadBytes`.
   - `VirtioFsBackend` (sync & async) with writable descriptor `len = 0xFFFF'FFFFU` -> clamps `total_out` to `kMaxResponseBytes` and completes cleanly without OOM.

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `cmake --build --preset default --target prism_unit_tests --parallel && ./build/prism_unit_tests --gtest_filter="DevicesTest.GuestBufferCaps*:VirtioFsTest.ClampsHuge*"`
Expected: FAIL (constants undefined / unbounded allocation or `rx_fifo_` exceeds 4096).

- [ ] **Step 3: Implement all 4 OOM caps cleanly**

1. `VirtioConsoleBackend::ProcessTx`: replace `std::vector<uint8_t> chunk` with stack `std::array<uint8_t, 4096U> buf`, streaming via `transport.DmaRead` bounded by `kMaxTxBytesPerChain`.
2. `VirtioBlkBackend`: enforce `kMaxRequestBytes` with overflow-safe checks in both `ExecuteBlkIoSync` and `OnQueueNotifyAsync` (returning `kStatusIoErr` when exceeded).
3. `VirtioFsBackend` + `FuseServer`: clamp `total_out` to `kMaxResponseBytes` with overflow-safe addition in both sync and async paths; clamp `req_size`/`max_payload` to `FuseServer::kMaxReadBytes` in `HandleRead` and `HandleReaddir`.
4. `Uart16550`: cap `rx_fifo_.size() < kMaxRxFifoBytes` in both `PushRxByte` and `Write` (`kMcrLoop`).

- [ ] **Step 4: Verify formatting and full `default`, `asan-ubsan`, and `tsan` suites**

Run:
```bash
clang-format -i src/devices/virtio_console.hpp src/devices/virtio_console.cpp src/devices/virtio_blk.hpp src/devices/virtio_blk.cpp src/devices/virtio_fs.hpp src/devices/virtio_fs.cpp src/devices/uart16550.hpp src/devices/uart16550.cpp src/fs/fuse_server.hpp src/fs/fuse_server.cpp tests/unit/test_devices.cpp tests/unit/test_virtio_fs.cpp
cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset asan-ubsan --parallel && ctest --preset asan-ubsan --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
```
Expected: 100% pass across both presets, zero ASan/OOM issues.

- [ ] **Step 5: Commit**

```bash
git add src/devices/virtio_console.hpp src/devices/virtio_console.cpp src/devices/virtio_blk.hpp src/devices/virtio_blk.cpp src/devices/virtio_fs.hpp src/devices/virtio_fs.cpp src/devices/uart16550.hpp src/devices/uart16550.cpp src/fs/fuse_server.hpp src/fs/fuse_server.cpp tests/unit/test_devices.cpp tests/unit/test_virtio_fs.cpp
git commit -m "fix(devices): bound VirtIO and UART guest buffer sizes to prevent host OOM"
```

---

### Task 6: Fix `Clint::Reset()`, `GoldfishRtc` Overflow/Cancel Race, `VirtioMmioDevice` Ring Bounds/`QueueNum`, & `AsyncIoPool::Shutdown()` Deadlock

**Files:**
- Modify: `src/devices/clint.hpp`, `src/devices/clint.cpp:55-100, 195-215`
- Modify: `src/devices/goldfish_rtc.hpp`, `src/devices/goldfish_rtc.cpp:28-165, 215-294`
- Modify: `src/devices/virtio_mmio.cpp:260-285, 370-440, 570-590`
- Modify: `src/devices/async_io_pool.cpp:45-85, 175-210`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Produces:
  - Race-free `Clint::Reset()` / `Mtime()` via atomic `wall_clock_enabled_`/`wall_clock_hz_`/`wall_clock_epoch_ns_` and single atomic `mtime_` rebase.
  - `GoldfishRtc::kMaxTimerDelayMs = 24ULL * 60ULL * 60ULL * 1000ULL` with overflow-free ceiling division, clamped re-arming, paired `schedule_cancel_cb`, and `pending_timer_ops_` drain barrier on `SetAlarmScheduler` / `~GoldfishRtc()`.
  - `VirtioMmioDevice` `CheckedAddU64` ring guards and `std::has_single_bit` power-of-two `QueueNum` enforcement.
  - `AsyncIoPool` worker lifetime invariant `stopping_ && reserved_ == 0U`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_devices.cpp`**

Add 4 focused tests:
1. `TEST(DevicesTest, ClintConcurrentResetAndWallClockMtimeIsRaceFree)`: thread A repeatedly calls `clint.Reset()` while thread B hammers `clint.Mtime()` and `clint.MtipPending(0)` in wall-clock mode (catches `wall_clock_epoch_` race under TSan).
2. `TEST(DevicesTest, GoldfishRtcHandlesUint64MaxAlarmWithoutWrapAndCancelsStaleTimerOnDetach)`:
   - Sets `TIME=0`, `ALARM=UINT64_MAX`: verifies scheduled `delay_ms == GoldfishRtc::kMaxTimerDelayMs` (does NOT wrap to `1 ms`!), and invoking the clamped callback before `UINT64_MAX` re-arms instead of prematurely raising IRQ.
   - Injects a blocking `schedule_cb` while another thread calls `SetAlarmScheduler({}, {})`: verifies `SetAlarmScheduler` waits for the in-flight schedule call and the stale newly returned `timer_id` is canceled via the paired `cancel_cb` (zero leaked timers).
3. `TEST(VirtioMmioTest, RejectsNonPowerOfTwoQueueNumAndOverflowingRingAddresses)`: writes `QueueNum = 3`, `6`, `0`, `65536` -> ignored (`QueueNum` unchanged), while power-of-two `4`/`16` accepted; sets `QueueDriver = UINT64_MAX - 1` / `QueueDevice = UINT64_MAX - 1` and notifies -> safely returns without wraparound corruption.
4. `TEST(AsyncIoPoolTest, ShutdownWaitsForReservedTaskSubmissionAndCancellationWithoutDeadlock)`:
   - Case A: main thread calls `TryReserve()`, spawns a thread calling `pool.Shutdown()`, waits briefly so workers wake on `stopping_`, then calls `SubmitReserved(...)` -> task actually executes before `Shutdown()` returns!
   - Case B: same with `CancelReservation()` -> `Shutdown()` completes promptly without hanging!

- [ ] **Step 2: Run targeted tests to verify RED**

Run: `cmake --build --preset default --target prism_unit_tests --parallel && ./build/prism_unit_tests --gtest_filter="DevicesTest.GoldfishRtcHandlesUint64Max*:VirtioMmioTest.RejectsNonPowerOfTwo*:AsyncIoPoolTest.ShutdownWaitsForReserved*"`
Expected: FAIL (`delay_ms` wraps to `1`, `QueueNum = 3` accepted, `Shutdown()` returns before reserved task runs or deadlocks).

- [ ] **Step 3: Implement all 4 device fixes**

1. `src/devices/clint.{hpp,cpp}`: store `wall_clock_enabled_`, `wall_clock_hz_`, and `wall_clock_epoch_ns_` (`int64_t`) atomically; in `Clint::Reset()`, rebase `mtime_.store(0ULL - WallClockTicks(), std::memory_order_release)` without mutating `wall_clock_epoch_ns_`.
2. `src/devices/goldfish_rtc.{hpp,cpp}`: overflow-free `(delta_ns / kNsPerMs) + ((delta_ns % kNsPerMs) != 0ULL ? 1ULL : 0ULL)`, clamp to `kMaxTimerDelayMs` with `bool clamped` re-arming, pair `schedule_cancel_cb` inside `PendingTimerAction`, and add `pending_timer_ops_` + `timer_op_cv_` drain barrier in `ExecuteTimerActionUnlocked` / `SetAlarmScheduler` / `~GoldfishRtc()`.
3. `src/devices/virtio_mmio.cpp`: add `CheckedAddU64` guarding all ring header/element addresses in `PopAvailLocked` and `PushUsedLocked`; enforce `std::has_single_bit(val32) && val32 <= 32768U && val32 <= queues_[queue_sel_].max_size` on `kRegQueueNum` (`#include <bit>`).
4. `src/devices/async_io_pool.cpp`: update `WorkerLoop()` wait & exit predicates to require `stopping_ && reserved_ == 0U`; notify `cv_.notify_all()` in `CancelReservation()` and `SubmitReserved()` when `stopping_ && reserved_ == 0U`.

- [ ] **Step 4: Verify formatting and full `default`, `debug`, `asan-ubsan`, and `tsan` suites**

Run:
```bash
clang-format -i src/devices/clint.hpp src/devices/clint.cpp src/devices/goldfish_rtc.hpp src/devices/goldfish_rtc.cpp src/devices/virtio_mmio.cpp src/devices/async_io_pool.cpp tests/unit/test_devices.cpp
find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
cmake --build --preset default --parallel && ctest --preset default --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset debug --parallel && ctest --preset debug --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset asan-ubsan --parallel && ctest --preset asan-ubsan --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
cmake --build --preset tsan --parallel && ctest --preset tsan --output-on-failure --timeout 120 -j "$(sysctl -n hw.ncpu)"
```
Expected: Zero warnings under `-Werror`, zero formatting diffs, 100% pass across all 4 presets.

- [ ] **Step 5: Commit**

```bash
git add src/devices/clint.hpp src/devices/clint.cpp src/devices/goldfish_rtc.hpp src/devices/goldfish_rtc.cpp src/devices/virtio_mmio.cpp src/devices/async_io_pool.cpp tests/unit/test_devices.cpp
git commit -m "fix(devices): resolve CLINT/RTC/AsyncIoPool races and VirtIO ring validation edge cases"
```
