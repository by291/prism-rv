# Core, MMU, GDB, Devices, & FUSE Correctness and Safety Hardening Design

## 1. Intent & Why

Recent rapid iterations on `prism-rv` (SMP multi-hart execution, Sv48/Sv57/PMP/Svpbmt/Svnapot, Sdtrig & multi-hart GDB watchpoints, async VirtIO-blk/fs, and Goldfish RTC) introduced 14 concrete correctness, concurrency, and host-safety bugs across the modules that remain permanent core infrastructure after upcoming library migrations (`libuv`/`libslirp`/`libfdt`/`unordered-dense`).

This design eliminates all 14 defects cleanly and incrementally — before structural refactoring or library swaps — so every subsequent refactoring builds on a race-free, specification-accurate, OOM-hardened foundation verified under `-Werror`, ASan/UBSan, and TSan.

## 2. Goals, Non-Goals, & Anti-Goals

### Goals
- Fix all 8 verified correctness, concurrency, and performance bugs in **Part 1A (`src/core/`, `src/mmu/`, `src/debug/`, `src/machine/`)**.
- Fix all 6 verified correctness, sandbox, OOM, and concurrency bugs in **Part 1B (`src/fs/`, `src/devices/`)**.
- Cover every single fix with deterministic regression unit tests verified under `default`, `asan-ubsan`, and `tsan`.

### Non-Goals
- Do **not** touch `IoEventLoop`, `HostConsole`, or `src/net/` (`UserNetBackend`/`UdpNatProxy`) — those are scheduled for direct replacement by `libuv` and `libslirp`.
- Do **not** decompose God classes (`CsrBank`, `Mmu`, `Machine`, `FuseServer`) or merge `JitExecutionEngine`/`SharedJitExecutionEngine` here; keep diffs strictly surgical so regressions are trivially isolated.

### Anti-Goals
- Never break existing RISC-V spec compliance (`riscv-tests`, `xv6`, Linux boot) or silently weaken security invariants (e.g., no silent TOCTOU fallback for `RENAME_NOREPLACE`).
- Never introduce TSan or ASan regressions in any of the 306+ existing unit/diff tests.
- Never use `phase*` or `track*` filler in commit messages or comments.

## 3. Global Constraints

- **Language & Style:** C++20, `.clang-format` enforced (`clang-format --dry-run --Werror`), logical blank lines separating distinct code blocks, and thorough comments explaining invariants and platform nuances.
- **Platforms:** macOS ARM64 (Apple Clang + libc++ + APFS) and Linux ARM64/x86_64 (GCC/Clang + libstdc++).
- **Build & Sanitizers:** Zero warnings under `-Wall -Wextra -Wpedantic -Werror`; 100% pass across `default`, `debug`, `asan-ubsan`, and `tsan`.
- **Commit Hygiene:** Small, logically grouped Conventional Commits (`fix(mmu): ...`, `fix(fuse): ...`, etc.) per cohesive fix cluster.

## 4. Approaches Considered

### Document & Delivery Structure
- **Approach A (Chosen):** One unified design spec split cleanly into **Part 1A (Core/MMU/GDB)** and **Part 1B (Devices/FUSE)**, delivered as small grouped commits in 1A -> 1B order. Chosen because both parts share the same hardening/TSan goal with zero cross-coupling, keeping review cohesive while preserving small PR/commit granularity.
- **Approach B (Rejected):** Two separate design docs & review cycles; unnecessary ceremony given both parts are surgical bugfixes with no speculative product ambiguity.

### Page-Aligned DRAM Allocation (`AddressSpace`)
- **`::operator new(size, std::align_val_t{kPageSize})` RAII buffer (Chosen):** Works for any `dram_size > 0` (unit tests use arbitrary sizes), guarantees 4 KiB host alignment on macOS and Linux, and preserves ASan exact-end redzone detection.
- `std::aligned_alloc` (Rejected): macOS libc++ strictly requires `size % alignment == 0`, breaking non-page-multiple unit test buffers or forcing rounding that masks end-of-DRAM OOB writes under ASan.
- `mmap` (Rejected): loses ASan sub-page redzones at exact `dram_size` boundaries.

### FUSE Resource Caps & Atomic `RENAME_NOREPLACE`
- **Configurable `FuseServerLimits` with production defaults (Chosen):** Enforces hard ceilings on `dir_fd`s, live inodes, and total directory snapshot bytes while letting unit tests inject small limits (e.g., 4 dir inodes, 256 snapshot bytes) to verify `-EMFILE`/`-ENOMEM` deterministically without creating thousands of real host files.
- **Native atomic `RENAME_NOREPLACE` (Chosen):** macOS `::renameatx_np(..., RENAME_EXCL)` and Linux `::syscall(SYS_renameat2, ..., /*RENAME_NOREPLACE=*/1U)`. No silent fallback to racy `fstatat + renameat`; non-supporting filesystems propagate `-EOPNOTSUPP`.

---

## 5. Part 1A — Core, MMU, Machine, & GDB Specification

### 1A.1 Unify `MPP` Decoding & Effective Data Privilege
- **Problem:** `runtime_helpers.cpp:64-76` (`EffectiveDataPriv`) returns `PrivMode::USER` when `MPRV == 1 && MPP == 0` without checking `csrs.Isa().HasUser()`, diverging from `mmu.cpp:168-188` (`ResolveEffectivePriv`) and `trap.cpp:112-123` (`ExecMret`). Additionally, `CsrBank::Reset()` leaves `mstatus_.MPP == 0` on M-only ISAs.
- **Design:**
  - Add two canonical `constexpr`/inline helpers in `src/core/csr.hpp` (using `csr::kMstatusMprv`, `csr::kMstatusMppShift`, `csr::kMstatusMppMask` — no raw `0ULL`/`1ULL` literals):
    - `[[nodiscard]] constexpr PrivMode DecodeMpp(uint64_t mstatus, const IsaConfig& isa) noexcept`: returns `MACHINE` (`3`), `SUPERVISOR` (`1 && isa.HasSupervisor()`), or `isa.HasUser() ? USER : MACHINE`.
    - `[[nodiscard]] inline PrivMode EffectiveDataPriv(const CpuState& cpu, const CsrBank& csrs) noexcept`: returns `DecodeMpp(csrs.Mstatus(), csrs.Isa())` when `cpu.priv == PrivMode::MACHINE && (csrs.Mstatus() & csr::kMstatusMprv) != 0ULL`, else `cpu.priv`.
  - Update `src/mmu/mmu.cpp` (`ResolveEffectivePriv`), `src/core/runtime_helpers.cpp` (`CheckDataWatchOrTrigger`), and `src/core/trap.cpp` (`ExecMret`) to call these helpers directly and delete their local copies.
  - Update `CsrBank::Reset()` (`src/core/csr.cpp:285-295`) so on `!isa_.HasUser()`, initial `mstatus_.MPP` is set to `PrivMode::MACHINE` (avoiding an illegal `0` reset value).
- **Verification:** Add unit tests covering `EffectiveDataPriv` and `MatchDataTrigger` on M-only (`rv64imac` without `U`), M+U, and M+S+U ISAs with `MPRV=1, MPP=0/1/2/3`.

### 1A.2 Cross-Page `Mmu::Store` A/D Commit Order & Same-PTE Guard
- **Problem:** `Mmu::Store` (`src/mmu/mmu.cpp:942-1016`) calls `CommitAdUpdate(walk1)` before checking whether `walk2`'s PTE is writable under S-mode PMP / `IsPhysMapped`, mutating page 1's PTE before faulting on page 2. Also, when `walk1.pte_addr == walk2.pte_addr` (cross-4KiB store inside one superpage), `CommitAdUpdate` fires `on_code_page_write_` a second time even when the PTE was already updated; and `CommitAdUpdate` omits the SMP Dekker `seq_cst` fence before `bus_.IsCodePage(...)`.
- **Design:**
  - In `Mmu::Store` cross-page `while (true)` loop (`src/mmu/mmu.cpp:952-991`), before committing either page:
    - Validate `walk1.needs_ad_write` -> `csrs.CheckPmpRange(walk1.pte_addr, 8ULL, PrivMode::SUPERVISOR, csr::kPmpW) && bus_.IsPhysMapped(walk1.pte_addr, 8U)` (fault `AccessFaultFor(STORE, vaddr)` on failure).
    - Validate `walk2.needs_ad_write` -> `csrs.CheckPmpRange(walk2.pte_addr, 8ULL, PrivMode::SUPERVISOR, csr::kPmpW) && bus_.IsPhysMapped(walk2.pte_addr, 8U)` (fault `AccessFaultFor(STORE, vaddr2)` on failure).
  - Skip `CommitAdUpdate(walk2)` when `walk1.needs_ad_write && walk2.needs_ad_write && walk1.pte_addr == walk2.pte_addr`.
  - In `Mmu::CommitAdUpdate` (`src/mmu/mmu.cpp:335-384`), track `bool did_write = false;`; only when `did_write` is `true`, emit `if (smp_mode_) { std::atomic_thread_fence(std::memory_order_seq_cst); }` and invoke `on_code_page_write_` if `bus_.IsCodePage(walk.pte_addr)`.
- **Verification:** Add unit tests for: (1) cross-page store where page 2's PTE is PMP-read-only -> page 1's PTE remains cleanly unmodified (`A`/`D` clear) and `tval == vaddr2`; (2) cross-4KiB store within one 2 MiB superpage whose PTE sits on a code page -> `on_code_page_write_` fires at most once.

### 1A.3 Propagate `Svnapot` `is_napot` Through `TranslateResult` -> `StoreTranslatedPhys`
- **Problem:** `Mmu::Translate` discards `is_napot`, and `Mmu::StoreTranslatedPhys` (`src/mmu/mmu.cpp:877`) hardcodes `is_napot = false`, causing `FlushTlbVaddr` to miss 15 of 16 4 KiB slots on a 64 KiB `Svnapot` page after an atomic fallback write.
- **Design:**
  - Add `bool is_napot = false;` to `TranslateResult` (`src/mmu/mmu.hpp:63-67`) and populate it directly in `WalkPagedCore` / `TranslateInternal` (removing the separate `bool* is_napot_out` parameter).
  - Add defaulted `bool is_napot = false` parameter to `Mmu::StoreTranslatedPhys(..., bool is_napot = false)` and pass it to `HandleStoreTlbAndSmc(...)`.
  - Pass `tr.is_napot` at both production call sites in `src/core/runtime_helpers.cpp` (`HelperAmo` L529 and `HelperSc` L689).
- **Verification:** Add a unit test installing a `SoftTlb` `write_tag` on a 64 KiB `Svnapot` page via `Translate` + `StoreTranslatedPhys`, then calling `FlushTlbVaddr` on another 4 KiB offset in the same 64 KiB region and verifying all 16 slots are flushed.

### 1A.4 `AddressSpace` Shared Code-Page Bit Isolation, Page-Aligned DRAM, & SMP Relaxed Atomics
- **Problem:**
  1. `AddressSpace::kSharedCodePageBit = 31U` is overloaded onto `hart_id` (`hart_id >= 32U` check), allowing `hart_id == 31` to silently alias the shared TB residency bit.
  2. `AddressSpace::dram_` (`std::vector<uint8_t>`) is not guaranteed 4 KiB aligned, and C++ DRAM scalar accesses (`AddressSpace::ReadPhys/WritePhys`, `Mmu::ReadPhysBytes/WritePhysBytes`, and `Mmu` SoftTLB hit `Load`/`Store`) use non-atomic `std::memcpy` concurrently with `std::atomic_ref` in `ReadPteAtomic`, `CommitAdUpdate`, `HelperLr`, `HelperSc`, and `HelperAmo`.
- **Design:**
  - Add `static constexpr uint32_t kMaxHartBits = kSharedCodePageBit;` (`31U`) on `AddressSpace`.
  - Tighten `MarkCodePage`, `UnmarkCodePage`, `ClearAllCodePages` to reject `hart_id >= kMaxHartBits`.
  - Add dedicated `MarkSharedCodePage(uint64_t paddr)`, `UnmarkSharedCodePage(uint64_t paddr) noexcept`, `ClearAllSharedCodePages()` operating on `kSharedCodePageBit`, and update the 6 call sites in `src/jit/shared_tb_store.cpp`.
  - Add `static_assert(virt_map::kMaxHarts <= AddressSpace::kMaxHartBits);` in `src/machine/virt_board.cpp`.
  - Replace `mutable std::vector<uint8_t> dram_` with a move-only RAII `AlignedDramBuffer` backed by `::operator new(size, std::align_val_t{kPageSize})` / `::operator delete(ptr, std::align_val_t{kPageSize})` (zero-initialized, safe move-from zeroing `size_ = 0`).
  - Provide internal relaxed-atomic helpers in `src/mmu/address_space.hpp` (or `src/mmu/dram_atomic.hpp`) for naturally aligned 1/2/4/8-byte loads/stores via `std::atomic_ref<T>(...).load/store(std::memory_order_relaxed)` with byte-wise relaxed-atomic fallback for unaligned accesses; route `AddressSpace::ReadPhysCore`, `AddressSpace::WritePhys`, `Mmu::ReadPhysBytes`, `Mmu::WritePhysBytes`, and `Mmu`'s SoftTLB-hit `Load`/`Store` paths through these helpers (preserving `-fno-strict-aliasing` on `prism_mmu`).
- **Verification:** Add unit tests asserting `(reinterpret_cast<uintptr_t>(DramHostPtr(base, 1)) % kPageSize) == 0`, rejecting `MarkCodePage(p, 31)` while allowing `MarkSharedCodePage(p)` independently of harts `0..30`, and exercising concurrent `WritePhys`/`ReadPhys` vs `std::atomic_ref` under TSan.

### 1A.5 Remove Unnecessary `kFlushVaddr` From `stimecmp` & `menvcfg.STCE`
- **Problem:** `stimecmp` (`src/core/csr.cpp:1204`) and `menvcfg.STCE` (`src/core/csr.cpp:1411-1413`) trigger full `kFlushVaddr` (wiping vaddr TB cache and JumpCache on every Linux timer tick) even though `TbSpecFlags` does not specialize on either bit.
- **Design:**
  - Change `stimecmp`'s `.write_effects` to `csr_effect::kExitSlice`.
  - In `menvcfg`'s `write_with_effects`, emit `kFlushVaddr | kExitSlice` only when `kEnvcfgCbze` changes, and emit `kExitSlice` only when `kMenvcfgStce` changes (leaving `kMenvcfgPbmte` at `kFlushSv39Tlb | kFlushVaddr | kExitSlice`).
  - Update the 3 existing assertions in `tests/unit/test_csr_trap.cpp` (`L121-122`, `L133-134`, `L983-988`) and comments in `src/core/csr.cpp:1369` / `src/core/runtime_helpers.cpp:259`.
- **Verification:** Verify `WriteWithEffects` for `stimecmp` and `menvcfg.STCE` returns `csr_effect::kExitSlice` (no `kFlushVaddr`), while `menvcfg.CBZE` still returns `kFlushVaddr | kExitSlice`.

### 1A.6 Fix `GdbStub::client_fd_` Data Race Under Multi-Hart WFI
- **Problem:** Secondary harts in `HandleWfiIdle()` call `gdb_stub_->PollFd()` (reading non-atomic `client_fd_`) concurrently with Hart 0 mutating `client_fd_` inside `TryAcceptClient()` / `CloseClient()`.
- **Design:**
  - Change `int client_fd_ = -1;` (`src/debug/gdb_stub.hpp:138`) to `std::atomic<int> client_fd_{-1};`.
  - `HasClient()` loads with `memory_order_acquire`.
  - `PollFd()` loads once into a local `const int fd = client_fd_.load(std::memory_order_acquire); return (fd >= 0) ? fd : listen_fd_;`.
  - `TryAcceptClient()` stores with `memory_order_release` after `ConfigureClientSocket(fd)`.
  - `CloseClient()` and `~GdbStub()` publish `-1` via `client_fd_.exchange(-1, std::memory_order_acq_rel)` **before** calling `::close(fd)`.
  - All internal `GdbStub` methods load `client_fd_` into a local `const int fd` using `memory_order_acquire`.
- **Verification:** Existing multi-hart GDB + WFI tests plus a focused concurrent `PollFd()`/`HasClient()` vs accept/close TSan stress test.

### 1A.7 Propagate GDB Watchpoints Across PMP Sub-Page Execute Fallback
- **Problem:** Both `JitExecutionEngine::ResolveTb` (`src/machine/execution_engine.cpp:508-512`) and `SharedJitExecutionEngine::ResolveTb` (`957-961`) fall back to `RunIrInterpBlock(..., 1U)` when `!pmp_exec_uniform`, discard its `bool hit_watch` return value, and return `nullptr` — silently dropping watchpoints and livelocking.
- **Design:**
  - Add `bool& hit_watch_out` to both `ResolveTb` signatures, assign `hit_watch_out = RunIrInterpBlock(...)` in the `!pmp_exec_uniform` branch, and thread `hit_watch` at all 6 `ResolveTb` call sites in `RunSlice`.
- **Verification:** Add single-hart and 2-hart JIT regression tests configuring a sub-page PMP execute boundary covering a watched load/store instruction and asserting GDB stops with `watch:` / `rwatch:` / `awatch:` rather than dropping the hit or hanging.

### 1A.8 Fix Multi-Hart GDB `CONTINUE` Watchpoint Step-Over Loss
- **Problem:** In `Machine::ServeGdbSession` (`src/machine/machine.cpp:784-810`), `GdbAction::CONTINUE` only steps over `cur_hart` and `initial_stop_hart`. If Hart 1 hits a watchpoint during `vCont;s:2` and the user then steps Hart 0 (`vCont;s:1`) before issuing `c`, Hart 1's `reported_watch_pc[1]` is discarded and immediately re-fires on resume.
- **Design:**
  - On `GdbAction::CONTINUE`, step over `cur_hart` via `step_over_if_bp_or_watch(cur_hart, ...)` first, then iterate `for (uint32_t hid = 0U; hid < harts_.size(); ++hid)` skipping `cur_hart`, calling `step_over_if_bp_or_watch(hid, ...)` whenever `reported_bp_harts[hid] || is_at_reported_watch(hid)`.
  - If stepping any sibling hart triggers exit, return immediately; if it hits a new co-located watchpoint, update `cur_hart = hid`, `reason`, `watch_addr`, `reported_watch_pc[hid]`, and re-enter `ServeUntilResume` (leaving any remaining unstepped harts' entries intact for the next `CONTINUE`).
- **Verification:** Add a 2-hart GDB regression test (`vCont;s:2` -> watchpoint hit on Hart 1 -> `vCont;s:1` -> `c`) asserting Hart 1 completes the watched store once without re-triggering the same pre-access watchpoint.

---

## 6. Part 1B — Devices & FUSE Specification

### 1B.1 `FuseServer` Correctness, Sandbox, & Resource Caps (`src/fs/fuse_server.{hpp,cpp}`)
1. **Self-rename & same-inode hardlink rename (`HandleRename`, `MoveChildLink`):**
   - Stat `src` (`old_parent->dir_fd`, `old_str`, `AT_SYMLINK_NOFOLLOW`) alongside `dst` before kernel rename.
   - After kernel rename succeeds, skip `host_ino_to_nodeid_` directory erasure and `MoveChildLink` whenever `(hdr.nodeid == newdir && oldname == newname)` or `(src_exists && dst_exists && src_st.st_dev == dst_st.st_dev && src_st.st_ino == dst_st.st_ino)`.
   - Add defensive early-return `if (old_parent_id == new_parent_id && old_name == new_name) { return; }` in `MoveChildLink`.
2. **`HandleWrite` `pwrite == 0` guard & offset overflow check:**
   - Reject `in.offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())` or `in.size > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - in.offset` with `-fuse::kLinuxEfbig`.
   - Inside `while (total < in.size)`, if `n == 0`: if `total == 0U`, reply `-fuse::kLinuxEio` and return; else `break;`.
3. **Atomic `RENAME_NOREPLACE`:**
   - Replace racy `fstatat + renameat` with a helper `RenameNoReplaceAt(int old_dirfd, const char* old_name, int new_dirfd, const char* new_name)`:
     - `#if defined(__APPLE__)`: `::renameatx_np(old_dirfd, old_name, new_dirfd, new_name, RENAME_EXCL)`
     - `#elif defined(__linux__)`: `static_cast<int>(::syscall(SYS_renameat2, old_dirfd, old_name, new_dirfd, new_name, 1U))`
     - `#else`: `errno = ENOTSUP; return -1;`
4. **Root `".."` `fstatat` escape & host inode leak in `HandleOpendir`:**
   - For `entry_name == "." || entry_name == ".."`, unconditionally set `d_type = fuse::kLinuxDtDir` without ever calling `::fstatat`.
   - When `inode->nodeid == fuse::kRootNodeId && (entry_name == "." || entry_name == "..")`, emit `ino = fuse::kRootNodeId` instead of host `de->d_ino`.
5. **Strict `fh -> nodeid` binding across all 9 handle operations:**
   - **`StatInode` (`use_fh == true`):** for `inode.is_dir`, look up `fh` in `dir_handles_` (requiring `it != end() && it->second.nodeid == inode.nodeid`, then `::fstat(inode.dir_fd, &st)`); for `!inode.is_dir`, look up `fh` in `file_handles_` (requiring `it != end() && it->second.nodeid == inode.nodeid`, then `::fstat(it->second.fd->fd, &st)`). Any missing or mismatched `fh` returns `-fuse::kLinuxEbadf` (preserving Linux `fstat(dir_fd)` via `FUSE_GETATTR_FH`).
   - **`HandleSetattr` (`FATTR_FH`):** validate `fh` against `dir_handles_` (when `inode->is_dir`) or `file_handles_` (when `!inode->is_dir`), requiring `it != end() && it->second.nodeid == inode->nodeid`; return `-fuse::kLinuxEbadf` on missing or mismatched `fh`.
   - **`HandleRead`, `HandleWrite`, `HandleFlush`, `HandleFsync`, `HandleReaddir`, `HandleRelease`, `HandleReleasedir`:** require `it != end() && it->second.nodeid == hdr.nodeid`, returning `-fuse::kLinuxEbadf` without mutating or closing the handle on miss or mismatch.
6. **`chmod` on `0000` files (`HandleSetattr`):**
   - When changing mode on a non-dir anchor without an open `fh`:
     - `#if defined(__APPLE__)`: verify non-symlink via `fstatat(..., AT_SYMLINK_NOFOLLOW)` (returning `-fuse::kLinuxEopnotsupp` on symlink), then `::fchmodat(parent_fd, name.c_str(), mode, AT_SYMLINK_NOFOLLOW)`.
     - `#elif defined(__linux__)`: open `O_PATH | O_NOFOLLOW | O_CLOEXEC`, `fstat` to reject `S_ISLNK` with `-fuse::kLinuxEopnotsupp`, then `::chmod(fmt::format("/proc/self/fd/{}", path_fd).c_str(), mode)` (falling back to `openat(O_RDONLY|O_NOFOLLOW)` + `fchmod` only if `/proc` is unavailable with `ENOENT`).
7. **Configurable `FuseServerLimits` bounding `dir_fd`s, live inodes, and directory snapshots:**
   - Define `struct FuseServerLimits` in `src/fs/fuse_server.hpp`:
     - `size_t max_open_handles = 1024U;`
     - `size_t max_open_dir_inodes = 1024U;` (non-root dir inodes holding an open `dir_fd`; exceeding returns `-fuse::kLinuxEmfile`)
     - `size_t max_live_inodes = 65536U;` (exceeding returns `-fuse::kLinuxEnomem`)
     - `size_t max_total_dir_snapshot_bytes = 16U * 1024U * 1024U;` (total `DirSnapEntry` storage across all open `dir_handles_`; exceeding returns `-fuse::kLinuxEnomem` and releases `dir`/`keep_fd` cleanly)
   - Overload/default `FuseServer::Create(ShareConfig cfg, FuseServerLimits limits = {})` so existing callers require zero changes. Maintain `open_dir_inodes_` and `total_dir_snapshot_bytes_` accurately across insert, `DecrementLookup`, `HandleOpendir`, `HandleReleasedir`, and `ResetLocked`.
   - **`FUSE_READDIRPLUS` limit fallback (builder-check call):** when `LookupOrInsertChild` returns `-fuse::kLinuxEmfile` or `-fuse::kLinuxEnomem` during `READDIRPLUS`, emit the directory entry with `dp.entry_out.nodeid = 0` (standard Linux FUSE `READDIRPLUS` fallback instructing the kernel to issue `FUSE_LOOKUP` on demand) rather than skipping the entry or leaking `nlookup`.
   - **Creation-opcode pre-check (builder-check call):** in `HandleMkdir`, `HandleMknod`, `HandleSymlink`, `HandleLink`, and `HandleCreate` (when creating a new entry, i.e., target does not already exist in `host_ino_to_nodeid_`), pre-check `inodes_.size() >= limits_.max_live_inodes` (and `open_dir_inodes_ >= limits_.max_open_dir_inodes` for `HandleMkdir`) before executing the mutating host syscall so limit rejections never leave orphaned host files or directories.

### 1B.2 Four Guest-Triggered Host OOM Caps
1. **`VirtioConsoleBackend::ProcessTx` (`src/devices/virtio_console.{hpp,cpp}`):**
   - Add `static constexpr size_t kMaxTxBytesPerChain = 64U * 1024U;`.
   - Replace unbounded `chunk.resize(desc.len)` with a fixed stack buffer `std::array<uint8_t, 4096U>` streaming chunks via `transport.DmaRead(...)` up to `kMaxTxBytesPerChain` total bytes per chain (dropping excess bytes cleanly and completing the chain without heap allocation).
2. **`VirtioBlkBackend` (`src/devices/virtio_blk.{hpp,cpp}`):**
   - Add `static constexpr size_t kMaxRequestBytes = 4U * 1024U * 1024U;`.
   - Enforce overflow-safe `data_desc.len <= kMaxRequestBytes - total_bytes` across both `ExecuteBlkIoSync` and `OnQueueNotifyAsync` (for both reads and writes); oversized requests fail cleanly with `kStatusIoErr` without allocating `tls_read_buf`.
3. **`VirtioFsBackend` & `FuseServer` (`src/devices/virtio_fs.{hpp,cpp}`, `src/fs/fuse_server.{hpp,cpp}`):**
   - Add `VirtioFsBackend::kMaxResponseBytes = 256U * 1024U + 4096U;` and saturate/clamp `total_out` with overflow-safe addition in both `OnQueueNotifyAsync` and `ProcessChainSync`.
   - Add `FuseServer::kMaxReadBytes = 256U * 1024U;` and clamp `req_size` / `max_payload` in `HandleRead` and `HandleReaddir`.
4. **`Uart16550` (`src/devices/uart16550.{hpp,cpp}`):**
   - Add `static constexpr size_t kMaxRxFifoBytes = 4096U;` and drop incoming bytes once `rx_fifo_.size() >= kMaxRxFifoBytes` in both `PushRxByte` and `Write` (`kMcrLoop` loopback branch).

### 1B.3 `Clint::Reset()` `wall_clock_epoch_` Data Race (`src/devices/clint.{hpp,cpp}`)
- **Design:**
  - Store `wall_clock_enabled_` (`std::atomic<bool>`), `wall_clock_hz_` (`std::atomic<uint64_t>`), and `wall_clock_epoch_ns_` (`std::atomic<int64_t>`, steady_clock nanoseconds since epoch).
  - In `Clint::Reset()`, keep `wall_clock_epoch_ns_` immutable and reset wall-clock guest time via a single atomic store `mtime_.store(0ULL - WallClockTicks(), std::memory_order_release)` (matching `Clint::Write(kMtimeOffset, ...)`), eliminating both the data race and the two-field torn-read window.

### 1B.4 `GoldfishRtc` Alarm Delay Overflow & Timer Cancel Race (`src/devices/goldfish_rtc.{hpp,cpp}`)
- **Design:**
  - Replace `(delta_ns + kNsPerMs - 1ULL) / kNsPerMs` with overflow-free `(delta_ns / kNsPerMs) + ((delta_ns % kNsPerMs) != 0ULL ? 1ULL : 0ULL)`.
  - Cap `delay_ms` to `static constexpr uint64_t kMaxTimerDelayMs = 24ULL * 60ULL * 60ULL * 1000ULL;` (1 day) and pass `bool clamped = (raw_delay_ms > kMaxTimerDelayMs);` into the timer callback. In `OnAlarmTimerFired`, re-arm via `PrepareAlarmRescheduleLocked` **only** when `clamped && CurrentGuestTimeNsLocked() < alarm_next_ns_` (preserving existing unit tests that fire non-clamped alarms directly without advancing `mock_now_ns`).
  - Carry `CancelTimerFn schedule_cancel_cb;` inside `PendingTimerAction` so stale newly-created timers are always canceled with their paired cancel callback even if `SetAlarmScheduler({}, {})` ran concurrently.
  - Track `size_t pending_timer_ops_ = 0U;` + `std::condition_variable timer_op_cv_;` under `mu_`. `SetAlarmScheduler` and `~GoldfishRtc()` bump `++alarm_generation_`, clear `schedule_cb_ = {}`, wait until `pending_timer_ops_ == 0U`, steal `active_timer_id_`, unlock `mu_`, and invoke the saved cancel callback — closing all detach/teardown timer leaks and UAF windows.

### 1B.5 `VirtioMmioDevice` Ring Address Overflow & Power-of-Two `QueueNum` (`src/devices/virtio_mmio.cpp`)
- **Design:**
  - Add `CheckedAddU64(uint64_t base, uint64_t off, uint64_t& out)` and guard all ring address arithmetic in `PopAvailLocked` and `PushUsedLocked` (`q.driver + 2`, `q.driver + 4 + avail_slot * 2`, `q.device + 2`, `q.device + 4 + used_slot * 8`, `elem_paddr + 4`).
  - Enforce `std::has_single_bit(val32) && val32 <= 32768U && val32 <= queues_[queue_sel_].max_size` in `kRegQueueNum` writes (`<bit>`, C++20; VirtIO 1.2 §2.6).

### 1B.6 `AsyncIoPool::Shutdown()` `reserved_` Deadlock Window (`src/devices/async_io_pool.cpp`)
- **Design:**
  - Keep `WorkerLoop()` alive while `reserved_ > 0U`:
    - Wait predicate: `!queue_.empty() || capacity_notify_pending_ || (stopping_ && reserved_ == 0U)`
    - Exit branch: `} else if (stopping_ && reserved_ == 0U) { return; }`
  - In `CancelReservation()`: if `stopping_ && reserved_ == 0U`, notify `cv_.notify_all()`.
  - In `SubmitReserved()`: if `stopping_ && reserved_ == 0U`, notify `cv_.notify_all()` (otherwise `cv_.notify_one()`).

## 7. Left to the Builder

- Exact placement of unit tests within existing files (`test_csr_trap.cpp`, `test_mmu_tlb.cpp`, `test_gdb_stub.cpp`, `test_devices.cpp`, `test_virtio_fs.cpp`, `test_machine_components.cpp`).
- Exact helper decomposition inside `src/mmu/address_space.hpp` vs a dedicated internal header for aligned DRAM + relaxed atomic helpers, provided all layering rules (`prism_mmu` depends only on `prism_core`) are respected.
- Grouping of small commits (recommended: 4–6 commits across Part 1A and Part 1B, each verified green with `clang-format` + CTest).
