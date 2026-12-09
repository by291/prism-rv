# TB Caching, SMP Execution, Memory Ordering & Global Lock Hierarchy

This document describes `prism-rv`'s unified translation-block (TB) caching architecture, single-hart and multi-hart execution engine policies, wait-free Dekker self-modifying-code (SMC) coherence, global safepoint barrier, unified WFI scheduling, and the emulator-wide lock-ordering invariants.

---

## 1. Unified TB Keys, `PhysTbIndex`, `LocalVaddrCache` & `JitExecutionEngine`

### `TbSpecFlags` & Unified `TbKey` (`src/core/tb_spec_flags.hpp`, `src/jit/tb_types.hpp`)

Every compiled TB is uniquely keyed by `TbKey{phys_pc, priv, flags, phys_page1}`:
- **`phys_page1`:** Aligned 4 KiB second physical page for `0x...FFE` page-straddling 32-bit instructions (collapsed to `kInvalidPhysPage` when absent or identical to `phys_pc & ~0xFFF`). Including `phys_page1` in `TbKey` prevents COW / multi-address-space collisions without requiring separate straddle eviction tables on `FlushVaddrCache()`.
- **`TbSpecFlags` (`flags` bit layout):**
  - Bit `0`: `satp_active` (`satp.MODE != 0`)
  - Bit `1`: `straddle` (`(pc & 0xFFF) == 0xFFE`)
  - Bits `3:2`: `fs_state` (`0 = Off`, `1 = Initial/Clean`, `2 = Dirty`)
  - Bit `4`: `frm_invalid` (`fcsr.frm >= 5`)
  - Bit `5`: `pcrel` (VA-page-independent TB anchored on `cpu.pc_page_base`; enabled only in paged U-mode with no active breakpoints and never on `0x...FFE` straddles)
  - Bit `6`: `cboz_enabled` (`cbo.zero` permitted at current privilege)
- **`ClassifyTbChain(from, to)`:**
  - `DISALLOWED`: invalidated TB, mismatched `pcrel`, or `pcrel` crossing physical pages (would bypass `pc_page_base` update).
  - `CROSS_PAGE`: non-`pcrel` crossing a 4 KiB VA page or touching `0x...FFE` (must be unchained on `FlushVaddrCache()`).
  - `SAME_PAGE`: safe across `FlushVaddrCache()` and legal for lock-free atomic SMP chaining.

### `PhysTbIndex` (`src/jit/phys_tb_index.{hpp,cpp}`)

Shared non-locking physical TB store composed directly by `TbCache` (0 locks in `--smp 1`) and by `SharedTbStore` (under `mu_` in `--smp > 1`):
- **Pointer-stable storage:** `std::deque<CachedTb> tbs_` keeps raw `CachedTb*` pointers valid across inserts and invalidations until `Clear()`, supporting non-movable `std::atomic<bool> invalidated`.
- **5 `ankerl::unordered_dense::map` indices:** `phys_table_` (`TbKey → CachedTb*`, avalanching hash skipping struct padding), `patch_owner_table_`, `page_tbs_`, `active_patches_`, and `incoming_patches_`, plus `cross_page_addrs_`.
- **O(1) page invalidation & unchaining:** `page0_idx_`, `page1_idx_`, and `incoming_idx` support O(1) swap-and-pop removal. `InvalidatePhysPage` moves the victim vector out before erasing the bucket, unchains all incoming and outgoing edges inside one `CodeCache::BatchPatchScope`, detaches sibling straddle pages, and reports all emptied physical pages.

### `LocalVaddrCache` & 3-Bank `JumpCache` (`src/jit/local_vaddr_cache.hpp`)

Private per-hart lookup cache composed by both `TbCache` and `SharedTbPolicy`:
- **3 privilege banks (`USER`, `SUPERVISOR`, `MACHINE`):** `SetActivePriv` switches banks and updates `cpu.jump_cache_ptr` in O(1) without flushing.
- **Generation-stamped `vaddr_slots`:** Open-addressed table (initial 4,096 slots, 50% load) deliberately cleared in O(1) via `++bank.vaddr_gen` on `sfence.vma` / context switch (zero bucket writes). `LookupVaddr` checks `!slot.tb->IsInvalidated()` (`acquire`) for immediate SMP SMC visibility.
- **Inline `JumpCache`:** `alignas(16) std::array<JumpCacheEntry, 2048>` per bank (`(vaddr >> 1) & 0x7FF`), wiped only when `jump_cache_dirty == true`.

### Policy-Parameterized `JitExecutionEngine<StorePolicy>` (`src/machine/execution_engine.cpp`)

One unified engine eliminates single-hart vs. SMP drift with zero virtual dispatch inside the 256-hop `RunSlice` hot loop:
- **`PrivateTbPolicy` (`--smp 1`):** Owns private `CodeCache` + `TbCache`; chains both `SAME_PAGE` (threshold `>= 2`) and `CROSS_PAGE` (threshold `>= 4` within same `vflush_gen`).
- **`SharedTbPolicy` (`--smp > 1`):** Borrows `SharedTbStore&` + private `LocalVaddrCache`; compiles lock-free via `CompileToBuffer` and publishes via `EmitAndInsert` (retrying on `RETRY_STALE` and requesting a safepoint flush on `CACHE_FULL`); chains `SAME_PAGE` only (threshold `>= 2`), caching `kEdgeNotChainable = ~0U` in `edge_hot_` so cross-page edges never re-acquire `SharedTbStore::mu_`.
- **`ResolveTbFrontend`:** Shared vaddr-miss frontend enforcing IALIGN → `Translate(FETCH, 2)` → `IsPhysMapped` → strict SMP `mark_code_page` *before* reading `lo16` at `0x...FFE` → straddle page-2 check → `CheckPmpPageUniform` (falling back to 1-insn IR interp on sub-page PMP boundaries) → `TbSpecFlags` & `TbKey`.
- **Hotness filter (`EdgeHotEntry`) & `EpochSnapshot` ABA guard:** A 4,096-entry avalanche-hashed hotness table filters cold one-shot branches; `{flush_gen, vflush_gen, page_inv_gen}` is captured before `trampoline_.Enter(...)` so direct chaining and `next_tb` handoff never act on stale slots or pointers across flushes or SMC shootdowns.

---

## 2. SMP Shared `CodeCache` & Parallel Compilation (`SharedTbStore`)

- `--smp 1` runs on the calling thread with private caches; `--smp 2..8` spawns worker threads for harts `1..N-1` sharing one `64 MiB` `SharedTbStore` (fitting ARM64's `±128 MiB` `B` range).
- **Lock-free parallel compilation:** Each hart owns a private `Translator` and `JitBackend` (with private `CompileScratch`) and runs `TranslateBlock` + `CompileToBuffer` outside `SharedTbStore::mu_`, after marking its code page(s) and snapshotting `(flush_gen_, smc_write_seq_)`.
- **Short lock-install (`EmitAndInsert`):** Briefly locks `mu_` to reject stale compiles (`RETRY_STALE`), deduplicate peer compiles (`HIT_EXISTING`), materialize into `CodeCache` (or return `CACHE_FULL`), insert into `phys_index_`, and mark `AddressSpace::kSharedCodePageBit` (bit `31`, isolated from per-hart bits `0..30`).
- **Cache-line separation & zero UAF on SMC:** Read-mostly `flush_gen_`, `smc_write_seq_`, `page_inv_gen_` occupy a dedicated `alignas(64)` cache line. `SharedTbStore::InvalidatePhysPage(paddr)` always bumps `smc_write_seq_` (even when 0 TBs match, rejecting concurrent stale compiles), atomically unchains edges via `PatchU32Atomic`, marks victims `invalidated` (`release`), clears `kSharedCodePageBit`, and **preserves `tbs_` and `code_cache_` memory** until a global safepoint `FlushAll()`.

---

## 3. Wait-Free Dekker Cross-Hart SMC Shootdown

`AddressSpace::code_page_harts_` maintains one `std::atomic<uint32_t>` bitmask per 4 KiB DRAM page (bits `0..30` per-hart residency, bit `31` `SharedTbStore` residency):

```text
Compiling Hart (Hart A)                       Storing Hart (Hart B)
───────────────────────                       ─────────────────────
1. bus.MarkCodePage(P, A)  [acq_rel]          1. tlb.InstallWrite(VA, P)  [release]
2. fence(seq_cst)                             2. fence(seq_cst)
3. Remote SoftTlb::InvalidateAllWriteTags()   3. if (bus.IsCodePage(P)) [acquire]:
4. fence(seq_cst)                                  tlb.ClearWriteTagAtomic(VA)
5. Read guest instruction bytes from P             BroadcastCodePageWrite(P)
```

- **Completeness guarantee:** Either Hart A clears Hart B's `write_tag` before reading instruction bytes (forcing Hart B's next store to trap to `Mmu::HandleStoreTlbAndSmc`), or Hart B observes `IsCodePage(P) == true`, clears its own `write_tag`, and triggers `BroadcastCodePageWrite(P)`.
- **Deferred per-hart invalidation (`BroadcastCodePageWrite` + `DrainPendingSmc`):** Never mutates a remote hart's `LocalVaddrCache` or `cpu.exec_budget`. In SMP mode, invalidates `SharedTbStore` *first* and then re-loads `CodePageHartMask(P)` so any concurrent compiler is caught; pushes `P` into remote harts' `pending_smc_pages` under `hart->smc_mu` and sets `has_pending_smc = true` (`release`). Each hart drains its own queue at slice entry, inside `RunSlice`, before `ResolveMiss`, and on `fence.i`.
- **Guest memory ordering & RV64A atomics:** `IrOp::FENCE` emits ARM64 `dmb ish` / `x86_64` `mfence` / IR `seq_cst` fence. `AMO`, `LR`/`SC`, and Sv39/48/57 PTE `A`/`D` updates use C++20 `std::atomic_ref` hardware atomics/CAS over 4 KiB-aligned DRAM; `SoftTLB` fast-path stores divert to `store_slow` while `reservation_valid != 0`.

---

## 4. Global Safepoint Barrier & Unified WFI Scheduling (`SmpCoordinator`)

### Deadlock-Free Safepoint Barrier (`RunAtSafepoint` + `WfiSafepointGuard`)

Shared by `SharedTbStore` exhaustion resets (`RequestSharedFlush`) and multi-hart GDB all-stop pauses:
- **Zero lock nesting:** `safepoint_mu_`, `wake_mu_`, and `SharedTbStore::mu_` are strictly disjoint (never nested).
- **Participant states:** Running harts poll `SafepointRequested()` in `RunSlice` and park in `CheckSafepoint()`. Sleeping WFI harts wrap `wake_mu_` in RAII `WfiSafepointGuard` (incrementing `parked_harts_` *before* locking `wake_mu_` and waiting on `!safepoint_requested_` *after* unlocking `wake_mu_`), so WFI harts already count as parked without the leader touching `wake_mu_`. Exiting workers run `HartExitGuard` (`--total_active_harts_`).
- **Leader execution:** Waits until `parked_harts_ >= total_active_harts_`, **unlocks `safepoint_mu_` while `action()` runs** (keeping `safepoint_requested_ = true` so parked harts remain frozen while blocking GDB sessions never stall sibling WFI transitions), then clears `safepoint_requested_`, wakes followers, and (when `wake_wfi_after == true`) bumps `wfi_wake_epoch_` and calls `NotifyWakeAll()` outside `safepoint_mu_`.

### Unified WFI Idle Scheduling (`HandleWfiIdle`)

Both `--smp 1` and `--smp N` share `wake_mu_` + `wake_cv_` + per-hart `hart_next_timer_[kMaxHarts]`:
- Per Privileged Spec §3.3.3, wakes on any locally enabled pending interrupt `(EffectiveMip() & Mie()) != 0` even when global `MIE`/`SIE` is cleared.
- `ComputeNextTimerDeadline` tracks both `CLINT` `MTIP` (`mtimecmp[h]`) and `Sstc` `STIP` (`stimecmp`).
- **All harts parked (`sleeping_harts_ == num_harts`):** Halts cleanly if no timer or external wake source (`stdin`, GDB, async VirtIO) exists; sleeps bounded real time (`[50 µs, 2 ms]`, or `10 ms` untimed) in wall-clock mode (Linux); or monotonically fast-forwards `clint.AdvanceTo(min_timer)` in instruction-tick mode (`xv6`/bare-metal).
- **Sibling hart active (`sleeping_harts_ < num_harts`):** In wall-clock mode, waits on *this hart's own* `next_timer` (`[50 µs, 2 ms]`) instead of a flat 2 ms sleep so short Linux SMP timers (`hrtimer`, RCU) never oversleep.

---

## 5. Global Lock-Ordering & Concurrency Reference

Every mutex in `prism-rv` obeys a strict partial order verified under ThreadSanitizer (`--preset tsan`):

| Subsystem | Strict Lock Order (Outer → Inner) | Key Invariants |
|---|---|---|
| **SMP & JIT** | `SmpCoordinator::safepoint_mu_`, `SmpCoordinator::wake_mu_`, `SharedTbStore::mu_`, `HartContext::smc_mu` | **Pairwise disjoint** (never nested); `on_ipi_wake_` / `on_irq_wake_` / `NotifyWakeAll` invoked strictly outside locks |
| **Platform MMIO** | `Uart16550::mu_` → `Plic::mu_`<br>`GoldfishRtc::mu_` → `Plic::mu_` | `Plic::mu_` is a leaf lock; `tx_callback_` and RTC `IoEventLoop` schedule/cancel callbacks run strictly outside device locks |
| **VirtIO & Async I/O** | `VirtioMmioDevice::mu_` → `{Plic::mu_, HartContext::smc_mu, AsyncIoPool::mu_, VirtioAsyncDispatcher::mu_, VirtioBlkBackend::flush_mu_, UserNetBackend::tx_mu_ → IoEventLoop::task_mu_}` | Never reversed; `VirtioAsyncDispatcher::mu_` and `VirtioBlkBackend::flush_mu_` are never nested; `ResetAndDrain` drops `VirtioMmioDevice::mu_` before `DrainAsync()`; blocking host syscalls never run under `VirtioMmioDevice::mu_` |
| **Host Event Loop** | `IoEventLoop::lifecycle_mu_` → `IoEventLoop::task_mu_` → `SyncOp::mu` | Never held across user callbacks or `io_thread_.join()`; `Post()` takes only `task_mu_` (non-blocking) |
| **Sandboxed FUSE** | `FuseServer::inode_mu_` → `FuseHandleTable::mu_` | Never reversed; data/handle opcodes and `HandleOpendir` directory scans never hold `inode_mu_`; `::close(fd)` runs after unlocking `FuseHandleTable::mu_` |
| **GDB Stub** | `GdbStub::client_fd_` is `std::atomic<int>` (lock-free); breakpoints/watchpoints mutated only inside `RunAtSafepoint` | `CloseClient` exchanges `client_fd_` to `-1` before `::close(fd)`; `SyncWatch(false)` barrier completes before socket close |
