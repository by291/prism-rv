# Phase 4 Design Specification — Multi-Hart SMP (`--smp <N>`, `xv6 CPUS=3`)

**Date:** 2026-12-06  
**Status:** Draft (Pending Builder Check & User Approval)  
**Target Branch:** `main`  
**Depends On:** Phase 2 (Page-Granular TB Invalidation), Phase 3A (`RV64GC` with `THREAD_LOCAL=__thread` SoftFloat-3), Phase 3B (GDB Remote Stub)

---

## 1. Intent & Why Now

`prism-rv` currently emulates a single RISC-V hart (`mhartid = 0`) on one host thread, with single-hart `CLINT`/`PLIC`, non-atomic software `LR`/`SC`/`AMO` helpers, and no-op `FENCE`. Real operating systems — including upstream `xv6-riscv`'s default `CPUS=3` build and Phase 5 SMP Linux — require true multi-hart concurrency, cross-hart interrupts (CLINT IPIs & multi-context PLIC), RVWMO memory barriers, and hardware-atomic synchronization.

Phase 4 brings full multi-threaded SMP emulation (`--smp <N>`, `N` in `1..8`, default `1`) to `prism-rv`, running each guest hart on a dedicated host thread with per-hart JIT caches, native ARM64 `dmb ish` barriers, host hardware atomics (`std::atomic_ref` / CAS) for `RV64A`, thread-safe multi-hart peripherals, and cross-hart SMC coherence.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **CLI & Hart Topology**:
   - Add `--smp <N>` (`uint32_t num_harts = 1`, valid range `1..8`).
   - All `N` harts reset at the ELF entry PC in M-mode with `cpu.mhartid = h` and `cpu.gpr[10] = h` (`a0 = hartid`).
   - `--smp 1` runs Hart 0 directly on the caller thread with zero extra thread/sync overhead and full `--gdb` compatibility.
   - `--smp > 1` with `--gdb` returns `Status::Error(ErrorCode::INVALID_ARGUMENT, ...)` cleanly (multi-hart GDB deferred out of Phase 4 per user scope).
2. **Per-Hart Execution Context & Independent JIT Caches (Approach 1)**:
   - Each hart owns an independent `CpuState` (`alignas(64)` to eliminate false sharing), `CsrBank`, `SoftTlb`, `Mmu`, `Translator`, `RuntimeEnv`, `ExecStats`, and `JitState` (`Arm64Trampoline`, `CodeCache`, `Arm64Backend`, `TbCache`).
   - Zero global JIT compilation locks, zero concurrent cross-thread `B` patching races, and zero RCU/STW code-cache reclamation complexity; matches macOS Apple Silicon's per-thread `MAP_JIT` W^X (`pthread_jit_write_protect_np`) natively.
3. **RVWMO Memory Ordering (`IrOp::FENCE`) & True Multi-Hart `RV64A` Atomics (Approach A)**:
   - Add `IrOp::FENCE` emitted by `TranslateRvi` for `RvOpcode::FENCE`, lowered to native ARM64 `dmb ish` in `Arm64Backend` and `std::atomic_thread_fence(std::memory_order_seq_cst)` in `IrInterpreter`.
   - Upgrade `HelperAmo` to execute true host hardware atomic operations (`std::atomic_ref<uint32_t/uint64_t>` -> ARM64 LSE `swpal`/`ldaddal`/CAS) directly on guest DRAM, with a fallback mutex only for rare MMIO atomics.
   - Upgrade `HelperLr` / `HelperSc` to QEMU MTTCG-style atomic load + hardware `compare_exchange_strong` (CAS) on guest DRAM, storing `(reservation_paddr, reservation_value, reservation_size)` in `CpuState` while keeping local-hart store invalidation for same-hart ABA.
   - Make Sv39 hardware PTE `A`/`D` updates in `Mmu::CommitAdUpdate` atomic via `std::atomic_ref<uint64_t>::compare_exchange_strong` so concurrent page-table walks never lose `A`/`D` bits or clobber concurrent OS PTE updates.
4. **Multi-Hart Peripherals & Cross-Hart Wakeups**:
   - **`Clint`**: supports up to `kMaxHarts = 8` harts (`msip[h]` at `+0x0000 + 4*h`, `mtimecmp[h]` at `+0x4000 + 8*h`, shared monotonic `mtime` at `+0xBFF8`), mutex-protected MMIO with lock-free atomic `Mtime()` / `MsipPending(h)` / `MtipPending(h)` fast getters, plus an `on_ipi_wake` callback invoked when any hart writes `msip[target] = 1`.
   - **`Plic`**: supports `2 * num_harts` contexts (`2*h` = M-mode, `2*h + 1` = S-mode, up to `16` contexts), mutex-protected `Read`/`Write`/`SetIrq`, atomic per-context pending outputs `MeipPending(h)` / `SeipPending(h)`, plus an `on_irq_wake` callback when any context becomes pending.
   - **`Uart16550`, `VirtioBlk`, `SifiveTest`**: internal `std::mutex` guarding concurrent MMIO/RX accesses, strictly respecting lock hierarchy (`Device::mu_` -> `Plic::mu_`, never reversed).
   - **Deadlock-free Multi-Hart `WFI` & `mtime`**: shared `wake_mu_` + `wake_cv_` + `sleeping_harts_` wakes sleeping harts immediately on IPI, PLIC IRQ, stdin, or stop request, and fast-forwards `mtime` to the minimum pending timer across all harts only when all `N` harts are simultaneously in `WFI`.
5. **Cross-Hart SMC Coherence (`AddressSpace` + Wait-Free Remote `write_tag` Shootdown)**:
   - Replace `AddressSpace`'s single-bit code-page bitmap with a per-page atomic hart bitmask (`std::unique_ptr<std::atomic<uint32_t>[]> code_page_harts_`, bit `h` = Hart `h` holds compiled TBs on that 4 KiB page).
   - **Order `MarkCodePage` before `TranslateBlock`** in `ResolveTb` so the page is marked before guest instruction bytes are fetched.
   - **Wait-free remote `write_tag` shootdown (Dekker protocol, Builder Check call)**:
     - When `MarkCodePage(paddr, hart_id)` transitions `0 -> nonzero` under `--smp > 1`, emit `std::atomic_thread_fence(std::memory_order_seq_cst)` and atomically store `kInvalidTlbTag` into every remote hart's 256 `SoftTlbEntry::write_tag` slots via `std::atomic_ref<uint64_t>` (touching only `write_tag`, never `read_tag`/`exec_tag`/`host_addend`), followed by `seq_cst` fence before fetching guest instructions.
     - Symmetrically, in `Mmu::HandleStoreTlbAndSmc()` under SMP (`--smp > 1`), after `SoftTlb::InstallWrite` writes `write_tag` atomically, issue `seq_cst` fence and re-check `bus_.IsCodePage(paddr)`; if now marked, immediately clear `write_tag` to `kInvalidTlbTag` and invoke `on_code_page_write_`.
     - This eliminates the stale `SoftTlb.write_tag` bypass window unconditionally — with zero blocking/quiesce deadlock risk and zero `--smp 1` overhead — ensuring `xv6` page reuse without `fence.i` and live cross-hart code patching never bypass SMC invalidation.
   - On any DRAM write or VirtIO DMA touching a page with `code_page_harts_[idx] != 0`, enqueue `page_base` into every affected hart's pending invalidation queue so each hart safely executes `InvalidatePhysPage(page_base)` on its own thread at slice entry or `fence.i`.
6. **Exit Criteria & Verification**:
   - Unit tests covering multi-hart `Clint`, multi-context `Plic`, atomic `Mmu::CommitAdUpdate`, `IrOp::FENCE` lowering (`dmb ish`), multi-threaded `RV64A` `AMO`/`LR`/`SC` stress (lock contention + shared counter exactness), cross-hart IPI (`WFI` wakeup), and cross-hart SMC invalidation.
   - Official `riscv-tests` (**427/427**) and `ctest` (**100%**) pass with zero regressions.
   - Unmodified upstream `xv6-riscv` boots with **`--smp 3`** (`hart 0`, `hart 1 starting`, `hart 2 starting`) and passes **full `usertests` (`ALL TESTS PASSED`)** cleanly across repeated back-to-back runs without deadlocks, panics, or corruption.

### Non-Goals
- Multi-hart GDB Remote Stub (`--smp > 1 --gdb`) — deferred to a dedicated follow-up.
- Shared global `CodeCache` with RCU/epoch reclamation (Approach 2).
- Inline ARM64 LSE `AMO`/`LR`/`SC` fast paths inside `Arm64Backend` (Approach B — can be layered cleanly later if profiling warrants).
- `N > 8` harts (`xv6-riscv` caps `NCPU = 8`; `kMaxHarts = 8` fits comfortably in a `uint32_t` bitmask and keeps CLINT/PLIC footprints small).

### Anti-Goals
- **No `--smp 1` regression**: single-hart `compute_bench`, `fp_bench`, and `xv6 CPUS=1` throughput must remain intact.
- **No host `ldaxr`/`stlxr` spanning multiple guest instructions**: ARM64 exclusive monitors cannot survive intervening helper calls or memory ops and would livelock guest `LR`/`SC` loops.
- **No data races under C++20 memory model**: all cross-hart shared mutable state (`mtime`, `code_page_harts_`, `stop_requested_`, `pending_smc`, device state, guest atomics) uses proper `std::atomic` / `std::atomic_ref` / `std::mutex`.
- **Project invariants**: zero C++ exceptions in `src/`, zero `std::vector<bool>` in new/modified code, zero compiler warnings (`-Wall -Wextra -Wpedantic`), rocksql 2-space `clang-format` clean.

---

## 3. Approaches Considered

### Dimension 1 — Multi-Hart JIT Cache Model
- **Approach 1: Per-Hart Independent `CodeCache` + `TbCache` *(Selected)***
  - Each hart thread owns its own `CodeCache` (`16 MiB` when `num_harts > 1`, `64 MiB` when `num_harts == 1`) and `TbCache`. Cross-hart SMC delivers invalidation requests to each hart's own queue, drained on its own thread.
  - **Trade-off**: Uses ~32–48 MiB extra RAM at `--smp 3` and compiles kernel TBs once per hart (~1–2 ms), in exchange for zero compilation lock contention, native alignment with macOS per-thread `MAP_JIT` W^X, zero concurrent patching races, and zero RCU/STW complexity.
- **Approach 2: Shared Global `CodeCache` + RCU / STW Reclamation *(Rejected)***
  - Saves a few dozen MiB of RAM at the cost of a global TB lock, concurrent `B` patching hazards, and stop-the-world / epoch-based code-cache reclamation.

### Dimension 2 — `FENCE` & `RV64A` Atomics
- **Approach A: Native `IrOp::FENCE` (`dmb ish`) + Host `std::atomic_ref` / CAS in Helpers *(Selected)***
  - Emits native single-instruction `dmb ish` for `FENCE`, uses C++20 `std::atomic_ref` (compiling to ARM64 LSE `swpal`/`ldaddal`/CAS on Apple Silicon) inside `HelperAmo`, and uses atomic load + `compare_exchange_strong` inside `HelperLr`/`HelperSc`.
  - **Trade-off**: Keeps IR/RegAlloc/Arm64Backend changes minimal (only `IrOp::FENCE`), shares one battle-tested atomic engine across `jit` and `ir-interp`, avoids ARM64 `ldaxr`/`stlxr` livelock, and leaves the door open for optional inline LSE fast paths later.
- **Approach B: Inline LSE Fast Paths in `Arm64Backend` *(Rejected for Phase 4)***
  - Requires extending `IrOp`, `IrVerifier`, `IrOptimizer`, `RegAlloc`, `IrInterpreter`, and `Arm64Backend` simultaneously before establishing an SMP baseline.

---

## 4. Architecture & Component Design

### 4.1 `IrOp::FENCE` (IR, Optimizer, Verifier, Interpreter, RegAlloc, ARM64 Backend)
- **`src/ir/ir_op.hpp`**:
  - Add `IrOp::FENCE` after `CALL_HELPER` (mnemonic `"fence"`, `dst = kInvalidTemp`, `src1 = kInvalidTemp`, `src2 = kInvalidTemp`, `subop = 0`, `imm = 0`).
  - `IrOpHasSideEffects(IrOp::FENCE) == true` (prevents dead-code elimination).
  - `IrOpCanTrap(IrOp::FENCE) == false`.
- **`src/ir/ir_builder.{hpp,cpp}`**: add `void EmitFence();`.
- **`src/ir/ir_verifier.cpp`**: validate `dst == kInvalidTemp && src1 == kInvalidTemp && src2 == kInvalidTemp`.
- **`src/ir/ir_printer.cpp`**: print `"fence"`.
- **`src/ir/ir_optimizer.cpp`**: preserve `IrOp::FENCE` cleanly during DCE/coalescing (acts as an opaque non-trapping side-effecting op; note `IrOp::FENCE` must flush/invalidate any cached guest memory assumptions — `IrOptimizer` only caches guest GPRs/FPRs in registers across straight-line ops, which are private per-hart and unaffected by `FENCE`).
- **`src/ir/ir_interpreter.cpp`**: execute `std::atomic_thread_fence(std::memory_order_seq_cst);`.
- **`src/jit/reg_alloc.cpp`**: `IrOp::FENCE` has zero defs/uses (handled naturally by existing operand-free path).
- **`src/jit/arm64/arm64_backend.cpp`**: emit `a.dmb(asmjit::a64::MemBarrier::kIsh);` (and invalidate `live_nzcv_`? `dmb` does not touch NZCV, though clearing `live_nzcv_` is harmless).
- **`src/frontend/trans_rvi.cpp`**: replace the Phase 1 no-op comment for `RvOpcode::FENCE` with `ctx.ir.EmitFence(); return TransStatus::CONTINUE;`.

### 4.2 `CpuState`, `AddressSpace`, & Atomic `Mmu` + `RV64A` Helpers

#### `CpuState` (`src/core/cpu_state.hpp`)
- Add two trivially copyable fields alongside `reservation_valid` / `reservation_paddr`:
  ```cpp
  uint64_t reservation_value = 0;  // Value atomically loaded by `lr.w`/`lr.d` for CAS verification
  uint8_t reservation_size = 0;    // Width in bytes (`4` or `8`) of active `lr` reservation
  ```
- Add `uint32_t async_exit_flag = 0;` (or keep `exec_budget` atomic? Wait: `Arm64Backend` loads `exec_budget` into `x20` at TB entry and stores it back at TB exit — writing `cpu->exec_budget` from another thread would race with the JIT trampoline's `str x20, [x19, #exec_budget]`!).
  - **CRITICAL INVARIANT**: Never mutate another hart's `CpuState::exec_budget` from a remote thread! Instead, each `Hart` owns a separate `std::atomic<bool> wake_or_sync_pending_{false}` (checked at every outer `Machine::RunHart()` slice boundary — every <= 4,096 instructions, i.e., ~2 µs!). Zero data races with JIT `x20`!
- Keep `static_assert(std::is_standard_layout_v<CpuState>)`, `std::is_trivially_copyable_v<CpuState>`, `offsetof(gpr) == 0`, and `sizeof(CpuState) <= 4096`.

#### `AddressSpace` (`src/mmu/address_space.{hpp,cpp}`)
- Replace `std::vector<uint64_t> code_page_words_` with `std::unique_ptr<std::atomic<uint32_t>[]> code_page_harts_` (one `uint32_t` hart bitmask per 4 KiB DRAM page, size `num_pages_`).
- Default-parameterized API preserving 100% single-hart source compatibility:
  - `bool MarkCodePage(uint64_t paddr, uint32_t hart_id = 0)`: `fetch_or(1u << hart_id, acq_rel)`, returns `true` iff the page transitioned from `0 -> nonzero` (so `Machine` knows to bump `global_write_tag_epoch_`!).
  - `void UnmarkCodePage(uint64_t paddr, uint32_t hart_id = 0) noexcept`: `fetch_and(~(1u << hart_id), acq_rel)`.
  - `uint32_t CodePageHartMask(uint64_t paddr) const noexcept`: `load(acquire)`.
  - `bool IsCodePage(uint64_t paddr) const`: `CodePageHartMask(paddr) != 0U`.
  - `void ClearAllCodePages(uint32_t hart_id = 0)`: clears bit `hart_id` across all `num_pages_` (plus a `ClearAllCodePagesAllHarts()` if needed).
- Note: `AddressSpace` move constructor/assignment moves `code_page_harts_` cleanly (`std::unique_ptr` is movable!).

#### `Mmu` (`src/mmu/mmu.{hpp,cpp}`)
- In `Mmu::CommitAdUpdate(const WalkResult& walk)`:
  - When `uint8_t* ptr = bus_.DramHostPtr(walk.pte_addr, 8)` (always true for DRAM page tables):
    - Execute `std::atomic_ref<uint64_t> pte_atom(*reinterpret_cast<uint64_t*>(ptr));`
    - Loop with `compare_exchange_weak(expected, expected | required_ad, std::memory_order_acq_rel, std::memory_order_acquire)`: if another hart modified only `A`/`D` bits (same PPN & permission bits), merge our `required_ad` atomically; if another hart modified `V`/PPN/permissions concurrently, re-walk once from the top!
  - Notify `on_code_page_write_` if `bus_.IsCodePage(walk.pte_addr)`.

#### `RuntimeHelpers` (`src/core/runtime_helpers.{hpp,cpp}`)
- Add `AddressSpace* bus = nullptr;` and `std::mutex* mmio_amo_mutex = nullptr;` (and `std::function<void(uint64_t paddr)> on_code_page_write;`) to `RuntimeEnv` so `HelperLr`, `HelperSc`, and `HelperAmo` can access DRAM pointers directly via `env->bus->DramHostPtr(tr.paddr, size)` without breaking existing single-hart unit tests (if `env->bus == nullptr`, fall back to `env->mmu->Load/Store` as before!).
- **`HelperLr`**:
  - Validates alignment and translates via `env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::LOAD)`.
  - If `env->bus != nullptr` and `uint8_t* ptr = env->bus->DramHostPtr(tr.paddr, size)`:
    - Loads atomically via `std::atomic_ref<uint32_t/uint64_t>::load(aq ? seq_cst : acquire)`.
    - Stores `cpu->reservation_valid = true`, `reservation_paddr = tr.paddr`, `reservation_value = raw`, `reservation_size = size`.
    - Returns `NormalizeLoadValue(width, raw)`.
  - Else falls back to `env->mmu->Load(...)`.
- **`HelperSc`**:
  - Validates alignment and translates via `env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::STORE)`.
  - Checks `reserved = cpu->reservation_valid && cpu->reservation_paddr == tr.paddr && cpu->reservation_size == size`, clears `cpu->reservation_valid = false`. If `!reserved`, returns `1ULL`.
  - If `env->bus != nullptr` and `uint8_t* ptr = env->bus->DramHostPtr(tr.paddr, size)`:
    - Executes `std::atomic_ref<uint32_t/uint64_t>::compare_exchange_strong(expected, desired, std::memory_order_acq_rel, std::memory_order_acquire)` (or `seq_cst` if `aq || rl`).
    - If CAS fails -> returns `1ULL`.
    - If CAS succeeds -> if `env->bus->IsCodePage(tr.paddr)` and `env->on_code_page_write`, invokes `env->on_code_page_write(tr.paddr & ~kPageMask)`; returns `0ULL`.
  - Else falls back to `env->mmu->Store(...)`.
- **`HelperAmo`**:
  - Validates alignment and translates via `env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::STORE)` (and verifies read permission via `Translate(LOAD)` or single combined check — note RISC-V requires AMO addresses to be both readable and writable, matching existing `HelperAmo` behavior: keep checking `LOAD` + `STORE` translation before touching memory so read-only pages still raise `STORE_AMO_PAGE_FAULT` without mutating `PTE.A`!).
  - If `env->bus != nullptr` and `uint8_t* ptr = env->bus->DramHostPtr(tr.paddr, size)`:
    - Dispatches `SWAP`/`ADD`/`XOR`/`AND`/`OR` directly to `std::atomic_ref<uint32_t/uint64_t>` (`exchange`, `fetch_add`, `fetch_xor`, `fetch_and`, `fetch_or` with `std::memory_order_acq_rel` / `seq_cst`), and `MIN`/`MAX`/`MIN_U`/`MAX_U` via lock-free `compare_exchange_weak` loop.
    - Invalidates local reservation if overlapping, notifies `on_code_page_write` if `IsCodePage(tr.paddr)`, and returns `NormalizeLoadValue(width, old_val)`.
  - Else (MMIO atomic): locks `env->mmio_amo_mutex` (if non-null) around `mmu->Load` + `EvalAmoOp` + `mmu->Store`.
- **Single-hart `HelperStoreSlow` & local `SoftTlb`**:
  - Note: in JIT mode, a guest `sd` to DRAM that hits `SoftTlb` writes directly via ARM64 `str`. If that `sd` happens to be on the SAME hart between `lr.d` and `sc.d` to the exact same address writing a *different* value, `HelperSc`'s CAS automatically catches it and returns `1`! If it writes the *same* value (same-hart ABA), wait: existing `test_translator_tb.cpp` tests `lr.d; sd (different val); sc.d`, which CAS catches cleanly; and `HelperStoreSlow` continues calling `InvalidateReservationForStore`.

### 4.3 Multi-Hart Devices (`src/devices/`)

#### `Clint` (`src/devices/clint.{hpp,cpp}`)
- `static constexpr uint32_t kMaxHarts = 8U;`
- Constructor: `explicit Clint(uint32_t num_harts = 1U, std::function<void(uint32_t hart_id)> on_ipi_wake = {});`
- State:
  - `uint32_t num_harts_` (clamped `1..kMaxHarts`)
  - `std::array<std::atomic<uint32_t>, kMaxHarts> msip_{}` (offset `0x0000 + 4 * h`)
  - `std::array<std::atomic<uint64_t>, kMaxHarts> mtimecmp_` (initialized to `UINT64_MAX`, offset `0x4000 + 8 * h`)
  - `std::atomic<uint64_t> mtime_{0}` (offset `0xBFF8`)
  - `mutable std::mutex mu_` serializing multi-byte `WriteRegSlice` read-modify-writes; `Mtime()`, `Mtimecmp(h)`, `MtipPending(h)`, `MsipPending(h)` use lock-free `std::memory_order_acquire` loads!
- Methods:
  - `void AdvanceTicks(uint64_t ticks) noexcept` (atomic `fetch_add`)
  - `void AdvanceTo(uint64_t target_mtime) noexcept` (atomic monotonic max CAS loop — never moves `mtime` backwards!)
  - `uint64_t Mtime() const noexcept`
  - `uint64_t Mtimecmp(uint32_t hart_id = 0U) const noexcept`
  - `bool MtipPending(uint32_t hart_id = 0U) const noexcept`
  - `bool MsipPending(uint32_t hart_id = 0U) const noexcept`
- When `Write` writes `1` to `msip[h]`, invokes `on_ipi_wake_(h)` (outside lock!) so Hart `h` immediately wakes from `WFI`.

#### `Plic` (`src/devices/plic.{hpp,cpp}`)
- `static constexpr uint32_t kMaxHarts = 8U;`
- `static constexpr uint32_t kMaxContexts = kMaxHarts * 2U;` (`16`)
- Constructor: `explicit Plic(uint32_t num_harts = 1U, std::function<void()> on_irq_wake = {});`
- Context mapping (matches QEMU `virt` & `xv6-riscv` `kernel/plic.c`):
  - Hart `h` M-mode context = `2 * h`
  - Hart `h` S-mode context = `2 * h + 1`
- Thread safety:
  - `mutable std::mutex mu_` protects `priorities_`, `level_words_`, `pending_words_`, `claimed_words_`, `enable_words_`, `thresholds_` in `SetIrq`, `Read`, `Write`.
  - `std::array<std::atomic<bool>, kMaxContexts> context_pending_{}` enables lock-free `MeipPending(uint32_t hart_id = 0U)` / `SeipPending(uint32_t hart_id = 0U)` in every hart's `SyncIrqLines()`!
  - Whenever `UpdateContextOutputs()` transitions any context from `false -> true`, invokes `on_irq_wake_()` (outside `mu_`!) to wake sleeping `WFI` harts.

#### `Uart16550`, `VirtioBlk`, & `SifiveTest`
- **`Uart16550`**: add `std::mutex mu_` protecting `rx_fifo_` and register fields in `Read`, `Write`, `PushRxByte`, `SetTxCallback`; compute `(irq_level)` inside `mu_` and invoke `tx_callback_` / `plic_.SetIrq(...)` cleanly without lock inversion (`Uart16550::mu_` -> `Plic::mu_`, release `mu_` before `tx_callback_`).
- **`VirtioBlk`**: add `std::mutex mu_` protecting `Read`, `Write`, and `ProcessQueue()` (holding `mu_` while executing disk I/O + DMA, invoking `plic_.SetIrq` cleanly via `VirtioBlk::mu_` -> `Plic::mu_` and `on_code_page_write_` outside or cleanly without acquiring device locks inside `on_code_page_write_`).
- **`SifiveTest`**: callback sets `std::atomic<bool> poweroff_requested_` and `std::atomic<int> poweroff_exit_code_` and wakes all harts via `wake_cv_.notify_all()`.

### 4.4 `Machine` Multi-Hart Orchestration (`src/core/machine.{hpp,cpp}`)

```cpp
struct Machine::Hart {
  alignas(64) CpuState cpu{};
  uint32_t hart_id = 0;
  SoftTlb tlb;
  CsrBank csrs;
  ExecStats stats{};
  RuntimeEnv env{};
  Translator translator;
  Mmu mmu;
  std::unique_ptr<JitState> jit;

  // Cross-hart SMC invalidation queue (drained on this hart's own thread).
  std::mutex smc_mu;
  std::vector<uint64_t> pending_smc_pages;
  std::atomic<bool> has_pending_smc{false};

  uint64_t last_instret = 0;
  uint64_t tick_remainder = 0;
};
```

- **Per-hart `CodeCache` size**:
  - `num_harts == 1`: `CodeCache::kDefaultCapacityBytes` (`64 MiB`).
  - `num_harts > 1`: `16 MiB` per hart (`16ULL * 1024ULL * 1024ULL`), easily holding all of `xv6`/`Linux` kernel + user hot code with 0 flushes.
- **Cross-hart SMC flow**:
  - In `ResolveTb(Hart& hart, Addr pc)`: call `MarkHartCodePage(hart, tr.paddr)` (and straddle page 2 if present) **before** `hart.translator.TranslateBlock(...)`. When `bus_.MarkCodePage(paddr, hart.hart_id)` transitions `0 -> nonzero` and `num_harts > 1`, `ShootdownRemoteWriteTags(hart.hart_id)` issues a `seq_cst` fence, atomically clears `write_tag = kInvalidTlbTag` across all `256` entries of every other hart's `SoftTlb` via `std::atomic_ref<uint64_t>`, and issues a second `seq_cst` fence before reading guest instruction bytes.
  - `SoftTlb::InstallWrite` / `FlushVaddr` / `FlushAll` / `InvalidateAllWriteTags` write `entry.write_tag` via `std::atomic_ref<uint64_t>` (`release`) so concurrent remote clears remain 100% C++20 data-race-free while keeping `SoftTlbEntry` standard-layout, trivially copyable, and 32 bytes.
  - In `Mmu::HandleStoreTlbAndSmc()` (when SMP mode is enabled on `Mmu`): after `tlb_.InstallWrite(vaddr, dram_page)`, issue a `seq_cst` fence and re-check `bus_.IsCodePage(paddr)`; if true, immediately clear `write_tag` back to `kInvalidTlbTag` and invoke `on_code_page_write_(paddr & ~kPageMask)`.
  - `Machine::BroadcastCodePageWrite(uint64_t paddr, int32_t origin_hart_id)`:
    - Reads `uint32_t mask = bus_.CodePageHartMask(paddr);`
    - For each hart `h` where `(mask & (1u << h)) != 0`:
      - If `static_cast<int32_t>(h) == origin_hart_id`: invalidate immediately on Hart `h` (`InvalidateHartCodePage(*harts_[h], paddr)`).
      - For every other hart `j != origin_hart_id`: lock `harts_[j]->smc_mu`, push `paddr & ~kPageMask`, set `has_pending_smc.store(true, release)`.
  - At the top of every slice in `RunHartLoop(Hart& hart)` and inside `HelperFenceI` (via `env.on_drain_smc`):
    - Check `hart.has_pending_smc.load(acquire)`: if true, swap out `pending_smc_pages` under `smc_mu`, clear `has_pending_smc`, and call `InvalidateHartCodePage(hart, page)` for each page.
- **Global Stop & Shutdown Coordination**:
  - `std::atomic<bool> stop_requested_{false}` and `std::atomic<int> final_exit_code_{0}`.
  - Any hart triggering `SifiveTest` poweroff, HTIF `tohost`, `max_insns`, `Ctrl-A x`, or host `SIGINT` sets `stop_requested_ = true` and calls `wake_cv_.notify_all()`.
  - `Machine::Run()`:
    - When `num_harts == 1`: runs `RunHartLoop(*harts_[0], tty_guard.Active())` directly on the calling thread (zero extra threads!).
    - When `num_harts > 1`: spawns `std::thread` for harts `1..num_harts-1` running `RunHartLoop(*harts_[h], /*is_primary=*/false)`, runs Hart 0 on the calling thread (`is_primary = true`, polling `stdin`), sets `stop_requested_ = true` + `wake_cv_.notify_all()` when Hart 0 exits (or when any worker triggers stop), joins all worker threads, aggregates per-hart `ExecStats` into `stats_`, and returns `final_exit_code_`.
- **Multi-Hart `WFI` & `mtime` Coordination (`HandleWfiIdle`)**:
  - Single-hart (`num_harts == 1`): preserves exact existing Phase 3B behavior (including GDB `PollFd()` multiplexing).
  - Multi-hart (`num_harts > 1`):
    1. If `(hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL` or `stop_requested_.load()` -> clear `wfi_requested`, return `true`.
    2. Compute this hart's own `next_timer` (`mtimecmp(h)` / `stimecmp`) and store it in `hart_next_timer_[h]` (`std::atomic<uint64_t>`).
    3. Increment `sleeping_harts_` (`fetch_add(1)`).
    4. Lock `wake_mu_`:
       - If `sleeping_harts_.load() == num_harts_`:
         - If `hart.hart_id == 0` and stdin enabled: poll stdin briefly (`2 ms`).
         - Find minimum `next_timer` across all `harts_`. If `< UINT64_MAX`, call `clint_.AdvanceTo(min_timer)` and `wake_cv_.notify_all()`!
         - Else if `!can_poll_stdin`: set `stop_requested_ = true`, `wake_cv_.notify_all()`, return `false` (all harts halted in `WFI` with no timer or stdin).
         - Else: `wake_cv_.wait_for(lock, 10ms)`.
       - Else (at least one other hart is running and advancing `mtime`):
         - `wake_cv_.wait_for(lock, 2ms, [&] { return stop_requested_.load() || clint_.MsipPending(h) || clint_.MtipPending(h) || plic_.MeipPending(h) || plic_.SeipPending(h); })`.
    5. Decrement `sleeping_harts_`, reset `hart_next_timer_[h] = UINT64_MAX`, re-sync IRQ lines, and wake if `(EffectiveMip() & Mie()) != 0`.

### 4.5 CLI Options (`src/main.cpp`)
- Add `--smp <N>`: `"Number of RISC-V harts (1..8, default: 1)"`, default `1`, `CLI::Range(1U, 8U)`.

---

## 5. What Is Left to the Builder

- Exact helper decomposition inside `Machine::RunHartLoop` vs `Machine::Run` so single-hart and multi-hart code share 95%+ of the loop without duplication.
- Exact `max_insns` aggregation in multi-hart mode (maintaining a shared `std::atomic<uint64_t> total_guest_insns_` updated per slice so `--max-insns` bounds total retired instructions cleanly across all harts).
- Exact `xv6-riscv` multi-hart pytest timeout and back-to-back iteration count (e.g., 2 back-to-back `usertests -q` + 1 full `usertests` with `--smp 3`).

---

## 6. Verification Plan

1. **Unit Tests (`ctest`)**:
   - `test_devices.cpp`: multi-hart `Clint` (`msip[0..3]`, `mtimecmp[0..3]`, `AdvanceTo`, IPI callback) and multi-context `Plic` (`2*N` contexts `0..7`, independent claim/complete/enable/threshold per hart).
   - `test_ir.cpp` & `test_jit_runtime.cpp`: `IrOp::FENCE` verify/print/optimize/interpret + `Arm64Backend` emits ARM64 `dmb ish` (verified via Capstone disassembler!).
   - `test_mmu_tlb.cpp`: `AddressSpace` per-hart `MarkCodePage`/`UnmarkCodePage`/`CodePageHartMask`/`ClearAllCodePages(hart_id)` isolation + concurrent multi-threaded `Mmu::CommitAdUpdate` stress test.
   - `test_smp.cpp` (new dedicated SMP unit & integration suite):
     1. **Multi-hart atomic contention stress** (`--smp 4`, both `JIT` and `IR_INTERP`): 4 harts concurrently executing `amoadd.d`, `amoswap.w` spinlocks, and `lr.d`/`sc.d` CAS loops on shared DRAM counters -> verify 100% exact final sums with zero lost updates.
     2. **Cross-hart CLINT IPI & `WFI` wakeup** (`--smp 3`, `JIT` and `IR_INTERP`): Harts 1 and 2 sleep in `WFI`, Hart 0 writes `msip[1]` and `msip[2]`, Harts 1 & 2 handle `MSIP` trap, increment a shared flag, and Hart 0 powers off cleanly via `SifiveTest`.
     3. **Cross-hart SMC invalidation** (`--smp 2`, `JIT`): Hart 1 runs a compiled loop while Hart 0 patches an instruction inside Hart 1's hot loop page -> Hart 1 observes the patched instruction and exits cleanly without hanging on stale JIT code.
     4. **Validation**: `--smp 0`, `--smp 9`, and `--smp 2 --gdb 1234` fail cleanly with `INVALID_ARGUMENT`.
2. **Full Regression**:
   - `clang-format --dry-run --Werror`, 0 compiler warnings, 0 C++ exceptions in `src/`, 0 `std::vector<bool>` in new/modified code.
   - `ctest --preset default` (100% pass).
   - Official `riscv-tests` (**427/427** pass, `jit` + `ir-interp`).
   - `tests/system/test_gdb_stub.py` (pass on `--smp 1`).
3. **SMP `xv6-riscv` Exit Criteria (`tests/system/test_xv6.py` / `test_xv6_smp.py`)**:
   - Boot unmodified `xv6-riscv` with **`--smp 3`**, verify `"xv6 kernel is booting"`, `"hart 1 starting"`, `"hart 2 starting"`, `"$ "`.
   - Pass `usertests -q` twice back-to-back AND full `usertests` (`ALL TESTS PASSED`) under `--smp 3` without deadlocks, panics, or corruption!
