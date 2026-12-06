# Phase 4 — Multi-Hart SMP (`--smp <N>`, `xv6 CPUS=3`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add full multi-threaded SMP emulation (`--smp <N>`, `1..8`, default `1`) to `prism-rv` with per-hart independent JIT caches, native ARM64 `dmb ish` fences, true host hardware `RV64A` atomics (`std::atomic_ref` / CAS), thread-safe multi-hart `CLINT`/`PLIC`/`UART`/`VirtioBlk`, wait-free cross-hart SMC coherence, and verified unmodified `xv6-riscv` `--smp 3` full `usertests`.

**Architecture:** Refactor `Machine` around per-hart `Hart` instances owning independent `alignas(64) CpuState`, `CsrBank`, `SoftTlb`, `Mmu`, `Translator`, `ExecStats`, and `JitState` (`16 MiB` `CodeCache` per hart when `num_harts > 1`). Coordinate shared DRAM and MMIO via atomic per-page hart bitmasks (`AddressSpace`), Dekker wait-free remote `SoftTlbEntry::write_tag` shootdown, `std::atomic_ref` PTE A/D updates and `RV64A` helpers, and a shared `condition_variable` for multi-hart `WFI`/IPI/PLIC wakeups.

**Tech Stack:** C++20 (`<atomic>`, `std::atomic_ref`, `<mutex>`, `<condition_variable>`, `<thread>`), asmjit ARM64 (`dmb ish`), GTest, pytest + upstream `xv6-riscv` (`CPUS=3`).

**Spec:** [docs/superpowers/specs/2026-12-06-phase4-smp-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-06-phase4-smp-design.md)

## Global Constraints

- **Code style**: rocksql-aligned Google C++20 style in `.clang-format` (`IndentWidth: 2`, `AccessModifierOffset: -1`, `ColumnLimit: 100`), `PascalCase` functions/methods, `SCREAMING_SNAKE_CASE` enum values, `kCamelCase` constants, `snake_case_` member variables, `// ===...===` file banners, clear logical blank lines, and detailed invariant comments.
- **No C++ exceptions in `src/`**: zero `throw`/`try`/`catch`; use `Status` / `Result<T>` / `bool` / `std::optional`.
- **No `std::vector<bool>`** in new or modified code.
- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic`, zero `clang-format --dry-run --Werror` issues.
- **Zero `--smp 1` regression**: `--smp 1` runs directly on the caller thread with `--gdb` intact and zero multi-hart sync overhead.
- **Build note**: `cmake --build --preset default` runs with `BypassSandbox: true`; `clang-format`, `ctest` (non-TCP), `riscv-tests`, and `git` run sandboxed.

## Review Focus

1. **Stale `SoftTlb.write_tag` bypass across harts**: `ResolveTb` must call `MarkCodePage` BEFORE `TranslateBlock`, shoot down remote harts' `SoftTlbEntry::write_tag` via `std::atomic_ref` on `0 -> nonzero`, and `Mmu::HandleStoreTlbAndSmc` must re-check `IsCodePage` after `seq_cst` fence when SMP is active — pinned in Tasks 3 & 5.
2. **No remote mutation of `CpuState::exec_budget`**: Remote threads must never write another hart's `CpuState::exec_budget` (which races with JIT `x20`); cross-hart SMC and stop requests use dedicated atomics checked at slice boundaries — pinned in Task 5.
3. **Concurrent Sv39 PTE hardware `A`/`D` updates**: `Mmu::CommitAdUpdate` must use `std::atomic_ref<uint64_t>` CAS so concurrent walks on shared page tables never lose `A`/`D` bits or overwrite concurrent OS PTE changes — pinned in Task 3.
4. **Multi-hart `WFI` + `mtime` deadlock/starvation**: A single hart sleeping in `WFI` must not jump `mtime` under running harts, must wake immediately on CLINT `msip` IPI or PLIC IRQ, and all harts simultaneously sleeping in `WFI` must fast-forward `mtime` to the minimum pending timer — pinned in Tasks 2 & 5.
5. **Lock ordering across shared devices**: Strict lock hierarchy `Uart16550::mu_` -> `Plic::mu_`, `VirtioBlk::mu_` -> `Plic::mu_`, callbacks (`tx_callback_`, `on_ipi_wake_`, `on_irq_wake_`) invoked outside device mutexes — pinned in Task 2.

---

### Task 1: Native `IrOp::FENCE` Across IR, Interpreter, ARM64 Backend (`dmb ish`), & Frontend

**Files:**
- Modify: `src/ir/ir_op.hpp`, `src/ir/ir_builder.hpp`, `src/ir/ir_builder.cpp`, `src/ir/ir_verifier.cpp`, `src/ir/ir_printer.cpp`, `src/ir/ir_optimizer.cpp`, `src/ir/ir_interpreter.cpp`, `src/jit/arm64/arm64_backend.cpp`, `src/frontend/trans_rvi.cpp`
- Test: `tests/unit/test_ir.cpp`, `tests/unit/test_jit_runtime.cpp`

**Interfaces:**
- Produces: `IrOp::FENCE`, `IrBuilder::EmitFence()`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_ir.cpp` and `tests/unit/test_jit_runtime.cpp`**
  - In `tests/unit/test_ir.cpp`: verify `EmitFence()` verifies cleanly, prints `"fence"`, survives `OptimizeIr()` without being DCE'd, and executes cleanly in `RunIrBlock()`.
  - In `tests/unit/test_jit_runtime.cpp`: compile an `IrBlock` containing `EmitFence()`, disassemble the emitted ARM64 machine code with Capstone (`Disassembler::DisassembleArm64`), and assert it contains `"dmb"` / `"ish"`.
- [ ] **Step 2: Build and watch tests fail (`FENCE` / `EmitFence` undefined)**
- [ ] **Step 3: Implement `IrOp::FENCE` end-to-end across IR, interpreter, `Arm64Backend` (`a.dmb(asmjit::a64::MemBarrier::kIsh)`), and `TranslateRvi`**
- [ ] **Step 4: Format, build (0 warnings), run `ctest`**
- [ ] **Step 5: Commit (`feat(ir,jit): add IrOp::FENCE lowered to ARM64 dmb ish`)**

---

### Task 2: Thread-Safe Multi-Hart Peripherals (`Clint`, `Plic`, `Uart16550`, `VirtioBlk`, `SifiveTest`)

**Files:**
- Modify: `src/devices/clint.{hpp,cpp}`, `src/devices/plic.{hpp,cpp}`, `src/devices/uart16550.{hpp,cpp}`, `src/devices/virtio_blk.{hpp,cpp}`, `src/devices/sifive_test.{hpp,cpp}`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Produces in `Clint`:
  - `static constexpr uint32_t kMaxHarts = 8U;`
  - `explicit Clint(uint32_t num_harts = 1U, std::function<void(uint32_t hart_id)> on_ipi_wake = {});`
  - `void SetIpiWakeCallback(std::function<void(uint32_t hart_id)> cb);`
  - `void AdvanceTicks(uint64_t ticks) noexcept;`
  - `void AdvanceTo(uint64_t target_mtime) noexcept;`
  - `uint64_t Mtime() const noexcept;`
  - `uint64_t Mtimecmp(uint32_t hart_id = 0U) const noexcept;`
  - `bool MtipPending(uint32_t hart_id = 0U) const noexcept;`
  - `bool MsipPending(uint32_t hart_id = 0U) const noexcept;`
- Produces in `Plic`:
  - `static constexpr uint32_t kMaxHarts = 8U;`
  - `static constexpr uint32_t kMaxContexts = kMaxHarts * 2U;`
  - `explicit Plic(uint32_t num_harts = 1U, std::function<void()> on_irq_wake = {});`
  - `void SetIrqWakeCallback(std::function<void()> cb);`
  - `bool MeipPending(uint32_t hart_id = 0U) const noexcept;`
  - `bool SeipPending(uint32_t hart_id = 0U) const noexcept;`

- [ ] **Step 1: Write failing multi-hart `Clint` and multi-context `Plic` unit tests in `tests/unit/test_devices.cpp`**
  - Test `Clint(4, wake_cb)`: independent `msip[0..3]` at `+0..+12` (writing `1` to `msip[2]` fires `wake_cb(2)`), independent `mtimecmp[0..3]` at `+0x4000..+0x4018`, monotonic `AdvanceTo` never moving backwards.
  - Test `Plic(4, wake_cb)`: context `2*h` (M-mode) and `2*h+1` (S-mode) enable/threshold/claim/complete isolation across harts 0..3, level re-latching, and `wake_cb` firing on pending assertion.
- [ ] **Step 2: Build and watch tests fail**
- [ ] **Step 3: Implement thread-safe multi-hart `Clint`, `Plic`, `Uart16550`, `VirtioBlk`, and `SifiveTest` (strict lock ordering, callbacks outside locks)**
- [ ] **Step 4: Format, build (0 warnings), run `ctest`**
- [ ] **Step 5: Commit (`feat(devices): add multi-hart CLINT/PLIC and thread-safe MMIO locking`)**

---

### Task 3: Per-Hart Atomic Code-Page Bitmask (`AddressSpace`), Atomic `SoftTlb::write_tag`, & Atomic Sv39 `Mmu`

**Files:**
- Modify: `src/mmu/address_space.{hpp,cpp}`, `src/mmu/soft_tlb.{hpp,cpp}`, `src/mmu/mmu.{hpp,cpp}`
- Test: `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Produces in `AddressSpace`:
  - `bool MarkCodePage(uint64_t paddr, uint32_t hart_id = 0);` (returns `true` iff transitioned `0 -> nonzero`)
  - `void UnmarkCodePage(uint64_t paddr, uint32_t hart_id = 0) noexcept;`
  - `uint32_t CodePageHartMask(uint64_t paddr) const noexcept;`
  - `bool IsCodePage(uint64_t paddr) const;`
  - `void ClearAllCodePages(uint32_t hart_id = 0);`
- Produces in `SoftTlb`:
  - `std::atomic_ref<uint64_t>` writes on `write_tag` in `InstallWrite`, `FlushVaddr`, `FlushAll`, `InvalidateAllWriteTags`, plus `ClearWriteTagAtomic(uint64_t vaddr) noexcept`.
- Produces in `Mmu`:
  - `Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t paddr)> on_code_page_write = {}, bool smp_mode = false);`
  - Atomic `std::atomic_ref<uint64_t>` CAS in `CommitAdUpdate()` + SMP Dekker `seq_cst` re-check in `HandleStoreTlbAndSmc()`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mmu_tlb.cpp`**
  - Test `AddressSpace` per-hart `MarkCodePage`/`UnmarkCodePage`/`CodePageHartMask`/`ClearAllCodePages(hart_id)`: hart 0 & hart 1 both mark page P (`0 -> nonzero` returns `true` only on first); unmarking hart 0 leaves `IsCodePage(P) == true` (mask `0b10`); unmarking hart 1 clears `IsCodePage(P) == false`.
  - Test multi-threaded concurrent `Mmu::Translate` on shared Sv39 page tables verifying atomic `A`/`D` updates never lose bits across 4 host threads.
- [ ] **Step 2: Build and watch tests fail**
- [ ] **Step 3: Implement atomic `AddressSpace` hart bitmask, atomic `SoftTlb::write_tag`, and atomic `Mmu::CommitAdUpdate` + SMP Dekker re-check**
- [ ] **Step 4: Format, build (0 warnings), run `ctest`**
- [ ] **Step 5: Commit (`feat(mmu): add atomic per-hart code-page bitmask, SoftTlb write_tag, and PTE A/D CAS`)**

---

### Task 4: True Hardware `RV64A` Atomics (`std::atomic_ref` `AMO` & CAS `LR`/`SC`)

**Files:**
- Modify: `src/core/cpu_state.hpp`, `src/core/runtime_helpers.{hpp,cpp}`
- Test: `tests/unit/test_translator_tb.cpp`

**Interfaces:**
- Produces in `CpuState`:
  - `uint64_t reservation_value = 0;`
  - `uint8_t reservation_size = 0;`
- Produces in `RuntimeEnv`:
  - `AddressSpace* bus = nullptr;`
  - `std::mutex* mmio_amo_mutex = nullptr;`
  - `std::function<void(uint64_t paddr)> on_code_page_write;`
  - `std::function<void()> on_drain_smc;`

- [ ] **Step 1: Write failing unit test in `tests/unit/test_translator_tb.cpp`**
  - Add `TranslatorTbTest.LrScCasDetectsExternalMemoryModificationAndAmoUsesHostAtomics`:
    - Execute `lr.d`, mutate the DRAM word directly from outside (simulating a remote hart), execute `sc.d` -> assert `sc.d` fails (`rd == 1`) and preserves the remote write!
    - Execute concurrent 4-thread `HelperAmo(ADD)` on a shared DRAM address -> assert exact sum (`4 * 10000`).
- [ ] **Step 2: Build and watch test fail**
- [ ] **Step 3: Implement `std::atomic_ref` hardware `HelperAmo`, CAS `HelperLr`/`HelperSc`, and `on_drain_smc` hook in `HelperFenceI`**
- [ ] **Step 4: Format, build (0 warnings), run `ctest` and `427/427 riscv-tests`**
- [ ] **Step 5: Commit (`feat(runtime): upgrade RV64A LR/SC and AMO helpers to host hardware atomics`)**

---

### Task 5: Multi-Hart `Machine::Hart` Refactor, Remote `write_tag` Shootdown, Multi-Hart `WFI`/`mtime`, & `--smp <N>` CLI

**Files:**
- Modify: `src/core/machine.{hpp,cpp}`, `src/main.cpp`, `CMakeLists.txt`
- Create/Test: `tests/unit/test_smp.cpp`

**Interfaces:**
- Produces in `MachineConfig`:
  - `uint32_t num_harts = 1U;`
- Produces in `Machine`:
  - `uint32_t HartCount() const noexcept;`
  - `const CpuState& Cpu(uint32_t hart_id = 0U) const noexcept;`
  - `const CsrBank& Csrs(uint32_t hart_id = 0U) const noexcept;`
- CLI flag in `src/main.cpp`: `--smp <N>` (`1..8`, default `1`).

- [ ] **Step 1: Wire `tests/unit/test_smp.cpp` in `CMakeLists.txt` and write failing SMP integration tests**
  - `SmpTest.ConfigValidationRejectsOutOfRangeHartsAndSmpGdb`: `--smp 0`, `--smp 9`, `--smp 2 --gdb 1234` return `INVALID_ARGUMENT`.
  - `SmpTest.FourHartAtomicContentionExactness` (parameterized `JIT` & `IR_INTERP`): 4 harts run `amoadd.d`, `amoswap.w` spinlock + non-atomic counter, and `lr.d`/`sc.d` CAS loop `2000` iterations each -> assert exact final counters (`8000` each) and `SifiveTest` exit code `0`.
  - `SmpTest.ThreeHartClintIpiWakesWfiHarts` (parameterized `JIT` & `IR_INTERP`): Harts 1 & 2 enable `MSIE` and execute `wfi`; Hart 0 writes `msip[1]` and `msip[2]`; Harts 1 & 2 handle M-mode software interrupt, atomically increment shared wake count, and Hart 0 powers off once `wake_count == 2`.
  - `SmpTest.CrossHartLiveSmcInvalidatesHotLoop` (`JIT`): Hart 1 spins in a tight compiled loop while Hart 0 overwrites the loop back-edge instruction with a `nop` (`0x00000013`) -> Hart 1 breaks out and Hart 0 powers off cleanly (proves wait-free remote `write_tag` shootdown + cross-hart SMC invalidation without `fence.i`!).
- [ ] **Step 2: Build and watch tests fail (`num_harts` not declared)**
- [ ] **Step 3: Refactor `Machine` around `struct Hart`, implement per-hart `JitState` (`16 MiB` when `num_harts > 1`), `MarkCodePage` before `TranslateBlock` + Dekker `ShootdownRemoteWriteTags`, `BroadcastCodePageWrite`, multi-hart `HandleWfiIdle`/`mtime`, worker thread lifecycle, and `--smp` CLI flag**
- [ ] **Step 4: Format, build (0 warnings), run `ctest` (all SMP tests green!) and `427/427 riscv-tests`**
- [ ] **Step 5: Commit (`feat(machine,cli): add multi-hart SMP execution, cross-hart SMC shootdown, and --smp flag`)**

---

### Task 6: Unmodified `xv6-riscv` `--smp 3` System Test, Full Verification, & `docs/ROADMAP.md` Update

**Files:**
- Create: `tests/system/test_xv6_smp.py`
- Modify: `docs/ROADMAP.md`

- [ ] **Step 1: Write `tests/system/test_xv6_smp.py`**
  - Boot unmodified `xv6-riscv` with `--smp 3 --stats`:
    1. Verify `"xv6 kernel is booting"`, `"hart 1 starting"`, `"hart 2 starting"`, `"$ "`.
    2. Run `usertests -q` twice back-to-back (verifying `ALL TESTS PASSED` both times).
    3. Run full `usertests` (`ALL TESTS PASSED`), then clean `Ctrl-A x` shutdown (`exit_code == 0`).
- [ ] **Step 2: Run `test_xv6_smp.py` and verify 100% pass with zero deadlocks/panics**
- [ ] **Step 3: Update `docs/ROADMAP.md` (Phase 4 -> Completed ✅ with verified results, Phase 5 -> Recommended Next) and run full verification gate (`clang-format`, no-exceptions/no-`vector<bool>`, `ctest`, `427/427 riscv-tests`, `test_gdb_stub.py`, `test_xv6_smp.py`)**
- [ ] **Step 4: Commit (`test(smp): add xv6-riscv --smp 3 usertests suite and update roadmap`)**
