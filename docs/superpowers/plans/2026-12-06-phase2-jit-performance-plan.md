# `prism-rv` Phase 2 Implementation Plan — JIT Performance & Compiler Depth

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate Phase 1's full-`CodeCache` thrashing and per-instruction ARM64 hot-path overhead so full `xv6-riscv` `usertests` runs within `≤ 1.6x` of `qemu-system-riscv64` and compute benchmarks reach `≥ 60%` of QEMU TCG, with zero regressions on `riscv-tests` (`335/335`) and bit-exact IR-vs-JIT parity.

**Architecture:** Five tightly coupled optimizations layered cleanly onto Phase 1 without altering the ~39-op flat IR or `IrInterpreter`: (1) physical-page-granular TB invalidation (`InvalidatePhysPage`) with reverse edge unchaining and `AddressSpace::UnmarkCodePage`; (2) backend immediate-operand folding (`RegAlloc` elided-temp hook) and live-NZCV flag reuse across `SET_COND → WRITE_GPR → BRANCH_COND`; (3) pinned `x21 = tlb_ptr`, signed-`x20` lazy `instret` accounting, deferred `JumpCache`-hit PC stores, and opt-in `--inline-stats`; (4) `SifiveTest` (`0x100000`) poweroff device + freestanding RV64IMAC compute benchmark; (5) full regression and QEMU comparison verification.

**Tech Stack:** C++20 (Apple Clang 21), CMake + Ninja (`CMakePresets.json`), `asmjit::a64::Assembler`, `capstone`, `gtest`, Python 3 + `pytest` (`.venv`), `riscv64-elf-gcc`, `qemu-system-riscv64`.

**Spec:** [docs/superpowers/specs/2026-12-06-phase2-jit-performance-design.md](../specs/2026-12-06-phase2-jit-performance-design.md)

## Global Constraints

- **Style & Conventions:** 4-space indent, `AccessModifierOffset: -2`, `ColumnLimit: 100`, `AlignTrailingComments: Always` (`.clang-format`); `#pragma once` on line 1 + closed `// ===...===` banner; `PascalCase` functions/methods; `SCREAMING_SNAKE_CASE` enum values; right-aligned trailing field/enum comments.
- **Zero C++ Exceptions in `src/`:** Never introduce `throw`, `try`, or `catch` in `src/`; use `Status` / `Result<T>` (`src/core/status.hpp`).
- **`asmjit` & ABI:** Strictly `asmjit::a64::Assembler` + `CodeHolder` (never `Compiler`); never touch Darwin `x18`; maintain `CpuState` standard-layout, trivially copyable, `gpr` at offset 0, `< 4 KiB`.
- **IR Stability:** Do not modify `IrOp` set or `IrInterpreter` semantics; `IrInterpreter` remains the bit-exact differential oracle (including `minstret`/`instret`).
- **Build & Test:** Zero warnings under `-Wall -Wextra -Wpedantic`, zero `clang-format --dry-run --Werror` violations, `ctest` 2/2 and `riscv-tests` 335/335 green.

## Review Focus

1. **Self-modifying currently executing TB on `InvalidatePhysPage`:** When TB `A` on page `P` stores into page `P`, `InvalidatePhysPage(P)` must unchain incoming/self edges, keep `A`'s bytes valid in `CodeCache` until `A` exits, set `exec_budget = 0`, prevent `Machine` from re-chaining invalidated `A`, and re-translate page `P` on next entry. *(Pinned in Task 1)*
2. **`0x...FFE` straddling TB across two physical pages during `InvalidatePhysPage`:** Writing to either `phys_page0` OR `phys_page1` of a straddling TB must invalidate it cleanly and detach it from the sibling page in `page_tbs_` and `straddle_phys_keys_` without leaving dangling pointers. *(Pinned in Task 1)*
3. **ARM64 immediate folding & `LiveNzcv` clobber soundness:** Immediate folding must preserve signed/unsigned 32-bit `W`-op sign extension, 5-bit vs 6-bit shift masks, ARM64 logical bitmask legality (never emitting invalid `and/orr/eor #imm`), and `LiveNzcv` MUST clear on any NZCV-clobbering op (`GUEST_LOAD`, `GUEST_STORE`, `CALL_HELPER`, `DIV*`, `REM*`, `SET_COND`, `BRANCH_COND`, branch-target label, or redef of `live_nzcv.temp`). *(Pinned in Task 2)*
4. **Signed `x20` lazy `instret` precision across negative overshoot, mid-TB traps, and `csrr`/`csrw minstret`:** When `exec_budget = 1` runs a 4-insn TB (`x20` becomes `-3`), `instret` must advance by exactly `+4` (not `+1`); `csrr minstret` mid-TB must observe exact prior-TB + `insns_so_far`; `csrw minstret` must not be overwritten by the trampoline epilogue delta; and mid-TB faults must not double-count `instret`. *(Pinned in Task 3)*
5. **Null `cpu.tlb_ptr` safety with pinned `x21`:** Synthetic tests that call `Arm64Trampoline::Enter` with `cpu.tlb_ptr == nullptr` must still route `GUEST_LOAD`/`GUEST_STORE` safely to the slow path (via a static all-invalid `SoftTlbEntry[1024]` fallback table loaded into `x21`) without segfaulting on `[x21, ...]`. *(Pinned in Task 3)*

---

## File Map

- Modify: `src/core/{cpu_state.hpp, stats.hpp, machine.hpp, machine.cpp}`, `src/main.cpp`
- Modify: `src/mmu/{address_space.hpp, address_space.cpp}`
- Modify: `src/jit/{jit_backend.hpp, tb_cache.hpp, tb_cache.cpp, target_reg_info.hpp, reg_alloc.hpp, reg_alloc.cpp}`
- Modify: `src/jit/arm64/{trampoline.hpp, trampoline.cpp, arm64_backend.hpp, arm64_backend.cpp}`
- Create: `src/devices/{sifive_test.hpp, sifive_test.cpp}`
- Create: `tests/system/workloads/{start.S, link.ld, compute_bench.c}`
- Modify: `CMakeLists.txt`, `tests/unit/{test_mmu_tlb.cpp, test_chaining.cpp, test_reg_alloc.cpp, test_jit_runtime.cpp, test_devices.cpp, test_machine_elf.cpp}`, `tests/diff/test_ir_vs_jit.cpp`, `tests/system/{conftest.py, test_xv6.py, benchmark_qemu.py, README.md}`, `docs/ROADMAP.md`

---

### Task 1: Page-Granular TB Invalidation (`AddressSpace`, `TbCache`, `Machine`)

**Files:**
- Modify: `src/core/stats.hpp`, `src/mmu/address_space.{hpp,cpp}`, `src/jit/jit_backend.hpp`, `src/jit/tb_cache.{hpp,cpp}`, `src/core/machine.{hpp,cpp}`
- Test: `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_chaining.cpp`, `tests/unit/test_machine_elf.cpp`

**Interfaces:**
- Consumes: `AddressSpace`, `SoftTlb`, `CodeCache`, `JitBackend`, `TbKey`, `CompiledTb`, `Status`.
- Produces:
  - `void AddressSpace::UnmarkCodePage(uint64_t paddr) noexcept;`
  - `ExecStats::page_invalidations` (`uint64_t = 0`)
  - `CompiledTb` fields: `uint64_t phys_page0 = kInvalidPhysPage;`, `uint64_t phys_page1 = kInvalidPhysPage;`, `bool invalidated = false;` (plus `TbKey` stored per TB inside `TbCache`, keeping `jit_backend.hpp` free of `TbKey` circular include!)
  - `CompiledTb* TbCache::Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb, uint64_t phys_page1 = kInvalidPhysPage);`
  - `size_t TbCache::InvalidatePhysPage(uint64_t paddr);`
  - `uint64_t TbCache::PageInvalidationCount() const noexcept;`
  - `void Machine::InvalidateCodePage(uint64_t paddr);` (replaces `FlushAllJit()` in `mmu_` and `virtio_blk_` `on_code_page_write` callbacks!)

- [ ] **Step 1: Write failing tests for page-granular invalidation (Review Focus #1 & #2)**
  - In `tests/unit/test_mmu_tlb.cpp`: assert `AddressSpace::UnmarkCodePage(paddr)` clears only that page's code bit, and a subsequent `Mmu::Store` to that page re-installs `SoftTlbEntry::write_tag` without firing `on_code_page_write`.
  - In `tests/unit/test_chaining.cpp`:
    - Compile and chain `TB_A` (page `P0`) → `TB_B` (page `P1`) and `TB_C` (page `P2`) → `TB_D` (page `P2`). Call `tb_cache.InvalidatePhysPage(P1)`: assert `TB_B` is invalidated (`LookupPhys == nullptr`), `TB_A`'s outgoing branch is restored to `orig_insn` (unchained), `TB_A`/`TB_C`/`TB_D` remain cached (`FlushCount() == 0`, `PageInvalidationCount() == 1`), and `TB_C → TB_D` stays chained!
    - **Review Focus #2:** Insert a `0x...FFE` straddling TB spanning `(P0, P1)`; invalidate `P1` and verify the straddling TB is removed from `phys_map_`, `page_tbs_[P0]`, and `straddle_phys_keys_`.
    - **Review Focus #1:** Self-modifying TB on `P0` overwrites its own code page via `Mmu::Store` while `TB_C` on `P2` is also cached; assert `P0` re-translates to the new instruction, `TB_C` survives (`FlushCount() == 0`), and `P0` is unmarked as a code page until re-executed.

- [ ] **Step 2: Run targeted tests to confirm failure**
  - Run: `cmake --build --preset default --target prism_unit_tests` (expected compile failure on missing `UnmarkCodePage` / `InvalidatePhysPage`).

- [ ] **Step 3: Implement `AddressSpace::UnmarkCodePage`, `TbCache::InvalidatePhysPage`, and `Machine::InvalidateCodePage`**
  - Store `TbKey` + `phys_page0`/`phys_page1` in an internal `TbRecord` or on `CompiledTb` inside `TbCache` (`std::deque<CompiledTb>`). Maintain `page_tbs_` and `incoming_patches_` symmetrically on `Insert`, `Chain`, `FlushVaddrCache`, `InvalidatePhysPage`, and `FlushAll`.
  - In `Machine::RunJitSlice`, check `!owner_tb->invalidated && !next_tb->invalidated` and `page_invalidation_count` before calling `TbCache::Chain`. Print `page_invalidations` in `Machine::PrintStats`.

- [ ] **Step 4: Format, build, and run `ctest`**
  - Run: `clang-format --dry-run --Werror ... && cmake --build --preset default && ctest --test-dir build --output-on-failure`
  - Expected: Zero warnings, 2/2 test binaries pass.

- [ ] **Step 5: Commit**
  - `git commit -m "perf(jit): add page-granular TB invalidation and AddressSpace::UnmarkCodePage"`

---

### Task 2: `RegAlloc` Elided-Temp Support + ARM64 Immediate Folding & Live-NZCV Branch Reuse

**Files:**
- Modify: `src/jit/reg_alloc.{hpp,cpp}`, `src/jit/arm64/arm64_backend.cpp`
- Test: `tests/unit/test_reg_alloc.cpp`, `tests/diff/test_ir_vs_jit.cpp`

**Interfaces:**
- Consumes: `IrBlock`, `IrOp`, `TargetRegInfo`, `asmjit::a64::Assembler`, `Disassembler`.
- Produces:
  - `RegAllocResult AllocateRegisters(const IrBlock& block, const TargetRegInfo& target, const std::vector<bool>* elided_temps = nullptr);`
  - Backend-internal `Arm64FoldingPlan AnalyzeArm64Folding(const IrBlock& block)` + `IsArm64LogicalImm64(uint64_t)` + `LiveNzcv` tracker in `src/jit/arm64/arm64_backend.cpp`.

- [ ] **Step 1: Write failing tests (Review Focus #3)**
  - In `tests/unit/test_reg_alloc.cpp`: pass `elided_temps` marking 10 `CONST_I64` temps elided; assert none receive physical registers or spill slots and `spill_bytes_needed == 0` on a 4-register synthetic pool.
  - In `tests/diff/test_ir_vs_jit.cpp`:
    - Differential test covering immediate-folded `ADDI`/`SUB`/`ADDIW` (imm `0`, `+1`, `+4095`, `+4096` shifted `1<<12`, `-1`, `-2048`, out-of-range `0x123456`), immediate shifts (`SLLI`/`SRLI`/`SRAI`/`SLLIW`/`SRLIW`/`SRAIW` with `0`, `1`, `31`, `63`), logical immediates (`ANDI`/`ORI`/`XORI` with valid ARM64 bitmasks like `0xFF`, `0xFFF`, `~0xFFFULL`, `0x5555555555555555ULL` AND non-bitmask `0x123` fallback!), `BEQ`/`BNE` against `x0` (`cbz`/`cbnz`), and real RV64 `slti a0, a1, 10; bne a0, x0, target` + `slt` followed by NZCV-clobbering `ld` before `bne` (verifying `LiveNzcv` invalidates cleanly!).
    - Disassemble compiled ARM64 bytes via `Disassembler::DisassembleArm64` and assert emitted code contains immediate forms (`add x..., #`, `cbz`/`cbnz`, and `b.lt` without extra `cmp` on `slti+bne`)!

- [ ] **Step 2: Run tests to verify failure**
  - Run: `cmake --build --preset default --target prism_unit_tests prism_diff_tests` (expected compile/assertion failure).

- [ ] **Step 3: Implement `elided_temps` in `RegAlloc` and `AnalyzeArm64Folding` + `LiveNzcv` in `Arm64Backend`**
  - Verify `IsArm64LogicalImm64` via `asmjit::arm::Utils::isLogicalImm` (or exact 64-bit bitmask check; never rely on silent failure — check `IsArm64LogicalImm64(val)` before committing to fold!).
  - Clear `live_nzcv.temp = kInvalidTemp` at every branch-target label, every `CALL_HELPER`, `GUEST_LOAD`, `GUEST_STORE`, `DIV*`/`REM*`, `SET_COND`, `BRANCH_COND`, and any op redefining `live_nzcv.temp`.

- [ ] **Step 4: Format, build, and run `ctest` + `riscv-tests`**
  - Run: `cmake --build --preset default && ctest --test-dir build --output-on-failure && RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests/isa .venv/bin/pytest tests/system/test_riscv_tests.py -n auto -q`
  - Expected: Zero warnings, `ctest` 2/2 pass, `riscv-tests` 335/335 pass.

- [ ] **Step 5: Commit**
  - `git commit -m "perf(jit): fold ARM64 immediates, elide folded constants in RegAlloc, and reuse live NZCV"`

---

### Task 3: Hot-Path Micro-Optimizations (Pinned `x21`, Lazy `instret`, Deferred `JumpCache` PC Stores, `--inline-stats`)

**Files:**
- Modify: `src/core/cpu_state.hpp`, `src/core/runtime_helpers.cpp`, `src/jit/target_reg_info.hpp`, `src/jit/arm64/trampoline.{hpp,cpp}`, `src/jit/arm64/arm64_backend.{hpp,cpp}`, `src/core/machine.{hpp,cpp}`, `src/main.cpp`
- Test: `tests/unit/test_jit_runtime.cpp`, `tests/diff/test_ir_vs_jit.cpp`, `tests/unit/test_machine_elf.cpp`, `tests/unit/test_chaining.cpp`

**Interfaces:**
- Consumes: `CpuState`, `SoftTlbEntry`, `Arm64Trampoline`, `Arm64Backend`.
- Produces:
  - `CpuState::exec_budget` (`int64_t = 0`), `CpuState::slice_start_budget` (`int64_t = 0`) (standard-layout, `< 4 KiB`).
  - `MakeArm64TargetRegInfo()` reserves `x21` (pinned `tlb_ptr`), callee-saved pool = `x22`–`x27`.
  - `struct Arm64BackendConfig { bool enable_inline_stats = false; };`
  - `Arm64Backend(const Arm64Trampoline&, const RuntimeHelperTable&, Arm64BackendConfig cfg = {});`
  - `MachineConfig::enable_inline_stats = false;` and CLI flag `--inline-stats` in `src/main.cpp`.

- [ ] **Step 1: Write failing tests (Review Focus #4 & #5)**
  - In `tests/unit/test_jit_runtime.cpp`: assert `x21` equals `cpu.tlb_ptr` inside JIT code, equals the non-null dummy invalid TLB table when `cpu.tlb_ptr == nullptr`, and `Enter` advances `cpu.instret` by exact `slice_start_budget - x20` including negative `x20` overshoot (`exec_budget = 1`, snippet subtracts `4` → `x20 == -3` → `instret += 4`, `cpu.exec_budget == 0`)!
  - In `tests/diff/test_ir_vs_jit.cpp`:
    - **Review Focus #4:** Chained 4-insn TB with `exec_budget = 1` (overshoot to `-3`), mid-TB `csrr minstret`, mid-TB `csrw minstret`, and mid-TB faulting `GuestLoad` — assert bit-exact `cpu.instret` match against `IrInterpreter`!
    - **Review Focus #5:** Run a `GuestLoad` TB with `cpu.tlb_ptr == nullptr` and assert it takes the slow path cleanly without crashing.
    - Verify `Arm64BackendConfig{.enable_inline_stats = false}` emits smaller code with no `tlb_hits` increment, while `enable_inline_stats = true` increments `cpu.tlb_hits` and `cpu.indirect_cache_hits`.

- [ ] **Step 2: Run tests to verify failure**
  - Run: `cmake --build --preset default --target prism_unit_tests prism_diff_tests` (expected compile/test failure).

- [ ] **Step 3: Implement pinned `x21`, signed-`x20` lazy `instret`, deferred `JumpCache` PC stores, and `--inline-stats`**
  - In `Arm64Trampoline::Enter`: substitute static `alignas(32) const std::array<SoftTlbEntry, SoftTlb::kSize>` all-invalid table when `cpu.tlb_ptr == nullptr`, load `x21` once in trampoline prologue, and fold `slice_start_budget - cpu.exec_budget` into `cpu.instret` on return.
  - In `Arm64Backend::EmitHelperBlrAndTrapCheck`: before `blr`, sync `cpu.instret += (slice_start_budget - x20)` and store `x20` to `exec_budget` & `slice_start_budget`; after `blr`, reload `x20 = cpu.exec_budget` and store `x20` to `slice_start_budget`.
  - In `IrOp::EXIT_DIRECT` & `IrOp::EXIT_INDIRECT`: emit `subs x20, x20, #retired` (no `instret` memory traffic!); defer `str x0 -> pc/next_pc` into `exit_indirect_common`; gate `tlb_hits++` / `indirect_cache_hits++` on `cfg_.enable_inline_stats`.

- [ ] **Step 4: Format, build, and run `ctest` + `riscv-tests`**
  - Run: `cmake --build --preset default && ctest --test-dir build --output-on-failure && RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests/isa .venv/bin/pytest tests/system/test_riscv_tests.py -n auto -q`
  - Expected: Zero warnings, `ctest` 2/2 pass, `riscv-tests` 335/335 pass.

- [ ] **Step 5: Commit**
  - `git commit -m "perf(jit): pin x21 tlb_ptr, lazy instret via x20, defer JumpCache PC stores, and add --inline-stats"`

---

### Task 4: `SifiveTest` Poweroff Device (`0x100000`) & Freestanding Compute Microbenchmark

**Files:**
- Create: `src/devices/sifive_test.hpp`, `src/devices/sifive_test.cpp`, `tests/system/workloads/start.S`, `tests/system/workloads/link.ld`, `tests/system/workloads/compute_bench.c`
- Modify: `CMakeLists.txt`, `src/core/machine.{hpp,cpp}`, `tests/unit/test_devices.cpp`, `tests/system/{conftest.py, test_xv6.py, benchmark_qemu.py, README.md}`

**Interfaces:**
- Consumes: `Device`, `AddressSpace`, `Machine`.
- Produces:
  - `class SifiveTest final : public Device`: base `0x0010_0000`, size `0x1000`; writing `0x5555` (`PASS`) or `0x7777` (`RESET`) or `(code << 16) | 0x3333` (`FAIL`) invokes `on_poweroff(int exit_code)` callback and halts `Machine::Run()` cleanly with `exit_code`.
  - `tests/system/workloads/compute_bench.c`: freestanding RV64IMAC benchmark (sieve + matmul + CRC32 bit-twiddling + pointer-chasing/indirect-dispatch) printing `CHECKSUM=0x...` and `INSTRET=...` to `UART0` (`0x10000000`) and powering off cleanly via `0x100000` (`0x5555`).
  - `tests/system/benchmark_qemu.py`: adds `--workload compute` (compiles `compute_bench.c` into temp dir via `riscv64-elf-gcc -O2 -march=rv64imac_zicsr_zifencei -mabi=lp64`, runs identical ELF on both `prism-rv --stats` and `qemu-system-riscv64 -machine virt -bios none -nographic -kernel ...`, asserts identical `CHECKSUM=`, and prints side-by-side wall time & MIPS) and `--inline-stats` flag; updates `parse_prism_stats` for `page_invalidations`.

- [ ] **Step 1: Write failing unit test in `tests/unit/test_devices.cpp` for `SifiveTest`**
  - Assert writing `0x5555` invokes callback with `exit_code == 0`, writing `(7U << 16) | 0x3333U` invokes callback with `exit_code == 7`, and reading returns `0`.

- [ ] **Step 2: Implement `SifiveTest` and wire it into `Machine` (`0x100000`)**
  - When `on_poweroff` triggers, set `poweroff_requested_ = true`, `poweroff_exit_code_ = code`, and `cpu_.exec_budget = 0` so `Machine::Run()` exits immediately on the dispatcher check.

- [ ] **Step 3: Create `tests/system/workloads/{start.S, link.ld, compute_bench.c}` and update `tests/system/{conftest.py, test_xv6.py, benchmark_qemu.py, README.md}`**
  - Ensure `test_xv6.py` passes `--inline-stats` if checking `tlb_hit_rate` (or validates `page_invalidations` & `code_cache_flushes`).

- [ ] **Step 4: Build & run unit tests + compute benchmark against QEMU**
  - Run: `cmake --build --preset default && ctest --test-dir build --output-on-failure && .venv/bin/python tests/system/benchmark_qemu.py --workload compute`
  - Expected: `prism-rv` and `qemu-system-riscv64` print bit-identical `CHECKSUM=`, exit 0, and `prism-rv` achieves `≥ 60%` of QEMU TCG throughput!

- [ ] **Step 5: Commit**
  - `git commit -m "feat(devices,bench): add SifiveTest poweroff device and compute microbenchmark vs QEMU"`

---

### Task 5: Full Phase 2 Verification (`riscv-tests`, `xv6` `usertests -q` + Full `usertests`, Compute Benchmark & Roadmap Update)

**Files:**
- Modify: `docs/ROADMAP.md` (mark Phase 2 complete with verified Phase 2 benchmark numbers!)

- [ ] **Step 1: Run complete verification matrix on the final build**
  1. `clang-format --dry-run --Werror` on all `src/` and `tests/` C++ files (0 violations) and `grep -rnE '\b(throw|try|catch)\b' src/` (0 matches).
  2. `ctest --test-dir build --output-on-failure` (2/2 pass).
  3. `RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests/isa .venv/bin/pytest tests/system/test_riscv_tests.py -n auto -q` (335/335 pass).
  4. `.venv/bin/python tests/system/benchmark_qemu.py --workload compute` (checksum match + `≥ 60%` QEMU TCG).
  5. `XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/python tests/system/benchmark_qemu.py --workload usertests-q` and `--workload usertests` (`ALL TESTS PASSED`, full `usertests` `≤ 1.6x` QEMU, near-zero full `CodeCache` flushes!).

- [ ] **Step 2: Record measured Phase 2 results in `docs/ROADMAP.md` and commit**
  - `git add docs/ROADMAP.md && git commit -m "docs: mark Phase 2 complete with verified JIT benchmarks"`
