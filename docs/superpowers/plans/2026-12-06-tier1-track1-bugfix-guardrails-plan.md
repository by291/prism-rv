# Tier 1 — Track 1: Bug Fixes & Engineering Guardrails Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix all verified correctness, Release-UB, and SMP concurrency bugs from the repository audit and add sanitizer + granular CTest guardrails ahead of Tier 1 structural refactors.

**Architecture:** Apply small, surgical fixes across `devices`, `mmu`, `core`, `ir`/`frontend`/`jit`, `loader`, `debug`, and CMake configuration—adding `Device::Peek`/`AddressSpace::PeekPhys`, `IsaConfig::ImplementedMask()`, CSR `minstret`/PMP `L` fixes, Release-safe `IrBuilder` overflow truncation, atomic VirtIO ring indices, GDB RSP edge-case fixes, and sanitizer presets without changing hot-path execution behavior.

**Tech Stack:** C++20, CMake + Ninja + vcpkg, GoogleTest (`gtest_discover_tests`), Clang ASan/UBSan/TSan.

**Spec:** `docs/superpowers/specs/2026-12-06-tier1-track1-bugfix-guardrails-design.md`

## Global Constraints

- Zero C++ exceptions in `src/` libraries (exception-free `Status`/`Result<T>` everywhere).
- Zero compiler warnings under `-Wall -Wextra -Wpedantic` (`CMAKE_CXX_STANDARD 20`).
- `clang-format` clean across all modified `.hpp`/`.cpp` files.
- Keep `IsaConfig::Parse("rv64gcv_zbb")` and `FdtBuilder` `zbb` unit tests passing; enforce implemented-extension rejection in `Machine::Create`.
- Full regression verification: `prism_unit_tests`, `prism_diff_tests`, `riscv-tests`, `test_gdb_stub.py`, `test_xv6_smp.py`, and `test_linux_boot.py`.

## Review Focus

- `Uart16550::Peek(kRegIirFcr)` must preserve `thre_ip_` even when THRE is the highest active interrupt (not just `kRegRbrThrDll` RX FIFO).
- `Pmpaddr` locking under TOR mode: locking region `r + 1` with `A == TOR` (`(cfg & 0x98) == 0x88`) must also block writes to `pmpaddr[r]` (even when region `r` itself is unlocked), while `r == 15` must not read out-of-bounds `r + 1`.
- `GdbStub::HandleXferFeatures` when `length == 0` or when `doc` contains escapable characters (`#`, `$`, `}`, `*`) near the chunk boundary must never split an escape sequence or exceed `min(length, 4091)` wire payload bytes.
- `RspParser::Feed` after receiving an oversized packet (`> kMaxPacketBytes`) must swallow trailing body bytes until `#xx` or a fresh `$` rather than parsing trailing body bytes as stray `+`/`-`/`0x03` commands.
- `VirtioBlk::ProcessQueue` must still handle unaligned `queue_driver_` / `queue_device_` addresses safely without crashing `std::atomic_ref` (which requires `alignof(uint16_t)` = 2-byte alignment).

---

### Task 1: Side-Effect-Free `Device::Peek`, `AddressSpace::PeekPhys`, and `Mmu::DebugRead`

**Files:**
- Modify: `src/devices/device.hpp:20-31`
- Modify: `src/devices/uart16550.hpp:52-60`, `src/devices/uart16550.cpp:37-115`
- Modify: `src/devices/plic.hpp:58-72`, `src/devices/plic.cpp:142-185`
- Modify: `src/mmu/address_space.hpp:65-80`, `src/mmu/address_space.cpp:119-141`
- Modify: `src/mmu/mmu.cpp:575-590`
- Test: `tests/unit/test_devices.cpp`, `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Produces: `virtual uint64_t Device::Peek(uint64_t offset, uint8_t size)` (default delegates to `Read(offset, size)`), `bool AddressSpace::PeekPhys(uint64_t paddr, uint8_t size, uint64_t& out)`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_devices.cpp` and `tests/unit/test_mmu_tlb.cpp`**

Add tests:
1. `Uart16550Test.PeekDoesNotPopRxFifoOrClearThre`: push `'A'` into RX FIFO, verify `uart.Peek(kRegRbrThrDll, 1) == 'A'` twice without popping and subsequent `uart.Read(kRegRbrThrDll, 1) == 'A'`; enable TX IRQ, trigger THRE, verify `uart.Peek(kRegIirFcr, 1) & 0x0F == 0x02` twice and `plic.HasPendingIrq(1)` stays true, while `uart.Read(kRegIirFcr, 1)` clears `thre_ip_`.
2. `PlicTest.PeekClaimDoesNotMutatePendingOrClaimed`: assert IRQ 10, enable for ctx 1 with prio 1/thresh 0, verify `plic.Peek(kContextBase + kContextStride + 4, 4) == 10` twice, `plic.HasPendingIrq(1)` stays true, and subsequent `plic.Read(...)` still claims `10`.
3. `MmuDebugTest.DebugReadMmioUsesSideEffectFreePeek`: register `Uart16550` and `Plic` on `AddressSpace`, call `mmu.DebugRead` at UART RBR and PLIC claim addresses, assert RX byte is still present and PLIC IRQ remains unclaimed.

- [ ] **Step 2: Run unit tests to verify failure**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="*Peek*:*DebugReadMmio*"`
Expected: Compilation error (`Peek` does not exist yet).

- [ ] **Step 3: Implement `Device::Peek`, `Uart16550::Peek`, `Plic::Peek`, `AddressSpace::PeekPhys`, and wire `Mmu::DebugRead`**

- `src/devices/device.hpp`: Add `virtual uint64_t Peek(uint64_t offset, uint8_t size) { return Read(offset, size); }`.
- `src/devices/uart16550.{hpp,cpp}`: Extract `ReadImpl(uint64_t offset, uint8_t size, bool side_effects)`; `Read` passes `true`, `Peek` overrides and passes `false` (does not pop `rx_fifo_`, does not clear `thre_ip_`, does not call `UpdateIrqLocked()`).
- `src/devices/plic.{hpp,cpp}`: Extract `ReadImpl(uint64_t offset, uint8_t size, bool side_effects)`; `Peek` calls `HighestPendingIrqLocked(ctx)` instead of `ClaimIrqLocked(ctx)`.
- `src/mmu/address_space.{hpp,cpp}`: Add `PeekPhys(uint64_t paddr, uint8_t size, uint64_t& out)` calling `region->dev->Peek(offset, size)`.
- `src/mmu/mmu.cpp:582`: Change `bus_.ReadPhys(*paddr + sub, width, val)` inside `Mmu::DebugRead` to `bus_.PeekPhys(*paddr + sub, width, val)`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="*Peek*:*DebugReadMmio*:Uart16550*:Plic*"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/devices/device.hpp src/devices/uart16550.hpp src/devices/uart16550.cpp src/devices/plic.hpp src/devices/plic.cpp src/mmu/address_space.hpp src/mmu/address_space.cpp src/mmu/mmu.cpp tests/unit/test_devices.cpp tests/unit/test_mmu_tlb.cpp
git commit -m "fix(devices,mmu): add side-effect-free Device::Peek for Mmu::DebugRead"
```

---

### Task 2: Guard Unimplemented ISA Extensions (`V`, `Zbb`) in `Machine::Create`

**Files:**
- Modify: `src/core/isa_config.hpp:55-71`, `src/core/isa_config.cpp:160-213`
- Modify: `src/core/machine.cpp:510-525`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_machine_elf.cpp`

**Interfaces:**
- Produces: `static constexpr uint64_t IsaConfig::ImplementedMask() noexcept`, `uint64_t IsaConfig::UnimplementedMask() const noexcept`, `std::string IsaConfig::FormatMask(uint64_t mask)` (or `FormatUnimplemented() const`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_core.cpp` and `tests/unit/test_machine_elf.cpp`**

Add tests:
1. `IsaConfigTest.ImplementedVsReservedExtensions`: verify `IsaConfig::Parse("rv64gc_zicntr_sstc").Value().UnimplementedMask() == 0ULL`, while `IsaConfig::Parse("rv64gcv_zbb").Value().UnimplementedMask() != 0ULL` and `FormatUnimplemented()` mentions both `v` and `zbb`.
2. `MachineCreateTest.RejectsUnimplementedIsaExtensions`: call `Machine::Create` with a valid kernel path and `cfg.isa_str = "rv64gcv"` and `"rv64gc_zbb"`, verify `!res.IsOk()` with `ErrorCode::INVALID_ARGUMENT`.

- [ ] **Step 2: Run unit tests to verify failure**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="IsaConfigTest.*:MachineCreateTest.RejectsUnimplemented*"`
Expected: Compilation failure (`UnimplementedMask` not defined).

- [ ] **Step 3: Implement `ImplementedMask()`, `UnimplementedMask()`, `FormatUnimplemented()`, and check in `Machine::Create`**

- `src/core/isa_config.{hpp,cpp}`: Define `ImplementedMask()` containing `I | M | A | C | ZICSR | ZIFENCEI | ZICNTR | SSTC | F | D` (excluding `ZBB` and `V`), `UnimplementedMask() = ext_mask_ & ~ImplementedMask()`, and `FormatUnimplemented()` returning a comma-separated list of enabled unimplemented extension names.
- `src/core/machine.cpp`: Immediately after `IsaConfig::Parse(cfg.isa_str)` succeeds, reject if `isa_res.Value().UnimplementedMask() != 0ULL` with `Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Machine: unimplemented RV64 ISA extension(s) requested: {}", isa_res.Value().FormatUnimplemented())`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="IsaConfigTest.*:MachineCreateTest.*:FdtBootTest.*"`
Expected: PASS (including existing `rv64gcv_zbb` parse and FDT tests).

- [ ] **Step 5: Commit**

```bash
git add src/core/isa_config.hpp src/core/isa_config.cpp src/core/machine.cpp tests/unit/test_core.cpp tests/unit/test_machine_elf.cpp
git commit -m "fix(core): reject unimplemented ISA extensions (V, Zbb) in Machine::Create"
```

---

### Task 3: Fix `minstret` -> `mcycle` Continuity and PMP `L` Lock Enforcement

**Files:**
- Modify: `src/core/csr.cpp:760-809`
- Test: `tests/unit/test_csr_trap.cpp`

**Interfaces:**
- Modifies internal write handlers of `kMinstret`, `kPmpcfg0`, `kPmpcfg2`, and `kPmpaddr0..15` in `CsrBank::InitStandardCsrs()`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_csr_trap.cpp`**

Add tests:
1. `CsrTest.WriteMinstretPreservesMcycle`: set `cpu.instret = 1000`, read `mcycle` (`1000`), write `minstret = 50`, verify `minstret == 50` AND `mcycle == 1000` (unchanged); advance `cpu.instret += 25`, verify `minstret == 75` and `mcycle == 1025`.
2. `CsrTest.PmpLockPreventsCfgAndAddrOverwrite`:
   - Write `pmpaddr0 = 0x1234`, `pmpaddr1 = 0x5678`, lock entry 0 via `pmpcfg0 = 0x9F` (`L=1, A=NAPOT, R/W/X=1`).
   - Attempt to overwrite `pmpcfg0` byte 0 with `0x00` and byte 1 with `0x0F` -> byte 0 stays `0x9F`, byte 1 updates to `0x0F`.
   - Attempt to overwrite `pmpaddr0 = 0xAAAA` -> stays `0x1234`.
   - Now lock entry 2 as `TOR` (`0x88` in byte 2 of `pmpcfg0`) while entry 1 is unlocked: attempt to overwrite `pmpaddr1 = 0xBBBB` -> ignored (stays `0x5678`) per Priv Spec §3.7.1! Also verify locking entry 15 (`pmpcfg2` byte 7) safely works without OOB access to entry 16.

- [ ] **Step 2: Run unit tests to verify failure**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="CsrTest.WriteMinstretPreservesMcycle:CsrTest.PmpLockPreventsCfgAndAddrOverwrite"`
Expected: FAIL (`mcycle` jumps to 50; locked `pmpcfg0`/`pmpaddr0`/`pmpaddr1` get overwritten).

- [ ] **Step 3: Implement `minstret` offset preservation and PMP `L` lock helpers in `src/core/csr.cpp`**

- In `kMinstret` write handler: `bank.mcycle_offset_ += cpu.instret - val; cpu.instret = val;` (unsigned wraparound arithmetic preserves `cpu.instret + mcycle_offset_`).
- Add file-local helpers:
  - `WritePmpcfgLocked(uint64_t& cfg_reg, uint64_t val)`: for each byte `b` in `0..7`, if `(old_byte & 0x80U) != 0U`, keep `old_byte`; else write `new_byte & 0x9FU`.
  - `PmpCfgByte(const CsrBank& bank, size_t idx)`: extracts byte `idx % 8` from `pmpcfg0_` (`idx < 8`) or `pmpcfg2_` (`idx >= 8`).
  - `IsPmpAddrLocked(const CsrBank& bank, size_t idx)`: returns `(PmpCfgByte(bank, idx) & 0x80U) != 0U || (idx + 1 < kNumPmpRegions && (PmpCfgByte(bank, idx + 1) & 0x98U) == 0x88U)`.
- Wire `kPmpcfg0`, `kPmpcfg2`, and `kPmpaddr0..15` write handlers through these helpers.

- [ ] **Step 4: Run tests to verify pass**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="CsrTest.*"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/csr.cpp tests/unit/test_csr_trap.cpp
git commit -m "fix(core): preserve mcycle on minstret write and enforce PMP L lock bits"
```

---

### Task 4: Release-Safe `temp_overflow` Guard & `arm64_backend.cpp` `FENCE` Switch Fix

**Files:**
- Modify: `src/ir/ir_builder.hpp:38-42`
- Modify: `src/frontend/translator.cpp:140-150`
- Modify: `src/ir/ir_interpreter.cpp:32-45`
- Modify: `src/jit/arm64/arm64_backend.cpp:199-208`
- Test: `tests/unit/test_ir.cpp`, `tests/unit/test_translator_tb.cpp`

**Interfaces:**
- Produces: `IrTemp IrBuilder::TempCount() const noexcept`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_ir.cpp`**

Add tests:
1. `IrInterpreterTest.OverflowedBlockReturnsCleanlyWithoutOob`: construct an `IrBlock` with `temp_overflow = true` and an instruction whose `dst == kInvalidTemp`, invoke `IrInterpreter::Execute`, assert it returns an `ExecExit` cleanly (`EXIT_NONE` or `TRAP`, no crash/ASan OOB).
2. `IrBuilderTest.TempCountTracksAllocations`: verify `builder.TempCount()` equals allocated temp count and saturates at `kInvalidTemp` with `HasOverflow() == true`.

- [ ] **Step 2: Run unit tests to verify failure**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="IrInterpreterTest.OverflowedBlock*:IrBuilderTest.TempCount*"`
Expected: Compilation failure (`TempCount` missing).

- [ ] **Step 3: Implement guards and `FENCE` case**

- `src/ir/ir_builder.hpp`: Add `IrTemp TempCount() const noexcept { return block_.temp_count; }`.
- `src/frontend/translator.cpp`: Define `constexpr IrTemp kTempFlushThreshold = 60000U;` and check `builder.TempCount() >= kTempFlushThreshold` alongside `insns >= limit` so translation truncates cleanly before `temp_overflow` can occur.
- `src/ir/ir_interpreter.cpp`: At entry of `IrInterpreter::Execute`, if `block.temp_overflow` is true, return early (safe fallback exit with `next_pc = block.start_pc`, `insns_executed = 0`) rather than indexing `temps[kInvalidTemp]`. Also guard `dst < temps.size()` / `src < temps.size()`? Checking `block.temp_overflow` + `temps.resize(block.temp_count)` covers overflowed blocks cleanly without adding hot-loop branches when `!block.temp_overflow`.
- `src/jit/arm64/arm64_backend.cpp:200-206`: Add `case IrOp::FENCE:` to the zero-use case list in `AnalyzeArm64Folding`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cmake --build build --target prism_unit_tests prism_diff_tests && ./build/prism_unit_tests --gtest_filter="Ir*:Translator*" && ./build/prism_diff_tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ir/ir_builder.hpp src/frontend/translator.cpp src/ir/ir_interpreter.cpp src/jit/arm64/arm64_backend.cpp tests/unit/test_ir.cpp
git commit -m "fix(ir,jit): guard Release temp_overflow and add missing FENCE case in ARM64 folding"
```

---

### Task 5: Fix `VirtioBlk` SMP Ring Atomics, `FillRngSeed` Portability, and `GdbStub`/`RspParser` Edge Cases

**Files:**
- Modify: `src/devices/virtio_blk.cpp:315-366`
- Modify: `src/loader/fdt_builder.cpp:107-120`
- Modify: `src/debug/gdb_rsp.hpp:85-106`, `src/debug/gdb_rsp.cpp:200-245`
- Modify: `src/debug/gdb_stub.cpp:713-758`
- Test: `tests/unit/test_devices.cpp`, `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Preserves existing public signatures; strengthens internal concurrency and wire-protocol invariants.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_gdb_stub.cpp`**

Add tests:
1. `GdbRspTest.OversizedPacketEmitsBadChecksumAndSwallowsRemainder`: feed `$` + 4100 `'a'` bytes + `+` + `$g#67`, verify parser emits `BAD_CHECKSUM` (and does NOT emit a spurious `ACK` from the `'+'` inside the oversized body) and then cleanly parses the subsequent `$g#67` packet!
2. `GdbStubTest.XferFeaturesRespectsEscapedLengthBound`: request `qXfer:features:read` with small `length` values (including `0`, `1`, `16`) and verify every reply obeys `reply.size() <= 4092` and `reply.size() <= std::max<size_t>(1U, length + 1U)` and unescaping concatenates to the exact original XML document.
3. `GdbStubTest.WriteAllRegsRollsBackOnMidLoopFailure`: configure a mock `GdbTarget` whose `WriteReg` fails on register 10, issue a `G` packet modifying all 33 registers, verify reply is `"E01"` AND registers `0..9` retain their pre-`G` values!

- [ ] **Step 2: Run unit tests to verify failure**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="GdbRspTest.OversizedPacket*:GdbStubTest.XferFeaturesRespects*:GdbStubTest.WriteAllRegsRollsBack*"`
Expected: FAIL on oversized packet (emits spurious ACK / no BAD_CHECKSUM) and rollback (regs 0..9 mutated).

- [ ] **Step 3: Implement fixes in `virtio_blk.cpp`, `fdt_builder.cpp`, `gdb_rsp.{hpp,cpp}`, and `gdb_stub.cpp`**

- `src/devices/virtio_blk.cpp`:
  - Add file-local helpers `AtomicLoadU16Acquire(const AddressSpace& bus, uint64_t paddr, uint16_t& out)` and `AtomicStoreU16Release(AddressSpace& bus, uint64_t paddr, uint16_t val)` using `std::atomic_ref<uint16_t>` when `reinterpret_cast<uintptr_t>(ptr) % alignof(uint16_t) == 0` (falling back to `memcpy` + fence if unaligned).
  - Use `AtomicLoadU16Acquire` for `avail->idx` and `AtomicStoreU16Release` + `NotifyCodePages` for `used->idx` in `ProcessQueue()`. Document strict lock ordering (`VirtioBlk::mu_` -> `Plic::mu_` / `Hart::smc_mu`).
- `src/loader/fdt_builder.cpp`:
  - In `FillRngSeed`, keep `#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)` `::arc4random_buf`, add `#elif defined(__linux__)` using `::getrandom(..., 0)` (looping on `EINTR`) with `/dev/urandom` fallback, and only fall back to the PRNG mixed with `steady_clock::now().time_since_epoch().count()` if OS entropy is unavailable (100% exception-free).
- `src/debug/gdb_rsp.{hpp,cpp}`:
  - Add `State::DISCARD_OVERSIZED` to `RspParser::State`. When `body_.size() >= kMaxPacketBytes` in `IN_BODY`, emit `RspEvent{RspEventKind::BAD_CHECKSUM, {}}`, clear `body_`, and transition to `DISCARD_OVERSIZED`. In `DISCARD_OVERSIZED`, ignore bytes until `#` (then consume 2 checksum bytes or return to `IDLE`) or `$` (restart fresh packet in `IN_BODY`).
- `src/debug/gdb_stub.cpp`:
  - In `HandleXferFeatures`: compute `max_data = static_cast<size_t>(std::min<uint64_t>(length, 4091ULL))` (`4096 - 4 - 1`). Walk raw bytes from `offset`, computing escaped byte cost (`2` for `#`/`$`/`}`/`*`, `1` otherwise), stopping before `escaped_len + cost > max_data`, then prefix `'l'` if `raw_pos >= doc.size()` else `'m'`.
  - In `HandleWriteAllRegs`: snapshot all 33 original register values via `target_.ReadReg` before mutating; if `target_.WriteReg(i, ...)` fails, restore registers `0..i-1` before returning `"E01"`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="Gdb*:VirtioBlk*:Fdt*"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/devices/virtio_blk.cpp src/loader/fdt_builder.cpp src/debug/gdb_rsp.hpp src/debug/gdb_rsp.cpp src/debug/gdb_stub.cpp tests/unit/test_gdb_stub.cpp
git commit -m "fix(devices,loader,debug): use atomic VirtIO ring indices, portable FDT RNG, and harden GDB RSP"
```

---

### Task 6: Build, Strict-Aliasing, Sanitizer Presets & Granular CTest Discovery

**Files:**
- Modify: `CMakeLists.txt:90-145, 220-264`
- Modify: `CMakePresets.json:1-55`

**Interfaces:**
- Produces CMake presets `asan-ubsan` and `tsan`, `-fno-strict-aliasing` on `prism_runtime`/`prism_devices`, and `gtest_discover_tests` CTest registration.

- [ ] **Step 1: Update `CMakeLists.txt` and `CMakePresets.json`**

- `CMakeLists.txt`:
  - Add `include(GoogleTest)` and replace `add_test(NAME prism_unit_tests ...)` / `add_test(NAME prism_diff_tests ...)` with `gtest_discover_tests(prism_unit_tests)` and `gtest_discover_tests(prism_diff_tests)`.
  - Add `target_compile_options(prism_runtime PRIVATE -fno-strict-aliasing)` and `target_compile_options(prism_devices PRIVATE -fno-strict-aliasing)` (matching `std::atomic_ref` access over `uint8_t`-backed guest DRAM).
- `CMakePresets.json`:
  - Add `asan-ubsan` configure/build/test preset (`build-asan`, `-fsanitize=address,undefined -fno-omit-frame-pointer` on CXX & linker flags).
  - Add `tsan` configure/build/test preset (`build-tsan`, `-fsanitize=thread -fno-omit-frame-pointer` on CXX & linker flags).

- [ ] **Step 2: Verify default build, CTest discovery, and full test + system regression suite**

Run:
1. `cmake --build build && ctest --test-dir build --output-on-failure -j8`
2. Check `clang-format --dry-run --Werror` on all modified files in `src/` and `tests/`.
3. Run system tests: `.venv/bin/pytest tests/system/test_riscv_tests.py tests/system/test_gdb_stub.py tests/system/test_xv6_smp.py tests/system/test_linux_boot.py -v`
4. Configure and run a sanitizer smoke check with `--preset asan-ubsan` (or verify preset configures & runs `prism_unit_tests` cleanly on `Smp*`/`VirtioBlk*`/`Gdb*`/`Csr*`/`Mmu*`).

- [ ] **Step 3: Commit**

```bash
git add CMakeLists.txt CMakePresets.json docs/superpowers/specs/2026-12-06-tier1-track1-bugfix-guardrails-design.md docs/superpowers/plans/2026-12-06-tier1-track1-bugfix-guardrails-plan.md
git commit -m "build(cmake): add ASan/UBSan/TSan presets, -fno-strict-aliasing, and gtest_discover_tests"
```
