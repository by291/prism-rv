# Phase 3B — GDB Remote Serial Protocol (RSP) Stub Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a QEMU-compatible TCP GDB Remote Serial Protocol (RSP) stub (`--gdb <port|host:port>`, default pause-at-entry, optional `--gdb-nowait`) to `prism-rv` supporting `riscv64-elf-gdb` / `gdb-multiarch` / `lldb` debugging of bare-metal and `xv6-riscv` kernels under both `--exec jit` and `--exec ir-interp`.

**Architecture:** Implement a socket-free RSP wire codec/parser (`src/debug/gdb_rsp.{hpp,cpp}`), an abstract `GdbTarget` interface (`src/debug/gdb_target.hpp`), and a POSIX TCP `GdbStub` server with dynamic `IsaConfig`-driven XML target descriptions (`src/debug/gdb_stub.{hpp,cpp}`). Integrate breakpoints using Approach A (virtual PC breakpoint table + `Translator::TranslateBlock` TB truncation + no caching/chaining of breakpoint-target TBs + `IrInterpreter` 1-instruction single-step/step-over) backed by side-effect-free `Mmu::DebugRead`/`DebugWrite` and privilege-bypassing `CsrBank::DebugRead`/`DebugWrite`.

**Tech Stack:** C++20, POSIX TCP sockets (`<sys/socket.h>`, `<netinet/tcp.h>`, `<poll.h>`), existing `fmt`/`spdlog`/`CLI11`/`GTest` (vcpkg), Python `pytest` + `/opt/homebrew/bin/riscv64-elf-gdb` for end-to-end verification.

**Spec:** [docs/superpowers/specs/2026-12-06-phase3b-gdb-stub-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-06-phase3b-gdb-stub-design.md)

## Global Constraints

- **Code style**: rocksql-aligned Google C++20 style in `.clang-format` (`IndentWidth: 2`, `AccessModifierOffset: -1`, `ColumnLimit: 100`), `PascalCase` functions/methods, `SCREAMING_SNAKE_CASE` enum values, `kCamelCase` constants, `snake_case_` member variables, `// ===...===` file banners, clear logical blank lines, and detailed invariant comments.
- **No C++ exceptions in `src/`**: zero `throw`/`try`/`catch`; use `Status` / `Result<T>` / `bool` / `std::optional`.
- **No `std::vector<bool>`** in new or modified code.
- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic`, zero `clang-format --dry-run --Werror` issues.
- **Zero non-debug overhead**: hot JIT/translator paths pay no extra work when `--gdb` is not enabled.
- **Build note**: `cmake --build --preset default` runs with `BypassSandbox: true`; `clang-format`, `ctest`, `pytest`, and `git` run sandboxed.

## Review Focus

1. **GDB resumes (`c`) directly while stopped at an active breakpoint without removing `Z0`/`Z1`**: `Machine` must single-step past the current breakpoint PC (skipping the pre-execution breakpoint check for that 1 instruction only) and still re-trigger if execution loops back to that PC — pinned in Task 5.
2. **GDB inspects memory across Sv39 page boundaries or read-only / U-mode pages while CPU is in S-mode**: `Mmu::DebugRead`/`DebugWrite` must bypass `R/W/X/U/SUM` checks, leave PTE `A`/`D` bits untouched, never touch `SoftTlb` or `cpu.trap_pending`, commit writes atomically (no partial writes on second-page unmapped fault), and invalidate code pages on DRAM writes — pinned in Task 1.
3. **Indirect jump (`jalr`/`ret`) or direct branch landing on a breakpoint PC under JIT**: `TbCache`/`JumpCache` must never hold or chain to a TB starting at a breakpoint PC, and `Translator` must truncate any TB before a later breakpoint PC — pinned in Tasks 2 and 5.
4. **Guest idling in `WFI` when GDB sends `Ctrl-C` (`0x03`) or attaches late (`--gdb-nowait`)**: `HandleWfiIdle()` must include `gdb_stub_->PollFd()` in `poll()` so `WFI` wakes immediately without hanging or burning CPU — pinned in Task 5.
5. **Broken/disconnected GDB client or malformed/fragmented RSP bytes**: `SO_NOSIGPIPE`/`MSG_NOSIGNAL` prevents `SIGPIPE` crash; client EOF cleans up breakpoints and allows reconnect; bad checksum replies `-` (when ACK enabled) and discards the frame cleanly — pinned in Tasks 3, 4, and 5.

---

### Task 1: Side-Effect-Free `CsrBank::DebugRead`/`DebugWrite` & `Mmu::TranslateDebug`/`DebugRead`/`DebugWrite`

**Files:**
- Modify: `src/core/csr.hpp`, `src/core/csr.cpp`
- Modify: `src/mmu/mmu.hpp`, `src/mmu/mmu.cpp`
- Test: `tests/unit/test_csr_trap.cpp`, `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Produces in `CsrBank`:
  - `CsrResult DebugRead(uint16_t addr, const CpuState& cpu) const;`
  - `bool DebugWrite(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed);`
- Produces in `Mmu`:
  - `std::optional<uint64_t> TranslateDebug(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr) const noexcept;`
  - `bool DebugRead(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len, uint8_t* dst) const;`
  - `bool DebugWrite(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len, const uint8_t* src);`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_csr_trap.cpp` and `tests/unit/test_mmu_tlb.cpp`**
  - In `tests/unit/test_csr_trap.cpp`, add `CsrTest.DebugReadWriteBypassesPrivilegeAndFsGate`:
    - Set `cpu.priv = PrivMode::USER` and `mstatus.FS = Off`.
    - Assert normal `Read(kMstatus, cpu)` and `Read(kFcsr, cpu)` fail (`ok == false`).
    - Assert `DebugRead(kMstatus, cpu)` and `DebugRead(kSatp, cpu)` and `DebugRead(kFcsr, cpu)` succeed and return architectural values.
    - Assert `DebugWrite(kSscratch, cpu, 0x1234ULL, ctx_changed)` succeeds from U-mode (`ctx_changed == false`), `DebugWrite(kSatp, cpu, ..., ctx_changed)` sets `ctx_changed == true`, and `DebugWrite(kMhartid, cpu, 1ULL, ctx_changed)` returns `false` (read-only).
    - Assert `DebugRead(kFcsr, cpu)` fails when `IsaConfig::Parse("rv64imac")` (missing `IsaExt::F`).
  - In `tests/unit/test_mmu_tlb.cpp`, add `MmuTlbTest.DebugReadWriteIsSideEffectFreeAndAtomicAcrossPages`:
    - Set up an Sv39 page table mapping two adjacent virtual pages: page 0 with `V|R|X` (`W=0, A=0, D=0, U=1`) and page 1 with `V|R|W` (`A=0, D=0, U=0`), with `cpu.priv = PrivMode::SUPERVISOR` and `sstatus.SUM = 0`.
    - Mark page 0 physical page as a code page via `bus.MarkCodePage(p0)` and attach a counter to `on_code_page_write`.
    - Assert `mmu.DebugRead(cpu, csrs, vaddr_page0_end_minus_2, 6, buf)` succeeds across the page boundary, returns exact bytes, leaves both PTE `A`/`D` bits `0`, leaves `cpu.trap_pending == false`, and leaves `SoftTlb` entries invalid.
    - Assert `mmu.DebugWrite(cpu, csrs, vaddr_page0_end_minus_2, 6, new_bytes)` writes across both pages despite `W=0` / `U=1` / `SUM=0`, triggers `on_code_page_write` for `p0`, and still leaves PTE `A`/`D` bits `0`.
    - Assert `mmu.DebugWrite(cpu, csrs, vaddr_page1_end_minus_2, 6, sentinel)` (straddling into an unmapped page 2) returns `false` and leaves page 1 bytes completely unmodified (atomic).

- [ ] **Step 2: Build and verify new tests fail to compile**
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Expected: FAIL (`DebugRead` / `DebugWrite` not declared on `CsrBank` and `Mmu`).

- [ ] **Step 3: Implement `CsrBank::DebugRead`/`DebugWrite` and `Mmu::TranslateDebug`/`DebugRead`/`DebugWrite`**
  - In `src/core/csr.{hpp,cpp}`: implement `DebugRead` and `DebugWrite` checking only `FindDescriptor(addr)` + `required_ext` (plus `!desc->read_only && desc->write` for writes) and reusing the exact `context_changed` CSR list (`kSatp`, `kMstatus`, `kSstatus`, `kMenvcfg`, `kStimecmp`).
  - In `src/mmu/mmu.{hpp,cpp}`:
    - Implement `TranslateDebug`: if `cpu.priv == PrivMode::MACHINE` or `satp.MODE == Bare`, return `vaddr`; if `satp.MODE == Sv39`, validate canonical VA and walk the 3-level Sv39 table checking `V`, non-reserved leaf (`(R|X)!=0 && !(R==0&&W!=0) && reserved==0`), and superpage alignment without permission checks or A/D updates.
    - Implement `DebugRead`: split `[vaddr, vaddr + len)` at 4 KiB page boundaries; translate each page via `TranslateDebug`; use `bus_.DramHostPtr` + `std::memcpy` for DRAM or `bus_.ReadPhys` in `MaxBusChunk` chunks for MMIO.
    - Implement `DebugWrite`: pre-validate every page slice's `TranslateDebug` and physical mapping (`bus_.DramHostPtr` or `bus_.IsPhysMapped`) before writing any byte; commit bytes; invoke `on_code_page_write_(page_base)` for every touched DRAM code page.

- [ ] **Step 4: Format, build, and run tests**
  - Run: `/opt/homebrew/bin/clang-format -i src/core/csr.{hpp,cpp} src/mmu/mmu.{hpp,cpp} tests/unit/test_csr_trap.cpp tests/unit/test_mmu_tlb.cpp`
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Run: `ctest --preset default --output-on-failure`
  - Expected: 0 warnings, 2/2 CTest PASS.

- [ ] **Step 5: Commit**
  - `git add src/core/csr.hpp src/core/csr.cpp src/mmu/mmu.hpp src/mmu/mmu.cpp tests/unit/test_csr_trap.cpp tests/unit/test_mmu_tlb.cpp`
  - `git commit -m "feat(core,mmu): add side-effect-free debug CSR and Sv39 memory access"`

---

### Task 2: `Translator` Breakpoint Truncation & Single-Step Override

**Files:**
- Modify: `src/frontend/translator.hpp`, `src/frontend/translator.cpp`
- Test: `tests/unit/test_translator_tb.cpp`

**Interfaces:**
- Produces in `Translator`:
  - `IrBlock TranslateBlock(CpuState& cpu, const CsrBank& csrs, Mmu& mmu, Addr start_pc, const std::unordered_set<Addr>* breakpoints = nullptr, uint32_t max_insns_override = 0);`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_translator_tb.cpp`**
  - Add `TranslatorTbTest.TruncatesBeforeBreakpointAndRespectsMaxInsnsOverride`:
    - Place 4 sequential `addi` instructions at `0x8000'0000` (`+0`, `+4`, `+8`, `+12`) followed by `ebreak` at `+16`.
    - With `breakpoints = {0x8000'0008ULL}`: assert `TranslateBlock(..., 0x8000'0000ULL, &breakpoints)` produces `guest_insn_count == 2` and ends with `EXIT_DIRECT` to `0x8000'0008ULL`.
    - With `breakpoints = {0x8000'0000ULL}` (`start_pc` itself is a breakpoint): assert `TranslateBlock(..., 0x8000'0000ULL, &breakpoints, /*max_insns_override=*/1)` still translates instruction #0 (`guest_insn_count == 1`, exits to `0x8000'0004ULL`).
    - With `breakpoints = nullptr` and `max_insns_override = 1`: assert `guest_insn_count == 1` and `EXIT_DIRECT` to `0x8000'0004ULL`.

- [ ] **Step 2: Build and verify new test fails to compile**
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Expected: FAIL (`TranslateBlock` does not accept 6 arguments).

- [ ] **Step 3: Implement optional `breakpoints` and `max_insns_override` in `Translator::TranslateBlock`**
  - Clamp `limit = (max_insns_override > 0U) ? std::min<uint32_t>(max_insns_override, std::numeric_limits<uint16_t>::max()) : max_tb_insns_`.
  - At the top of the `while (insns < limit)` loop, before fetching instruction `insns`: if `insns > 0U && breakpoints != nullptr && breakpoints->contains(pc)`, emit `builder.EmitExitDirect(0, pc, insns)` and `break;`.

- [ ] **Step 4: Format, build, and run tests**
  - Run: `/opt/homebrew/bin/clang-format -i src/frontend/translator.{hpp,cpp} tests/unit/test_translator_tb.cpp`
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Run: `ctest --preset default --output-on-failure`
  - Expected: 0 warnings, 2/2 CTest PASS.

- [ ] **Step 5: Commit**
  - `git add src/frontend/translator.hpp src/frontend/translator.cpp tests/unit/test_translator_tb.cpp`
  - `git commit -m "feat(frontend): support breakpoint TB truncation and single-step limit in Translator"`

---

### Task 3: Pure RSP Wire Codec & Incremental Parser (`src/debug/gdb_rsp.{hpp,cpp}`)

**Files:**
- Create: `src/debug/gdb_rsp.hpp`, `src/debug/gdb_rsp.cpp`
- Modify: `CMakeLists.txt` (add `src/debug/gdb_rsp.cpp` to `prism_debug`, add `tests/unit/test_gdb_stub.cpp` to `prism_unit_tests`)
- Create/Test: `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Produces in `namespace prism::gdb`:
  - `uint8_t ComputeChecksum(std::string_view payload) noexcept;`
  - `std::string EncodePacket(std::string_view payload);`
  - `std::string EscapeBinary(std::string_view raw);`
  - `std::string UnescapeBinary(std::string_view escaped);`
  - `std::string BytesToHex(std::span<const uint8_t> bytes);`
  - `bool HexToBytes(std::string_view hex, std::vector<uint8_t>& out);`
  - `bool ParseHexU64(std::string_view hex, uint64_t& out) noexcept;`
  - `std::string EncodeRegLe64(uint64_t val);` / `std::string EncodeRegLe32(uint32_t val);`
  - `bool DecodeRegLe64(std::string_view hex, uint64_t& out) noexcept;` / `bool DecodeRegLe32(std::string_view hex, uint32_t& out) noexcept;`
  - `enum class RspEventKind : uint8_t { PACKET, BAD_CHECKSUM, INTERRUPT, ACK, NACK };`
  - `struct RspEvent { RspEventKind kind; std::string payload; };`
  - `class RspParser { void Feed(std::span<const uint8_t> bytes); std::optional<RspEvent> PopEvent(); void Reset(); };`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_gdb_stub.cpp` and wire CMake**
  - Add `GdbRspTest.EncodeDecodeHexAndEndianness`: verifies `EncodePacket("OK") == "$OK#9a"`, `EscapeBinary`/`UnescapeBinary` round-trip over `#`, `$`, `}`, `*`, `BytesToHex`/`HexToBytes` (including odd-length & invalid hex rejection), `EncodeRegLe64(0x0102030405060708ULL) == "0807060504030201"`, `DecodeRegLe64` round-trip, `ParseHexU64` overflow rejection.
  - Add `GdbRspTest.IncrementalParserHandlesFragmentedPacketsInterruptsAndBadChecksums`: feeds fragmented bytes (`"+$g"`, `"#67"`, `"\x03"`, `"garbage$?#3f"`, `"$OK#00"`), verifies emitted event sequence `[ACK, PACKET("g"), INTERRUPT, PACKET("?"), BAD_CHECKSUM]`.

- [ ] **Step 2: Build and verify tests fail**
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Expected: FAIL (`gdb_rsp.hpp` not found).

- [ ] **Step 3: Implement `src/debug/gdb_rsp.hpp` and `src/debug/gdb_rsp.cpp`**
  - Implement clean, branch-minimal, exception-free codec functions and state-machine `RspParser` (`IDLE`, `IN_BODY`, `CSUM_HI`, `CSUM_LO`) with `std::deque<RspEvent>` event queue and bounded malformed-packet protection (e.g., reset if a stray `$` arrives mid-frame).

- [ ] **Step 4: Format, build, and run tests**
  - Run: `/opt/homebrew/bin/clang-format -i src/debug/gdb_rsp.{hpp,cpp} tests/unit/test_gdb_stub.cpp`
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Run: `ctest --preset default --output-on-failure`
  - Expected: 0 warnings, 2/2 CTest PASS.

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/debug/gdb_rsp.hpp src/debug/gdb_rsp.cpp tests/unit/test_gdb_stub.cpp`
  - `git commit -m "feat(debug): add pure GDB RSP wire codec and incremental packet parser"`

---

### Task 4: `GdbTarget` Interface, Dynamic RISC-V XML Descriptions, & `GdbStub` TCP Server

**Files:**
- Create: `src/debug/gdb_target.hpp`
- Create: `src/debug/gdb_stub.hpp`, `src/debug/gdb_stub.cpp`
- Modify: `CMakeLists.txt` (add `src/debug/gdb_stub.cpp` to `prism_debug`)
- Test: `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Produces in `src/debug/gdb_target.hpp`:
  - `enum class GdbStopReason : uint8_t { NONE, TRAP, SW_BREAK, HW_BREAK, INTERRUPT, EXITED };`
  - `enum class GdbAction : uint8_t { NONE, CONTINUE, STEP, DETACH, KILL };`
  - `struct GdbCsrEntry { uint16_t addr; const char* name; };`
  - `class GdbTarget` with: `Isa()`, `ReadReg(uint32_t, std::vector<uint8_t>&)`, `WriteReg(uint32_t, std::span<const uint8_t>)`, `ReadMemory(Addr, size_t, std::vector<uint8_t>&)`, `WriteMemory(Addr, std::span<const uint8_t>)`, `AddBreakpoint(Addr, bool is_hw)`, `RemoveBreakpoint(Addr, bool is_hw)`, `ClearAllBreakpoints()`, `CsrList()`.
  - Register-number constants: `kGdbRegPc = 32`, `kGdbRegFprBase = 33`, `kGdbRegPriv = 65`, `kGdbRegCsrBase = 65` (CSR `addr` at `65 + addr`, excluding `0x000`).
- Produces in `src/debug/gdb_stub.hpp`:
  - `static Result<std::unique_ptr<GdbStub>> Create(const std::string& listen_spec, GdbTarget& target, std::shared_ptr<spdlog::logger> logger = nullptr);`
  - `uint16_t BoundPort() const noexcept;`
  - `bool HasClient() const noexcept;`
  - `int PollFd() const noexcept;` (returns `client_fd_` when connected else `listen_fd_`)
  - `bool PollRunning();` (non-blocking: accepts late attach or detects `0x03` Ctrl-C)
  - `GdbAction ServeUntilResume(GdbStopReason stop_reason, int exit_code, const std::function<bool()>& should_abort);`
  - `void NotifyExit(int exit_code);` (sends `W<xx>` if a client is connected)
  - `std::string HandlePacketForTest(std::string_view payload, GdbStopReason current_stop, GdbAction& out_action);` (enables direct deterministic unit testing of every RSP command without sockets).

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_gdb_stub.cpp`**
  - Add a `MockGdbTarget` in `tests/unit/test_gdb_stub.cpp`.
  - Add `GdbStubTest.ProtocolDispatchCoversXmlRegsMemoryBreakpointsAndControl`:
    - Tests `qSupported`, `QStartNoAckMode`, `qXfer:features:read:target.xml:0,40` (verifies `m` prefix pagination) and reading to completion (`l` prefix), `riscv-64bit-cpu.xml`, `riscv-64bit-fpu.xml`, `riscv-64bit-virtual.xml`, `riscv-64bit-csr.xml`, unknown annex -> `E00`.
    - Tests `?`, `qAttached` (`1`), `qC` (`QC01`), `qfThreadInfo` (`m01`), `qsThreadInfo` (`l`), `Hg0`/`Hc-1` (`OK`), `g`/`G` (528 hex chars for 33 × 8 bytes LE), `p20`/`P20=...` (`pc`), `p21` (`ft0`), `p41` (`priv`), CSR read/write via `p`/`P`.
    - Tests `m`/`M` (and `X` binary write) success and fault (`E14`), `Z0`/`z0`/`Z1`/`z1` (`OK`), `Z2` (`""` unsupported), `vCont?` (`vCont;c;C;s;S`), `vCont;c` (`CONTINUE`), `vCont;s` (`STEP`), `c<addr>` (sets `pc` then `CONTINUE`), `D` (`DETACH` + clears breakpoints), `k` (`KILL`), unknown command (`""`).
  - Add `GdbStubTest.TcpLoopbackHandlesNoAckCtrlCAndReconnect`:
    - Binds `GdbStub::Create("127.0.0.1:0", mock)` on an ephemeral port, connects a client socket, runs `QStartNoAckMode` + `g` + `c`, sends `0x03` and verifies `PollRunning() == true`, closes socket and verifies a second client can reconnect cleanly without `SIGPIPE`.

- [ ] **Step 2: Build and verify tests fail**
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Expected: FAIL (`gdb_stub.hpp` not found).

- [ ] **Step 3: Implement `src/debug/gdb_target.hpp`, `src/debug/gdb_stub.hpp`, and `src/debug/gdb_stub.cpp`**
  - Generate XML target descriptions dynamically from `target_.Isa()` and `target_.CsrList()` (`<architecture>riscv:rv64</architecture>`, `org.gnu.gdb.riscv.cpu`, `org.gnu.gdb.riscv.fpu` when `IsaExt::F`, `org.gnu.gdb.riscv.virtual`, `org.gnu.gdb.riscv.csr`).
  - Implement POSIX TCP server with `SO_REUSEADDR`, `TCP_NODELAY`, `O_NONBLOCK`, `SO_NOSIGPIPE` (macOS) / `MSG_NOSIGNAL` (Linux), careful `EINTR`/`EAGAIN` send/recv loops, and clean socket RAII destructor.

- [ ] **Step 4: Format, build, and run tests**
  - Run: `/opt/homebrew/bin/clang-format -i src/debug/gdb_target.hpp src/debug/gdb_stub.{hpp,cpp} tests/unit/test_gdb_stub.cpp`
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Run: `ctest --preset default --output-on-failure`
  - Expected: 0 warnings, 2/2 CTest PASS.

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/debug/gdb_target.hpp src/debug/gdb_stub.hpp src/debug/gdb_stub.cpp tests/unit/test_gdb_stub.cpp`
  - `git commit -m "feat(debug): add GdbTarget interface, RV64GC XML descriptions, and TCP GdbStub"`

---

### Task 5: `Machine` GDB Integration, Breakpoint/Step-Over/WFI State Machine, & CLI Flags

**Files:**
- Modify: `src/core/machine.hpp`, `src/core/machine.cpp`
- Modify: `src/main.cpp`
- Test: `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Produces in `MachineConfig`:
  - `std::string gdb_listen;`
  - `bool gdb_wait = true;`
- Produces in `Machine`:
  - `uint16_t GdbBoundPort() const noexcept;` (returns `gdb_stub_->BoundPort()` or `0`, for tests)
- CLI flags in `src/main.cpp`:
  - `--gdb <spec>` -> `cfg.gdb_listen`
  - `--gdb-nowait` -> sets `cfg.gdb_wait = false`

- [ ] **Step 1: Write failing in-process `Machine` + `GdbStub` loopback tests in `tests/unit/test_gdb_stub.cpp`**
  - Add helper to build small RV64GC ELFs (looping counter + `jalr` indirect call + `SifiveTest` exit; plus a `wfi` loop ELF) and run `Machine::Create` with `gdb_listen = "127.0.0.1:0"` on a background thread.
  - Add parameterized test `GdbMachineTest` running in **both** `ExecMode::JIT` and `ExecMode::IR_INTERP`:
    1. `EntryPauseInspectStepBreakpointStepOverAndDetach`: verifies pause at entry `pc`, `g`/`p`/`P` (GPR, FPR, CSR), `s` advances `pc` by 1 instruction, `Z0` at an indirect-call target and inside a multi-instruction loop TB hits with `T05swbreak:;`, sending `c` **without removing `Z0`** steps over the breakpoint and hits it again on the next loop iteration, `D` clears breakpoints and resumes to clean `SifiveTest` exit code `0`.
    2. `CtrlCInterruptsSpinLoopAndWfiAndKillExits`: verifies `0x03` breaks out of a tight infinite loop (`S02`), breaks out of a `WFI` wait (`S02`), and `k` terminates `Machine::Run()` cleanly.

- [ ] **Step 2: Build and verify tests fail**
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Expected: FAIL (`gdb_listen`, `gdb_wait`, `GdbBoundPort` not declared).

- [ ] **Step 3: Implement `MachineGdbTarget`, `Machine` debug loop, and CLI options**
  - In `src/core/machine.{hpp,cpp}`:
    - Implement internal `GdbAdapter` (`GdbTarget`):
      - `ReadReg`/`WriteReg`: `0..31` -> `cpu_.gpr` (`x0` ignored on write), `32` -> `cpu_.pc`, `33..64` -> `cpu_.fpr` (calls `csrs_.MarkFsDirty()` + `FlushVaddrJit()` on write, NaN-boxes `.S` if `!isa_.Has(IsaExt::D)`), `65` -> `cpu_.priv`, `66..4160` -> `csrs_.DebugRead`/`DebugWrite` (flushes `tlb_` + `FlushVaddrJit()` when `context_changed`).
      - `ReadMemory`/`WriteMemory` -> `mmu_.DebugRead`/`DebugWrite`.
      - `AddBreakpoint`/`RemoveBreakpoint`/`ClearAllBreakpoints` -> updates `sw_breakpoints_`/`hw_breakpoints_`/`all_breakpoints_` and calls `FlushAllJit()` when membership changes.
    - Implement `StepOneInstruction(int& exit_code)`: invokes `RunIrInterpStep(/*max_insns_override=*/1)` + `SyncAfterSlice(1, exit_code)` without touching `TbCache`/`JumpCache`.
    - In `ResolveTb(pc)`: pass `all_breakpoints_.empty() ? nullptr : &all_breakpoints_` to `translator_.TranslateBlock(...)`.
    - In `RunJitSlice(slice_budget)`:
      - At top of each hop: if `!all_breakpoints_.empty() && all_breakpoints_.contains(cpu_.pc)`, set `gdb_stop_reason_` (`SW_BREAK` vs `HW_BREAK`) and `break;`.
      - Before resolving `cpu_.next_pc` on `DIRECT_UNCHAINED`: if `!all_breakpoints_.empty() && all_breakpoints_.contains(cpu_.next_pc)`, `break;` (so breakpoint PCs are never compiled into `TbCache` or chained).
    - In `HandleWfiIdle(tty_active)`: include `gdb_stub_->PollFd()` in `poll()` alongside `stdin` (and do not warn/halt WFI with "no enabled timers or stdin" while `gdb_stub_ != nullptr`); wake immediately on GDB input (`PollRunning()`).
    - In `Machine::Run()`: drive the `gdb_stopped` state machine (`TRAP` on entry when `cfg_.gdb_wait`, `STEP`, `CONTINUE` with step-over when `all_breakpoints_.contains(cpu_.pc)`, `DETACH`, `KILL`, `PollRunning()` for `Ctrl-C`/late attach, and `gdb_stub_->NotifyExit(exit_code)` on guest exit).
  - In `src/main.cpp`: add `--gdb` and `--gdb-nowait` flags wired to `cfg.gdb_listen` and `cfg.gdb_wait`.

- [ ] **Step 4: Format, build, and run tests**
  - Run: `/opt/homebrew/bin/clang-format -i src/core/machine.{hpp,cpp} src/main.cpp tests/unit/test_gdb_stub.cpp`
  - Run: `cmake --build --preset default` (`BypassSandbox: true`)
  - Run: `ctest --preset default --output-on-failure`
  - Expected: 0 warnings, 2/2 CTest PASS (including all new JIT & IR_INTERP GDB tests).

- [ ] **Step 5: Commit**
  - `git add src/core/machine.hpp src/core/machine.cpp src/main.cpp tests/unit/test_gdb_stub.cpp`
  - `git commit -m "feat(machine,cli): integrate GDB stub, breakpoint/step-over loop, and --gdb flags"`

---

### Task 6: Real `riscv64-elf-gdb` End-to-End `xv6-riscv` System Test, Full Verification, & Roadmap Update

**Files:**
- Create: `tests/system/test_gdb_stub.py`
- Modify: `docs/roadmap.md`

- [ ] **Step 1: Write `tests/system/test_gdb_stub.py` driving real `/opt/homebrew/bin/riscv64-elf-gdb`**
  - Locate `riscv64-elf-gdb` (via `shutil.which` or `/opt/homebrew/bin/riscv64-elf-gdb`, skipping only if absent).
  - Allocate a free localhost TCP port, launch `prism-rv --kernel <xv6/kernel/kernel> --drive <xv6_disk_copy> --gdb 127.0.0.1:<port> --exec jit` via `PtyConsole`.
  - Run `riscv64-elf-gdb -nx -batch` against `<xv6/kernel/kernel>`:
    1. `target remote 127.0.0.1:<port>` -> assert stopped at `0x80000000`.
    2. `b main`, `c` -> assert hit breakpoint in `main`, assert `bt` includes `main`, assert `x/4i $pc` succeeds, assert `info registers pc sp satp sstatus` and `p/x $fcsr` / `p $ft0` succeed with zero XML/protocol errors.
    3. `stepi` -> assert `$pc` advances.
    4. `b scheduler`, `c` -> assert hit breakpoint in `scheduler` (after Sv39 paging is active!), verify `bt` shows `scheduler` <- `main`, verify `$satp != 0` (Sv39 enabled!).
    5. `delete`, `b syscall`, `c` (while `xv6` boots `init`/`sh` which invokes `exec`/`open`/`write` syscalls!) -> assert hit breakpoint in `syscall`, verify `bt` shows `syscall` <- `usertrap`.
    6. `delete`, `detach` -> assert `PtyConsole` sees `xv6` reach `$ ` shell prompt and shuts down cleanly via `Ctrl-A x` (`exit_code == 0`).

- [ ] **Step 2: Run `test_gdb_stub.py` (and tune XML `fflags`/`frm`/`fcsr` placement if `riscv64-elf-gdb` reports any warning)**
  - Run: `.venv/bin/pytest tests/system/test_gdb_stub.py -v -s`
  - Expected: PASS with zero GDB XML warnings, clean `bt` in `main`/`scheduler`/`syscall`, and clean `xv6` boot to `$ `.

- [ ] **Step 3: Update `docs/roadmap.md` and run full verification gate**
  - Update Phase 3B in `docs/roadmap.md` from `Recommended Next` to `Completed ✅` with verified results (and mark Phase 4 as `Recommended Next`).
  - Run: `find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -exec /opt/homebrew/bin/clang-format --dry-run --Werror {} +`
  - Run: `! rg -n '\b(throw|try|catch)\b|std::vector<bool>' src/debug/gdb_*.{hpp,cpp} src/core/csr.{hpp,cpp} src/mmu/mmu.{hpp,cpp} src/frontend/translator.{hpp,cpp} src/core/machine.{hpp,cpp}`
  - Run: `ctest --preset default --output-on-failure` (2/2 PASS)
  - Run: `RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests/isa .venv/bin/pytest tests/system/test_riscv_tests.py -n auto -q` (427/427 PASS)
  - Run: `.venv/bin/pytest tests/system/test_gdb_stub.py -v` (PASS)

- [ ] **Step 4: Commit**
  - `git add tests/system/test_gdb_stub.py docs/roadmap.md`
  - `git commit -m "test(gdb): add real riscv64-elf-gdb xv6-riscv end-to-end test and update roadmap"`
