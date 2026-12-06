# Phase 3B Design Specification — GDB Remote Serial Protocol (RSP) Stub

**Date:** 2026-12-06  
**Status:** Draft (Pending Builder Check & User Approval)  
**Target Branch:** `main`  
**Depends On:** Phase 3A (`RV64GC`, `mstatus.FS`/`SD`, unified `vcpkg`, 427/427 `riscv-tests`)

---

## 1. Intent & Why Now

Before tackling Phase 4 (Multi-Hart SMP / MTTCG) and Phase 5 (OpenSBI + Linux + BusyBox full-system boot), `prism-rv` needs an interactive kernel debugger. Debugging OS bring-up, Sv39 page-table faults, trap handoffs, and scheduler bugs via printfs or `--trace` alone is slow and fragile.

Phase 3B adds a QEMU-compatible **GDB Remote Serial Protocol (RSP) TCP stub** directly to `prism-rv`, enabling `riscv64-elf-gdb`, `gdb-multiarch`, and macOS `lldb` to attach to any bare-metal or OS kernel (including `xv6-riscv`), inspect GPR/FPR/CSR registers and Sv39 virtual memory, inspect stack backtraces, set/remove breakpoints, single-step, interrupt running or `WFI`-idled guests with `Ctrl-C`, and continue or detach cleanly under both `--exec jit` and `--exec ir-interp`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **CLI & Lifecycle**:
   - `--gdb <spec>` where `<spec>` is `<port>` (binds `127.0.0.1:<port>`) or `<host>:<port>` (e.g., `127.0.0.1:1234`, `:1234`, or `127.0.0.1:0` for ephemeral test ports).
   - **Default pause-at-entry**: when `--gdb` is specified, `prism-rv` pauses at the ELF entry PC and waits for a GDB client to connect before executing instruction #0 (user-selected default).
   - Optional `--gdb-nowait` flag to start executing immediately while listening for an incoming GDB connection in the background.
   - Clean handling of `D` (detach: clears breakpoints, closes client socket, resumes guest execution) and `k` (kill: exits `Machine::Run()` cleanly with exit code `0`).
   - Support client reconnect after disconnect/detach without crashing (`SO_NOSIGPIPE` on macOS / `SIGPIPE` safe).
2. **GDB RSP Wire Protocol (`src/debug/gdb_rsp.{hpp,cpp}`)**:
   - Standard `$packet-data#checksum` framing, `+`/`-` ACK/NACK, `QStartNoAckMode`, binary escape `}` (`byte ^ 0x20`), and asynchronous `0x03` (`Ctrl-C`) interrupt byte detection.
   - `qSupported` advertising `PacketSize=4096;QStartNoAckMode+;qXfer:features:read+;swbreak+;hwbreak+;vContSupported+`.
   - `qXfer:features:read:<annex>:<offset>,<length>` serving dynamic XML target descriptions tailored to `IsaConfig` (`target.xml`, `riscv-64bit-cpu.xml`, `riscv-64bit-fpu.xml` when `IsaExt::F`, `riscv-64bit-virtual.xml`, `riscv-64bit-csr.xml`).
   - Full command set: `?`, `g`, `G`, `p`, `P`, `m`, `M`, `c`, `s`, `vCont?`, `vCont;c`, `vCont;s`, `Z0`, `z0`, `Z1`, `z1`, `D`, `k`, `H`, `qAttached`, `qC`, `qfThreadInfo`, `qsThreadInfo`.
3. **Architectural Inspection & Mutation**:
   - Registers: `x0..x31` (`zero` write ignored), `pc`, `f0..f31` (64-bit `riscv_double` union if `D`, 32-bit `ieee_single` if `F`-only), `priv`, and all architectural CSRs exposed by `CsrBank` (including `fflags`/`frm`/`fcsr`, M-mode & S-mode CSRs) via privilege-bypassing `CsrBank::DebugRead`/`DebugWrite`.
   - Memory: side-effect-free `Mmu::DebugRead`/`Mmu::DebugWrite` supporting arbitrary byte lengths across 4 KiB Sv39 page boundaries, bypassing U/S/M permission restrictions (so S-mode GDB can inspect kernel text and user pointers), without mutating PTE `A`/`D` bits, without polluting `SoftTlb`, and without setting `cpu.trap_pending`. Writes to DRAM code pages trigger `InvalidateCodePage` for JIT coherence.
4. **Breakpoints, Single-Step, and `Ctrl-C` under JIT & IR Interpreter**:
   - Instruction breakpoints (`Z0`/`z0` and `Z1`/`z1`) work identically under `--exec jit` and `--exec ir-interp`, including across direct TB chaining, `JumpCache` indirect jumps, `sfence.vma`/`satp` transitions, and trap handler entries.
   - Single-step (`s`/`vCont;s`) retires exactly one guest instruction (including trapping instructions and `WFI`), reporting `T05`.
   - `Ctrl-C` (`0x03`) stops a running guest (including tight JIT loops and `WFI` idle waits) promptly and reports `S02` (`SIGINT`).
5. **Verification**:
   - Unit tests (`gtest`) for RSP codec, protocol dispatcher, XML pagination, `Mmu::DebugRead`/`DebugWrite`, and `CsrBank::DebugRead`/`DebugWrite`.
   - In-process loopback integration tests for `Machine` + `GdbStub` under both `--exec jit` and `--exec ir-interp`.
   - End-to-end `pytest` driving real `/opt/homebrew/bin/riscv64-elf-gdb` against `prism-rv` booting `xv6-riscv` (breakpoints on `syscall` / `scheduler`, `bt`, `info registers`, `x/4i $pc`, `stepi`, `continue` to `$ `).

### Non-Goals
- Data watchpoints (`Z2` write, `Z3` read, `Z4` access) — stub returns empty unsupported reply `""` per RSP spec.
- Multi-hart / multi-thread debugging (`1` thread only in Phase 3B; Phase 4 SMP will generalize thread IDs `1..N`).
- Reverse execution, non-stop mode, `vFile` host I/O, flash programming, or custom `qRcmd` monitor commands.
- `X` (binary memory write) is optional/nice-to-have; `M` (hex memory write) is mandatory, and supporting `X` via the same `DebugWrite` path is trivial if desired (left to builder).

### Anti-Goals
- **Zero overhead when `--gdb` is not passed**: hot JIT paths (`ResolveTb`, `RunJitSlice`, `Translator::TranslateBlock`, `Arm64Backend`, `TbCache`) must pay zero extra branches or memory traffic when debugging is inactive.
- **No guest memory patching for breakpoints**: breakpoints must never overwrite guest DRAM bytes with `ebreak`/`c.ebreak`.
- **No silent architectural corruption**: GDB inspection must never flip PTE `A`/`D` bits, corrupt `SoftTlb`, leave `cpu.trap_pending` set, or break real guest `ebreak` traps.
- **Project invariants**: zero C++ exceptions (`throw`/`try`/`catch`) in `src/`, zero `std::vector<bool>`, zero compiler warnings (`-Wall -Wextra -Wpedantic`), `clang-format` clean (rocksql 2-space, `ColumnLimit: 100`).

---

## 3. Approaches Considered

### Approach A — Virtual Breakpoint Table + Translation-Time TB Truncation *(Selected)*
- Maintain an `std::unordered_set<Addr>` of active breakpoint virtual PCs (`Z0` and `Z1` share the same set, tracked separately only for `swbreak`/`hwbreak` stop-reason attribution if desired).
- Pass an optional `const std::unordered_set<Addr>* breakpoints` to `Translator::TranslateBlock()`. When `insns > 0` and `breakpoints->contains(pc)`, emit `EmitExitDirect(0, pc, insns)` and terminate the TB immediately so **no TB ever spans across a breakpoint PC**.
- Whenever a breakpoint is inserted or removed, call `FlushAllJit()` so no previously compiled multi-instruction TB spans the breakpoint PC and no stale direct chain points into it.
- **Zero-bypass JIT invariant**: while `breakpoints` is non-empty:
  1. `RunJitSlice()` checks `HasBreakpoint(cpu_.pc)` before entering any TB (and before chasing `DIRECT_UNCHAINED` to `cpu_.next_pc`).
  2. A TB whose `start_pc` is a breakpoint is **never inserted into `TbCache`/`JumpCache` and never chained to** — because execution at a breakpoint PC only happens during a 1-instruction step-over (`StepOneInstruction()`).
  3. All non-breakpoint TBs continue to run at full JIT speed with direct chaining and `JumpCache` intact.
- **Single-step & breakpoint step-over**: `Machine::StepOneInstruction()` calls `RunIrInterpStep(/*max_insns_override=*/1)` (executing exactly 1 instruction via the shared `Translator` IR + `IrInterpreter`, updating `instret`, `clint_`, and traps identically to JIT without polluting `CodeCache`/`TbCache`/`JumpCache`).
- **Why selected**: 100% immune to Sv39 aliasing / read-only kernel text / SMC false positives; preserves architectural guest `ebreak` semantics; identical behavior across `--exec jit` and `--exec ir-interp`; zero cost when `--gdb` is disabled; scales cleanly to Phase 4 SMP.

### Approach B — In-Memory `ebreak` Instruction Patching *(Rejected)*
- Overwrite guest instruction memory at `Z0` with `c.ebreak`/`ebreak`, save original bytes, mask them out on `m` reads, and intercept `ExceptionCode::BREAKPOINT`.
- **Why rejected**: Fragile under Sv39 paging (multiple virtual mappings to one physical page, read-only text pages, unmapped-at-insert VAs), interacts poorly with `AddressSpace` code-page SMC invalidation, collides with genuine architectural `ebreak` traps (`rv64mi-p-breakpoint`, kernel `BUG()`/`kprobes`), and still requires a separate single-step TB limit mechanism anyway.

---

## 4. Architecture & Component Design

### 4.1 Module Layout & CMake Wiring

```
src/debug/
  disassembler.{hpp,cpp}    (existing)
  gdb_rsp.{hpp,cpp}         (new: pure RSP framing, checksum, hex/escape codecs)
  gdb_target.hpp            (new: abstract GdbTarget interface + register/stop types)
  gdb_stub.{hpp,cpp}        (new: POSIX TCP server, XML target descriptions, RSP command dispatcher)
```

- `prism_debug` static library (`CMakeLists.txt`) compiles `gdb_rsp.cpp` and `gdb_stub.cpp` alongside `disassembler.cpp`. It depends only on `prism_core` (public) and `capstone::capstone` / `prism_warnings` (private), keeping clean acyclic layering (`prism_machine` already links `prism_debug`).
- No new external dependencies are needed (macOS/POSIX `<sys/socket.h>`, `<netinet/in.h>`, `<netinet/tcp.h>`, `<arpa/inet.h>`, `<poll.h>`, `<fcntl.h>`).

### 4.2 RSP Wire Protocol (`src/debug/gdb_rsp.{hpp,cpp}`)

Pure value-oriented helpers (no sockets, no exceptions, returns `Status`/`Result`/`std::optional`):
- **Framing**:
  - `EncodePacket(std::string_view payload) -> std::string`: produces `$<payload>#<xx>` (2 lowercase hex digits of `sum(bytes) & 0xFF`).
  - `EscapeBinary(std::string_view raw) -> std::string` / `UnescapeBinary(std::string_view escaped) -> std::string`: handles `#` (`0x23`), `$` (`0x24`), `}` (`0x7D`), `*` (`0x2A`) escaping with `}` + `(b ^ 0x20)`.
  - `RspParser`: incremental byte-stream parser handling:
    - Standalone `0x03` (`Ctrl-C` interrupt event) outside a `$ ... #xx` frame.
    - `+` (ACK) and `-` (NACK) bytes outside a frame.
    - `$<data>#<xx>` packet extraction with checksum verification (distinguishing `VALID_PACKET`, `BAD_CHECKSUM`, `INTERRUPT`, `INCOMPLETE`).
- **Hex Codecs**:
  - `BytesToHex(std::span<const uint8_t>) -> std::string` and `HexToBytes(std::string_view, std::vector<uint8_t>&) -> bool`.
  - Little-endian fixed-width register helpers `EncodeRegLe64(uint64_t)` / `EncodeRegLe32(uint32_t)` and `DecodeRegLe64` / `DecodeRegLe32` (RISC-V is little-endian; GDB RSP transmits register bytes in target endianness, while numeric addresses/lengths/regnums in packets like `m<addr>,<len>`, `p<n>`, `Z0,<addr>,<kind>` are big-endian hex integers).

### 4.3 `GdbTarget` Interface & Register Numbering (`src/debug/gdb_target.hpp`)

```cpp
enum class GdbStopReason : uint8_t {
  NONE,
  TRAP,         // Entry pause or single-step (`S05` / `T05`)
  SW_BREAK,     // Software breakpoint Z0 (`T05swbreak:;`)
  HW_BREAK,     // Hardware breakpoint Z1 (`T05hwbreak:;`)
  INTERRUPT,    // Async Ctrl-C (`S02`)
  EXITED,       // Guest exited cleanly (`W00` / `W<xx>`)
};

enum class GdbAction : uint8_t {
  NONE,
  CONTINUE,
  STEP,
  DETACH,
  KILL,
};
```

`GdbTarget` virtual interface implemented by `Machine`:
- `const IsaConfig& Isa() const noexcept`
- `bool ReadReg(uint32_t regnum, std::vector<uint8_t>& out) const`
- `bool WriteReg(uint32_t regnum, std::span<const uint8_t> data)`
- `bool ReadMemory(Addr vaddr, size_t len, std::vector<uint8_t>& out) const`
- `bool WriteMemory(Addr vaddr, std::span<const uint8_t> data)`
- `bool AddBreakpoint(Addr vaddr, bool is_hw)`
- `bool RemoveBreakpoint(Addr vaddr, bool is_hw)`
- `void ClearAllBreakpoints()`

**Register Numbering & XML Target Description** (matches QEMU `target/riscv/gdbstub.c` & GNU GDB 18.1 `riscv:rv64`):
- **`target.xml`**:
  ```xml
  <?xml version="1.0"?>
  <!DOCTYPE target SYSTEM "gdb-target.dtd">
  <target version="1.0">
    <architecture>riscv:rv64</architecture>
    <xi:include href="riscv-64bit-cpu.xml"/>
    <!-- included iff IsaExt::F is enabled: -->
    <xi:include href="riscv-64bit-fpu.xml"/>
    <xi:include href="riscv-64bit-virtual.xml"/>
    <xi:include href="riscv-64bit-csr.xml"/>
  </target>
  ```
- **`riscv-64bit-cpu.xml`** (`feature name="org.gnu.gdb.riscv.cpu"`):
  - `regnum="0"`..`"31"`: `zero`, `ra`, `sp`, `gp`, `tp`, `t0`, `t1`, `t2`, `fp`, `s1`, `a0..a7`, `s2..s11`, `t3..t6` (64-bit).
  - `regnum="32"`: `pc` (64-bit, `type="code_ptr"`).
  - `g` / `G` packets read/write these 33 registers (`33 * 8 = 264` bytes = `528` hex chars). GDB automatically fetches all higher-numbered registers on demand via `p<hex>` / `P<hex>=<val>`.
- **`riscv-64bit-fpu.xml`** (`feature name="org.gnu.gdb.riscv.fpu"`, when `IsaExt::F` enabled):
  - `regnum="33"`..`"64"`: `ft0`..`ft11` (`f0..f31`): 64-bit `type="riscv_double"` union (`float` + `double`) when `IsaExt::D` is enabled; 32-bit `type="ieee_single"` when `F`-only.
  - Note: `fflags` (`0x001`), `frm` (`0x002`), `fcsr` (`0x003`) are exposed in `riscv-64bit-csr.xml` at their canonical CSR regnums (`65 + csr_addr`) so there is zero regnum overlap with `org.gnu.gdb.riscv.csr`. (Builder Note: verify with real `riscv64-elf-gdb` that `info registers float` and `p $fcsr` / `p $fflags` / `p $frm` resolve cleanly; if GDB expects `fflags`/`frm`/`fcsr` inside `riscv-64bit-fpu.xml` with explicit `regnum="66/67/68"`, place them there and omit duplicates from `csr.xml`.)
- **`riscv-64bit-virtual.xml`** (`feature name="org.gnu.gdb.riscv.virtual"`):
  - `regnum="65"`: `priv` (64-bit, returns `static_cast<uint64_t>(cpu_.priv)`; read-only or writable to valid `PrivMode` 0/1/3).
- **`riscv-64bit-csr.xml`** (`feature name="org.gnu.gdb.riscv.csr"`):
  - Canonical QEMU/GDB formula: `regnum = 65 + csr_addr` (`0x000..0xFFF`, i.e., `65..4160`, excluding `65` which is `priv` since CSR `0x000` is unused in RV64).
  - Emit `<reg name="<name>" bitsize="64" regnum="<65+addr>"/>` for every architecturally implemented CSR in `CsrBank` enabled by `IsaConfig` (e.g., `fflags`, `frm`, `fcsr`, `cycle`, `time`, `instret`, `sstatus`, `sie`, `stvec`, `scounteren`, `senvcfg`, `sscratch`, `sepc`, `scause`, `stval`, `sip`, `stimecmp`, `satp`, `mstatus`, `misa`, `medeleg`, `mideleg`, `mie`, `mtvec`, `mcounteren`, `menvcfg`, `mcountinhibit`, `mscratch`, `mepc`, `mcause`, `mtval`, `mip`, `mcycle`, `minstret`, `mhartid`, `pmpcfg0`, `pmpcfg2`, `pmpaddr0..15`).
  - `ReadReg`/`WriteReg` maps `regnum >= 66 && regnum < 65 + 4096` directly to `csr_addr = regnum - 65` via `CsrBank::DebugRead`/`DebugWrite`.
  - Note: writing `fpr[i]` via GDB calls `csrs_.MarkFsDirty()` + `FlushVaddrJit()` so `mstatus.FS` stays architecturally consistent; writing `satp`/`mstatus`/`sstatus` via `CsrBank::DebugWrite` flushes `SoftTlb` and `FlushVaddrJit()` when `context_changed` is set.

### 4.4 Side-Effect-Free Debug MMU & CSR Access

#### `Mmu` (`src/mmu/mmu.{hpp,cpp}`)
- `std::optional<uint64_t> TranslateDebug(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr) const noexcept`:
  - Uses `cpu.priv` (ignores `MPRV` or matches QEMU's `cpu_get_phys_page_debug`: if `cpu.priv == PrivMode::MACHINE` or `satp.MODE == Bare`, returns `vaddr` directly).
  - If `satp.MODE == Sv39`: verifies canonical VA, walks 3-level Sv39 page table using `bus_.ReadPhys()`, checks `V == 1`, valid non-reserved leaf (`R | X != 0` and not `R=0,W=1`, reserved bits `[63:54] == 0`), and superpage alignment.
  - **Skips** `U`/`SUM`/`MXR`/`R`/`W`/`X` permission traps, **never** modifies PTE `A`/`D` bits, **never** touches `SoftTlb`, and **never** sets `cpu.trap_pending`.
- `bool DebugRead(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len, uint8_t* dst) const`:
  - Splits `[vaddr, vaddr + len)` at 4 KiB page boundaries.
  - For each chunk: translates via `TranslateDebug`. If DRAM (`bus_.DramHostPtr(paddr, chunk_len)`), `std::memcpy` directly. Otherwise falls back to `bus_.ReadPhys` in valid 1/2/4/8-byte aligned chunks (if unmapped, returns `false` -> RSP `E14`).
- `bool DebugWrite(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, size_t len, const uint8_t* src)`:
  - Validates all page translations and physical target ranges across the span before committing any bytes (atomic on error).
  - For DRAM chunks: `std::memcpy` into DRAM, and if `bus_.IsCodePage(paddr)` (checking every touched 4 KiB page), invokes `on_code_page_write_(page)` so JIT caches invalidate stale compiled code.
  - For non-DRAM mapped MMIO chunks: writes via `bus_.WritePhys`.

#### `CsrBank` (`src/core/csr.{hpp,cpp}`)
- `CsrResult DebugRead(uint16_t addr, const CpuState& cpu) const`:
  - Looks up `FindDescriptor(addr)` and checks `required_ext` (ISA gating) ONLY — bypasses `min_priv` and `IsDynamicAccessAllowed` (`FS == Off`, `mcounteren`/`scounteren`) so GDB can inspect `mstatus`, `satp`, `fcsr`, etc. from any privilege level.
- `bool DebugWrite(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed)`:
  - Same lookup + `required_ext` check; rejects `desc->read_only` or null `desc->write`; updates CSR and sets `context_changed` identically to `Write()`.

### 4.5 `GdbStub` TCP Server & Command Dispatcher (`src/debug/gdb_stub.{hpp,cpp}`)

- **Socket lifecycle**:
  - `Create(const std::string& listen_spec, GdbTarget& target) -> Result<std::unique_ptr<GdbStub>>`:
    - Parses `<port>` (default host `127.0.0.1`) or `<host>:<port>` (`:1234` also maps to `127.0.0.1`).
    - Creates `AF_INET` `SOCK_STREAM` socket with `SO_REUSEADDR`, binds, calls `listen(fd, 1)`, sets `O_NONBLOCK`, and records `BoundPort()` via `getsockname` (critical for ephemeral port `0` in automated tests!).
  - On client accept: sets `TCP_NODELAY`, `O_NONBLOCK`, and `SO_NOSIGPIPE` (macOS; `MSG_NOSIGNAL` fallback on Linux).
  - Logs concise listening/connection status to `stderr` via `spdlog` (e.g., `GDB stub listening on 127.0.0.1:<port>`).
- **Two operational entry points called by `Machine::Run()`**:
  1. `PollRunning() -> bool`:
     - Non-blocking `poll(..., 0)` (zero syscall overhead in normal runs because `Machine` only calls it every slice or during `WFI`).
     - If no client is connected (e.g., `--gdb-nowait` or after detach), checks `listen_fd_` for an incoming connection; on accept, pauses the guest (`return true`) so GDB immediately gets control.
     - If a client is connected, drains any pending bytes into `RspParser`; if `0x03` (`Ctrl-C`) is seen, returns `true` (interrupt guest). If client closed/errored (`EOF`/`POLLHUP`), closes `client_fd_`, clears breakpoints, and lets guest continue (or wait if configured).
  2. `ServeUntilResume(GdbStopReason stop_reason, int exit_code) -> GdbAction`:
     - If no client is connected yet (initial pause-at-entry), blocks in `poll()` on `listen_fd_` (waking periodically to check `g_sigint_received` so host `Ctrl-C` cleanly terminates `prism-rv`!).
     - Sends the stop-reply packet when entering from a running/stepping transition (not before the initial `?` query on fresh connect):
       - `TRAP` -> `T05thread:01;` (or `S05`)
       - `SW_BREAK` -> `T05swbreak:;thread:01;`
       - `HW_BREAK` -> `T05hwbreak:;thread:01;`
       - `INTERRUPT` -> `S02`
       - `EXITED` -> `W<exit_code_hex2>`
     - Loops reading packets (blocking `poll` with short timeout to honor host `SIGINT`) and handling:
       - `?`: replies with current stop reason (`T05thread:01;` / `S02` / etc.).
       - `QStartNoAckMode`: replies `OK`, disables future `+` ACKs.
       - `qSupported:...`: replies `PacketSize=4096;QStartNoAckMode+;qXfer:features:read+;swbreak+;hwbreak+;vContSupported+`.
       - `qXfer:features:read:<annex>:<offset>,<length>`: returns `m<slice>` (more data) or `l<slice>` (last slice), escaping binary bytes if needed; `E00` on unknown annex.
       - `qAttached`: replies `1` (attached to existing process/machine).
       - `qC`: replies `QC01`.
       - `qfThreadInfo` / `qsThreadInfo`: replies `m01` / `l`.
       - `Hg<tid>` / `Hc<tid>`: accepts `0`, `-1`, `1` -> `OK` (else `E01`).
       - `g` / `G<hex>`: reads/writes `x0..x31` + `pc` (33 × 8 bytes LE).
       - `p<hex_regnum>` / `P<hex_regnum>=<hex_val>`: reads/writes any register (`0..32`, `33..64`, `65`, `66..4160`); unsupported regnum -> `""` (for `p`? Per RSP spec: `""` or `xxxxxxxx` / `E00`; returning `E00` on write and `""` or `E00` on unknown read — Note: for `p` of an unimplemented CSR, returning `E00` or `0`? In GDB, if only implemented CSRs are listed in `csr.xml`, GDB only queries listed regnums; any out-of-range regnum returns `E00`).
       - `m<addr>,<len>` / `M<addr>,<len>:<hex>` (and `X<addr>,<len>:<bin>`): calls `target_.ReadMemory` / `WriteMemory`; returns hex bytes / `OK`, or `E14` on fault.
       - `Z0,<addr>,<kind>` / `z0,<addr>,<kind>` / `Z1,<addr>,<kind>` / `z1,<addr>,<kind>`: calls `target_.AddBreakpoint` / `RemoveBreakpoint` -> `OK`. (`Z2`/`Z3`/`Z4` -> `""` unsupported).
       - `c` / `c<addr>` / `vCont;c` / `vCont;c:1`: optionally sets `pc` if `<addr>` provided, returns `GdbAction::CONTINUE`.
       - `s` / `s<addr>` / `vCont;s` / `vCont;s:1`: optionally sets `pc` if `<addr>` provided, returns `GdbAction::STEP`.
       - `vCont?`: replies `vCont;c;C;s;S`.
       - `D`: replies `OK`, clears breakpoints, closes `client_fd_`, returns `GdbAction::DETACH`.
       - `k`: closes `client_fd_`, returns `GdbAction::KILL`.
       - Any unknown packet: replies `""` (empty packet per RSP spec).
  - Also exposes `PollFd()` (returns `client_fd_` if connected else `listen_fd_`) so `Machine::HandleWfiIdle()` can include the GDB fd in the same `poll()` call as `stdin` — guaranteeing instant `Ctrl-C` / attach wakeup from `WFI` with zero busy-wait!

### 4.6 Integration into `Translator` & `Machine`

#### `Translator` (`src/frontend/translator.{hpp,cpp}`)
- Extend `TranslateBlock` signature with optional defaulted parameters (preserving 100% source compatibility with existing callers and tests):
  ```cpp
  IrBlock TranslateBlock(CpuState& cpu, const CsrBank& csrs, Mmu& mmu, Addr start_pc,
                         const std::unordered_set<Addr>* breakpoints = nullptr,
                         uint32_t max_insns_override = 0);
  ```
- Effective limit: `const uint32_t limit = (max_insns_override > 0U) ? max_insns_override : max_tb_insns_;`.
- Inside the instruction loop, right before decoding instruction `insns` when `insns > 0U`:
  ```cpp
  if (breakpoints != nullptr && breakpoints->contains(pc)) {
    builder.EmitExitDirect(0, pc, insns);
    break;
  }
  ```

#### `Machine` (`src/core/machine.{hpp,cpp}`)
- New fields in `MachineConfig`:
  - `std::string gdb_listen;` (empty = GDB stub disabled; non-empty = `<port>` or `<host>:<port>`).
  - `bool gdb_wait = true;` (effective when `gdb_listen` is non-empty; CLI `--gdb-nowait` sets `gdb_wait = false`).
- New fields in `Machine`:
  - `std::unique_ptr<GdbStub> gdb_stub_;` (null when `--gdb` not passed).
  - `std::unordered_set<Addr> sw_breakpoints_;`
  - `std::unordered_set<Addr> hw_breakpoints_;`
  - `std::unordered_set<Addr> all_breakpoints_;` (union passed to `Translator` when non-empty).
- **Breakpoint add/remove**:
  - Updates `sw_breakpoints_` / `hw_breakpoints_` + `all_breakpoints_`, and calls `FlushAllJit()` whenever `all_breakpoints_` membership changes.
- **Step-over & Single-step (`StepOneInstruction`)**:
  - Calls `RunIrInterpStep(/*max_insns_override=*/1)` followed by `SyncAfterSlice(1, exit_code)` (and clears `env_.wfi_requested = false` after single-stepping `WFI`? Wait: keep `env_.wfi_requested` intact for subsequent `c`, only do not block inside `StepOneInstruction` — `Machine::Run()` returns to `ServeUntilResume(GdbStopReason::TRAP)` before checking `HandleWfiIdle()`!).
- **JIT slice loop (`RunJitSlice`) with active breakpoints**:
  - At the top of each hop: if `!all_breakpoints_.empty() && all_breakpoints_.contains(cpu_.pc)`, record `debug_stop_reason_` (`SW_BREAK` or `HW_BREAK`) and `break;`.
  - On `DIRECT_UNCHAINED`: before calling `ResolveTb(cpu_.next_pc)`, if `!all_breakpoints_.empty() && all_breakpoints_.contains(cpu_.next_pc)`, `break;` immediately (never compiles or chains a breakpoint PC!).
  - In `ResolveTb(pc)`: passes `all_breakpoints_.empty() ? nullptr : &all_breakpoints_` to `translator_.TranslateBlock()`.
- **`Machine::Run()` outer loop when `gdb_stub_ != nullptr`**:
  - If `cfg_.gdb_wait` is true, enters `gdb_stopped = true` with `stop_reason = GdbStopReason::TRAP` before the first instruction.
  - While `gdb_stopped`:
    - Calls `action = gdb_stub_->ServeUntilResume(stop_reason, exit_code)`.
    - `KILL` -> exit `Run()` cleanly (`return 0`).
    - `DETACH` -> `gdb_stopped = false`, continue normal execution.
    - `STEP`:
      - Calls `SyncIrqLines()`, `DeliverPendingIrq()` (if an IRQ is delivered, wait — should `stepi` deliver a pending IRQ or step into the IRQ handler? Delivering pending IRQ first moves `pc` to `stvec`/`mtvec`, or stepping 1 insn then syncing; matching QEMU: check pending IRQ before step, if IRQ fires, stop at trap handler with `TRAP`; otherwise execute `StepOneInstruction()`, check exit, then stay `gdb_stopped = true` with `GdbStopReason::TRAP`).
    - `CONTINUE`:
      - If `all_breakpoints_.contains(cpu_.pc)` (resuming directly from an active breakpoint): execute `StepOneInstruction()` first (stepping past the current breakpoint PC); if guest exited, notify GDB `EXITED` and break; otherwise clear `gdb_stopped = false` and enter normal execution!
  - While running with `gdb_stub_ != nullptr`:
    - Check `gdb_stub_->PollRunning()` each outer loop iteration (and poll `gdb_stub_->PollFd()` inside `HandleWfiIdle()`). If it returns `true`, set `gdb_stopped = true`, `stop_reason = GdbStopReason::INTERRUPT`.
    - Before `RunIrInterpStep()` (in `--exec ir-interp` mode), check `all_breakpoints_.contains(cpu_.pc)` -> stop with `SW_BREAK`/`HW_BREAK`; pass `&all_breakpoints_` to `TranslateBlock` inside `RunIrInterpStep()`.
    - When `SyncAfterSlice` indicates guest termination (`poweroff` / `tohost` / `max_insns`) while a GDB client is connected, send `W<exit_code>` to GDB before returning.
- **Note on RawTerminalGuard**:
  - When `gdb_stub_ != nullptr` and `cfg_.enable_stdin` is true, host `Ctrl-C` (`SIGINT`) in the emulator terminal still exits `prism-rv` cleanly (via `g_sigint_received`), while GDB's `Ctrl-C` arrives over the TCP socket as `0x03` and only pauses the guest.

### 4.7 CLI Options (`src/main.cpp`)
- `--gdb <spec>`: `"Enable GDB remote stub on <port> or <host>:<port> (pauses at entry by default)"`
- `--gdb-nowait`: `"Do not pause at entry when --gdb is enabled; wait for attach while running"`

---

## 5. What Is Left to the Builder

- Exact internal helper decomposition inside `gdb_rsp.cpp` and `gdb_stub.cpp` (buffer sizing, socket error logging).
- Whether to implement `X` (binary memory write) alongside `M` (hex memory write) — `M` is required, `X` is optional and easy to add.
- Exact `riscv-64bit-fpu.xml` vs `riscv-64bit-csr.xml` placement of `fflags`/`frm`/`fcsr` — builder should verify against `/opt/homebrew/bin/riscv64-elf-gdb` (`info registers float`, `p/x $fcsr`, `p/x $satp`, `p/x $sstatus`) during testing so there are zero GDB XML warnings.
- Exact slice budget when `--gdb` is active (reusing `kDefaultSliceBudget = 4096` keeps `Ctrl-C` latency under ~0.05 ms while preserving near-full JIT speed).

---

## 6. Verification Plan

1. **C++ Unit Tests (`tests/unit/test_gdb_stub.cpp`)**:
   - `RspParser` & `EncodePacket` / `EscapeBinary` / `UnescapeBinary`: valid packets, bad checksums, partial/fragmented reads, `0x03` interrupt byte, ACK/NACK toggling (`QStartNoAckMode`).
   - `GdbStub` protocol handler against mock `GdbTarget`: `qSupported`, `qXfer:features:read:target.xml` & sub-XML pagination, `g`/`G`, `p`/`P` (GPR/FPR/priv/CSR), `m`/`M`, `Z0`/`z0`/`Z1`/`z1`, `c`/`s`/`vCont`, `D`/`k`, unknown packet `""`.
   - `Mmu::DebugRead`/`DebugWrite`: Sv39 translation bypassing `U`/`W`/`X` checks, verifying PTE `A`/`D` bits stay untouched, `SoftTlb` stays untouched, `cpu.trap_pending` stays `false`, cross-page reads/writes, invalid VA returns `false`, DRAM code-page write invokes `on_code_page_write_`.
   - `CsrBank::DebugRead`/`DebugWrite`: reading `mstatus`/`satp`/`sstatus`/`fcsr` from U-mode and when `FS == Off`.
2. **In-Process `Machine` + `GdbStub` Loopback Tests (`tests/unit/test_gdb_stub.cpp`)**:
   - Ephemeral port (`127.0.0.1:0`) with background thread driving `Machine::Run()` and test thread speaking raw RSP over TCP, tested in **both** `JIT` and `IR_INTERP` modes:
     - Pause at entry, inspect `pc` and registers, mutate a register, single-step (`s`), verify `pc` and `instret`.
     - Set breakpoint across a multi-instruction TB and across an indirect jump (`jalr`), `continue`, hit breakpoint (`T05swbreak:;`), resume directly from breakpoint (`c` without removing `Z0`) and verify loop hits it again on next iteration.
     - `Ctrl-C` (`0x03`) interrupts both a tight spin loop and a `WFI` loop (`S02`).
     - `D` (detach) resumes execution to clean `SifiveTest` exit; `k` (kill) exits immediately.
3. **End-to-End Real `riscv64-elf-gdb` System Test (`tests/system/test_gdb_stub.py`)**:
   - Launches `prism-rv --kernel <xv6-kernel> --drive <xv6-fs.img> --gdb 127.0.0.1:<free_port> --exec jit`.
   - Drives `/opt/homebrew/bin/riscv64-elf-gdb -batch` to:
     1. Connect (`target remote 127.0.0.1:<port>`), verify entry PC `0x80000000`.
     2. Set breakpoints on `main` and `scheduler` (and `syscall` if reached via UART command).
     3. Continue to `main` / `scheduler`, verify `bt` (backtrace), `info registers` (`pc`, `sp`, `satp`, `sstatus`, `ft0`), `x/4i $pc`, `stepi`, delete breakpoints, `detach` -> verify `xv6-riscv` completes boot to `$ `.
4. **Regression Checks**:
   - `clang-format --dry-run --Werror`, 0 compiler warnings, `ctest` 100% pass, `427/427` official `riscv-tests` pass, `xv6-riscv` non-GDB boot unaffected.
