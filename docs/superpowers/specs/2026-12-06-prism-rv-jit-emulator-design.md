# `prism-rv` — RISC-V Full-System JIT Emulator Design

- **Date**: 2026-12-06
- **Status**: Approved
- **Repository**: `/Users/by291/devel/cpp/prism-rv`

---

## 1. Intent & Why

`prism-rv` is a modern C++20, QEMU-inspired RISC-V full-system emulator designed for **JIT execution from day one**.

It serves two equally important purposes:
1. **Deep learning of emulation and JIT compilation**: building every high-value layer of a real dynamic binary translator (RISC-V frontend, platform-independent IR, optimization passes, register allocation, instruction selection, inline SoftTLB, block chaining, and full-system hardware emulation) without hiding the core JIT pipeline behind a black-box compiler framework.
2. **Engineering quality ("professional-grade")**: clean modular boundaries, automated verification against official RISC-V architectural tests and `xv6-riscv`, transparent IR/disassembly diagnostics, and measurable runtime performance — using mature C++ libraries via `vcpkg` where libraries are the right tool.

**First Milestone (Phase 1)**: Boot and run single-hart `xv6-riscv` (`CPUS=1`) on macOS Apple Silicon (ARM64), pass `xv6`'s `usertests`, pass the corresponding official `riscv-tests` suites, and achieve solid, benchmarked JIT performance against `qemu-system-riscv64`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Phase 1 Goals
- **Full-system `xv6-riscv` (`CPUS=1`)**: Boot unmodified MIT `xv6-riscv` kernel directly in M-mode at `0x80000000`, reach the interactive shell, and pass `usertests`.
- **QEMU TCG-style JIT pipeline**:
  `RV64 Frontend → Platform-Independent Flat IR → Intra-TB Optimizer & Register Allocator → ARM64 Backend (via asmjit::a64::Assembler) → CodeCache + Block Chaining + Inline SoftTLB`.
- **Modular, extensible RISC-V ISA architecture**: Explicit `IsaConfig` feature bitmask, decoupled `RVC` compressed decoding, declarative 32-bit decode tables dispatching to independent per-extension translation units, an extensible CSR registry, and an IR `CallHelper` escape hatch.
- **Fast JIT-first verification**: A minimal built-in **IR interpreter** (executing the exact same frontend-produced IR — *not* a separate RISC-V interpreter) enabling automated differential testing between IR semantics and ARM64 JIT codegen.
- **Observability & testing**: `--dump-ir`, `--dump-asm` (disassembled via `capstone`), structured trace logging (`spdlog`), automated `riscv-tests` regression suite (`gtest`), and performance counters (emulated MIPS, TB compile count, SoftTLB hit rate, chaining rate).
- **Clean extension seams for Phase 2+**: Architecture structured so `F`/`D` floating-point (`RV64GC`), GDB Remote Stub, x86_64 host backend (`asmjit::x86::Assembler`), multi-hart SMP (`CPUS > 1`), and Linux boot can be added without rewriting core pipelines.

### Phase 1 Non-Goals (Deferred to Phase 2+)
- Floating-point (`F`/`D`), bit-manipulation (`B`), or vector (`V`) extensions — though ISA configuration, decoder dispatch, CSR registry, and `CpuState` must be structured to host them cleanly.
- Multi-hart SMP execution (`CPUS > 1`) and multi-threaded host code-cache/memory synchronization.
- x86_64 host backend and Linux host OS port (core non-OS-specific code stays standard C++20; OS-specific JIT memory is isolated behind an interface).
- GDB Remote Serial Protocol (RSP) stub.
- Linux kernel boot, FDT/DTB generation, OpenSBI, or additional VirtIO devices (net/gpu/console).
- Multi-tier optimizing JIT (e.g., global SSA, hot-loop tracing/recompilation).

### Anti-Goals (Failure Conditions Even If xv6 Boots)
- Delegating IR optimization or register allocation to LLVM or `asmjit::Compiler` (defeats the JIT learning goal and sacrifices fine-grained register/SoftTLB control).
- Hardcoding RISC-V decoding in a monolithic `switch-case` or coupling RV64 decoding directly to ARM64 instruction emission.
- Emitting naive JIT code that traps back to C++ for every guest memory load/store or every basic block transition.
- Writing a standalone RISC-V interpreter that duplicates ISA semantics alongside the JIT frontend.

---

## 3. Environment & Constraints

- **Host Platform**: macOS on Apple Silicon (ARM64 / AArch64), Apple Clang 21 (`-std=c++20`), CMake + Ninja.
- **Code Style & Documentation Standards (User Requirement)**:
  - Because `prism-rv` is simultaneously a learning vehicle and a professional codebase, all source code must prioritize **clarity and readability**: use clean logical blank lines to separate distinct phases/steps inside functions, and include **detailed, explanatory comments** covering the *why*, architectural invariants, RISC-V/ARM64 ABI conventions, SoftTLB bit layouts, and subtle edge cases so a reader can learn the internals directly from the code.
  - Include a `.clang-format` configuration early to enforce consistent formatting while preserving intentional logical blank lines.
- **macOS JIT Security Constraints**:
  - Allocate executable code buffer via `mmap(..., PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0)`.
  - Enforce Apple Silicon W^X transitions via `pthread_jit_write_protect_np(false)` while emitting or patching code and `pthread_jit_write_protect_np(true)` before executing.
  - Call `sys_icache_invalidate(ptr, len)` after every emit or in-place branch patch (including Block Chaining).
  - Isolate OS executable-memory primitives behind a thin `JitMemory` platform abstraction so Linux (`mprotect` + `__builtin___clear_cache`) can drop in later.
- **Local Toolchain Already Installed**: `riscv64-elf-gcc`, `qemu-system-riscv64` (available as reference oracle and performance baseline), and `vcpkg` (`VCPKG_ROOT=/Users/by291/vcpkg`).
- **Third-Party Libraries (via `vcpkg` manifest `vcpkg.json`)**:
  - `asmjit`: **Strictly `asmjit::a64::Assembler` + `CodeHolder`** for ARM64 instruction encoding, label binding, and branch offset patching. `asmjit::a64::Compiler` is intentionally **not** used.
  - `capstone`: Disassembling guest RV64 and emitted ARM64 JIT machine code (`--dump-asm`).
  - `spdlog` + `fmt`: Structured logging and trace channels (`--trace=ir,asm,mmu,irq,dev`).
  - `cli11`: Command-line argument parsing.
  - `elfio`: Loading ELF64 guest images (`xv6` kernel and `riscv-tests`).
  - `gtest`: C++ unit tests for internal modules (decoder, IR, regalloc, SoftTLB, devices).
- **Polyglot Testing Tooling (User Requirement)**:
  - Do not force all tests into C++ just because the emulator is in C++. Use **C++ (`gtest`)** where direct access to internal C++ APIs is needed (unit tests and in-process IR-vs-JIT differential tests), and use **Python (`pytest` / lightweight scripts)** where orchestration is much simpler and cleaner (driving `prism-rv` CLI across `riscv-tests` binaries, headless `xv6-riscv` boot + `usertests` pty/stdin-stdout automation, cross-checking against `qemu-system-riscv64`, and performance benchmark suites).

---

## 4. Approaches Considered

1. **Approach 1 (Selected): Lightweight QEMU TCG-style IR + Custom Optimizer & RegAlloc + `asmjit::a64::Assembler` Backend**
   - *Design*: Frontend decodes RV64 basic blocks into a ~35–40 op platform-independent flat IR; middle-end verifies, optimizes (constant folding, intra-TB guest register caching, DCE), and runs linear-scan register allocation; `Arm64Backend` lowers IR to ARM64 via `asmjit::a64::Assembler`.
   - *Trade-offs*: Slightly more upfront scaffolding before the first instruction runs than direct translation, but maximizes JIT learning value, mirrors QEMU's real architecture, enables IR-level differential testing, and cleanly isolates future x86_64 backends (which will reuse `asmjit::x86::Assembler`).
   - *Why `asmjit::Assembler` instead of `asmjit::Compiler` or hand-written bit encoding*: `Assembler` is `asmjit`'s first-class low-level encoder (widely used in production emulators). It removes error-prone encoding details (ARM64 logical-immediate bitmasks, PC-relative label patching, and future x86_64 variable-length REX/ModRM/SIB encoding) while keeping 100% of IR design, optimization, register allocation, and SoftTLB codegen under our own control.

2. **Approach 2 (Rejected): Direct RV64 → ARM64 Baseline JIT (No Intermediate IR)**
   - *Design*: Translate RV64 basic blocks directly into ARM64 machine code with fixed/cached register mappings.
   - *Trade-offs*: Fastest initial bring-up and low compile latency, but bypasses IR design, optimization passes, and register allocation, and tightly couples frontend and ARM64 backend — violating both the JIT learning objective and future x86_64 extensibility.

3. **Approach 3 (Rejected): Heavy Off-the-Shelf JIT Framework (LLVM OrcJIT / `asmjit::Compiler`)**
   - *Design*: Delegate optimization and register allocation to LLVM or `asmjit::Compiler`.
   - *Trade-offs*: LLVM brings heavy dependencies and high JIT compile latency (often counterproductive for OS workloads with many short TBs), and both hide the core JIT compiler internals the project exists to learn.

---

## 5. System Architecture

```text
                       ┌──────────────────────┐
                       │   ELF64 Guest Image  │ (xv6 / riscv-tests)
                       └──────────┬───────────┘
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          Machine / Execution Loop                       │
│  ┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌───────────┐  │
│  │  CpuState   │◄─►│ SoftTLB /MMU │◄─►│ AddressSpace │◄─►│  Devices  │  │
│  │ (GPR/CSR/PC)│   │   (Sv39)     │   │ (RAM + MMIO) │   │CLINT/PLIC │  │
│  └──────┬──────┘   └──────────────┘   └──────────────┘   │UART/VirtIO│  │
│         │                                                └───────────┘  │
│         ▼                                                               │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                    JIT Translation & Runtime                      │  │
│  │                                                                   │  │
│  │  RV64 Bytes ─► Modular Frontend (IsaConfig + RVC + Ext Tables)    │  │
│  │                     │                                             │  │
│  │                     ▼                                             │  │
│  │               Flat TCG-Style IR (IrBlock)                         │  │
│  │                 ├──► [Debug/Test] IrInterpreter (oracle)          │  │
│  │                 └──► IrVerifier ─► IrOptimizer ─► LinearScanRA    │  │
│  │                                                        │          │  │
│  │                                                        ▼          │  │
│  │                        JitBackend (Arm64Backend + asmjit::a64)    │  │
│  │                                                        │          │  │
│  │                                                        ▼          │  │
│  │                 CodeCache (MAP_JIT) + Block Chaining + JumpCache  │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

### 5.1 Guest Platform & Memory Map (`QEMU virt` Layout for `xv6-riscv`)

Matches MIT `xv6-riscv`'s `kernel/memlayout.h`:

| Guest Physical Range | Size | Component | Notes |
| --- | --- | --- | --- |
| `0x0200_0000`–`0x0200_FFFF` | 64 KiB | **CLINT** | `msip` (`+0x0000`), `mtimecmp` (`+0x4000`), `mtime` (`+0xBFF8`). Drives Machine Timer (`MTIP`) & Software (`MSIP`) interrupts, and supplies the shared `mtime` timebase read by the `time` CSR (`Zicntr`) and `stimecmp` (`Sstc`). |
| `0x0C00_0000`–`0x0FFF_FFFF` | 64 MiB | **PLIC** | Priority, pending, M/S context enable, threshold, claim/complete. IRQ 1 = VirtIO0, IRQ 10 = UART0. Drives `MEIP`/`SEIP`. |
| `0x1000_0000`–`0x1000_00FF` | 256 B | **UART0 (NS16550A)** | RBR/THR, IER, IIR/FCR, LCR, LSR (RX/TX interrupts). Supports both interactive raw TTY and headless buffer backend for automated `usertests`. |
| `0x1000_1000`–`0x1000_1FFF` | 4 KiB | **VirtIO-MMIO Blk** | VirtIO-MMIO **v2** (modern spec, matching current MIT `xv6-riscv` `force-legacy=off`) backed by `fs.img` disk image file. Synchronous disk I/O with Virtqueue descriptor processing and PLIC IRQ 1 notification. |
| `0x8000_0000`–`0x8800_0000` | 128 MiB (default) | **DRAM** | Contiguous host allocation (`--ram-mb` configurable), directly addressable via SoftTLB fast path. |

**Boot Convention (Proposal)**:
- Direct ELF load matching `qemu-system-riscv64 -bios none -kernel kernel/kernel`: load PT_LOAD segments into DRAM, set `pc = elf.entry` (typically `0x80000000`), `priv = Machine`, `mhartid = 0`, `misa` from `IsaConfig`.

**Target `xv6-riscv` Revision & Timer Extensions (Builder-Review Call)**:
- Target **current upstream MIT `xv6-riscv` (`main`)** while retaining full compatibility with `riscv-tests` and pre-Sstc kernels.
- Specifically, Phase 1 includes both:
  1. **`Sstc` + `Zicntr` extensions** (`menvcfg` `0x30A` with `STCE`, `stimecmp` `0x14D`, `mcounteren.TM` gating for `time` CSR, and direct S-mode timer interrupt `STIP` when `mtime >= stimecmp` and `menvcfg.STCE == 1`), which current upstream `xv6-riscv` requires in `kernel/start.c`; and
  2. **CLINT `mtimecmp` → `MTIP`** for `riscv-tests` and legacy M-mode timer-delegation kernels.

**Timer / Clock Model (Proposal)**:
- Drive the shared `mtime` counter deterministically from executed guest instruction count (e.g., 1 tick per `N` instructions, tunable) with a small real-time wake fallback when halted in `WFI`. This keeps both `STIP` (`stimecmp`) and `MTIP` (`mtimecmp`) deterministic for debugging and differential testing while keeping `xv6` responsive during idle `WFI` waits.

### 5.2 Modular RISC-V Frontend & Extensibility

- **`IsaConfig`**: Explicit bitmask of enabled extensions (`I`, `M`, `A`, `C`, `Zicsr`, `Zifencei`, `Zicntr`, `Sstc`, plus reserved bits for `F`, `D`, `Zba/Zbb`, `V`). Can be constructed from an ISA string (e.g., `rv64imac_zicsr_zifencei_zicntr_sstc`) and automatically generates the read-only `misa` CSR value.
- **Two-Stage Decoding**:
  1. `RvcDecoder` (active iff `Ext::C` is enabled): recognizes 16-bit instructions (`(raw & 0x3) != 0x3`) and expands/decodes them while preserving `inst_len = 2` so `pc`, `mepc`/`sepc`, and cross-page checks remain exact.
  2. Declarative 32-bit decode table (constexpr mask/match entries grouped by extension) dispatching to independent per-extension translator modules:
     - `trans_rvi.cpp` (RV64I base integer, loads/stores, branches, jumps, `fence`)
     - `trans_rvm.cpp` (`mul*`, `div*`, `rem*` 64-bit & W-variants)
     - `trans_rva.cpp` (`lr.w/d`, `sc.w/d`, `amo*.w/d`)
     - `trans_zicsr.cpp` (`csrrw/s/c` + immediate variants)
     - `trans_priv.cpp` (`ecall`, `ebreak`, `mret`, `sret`, `wfi`, `sfence.vma`, `fence.i`)
  - Disabled extensions automatically emit an `IllegalInstruction` trap with the raw instruction bits in `mtval`/`stval`.
- **Extensible CSR Registry**: CSRs are registered in a descriptor table carrying address, minimum privilege level, read/write access rules, required `IsaExt`, and read/write handlers. Covers M-mode & S-mode CSRs required by current `xv6-riscv` and `riscv-tests` (`mstatus`/`sstatus`, read-only `misa`, `medeleg`, `mideleg`, `mie`/`sie`, `mtvec`/`stvec`, `mcounteren`/`scounteren`, `menvcfg`, `stimecmp`, `mscratch`/`sscratch`, `mepc`/`sepc`, `mcause`/`scause`, `mtval`/`stval`, `mip`/`sip`, `satp`, `mhartid`, minimal `pmpcfg*`/`pmpaddr*` storage for `xv6` startup, stubbed zero-trigger `tselect`/`tdata1` reporting 0 hardware triggers, `mcycle`/`minstret`/`time`).
- **RV64A Reservation (Phase 1 Single-Hart)**: Tracked in `CpuState` (`reservation_valid`, `reservation_paddr`); invalidated on `sc`, trap, `mret`/`sret`, or stores to the reserved address.
- **Translation Block (TB) Boundaries**:
  - A TB stops at: branches/jumps, privilege/system/synchronizing instructions (`ecall`, `ebreak`, `mret`, `sret`, `wfi`, `sfence.vma`, `fence.i`), context-changing CSR writes (`satp`, `mstatus`/`sstatus`), virtual page boundaries (a TB never crosses a 4 KiB page boundary), or a configurable max-instruction limit (default 64).
  - **Canonical TB Key**: `(phys_pc, priv_mode, exec_flags)` so processes sharing physical code pages reuse compiled TBs, paired with a fast per-CPU `(vaddr → Tb*)` lookup cache flushed on `satp` change / `sfence.vma` / `fence.i`.

### 5.3 Platform-Independent IR & Middle-End

- **Structure**: Flat, linear, basic-block-scoped 3-address IR (`IrBlock`) operating on 64-bit typed virtual temporaries (`IrTemp`), plus explicit `ReadGpr`/`WriteGpr` ops for guest `x0`–`x31` (with `x0` hardwired to 0) and explicit `GuestLoad`/`GuestStore` ops.
- **Core Opcode Set (~35–40 ops)**:
  - Constants/Moves: `ConstI64`, `Mov`, `ReadGpr`, `WriteGpr`
  - 64-bit & 32-bit Integer ALU: `Add`, `Sub`, `Mul`, `MulH`, `MulHU`, `MulHSU`, `Div`, `DivU`, `Rem`, `RemU`, `And`, `Or`, `Xor`, `Shl`, `ShrU`, `ShrS`, `AddW`, `SubW`, `MulW`, `DivW`, `DivUW`, `RemW`, `RemUW`, `ShlW`, `ShrUW`, `ShrSW`, `Sext32`, `Zext32`
  - Comparisons: `SetCond` (`Eq`, `Ne`, `Lt`, `LtU`, `Ge`, `GeU`)
  - Memory (SoftTLB-backed): `GuestLoad` (`i8/u8/i16/u16/i32/u32/u64`), `GuestStore` (`8/16/32/64`)
  - Control Flow & Exits: `BranchCond` (conditional exit to slot 0/1 or local label), `ExitDirect` (exit slot index + constant next PC + executed instruction count), `ExitIndirect` (next PC in `IrTemp` + executed instruction count)
  - System Escape Hatch: `CallHelper` (C++ function pointer + up to 4 `IrTemp` args + optional return `IrTemp`)
- **Precise Exceptions & Architectural State Integrity**:
  - Any IR op that can trap (`GuestLoad`, `GuestStore`, `CallHelper`) carries the exact guest `pc` (and instruction count executed up to that point).
  - Before any potentially trapping op and before every TB exit, all dirty cached guest GPRs must be committed to `CpuState` so trap handlers (`mepc`/`sepc`, `mtval`/`stval`, `minstret`) observe 100% architecturally exact state.
- **IR Tooling & Passes**:
  1. `IrVerifier`: validates SSA-like temp def-before-use, valid register indices, and legal block termination.
  2. `IrPrinter`: deterministic human-readable text output (`--dump-ir`).
  3. `IrOptimizer`:
     - Intra-TB guest GPR read/write caching & redundant store elimination (flushed at trapping boundaries and exits).
     - Constant folding & trivial algebraic simplification (`x + 0`, `x ^ x`, constant `x0`).
     - Dead code elimination (DCE).
  4. `IrInterpreter`: ~200-line reference evaluator executing `IrBlock` directly against `CpuState` + `Mmu` + helpers, used strictly for testing/verification (`--exec=ir-interp` / automated diff-test mode against `--exec=jit`).

### 5.4 Register Allocator, ARM64 Backend & Runtime

- **Register Allocation (`RegAlloc`)**:
  - Intra-TB liveness analysis + linear-scan register allocator targeting a backend-provided `TargetRegInfo` (making the allocator reusable when x86_64 is added later).
  - **ARM64 Fixed Register Conventions during JIT execution**:
    - `x19`: `CpuState*` (callee-saved, never clobbered across C++ helper calls).
    - `x20`: `exec_budget` (remaining instruction budget before returning to C++ loop to check interrupts/timers; callee-saved).
    - `x29` / `x30` / `sp`: Standard AAPCS64 frame/link/stack pointers (clean macOS unwinding and standard C++ helper calls).
    - Allocatable pool: caller-saved `x0`–`x15` (with caller-save spill around `CallHelper` / SoftTLB slow-path calls) + callee-saved `x21`–`x27` (survive helper calls!).
    - Fixed small stack spill area in the shared trampoline frame if live temps exceed the allocatable pool.
- **Backend Abstraction (`JitBackend`)**:
  - Abstract interface compiling `IrBlock` → `CompiledTb` inside `CodeCache`.
  - Phase 1 implementation: `Arm64Backend` lowering IR ops using `asmjit::a64::Assembler` into a temporary `asmjit::CodeHolder`, then copying and relocating into `CodeCache` under `pthread_jit_write_protect_np(false)` + `sys_icache_invalidate`.
- **Shared JIT Trampoline**:
  - One generated entry trampoline `enter_jit(CpuState*, void* tb_code)` saves AAPCS64 callee-saved registers (`x19`–`x28`, `x29`, `x30`), loads `x19 = CpuState*`, `x20 = cpu->exec_budget`, and jumps to `tb_code`.
  - Compiled TBs stay inside native JIT code across chained blocks without re-entering C++ until `exec_budget <= 0`, an unchained exit is hit, or a trap/interrupt/MMIO/serialization event requests dispatcher return.
- **CodeCache & Block Chaining**:
  - Contiguous `MAP_JIT` code buffer (default 64 MiB — well within ARM64's ±128 MiB single-instruction `B` branch range).
  - **Direct Block Chaining**: Each TB exit slot emits a patchable `B exit_stub`. Once the dispatcher resolves target TB `B` (same translation context), it patches that single 32-bit `B` instruction in place to jump directly to `B`'s entry check (`subs x20, x20, #tb_insns; b.le exit_budget`), then invalidates icache.
  - **Indirect Jump Cache**: `ExitIndirect` (e.g., `jalr` / `ret`) probes a small inline direct-mapped `JumpCache` in `CpuState` (`vaddr → tb_code`) right in ARM64 assembly before falling back to the C++ dispatcher.
  - **Invalidation**: `fence.i`, self-modifying code writes to executable pages (tracked via a per-physical-page dirty/code bitmap), or CodeCache exhaustion cleanly flush the CodeCache and unchain all TBs.

### 5.5 Sv39 MMU & Inline SoftTLB

- **Full Sv39 Page Table Walker (`Mmu`)**:
  - Supports `Bare` and `Sv39` modes (`satp.MODE`), 4 KiB pages, 2 MiB megapages, 1 GiB gigapages.
  - Enforces `V/R/W/X/U/G/A/D` bits, `sstatus.SUM`, `sstatus.MXR`, `mstatus.MPRV`/`MPP`, and raises exact Load/Store/Instruction Page Faults or Access Faults with exact `mtval`/`stval`.
  - Sets `A`/`D` bits on access (or raises page fault per RISC-V Sv39 spec — **Proposal**: set `A`/`D` bits in hardware-managed style as QEMU does by default, which is standard for `xv6-riscv` and `riscv-tests`!).
- **Inline SoftTLB**:
  - Direct-mapped array embedded in/pointed from `CpuState` (e.g., 1024 entries), each storing separate tags for `read_vpn`, `write_vpn`, `exec_vpn` and a precomputed `uintptr_t host_addend = host_ram_page_ptr - guest_vaddr_page`.
  - **MMIO & Code-Page Safety**: MMIO addresses never install a fast-path RAM tag (forcing the slow path). Physical pages containing compiled TBs either never install a `write_vpn` fast-path tag or clear it when a TB is compiled, guaranteeing self-modifying code / kernel code writes are caught on the slow path and invalidate stale TBs!
  - **ARM64 Fast Path (~8 instructions)**:
    1. Reject cross-page unaligned accesses to slow path.
    2. Compute `idx = (vaddr >> 12) & (TLB_SIZE - 1)` and `tag = vaddr & ~0xFFF`.
    3. Load `tlb[idx].{read,write}_tag`; compare with `tag`.
    4. On hit: load `addend`, perform direct `ldr`/`str` at `[vaddr, addend]`.
    5. On miss: branch out-of-line to slow-path stub calling `helper_load_slow` / `helper_store_slow`.
  - **Flush**: `sfence.vma` (full or selective by vaddr) and `satp` writes invalidate SoftTLB entries and the fast `vaddr → TB` lookup cache.

### 5.6 Verification, Debugging & Benchmarking Strategy

Testing deliberately uses the simplest, most effective language for each layer (C++ `gtest` for white-box internal tests; Python/`pytest` for black-box CLI, system, and benchmark orchestration):

1. **C++ Unit Tests (`gtest`)**: Decoder/RVC expansion, `IsaConfig` illegal-instruction enforcement, IR verifier/optimizer, linear-scan regalloc (including spilling), SoftTLB/Sv39 page walks, CLINT/PLIC/UART/VirtIO-blk state machines.
2. **IR vs. ARM64 JIT Differential Tests (`gtest` + Python)**: Run curated RISC-V instruction sequences (in-process C++ `gtest`) and compiled ELF programs / `riscv-tests` (Python runner) under both `IrInterpreter` (`--exec=ir-interp`) and `Arm64Backend` JIT (`--exec=jit`), asserting bit-identical `CpuState` (GPRs, PC, CSRs, traps) and exit results.
3. **Official `riscv-tests` Suite & Exclusion Policy (Python `pytest` runner, Builder-Review Call)**: Python test runner invoking `prism-rv` on `rv64ui-p-*`, `rv64ui-v-*`, `rv64um-p-*`, `rv64ua-p-*`, `rv64uc-p-*`, `rv64mi-p-*`, and `rv64si-p-*` (detecting pass/fail via HTIF `tohost` write and exit status, running in parallel across CPU cores).
   - **Pass/Skip Policy for Out-of-Scope Privilege Features**: Phase 1 adopts RISC-V spec-legal minimal behavior for non-`xv6` hardware units — read-only `misa` (so `ma_fetch` does not mutate `misa.C`), 0 hardware debug triggers via stubbed `tselect`/`tdata1` (so `breakpoint` skips cleanly), and non-enforcing `pmpcfg*`/`pmpaddr*` storage (keeping SoftTLB page-granular and fast without sub-4 KiB PMP checks). Any `rv64mi-p-*`/`rv64si-p-*` test specifically requiring hardware PMP enforcement, debug trigger watchpoints, or `mcountinhibit`/exact counter-overflow semantics (e.g., `pmp*`, `breakpoint` if not self-skipping, `instret_overflow`) is listed in an explicit, documented exclusion table in the Python test runner rather than silently ignored.
4. **Automated `xv6-riscv` Boot & `usertests` (Python `pytest` runner)**: Python script spawns `prism-rv` with piped stdin/stdout, waits for the `$ ` shell prompt, feeds `usertests\n`, streams/logs output, and asserts `ALL TESTS PASSED` within a configurable timeout.
5. **Performance Benchmarking (Python script)**: Runs `prism-rv --stats` and `qemu-system-riscv64` side-by-side on `xv6` boot, `usertests`, and compute microbenchmarks, parsing and tabulating wall time, emulated MIPS, TBs compiled, SoftTLB hit rate, direct chain hits, and indirect cache hits.

---

## 6. Proposed Directory Layout

```text
prism-rv/
├── .clang-format
├── CMakeLists.txt
├── vcpkg.json
├── src/
│   ├── main.cpp
│   ├── core/          # CpuState, IsaConfig, Csr, Trap, Machine, Stats
│   ├── frontend/      # RvcDecoder, DecodeTable, Translator, trans_rv{i,m,a}, trans_{zicsr,priv}
│   ├── ir/            # IrOp, IrBlock, IrBuilder, IrVerifier, IrPrinter, IrOptimizer, IrInterpreter
│   ├── jit/           # JitBackend, CodeCache, JitMemory, RegAlloc
│   │   └── arm64/     # Arm64Backend (asmjit::a64::Assembler), Trampoline
│   ├── mmu/           # Mmu (Sv39), SoftTlb, AddressSpace
│   ├── devices/       # Device, Clint, Plic, Uart16550, VirtioBlk
│   ├── loader/        # ElfLoader (elfio)
│   └── debug/         # Disassembler (capstone)
└── tests/
    ├── unit/          # C++ gtest unit tests per subsystem
    ├── diff/          # C++ gtest + Python IR-interpreter vs ARM64-JIT differential tests
    └── system/        # Python/pytest riscv-tests, xv6-riscv boot/usertests, and QEMU benchmarks
```

---

## 7. Left to the Builder

The following implementation details are intentionally left to the planning/implementation phase:
- Exact CMake target granularity and warning/sanitizer presets (`ASan`/`UBSan` profiles).
- Internal container/arena representation of `IrBlock` and `IrInst`.
- Exact heuristic choices in linear-scan spilling and SoftTLB table sizing (e.g., 1024 vs 2048 entries, tunable via constants).
- Exact CLI flag spelling and log formatting layout.
- Whether to build/vendor `riscv-tests` and `xv6-riscv` binaries via CMake helper scripts or point to local checkout paths via CLI/env vars (though note: should not check huge compiled binaries into git).
