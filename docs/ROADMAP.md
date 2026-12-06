# `prism-rv` Engineering Roadmap

This roadmap tracks the evolution of `prism-rv` from its Phase 1 single-hart `xv6-riscv` ARM64 JIT baseline into a high-performance, full-featured, multi-platform RISC-V JIT emulator.

Each phase is designed to be **independently testable**, deliver a **concrete engineering milestone**, and deepen a distinct pillar of emulator / JIT compiler engineering.

```mermaid
flowchart LR
    P1["Phase 1 ✅<br/>xv6-riscv Single-Hart<br/>ARM64 JIT Baseline"]
    P2["Phase 2<br/>JIT Performance &<br/>Page-Granular Invalidation"]
    P3["Phase 3<br/>Full RV64GC (F/D) &<br/>GDB Remote Stub"]
    P4["Phase 4<br/>Multi-Hart SMP<br/>(xv6 CPUS=3 / MTTCG)"]
    P5["Phase 5<br/>Linux + BusyBox<br/>Full-System Boot"]
    P6["Phase 6<br/>x86_64 Backend, Linux Host<br/>& Zbb/RVV Extensions"]

    P1 --> P2
    P2 --> P3
    P3 --> P4
    P3 --> P5
    P4 --> P5
    P2 --> P6
```

---

## Phase 1 — Foundation: Single-Hart `xv6-riscv` on ARM64 JIT *(Completed ✅)*

- **Scope:** macOS Apple Silicon (ARM64), single-hart `RV64IMAC + Zicsr + Zifencei + Zicntr + Sstc`, Sv39 MMU, QEMU `virt` devices (`CLINT`, `PLIC`, `UART16550`, `VirtIO-MMIO v2`).
- **JIT Architecture:** Modular RVC + declarative 32-bit decode tables → ~39-op flat TCG-style IR → intra-TB optimizer + verifier + reference `IrInterpreter` → target-agnostic linear-scan `RegAlloc` → `Arm64Backend` (`asmjit::a64::Assembler`) → `MAP_JIT` `CodeCache` + inline SoftTLB + direct/indirect block chaining.
- **Verified Results:**
  - C++ `gtest` unit + IR-vs-JIT differential tests: **100% pass** (zero warnings, zero C++ exceptions in `src/`).
  - Official `riscv-tests` (all 7 ISA suites, `jit` + `ir-interp`): **335 / 335 pass** in ~1.4 s.
  - Upstream MIT `xv6-riscv` (`CPUS=1`): boots to `$ ` in **0.31 s** (`~1,365 MIPS`, `99.65%` SoftTLB hit rate), passes `usertests -q` in **65 s** (`453 MIPS`, **~1.5x** `qemu-system-riscv64`), and passes full `usertests` (`ALL TESTS PASSED`, `191 MIPS`, `3.05x` QEMU).

---

## Phase 2 — JIT Performance & Compiler Depth *(Recommended Next)*

**Why now:** Phase 1 profiling revealed the single biggest performance gap on full `xv6` `usertests` (`3.05x` QEMU): `3,500+` full 64 MiB `CodeCache` flushes triggered by `xv6` `fork`/`exec` code-page reuse, plus room for tighter ARM64 instruction selection. Solving this next speeds up every downstream test suite (Phase 3–5).

- **Learning Focus:** Real-world DBT performance engineering, page-granular code invalidation, instruction fusion, and microbenchmarking.
- **Key Deliverables:**
  1. **Page-Granular TB Invalidation (`tb_invalidate_phys_page`)**
     - Track compiled TBs per 4 KiB physical page + incoming patched direct-chain edges so guest writes / VirtIO DMA into a code page unchain and invalidate **only** TBs on that physical page instead of resetting the entire `CodeCache`.
  2. **IR & ARM64 Lowering Optimizations**
     - Fuse `SetCond + BranchCond` into direct ARM64 `cmp + b.cond` (eliminating intermediate `cset` materialization).
     - Fold immediate operands in ALU (`ADDI`/`ANDI`/`ORI`/`SLLI`…) and base+offset addressing in SoftTLB/load-store lowering.
     - Keep hottest guest GPRs live longer within TBs and reduce redundant `CpuState` reloads across non-trapping ops.
  3. **Compute Microbenchmarks & Continuous Tracking**
     - Add CoreMark / Dhrystone guest ELF benchmarks alongside `xv6` `usertests` in `tests/system/benchmark_qemu.py`.
  4. *(Optional Stretch)* **Hot-Loop Trace / Superblock Formation**
     - Profile TB execution counts and recompile hot loops as multi-block superblocks with cross-block register allocation.
- **Exit Criteria:**
  - Full `xv6` `usertests` wall time reduced from `3.05x` to **≤ 1.6x** of `qemu-system-riscv64` (and `CodeCache` full flushes near 0 during `usertests`).
  - CoreMark throughput reaches **≥ 60–80%** of `qemu-system-riscv64` TCG.
  - `riscv-tests` remains **335 / 335** with zero IR-vs-JIT divergence.

---

## Phase 3 — Full `RV64GC` (`F`/`D` Floating-Point) & GDB Remote Stub

**Why here:** Stress-tests `prism-rv`'s modular ISA extensibility (`IsaConfig`, decode tables, per-extension translators, CSR registry), completes `RV64GC` required for Linux userland, and equips the emulator with an interactive kernel debugger *before* tackling SMP and Linux.

- **Learning Focus:** IEEE-754 semantics (NaN-boxing, dynamic rounding `frm`, accrued exceptions `fflags`), ARM64 FP/NEON codegen, and the GDB Remote Serial Protocol (RSP).
- **Key Deliverables:**
  1. **RV64F & RV64D Extensions**
     - Add `double/uint64_t fpr[32]` and `fcsr` (`frm`/`fflags`) to `CpuState`, plus `mstatus.FS` (`Off`/`Initial`/`Clean`/`Dirty`) state tracking and illegal-instruction gating when `FS == Off`.
     - Add `kRvfTable` / `kRvdTable` + `trans_rvf.cpp` / `trans_rvd.cpp` + FP IR ops (lowering common ops directly to ARM64 FP instructions via `asmjit::a64::Assembler` and delegating tricky rounding/classification corners to helpers first).
  2. **GDB Remote Serial Protocol Stub (`--gdb <port>`)**
     - TCP RSP server supporting `riscv64-elf-gdb` / `gdb-multiarch` / `lldb`: register read/write (XML target description for RV64GC + CSRs), guest virtual/physical memory inspection, software breakpoints (TB split at breakpoint PC), single-stepping (`max_tb_insns = 1`), and `Ctrl-C` halt.
- **Exit Criteria:**
  - Official `rv64uf-p-*`, `rv64uf-v-*`, `rv64ud-p-*`, `rv64ud-v-*` pass in both `jit` and `ir-interp`.
  - Attach GDB to a running `xv6-riscv` kernel, set a breakpoint in `syscall()` / `scheduler()`, inspect backtrace and registers, single-step, and continue cleanly.

---

## Phase 4 — Multi-Hart SMP (`xv6` `CPUS=3`, QEMU MTTCG Model)

**Why here:** Multi-threaded JIT emulation is one of the deepest systems challenges in emulator engineering; building it on top of Phase 2's page-granular invalidation and Phase 3's GDB stub makes concurrency bugs tractable.

- **Learning Focus:** Memory consistency models (RVWMO → ARM64), native atomic lowering, and thread-safe JIT code caches.
- **Key Deliverables:**
  1. **Per-Hart Execution Threads (`--smp <N>`)**
     - Dedicated host thread, `CpuState`, `SoftTlb`, and `JumpCache` per hart.
     - Multi-hart `CLINT` (`msip[h]`, `mtimecmp[h]`) and `PLIC` (M/S contexts `2h` and `2h+1`), plus cross-hart IPI wakeups out of `WFI`.
  2. **Native ARM64 Atomic Lowering for `RV64A` & `FENCE`**
     - Lower `LR`/`SC` and `AMO` operations to host ARM64 `ldaxr`/`stlxr` and LSE atomics (`ldaddal`, `swpal`, etc.) with `dmb ish` for `fence`, replacing single-hart software reservations.
  3. **Thread-Safe `CodeCache` & Patching**
     - Synchronized TB compilation + atomic 32-bit `B` instruction patching (concurrently safe on ARM64) + safe-point/RCU reclamation when invalidating or resetting code pages.
- **Exit Criteria:**
  - Boot unmodified `xv6-riscv` with default **`CPUS=3`** and pass full `usertests` across repeated back-to-back runs without deadlocks, corruption, or crashes.

---

## Phase 5 — Full Linux + BusyBox Boot

**Why here:** Combines `RV64GC`, high-speed JIT, GDB debugging, and SMP into booting a real production OS kernel.

- **Learning Focus:** RISC-V boot ABI, Flattened Device Tree (FDT/DTB), OpenSBI firmware handoff, and Linux kernel driver expectations.
- **Key Deliverables:**
  1. **FDT / Device Tree Generator**
     - Programmatically emit a valid `virt`-compatible DTB describing harts, ISA strings, RAM, CLINT, PLIC, UART0, VirtIO-MMIO, and `chosen` bootargs (passed via `a0 = hartid`, `a1 = dtb_addr`).
  2. **OpenSBI + Linux Kernel Boot Flow**
     - Support `--bios fw_jump.bin` + `--kernel Image` + `--initrd` / rootfs `--drive`, plus `sifive_test` (`0x100000`) poweroff/reboot MMIO device for clean shutdown.
  3. **Linux Kernel Compatibility Gaps**
     - Address any remaining CSR, Sv39/Sv48, `VirtioBlk` multi-request, or interrupt edge cases surfaced by Linux bring-up.
- **Exit Criteria:**
  - Boot upstream RISC-V Linux + BusyBox to an interactive `# ` shell, run standard commands (`uname -a`, `cat /proc/cpuinfo`, `ls`, file I/O on ext4 `VirtioBlk`), and exit cleanly via `poweroff`.

---

## Phase 6 — Cross-Platform Portability & Modern RISC-V Extensions

**Why here:** Validates the platform-independent architecture end-to-end across host architectures, host OSes, and modern RISC-V ISA extensions.

- **Key Deliverables:**
  1. **x86_64 Host JIT Backend (`src/jit/x86_64/`) & Linux Host Port**
     - Implement `X86_64Backend` using `asmjit::x86::Assembler` + existing target-agnostic `RegAlloc` + `jit_memory_linux.cpp` (`mmap` + `mprotect` + `__builtin___clear_cache`).
     - Add GitHub Actions CI covering macOS ARM64 and Linux x86_64/ARM64.
  2. **Modern RISC-V Extensions**
     - Bit-manipulation (`Zba`/`Zbb`/`Zbc`/`Zbs`) lowered to native ARM64/x86_64 bit ops.
     - *(Long-term)* RISC-V Vector (`RVV 1.0`) starting via `CallHelper` and progressively lowering hot vector ops to ARM64 NEON / x86 AVX2.
