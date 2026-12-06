# `prism-rv` Engineering Roadmap

This roadmap tracks the evolution of `prism-rv` from its Phase 1 single-hart `xv6-riscv` ARM64 JIT baseline into a high-performance, full-featured, multi-platform RISC-V JIT emulator.

Each phase is designed to be **independently testable**, deliver a **concrete engineering milestone**, and deepen a distinct pillar of emulator / JIT compiler engineering.

```mermaid
flowchart LR
    P1["Phase 1 ✅<br/>xv6-riscv Single-Hart<br/>ARM64 JIT Baseline"]
    P2["Phase 2 ✅<br/>JIT Performance &<br/>Page-Granular Invalidation"]
    P3A["Phase 3A ✅<br/>Full RV64F/D &<br/>RV64GC Floating-Point"]
    P3B["Phase 3B ✅<br/>GDB Remote Stub"]
    P4["Phase 4 ✅<br/>Multi-Hart SMP<br/>(xv6 CPUS=3 / MTTCG)"]
    P5["Phase 5 ✅<br/>Linux + BusyBox<br/>Full-System Boot"]
    P6["Phase 6 ✅<br/>Linux Host Port, SysV x86_64<br/>JIT Backend & Cross-Platform CI"]

    P1 --> P2
    P2 --> P3A
    P3A --> P3B
    P3B --> P4
    P3B --> P5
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

## Phase 2 — JIT Performance & Compiler Depth *(Completed ✅)*

**Why now:** Phase 1 profiling revealed `3,500+` full 64 MiB `CodeCache` flushes during `xv6` `usertests` (`3.05x` QEMU), redundant TLB/vaddr flushes on `sstatus.SIE` spinlock toggles and same-privilege traps/`sret`, and room for tighter ARM64 codegen.

- **Delivered:**
  1. **Page-Granular TB Invalidation (`TbCache::InvalidatePhysPage` + `AddressSpace::UnmarkCodePage`)**
     - Indexed compiled TBs per 4 KiB physical page (including `0x...FFE` straddle TBs on both pages) and tracked reverse `incoming_patches_` so SMC / VirtIO DMA writes unchain and evict only TBs on the modified physical page without flushing `CodeCache`.
  2. **ARM64 Immediate Folding, `RegAlloc` Constant Elision & `LiveNzcv` Branch Reuse**
     - Folded 12-bit/shifted/negated `ADD`/`SUB`/`ADD_W`/`SUB_W`, immediate shifts, ARM64 logical bitmask immediates (`AND`/`OR`/`XOR`), `cmp`/`cmn`/`cbz`/`cbnz`, and reused live NZCV flags across `SET_COND -> WRITE_GPR -> BRANCH_COND` (`slti + bne` → direct `b.lt`).
     - Added `elided_temps` support in `RegAlloc` so folded `CONST_I64` temps consume zero registers or spill slots.
  3. **Hot-Path Micro-Optimizations & Precise Context Flushing**
     - Pinned `x21` to `tlb_ptr` (with static all-invalid fallback table when null), switched `exec_budget` (`x20`) to signed `int64_t` for lazy `instret` delta accounting on exit (single `subs x20, x20, #n` per TB exit), deferred `pc`/`next_pc` stores out of the `JumpCache` hit path, gated inline counters behind `--inline-stats`, and avoided TLB/vaddr flushes when only `sstatus.SIE`/`MIE` toggles or on same-privilege trap/`sret`.
  4. **`SifiveTest` (`0x100000`) & Freestanding Compute Microbenchmark**
     - Added QEMU `virt`-compatible `SifiveTest` poweroff MMIO device and freestanding RV64IMAC compute benchmark (`compute_bench.c`: sieve + 64×64 matmul + CRC32 + indirect dispatch) in `tests/system/benchmark_qemu.py --workload compute`.
- **Verified Results (Apple Silicon ARM64, vs. `qemu-system-riscv64` TCG):**
  - C++ `gtest` unit (100/100) + IR-vs-JIT differential tests (12/12): **100% pass** (zero warnings, zero `clang-format` violations, zero C++ exceptions in `src/`).
  - Official `riscv-tests` (all 7 ISA suites, `jit` + `ir-interp`): **335 / 335 pass** in **1.49 s**.
  - Freestanding `compute_bench` (4.16B guest insns, bit-identical checksum `0xb62420b1bf3befe7`): **1.02 s (`4,092 MIPS`)** vs. QEMU **1.56 s (`2,672 MIPS`)** — **153.2% of QEMU TCG (`0.65x` wall time)**, `0` flushes.
  - `xv6-riscv` `usertests -q` (29.4B guest insns): **15.16 s (`1,938 MIPS`)** vs. QEMU **43.84 s** — **`0.35x` wall time (2.89× faster than QEMU)**, `0` `CodeCache` flushes (down from `3,534`).
  - Full `xv6-riscv` `usertests` (84.1B guest insns, `ALL TESTS PASSED`): **54.32 s (`1,549 MIPS`)** vs. QEMU **147.86 s** — **`0.37x` wall time (2.72× faster than QEMU; 8.1× speedup over Phase 1's 440.1 s)**, `0` `CodeCache` flushes.

---

## Phase 3A — Full `RV64GC` (`RV64F` + `RV64D` + `RV64C` Floating-Point) *(Completed ✅)*

- **Delivered:**
  1. **Unified `vcpkg` Overlay Port (`berkeley-softfloat-riscv`)**: Packages `ucb-bar/berkeley-softfloat-3` (`source/RISCV/specialize.h` for canonical NaNs, after-rounding tininess, and RISC-V saturation, with `THREAD_LOCAL=__thread`) as a local `vcpkg` overlay port linked `PRIVATE` to `prism_runtime`.
  2. **Architectural FP State & `mstatus.FS`/`SD`**: Added `fpr[32]` and `fcsr` to `CpuState`, `fflags`/`frm`/`fcsr` CSRs gated by `IsaExt::F` and `mstatus.FS != Off`, writable `mstatus.FS`/`sstatus.FS` + derived read-only `SD`, and `TbKey::flags` specialization (`fs_state` + `frm_invalid`) for zero-overhead `FS == Dirty` steady-state execution and compile-time `FS == Off` / invalid-`rm` trapping without flushing `SoftTlb`.
  3. **Complete 66-Op Decoder, IR, & Hybrid ARM64 Lowering**: Added `kRvfTable` (30 ops), `kRvdTable` (32 ops), RV64C FP (`C.FLD`/`C.FSD`/`C.FLDSP`/`C.FSDSP` gated by `C+D`), flat IR `READ_FPR`/`WRITE_FPR` with `IrOptimizer` FPR coalescing (`f0..f31`), single-instruction ARM64 lowering for loads/stores/`FMV.*`/`FSGNJ*` (branchless NaN-unboxing on `.S`), and 5 SoftFloat-3 C-ABI helpers (`fp_arith`, `fp_fma`, `fp_cmp`, `fp_cvt`, `fp_mark_dirty`). Upgraded default `--isa` to `rv64gc_zicntr_sstc`.
- **Verified Results:**
  - C++ `gtest` unit + IR-vs-JIT differential tests (with `fpr[32]`/`fcsr`/`mstatus` parity): **100% pass** (zero warnings, zero `clang-format` violations, zero C++ exceptions in `src/`, zero `std::vector<bool>` in Phase 3A code).
  - Official `riscv-tests` (all 11 ISA suites including `rv64uf-p/v-*` and `rv64ud-p/v-*`, `jit` + `ir-interp`): **427 / 427 pass** in **2.65 s**.
  - Upstream MIT `xv6-riscv` (`CPUS=1`) under new default `rv64gc_zicntr_sstc`: boot + `usertests -q` 100% pass with zero regressions.

---

## Phase 3B — GDB Remote Serial Protocol Stub *(Completed ✅)*

**Why here:** Equips the emulator with an interactive kernel debugger *before* tackling multi-hart SMP and Linux kernel bring-up.

- **Delivered:**
  1. **Pure RSP Codec & TCP Server (`src/debug/gdb_rsp.{hpp,cpp}`, `src/debug/gdb_target.hpp`, `src/debug/gdb_stub.{hpp,cpp}`)**: Exception-free `$...#xx` framing, binary escaping, incremental `RspParser` (`Ctrl-C` `0x03`, ACK/NACK, bad checksums), `QStartNoAckMode`, `qSupported`, `qXfer:features:read` serving dynamic `IsaConfig`-driven `target.xml` + `riscv-64bit-{cpu,fpu,virtual,csr}.xml`, and POSIX TCP server (`--gdb <port|host:port>`, default pause-at-entry, optional `--gdb-nowait`, `SO_NOSIGPIPE`, reconnect support).
  2. **Side-Effect-Free Debug MMU & CSR Views**: Added `Mmu::TranslateDebug`/`DebugRead`/`DebugWrite` (Sv39 page walk bypassing `R/W/X/U/SUM` without mutating PTE `A`/`D` bits, polluting `SoftTlb`, or setting `cpu.trap_pending`; atomic cross-page writes with code-page SMC invalidation) and `CsrBank::DebugRead`/`DebugWrite` (bypassing privilege and `FS == Off` gates).
  3. **Zero-Overhead Breakpoints, Step-Over, & `WFI` Wakeup**: Implemented virtual PC breakpoint table (`Z0`/`Z1`) + `Translator::TranslateBlock` TB truncation + zero-bypass JIT invariant (breakpoint-target TBs are never cached/chained while non-breakpoint TBs retain full JIT speed), `IrInterpreter` single-step / breakpoint step-over, and `WFI` socket multiplexing for instant `Ctrl-C` interrupts.
- **Verified Results:**
  - C++ `gtest` unit + in-process loopback `Machine` tests (`jit` + `ir-interp`): **100% pass** (0 warnings, `clang-format` clean, 0 C++ exceptions in `src/`).
  - Official `riscv-tests`: **427 / 427 pass** with zero regressions.
  - Real `riscv64-elf-gdb` end-to-end test (`tests/system/test_gdb_stub.py`) against `xv6-riscv` (`--exec jit`): connects at `0x80000000`, hits breakpoints in `main`, `scheduler` (Sv39 active), and `syscall`, verifies `bt`, `x/4i $pc`, `info registers`, `$fcsr`/`$ft0`, `stepi`, and `detach` -> clean boot to `$ ` in **0.43 s**.

---

## Phase 4 — Multi-Hart SMP (`--smp <N>`, `xv6` `CPUS=3`) *(Completed ✅)*

**Why here:** Multi-threaded JIT emulation is one of the deepest systems challenges in emulator engineering; building it on top of Phase 2's page-granular invalidation and Phase 3's GDB stub makes concurrency bugs tractable.

- **Delivered:**
  1. **Per-Hart Isolated Execution & Independent JIT Caches (`--smp <N>`, `1..8`, default `1`)**
     - Refactored `Machine` around per-hart `Machine::Hart` instances owning cache-line-aligned `CpuState` (`mhartid = h`, `a0 = h`), `CsrBank`, `SoftTlb`, `Mmu`, `Translator`, `RuntimeEnv`, `ExecStats`, and `JitState` (`16 MiB` `CodeCache` per hart under SMP, `64 MiB` on `--smp 1`), matching macOS Apple Silicon's per-thread `MAP_JIT` W^X with zero global JIT compilation locks and zero `--smp 1` overhead.
  2. **Native ARM64 `dmb ish` Fences & Host Hardware `RV64A` Atomics**
     - Added `IrOp::FENCE` across IR, verifier, printer, optimizer, interpreter (`seq_cst`), and `Arm64Backend` (emitting native ARM64 `dmb ish` = `0xD5033BBF`).
     - Upgraded `HelperAmo` to host C++20 `std::atomic_ref<uint32_t/uint64_t>` LSE atomics (`swpal`/`ldaddal`/CAS) and `HelperLr`/`HelperSc` to QEMU MTTCG-style atomic load + hardware `compare_exchange_strong` on guest DRAM, plus atomic CAS `Mmu::CommitAdUpdate` for concurrent Sv39 page-table walks.
  3. **Thread-Safe Multi-Hart Peripherals, `WFI`/IPI Wakeups, & Dekker SMC Coherence**
     - Upgraded `Clint` (`kMaxHarts = 8`, independent `msip[h]`/`mtimecmp[h]`, monotonic `AdvanceTo`, IPI wake callback), `Plic` (`16` contexts `2h`/`2h+1`, lock-free atomic pending lines, IRQ wake callback), and mutex-guarded `Uart16550` / `VirtioBlk` with strict lock ordering (`Device::mu_` -> `Plic::mu_`).
     - Implemented atomic per-page hart bitmasks in `AddressSpace` + wait-free Dekker remote `SoftTlbEntry::write_tag` shootdown (`MarkCodePage` ordered before `TranslateBlock`) + per-hart SMC invalidation queues drained on each hart's own thread.
- **Verified Results:**
  - C++ `gtest` unit + SMP integration tests (4-hart `amoadd`/`amoswap` spinlock/`lr`+`sc` contention in `JIT` & `IR_INTERP`, 3-hart CLINT IPI `WFI` wakeups, live cross-hart SMC without `fence.i`, atomic PTE A/D stress, multi-hart CLINT/PLIC): **100% pass** (0 warnings, `clang-format` clean, 0 C++ exceptions in `src/`).
  - Official `riscv-tests`: **427 / 427 pass**; GDB stub regression (`tests/system/test_gdb_stub.py`, `--smp 1`): **pass**.
  - Unmodified upstream `xv6-riscv` with **`--smp 3`** (`tests/system/test_xv6_smp.py`): boots all 3 harts (`hart 0`, `hart 1 starting`, `hart 2 starting`), passes **`usertests -q` twice back-to-back AND full `usertests` (`ALL TESTS PASSED`)** in **75.2 s** total with zero deadlocks, panics, or `CodeCache` flush storms.
  - Head-to-head SMP benchmark on Apple Silicon (`prism-rv --smp 3` vs. `qemu-system-riscv64 -smp 3` MTTCG, via `tests/system/benchmark_qemu.py --smp 3`):
    - `xv6-riscv` `usertests -q` (`31.5B` guest insns): **14.13 s (`2,233 MIPS`)** vs. QEMU **42.82 s** — **`0.33x` wall time (3.03× faster than QEMU MTTCG)**, `0` `CodeCache` flushes.
    - Full `xv6-riscv` `usertests` (`85.8B` guest insns): **45.24 s (`1,898 MIPS`)** vs. QEMU **145.62 s** — **`0.31x` wall time (3.22× faster than QEMU MTTCG)**, `0` `CodeCache` flushes (`14,310` page invalidations).

---

## Phase 5 — Full Linux + BusyBox Boot *(Completed ✅)*

**Why here:** Combines `RV64GC`, high-speed JIT, GDB debugging, and SMP into booting a real production OS kernel (`OpenSBI v1.8.1` + upstream `Linux 6.12.120 LTS` + `BusyBox 1.37.0` + ext4 `VirtIO-blk`).

- **Delivered:**
  1. **Zero-Dependency FDT v17 Binary Generator (`src/loader/fdt_builder.{hpp,cpp}`)**
     - Implemented `FdtBuilder` (FDT v17 big-endian header, structure/string blocks, 4-byte alignment) and `BuildVirtFdt` emitting a complete QEMU `virt`-compatible DTB (`/cpus` with `riscv,isa` & `mmu-type = "riscv,sv39"`, `/memory`, `/chosen` with `bootargs` and optional `linux,initrd-{start,end}`, `/soc` with `clint`, `plic` across `2 * N` contexts, `ns16550a` UART0, conditional `virtio,mmio` block slot, and `sifive,test0` + `syscon-poweroff` / `syscon-reboot`). Validated against host `dtc` with zero warnings for `--smp 1` and `--smp 3`.
  2. **OpenSBI `fw_dynamic` v2 / `fw_jump` & Raw Linux Image Loader (`src/loader/boot_loader.{hpp,cpp}`)**
     - Added firmware-mode boot orchestration (`--bios`, `--kernel`, `--initrd`, `--cmdline`, `--dtb-dump`): loads OpenSBI at `0x8000_0000`, raw Linux `Image` at `0x8020_0000` (2 MiB aligned), optional `initramfs` after the kernel (4 KiB aligned), generated DTB (2 MiB aligned), and a 48-byte `FwDynamicInfo` v2 struct (`a0 = hartid`, `a1 = dtb_paddr`, `a2 = fw_dynamic_info_paddr`) with strict overlap/bounds checks.
  3. **Linux Driver & Architectural Bring-Up Hardening**
     - `Uart16550`: Added `MCR_LOOP` loopback mode and `MSR` reflection for Linux `serial8250` autoconfig probing.
     - `VirtioBlk`: Reported `DeviceID == 0` when no disk image is attached (VirtIO 1.2 §4.2.2) and advertised `VIRTIO_BLK_F_FLUSH` (bit 9) for ext4 barriers.
     - `Clint`: Added 10 MHz host monotonic wall-clock mode (`EnableWallClock`) in firmware mode so Linux `HZ`, `udelay`, and RCU grace periods match DTB `timebase-frequency` without timer-interrupt storms.
     - `CsrBank` / `HelperCsr`: Fixed RISC-V Privileged Spec §3.1.9 `mip`/`sip` `CSRRS`/`CSRRC` read-modify-write semantics (`SoftwareMip()`) so M-mode OpenSBI IPI delivery (`csrsi mip, MIP_SSIP`) never latches an active external PLIC `SEIP` line into software `mip`.
     - Raised SMP per-hart `CodeCache` (`kSmpCodeCacheBytes`) from `16 MiB` to `32 MiB` to accommodate Linux + BusyBox working sets cleanly.
  4. **Linux & JIT Hot-Path Performance Optimization**
     - 4-Bank `SoftTlb` (`USER`, `SUPERVISOR`, `SUPERVISOR_SUM`, `MACHINE`) and 3-Bank `TbCache` (`U`/`S`/`M` vaddr + `JumpCache`): zero TLB flushes and zero `JumpCache`/vaddr flushes on `ecall`, `sret`, `mret`, and `sstatus.SUM` (`copy_to_user`) toggles.
     - Zero-allocation per-hart compiler pipeline (`IrOptScratch`, 32-bit dirty/cached GPR/FPR bitmasks in `IrOptimizer`, reusable `RegAllocScratch`, soft-reset `asmjit::CodeHolder`, lazy branch-target-only labels, embedded `TbKey` + flat open-addressed `phys_table_`/`patch_owner_table_`, and deferred same-page chaining at `hits >= 2`).
     - **PC-Relative (`CF_PCREL`-style) User-Mode Sv39 TBs (`CpuState::pc_page_base` + `IrOp::READ_PC_PAGE_BASE`)**: Compiles shared ASLR user-space physical pages once and reuses both machine code and same-page direct chains across distinct ASLR virtual addresses with zero per-hop `pc_page_base` writes on same-page chains and inline `JumpCache` dispatch on cross-page direct exits.
- **Verified Results (Apple Silicon ARM64):**
  - C++ `gtest` unit + differential tests (including `dtc`-validated FDT v17, `FwDynamicInfo` v2 boot loader, UART loopback, VirtIO-blk flush/unattached, CLINT wall-clock, `mip` RMW `SEIP` regression, 4-bank `SoftTlb`, 3-bank `TbCache`, and PC-relative ASLR TB relocation/chaining): **100% pass** (0 warnings, `clang-format` clean, 0 C++ exceptions in `src/`).
  - Official `riscv-tests`: **427 / 427 pass**; GDB stub regression (`test_gdb_stub.py`): **pass**; `xv6-riscv --smp 3` (`test_xv6_smp.py`): **pass**.
  - Upstream OpenSBI v1.8.1 + Linux 6.12.120 LTS + BusyBox 1.37.0 + ext4 `VirtIO-blk` (`tests/system/test_linux_boot.py`, both `--smp 1` and `--smp 3`): boots to `# `, verifies `uname -a`, exact `/proc/cpuinfo` CPU count (`1` / `3`), `/dev/vda`, `e2fsck -fn` + ext4 read/write/unmount persistence loops (50 consecutive SMP ext4 cycles stress-tested with zero stalls/panics), and clean `poweroff -f` (`exit_code == 0`).
  - Head-to-head Linux benchmarks vs. `qemu-system-riscv64` 11.1.4 TCG (Apple Silicon):
    - Cold boot to `# ` (`--smp 1`): `prism-rv` **0.601–0.624 s** (down from `0.981 s`, `1.6×` faster) vs. QEMU **0.605–0.621 s**.
    - Cold boot to `# ` (`--smp 3`): `prism-rv` **0.765–0.780 s** (down from `1.267 s`, `1.65×` faster, `0` `CodeCache` flushes) vs. QEMU **0.620–0.623 s**.
    - `200× /bin/true` (`fork+exec`, `--smp 1`): `prism-rv` **0.326–0.339 s** (down from `0.484 s`) vs. QEMU **0.340–0.342 s** (**beats QEMU**).
    - `10× e2fsck + mount + umount` (`--smp 1`, ASLR ON): `prism-rv` **0.366–0.378 s** (down from `1.485 s` baseline and `0.683 s` pre-pcrel — **`4.0×` faster than baseline, `1.87×` faster than pre-pcrel**, `tbs_compiled` cut from `~143k` to `85.9k`) vs. QEMU **0.340 s**.
    - `sha256sum 64 MiB` (`--smp 1`, TLB misses reduced **82%** from `8.39M` to `1.52M`): `prism-rv` **1.260–1.381 s** vs. QEMU **1.021–1.211 s**.

---

## Phase 6 — Linux Host Port, SysV `x86_64` JIT Backend & Cross-Platform CI *(Completed ✅)*

**Why here:** Validates the platform-independent JIT architecture end-to-end across host operating systems (`macOS` + `Linux`) and host ISAs (`ARM64` + SysV `x86_64`), backed by automated multi-platform CI.

- **Delivered:**
  1. **Cross-Platform JIT Runtime & Linux Host Port**
     - Split `JitMemory` into dual-view (`ExecBase()` / `WritableBase()`) macOS `MAP_JIT` (`src/jit/jit_memory_macos.cpp`) and Linux `memfd_create` (`src/jit/jit_memory_linux.cpp`), with variable-length unaligned `CodeCache::PatchBytes` / `PatchBackup` and `UnpatchDirectJump`.
     - Abstracted `JitTrampoline` and `jit_target` (`GetSharedHostTrampoline()`, `CreateHostJitBackend()`, `HostHasJitBackend()`, `Disassembler::DisassembleHost()`) so `JitExecutionEngine` and `Machine` remain completely host-ISA-agnostic.
     - Upgraded `TargetRegInfo` & `RegAlloc` with per-op fixed-register / two-address coalescing / clobber / `early_clobber_dst` constraints, half-open intervals, dead-destination omission, `MakeX86_64TargetRegInfo()`, and cold `MemSlowStub` live caller-saved register bitmasks; added `fp`/`rbp`-anchored dynamic spill frames up to `32 KiB`.
  2. **SysV `x86_64` Host JIT Backend (`src/jit/x86_64/`)**
     - Implemented `X86_64Trampoline` (`r12` = `CpuState*`, `r13` = signed `exec_budget`, `r14` = non-null `tlb_ptr` with static invalid fallback, `rbp`-anchored `512 B` default / `<= 32 KiB` dynamic spill frames, SysV 16-byte stack alignment).
     - Implemented modular `X86_64Backend` (`x86_64_folding.cpp`, `x86_64_lower.cpp`, `x86_64_stubs.cpp`, `x86_64_backend.cpp`) with full parity to `Arm64Backend`: signed-imm32 & shift immediate folding, fail-safe `LiveFlags` (`EFLAGS`) reuse, two-address non-aliasing lowering, exact RISC-V `DIV*`/`REM*`/`MUL_H*` without `#DE`, inline SoftTLB fast path + cold `MemSlowStub` live `RAX..R9` preservation (`RAX` staging in `r10`), forced 5-byte `0xE9 rel32` direct chaining (`PatchDirectJump`), inline 2048-entry `JumpCache` indirect chaining, `mfence`, and `#ifndef NDEBUG` `r14` invariant verification.
  3. **Cross-Platform Test Suite & GitHub Actions CI (`.github/workflows/ci.yml`)**
     - Generalized `prism_diff_tests` (15 IR-vs-JIT differential suites) and `ChainingTest` (15 `TbCache`/chaining/SMC suites) across ARM64 and `x86_64`, plus dedicated `x86_64` trampoline, cold `MemSlowStub`, spilled SoftTLB, `mfence`, and dynamic spill-frame tests.
     - Added GitHub Actions CI covering `Format (clang-format)`, `macOS ARM64` (Release + Debug + ASan/UBSan), `Linux ARM64` (GCC Release/Debug + Clang ASan/UBSan on `ubuntu-26.04-arm`), and `Linux x86_64` (GCC Release/Debug + Clang ASan/UBSan on `ubuntu-26.04`).
- **Verified Results:**
  - **macOS ARM64 (`macos-15` + local Apple Silicon):** Release / Debug / ASan+UBSan CTest **226 / 226 pass**; 430 / 430 fast system tests (`riscv-tests` 427 + GDB stub + Linux 6.12 `--smp 1`/`--smp 3`) pass in **3.9 s**.
  - **Linux ARM64 (`ubuntu-26.04-arm` CI + native ext4 VM):** GCC Release / Debug + Clang ASan/UBSan CTest **226 / 226 pass** (0 GCC 15 warnings); 430 / 430 fast system tests + `test_xv6_smp.py` (`--smp 3`) pass.
  - **Linux `x86_64` (`ubuntu-26.04` native CI):** GCC Release / Debug (`#ifndef NDEBUG`) + Clang ASan/UBSan CTest **216 / 216 pass** (including all 15/15 `prism_diff_tests`, 15/15 `ChainingTest`, 4-hart SMP, GDB stub, and all dedicated `x86_64` runtime tests).
