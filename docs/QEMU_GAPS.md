# Gaps vs. QEMU (`qemu-system-riscv64`)

Living gap tracker comparing `prism-rv` against `qemu-system-riscv64` across performance, ISA/architecture, devices/platform, and host verification. Updated in place as gaps are closed.

---

## 1. Performance Gaps

**Reference Snapshot:** `af6f1ce` (2026-12-07, macOS Apple Silicon ARM64, `Release` `-O2`, `--isa rv64gc_zicntr_sstc`, `--console uart --net none`) vs. `qemu-system-riscv64 11.1.4` (TCG / MTTCG) on OpenSBI + Linux 6.12.120 LTS + BusyBox 1.37.0 + ext4 `VirtIO-blk` (`256 MiB` RAM, 3-run median via `scripts/bench-qemu.sh`).

**Open Apple Silicon ARM64 performance gaps vs. QEMU 11.1.4:** **None** (all 5 Linux workloads + `xv6` + `compute_bench` are at parity or faster).

### Recently Closed Performance Gaps

- **P1 (`--smp 3` Linux cold boot, `1.25×` → `1.01×`, Closed):**
  - `SmpCoordinator::HandleWfiIdle` honors each hart's own pending `MTIP`/`Sstc` `STIP` deadline instead of sleeping a flat `2 ms` when sibling harts are active (`f23e767`).
  - `--smp > 1` shares a `64 MiB` `CodeCache` and physical TB pool (`SharedTbStore`) with lock-free parallel `CompileToBuffer`, hart-private 3-bank `LocalVaddrCache`, atomic `SAME_PAGE` direct chaining (ARM64 `B` & 4-byte-aligned `x86_64` `jmp+1` `disp32`), lock-free unchainable-edge filtering, and a deadlock-free safepoint flush barrier (`6471c5c`..`af6f1ce`). `boot3 --stats` dropped `tbs_compiled` from `139,439` → **`71,443`** (**−48.8%**, matching `--smp 1`'s `71,334`).

### At Parity / Ahead (Regression Guardrails)

| Workload | `prism-rv` | `QEMU 11.1.4` | Ratio (`prism/qemu`) |
|---|---:|---:|---:|
| `compute_bench` (4.16B insns) | **1.000 s** (4,161 MIPS) | 1.483 s (2,805 MIPS) | **0.67×** (1.48× faster) |
| `xv6` `usertests -q` (`--smp 1`) | **14.740 s** (1,994 MIPS) | 43.805 s | **0.34×** (2.97× faster) |
| `xv6` `usertests -q` (`--smp 3`) | **13.879 s** (2,287 MIPS) | 42.881 s | **0.32×** (3.09× faster) |
| `sha256sum 64 MiB` (`--smp 1`) | **0.795 s** (0.775–0.799 s) | 1.093 s (1.081–1.097 s) | **0.73×** (1.37× faster) |
| `10× e2fsck + mount + umount` (`--smp 1`) | **0.379 s** (0.344–0.385 s) | 0.386 s (0.363–0.394 s) | **0.98×** (1.02× faster) |
| `200× /bin/true` (`--smp 1`) | **0.399 s** (0.354–0.436 s) | 0.404 s (0.381–0.454 s) | **0.99×** (1.01× faster) |
| Linux cold boot (`--smp 1`) | **0.752 s** (0.751–0.755 s) | 0.746 s (0.746–0.747 s) | **1.01×** (Parity) |
| Linux cold boot (`--smp 3`) | **0.779 s** (0.766–0.831 s) | 0.770 s (0.733–0.775 s) | **1.01×** (Parity, down from 1.25×) |

---

## 2. ISA & Architectural Gaps

- [x] **MMU modes & extensions beyond Sv39 (`Sv48` / `Sv57` / `Svpbmt` / `Svnapot`):** 4-level `Sv48` (512 GiB superpages) and 5-level `Sv57` (256 TiB superpages) virtual memory with canonical VA checks, hardware `A`/`D` updates, `satp.MODE` WARL support, `Svpbmt` (`menvcfg.PBMTE` + leaf `PTE[62:61]`), `Svnapot` (64 KiB contiguous level-0 leaf `PTE[63]` + 16-slot `sfence.vma` invalidation), and FDT `mmu-type = "riscv,sv57"`.
- [x] **Hardware Physical Memory Protection (PMP):** 16-region RV64 PMP enforcement (`pmpcfg0`/`pmpcfg2`, `pmpaddr0..15`, `OFF`/`TOR`/`NA4`/`NAPOT`, `L`-bit locking, `R=0 && W=1` WARL legalization, QEMU 0-rule passthrough with strict default-deny once active) with `TlbBank::MACHINE` isolation, zero-overhead 4 KiB page-uniformity `SoftTlb` gating, sub-page data & executable PMP slow-path fallback, and implicit PTE read/write PMP validation.
- [x] **Bit-manipulation extensions:** `Zba` / `Zbb` / `Zbc` / `Zbs` (all 43 ratified RV64 instructions, `B` shorthand / `misa.B`, and native ARM64 / `x86_64` lowering with shifted-add fusion, hardware `pmull`/`pclmulqdq`/`bmi1`/`lzcnt`/`popcnt` probing, and inline fallbacks).
- [x] **Conditional & Cache-Block extensions (`Zicond` / `Zicboz` / `Zicbom`):** `czero.eqz`/`czero.nez` (native ARM64 `cmp+csel` & `x86_64` `test+cmov`), `cbo.zero` (64B cache block, `TbSpecFlags` Bit 6 specialization, inline SoftTLB fast path with 4× `stp xzr, xzr` / 4× `movups xmm0` + `MemSlowStub` fallback), `cbo.clean`/`flush`/`inval`, `menvcfg`/`senvcfg` `CBZE`/`CBCFE`/`CBIE` privilege gating, and FDT 64B block-size properties (default `--isa rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt`).
- [ ] **Vector & Crypto extensions:** `RVV 1.0` (`V`), scalar crypto (`Zkn*` / `Zks*`).
- [ ] **Debug Triggers (`Sdtrig`):** Hardware watchpoints and breakpoints (`tselect`/`tdata1..3` currently zero-trigger stubs).
- [ ] **Privileged / Hypervisor extensions:** `H` extension (virtualization), full `HPM` performance counters (`mhpmcounter*`).

---

## 3. Devices, VirtIO & Debugging Gaps

- [x] **Core Linux VM Peripherals:** `goldfish-rtc`, `virtio-rng`, `virtio-console` (+ `SIGWINCH` resize), `virtio-net` (rootless `lwIP` user-mode NAT + `hostfwd`), and `virtio-fs` (embedded sandboxed FUSE v7.31 server, up to 4 `--share` mounts in Slots `4..7`).
- [x] **Async `VirtIO-blk` / `VirtIO-fs` I/O Worker Pool:** Shared bounded multi-worker `AsyncIoPool` (`2..4` workers, `2048`-slot FIFO queue with two-step `TryReserve`/`SubmitReserved` backpressure and capacity watchers) backs both `VirtioBlkBackend` (stateless POSIX `pread`/`pwrite`/`fsync` + `VIRTIO_BLK_T_FLUSH` write-sequence barrier) and `VirtioFsBackend` (internally thread-safe `FuseServer` with lock-free concurrent `READ`/`WRITE`/`FSYNC` via `std::shared_ptr<OwnedFd>`), paired with a deadlock-free VirtIO 1.2 §4.2.2.1 two-phase reset/drain gate (`VirtioMmioDevice::ResetAndDrain`), headless `WFI` in-flight wake tracking, and safe `Machine` drain/shutdown teardown.
- [ ] **Advanced `VirtIO-fs` features:** DAX windows (`FUSE_SETUPMAPPING`) and multi-queue `virtio-fs` sharding (`num_request_queues > 1`).
- [ ] **PCIe ECAM Bus:** QEMU `virt` PCIe ECAM transport (`virtio-pci`).
- [ ] **Multi-hart GDB debugging:** Per-hart thread awareness (`Hg`/`Hc`/`qfThreadInfo`) in `GdbStub` under `--smp > 1`.
- [ ] **Block storage features:** Multiple drives, read-only / snapshot / qcow2 backing modes.

---

## 4. Host Benchmark & Verification Gaps

- [ ] **Linux ARM64 host vs. `qemu-system-riscv64`:** Head-to-head benchmark baseline not yet collected.
- [ ] **Linux `x86_64` host vs. `qemu-system-riscv64`:** Head-to-head benchmark + full `riscv-tests` / Linux boot system test baseline on native `x86_64` hardware not yet collected.
