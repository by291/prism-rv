# Gaps vs. QEMU (`qemu-system-riscv64`)

Living gap tracker comparing `prism-rv` against `qemu-system-riscv64` across performance, ISA/architecture, devices/platform, and host verification. Updated in place as gaps are closed.

---

## 1. Performance Gaps

**Reference Snapshot:** `edc2bb9` (2026-12-07, macOS Apple Silicon ARM64, `RelWithDebInfo`, `--isa rv64gc_zicntr_sstc`) vs. `qemu-system-riscv64 11.1.4` (TCG / MTTCG) on OpenSBI v1.8.1 + Linux 6.12.120 LTS + BusyBox 1.37.0 + ext4 `VirtIO-blk` (`256 MiB` RAM, 3-run median).

| # | Workload | `prism-rv` | `QEMU 11.1.4` | Ratio (`prism/qemu`) | Status |
|---|---|---:|---:|---:|---|
| P1 | Linux cold boot (`--smp 3`) | 0.754 s (0.745–0.776 s) | 0.604 s (0.602–0.623 s) | **1.25×** | Open |
| P2 | `10× e2fsck + mount + umount` (ASLR ON, `--smp 1`) | 0.372 s (0.359–0.376 s) | 0.309 s (0.309–0.335 s) | **1.20×** | Open |
| P3 | `sha256sum 64 MiB` (`--smp 1`) | 1.422 s (1.406–1.449 s) | 1.191 s (1.164–1.203 s) | **1.19×** | Open |
| P4 | `200× /bin/true` (`--smp 1`) | 0.362 s (0.325–0.418 s) | 0.337 s (0.318–0.348 s) | **1.08×** | Open |

### Suspected Performance Bottlenecks

- **P1 (`--smp 3` Linux cold boot, 1.25×):** Per-hart duplicate JIT compilation (`CodeCache` is hart-private), SMP Dekker SMC / TLB write-tag shootdowns, and CLINT/`WFI` wakeup latency.
- **P2 (ASLR `e2fsck + mount + umount`, 1.20×):** Cold user-space TB compilation throughput, cross-page `pcrel` `JumpCache` dispatch, and `VirtioBlk`/ext4 MMIO + TLB churn.
- **P3 (`sha256sum 64 MiB`, 1.19×):** High intra-TB register pressure (spills inside SHA-256 rounds), guest GPR traffic, and missing rotate idiom lowering (`(x >> n) | (x << (32 - n))` → native `ror`) / `Zbb`.
- **P4 (`200× /bin/true`, 1.08×):** Short-lived process creation/teardown overhead (`satp` switches, cold `SoftTlb` misses, `pcrel` TB lookup/binding).

### Already At Parity / Ahead (Regression Guardrails)

| Workload | `prism-rv` | `QEMU 11.1.4` | Ratio (`prism/qemu`) |
|---|---:|---:|---:|
| `compute_bench` (4.16B insns) | **1.000 s** (4,161 MIPS) | 1.483 s (2,805 MIPS) | **0.67×** (1.48× faster) |
| `xv6` `usertests -q` (`--smp 1`) | **14.740 s** (1,994 MIPS) | 43.805 s | **0.34×** (2.97× faster) |
| `xv6` `usertests -q` (`--smp 3`) | **13.879 s** (2,287 MIPS) | 42.881 s | **0.32×** (3.09× faster) |
| Linux cold boot (`--smp 1`) | **0.589 s** (0.584–0.595 s) | 0.588 s (0.578–0.605 s) | **1.00×** (Parity) |

---

## 2. ISA & Architectural Gaps

- [ ] **MMU modes beyond Sv39:** Sv48 / Sv57 virtual memory and Svpbmt / Svnapot.
- [ ] **Bit-manipulation extensions:** `Zba` / `Zbb` / `Zbc` / `Zbs` (and native ARM64 / `x86_64` lowering).
- [ ] **Vector & Crypto extensions:** `RVV 1.0` (`V`), scalar crypto (`Zkn*` / `Zks*`), `Zicbom` / `Zicboz`.
- [ ] **PMP & Debug Triggers:** Hardware PMP enforcement (`pmpcfg*`/`pmpaddr*` currently minimal stubs) and Sdtrig hardware watchpoints/triggers.
- [ ] **Privileged / Hypervisor extensions:** `H` extension (virtualization), full `HPM` performance counters (`mhpmcounter*`).

---

## 3. Devices, VirtIO & Debugging Gaps

- [ ] **Networking & Entropy:** `virtio-net`, `virtio-rng`, `virtio-console`, RTC (`goldfish-rtc`), PCIe ECAM (`virt` PCIe bus).
- [ ] **Multi-hart GDB debugging:** Per-hart thread awareness (`Hg`/`Hc`/`qfThreadInfo`) in `GdbStub` under `--smp > 1`.
- [ ] **Block storage features:** Multiple drives, read-only / snapshot / qcow2 backing modes.

---

## 4. Host Benchmark & Verification Gaps

- [ ] **Linux ARM64 host vs. `qemu-system-riscv64`:** Head-to-head benchmark baseline not yet collected.
- [ ] **Linux `x86_64` host vs. `qemu-system-riscv64`:** Head-to-head benchmark + full `riscv-tests` / Linux boot system test baseline on native `x86_64` hardware not yet collected.
