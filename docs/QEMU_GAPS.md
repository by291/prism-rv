# Gaps vs. QEMU (`qemu-system-riscv64`)

Living gap tracker comparing `prism-rv` against `qemu-system-riscv64` across performance, ISA/architecture, devices/platform, and host verification. Updated in place as gaps are closed.

---

## 1. Performance Gaps

**Reference Snapshot:** `89eb350` (2026-12-07, macOS Apple Silicon ARM64, `Release` `-O2`, `--isa rv64gc_zicntr_sstc`, `--console uart --net none`) vs. `qemu-system-riscv64 11.1.4` (TCG / MTTCG) on OpenSBI + Linux 6.12.120 LTS + BusyBox 1.37.0 + ext4 `VirtIO-blk` (`256 MiB` RAM, 3-run median via `scripts/bench-qemu.sh`).

| # | Workload | `prism-rv` | `QEMU 11.1.4` | Ratio (`prism/qemu`) | Status |
|---|---|---:|---:|---:|---|
| P1 | Linux cold boot (`--smp 3`) | 0.910 s (0.898–0.925 s) | 0.725 s (0.707–0.732 s) | **1.25×** | Open |

### Suspected Performance Bottlenecks

- **P1 (`--smp 3` Linux cold boot, 1.25×):**
  - `SmpCoordinator::HandleWfiIdle` uses a hard-coded `2 ms` `wait_for` timeout when sibling harts are active, ignoring shorter per-hart `Sstc` `next_timer` deadlines (`sample` shows 47%–58% of wall samples per hart in `wait_for(milliseconds(2))`).
  - Per-hart private `CodeCache` / `TbCache` causes ~2× duplicate TB compilation (`139,439` TBs on `--smp 3` vs. `71,334` on `--smp 1`), with `asmjit::a64::Assembler::_emit` and per-TB `sys_icache_invalidate` / `pthread_jit_write_protect_np` dominating active compile CPU.

### Already At Parity / Ahead (Regression Guardrails)

| Workload | `prism-rv` | `QEMU 11.1.4` | Ratio (`prism/qemu`) |
|---|---:|---:|---:|
| `compute_bench` (4.16B insns) | **1.000 s** (4,161 MIPS) | 1.483 s (2,805 MIPS) | **0.67×** (1.48× faster) |
| `xv6` `usertests -q` (`--smp 1`) | **14.740 s** (1,994 MIPS) | 43.805 s | **0.34×** (2.97× faster) |
| `xv6` `usertests -q` (`--smp 3`) | **13.879 s** (2,287 MIPS) | 42.881 s | **0.32×** (3.09× faster) |
| `sha256sum 64 MiB` (file / `dd\|pipe`, `--smp 1`) | **0.736 s** / **0.814 s** | 1.066 s / 1.185 s | **0.69×** (1.45× faster) |
| `10× e2fsck + mount + umount` (`--smp 1`) | **0.343 s** (0.342–0.369 s) | 0.361 s (0.352–0.365 s) | **0.95×** (1.05× faster) |
| `200× /bin/true` (`--smp 1`) | **0.330 s** (0.324–0.352 s) | 0.343 s (0.326–0.344 s) | **0.96×** (1.04× faster) |
| Linux cold boot (`--smp 1`) | **0.674 s** (0.661–0.680 s) | 0.682 s (0.682–0.704 s) | **0.99×** (Parity / ahead) |

---

## 2. ISA & Architectural Gaps

- [ ] **MMU modes beyond Sv39:** Sv48 / Sv57 virtual memory and Svpbmt / Svnapot.
- [ ] **Bit-manipulation extensions:** `Zba` / `Zbb` / `Zbc` / `Zbs` (and native ARM64 / `x86_64` lowering).
- [ ] **Vector & Crypto extensions:** `RVV 1.0` (`V`), scalar crypto (`Zkn*` / `Zks*`), `Zicbom` / `Zicboz`.
- [ ] **PMP & Debug Triggers:** Hardware PMP enforcement (`pmpcfg*`/`pmpaddr*` currently minimal stubs) and Sdtrig hardware watchpoints/triggers.
- [ ] **Privileged / Hypervisor extensions:** `H` extension (virtualization), full `HPM` performance counters (`mhpmcounter*`).

---

## 3. Devices, VirtIO & Debugging Gaps

- [x] **Core Linux VM Peripherals:** `goldfish-rtc`, `virtio-rng`, `virtio-console` (+ `SIGWINCH` resize), `virtio-net` (rootless `lwIP` user-mode NAT + `hostfwd`), and `virtio-fs` (embedded sandboxed FUSE v7.31 server, up to 4 `--share` mounts in Slots `4..7`).
- [ ] **Async `VirtIO-fs` / `VirtIO-blk` I/O Worker Pool (`vhost-user-fs` / `virtiofsd` Parity):** QEMU offloads `virtio-fs` to an asynchronous multi-threaded `virtiofsd` worker pool over `vhost-user-fs` (and executes `virtio-blk` / `virtio-9p` asynchronously via coroutine + thread pool / `io_uring`), whereas `prism-rv` currently runs `VirtioBlkBackend` and `VirtioFsBackend` synchronously inside `OnQueueNotify` on the notifying vCPU hart (`FuseServer` is decoupled from `VirtioFsBackend` so switching to a bounded worker thread pool + `WithLockedAccess` completions will not touch FUSE protocol/sandbox code). DAX windows (`FUSE_SETUPMAPPING`) and multi-queue `virtio-fs` sharding (`num_request_queues > 1`) are also not yet implemented.
- [ ] **PCIe ECAM Bus:** QEMU `virt` PCIe ECAM transport (`virtio-pci`).
- [ ] **Multi-hart GDB debugging:** Per-hart thread awareness (`Hg`/`Hc`/`qfThreadInfo`) in `GdbStub` under `--smp > 1`.
- [ ] **Block storage features:** Multiple drives, read-only / snapshot / qcow2 backing modes.

---

## 4. Host Benchmark & Verification Gaps

- [ ] **Linux ARM64 host vs. `qemu-system-riscv64`:** Head-to-head benchmark baseline not yet collected.
- [ ] **Linux `x86_64` host vs. `qemu-system-riscv64`:** Head-to-head benchmark + full `riscv-tests` / Linux boot system test baseline on native `x86_64` hardware not yet collected.
