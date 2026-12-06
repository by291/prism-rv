# Phase 5 Design Specification — Full Linux + BusyBox Boot (OpenSBI + FDT + SMP)

**Date:** 2026-12-06  
**Status:** Approved  
**Target Branch:** `main`  
**Depends On:** Phase 3A (`RV64GC`), Phase 3B (GDB Stub), Phase 4 (Multi-Hart SMP `--smp 1..8`)

---

## 1. Intent & Why Now

`prism-rv` now emulates `RV64GC` + `Sv39` + multi-hart SMP (`1..8` harts), passing 427/427 official `riscv-tests` and running unmodified `xv6-riscv --smp 3` full `usertests` at 3.22× QEMU MTTCG throughput. The next major systems milestone is booting a **real production operating system**: **OpenSBI (`fw_dynamic.bin` / `fw_jump.bin`) + upstream RISC-V 64-bit Linux kernel + BusyBox userland** (with `initramfs` and ext4 `VirtIO-blk` disk I/O), under both `--smp 1` and `--smp 3`, exiting cleanly via Linux `poweroff` (`SBI SRST` → `sifive_test`).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Zero-Dependency FDT / DTB v17 Generator (`src/loader/fdt_builder.{hpp,cpp}`)**:
   - Programmatically generate a valid QEMU `virt`-compatible Flattened Device Tree (DTB v17) describing `memory`, `cpus` (`1..8` harts, `riscv,sv39`, `riscv,isa`, `riscv,isa-extensions`, `timebase-frequency = 10 MHz`, `cpu-map`), `clint`, `plic`, `ns16550a` UART, `sifive,test1` + `syscon-poweroff`/`syscon-reboot`, optional `virtio,mmio` block device, `aliases`, and `chosen` (`stdout-path`, `bootargs`, optional `linux,initrd-start`/`linux,initrd-end`, 32-byte `rng-seed`).
   - Verified both by unit tests and by host `/opt/homebrew/bin/dtc -I dtb -O dts` decompilation.
2. **Standard OpenSBI + Linux Boot Loader & CLI (`src/loader/boot_loader.{hpp,cpp}`, `src/core/machine.{hpp,cpp}`, `src/main.cpp`)**:
   - Add CLI & `MachineConfig` options:
     - `--bios <path>`: M-mode firmware (`opensbi-riscv64-generic-fw_dynamic.bin` or `fw_jump.bin`, ELF or raw binary).
     - `--initrd <path>`: Linux `initramfs` (`cpio` / `cpio.gz`).
     - `--cmdline <str>`: Kernel `bootargs` (defaults to `"console=ttyS0 earlycon=sbi"` when `--bios` is set).
   - Auto-detect ELF64 (`\x7fELF`) vs raw flat binary (`Image`) for both `--bios` and `--kernel`.
   - Follow standard QEMU `virt` DRAM placement and RISC-V / OpenSBI `fw_dynamic` v2 boot ABI (`a0 = hartid`, `a1 = dtb_paddr`, `a2 = fw_dynamic_info_paddr`), remaining 100% compatible with both `fw_dynamic.bin` (shipped with Homebrew/Linux QEMU) and `fw_jump.bin`.
   - Preserve 100% backwards compatibility when `--bios` is omitted (`xv6-riscv`, `riscv-tests`, `compute_bench`, `--gdb`).
3. **OpenSBI & Linux Hardware Compatibility Hardening**:
   - Ensure `Uart16550` cleanly passes Linux's `serial8250` (`ns16550a`) probe (including `MCR` loopback handling if probed, `FCR`/`IIR`/`LSR` behavior).
   - Ensure `VirtioBlk` returns `DeviceId = 0` when no disk image is attached and handles Linux's `virtio-mmio` + `virtio_blk` probe, multi-descriptor scatter-gather I/O, and ext4 filesystem read/write/sync cleanly.
   - Fix any concrete CSR, trap, MMU, or device compatibility gaps surfaced by real OpenSBI + Linux bring-up, adding a targeted unit test for every fix.
4. **End-to-End Verification (`tests/system/test_linux_boot.py`)**:
   - Provision verified RV64 Linux `Image`, BusyBox `initramfs`, and ext4 test disk under `/tmp/prism-rv-workloads/linux/` alongside `/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin` (cross-checked on `qemu-system-riscv64`).
   - Automated pytest verifying **both `--smp 1` and `--smp 3`**:
     - Boots OpenSBI + Linux + BusyBox cleanly to `# ` prompt.
     - Executes `uname -a`, `cat /proc/cpuinfo` (exact CPU count `1` / `3`), `ls`, mounts ext4 `/dev/vda`, writes & reads back a file on `/dev/vda`, syncs, and runs `poweroff` → clean `prism-rv` exit code `0`.

### Non-Goals
- PCIe ECAM (`pci-host-ecam-generic`), VirtIO-net, VirtIO-console, VirtIO-rng, or Goldfish RTC (not needed for Linux + BusyBox + `VirtIO-blk` boot; `rng-seed` in `/chosen` initializes Linux CRNG directly).
- Sv48 / Sv57 virtual addressing (Linux gracefully selects Sv39 via `satp` WARL probing and `mmu-type = "riscv,sv39"` in DTB).
- External custom `--dtb <path>` patching (deferrable to a future phase).
- `Zba`/`Zbb`/`Zbc`/`Zbs` bitmanip extensions (Phase 6; Linux kernel compiled for standard `rv64gc` runs without them).

### Anti-Goals
- **No external C library / `vcpkg` bloat for DTB writing**: keep `vcpkg.json` clean with a small (~80-line) self-contained C++ FDT v17 writer.
- **No regression on existing workloads**: `ctest`, `427/427 riscv-tests`, `test_gdb_stub.py`, `xv6 --smp 1`, and `xv6 --smp 3` must remain 100% green with zero throughput loss.
- **Project invariants**: zero C++ exceptions in `src/`, zero `std::vector<bool>` in new/modified code, zero compiler warnings (`-Wall -Wextra -Wpedantic`), rocksql 2-space `clang-format` clean.

---

## 3. Approaches Considered

### Dimension 1 — DTB Generation
- **Approach A: Zero-Dependency Pure C++ FDT v17 Builder (`src/loader/fdt_builder.{hpp,cpp}`) *(Selected)***
  - Streaming big-endian writer (`~80` lines) over `std::vector<uint8_t>` + `BuildVirtFdt()` (`~200` lines), zero external build dependencies, auto-growing buffers, validated against host `dtc` in unit tests.
- **Approach B: Link `libfdt` via `vcpkg` overlay port or Homebrew *(Rejected)***
  - `libfdt` is absent from upstream `vcpkg` ports; adding a custom overlay port or host-level `brew install dtc` requirement adds build complexity without simplifying sequential DTB creation (which still requires writing every QEMU `virt` node property manually plus C error-code/buffer-resize boilerplate).

### Dimension 2 — Firmware & Boot Protocol
- **Approach 1: Standard QEMU `virt` OpenSBI `fw_dynamic` / `fw_jump` Chain *(Selected)***
  - Runs real unmodified OpenSBI (`opensbi-riscv64-generic-fw_dynamic.bin` or `fw_jump.bin`) in M-mode, passing `a0 = hartid`, `a1 = dtb_paddr`, `a2 = fw_dynamic_info_paddr`. Exercises real M-mode firmware (PMP, delegation, SBI v2, HSM SMP secondary hart startup, SRST `poweroff`).
- **Approach 2: Host-Emulated Minimal SBI *(Rejected)***
  - Bypasses real M-mode firmware execution and diverges from QEMU `virt`.

---

## 4. Architecture & Component Design

### 4.1 Pure C++ FDT v17 Builder (`src/loader/fdt_builder.{hpp,cpp}`)

- **`FdtBuilder` (low-level DTB v17 encoder)**:
  - Maintains `std::vector<uint8_t> structs_`, `std::vector<char> strings_`, and `std::unordered_map<std::string, uint32_t> string_offsets_` for string deduplication.
  - Token helpers (big-endian `uint32_t`, 4-byte padded):
    - `BeginNode(std::string_view name)` (`FDT_BEGIN_NODE = 1`, NUL-terminated + pad to 4B)
    - `EndNode()` (`FDT_END_NODE = 2`)
    - `PropEmpty(std::string_view name)`
    - `PropU32(std::string_view name, uint32_t value)`
    - `PropU64(std::string_view name, uint64_t value)`
    - `PropU32Array(std::string_view name, std::span<const uint32_t> values)`
    - `PropU64Array(std::string_view name, std::span<const uint64_t> values)`
    - `PropString(std::string_view name, std::string_view value)`
    - `PropStringList(std::string_view name, std::span<const std::string_view> values)`
    - `PropBytes(std::string_view name, std::span<const uint8_t> bytes)`
    - `Result<std::vector<uint8_t>> Finish()` — verifies balanced node depth (`depth == 0`), emits `FDT_END = 9`, assembles the 40-byte big-endian `fdt_header` (`magic = 0xD00DFEED`, `version = 17`, `last_comp_version = 16`, `boot_cpuid_phys = 0`), 16-byte empty `mem_rsvmap` terminator (8-byte aligned at offset 40 → 48), `structs_`, and `strings_`.

- **`VirtFdtConfig` & `BuildVirtFdt(const VirtFdtConfig& cfg)`**:
  ```cpp
  struct VirtFdtConfig {
    uint64_t dram_base = 0x8000'0000ULL;
    uint64_t dram_size = 256ULL * 1024ULL * 1024ULL;
    uint32_t num_harts = 1U;
    IsaConfig isa;
    std::string bootargs;
    std::optional<std::pair<uint64_t, uint64_t>> initrd_range;  // `[start, end)`
    bool has_virtio_blk = false;
  };
  ```
  - **Deterministic phandle allocation**:
    - Hart `h` CPU phandle = `1 + 2 * h`
    - Hart `h` `interrupt-controller` (`riscv,cpu-intc`) phandle = `2 + 2 * h`
    - PLIC phandle = `100`
    - SiFive Test (`syscon`) phandle = `101`
  - **ISA properties derived cleanly from `IsaConfig`**:
    - `riscv,isa-base = "rv64i"`
    - `riscv,isa` = canonical lowercase string (e.g., `"rv64imafdc_zicsr_zifencei_zicntr_sstc"`)
    - `riscv,isa-extensions` = lowercase string list matching enabled extensions in `IsaConfig` (e.g., `"i"`, `"m"`, `"a"`, `"f"`, `"d"`, `"c"`, `"zicsr"`, `"zifencei"`, `"zicntr"`, `"sstc"`).
  - **Device nodes emitted**:
    - `/poweroff` (`syscon-poweroff`, `regmap = <101>`, `offset = <0>`, `value = <0x5555>`)
    - `/reboot` (`syscon-reboot`, `regmap = <101>`, `offset = <0>`, `value = <0x7777>`)
    - `/memory@80000000` (`device_type = "memory"`, `reg = <dram_base, dram_size>`)
    - `/cpus` (`#address-cells = <1>`, `#size-cells = <0>`, `timebase-frequency = <10000000>`): `cpu@0..cpu@{N-1}` + `cpu-map/cluster0/core0..core{N-1}`
    - `/aliases { serial0 = "/soc/serial@10000000"; }`
    - `/chosen`: `stdout-path = "/soc/serial@10000000"`, `bootargs` (if non-empty), `linux,initrd-start` & `linux,initrd-end` (u64, if `initrd_range.has_value()`), `rng-seed` (32 non-zero bytes).
    - `/soc` (`#address-cells = <2>`, `#size-cells = <2>`, `compatible = "simple-bus"`, empty `ranges`):
      - `clint@2000000` (`compatible = "sifive,clint0", "riscv,clint0"`, `reg = <0x02000000, 0x10000>`, `interrupts-extended` `[intc(h), 3, intc(h), 7]`)
      - `interrupt-controller@c000000` (`phandle = <100>`, `compatible = "sifive,plic-1.0.0", "riscv,plic0"`, `#address-cells = <0>`, `#interrupt-cells = <1>`, `interrupt-controller`, `riscv,ndev = <95>`, `reg = <0x0c000000, 0x00600000>`, `interrupts-extended` `[intc(h), 11, intc(h), 9]`)
      - `serial@10000000` (`compatible = "ns16550a"`, `reg = <0x10000000, 0x100>`, `clock-frequency = <3686400>`, `interrupt-parent = <100>`, `interrupts = <10>`)
      - `test@100000` (`phandle = <101>`, `compatible = "sifive,test1", "sifive,test0", "syscon"`, `reg = <0x100000, 0x1000>`)
      - `virtio_mmio@10001000` (when `has_virtio_blk`: `compatible = "virtio,mmio"`, `reg = <0x10001000, 0x1000>`, `interrupt-parent = <100>`, `interrupts = <1>`)

### 4.2 Boot Image Loader & Physical DRAM Layout (`src/loader/boot_loader.{hpp,cpp}`)

- **Constants**:
  - `kDramBase = 0x8000'0000ULL`
  - `kLinuxKernelOffset = 0x0020'0000ULL` (`2 MiB` — standard RV64 Linux `Image` load address `0x8020'0000`)
  - `kFwDynamicMagic = 0x4942534FULL` (`"OSBI"`)
  - `kFwDynamicVersion = 2ULL`
  - `kFwDynamicNextModeS = 1ULL` (Supervisor mode)
  - `kFwDynamicBootHartAny = ~uint64_t{0}` (any hart may win the OpenSBI coldboot lottery)

- **OpenSBI `FwDynamicInfo` Layout (48 bytes, little-endian, matching `include/sbi/fw_dynamic.h`)**:
  ```cpp
  struct FwDynamicInfo {
    uint64_t magic = 0x4942534FULL;      // "OSBI"
    uint64_t version = 2ULL;             // Info struct version 2
    uint64_t next_addr = 0ULL;           // Kernel entry physical address (0x8020'0000)
    uint64_t next_mode = 1ULL;           // PRV_S = 1
    uint64_t options = 0ULL;             // OpenSBI options (0)
    uint64_t boot_hart = ~uint64_t{0};   // Any hart may perform coldboot
  };
  ```

- **Physical Memory Placement in Firmware Boot Mode (`!cfg.bios_path.empty()`)**:
  ```
  0x8000'0000  +-----------------------------------+
               | OpenSBI fw_dynamic / fw_jump      |  (typically ~276 KiB)
  0x8020'0000  +-----------------------------------+
               | Linux `Image` (or ELF kernel)     |  (size = kernel_size; +bss headroom)
               | ... free DRAM ...                 |
  initrd_start +-----------------------------------+  (4 KiB aligned, below dtb_addr)
               | initramfs (if --initrd provided)  |
  dtb_addr     +-----------------------------------+  (2 MiB aligned near top of DRAM)
               | Generated FDT / DTB (~4-8 KiB)    |
  fw_info_addr +-----------------------------------+  (4 KiB aligned right after DTB)
               | FwDynamicInfo (48 bytes)          |
  dram_end     +-----------------------------------+
  ```
  - **Strict Bounds & Overlap Validation**:
    - Verify `bios_end <= kernel_load_addr` (reject oversized BIOS overlapping `0x8020'0000` with `INVALID_ARGUMENT`).
    - Place `dtb_addr = AlignDown(dram_end - AlignUp(dtb.size() + 4096, 4096), 2 MiB)` (clamped to `dram_base + ...` if RAM is tiny in unit tests), `fw_info_addr = AlignUp(dtb_addr + dtb.size(), 4096)`.
    - Place `initrd_start = AlignDown(dtb_addr - initrd_size, 4096)` (when `--initrd` is set).
    - Verify `kernel_end <= (initrd_start or dtb_addr)` with explicit error reporting if `--ram-mb` is too small for the supplied images.
  - **Bare-Metal / `xv6` Mode (`cfg.bios_path.empty()`)**:
    - Unchanged: calls `LoadElf64(cfg.kernel_path, bus)`, resets every hart with `pc = loaded.entry_pc`, `a0 = h`, `a1 = 0`, `a2 = 0`.

### 4.3 CLI & `MachineConfig` Extensions (`src/core/machine.{hpp,cpp}`, `src/main.cpp`)

- Add to `MachineConfig`:
  - `std::string bios_path;`
  - `std::string initrd_path;`
  - `std::string cmdline;`
  - `std::string dtb_dump_path;`
- Add CLI flags in `src/main.cpp`:
  - `--bios <path>` (`CLI::ExistingFile`)
  - `--initrd <path>` (`CLI::ExistingFile`)
  - `--cmdline <str>`
  - `--dtb-dump <path>` (optional debug helper to save generated DTB)
- Validation in `Machine::Create`:
  - If `--initrd` is set without `--bios`, return `INVALID_ARGUMENT` (or allow raw kernel + DTB? Requiring `--bios` for `--initrd` is cleaner and avoids ambiguous boot ABI).
  - If `--bios` is set and `--cmdline` is empty, default `bootargs` to `"console=ttyS0 earlycon=sbi"`.

### 4.4 Device & Architecture Compatibility Hardening

1. **`Uart16550` (`src/devices/uart16550.{hpp,cpp}`)**:
   - Support `MCR` loopback mode (`kMcrLoop = 0x10`):
     - When `(mcr_ & kMcrLoop) != 0`, writing `THR` loops the byte into `rx_fifo_` (instead of invoking host `tx_callback_`) and updates IRQ state; reading `MSR` reflects `MCR` modem control outputs (`DTR`/`RTS`/`OUT1`/`OUT2` → `DSR`/`CTS`/`RI`/`DCD`) per NS16550A spec so Linux's `serial8250` autoconfig detects a clean `16550A`!
2. **`VirtioBlk` (`src/devices/virtio_blk.cpp`)**:
   - Return `DeviceId = 0` when no image is attached (`disk_size_bytes_ == 0 && !file_stream_.is_open() && mem_image_.empty()`) per VirtIO-MMIO spec §4.2.2, and keep `VirtioBlk::HasImage()` helper so `Machine` sets `VirtFdtConfig::has_virtio_blk`.
   - Ensure `VIRTIO_BLK_F_FLUSH` (`bit 9`) is advertised in `DeviceFeatures` word 0 (since `ExecuteBlkIo` already handles `kReqFlush`!) so Linux `virtio_blk` properly issues disk flushes on `sync`/`poweroff`.
3. **OpenSBI / Linux Bring-Up Fixes**:
   - During real bring-up with `opensbi-riscv64-generic-fw_dynamic.bin` + upstream Linux `Image` + BusyBox, diagnose any CSR (`mstatus`, `menvcfg`, `mcounteren`, `scounteren`, `mideleg`, `medeleg`, `mip`/`sip`, `stimecmp`, `PMP`), trap, Sv39 MMU, or timing edge cases using `--trace trap,irq` and `--gdb`, fix them cleanly, and add a focused regression unit test for each fix.

---

## 5. What Is Left to the Builder

- Exact method decomposition in `src/loader/boot_loader.{hpp,cpp}` vs `src/loader/elf_loader.{hpp,cpp}` (keeping `LoadElf64` backward compatible).
- Exact sourcing/provisioning script or prebuilt artifact fetch for `/tmp/prism-rv-workloads/linux/` (`Image`, `initramfs.cpio.gz`, `disk.ext4`) — preferring a fast, reproducible script or prebuilt upstream RV64 Linux kernel + static BusyBox verified on `qemu-system-riscv64`.
- Exact default `rng-seed` generation (e.g., `std::random_device` with deterministic fallback).

---

## 6. Verification Plan

1. **Unit Tests (`ctest`)**:
   - `tests/unit/test_fdt_boot.cpp` (new):
     - `FdtBuilder` round-trip verification (header magic/version/sizes, string deduplication, unbalanced-node error handling).
     - `BuildVirtFdt` validation for `--smp 1` & `--smp 3`, with/without `--initrd` and `--drive`, verified via `/opt/homebrew/bin/dtc -I dtb -O dts` (if present on host) asserting expected nodes (`cpus`, `cpu@0..2`, `clint`, `plic`, `serial@10000000`, `test@100000`, `poweroff`, `reboot`, `chosen/bootargs`, `linux,initrd-start/end`, `virtio_mmio@10001000`).
     - `BootLoader` placement & overlap validation (`FwDynamicInfo` 48-byte layout, ELF vs raw binary auto-detection, BIOS/kernel/initrd/DTB non-overlap checks, `a0`/`a1`/`a2` reset registers).
     - `Uart16550` loopback (`MCR_LOOP`) test + `VirtioBlk` unattached `DeviceId == 0` and `VIRTIO_BLK_F_FLUSH` feature bit test.
     - Regression unit tests for every OpenSBI/Linux compatibility fix discovered during bring-up.
2. **Full Regression**:
   - `clang-format --dry-run --Werror`, 0 warnings (`-Wall -Wextra -Wpedantic`), 0 C++ exceptions in `src/`, 0 `std::vector<bool>`.
   - `ctest --preset default` (100% pass).
   - Official `riscv-tests` (**427/427** pass).
   - `tests/system/test_gdb_stub.py` (pass), `tests/system/test_xv6_smp.py` (`--smp 3` pass).
3. **End-to-End Linux + BusyBox System Test (`tests/system/test_linux_boot.py`)**:
   - Verified on both **`--smp 1`** and **`--smp 3`** with real `/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin` + upstream RV64 Linux `Image` + BusyBox `initramfs` + ext4 `VirtIO-blk` disk:
     1. Boots cleanly to BusyBox `# ` shell.
     2. Runs `uname -a`, `cat /proc/cpuinfo` (verifying `1` and `3` harts online), `ls`.
     3. Mounts `/dev/vda` (ext4), writes a test file, reads it back, unmounts cleanly.
     4. Executes `poweroff` → clean `prism-rv` shutdown with `exit_code == 0`.
