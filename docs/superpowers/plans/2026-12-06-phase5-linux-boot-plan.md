# Phase 5 — Full Linux + BusyBox Boot (OpenSBI + FDT + SMP) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Boot real upstream RV64 OpenSBI (`fw_dynamic.bin` / `fw_jump.bin`) + Linux kernel `Image` + BusyBox `initramfs` + ext4 `VirtIO-blk` under both `--smp 1` and `--smp 3` to an interactive `# ` shell and clean `poweroff` (exit code `0`), with zero external DTB library dependencies and zero regression on `xv6` / `riscv-tests` / `--gdb`.

**Architecture:** Add a zero-dependency big-endian FDT v17 binary writer (`src/loader/fdt_builder.{hpp,cpp}`) and unified firmware/kernel/initrd boot loader (`src/loader/boot_loader.{hpp,cpp}`), harden `Uart16550` (`MCR` loopback) and `VirtioBlk` (unattached `DeviceId = 0`, `VIRTIO_BLK_F_FLUSH`), wire `--bios`/`--initrd`/`--cmdline`/`--dtb-dump` into `Machine` and `main.cpp`, provision verified Linux + BusyBox + ext4 test images under `/tmp/prism-rv-workloads/linux/`, fix any real-hardware compatibility gaps surfaced during OpenSBI + Linux bring-up with dedicated unit tests, and ship automated `--smp 1` & `--smp 3` Linux system tests.

**Tech Stack:** C++20, `elfio`, `CLI11`, `GTest`, `pytest`, `/opt/homebrew/bin/dtc`, `/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin`, upstream RV64 Linux + BusyBox.

**Spec:** [docs/superpowers/specs/2026-12-06-phase5-linux-boot-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-06-phase5-linux-boot-design.md)

## Global Constraints

- **Code style**: rocksql-aligned Google C++20 style in `.clang-format` (`IndentWidth: 2`, `AccessModifierOffset: -1`, `ColumnLimit: 100`), `PascalCase` functions/methods, `SCREAMING_SNAKE_CASE` enum values, `kCamelCase` constants, `snake_case_` member variables, `// ===...===` file banners, clear logical blank lines, and detailed invariant comments.
- **No C++ exceptions in `src/`**: zero `throw`/`try`/`catch`; use `Status` / `Result<T>` / `bool` / `std::optional`.
- **No `std::vector<bool>`** in new or modified code.
- **Zero compiler warnings** under `-Wall -Wextra -Wpedantic`, zero `clang-format --dry-run --Werror` issues.
- **Zero existing workload regression**: `ctest`, `427/427 riscv-tests`, `test_gdb_stub.py`, `xv6 --smp 1`, and `xv6 --smp 3` stay 100% green.

## Review Focus

1. **DTB v17 binary correctness & alignment**: Big-endian header fields, 8-byte aligned `mem_rsvmap` terminator, 4-byte padded node names and property payloads, deduplicated string offsets, valid `phandle` cross-references (`cpus`/`cpu-intc`/`plic`/`test`/`poweroff`/`reboot`), and `riscv,isa-extensions` matching `IsaConfig` — pinned in Task 1.
2. **DRAM image layout & overlap safety**: Overflow-safe bounds checks verifying BIOS (`0x8000'0000`) never overlaps kernel (`0x8020'0000`), kernel never overlaps `initrd` or DTB, DTB is 2 MiB-aligned (when DRAM permits) and `FwDynamicInfo` sits cleanly outside DTB and kernel — pinned in Task 2.
3. **Device compatibility without breaking `xv6`**: `Uart16550` loopback (`MCR_LOOP = 0x10`) must only intercept TX when loopback bit is set and leave normal TX/RX/IRQ unchanged; `VirtioBlk` must preserve exact `xv6` VirtIO v2 behavior while reporting `DeviceId = 0` when unattached and advertising `VIRTIO_BLK_F_FLUSH` — pinned in Task 3.
4. **Bare-metal backwards compatibility**: When `--bios` is empty, `Machine::Create` must keep the exact existing ELF64 load path (`a0 = h`, `a1 = 0`, `a2 = 0`, `tohost` HTIF detection, `--gdb` on `--smp 1`) — pinned in Task 4.
5. **Bring-up fixes covered by unit tests**: Every CSR/MMU/trap/device fix discovered while booting real OpenSBI + Linux must have a targeted unit test preventing regression — pinned in Task 5.

---

### Task 1: Pure C++ FDT v17 Builder & QEMU `virt` DTB Generator

**Files:**
- Create: `src/loader/fdt_builder.hpp`, `src/loader/fdt_builder.cpp`, `tests/unit/test_fdt_boot.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Produces `FdtBuilder` (`BeginNode`, `EndNode`, `PropEmpty`, `PropU32`, `PropU64`, `PropU32Array`, `PropU64Array`, `PropString`, `PropStringList`, `PropBytes`, `Finish() -> Result<std::vector<uint8_t>>`).
- Produces `VirtFdtConfig` and `BuildVirtFdt(const VirtFdtConfig& cfg) -> Result<std::vector<uint8_t>>`.

- [ ] **Step 1: Wire `src/loader/fdt_builder.cpp` and `tests/unit/test_fdt_boot.cpp` in `CMakeLists.txt` and write failing RED unit tests**
  - Test `FdtBuilder` header magic (`0xD00DFEED`), version `17`, string deduplication, and unbalanced `EndNode`/`Finish` error handling.
  - Test `BuildVirtFdt` for `--smp 1` (no initrd/disk) and `--smp 3` (with initrd + VirtIO-blk + bootargs), decompiling via `/opt/homebrew/bin/dtc -I dtb -O dts` when available and verifying all required nodes, phandles, `riscv,isa-extensions`, `clint`, `plic`, `serial@10000000`, `test@100000`, `poweroff`, `reboot`, `virtio_mmio@10001000`, and `chosen`.
- [ ] **Step 2: Build and watch tests fail**
- [ ] **Step 3: Implement `FdtBuilder` and `BuildVirtFdt` cleanly with detailed comments**
- [ ] **Step 4: Format, build (0 warnings), run `ctest`**
- [ ] **Step 5: Commit (`feat(loader): add zero-dependency FDT v17 builder and virt DTB generator`)**

---

### Task 2: Unified Firmware/Kernel/Initrd Boot Loader & `FwDynamicInfo` Placement

**Files:**
- Create: `src/loader/boot_loader.hpp`, `src/loader/boot_loader.cpp`
- Modify: `CMakeLists.txt`, `tests/unit/test_fdt_boot.cpp`

**Interfaces:**
- Produces `FwDynamicInfo`, `BootLoadRequest`, `BootLoadResult`, `IsElfFile(path)`, `LoadRawBinary(path, bus, paddr)`, `LoadFirmwareBootImages(req, bus) -> Result<BootLoadResult>`.

- [ ] **Step 1: Write failing RED unit tests in `tests/unit/test_fdt_boot.cpp`**
  - Test raw BIOS + raw kernel `Image` + `initrd` loading into `AddressSpace`, verifying exact `entry_pc = 0x8000'0000`, `dtb_addr` alignment, `fw_dynamic_info` 48-byte fields (`magic = 0x4942534F`, `version = 2`, `next_addr = 0x8020'0000`, `next_mode = 1`, `boot_hart = UINT64_MAX`), and `initrd` bytes intact in DRAM.
  - Test ELF BIOS + ELF kernel auto-detection, plus overlap / tiny-DRAM rejection returning `INVALID_ARGUMENT`.
- [ ] **Step 2: Build and watch tests fail**
- [ ] **Step 3: Implement `boot_loader.{hpp,cpp}`**
- [ ] **Step 4: Format, build (0 warnings), run `ctest`**
- [ ] **Step 5: Commit (`feat(loader): add OpenSBI fw_dynamic/fw_jump and raw kernel/initrd loader`)**

---

### Task 3: Linux Device Hardening (`Uart16550` Loopback & `VirtioBlk` Feature/Unattached Polish)

**Files:**
- Modify: `src/devices/uart16550.{hpp,cpp}`, `src/devices/virtio_blk.{hpp,cpp}`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- `Uart16550`: `kMcrLoop = 0x10`, loopback TX->RX & `MSR` modem status reflection under `MCR_LOOP`.
- `VirtioBlk`: `bool HasImage() const noexcept`, `DeviceId == 0` when unattached, `kVirtioBlkFeatureFlush = 1U << 9` in feature word 0.

- [ ] **Step 1: Write failing RED tests in `tests/unit/test_devices.cpp`**
  - Test `Uart16550` `MCR_LOOP` mode (TX bytes loop into RBR without firing host `tx_callback_`, MSR reflects MCR outputs, clearing `MCR_LOOP` restores normal TX).
  - Test `VirtioBlk` unattached `DeviceId == 0`, `HasImage() == false`, and `VIRTIO_BLK_F_FLUSH` bit 9 advertised after attaching an image.
- [ ] **Step 2: Build and watch tests fail**
- [ ] **Step 3: Implement `Uart16550` and `VirtioBlk` updates**
- [ ] **Step 4: Format, build (0 warnings), run `ctest`**
- [ ] **Step 5: Commit (`feat(devices): add UART16550 loopback mode and VirtIO-blk flush/unattached support`)**

---

### Task 4: Wire Firmware/Linux Boot into `Machine` & CLI (`--bios`, `--initrd`, `--cmdline`, `--dtb-dump`)

**Files:**
- Modify: `src/core/machine.{hpp,cpp}`, `src/main.cpp`
- Test: `tests/unit/test_fdt_boot.cpp`

**Interfaces:**
- `MachineConfig`: `bios_path`, `initrd_path`, `cmdline`, `dtb_dump_path`.
- CLI flags: `--bios`, `--initrd`, `--cmdline`, `--dtb-dump`.

- [ ] **Step 1: Write failing RED tests in `tests/unit/test_fdt_boot.cpp`**
  - Test `Machine::Create` with a tiny freestanding M-mode mock BIOS + raw kernel + initrd validating that Hart 0 and Hart 1 boot at BIOS entry with `a0 = hartid`, `a1 = dtb_addr` (valid `0xD00DFEED` magic), `a2 = fw_dynamic_info_addr` (valid `"OSBI"` magic and `next_addr = 0x8020'0000`), and jump into the mock kernel which powers off via `SifiveTest`.
  - Test `--initrd` without `--bios` returns `INVALID_ARGUMENT`.
- [ ] **Step 2: Build and watch tests fail**
- [ ] **Step 3: Implement `Machine::Create` firmware boot path and CLI flags in `src/main.cpp`**
- [ ] **Step 4: Format, build (0 warnings), run `ctest`, `427/427 riscv-tests`, `test_gdb_stub.py`**
- [ ] **Step 5: Commit (`feat(machine,cli): wire OpenSBI/Linux firmware boot and --bios/--initrd/--cmdline flags`)**

---

### Task 5: Provision Verified Linux + BusyBox Artifacts & OpenSBI/Linux Bring-Up Fixes

**Files:**
- Modify (as needed from real bring-up): `src/core/*`, `src/devices/*`, `src/mmu/*`, `tests/unit/*`

- [ ] **Step 1: Provision reproducible RV64 Linux `Image`, BusyBox `initramfs.cpio.gz`, and ext4 `disk.ext4` in `/tmp/prism-rv-workloads/linux/`**
  - Verify all artifacts boot cleanly to `# `, mount `/dev/vda`, and `poweroff` on `/opt/homebrew/bin/qemu-system-riscv64` with `/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin` under both `-smp 1` and `-smp 3`.
- [ ] **Step 2: Boot on `prism-rv` with `--smp 1` and `--smp 3`**
  - Diagnose any OpenSBI or Linux compatibility issue surfaced during real boot (`--trace trap,irq`, `--gdb`), implement clean minimal fixes, and write a targeted unit test for every fix.
- [ ] **Step 3: Format, build (0 warnings), run `ctest` and `427/427 riscv-tests`**
- [ ] **Step 4: Commit any bring-up compatibility fixes (`fix(linux): ...`)**

---

### Task 6: Automated Linux + BusyBox System Tests (`--smp 1` & `--smp 3`), Benchmark, & `docs/ROADMAP.md`

**Files:**
- Create: `tests/system/test_linux_boot.py`
- Modify: `docs/ROADMAP.md`

- [ ] **Step 1: Write `tests/system/test_linux_boot.py`**
  - Parameterized over `smp = 1` and `smp = 3`: boot real OpenSBI + Linux `Image` + BusyBox `initramfs` + ext4 `VirtIO-blk` disk copy, verify `# ` prompt, `uname -a`, `cat /proc/cpuinfo` (exact hart count `1` / `3`), `mount /dev/vda /mnt`, write/read/verify test file, `umount /mnt`, and `poweroff` → clean `exit_code == 0`.
- [ ] **Step 2: Run `test_linux_boot.py` and benchmark `prism-rv` vs `qemu-system-riscv64` Linux boot times**
- [ ] **Step 3: Update `docs/ROADMAP.md` (Phase 5 → Completed ✅ with verified results, Phase 6 → Recommended Next) and run full verification gate (`clang-format`, no-exceptions/no-`vector<bool>`, `ctest`, `427/427 riscv-tests`, `test_gdb_stub.py`, `test_xv6_smp.py`, `test_linux_boot.py`)**
- [ ] **Step 4: Commit (`test(linux): add OpenSBI + Linux + BusyBox SMP system tests and update roadmap`)**
