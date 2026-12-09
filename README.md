# `prism-rv`

`prism-rv` is a C++20 full-system RISC-V 64-bit (RV64) JIT emulator targeting the QEMU `virt` machine on macOS ARM64, Linux ARM64, and Linux `x86_64`. It boots upstream OpenSBI + Linux 6.12 LTS (BusyBox / persistent Alpine ext4 rootfs) and MIT `xv6-riscv` across 1–8 SMP harts, with an interactive TTY console, rootless user-mode networking, sandboxed VirtIO-fs host directory sharing, and a multi-hart GDB remote stub.

## Supported Architecture & Platform

- **ISA (`--isa`):** `RV64GC` (`I`, `M`, `A`, `F`, `D`, `C`), `Zicsr`, `Zifencei`, `Zicntr`, `Zba`, `Zbb`, `Zbc`, `Zbs`, `Zicond`, `Zicboz`, `Zicbom`, `Sstc`, `Sv39`/`Sv48`/`Sv57`, `Svnapot`, `Svpbmt`, 16-region hardware `PMP`, and `Sdtrig` (`mcontrol6` triggers).
- **Execution Engines (`--exec`):**
  - `jit` (default): Flat SSA IR -> optimizer -> linear-scan register allocator -> native **ARM64** / **SysV `x86_64`** JIT (`AsmJit`) with 4-bank inline `SoftTLB`, direct/indirect block chaining, page-granular SMC invalidation, and shared SMP `CodeCache` (`--smp 1..8`).
  - `ir-interp`: Direct flat-IR interpreter used for differential verification (`prism_diff_tests`) and debugging.
- **QEMU `virt` Peripherals & Host I/O:**
  - `CLINT`, `PLIC`, `NS16550A` UART, `Goldfish RTC`, `SiFive Test` finisher (poweroff & true warm reboot / `--no-reboot`).
  - 8-slot VirtIO-MMIO v2 bus: `VirtIO-blk` (async worker pool), `VirtIO-rng`, `VirtIO-console` (`hvc0` + `SIGWINCH` live resize), `VirtIO-net` (rootless `libslirp` NAT/DHCP/DNS + `--hostfwd`), and up to 4 `VirtIO-fs` mounts (`--share`, embedded sandboxed FUSE v7.31 server).
  - `libuv`-backed host `IoEventLoop` and `libfdt`-generated Devicetree (DTB).
  - All-stop multi-hart GDB RSP stub (`--gdb <port>`, `--gdb-nowait`) with software breakpoints and hardware watchpoints (`Z2`/`Z3`/`Z4`).

## Repository Architecture

Source code under `src/` follows a strict 6-layer acyclic dependency graph enforced in CI by `scripts/check_include_dag.py`:

| Layer | Modules | Responsibility |
|---|---|---|
| **0** | `core` | `CpuState`, `CsrBank` (static CSR table), `PmpUnit`, `TriggerUnit`, `IsaConfig`, `Status`/`Result<T>`, `MmioDevice`, `virt_map` |
| **1** | `debug`, `fs`, `io`, `ir`, `mmu` | GDB RSP stub & target XML, sandboxed FUSE v7.31 server, `libuv` event loop, flat SSA IR + optimizer/interpreter, `AddressSpace` + `SoftTLB` + `PageTableWalker` |
| **2** | `devices`, `frontend`, `jit`, `loader`, `runtime` | VirtIO-MMIO v2 transport/backends & platform MMIO devices, table-driven RV64/RVC decoder (`rv64_isa.def` + `scripts/gen_decoder.py`) & IR translators, ARM64/`x86_64` JIT backends & TB caches, ELF64 & `libfdt` boot loaders, JIT C++ runtime/FP helpers |
| **3** | `net` | Rootless `libslirp` user-mode networking (`UserNetBackend`, `--net`/`--hostfwd`) |
| **4** | `machine` | `Machine`, `VirtBoard`, `HartContext`, `ExecutionEngine`, `SmpCoordinator`, `HostConsole`, `GdbSessionController` |
| **5** | `main.cpp` | CLI11 entrypoint |

## Building & Testing

### Prerequisites
- C++20 compiler (Apple Clang, Clang, or GCC), CMake >= 3.24, Ninja, Python 3, `pkg-config`, and [vcpkg](https://github.com/microsoft/vcpkg) with `VCPKG_ROOT` set in your environment.
- Dependencies are pinned via `vcpkg.json` (`asmjit`, `berkeley-softfloat-riscv`, `capstone`, `cli11`, `dtc`/`libfdt`, `elfio`, `fmt`, `gtest`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`).

### CMake Presets

```bash
# Configure & build (RelWithDebInfo)
cmake --preset default
cmake --build --preset default --parallel

# Run all 7 layered CTest binaries (365 unit & IR-vs-JIT differential tests)
ctest --preset default --output-on-failure -j 8
```

Available presets in `CMakePresets.json`:
- `default` (`build/`, `RelWithDebInfo`)
- `debug` (`build-debug/`, `Debug`)
- `asan-ubsan` (`build-asan/`, ASan + UBSan)
- `tsan` (`build-tsan/`, ThreadSanitizer)

CI static checks (run locally from repo root):

```bash
python3 scripts/check_include_dag.py --verbose
python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only
python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v
find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
```

## Running Linux, `xv6-riscv`, and GDB

### Interactive Linux 6.12 LTS

```bash
# Fetch upstream Alpine Linux 6.12 Image + initramfs + ext4 test disk into tmp/linux/
./scripts/fetch-linux.sh

# Boot 3-hart SMP Linux with user-mode networking, host directory share, and exit stats
./scripts/run-linux.sh --smp 3 --share ./src:src:ro --hostfwd tcp::8080-:80 --stats

# Optional: build and boot a persistent Alpine ext4 rootfs
./scripts/fetch-linux.sh --rootfs
./scripts/run-linux.sh --rootfs --smp 3
```

Inside interactive TTY mode: `Ctrl-A x` exits immediately, `Ctrl-A a` sends literal `0x01`, `Ctrl-A h` prints help, and `poweroff -f` / `reboot -f` trigger clean shutdown / warm reboot via OpenSBI SRST.

### Direct CLI Examples

```bash
# Run a bare-metal / riscv-tests ELF with HTIF exit detection
./build/prism-rv --kernel path/to/rv64ui-p-add --htif --stats

# Attach GDB on TCP port 1234 (pauses at entry; pass --gdb-nowait to run immediately)
./build/prism-rv --bios fw_dynamic.bin --kernel Image --initrd initramfs.cpio.gz --smp 3 --gdb 1234
# In another terminal:
riscv64-elf-gdb -ex "target remote :1234"
```

Useful debugging flags: `--trace tb,trap,irq` (or `all`), `--dump-ir`, `--dump-asm`, `--stats`, `--inline-stats`, `--dtb-dump <path>`, `--exec ir-interp`.

## System Tests & Benchmarks

See [tests/system/README.md](tests/system/README.md) for running `riscv-tests`, `xv6-riscv` (1-hart and 3-hart SMP), Linux boot/network/VirtIO-fs/rootfs suites, GDB integration tests, and side-by-side QEMU benchmarks (`scripts/bench-qemu.sh`). For architectural history and current QEMU gap tracking, see [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/QEMU_GAPS.md](docs/QEMU_GAPS.md).
