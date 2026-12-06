# Phase 6A — Linux Host Port & Cross-Platform CI Design

**Date:** 2026-12-06  
**Status:** Approved  
**Scope:** Full Linux host build & runtime verification (`aarch64` Linux JIT + `x86_64` Linux `ir-interp`/compile-check), unified `vcpkg` manifest presets, Linux test-harness portability, and GitHub Actions CI.

---

## 1. Intent & Goals

Following Tier 2 (Tracks 6–7), `prism-rv`'s JIT memory (`jit_memory_linux.cpp`), backend/trampoline abstractions (`JitTarget`), and cross-architecture `RegAlloc` are already decoupled from macOS. Phase 6A closes the remaining gap so **Linux is a first-class supported host OS** before Phase 6B (`x86_64` JIT backend) begins.

### Goals
1. **Clean Native Linux ARM64 Full Build & Execution** (verified on native ext4 inside the dedicated `prism-linux` Ubuntu 26.04 aarch64 Lima VM with GCC 15 — no building over host-shared mounts):
   - Zero compiler warnings (`-Wall -Wextra -Wpedantic`), zero C++ exceptions in `src/`, and clean `clang-format`.
   - Unified `vcpkg` manifest mode (`vcpkg.json` + `cmake/vcpkg-ports/berkeley-softfloat-riscv`) and unified `CMakePresets.json` (`default` / `debug` / `asan-ubsan` / `tsan`) working identically on macOS and Linux.
   - Explicit `Threads::Threads` linkage in `CMakeLists.txt`.
   - 100% pass across Release, Debug (`#ifndef NDEBUG`), and ASan+UBSan `ctest` (226+ tests including `prism_diff_tests`, dual-mapped `JitMemory`, `Arm64Backend`, GDB TCP loopback, SMP, and `dtc`-validated FDT tests).
   - Native Linux system-test pass: `riscv-tests` (all suites, `jit` + `ir-interp`), `xv6-riscv` (`--smp 1` & `--smp 3`), real `gdb-multiarch` end-to-end test, and OpenSBI + Linux 6.12 + BusyBox + ext4 `VirtIO-blk` boot (`--smp 1` & `--smp 3`).
2. **Linux `x86_64` Build + Non-JIT / `IR_INTERP` CTest Cleanliness (Pre-6B Bridge)**:
   - Expose `bool HostHasJitBackend() noexcept` in `src/jit/jit_target.hpp` (`true` on `PRISM_HOST_ARM64`; `false` on `PRISM_HOST_X86_64` until Phase 6B flips it to `true`).
   - Guard JIT-requiring unit tests (`test_machine_elf.cpp`, `test_smp.cpp`, `test_gdb_stub.cpp`, `test_fdt_boot.cpp`) to skip only the `ExecMode::JIT` sub-cases when `!HostHasJitBackend()` while still exercising 100% of `IR_INTERP` and host-agnostic tests, plus asserting `CreateHostJitBackend()` returns `ErrorCode::UNIMPLEMENTED`.
3. **Cross-Platform Test Harness Portability**:
   - Remove macOS Homebrew hardcodes in `tests/unit/test_fdt_boot.cpp` (`dtc` lookup across `PATH` / `/usr/bin/dtc` / `/usr/local/bin/dtc` / `/opt/homebrew/bin/dtc`), `tests/system/conftest.py` (Debian/Ubuntu OpenSBI path `/usr/lib/riscv64-linux-gnu/opensbi/generic/fw_dynamic.bin`), and `tests/system/benchmark_qemu.py` (`riscv64-linux-gnu-gcc` / `riscv64-unknown-elf-gcc` fallback).
4. **GitHub Actions CI (`.github/workflows/ci.yml`)**:
   - `format`: `clang-format --dry-run --Werror` check across `src/` and `tests/`.
   - `macos-arm64`: macOS ARM64 (`macos-15`) Release + Debug CTest with vcpkg binary caching.
   - `linux-arm64`: Ubuntu ARM64 (`ubuntu-24.04-arm`) GCC Release + Debug + ASan+UBSan CTest (full `Arm64Backend` + `prism_diff_tests` + `dtc` validation).
   - `linux-x86_64`: Ubuntu x86_64 (`ubuntu-24.04`) GCC Release build + `prism_unit_tests` (verifying `x86_64` compilation & `ir-interp`/allocator/core/MMU/device tests today, ready to flip full JIT in Phase 6B).

### Non-Goals
- No `x86_64` JIT machine-code emitter (`X86_64Backend` / `X86_64Trampoline` is Phase 6B).
- No new RISC-V ISA extensions (`Zba`/`Zbb`/`Zbc`/`Zbs` is Phase 6C).
- No Linux `apt` fallback dependency path in `CMakeLists.txt` (unified `vcpkg` manifest mode only).

---

## 2. Approaches Considered

| Approach | Description | Trade-offs | Decision |
|---|---|---|---|
| **A. Unified `vcpkg` manifest + unified presets (native VM ext4 build) + GitHub Actions CI** | Keep `vcpkg.json` + overlay port and the existing `default`/`debug`/`asan-ubsan`/`tsan` presets identical across macOS and Linux; test in `prism-linux` on a clean local ext4 copy (`~/prism-rv`) rather than over host-shared mounts; add `.github/workflows/ci.yml` covering macOS ARM64, Linux ARM64, and Linux x86_64. | One-time `vcpkg` compile in `prism-linux` (cached on VM disk afterward); zero dependency drift or preset duplication between OSes; eliminates virtiofs symlink/permission/perf hazards. | **Chosen (A+1)** |
| **B. Dual `vcpkg` + Linux `apt` system packages** | Allow `CMakeLists.txt` to fall back to `apt` packages on Linux while building `asmjit` and `berkeley-softfloat-riscv` via FetchContent. | Faster initial VM setup, but splits dependency versions, complicates CMake, and risks subtle SoftFloat/Capstone/AsmJit mismatches. | Rejected |
| **C. Defer CI until Phase 6B** | Validate only locally in `prism-linux` and defer `.github/workflows/ci.yml`. | Leaves macOS/Linux regressions unguarded during Phase 6B development. | Rejected |

---

## 3. Detailed Design

### 3.1 Build System & Presets (`CMakeLists.txt`, `CMakePresets.json`, `vcpkg.json`)
- **`CMakeLists.txt`**:
  - Add `find_package(Threads REQUIRED)` and link `Threads::Threads` `PRIVATE` on `prism_devices`, `prism_machine`, and `prism_unit_tests` (safe no-op on macOS, guarantees clean linking under all Linux glibc/TSan toolchains).
- **`CMakePresets.json`**:
  - Keep the existing unified presets (`default`, `debug`, `asan-ubsan`, `tsan`) unchanged and OS-agnostic — both macOS and Linux (including `prism-linux` native ext4 and GitHub Actions CI) run the exact same `cmake --preset default` / `debug` / `asan-ubsan` commands with `$env{VCPKG_ROOT}`.
- **`vcpkg.json`**:
  - Update description from `"on macOS Apple Silicon"` to `"on macOS and Linux (ARM64 / x86_64)"`.

### 3.2 Linux GCC 15 Compatibility Audit & Fixes (`src/`)
- Compile the full repository with GCC 15 (`-std=c++20 -Wall -Wextra -Wpedantic`) in `prism-linux` across Release, Debug, and ASan+UBSan:
  - Fix any GCC-strict missing standard headers (`<cstdint>`, `<cstring>`, `<algorithm>`, `<limits>`, etc.), signed/unsigned or `-Wpedantic` warnings, or POSIX/Linux ABI differences (e.g., `host_console.cpp` termios/signal handling, `gdb_stub.cpp` socket shutdown/poll behavior, `jit_memory_linux.cpp` / `arm64/trampoline.cpp` on Linux aarch64).
  - Verify `Arm64Trampoline` and `Arm64Backend` on Linux aarch64: `asmjit::Environment::host()` targets Linux AAPCS64 automatically; keeping `x18` reserved on Linux aarch64 as well is AAPCS64-legal and matches macOS register allocation deterministically.
  - Verify `berkeley-softfloat-riscv` overlay port compiles cleanly with GCC 15 C11 and passes all `FpHelpersTest` and `rv64uf`/`rv64ud` tests.

### 3.3 `HostHasJitBackend()` & Cross-Architecture Test Portability
- **`src/jit/jit_target.hpp`**:
  - Add `inline constexpr bool HostHasJitBackend() noexcept` returning `true` when `defined(PRISM_HOST_ARM64)` and `false` otherwise (to be flipped to `true` for `PRISM_HOST_X86_64` in Phase 6B).
- **Unit tests (`tests/unit/`)**:
  - `test_fdt_boot.cpp`: replace hardcoded `kDtcPath = "/opt/homebrew/bin/dtc"` with a helper `FindDtcExecutable()` probing `/usr/bin/dtc`, `/usr/local/bin/dtc`, `/opt/homebrew/bin/dtc`, and `PATH` entries (`getenv("PATH")`). Also skip `MachineFirmwareBootHandsOffA0A1A2AndExecutesKernel`'s JIT pass (if it uses JIT) when `!HostHasJitBackend()`.
  - `test_machine_elf.cpp`, `test_smp.cpp`, `test_gdb_stub.cpp`: when `!HostHasJitBackend()`, keep all `IR_INTERP` sub-cases running and skip only `ExecMode::JIT`-specific sub-cases via `GTEST_SKIP()` (or exclude `ExecMode::JIT` from `for (mode : ...)` loops when `!HostHasJitBackend()`), while adding an explicit test in `test_jit_runtime.cpp` verifying `!HostHasJitBackend()` hosts return `ErrorCode::UNIMPLEMENTED` from `GetSharedHostTrampoline()`.
- **System tests (`tests/system/`)**:
  - `tests/system/conftest.py`: add `/usr/lib/riscv64-linux-gnu/opensbi/generic/fw_dynamic.bin` and `/usr/share/opensbi/lp64/generic/firmware/fw_dynamic.bin` to `resolve_opensbi_bios()`.
  - `tests/system/benchmark_qemu.py`: probe `riscv64-linux-gnu-gcc` and `riscv64-unknown-elf-gcc` in addition to `riscv64-elf-gcc`.

### 3.4 GitHub Actions CI (`.github/workflows/ci.yml`)
- Trigger on `push` (`main`) and `pull_request`.
- Concurrency group canceling stale in-flight runs per branch/PR.
- Jobs:
  1. **`format`** (`ubuntu-24.04`): runs `clang-format --dry-run --Werror` on all `src/` and `tests/` `.hpp`/`.cpp` files.
  2. **`macos-arm64`** (`macos-15`): configures & builds `default` and `debug` presets with vcpkg binary cache (`actions/cache` on `~/.cache/vcpkg` or `vcpkg_installed`), runs `ctest --output-on-failure`.
  3. **`linux-arm64`** (`ubuntu-24.04-arm`): installs build prerequisites (`cmake`, `ninja-build`, `pkg-config`, `zip`, `unzip`, `curl`, `device-tree-compiler`), configures & builds `default`, `debug`, and `asan-ubsan`, runs full `ctest --output-on-failure` (226+ tests including `prism_diff_tests` & `dtc`).
  4. **`linux-x86_64`** (`ubuntu-24.04`): installs build prerequisites, configures & builds `default`, runs `ctest --output-on-failure` (verifying `x86_64` compilation + all `IR_INTERP`/core/IR/RegAlloc/MMU/device/GDB-RSP tests).

### 3.5 Native Linux Full-Stack Verification (`prism-linux` Lima VM)
- Start the existing dedicated `prism-linux` VM (Ubuntu 26.04 aarch64), install build tools (`cmake`, `ninja-build`, `pkg-config`, `curl`, `zip`, `unzip`, `git`, `device-tree-compiler`, `gdb-multiarch`, `python3-venv`, `python3-pytest`, `python3-pytest-xdist`) and bootstrap `vcpkg` at `~/vcpkg` (persisted on VM native ext4 for all future Linux testing).
- Copy the clean source tree (via `git archive` / `limactl copy` — **never** building over host-shared mounts) into `~/prism-rv` and stage guest workloads (`riscv-tests`, `xv6-riscv`, `linux`) into native `~/prism-rv-workloads` inside `prism-linux`.
- Build `default`, `debug`, and `asan-ubsan` directly inside `~/prism-rv` using the exact same `CMakePresets.json` presets as macOS and CI.
- Run inside `prism-linux`:
  1. Release, Debug, and ASan+UBSan `ctest` (100% pass, including `dtc` DTB validation).
  2. `tests/system/test_riscv_tests.py` (427/427 `jit` + `ir-interp`), `tests/system/test_gdb_stub.py` (with `gdb-multiarch`), `tests/system/test_linux_boot.py` (`--smp 1` & `--smp 3`), and `tests/system/test_xv6_smp.py` (`--smp 3`) against `~/prism-rv/build/prism-rv` and native `~/prism-rv-workloads`.
- Also run macOS Release / Debug / ASan+UBSan CTest + fast system tests to guarantee zero macOS regressions.
- Stop (do NOT delete) `prism-linux` when done.

---

## 4. Risks & Mitigations

- **Clean source sync to `prism-linux`:** Avoid building over Lima virtiofs host mounts entirely; transfer clean snapshots into `~/prism-rv` via `git archive` / `limactl copy` so `vcpkg`, Ninja, symlinks, and compiler I/O run 100% on native Linux ext4 with zero host-mount quirks.
- **Ubuntu 26.04 GCC 15 + ASan/TSan quirks:** GCC 15's `-fsanitize=address` may interact with `MAP_SHARED` `memfd_create` dual-views or `gtest_discover_tests` under ASan leak detection (`LSan`). We will verify ASan+UBSan CTest natively in `prism-linux` and document/fix any genuine issue uncovered.
- **Linux `gdb-multiarch` output formatting vs Homebrew `riscv64-elf-gdb`:** `test_gdb_stub.py` may expect minor formatting details from `riscv64-elf-gdb`; we will verify end-to-end with real `gdb-multiarch` in `prism-linux`.

---

## 5. Verification Acceptance Criteria

Phase 6A is complete when:
1. All CMake/source/test/CI changes are formatted (`clang-format --dry-run --Werror`) and committed on `main`.
2. **macOS ARM64:** Release, Debug, and ASan+UBSan CTest 100% pass + 430 fast system tests pass.
3. **Native Linux ARM64 (`prism-linux`, GCC 15):** Release, Debug, and ASan+UBSan CTest 100% pass (including `dtc` validation & `prism_diff_tests`), plus `test_riscv_tests.py`, `test_gdb_stub.py` (`gdb-multiarch`), `test_linux_boot.py`, and `test_xv6_smp.py` 100% pass.
4. **x86_64 Compile/Guard Sanity:** `jit_target.cpp` and `test_jit_runtime.cpp` verified under `-DPRISM_HOST_X86_64=1` (and `.github/workflows/ci.yml` YAML syntax validated).
5. Fresh `pro` whole-branch code review passes with zero unresolved Critical/Important issues.
