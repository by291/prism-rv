# Phase 6A — Linux Host Port & Cross-Platform CI Implementation Plan

**Design Spec:** `docs/superpowers/specs/2026-12-06-phase6a-linux-host-port-design.md`  
**Target Branch:** `main` (direct commits, zero branch creation)  
**Code Style:** `.clang-format` clean, logical blank lines separating conceptual blocks, detailed explanatory comments, zero C++ exceptions in `src/`, zero warnings under `-Wall -Wextra -Wpedantic`.

---

## Task 1 — Build Linkage, `HostHasJitBackend()`, & Cross-Platform Test Portability
- **`CMakeLists.txt`**: add `find_package(Threads REQUIRED)` and link `Threads::Threads` `PRIVATE` to `prism_devices`, `prism_machine`, and `prism_unit_tests`.
- **`vcpkg.json`**: update description to reflect macOS and Linux (ARM64 / x86_64).
- **`src/jit/jit_target.hpp`**: add `inline constexpr bool HostHasJitBackend() noexcept` (`true` on `PRISM_HOST_ARM64`, `false` on `PRISM_HOST_X86_64` until Phase 6B).
- **`tests/unit/test_fdt_boot.cpp`**: replace hardcoded `/opt/homebrew/bin/dtc` with `FindDtcExecutable()` probing `/usr/bin/dtc`, `/usr/local/bin/dtc`, `/opt/homebrew/bin/dtc`, and `PATH` entries; guard JIT execution inside `MachineFirmwareBootHandsOffA0A1A2AndExecutesKernel` when `!HostHasJitBackend()` (use `IR_INTERP` fallback or skip JIT pass).
- **`tests/unit/test_jit_runtime.cpp`**: add `#if !defined(PRISM_HOST_ARM64)` test asserting `!HostHasJitBackend()` and `GetSharedHostTrampoline()` returns `ErrorCode::UNIMPLEMENTED`.
- **`tests/unit/test_machine_elf.cpp`**, **`tests/unit/test_smp.cpp`**, **`tests/unit/test_gdb_stub.cpp`**: keep 100% of `IR_INTERP` tests active on all hosts; skip only `ExecMode::JIT` sub-cases via `GTEST_SKIP()` / loop guard when `!HostHasJitBackend()`.
- **`tests/system/conftest.py`** & **`tests/system/benchmark_qemu.py`**: add standard Linux OpenSBI (`/usr/lib/riscv64-linux-gnu/opensbi/generic/fw_dynamic.bin`, `/usr/share/opensbi/lp64/generic/firmware/fw_dynamic.bin`) and RISC-V GCC (`riscv64-linux-gnu-gcc`, `riscv64-unknown-elf-gcc`) lookup fallbacks.
- Format, build & run macOS Release CTest, commit Task 1.

## Task 2 — GitHub Actions Cross-Platform CI (`.github/workflows/ci.yml`)
- Create `.github/workflows/ci.yml` with `push` (`main`) + `pull_request` triggers, concurrency cancel-in-progress, and 4 jobs:
  1. `format` (`ubuntu-24.04`): `clang-format --dry-run --Werror` across all `src/` and `tests/` C++ sources.
  2. `macos-arm64` (`macos-15`): vcpkg cache + `default` & `debug` builds + `ctest --output-on-failure`.
  3. `linux-arm64` (`ubuntu-24.04-arm`): build prerequisites + `device-tree-compiler` + vcpkg cache + `default`, `debug`, and `asan-ubsan` builds + full `ctest --output-on-failure`.
  4. `linux-x86_64` (`ubuntu-24.04`): build prerequisites + `device-tree-compiler` + vcpkg cache + `default` build + `ctest --output-on-failure` (all non-JIT / `IR_INTERP` tests).
- Validate `.github/workflows/ci.yml` with Python YAML parser and commit Task 2.

## Task 3 — Native Linux ARM64 Full-Stack Build & Verification in `prism-linux` VM
- Start existing dedicated `prism-linux` VM (Ubuntu 26.04 aarch64, GCC 15).
- Install missing build & test packages (`cmake`, `ninja-build`, `pkg-config`, `curl`, `zip`, `unzip`, `git`, `device-tree-compiler`, `gdb-multiarch`, `python3-venv`, `python3-pytest`, `python3-pytest-xdist`) and bootstrap persistent `~/vcpkg` on native ext4.
- Copy clean repo snapshot (via `git archive` + `limactl copy`, never building over host-shared mounts) into `~/prism-rv`, and copy guest workloads (`riscv-tests`, `xv6-riscv`, `linux`) into native `~/prism-rv-workloads`.
- Configure & build `default`, `debug`, and `asan-ubsan` on native ext4 inside `~/prism-rv`; fix and commit any GCC 15 / Linux warnings, header omissions, or runtime issues back in the workspace and re-sync.
- Run and verify 100% pass inside `prism-linux`:
  - Release, Debug, and ASan+UBSan `ctest --output-on-failure -j$(nproc)` (including `dtc` validation & `prism_diff_tests`).
  - `test_riscv_tests.py` (`427/427`), `test_gdb_stub.py` (`gdb-multiarch`), `test_linux_boot.py` (`--smp 1` & `--smp 3`), and `test_xv6_smp.py` (`--smp 3`).
- Also compile-verify `jit_target.cpp`, `test_jit_runtime.cpp`, `test_machine_elf.cpp`, `test_smp.cpp`, `test_gdb_stub.cpp`, `test_fdt_boot.cpp` under `-DPRISM_HOST_X86_64=1` in `prism-linux`.
- Stop (do NOT delete) `prism-linux`.

## Task 4 — macOS Regression Suite & Fresh `pro` Whole-Branch Review
- Run `clang-format --dry-run --Werror` across all Phase 6A touched files.
- Run macOS Release / Debug / ASan+UBSan CTest (100% pass) + 430 fast system tests.
- Dispatch a fresh `pro` `research` subagent to review the entire Phase 6A diff against the spec; fix any Critical/Important findings and re-verify (including re-verifying inside `prism-linux` if any Linux-affecting code changes).
- Report final results and stop awaiting user confirmation.
