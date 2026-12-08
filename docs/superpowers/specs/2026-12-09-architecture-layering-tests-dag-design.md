# Architecture Layering, CMake Visibility Hardening, Layered Unit Tests, & CI Include-DAG Gate Design

## 1. Intent & Why

Direct dependency analysis of `src/` and `CMakeLists.txt` shows four structural layering leaks that slow incremental rebuilds and mask architectural regressions:

1. **Cyclic module include graph (`['core', 'devices', 'fs', 'ir', 'mmu']` SCC):**
   - `src/core/{fp_helpers.cpp, runtime_helpers.cpp}` physically reside inside `src/core/` despite being compiled in `prism_runtime`, creating `core -> mmu` and `core -> ir` cycles.
   - `prism_runtime` links `PRIVATE prism_ir` solely to pull `MemWidth`, `MemWidthBytes`, `Sext32`, and `NormalizeLoadValue` from `src/ir/ir_op.hpp`.
   - `src/mmu/address_space.hpp` includes `devices/device.hpp` (a 43-line pure `<cstdint>` interface), creating a `mmu <-> devices` cycle.
   - `src/loader/{boot_loader.hpp, fdt_builder.{hpp,cpp}}` include `devices/virt_map.hpp` (a 109-line pure `<cstdint>` address map), creating a header-only `loader -> devices` cross-layer edge even though `prism_loader` does not link `prism_devices`.
2. **CMake visibility & header bloat:**
   - `prism_core` links `PUBLIC spdlog::spdlog`, propagating `spdlog` transitively to all 13 static libraries and every test target even though only `prism_debug` (1 file) and `prism_machine` (3 files) use it.
   - `prism_jit` links `PUBLIC asmjit::asmjit`, even though zero files outside `src/jit/` in `src/` include `<asmjit/...>` (only `tests/unit/test_jit_runtime.cpp` includes it).
   - `src/machine/virt_board.hpp` includes 12 concrete device headers directly (2 of which — `virtio_fs.hpp` and `virtio_rng.hpp` — are completely unused in the header, and 5 more only appear behind pointers/`std::unique_ptr`).
3. **Monolithic `prism_unit_tests` & x86_64 test asymmetry:**
   - All 20 unit test files compile into a single `prism_unit_tests` binary linking all 13 static libraries, masking missing library link dependencies and forcing full relinks on any leaf edit.
   - `tests/unit/test_jit_runtime.cpp` omits x86_64 counterparts for 5 ARM64/common tests (`CompiledTbAndJitBackendInterface`, `PatchBytes`, `CodeCacheReset`, `ReuseScratchAfterCompileError`, and executing the `EXIT_TRAP` TB).
4. **No automated include-DAG enforcement:** Without a fast CI gate, new reverse edges or third-party header leaks can quietly re-enter `main`.

---

## 2. Goals, Non-Goals, & Anti-Goals

### Goals
- **Eliminate every `src/` directory cycle:**
  - Move `src/devices/device.hpp` -> `src/core/mmio_device.hpp` (updating all 10 include sites).
  - Move `src/devices/virt_map.hpp` -> `src/core/virt_map.hpp` (updating all 13 include sites).
  - Sink `MemWidth`, `MemWidthName`, `MemWidthBytes`, `Sext32`, and `NormalizeLoadValue` from `src/ir/ir_op.hpp` into `src/core/types.hpp`; remove the `enum class MemWidth` forward declaration in `src/core/runtime_helpers.hpp` and drop `PRIVATE prism_ir` from `prism_runtime`.
  - Move `src/core/{fp_helpers.cpp, runtime_helpers.cpp}` -> `src/runtime/{fp_helpers.cpp, runtime_helpers.cpp}` while keeping `src/core/runtime_helpers.hpp` in `src/core/` as the pure C-ABI contract header.
- **Tighten CMake visibility & slim `virt_board.hpp`:**
  - Remove `spdlog::spdlog` from `prism_core PUBLIC`; forward-declare `namespace spdlog { class logger; }` in `src/debug/gdb_stub.hpp` (moving `#include <spdlog/logger.h>` to `src/debug/gdb_stub.cpp`); link `PRIVATE spdlog::spdlog` on `prism_debug` and `prism_machine` only.
  - Demote `asmjit::asmjit` from `prism_jit PUBLIC` to `PRIVATE`; link `PRIVATE asmjit::asmjit` explicitly on `prism_jit_tests` (for `test_jit_runtime.cpp`).
  - Add out-of-line `~VirtBoard();` in `src/machine/virt_board.hpp` (`= default` in `virt_board.cpp`) and replace 7 device includes (`async_io_pool.hpp`, `virtio_blk.hpp`, `virtio_console.hpp`, `virtio_fs.hpp`, `virtio_mmio.hpp`, `virtio_net.hpp`, `virtio_rng.hpp`) with forward declarations, adding explicit direct includes in `virt_board.cpp`, `machine.cpp`, and `test_machine_components.cpp`.
- **Split `prism_unit_tests` into 6 layered test targets & close x86_64 `test_jit_runtime.cpp` gaps:**
  - `prism_core_tests`, `prism_frontend_ir_tests`, `prism_mmu_tests`, `prism_jit_tests`, `prism_devices_fs_net_tests`, `prism_machine_gdb_tests`, each registered via `gtest_discover_tests(...)` and linking strictly the minimal libraries its layer needs.
  - Close all 5 x86_64 test symmetry gaps in `tests/unit/test_jit_runtime.cpp` and statically verify the x86_64 branch via `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1`.
- **Add `scripts/check_include_dag.py` and wire it into `.github/workflows/ci.yml`:**
  - Enforces the exact 6-layer `src/` directory DAG allowlist, Kahn's topological acyclicity check, and third-party public-header hygiene.

### Non-Goals
- **Do NOT rename `src/core/runtime_helpers.hpp`:** Keeping it at `src/core/runtime_helpers.hpp` avoids gratuitous churn across 25 files while keeping `frontend` and `jit` cleanly depending on `core` (not `runtime`).
- **Do NOT convert `VirtBoard`'s 5 fixed peripherals (`Clint`, `Plic`, `SifiveTest`, `GoldfishRtc`, `Uart16550`) or `AddressSpace` to heap `std::unique_ptr`:** Preserves zero-overhead inline value layout while still eliminating 7 of 12 concrete device includes from `virt_board.hpp`.
- **Do NOT relocate individual test cases across existing `tests/unit/test_*.cpp` files** (e.g., `DisassemblerTest` in `test_core.cpp`, `DebugReadMmioUsesSideEffectFreePeek` in `test_mmu_tlb.cpp`): keeping test file organization intact avoids noisy test diffs while 6 layered binaries already enforce tight target boundaries.
- **Do NOT touch `tests/system/*`, `docs/ROADMAP.md`, or Track 5/6/7 work.**

### Anti-Goals
- Never allow any test count regression: total CTest test count must strictly increase (`344` + new x86_64 tests on x86_64 hosts; `344` unchanged on ARM64 hosts since hoisted `CompiledTbAndJitBackendInterface` already runs on ARM64).
- Never break `CMakePresets.json` or CI `ctest --preset` invocations (no hardcoded binary names; `gtest_discover_tests` discovers all 6 targets + `prism_diff_tests` seamlessly).

---

## 3. Global Constraints

- **C++20 & Style:** Strictly `.clang-format` compliant (`clang-format --dry-run --Werror`), logical blank lines separating distinct logical blocks, detailed comments explaining layering contracts and DAG rules.
- **Platforms & Warnings:** Zero warnings under `-Wall -Wextra -Wpedantic -Werror` (`-DPRISM_WARNINGS_AS_ERRORS=ON`) on macOS ARM64 and Linux ARM64/x86_64.
- **Verification:** Full `default`, `debug`, `asan-ubsan`, and `tsan` CTest suites (`--timeout 120`) + `python3 scripts/check_include_dag.py` + x86_64 `-fsyntax-only` check on `tests/unit/test_jit_runtime.cpp` and `src/jit/x86_64/*.cpp` 100% green.
- **Commit Hygiene:** Small, logically grouped Conventional Commits (`refactor(arch): ...`, `build(cmake): ...`, `test(cmake): ...`, `ci(lint): ...`), zero `phase*`/`track*` filler.

---

## 4. Detailed Design

### 4.1 Layering Moves & Pure `core` Base (`Task 1`)
1. **`src/devices/device.hpp` -> `src/core/mmio_device.hpp`:**
   - Pure `<cstdint>` abstract MMIO interface (`class Device` — keep class name `Device` unchanged, only relocate the header path); update banner comment and all 10 include sites (`src/mmu/address_space.hpp`, `src/devices/{clint,goldfish_rtc,plic,sifive_test,uart16550,virtio_mmio}.hpp`, `tests/unit/{test_mmu_tlb,test_translator_tb}.cpp`, `tests/diff/test_ir_vs_jit.cpp`).
2. **`src/devices/virt_map.hpp` -> `src/core/virt_map.hpp`:**
   - Pure `<cstdint>` QEMU `virt` physical memory map & IRQ table (`prism::virt_map`); update banner comment and all 13 include sites (`src/loader/{boot_loader.hpp,fdt_builder.hpp,fdt_builder.cpp}`, `src/machine/{machine.hpp,smp_coordinator.hpp,virt_board.hpp}`, `src/devices/{clint,goldfish_rtc,plic,sifive_test,uart16550,virtio_mmio}.hpp`, `tests/unit/test_machine_components.cpp`).
3. **`MemWidth` / `MemWidthName` / `MemWidthBytes` / `Sext32` / `NormalizeLoadValue` -> `src/core/types.hpp`:**
   - Move exact `constexpr` definitions from `src/ir/ir_op.hpp` into `src/core/types.hpp`, and add `#include "core/types.hpp"` to `src/ir/ir_op.hpp` (preserving the Layer 1 `ir -> {core}` DAG edge so `EvalIrAlu`'s `Sext32` calls and all 27 downstream callers continue compiling seamlessly).
   - Remove the redundant `enum class MemWidth : uint8_t;` forward declaration from `src/core/runtime_helpers.hpp:41` (`runtime_helpers.hpp` already includes `"core/types.hpp"`).
4. **`src/core/{fp_helpers.cpp, runtime_helpers.cpp}` -> `src/runtime/{fp_helpers.cpp, runtime_helpers.cpp}`:**
   - Keep `src/core/runtime_helpers.hpp` in `src/core/` (depends only on `core/types.hpp` and `core/watchpoint.hpp`).
   - Remove `#include "ir/ir_op.hpp"` from both `src/runtime/fp_helpers.cpp` and `src/runtime/runtime_helpers.cpp`.
   - In `CMakeLists.txt` (`prism_runtime`): update sources to `src/runtime/fp_helpers.cpp` and `src/runtime/runtime_helpers.cpp`, and remove `prism_ir` from `PRIVATE` links (`prism_runtime` now links `PUBLIC prism_core`, `PRIVATE berkeley-softfloat-riscv::softfloat prism_mmu prism_warnings`).

#### Resulting Strict 6-Layer `src/` Include DAG
```
Layer 0: core      -> {}
Layer 1: io        -> {core}
         fs        -> {core}
         debug     -> {core}
         ir        -> {core}
         mmu       -> {core}
Layer 2: runtime   -> {core, mmu}
         loader    -> {core, mmu}
         frontend  -> {core, ir, mmu}
         jit       -> {core, ir, mmu}
         devices   -> {core, fs, mmu}
Layer 3: net       -> {core, devices, io}
Layer 4: machine   -> {core, debug, devices, frontend, fs, io, ir, jit, loader, mmu, net}
Layer 5: . (main)  -> {core, fs, machine, net}
```
Zero cycles, zero reverse edges, zero non-CMake header back-edges.

### 4.2 CMake Visibility Hardening & `virt_board.hpp` Slimming (`Task 2`)
1. **`spdlog::spdlog` tightening:**
   - `CMakeLists.txt`: remove `spdlog::spdlog` from `prism_core PUBLIC`; add `spdlog::spdlog` under `PRIVATE` on `prism_debug` and `prism_machine`.
   - `src/debug/gdb_stub.hpp`: replace `#include <spdlog/logger.h>` with `namespace spdlog { class logger; }` (safe because `Create(...)`, ctor, and `~GdbStub()` are all out-of-line in `gdb_stub.cpp`).
   - `src/debug/gdb_stub.cpp`: add explicit `#include <spdlog/logger.h>`.
2. **`asmjit::asmjit` tightening:**
   - `CMakeLists.txt`: move `asmjit::asmjit` on `prism_jit` from `PUBLIC` to `PRIVATE`.
   - Add `asmjit::asmjit` explicitly to `prism_unit_tests` in Task 2 (then strictly to `prism_jit_tests` only when Task 3 splits `prism_unit_tests`), keeping every intermediate commit compilable.
3. **`src/machine/virt_board.hpp` slimming:**
   - Declare `~VirtBoard();` in `src/machine/virt_board.hpp` and define `VirtBoard::~VirtBoard() = default;` in `src/machine/virt_board.cpp`.
   - Remove 7 includes from `src/machine/virt_board.hpp`: `devices/async_io_pool.hpp`, `devices/virtio_blk.hpp`, `devices/virtio_console.hpp`, `devices/virtio_fs.hpp`, `devices/virtio_mmio.hpp`, `devices/virtio_net.hpp`, `devices/virtio_rng.hpp`.
   - Forward-declare `AsyncIoPool`, `NetBackend`, `VirtioBlkBackend`, `VirtioConsoleBackend`, `VirtioDeviceBackend`, `VirtioMmioDevice`, `VirtioNetBackend` in `src/machine/virt_board.hpp`.
   - Add explicit direct includes where previously relied on transitively:
     - `src/machine/virt_board.cpp`: all 7 removed headers.
     - `src/machine/machine.cpp`: `devices/virtio_console.hpp`, `devices/virtio_mmio.hpp`, `devices/virtio_net.hpp` (plus any other direct device headers used there).
     - `tests/unit/test_machine_components.cpp`: `devices/async_io_pool.hpp`, `devices/net_backend.hpp`, `devices/virtio_blk.hpp`, `devices/virtio_fs.hpp`, `devices/virtio_mmio.hpp`, `devices/virtio_net.hpp`.

### 4.3 Layered Unit Test Split & `test_jit_runtime.cpp` x86_64 Parity (`Task 3`)
1. **Six layered test executables in `CMakeLists.txt`:**
   - Define a small CMake helper `function(prism_add_unit_test_target TARGET_NAME)` encapsulating `add_executable`, `target_include_directories(... PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)`, `target_link_libraries(... PRIVATE prism_warnings GTest::gtest_main ...)`, optional `NO_STRICT_ALIASING` flag (applied only to targets needing `std::atomic_ref` on `uint8_t`-backed buffers), and `gtest_discover_tests(${TARGET_NAME})`.
   - Replace monolithic `prism_unit_tests` with:
     1. **`prism_core_tests`** (`NO_STRICT_ALIASING`): `test_core.cpp`, `test_csr_trap.cpp`, `test_fp_helpers.cpp` -> links `prism_core`, `prism_runtime`, `prism_mmu`, `prism_debug`.
     2. **`prism_frontend_ir_tests`**: `test_ir.cpp`, `test_decoder.cpp`, `test_translators.cpp`, `test_translator_tb.cpp` -> links `prism_frontend`, `prism_runtime`.
     3. **`prism_mmu_tests`** (`NO_STRICT_ALIASING`): `test_mmu_tlb.cpp` -> links `prism_mmu`, `prism_devices`.
     4. **`prism_jit_tests`**: `test_reg_alloc.cpp`, `test_jit_runtime.cpp`, `test_chaining.cpp`, `test_shared_tb_store.cpp` -> links `prism_jit`, `prism_frontend`, `prism_runtime`, `prism_mmu`, `asmjit::asmjit`.
     5. **`prism_devices_fs_net_tests`** (`NO_STRICT_ALIASING`): `test_devices.cpp`, `test_virtio_fs.cpp`, `test_net.cpp` -> links `prism_net` (which transitively exposes `prism_core`, `prism_devices`, `prism_fs`, `prism_mmu`, `prism_io`).
     6. **`prism_machine_gdb_tests`** (`NO_STRICT_ALIASING`): `test_fdt_boot.cpp`, `test_gdb_stub.cpp`, `test_machine_components.cpp`, `test_machine_elf.cpp`, `test_smp.cpp` -> links `prism_machine`, `prism_debug`, `prism_devices`, `prism_jit`, `prism_loader`, `prism_mmu`, `prism_runtime`, `elfio::elfio`.
   - Keep `prism_diff_tests` unchanged (`tests/diff/test_ir_vs_jit.cpp`).
2. **`tests/unit/test_jit_runtime.cpp` x86_64 symmetry:**
   - Hoist host-agnostic `CompiledTbAndJitBackendInterface` out of `#if defined(PRISM_HOST_ARM64)` into the common section so it executes on all hosts.
   - Add inside `#elif defined(PRISM_HOST_X86_64)`:
     1. `X86_64PatchBytesUpdatesExecutedCodeWithICacheInvalidation`: emits `mov qword ptr [r12 + 8], 11; jmp exit_epilogue` (using `x86::Assembler`), executes asserting `gpr[1] == 11`, patches the 32-bit immediate in place via `cache.PatchBytes(...)` to `99`, and re-executes asserting `gpr[1] == 99`.
     2. `X86_64CodeCacheResetPreservesDedicatedTrampolineMemory`: allocates & executes a TB, resets `CodeCache` (`UsedBytes() == 0`), emits & executes a second TB at offset `0` through the same `X86_64Trampoline`, verifying trampoline memory is completely untouched.
     3. `X86_64BackendReuseScratchCleanlyAfterCompileError`: feeds an invalid IR block (triggering `VerifyIr` failure), then compiles and executes a valid block through the same `X86_64Backend` instance asserting clean soft-reset scratch reuse.
     4. In `X86_64BackendFenceMfenceFprLiveFlagsAndEdgeCases` (`EXIT_TRAP` section): initialize `cpu.exec_budget = 10;`, execute the compiled `EXIT_TRAP` TB through `trampoline.Enter(cpu, trap_res.Value().entry)`, and verify `cpu.exit_reason == static_cast<uint64_t>(prism::JitExitReason::TRAP)`, `cpu.instret == 2`, and `cpu.exec_budget == 8`.
   - Verify the entire `tests/unit/test_jit_runtime.cpp` compiles cleanly under `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` (with vcpkg GTest + AsmJit x86 headers!).

### 4.4 CI Include-DAG & Header-Hygiene Gate (`Task 4`)
- **Create `scripts/check_include_dag.py`** (pure Python 3 stdlib, executable, zero external packages):
  - Scans every `.hpp` and `.cpp` under `src/` (stripping `//` and `/* ... */` comments so commented examples never false-positive).
  - Enforces 3 checks with clear `path:line: <reason>` diagnostics and non-zero exit on any violation:
    1. **Allowed Module DAG Edges:** Every `#include "<to_dir>/..."` where `to_dir != from_dir` and `to_dir` is a directory under `src/` must appear in `ALLOWED_EDGES[from_dir]` matching §4.1 (and any unknown new top-level `src/` subdirectory fails loudly until registered in the DAG!).
    2. **Acyclicity Check:** Runs Kahn's topological sort over `ALLOWED_EDGES` (and the observed graph) asserting zero cycles.
    3. **Third-Party Header Hygiene:**
       - Forbids `<uv.h>`, `<libslirp.h>`, `<glib.h>`, `<libfdt.h>`, `<spdlog/...>` in ANY `.hpp` under `src/`.
       - Forbids `<asmjit/...>` in ANY file outside `src/jit/`, and inside `src/jit/` permits `<asmjit/...>` ONLY in `.cpp` files and the 4 explicitly internal headers (`src/jit/jit_abi_offsets.hpp`, `src/jit/trampoline_common.hpp`, `src/jit/arm64/arm64_emitter.hpp`, `src/jit/x86_64/x86_64_emitter.hpp`).
  - Supports `--verbose` to print the verified topological order and edge summary.
- **Wire into `.github/workflows/ci.yml`:**
  - In the `format` job (renamed display name `Format & Lint (clang-format + include DAG)`), add a `Verify src/ include DAG and header hygiene` step running `python3 scripts/check_include_dag.py --verbose`.

---

## 5. Verification Plan

1. `python3 scripts/check_include_dag.py --verbose` passes (exit 0) and unit-tested mentally/locally against injected negative cases (cycle / forbidden include / `<asmjit/...>` leak).
2. `clang-format --dry-run --Werror` across all `src/` and `tests/` passes.
3. `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` passes on `tests/unit/test_jit_runtime.cpp` AND all 5 `src/jit/x86_64/*.cpp` files.
4. `ruby -ryaml -e "YAML.load_file('.github/workflows/ci.yml')"` validates CI YAML syntax cleanly.
5. All 4 CMake presets (`default`, `debug`, `asan-ubsan`, `tsan`) built with `-DPRISM_WARNINGS_AS_ERRORS=ON` pass 100% of CTest (`--timeout 120`, all 6 layered unit test binaries + `prism_diff_tests`, 344/344 on macOS ARM64).

---

## 6. Left to the Builder

- Exact argument syntax of `prism_add_unit_test_target` in `CMakeLists.txt` (e.g., `cmake_parse_arguments`).
- Exact helper function layout inside `scripts/check_include_dag.py`.
- Exact placement of the 3 new x86_64 tests inside `#elif defined(PRISM_HOST_X86_64)` in `tests/unit/test_jit_runtime.cpp`.
