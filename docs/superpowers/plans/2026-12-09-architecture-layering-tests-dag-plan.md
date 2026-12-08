# Architecture Layering, CMake Visibility Hardening, Layered Unit Tests, & CI Include-DAG Gate Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate every inter-directory include cycle in `src/` by sinking shared contracts into `src/core/` and moving `prism_runtime` implementations to `src/runtime/`, tighten `spdlog` and `asmjit` CMake visibility, slim `src/machine/virt_board.hpp`, split monolithic `prism_unit_tests` into 6 layered test targets, close the 5 x86_64 test symmetry gaps in `tests/unit/test_jit_runtime.cpp`, and lock the strict 6-layer DAG in CI via `scripts/check_include_dag.py`.

**Architecture:**
- **Strict 6-Layer `src/` Include DAG:**
  - Layer 0: `core` -> `{}`
  - Layer 1: `io`, `fs`, `debug`, `ir`, `mmu` -> `{core}`
  - Layer 2: `runtime`, `loader` -> `{core, mmu}`; `frontend`, `jit` -> `{core, ir, mmu}`; `devices` -> `{core, fs, mmu}`
  - Layer 3: `net` -> `{core, devices, io}`
  - Layer 4: `machine` -> `{core, debug, devices, frontend, fs, io, ir, jit, loader, mmu, net}`
  - Layer 5: `.` (`main.cpp`) -> `{core, fs, machine, net}`
- **CMake Visibility & Header Slimming:** Remove `spdlog::spdlog` from `prism_core PUBLIC` (link `PRIVATE` only on `prism_debug` & `prism_machine`, forward-declaring `spdlog::logger` in `gdb_stub.hpp`), demote `asmjit::asmjit` from `prism_jit PUBLIC` to `PRIVATE` (explicitly linking it only on `prism_jit_tests`), and remove 7 concrete VirtIO/`AsyncIoPool` includes from `src/machine/virt_board.hpp` behind out-of-line `~VirtBoard();` + forward declarations.
- **Layered Unit Tests + x86_64 Parity:** Split `prism_unit_tests` into `prism_core_tests`, `prism_frontend_ir_tests`, `prism_mmu_tests`, `prism_jit_tests`, `prism_devices_fs_net_tests`, and `prism_machine_gdb_tests` (all discovered by `gtest_discover_tests`), and close all 5 x86_64 gaps in `tests/unit/test_jit_runtime.cpp`.
- **Automated Gate:** Zero-dependency Python 3 `scripts/check_include_dag.py` enforcing the exact allowed DAG edges, Kahn's acyclicity check, and third-party public-header hygiene, wired into `.github/workflows/ci.yml`'s `format` job.

**Tech Stack:** C++20, CMake + Ninja + `vcpkg`, GoogleTest, Python 3 (stdlib only), `clang-format`, GitHub Actions, macOS ARM64 & Linux ARM64/x86_64, ASan/UBSan & TSan.

**Spec:** `docs/superpowers/specs/2026-12-09-architecture-layering-tests-dag-design.md`

---

## Global Constraints

1. **Zero intermediate broken commits:** Every single task commit (Tasks 1–4) MUST compile with `-Wall -Wextra -Wpedantic -Werror` (`-DPRISM_WARNINGS_AS_ERRORS=ON`) and pass the full CTest suite.
2. **Code style & readability:**
   - Strictly match `.clang-format` (`clang-format --dry-run --Werror` on every modified/created C++ file).
   - Use **logical blank lines** separating distinct logical blocks.
   - Write **detailed comments** explaining layering contracts, visibility rules, and DAG invariants.
3. **x86_64 static verification discipline:** Always verify `tests/unit/test_jit_runtime.cpp` and `src/jit/x86_64/*.cpp` with `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` so Linux x86_64 CI stays zero-warning on the first run.
4. **Build & test execution note:** `VCPKG_ROOT` (`/Users/by291/vcpkg`) and loopback tests require running `cmake` and `ctest --timeout 120` with `BypassSandbox: true`. Always pass `--timeout 120` to `ctest`.
5. **Commit hygiene:** One clean, logically grouped Conventional Commit per task (4 implementation commits total). Never use `phase*` or `track*` labels in commit messages or code comments.

## Review Focus

- **Task 1 (Core contracts & `src/runtime/`):** `devices/device.hpp` -> `core/mmio_device.hpp` (keeping exact `class Device` name, all 10 sites updated); `devices/virt_map.hpp` -> `core/virt_map.hpp` (all 13 sites updated); `MemWidth`/`MemWidthName`/`MemWidthBytes`/`Sext32`/`NormalizeLoadValue` moved to `core/types.hpp` with `#include "core/types.hpp"` added to `src/ir/ir_op.hpp` and redundant forward decl removed from `src/core/runtime_helpers.hpp`; `src/core/{fp_helpers,runtime_helpers}.cpp` moved to `src/runtime/` with `#include "ir/ir_op.hpp"` removed and `PRIVATE prism_ir` dropped from `prism_runtime`; `src/core/runtime_helpers.hpp` stays in `src/core/`.
- **Task 2 (CMake visibility & `virt_board.hpp`):** `spdlog::spdlog` removed from `prism_core PUBLIC` and linked `PRIVATE` only on `prism_debug` & `prism_machine`; `gdb_stub.hpp` forward-declares `namespace spdlog { class logger; }` and `gdb_stub.cpp` includes `<spdlog/logger.h>`; `asmjit::asmjit` moved to `prism_jit PRIVATE` (temporarily linked to `prism_unit_tests` until Task 3 splits it); `virt_board.hpp` declares out-of-line `~VirtBoard();` (`= default` in `virt_board.cpp`) and replaces 7 device includes with forward declarations while preserving the 5 fixed peripheral value members.
- **Task 3 (6 layered test targets & x86_64 parity):** All 20 unit test files cleanly mapped across the 6 targets via `prism_add_unit_test_target(...)`, exact minimal links (only `prism_jit_tests` links `asmjit::asmjit`), exact `NO_STRICT_ALIASING` flags (`prism_core_tests`, `prism_mmu_tests`, `prism_devices_fs_net_tests`, `prism_machine_gdb_tests`), total test count preserved (`344/344` on macOS ARM64), all 5 x86_64 gaps closed in `tests/unit/test_jit_runtime.cpp` (using 2-arg `trampoline.Enter(cpu, ...)` + `static_cast<uint64_t>(prism::JitExitReason::TRAP)`), and `test_jit_runtime.cpp` passes `-fsyntax-only -DPRISM_HOST_X86_64=1 -Werror`.
- **Task 4 (`scripts/check_include_dag.py` & CI):** Pure Python 3 stdlib, strips `//` and `/* ... */` comments cleanly, enforces exact 6-layer `ALLOWED_EDGES`, rejects unregistered new top-level `src/` directories, runs Kahn's acyclicity check, enforces `<uv.h>`/`<libslirp.h>`/`<glib.h>`/`<libfdt.h>`/`<spdlog/...>`/`<asmjit/...>` header hygiene, and passes in `.github/workflows/ci.yml` (`ruby -ryaml` valid).

---

## Task 1: Sink Shared Contracts to `src/core/` & Move Runtime Implementations to `src/runtime/`

**Files:**
- Move: `src/devices/device.hpp` -> `src/core/mmio_device.hpp`
- Move: `src/devices/virt_map.hpp` -> `src/core/virt_map.hpp`
- Move: `src/core/fp_helpers.cpp` -> `src/runtime/fp_helpers.cpp`
- Move: `src/core/runtime_helpers.cpp` -> `src/runtime/runtime_helpers.cpp`
- Modify: `src/core/types.hpp` (add `MemWidth`, `MemWidthName`, `MemWidthBytes`, `Sext32`, `NormalizeLoadValue`)
- Modify: `src/core/runtime_helpers.hpp` (remove redundant `enum class MemWidth : uint8_t;` forward declaration, update banner comment)
- Modify: `src/ir/ir_op.hpp` (add `#include "core/types.hpp"`, remove moved `MemWidth`/`MemWidthName`/`MemWidthBytes`/`Sext32`/`NormalizeLoadValue` definitions)
- Modify: `CMakeLists.txt` (`prism_runtime`: update sources to `src/runtime/{fp_helpers,runtime_helpers}.cpp`, remove `prism_ir` from `PRIVATE` links)
- Update all 10 `#include "devices/device.hpp"` sites -> `#include "core/mmio_device.hpp"`:
  - `src/mmu/address_space.hpp`, `src/devices/{clint,goldfish_rtc,plic,sifive_test,uart16550,virtio_mmio}.hpp`, `tests/unit/{test_mmu_tlb,test_translator_tb}.cpp`, `tests/diff/test_ir_vs_jit.cpp`
- Update all 13 `#include "devices/virt_map.hpp"` sites -> `#include "core/virt_map.hpp"`:
  - `src/loader/{boot_loader.hpp,fdt_builder.hpp,fdt_builder.cpp}`, `src/machine/{machine.hpp,smp_coordinator.hpp,virt_board.hpp}`, `src/devices/{clint,goldfish_rtc,plic,sifive_test,uart16550,virtio_mmio}.hpp`, `tests/unit/test_machine_components.cpp`

**Steps:**

- [ ] **Step 1: Relocate `device.hpp` -> `core/mmio_device.hpp` and `virt_map.hpp` -> `core/virt_map.hpp`, updating all include sites**
  - Move `src/devices/device.hpp` -> `src/core/mmio_device.hpp` (keep exact `class Device` name unchanged; update file banner path comment).
  - Move `src/devices/virt_map.hpp` -> `src/core/virt_map.hpp` (update file banner path comment).
  - Update all 10 `#include "devices/device.hpp"` and all 13 `#include "devices/virt_map.hpp"` across `src/` and `tests/`.
  - Verify `grep -rnE "devices/(device|virt_map)\.hpp" src/ tests/` returns ZERO matches.

- [ ] **Step 2: Sink `MemWidth`, `MemWidthName`, `MemWidthBytes`, `Sext32`, and `NormalizeLoadValue` into `src/core/types.hpp`**
  - Copy those exact 5 `constexpr`/enum definitions from `src/ir/ir_op.hpp` into `src/core/types.hpp`.
  - In `src/ir/ir_op.hpp`, add `#include "core/types.hpp"` and delete the moved definitions.
  - In `src/core/runtime_helpers.hpp`, remove the now-redundant `enum class MemWidth : uint8_t;` forward declaration (`L41`).

- [ ] **Step 3: Move `src/core/{fp_helpers,runtime_helpers}.cpp` -> `src/runtime/{fp_helpers,runtime_helpers}.cpp` and update `CMakeLists.txt`**
  - Move both `.cpp` files to `src/runtime/` (updating their top banner path comments), and remove `#include "ir/ir_op.hpp"` from both files.
  - Keep `src/core/runtime_helpers.hpp` in `src/core/` unchanged in location!
  - In `CMakeLists.txt` (`prism_runtime`, lines 197–212), update sources to `src/runtime/fp_helpers.cpp` and `src/runtime/runtime_helpers.cpp`, and remove `prism_ir` from `PRIVATE` links.

- [ ] **Step 4: Format-check, build, verify across `default`, `asan-ubsan`, and `tsan`, and commit**
  - Run `clang-format --dry-run --Werror` on all touched/moved C++ files.
  - Verify x86_64 `-fsyntax-only -DPRISM_HOST_X86_64=1 -Wall -Wextra -Wpedantic -Werror` on all 5 `src/jit/x86_64/*.cpp` files.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run full `default`, `asan-ubsan`, and `tsan` CTest suites (`BypassSandbox: true`, `--timeout 120`).
  - Commit ONLY Task 1 files with exact message:
    ```bash
    git commit -m "refactor(arch): sink shared contracts to core and move runtime helpers to src/runtime"
    ```

---

## Task 2: Tighten `spdlog` & `asmjit` CMake Visibility and Slim `virt_board.hpp`

**Files:**
- Modify: `CMakeLists.txt` (remove `spdlog::spdlog` from `prism_core PUBLIC`; add `PRIVATE spdlog::spdlog` to `prism_debug` and `prism_machine`; move `asmjit::asmjit` from `prism_jit PUBLIC` to `PRIVATE`; temporarily add `asmjit::asmjit` to `prism_unit_tests` until Task 3 splits it)
- Modify: `src/debug/gdb_stub.hpp` (replace `#include <spdlog/logger.h>` with `namespace spdlog { class logger; }`)
- Modify: `src/debug/gdb_stub.cpp` (add `#include <spdlog/logger.h>`)
- Modify: `src/machine/virt_board.hpp` (declare `~VirtBoard();`, remove 7 concrete VirtIO/`AsyncIoPool` includes, add 7 forward declarations)
- Modify: `src/machine/virt_board.cpp` (add `VirtBoard::~VirtBoard() = default;` and direct `#include`s for the 7 removed headers)
- Modify: `src/machine/machine.cpp` (add explicit direct device `#include`s previously pulled transitively via `virt_board.hpp`)
- Modify: `tests/unit/test_machine_components.cpp` (add explicit direct device `#include`s previously pulled transitively via `virt_board.hpp`)

**Steps:**

- [ ] **Step 1: Tighten `spdlog` & `asmjit` visibility**
  - In `src/debug/gdb_stub.hpp`: replace `#include <spdlog/logger.h>` with `namespace spdlog { class logger; }`.
  - In `src/debug/gdb_stub.cpp`: add `#include <spdlog/logger.h>`.
  - In `CMakeLists.txt`:
    - Remove `spdlog::spdlog` from `prism_core PUBLIC`.
    - Add `spdlog::spdlog` under `PRIVATE` on `prism_debug` and `prism_machine`.
    - Move `asmjit::asmjit` on `prism_jit` from `PUBLIC` to `PRIVATE`.
    - Add `asmjit::asmjit` under `PRIVATE` on `prism_unit_tests` (for `tests/unit/test_jit_runtime.cpp`; Task 3 will isolate it strictly to `prism_jit_tests`).

- [ ] **Step 2: Slim `src/machine/virt_board.hpp`**
  - Add out-of-line `~VirtBoard();` in `src/machine/virt_board.hpp` and `VirtBoard::~VirtBoard() = default;` in `src/machine/virt_board.cpp`.
  - Remove 7 includes from `src/machine/virt_board.hpp`: `devices/async_io_pool.hpp`, `devices/virtio_blk.hpp`, `devices/virtio_console.hpp`, `devices/virtio_fs.hpp`, `devices/virtio_mmio.hpp`, `devices/virtio_net.hpp`, `devices/virtio_rng.hpp`.
  - Forward-declare `AsyncIoPool`, `NetBackend`, `VirtioBlkBackend`, `VirtioConsoleBackend`, `VirtioDeviceBackend`, `VirtioMmioDevice`, `VirtioNetBackend` in `src/machine/virt_board.hpp`.
  - Keep the 5 fixed peripherals (`Clint`, `Plic`, `SifiveTest`, `GoldfishRtc`, `Uart16550`) + `AddressSpace` as value members.
  - Add direct `#include`s in `src/machine/virt_board.cpp`, `src/machine/machine.cpp`, and `tests/unit/test_machine_components.cpp` for any device headers they directly use.

- [ ] **Step 3: Format-check, build, verify across `default`, `asan-ubsan`, and `tsan`, and commit**
  - Run `clang-format --dry-run --Werror` on all touched C++ files.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and run full `default`, `asan-ubsan`, and `tsan` CTest suites (`BypassSandbox: true`, `--timeout 120`).
  - Commit ONLY Task 2 files with exact message:
    ```bash
    git commit -m "build(cmake): tighten spdlog and asmjit visibility and slim virt_board.hpp"
    ```

---

## Task 3: Split `prism_unit_tests` into 6 Layered Targets & Close x86_64 JIT Test Gaps

**Files:**
- Modify: `CMakeLists.txt` (replace monolithic `prism_unit_tests` with `prism_add_unit_test_target` helper + 6 layered unit test executables registered via `gtest_discover_tests`)
- Modify: `tests/unit/test_jit_runtime.cpp` (hoist `CompiledTbAndJitBackendInterface` to common section; add x86_64 `PatchBytes`, `CodeCacheReset`, `ReuseScratchAfterCompileError` tests; execute `EXIT_TRAP` TB in `X86_64BackendFenceMfenceFprLiveFlagsAndEdgeCases` with 2-arg `trampoline.Enter` and `JitExitReason::TRAP`)

**Steps:**

- [ ] **Step 1: Split `prism_unit_tests` into 6 layered targets in `CMakeLists.txt`**
  - Add `function(prism_add_unit_test_target TARGET_NAME)` using `cmake_parse_arguments(ARG "NO_STRICT_ALIASING" "" "SOURCES;LIBS" ${ARGN})`:
    - `add_executable(${TARGET_NAME} ${ARG_SOURCES})`
    - `target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)`
    - If `ARG_NO_STRICT_ALIASING`, `target_compile_options(${TARGET_NAME} PRIVATE -fno-strict-aliasing)`
    - `target_link_libraries(${TARGET_NAME} PRIVATE ${ARG_LIBS} prism_warnings GTest::gtest_main)`
    - `gtest_discover_tests(${TARGET_NAME})`
  - Define the exact 6 targets:
    1. `prism_core_tests` (`NO_STRICT_ALIASING`): `test_core.cpp`, `test_csr_trap.cpp`, `test_fp_helpers.cpp` -> `prism_core`, `prism_runtime`, `prism_mmu`, `prism_debug`.
    2. `prism_frontend_ir_tests`: `test_ir.cpp`, `test_decoder.cpp`, `test_translators.cpp`, `test_translator_tb.cpp` -> `prism_frontend`, `prism_runtime`.
    3. `prism_mmu_tests` (`NO_STRICT_ALIASING`): `test_mmu_tlb.cpp` -> `prism_mmu`, `prism_devices`.
    4. `prism_jit_tests`: `test_reg_alloc.cpp`, `test_jit_runtime.cpp`, `test_chaining.cpp`, `test_shared_tb_store.cpp` -> `prism_jit`, `prism_frontend`, `prism_runtime`, `prism_mmu`, `asmjit::asmjit`.
    5. `prism_devices_fs_net_tests` (`NO_STRICT_ALIASING`): `test_devices.cpp`, `test_virtio_fs.cpp`, `test_net.cpp` -> `prism_net`.
    6. `prism_machine_gdb_tests` (`NO_STRICT_ALIASING`): `test_fdt_boot.cpp`, `test_gdb_stub.cpp`, `test_machine_components.cpp`, `test_machine_elf.cpp`, `test_smp.cpp` -> `prism_machine`, `prism_debug`, `prism_devices`, `prism_jit`, `prism_loader`, `prism_mmu`, `prism_runtime`, `elfio::elfio`.
  - Keep `prism_diff_tests` unchanged.

- [ ] **Step 2: Close all 5 x86_64 symmetry gaps in `tests/unit/test_jit_runtime.cpp`**
  - Hoist `CompiledTbAndJitBackendInterface` out of `#if defined(PRISM_HOST_ARM64)` into the common section right after `CodeCacheEmitAlignmentCapacityAndPatchGuards`.
  - Add 3 new x86_64 tests inside `#elif defined(PRISM_HOST_X86_64)`:
    1. `X86_64PatchBytesUpdatesExecutedCodeWithICacheInvalidation` (emits `mov qword ptr [r12 + 8], 11; jmp exit_epilogue`, verifies `gpr[1] == 11`, patches the 32-bit immediate in place via `cache.PatchBytes(...)` to `99`, re-executes and verifies `gpr[1] == 99`).
    2. `X86_64CodeCacheResetPreservesDedicatedTrampolineMemory` (executes TB, calls `cache.Reset()`, verifies `UsedBytes() == 0`, emits & executes second TB at offset `0` through the same `X86_64Trampoline`).
    3. `X86_64BackendReuseScratchCleanlyAfterCompileError` (compiles invalid IR block triggering `VerifyIr` failure, then compiles & executes valid block on the same `X86_64Backend` instance).
  - In `X86_64BackendFenceMfenceFprLiveFlagsAndEdgeCases` (`EXIT_TRAP` section, around line 2275): initialize `CpuState trap_cpu{}; trap_cpu.exec_budget = 10;`, call 2-arg `trampoline.Enter(trap_cpu, trap_res.Value().entry);`, and assert `trap_cpu.exit_reason == static_cast<uint64_t>(prism::JitExitReason::TRAP)`, `trap_cpu.instret == 2ULL`, and `trap_cpu.exec_budget == 8`.
  - Statically compile-check the ENTIRE `tests/unit/test_jit_runtime.cpp` under `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1 -Isrc -Ibuild/vcpkg_installed/arm64-osx/include` (in both Debug and `-DNDEBUG` Release)!

- [ ] **Step 3: Format-check, build, verify across `default`, `asan-ubsan`, and `tsan`, and commit**
  - Run `clang-format --dry-run --Werror tests/unit/test_jit_runtime.cpp`.
  - Build with `-DPRISM_WARNINGS_AS_ERRORS=ON` and verify ALL 6 unit test binaries + `prism_diff_tests` are built and `ctest --output-on-failure --timeout 120 -j 8` passes **344/344** across `default`, `asan-ubsan`, and `tsan` (`BypassSandbox: true`).
  - Commit ONLY Task 3 files with exact message:
    ```bash
    git commit -m "test(cmake): split prism_unit_tests into 6 layered targets and close x86_64 JIT test gaps"
    ```

---

## Task 4: Add `scripts/check_include_dag.py` and Wire into CI

**Files:**
- Create: `scripts/check_include_dag.py` (executable Python 3 script using stdlib only)
- Modify: `.github/workflows/ci.yml` (add `Verify src/ include DAG and header hygiene` step to `format` job)

**Steps:**

- [ ] **Step 1: Create `scripts/check_include_dag.py`**
  - Pure Python 3 stdlib (`argparse`, `collections`, `pathlib`, `re`, `sys`).
  - Strips `//` line comments and `/* ... */` block comments while preserving line numbers so commented `#include` examples never false-positive.
  - Defines the exact 6-layer `ALLOWED_EDGES` allowlist for every `src/` subdirectory (`core`, `io`, `fs`, `debug`, `ir`, `mmu`, `runtime`, `loader`, `frontend`, `jit`, `devices`, `net`, `machine`, `.`).
  - Fails loudly if an unregistered top-level directory appears under `src/` (forcing explicit architectural registration).
  - Runs Kahn's topological sort over both `ALLOWED_EDGES` and the observed graph to guarantee zero cycles.
  - Enforces third-party public-header hygiene:
    - Forbids `<uv.h>`, `<libslirp.h>`, `<glib.h>`, `<libfdt.h>`, and `<spdlog/...>` in ANY `.hpp` under `src/`.
    - Forbids `<asmjit/...>` in ANY file outside `src/jit/`, and inside `src/jit/` permits `<asmjit/...>` ONLY in `.cpp` files and the 4 explicitly internal headers (`src/jit/jit_abi_offsets.hpp`, `src/jit/trampoline_common.hpp`, `src/jit/arm64/arm64_emitter.hpp`, `src/jit/x86_64/x86_64_emitter.hpp`).
  - Supports `--verbose` to print the verified topological order, edge counts, and hygiene summary, and `--src-root` for self-testing.
  - Mark `chmod +x scripts/check_include_dag.py`.

- [ ] **Step 2: Wire into `.github/workflows/ci.yml` and verify both positive & negative cases**
  - Update `.github/workflows/ci.yml`'s `format` job display name to `Format & Lint (clang-format + include DAG)` and add:
    ```yaml
      - name: Verify src/ include DAG and header hygiene
        run: python3 scripts/check_include_dag.py --verbose
    ```
  - Validate `.github/workflows/ci.yml` with `ruby -ryaml -e "YAML.load_file('.github/workflows/ci.yml'); puts 'YAML_OK'"`.
  - Run `python3 scripts/check_include_dag.py --verbose` against the live repo (must exit 0).
  - Test `scripts/check_include_dag.py --src-root <tmp_dir>` against temporary negative fixtures (a forbidden reverse edge, an unregistered directory, a `<spdlog/...>` leak in a `.hpp`, an `<asmjit/...>` leak in a public JIT header) to prove every failure path returns non-zero cleanly (delete temp dir immediately after!).

- [ ] **Step 3: Commit**
  - Stage ONLY `scripts/check_include_dag.py` and `.github/workflows/ci.yml` and commit:
    ```bash
    git commit -m "ci(lint): add include DAG and header hygiene gate script"
    ```

---

## Final Verification Gate (After All 4 Tasks + Whole-Branch Review)

- [ ] Run `python3 scripts/check_include_dag.py --verbose`.
- [ ] Run `clang-format --dry-run --Werror` across all `src/` and `tests/` files.
- [ ] Configure, build (`-DPRISM_WARNINGS_AS_ERRORS=ON`), and run full `ctest --output-on-failure --timeout 120 -j 8` across all 4 presets:
  1. `default`
  2. `debug`
  3. `asan-ubsan`
  4. `tsan`
- [ ] Verify `git status` is clean and `git log --oneline -n 6` shows clean Conventional Commits.

---

## Self-Review

- **Spec coverage:** Every single requirement in `docs/superpowers/specs/2026-12-09-architecture-layering-tests-dag-design.md` (§4.1–§4.4, §5, including all 3 builder-check catches) maps cleanly to Tasks 1–4.
- **Standalone compilability:** Task 2 temporarily links `asmjit::asmjit` to `prism_unit_tests` so Task 2 compiles cleanly before Task 3 splits `prism_unit_tests` into 6 layered targets. Every single intermediate commit compiles with `-Werror` and passes 100% of CTest.
- **Zero scope creep:** `src/core/runtime_helpers.hpp` stays in place, `VirtBoard`'s 5 fixed peripherals stay value members, and existing unit tests stay in their current files.
