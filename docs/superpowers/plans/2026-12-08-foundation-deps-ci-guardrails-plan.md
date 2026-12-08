# Foundation, Dependencies, & CI Guardrails Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pin reproducible `vcpkg` dependencies (adding `unordered-dense`, `libuv`, `libslirp`, and `dtc`/`libfdt`), harden CMake warnings with `-Werror`, eliminate raw `::usleep` and fragile fixed poll loops in unit tests, and add a deduplicated CI workflow with TSan and baseline `clang-tidy` configuration.

**Architecture:** All four new third-party libraries exist as official `vcpkg` ports at baseline `9a5dfef5d1a0438a7d24856a85bd60f309d355e9`. CMake exposes uniform `INTERFACE` wrapper targets (`prism_libuv`, `prism_libfdt`) alongside `unordered_dense::unordered_dense` and `PkgConfig::SLIRP` so subsequent migration tasks link cleanly on both macOS and Linux. Unit tests share a header-only `tests/common/wait_helpers.hpp` bounded-deadline helper, and GitHub Actions delegates vcpkg bootstrap + SHA pinning to a composite action `.github/actions/setup-vcpkg/action.yml`.

**Tech Stack:** C++20, CMake 3.24+, Ninja, `vcpkg` manifest mode (`unordered-dense` 5.3.3, `libuv` 1.53.0, `libslirp` 4.9.6, `dtc` 1.8.1), `PkgConfig`, GoogleTest, GitHub Actions, Clang TSan/ASan/UBSan, `clang-format`, `clang-tidy`.

**Spec:** Codebase health review & dependency-modernization decisions recorded in this conversation (`unordered-dense`, `libuv`, `libslirp`, `dtc`/`libfdt`, `-Werror`, TSan, and test stability hardening).

## Global Constraints

- **C++ standard & formatting:** C++20, strictly formatted with `.clang-format` (Google base, 100-col limit, 2-space indent, `SortIncludes: CaseSensitive`).
- **Code style:** Maintain logical blank lines separating distinct logical blocks inside functions/headers, and write thorough, informative comments explaining *why*, invariants, and platform nuances.
- **Commit hygiene:** Commit incrementally per logical task (small, reviewable commits). Use descriptive Conventional Commits (`build(...)`, `test(...)`, `ci(...)`, `chore(...)`). **Never** use meaningless phase/track labels (e.g., `phase1`, `track0`, `t0`) in commit messages or code comments.
- **Cross-platform:** Must configure, build, and pass CTest cleanly on macOS ARM64, Linux ARM64 (`VCPKG_FORCE_SYSTEM_BINARIES=1`), and Linux x86_64.
- **No behavioral regressions:** Existing `lwip` port and all existing `prism_unit_tests` + `prism_diff_tests` must continue to compile and pass untouched until subsequent migration tasks replace them.

## Review Focus

1. **Meson/pkg-config port resolution on macOS & Linux (`libslirp` and `dtc`/`libfdt`):** Both ports are Meson-based and ship pkg-config `.pc` files (not CMake `*Config.cmake`); `CMakeLists.txt` must fail fast at configure time if `PkgConfig::SLIRP` or `libfdt.h`+`libfdt` is missing, and CI runners must have `pkg-config` (and `meson`/`python3` on `VCPKG_FORCE_SYSTEM_BINARIES=1` Linux ARM64) installed. -> Verified in Task 1 & Task 4.
2. **Existing concurrency bugs tripping TSan before later fixes land:** Known data races in `GdbStub::client_fd_`, `HostConsole::attached_loop_`, `UserNetBackend::DetachFromEventLoop()`, `Clint::Reset()`, and `AddressSpace` may fail under `ctest --preset tsan`. Task 4 must execute `tsan` locally first, record exact failing tests if any, and configure CI so TSan runs on every PR without falsely blocking unrelated merges before concurrency fixes land (or make it strictly required if already green). -> Verified in Task 4.
3. **`-Werror` breaking third-party headers or Debug/Release warning differences:** `-Werror` must be attached strictly to `prism_warnings` (first-party targets only, never transitive `PUBLIC` onto vcpkg headers) and verified across both `default` (`RelWithDebInfo`) and `debug` presets. -> Verified in Task 2.
4. **Unbounded poll loops or TSan-induced timeouts in `tests/unit/`:** Replacing `for (i < 100)` (100 ms–500 ms) and unbounded `while (!flag)` loops with `WaitUntil(..., 5000ms)` must prevent both infinite hangs and 5–10× TSan slowdown flakes without introducing cross-thread data races in tests. -> Verified in Task 3.
5. **Reproducible `vcpkg` baseline pinning across local dev & CI:** Pinning `"builtin-baseline": "9a5dfef5d1a0438a7d24856a85bd60f309d355e9"` requires the CI `setup-vcpkg` action to check out a commit that contains that baseline (full or targeted fetch of that SHA rather than floating `--depth=1` HEAD that could break binary cache keys). -> Verified in Task 4.

---

### Task 1: Pin `vcpkg.json` Baseline & Provision New Third-Party Ports

**Files:**
- Modify: `vcpkg.json`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: Official `vcpkg` registry at commit `9a5dfef5d1a0438a7d24856a85bd60f309d355e9`.
- Produces: Pinned `vcpkg.json` manifest provisioning `dtc` (1.8.1 `libfdt`), `libslirp` (4.9.6), `libuv` (1.53.0), and `unordered-dense` (5.3.3) alongside existing dependencies; updated `.gitignore` ignoring `.cache/` and `.superpowers/`.

- [ ] **Step 1: Update `vcpkg.json` with pinned `builtin-baseline` and the 4 new dependencies**

Edit `vcpkg.json` to add `"builtin-baseline": "9a5dfef5d1a0438a7d24856a85bd60f309d355e9"` at the top level and keep the `"dependencies"` array sorted alphabetically with `"dtc"`, `"libslirp"`, `"libuv"`, and `"unordered-dense"` added (keep `"lwip"` for now until `libslirp` replaces `src/net/`).

- [ ] **Step 2: Ignore local workspace metadata directories in `.gitignore`**

Append `.cache/` and `.superpowers/` under a commented section in `.gitignore` so `clangd` caches and local workflow state never appear untracked on contributor machines.

- [ ] **Step 3: Verify `vcpkg` resolves and installs all new ports cleanly**

Run: `cmake --preset default`
Expected: Configure succeeds with exit code `0`, and `build/vcpkg_installed/` contains headers and libraries for `unordered_dense`, `uv.h`/`libuv`, `slirp/libslirp.h`/`libslirp`, and `libfdt.h`/`libfdt`. Inspect the installed `lib/pkgconfig/*.pc` and `share/*` files in `build/vcpkg_installed/` to confirm exact `pkg-config` module names (`slirp`, and whether `libfdt` ships a `.pc` file).

- [ ] **Step 4: Commit**

```bash
git add vcpkg.json .gitignore
git commit -m "build(vcpkg): pin baseline and add dtc, libslirp, libuv, and unordered-dense"
```

---

### Task 2: Verify New Dependency Targets, Add `-Werror` Option, and Clean Up `CMakeLists.txt`

**Files:**
- Modify: `CMakeLists.txt:1-47`
- Modify: `CMakeLists.txt:243-245`
- Modify: `CMakeLists.txt:380-397`

**Interfaces:**
- Consumes: Installed vcpkg packages from Task 1 (`unordered_dense`, `libuv`, `slirp`, `libfdt`).
- Produces:
  - CMake option `PRISM_WARNINGS_AS_ERRORS` (default `OFF`; adds `-Werror` to `prism_warnings` only when `ON`).
  - Verified imported/wrapper targets: `unordered_dense::unordered_dense`, `prism_libuv` (wrapping `libuv::uv_a` or `libuv::uv`), `PkgConfig::SLIRP`, and `prism_libfdt` (wrapping `PkgConfig::FDT` or `FDT_INCLUDE_DIR` + `FDT_LIBRARY`).

- [ ] **Step 1: Add `find_package` / `PkgConfig` resolution and wrapper targets in `CMakeLists.txt`**

Update `CMakeLists.txt`:
1. Replace the stale `# Locate all Phase 1 dependencies` comment with an accurate description of the vcpkg manifest dependencies.
2. Add:
   - `find_package(PkgConfig REQUIRED)`
   - `find_package(libuv CONFIG REQUIRED)`
   - `find_package(unordered_dense CONFIG REQUIRED)`
   - `pkg_check_modules(SLIRP REQUIRED IMPORTED_TARGET slirp)`
   - `libfdt` resolution: try `pkg_check_modules(FDT QUIET IMPORTED_TARGET libfdt)` first; if `TARGET PkgConfig::FDT` exists, wrap it in `add_library(prism_libfdt INTERFACE)` linking `PkgConfig::FDT`; otherwise use `find_path(PRISM_FDT_INCLUDE_DIR libfdt.h REQUIRED)` + `find_library(PRISM_FDT_LIBRARY NAMES fdt REQUIRED)` and populate `prism_libfdt` with `INTERFACE_INCLUDE_DIRECTORIES` and `INTERFACE_LINK_LIBRARIES`.
   - Create `add_library(prism_libuv INTERFACE)` selecting `libuv::uv_a` if present, else `libuv::uv` (with a `FATAL_ERROR` if neither exists).
3. Add `unordered_dense::unordered_dense`, `PkgConfig::SLIRP`, `prism_libuv`, and `prism_libfdt` to the configure-time target-verification `foreach` loop.

- [ ] **Step 2: Add `PRISM_WARNINGS_AS_ERRORS` option and remove dead arch branch in `CMakeLists.txt`**

1. Define `option(PRISM_WARNINGS_AS_ERRORS "Treat first-party compiler warnings as errors" OFF)` above `prism_warnings`, and add `$<$<BOOL:${PRISM_WARNINGS_AS_ERRORS}>:-Werror>` (or `if(PRISM_WARNINGS_AS_ERRORS) target_compile_options(prism_warnings INTERFACE -Werror) endif()`) strictly on `prism_warnings`.
2. Update stale comments at `CMakeLists.txt:82, 94, 160, 243` (mentioning Sv39/Sv48/Sv57 and ARM64/x86_64 accurately).
3. Remove the unreachable `if(_prism_host_arch MATCHES "^(arm64|aarch64|x86_64|amd64)$")` guard around `prism_diff_tests` at `CMakeLists.txt:383-397` (earlier lines 194–214 already enforce `FATAL_ERROR` for any other host architecture).

- [ ] **Step 3: Configure, build, and test both `default` and `debug` presets with `-Werror` enabled**

Run:
```bash
cmake --preset default -DPRISM_WARNINGS_AS_ERRORS=ON
cmake --build --preset default --parallel
ctest --preset default --output-on-failure -j "$(sysctl -n hw.ncpu)"
cmake --preset debug -DPRISM_WARNINGS_AS_ERRORS=ON
cmake --build --preset debug --parallel
ctest --preset debug --output-on-failure -j "$(sysctl -n hw.ncpu)"
```
Expected: Zero compiler warnings across all targets in both `RelWithDebInfo` and `Debug`; 100% of unit and diff tests pass. (If `-Werror` surfaces any latent first-party warning, fix it cleanly in this step and re-verify.)

- [ ] **Step 4: Commit**

```bash
git add CMakeLists.txt
git commit -m "build(cmake): verify new dependency targets and add -Werror option"
```

---

### Task 3: Add `tests/common/wait_helpers.hpp` & Harden Timing-Sensitive Unit Tests

**Files:**
- Create: `tests/common/wait_helpers.hpp`
- Modify: `CMakeLists.txt` (add `${CMAKE_CURRENT_SOURCE_DIR}/tests` private include dir to `prism_unit_tests` if needed, or include via `"common/wait_helpers.hpp"`)
- Modify: `tests/unit/test_gdb_stub.cpp:545-575, 745-775, 925-955, 1100-1155, 1420-1448, 1498-1560, 1625-1645`
- Modify: `tests/unit/test_machine_components.cpp:530-595, 1070-1082`
- Modify: `tests/unit/test_devices.cpp:1868-1880, 2005-2020, 2088-2098`
- Modify: `tests/unit/test_virtio_fs.cpp:1108-1122`

**Interfaces:**
- Consumes: C++20 `<chrono>`, `<thread>`.
- Produces:
  - `namespace prism::test`:
    - `template <typename Pred> [[nodiscard]] bool WaitUntil(Pred&& pred, std::chrono::milliseconds timeout = std::chrono::seconds(5), std::chrono::milliseconds poll_interval = std::chrono::milliseconds(1))` — polls `pred()` until it returns `true` or `steady_clock::now() >= deadline`, sleeping `poll_interval` between probes.
    - `void SleepMs(int64_t ms)` — thin portable wrapper over `std::this_thread::sleep_for(std::chrono::milliseconds(ms))` replacing raw POSIX `::usleep` where a deliberate elapsed-time window is required (e.g., letting a guest spin or settle into WFI before sending async Ctrl-C).

- [ ] **Step 1: Create `tests/common/wait_helpers.hpp` with thorough comments and logical blank lines**

Implement `prism::test::WaitUntil` and `prism::test::SleepMs` in `tests/common/wait_helpers.hpp` following `.clang-format` and repository header banner conventions. Expose `${CMAKE_CURRENT_SOURCE_DIR}/tests` as a `PRIVATE` include directory on `prism_unit_tests` in `CMakeLists.txt` so unit tests include `"common/wait_helpers.hpp"`.

- [ ] **Step 2: Replace raw `::usleep` and short-timeout / unbounded poll loops across unit tests**

1. **`tests/unit/test_gdb_stub.cpp`**:
   - Raise `TestRspClient::RecvPacket` and `Exchange` default `timeout_ms` from `2000` to `5000` for TSan headroom.
   - Replace the 100 ms `for (int i = 0; i < 100 ...) ::usleep(1000)` loops at lines 555–568 with `ASSERT_TRUE(prism::test::WaitUntil(...))` / `EXPECT_TRUE(prism::test::WaitUntil(...))`.
   - Replace all remaining 11 raw `::usleep(...)` calls (`933, 942, 1106, 1120, 1133, 1147, 1425, 1440, 1504, 1546, 1632`) with `prism::test::SleepMs(...)` (preserving clear comments explaining why each async Ctrl-C / late-attach / disconnect test waits briefly without reading unsynchronized guest fields from the test thread).
2. **`tests/unit/test_machine_components.cpp`**:
   - Replace the 500 ms `for (int i = 0; i < 100 ...)` loops (lines 533–535, 590–592) and the **unbounded** `while (!cb_entered.load(...))` loop (lines 552–554) and line 1076 loop with `ASSERT_TRUE(prism::test::WaitUntil(...))` / `EXPECT_TRUE(prism::test::WaitUntil(...))`.
3. **`tests/unit/test_devices.cpp` and `tests/unit/test_virtio_fs.cpp`**:
   - Replace the manual `steady_clock` + `while (...) sleep_for(1ms)` polling loops (`test_devices.cpp:1873, 2010, 2091`; `test_virtio_fs.cpp:1113`) with `ASSERT_TRUE(prism::test::WaitUntil(...))`.
   - Keep genuinely elapsed-time tests (`test_devices.cpp:893` wall-clock advance, `test_devices.cpp:2072` post-reset poison check, `test_machine_components.cpp:547` artificial callback delay, `test_machine_elf.cpp:1263` & `test_smp.cpp:657` delayed stdin feeder) untouched.

- [ ] **Step 3: Verify zero raw `::usleep` remains, formatting is clean, and tests pass**

Run:
```bash
grep -rn "usleep" tests/unit/ || echo "ZERO_USLEEP"
clang-format --dry-run --Werror tests/common/wait_helpers.hpp tests/unit/test_gdb_stub.cpp tests/unit/test_machine_components.cpp tests/unit/test_devices.cpp tests/unit/test_virtio_fs.cpp
cmake --build --preset default --parallel
ctest --preset default --output-on-failure -j "$(sysctl -n hw.ncpu)"
```
Expected: `ZERO_USLEEP`, zero `clang-format` diffs, and all unit + diff tests pass.

- [ ] **Step 4: Commit**

```bash
git add CMakeLists.txt tests/common/wait_helpers.hpp tests/unit/test_gdb_stub.cpp tests/unit/test_machine_components.cpp tests/unit/test_devices.cpp tests/unit/test_virtio_fs.cpp
git commit -m "test(common): add WaitUntil helper and harden timing-sensitive unit tests"
```

---

### Task 4: Extract CI `setup-vcpkg` Action, Enable `-Werror`, Add `.clang-tidy`, and Wire TSan CI

**Files:**
- Create: `.github/actions/setup-vcpkg/action.yml`
- Create: `.clang-tidy`
- Modify: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: Pinned vcpkg SHA `9a5dfef5d1a0438a7d24856a85bd60f309d355e9` from `vcpkg.json`; `CMakePresets.json` (`default`, `debug`, `asan-ubsan`, `tsan`); `PRISM_WARNINGS_AS_ERRORS` option from Task 2.
- Produces:
  - Reusable composite action `.github/actions/setup-vcpkg/action.yml` exporting `VCPKG_ROOT`, `VCPKG_DEFAULT_BINARY_CACHE`, and `VCPKG_COMMIT` pinned to `vcpkg.json`'s `builtin-baseline`.
  - Baseline `.clang-tidy` config targeting `bugprone-*`, `concurrency-*`, `performance-*` (with noisy/false-positive checks explicitly disabled so it is immediately actionable).
  - Deduplicated `.github/workflows/ci.yml` running `-DPRISM_WARNINGS_AS_ERRORS=ON`, installing `pkg-config` / `meson` where required by `libslirp` and `dtc`, and running a TSan step.

- [ ] **Step 1: Run `tsan` preset locally to establish ground-truth TSan status**

Run:
```bash
cmake --preset tsan -DPRISM_WARNINGS_AS_ERRORS=ON
cmake --build --preset tsan --parallel
ctest --preset tsan --output-on-failure -j "$(sysctl -n hw.ncpu)"
```
Record the exact outcome:
- **Case A (all pass):** Make the TSan CI step strictly blocking (`continue-on-error: false`).
- **Case B (only known pre-existing concurrency races from our audit fail):** Document the exact failing test names in a comment in `.github/workflows/ci.yml` and set `continue-on-error: true` on the TSan step so CI collects full TSan diagnostics immediately while remaining green until the concurrency fixes land (at which point it flips to blocking).

- [ ] **Step 2: Create `.github/actions/setup-vcpkg/action.yml` composite action**

Extract the 3× duplicated vcpkg setup + `actions/cache@v4` block into `.github/actions/setup-vcpkg/action.yml`:
- Reads `builtin-baseline` from `vcpkg.json` (using `python3` or `jq`).
- Checks out that exact SHA in `$HOME/vcpkg` (using `git init` + `git fetch --depth=1 origin "$BASELINE"` + `git checkout FETCH_HEAD` when `$VCPKG_INSTALLATION_ROOT` does not already contain the baseline commit), then bootstraps `vcpkg`.
- Sets `VCPKG_ROOT`, `VCPKG_DEFAULT_BINARY_CACHE`, and `VCPKG_COMMIT=$BASELINE` in `$GITHUB_ENV` and configures `actions/cache@v4` keyed on OS + arch + cache-prefix + `$BASELINE` + `hashFiles('vcpkg.json', 'cmake/vcpkg-ports/**')`.

- [ ] **Step 3: Create baseline `.clang-tidy` configuration**

Add `.clang-tidy` in repo root covering `bugprone-*`, `concurrency-*`, `performance-*` (excluding noisy checks such as `bugprone-easily-swappable-parameters`, `bugprone-implicit-widening-of-multiplication-result`, `bugprone-narrowing-conversions`, `bugprone-branch-clone` where emulator bit-manipulation legitimately trips them) and `HeaderFilterRegex: '^src/'`.

- [ ] **Step 4: Update `.github/workflows/ci.yml`**

1. Replace the 3 duplicated vcpkg/cache blocks across `macos-arm64`, `linux-arm64`, and `linux-x86_64` with `uses: ./.github/actions/setup-vcpkg`.
2. Ensure `macos-arm64` installs `ninja dtc pkg-config`, and Linux runners install `meson` alongside existing prerequisites (needed by `vcpkg` `dtc` and `libslirp` ports when `VCPKG_FORCE_SYSTEM_BINARIES=1`).
3. Pass `-DPRISM_WARNINGS_AS_ERRORS=ON` on all `cmake --preset ...` configure steps in CI.
4. Add a `Configure, build, and test (TSan, Clang)` step to `linux-x86_64` (and `macos-arm64` if runtime is reasonable, setting `continue-on-error` per Step 1's verified ground truth).

- [ ] **Step 5: Verify YAML syntax, formatting, and local `asan-ubsan` + `default` builds**

Run:
```bash
python3 -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml')); yaml.safe_load(open('.github/actions/setup-vcpkg/action.yml')); print('YAML_OK')"
find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
cmake --preset asan-ubsan -DPRISM_WARNINGS_AS_ERRORS=ON
cmake --build --preset asan-ubsan --parallel
ctest --preset asan-ubsan --output-on-failure -j "$(sysctl -n hw.ncpu)"
```
Expected: `YAML_OK`, zero formatting diffs, and 100% of ASan+UBSan tests pass.

- [ ] **Step 6: Commit**

```bash
git add .github/actions/setup-vcpkg/action.yml .github/workflows/ci.yml .clang-tidy
git commit -m "ci(workflow): extract setup-vcpkg action and enable -Werror and TSan"
```
