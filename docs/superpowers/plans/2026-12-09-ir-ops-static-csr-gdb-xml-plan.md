# Table-Driven IR Ops, Static `CsrBank` Table & GDB Target XML Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unify flat IR opcode definitions and semantic flags via `src/ir/ir_ops.def`, replace `CsrBank`'s per-hart dynamic `std::function` table with a zero-allocation shared `.rodata` `constexpr` function-pointer table, and extract `src/debug/gdb_target_xml.{hpp,cpp}` driven directly by static CSR metadata.

**Architecture:** Three cleanly decoupled table-driven refactors: (1) X-macro `src/ir/ir_ops.def` generates `enum class IrOp` and `kIrOpTable` in lockstep with `kShift`/`kZext32`/`kMemSlow` adopted across IR and both JIT backends; (2) `CsrBank` moves all 62 built-in CSRs into a `consteval`-validated `.rodata` table indexed by `std::array<int8_t, 4096>` while preserving `RegisterCsr` via an empty-by-default `custom_descriptors_` overlay; (3) `src/debug/gdb_target_xml.{hpp,cpp}` builds GDB XML annexes directly from `CsrBank::BuiltinCsrs()` / `CsrBank::ImplementedCsrs()` with zero live `DebugRead` side effects.

**Tech Stack:** C++20, CMake / Ninja, GoogleTest, fmt, clang-format, `scripts/check_include_dag.py`.

**Spec:** `docs/superpowers/specs/2026-12-09-ir-ops-static-csr-gdb-xml-design.md`

## Global Constraints
- Follow `.clang-format` across all modified/created C++ files (`clang-format --dry-run --Werror`).
- Use logical blank lines separating logical blocks and detailed comments explaining invariants, lifetimes, and architectural rules; zero `phase*`/`track*` jargon in commits or new comments.
- All targets must compile cleanly with `-DPRISM_WARNINGS_AS_ERRORS=ON` (`-Wall -Wextra -Wpedantic -Werror`) across `default`, `debug`, `asan-ubsan`, and `tsan`.
- `src/jit/x86_64/x86_64_folding.cpp` and `src/jit/x86_64/x86_64_lower.cpp` must pass `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` in both Debug and `-O2 -DNDEBUG` Release.
- `scripts/check_include_dag.py --verbose` must pass with 0 violations (no `fmt/` or `spdlog/` leaked into `.hpp` headers).
- Do not modify `src/core/isa_config.{hpp,cpp}` (`CsrBank::IsImplementedForIsa` stays non-`constexpr`).
- Preserve exact architectural CSR semantics, `csr_effect::*` masks, `GdbTarget` interface (`MockGdbTarget` compatibility), and GDB `regnum = 65 + csr_addr` mapping.

## Review Focus
- **`ir_optimizer.cpp` `FoldAndSimplifyPass` vs `CoalesceGprsAndInsertBarriers` invariants**: Adding `kZext32` on `ZEXT16`/`CLZ*`/`CTZ*`/`CPOP*`/`SET_COND` must set BOTH `is_sext32` and `is_zext32` without mutual exclusion, while `ZEXT32` sets ONLY `is_zext32`; in `CoalesceGprsAndInsertBarriers`, `CALL_HELPER` must remain explicitly handled BEFORE `IrOpIsGprBarrier` so `PRESERVES_GPR` keeps the read-only GPR cache warm (pinned by Task 1 `test_ir.cpp` tests).
- **`ir_interpreter.cpp` ALU dispatch completeness**: Replacing the 56 explicit unary/binary ALU `case` labels with `default:` checking `IrOpIsUnaryAlu` / `IrOpIsBinaryAlu` must behave identically for all 72 opcodes and safely ignore invalid opcodes (pinned by Task 1 `test_ir.cpp` + `prism_diff_tests`).
- **Supervisor-mode gating & custom-CSR override precedence in `CsrBank`**: When `!isa_.HasSupervisor()`, all 12 S-mode built-in CSRs must fail across `Read`, `WriteWithEffects`, `DebugRead`, `DebugWriteWithEffects`, `IsImplemented`, and `ImplementedCsrs`; when `RegisterCsr` registers a custom CSR at a built-in address, the custom descriptor must take precedence in dispatch AND appear exactly once in `ImplementedCsrs()` (pinned by Task 2 `test_csr_trap.cpp` tests).
- **Zero live `DebugRead` side effects during `MachineGdbAdapter::InitCsrList()`**: Initializing GDB CSR metadata must never invoke `mtime_source_` or runtime CSR read callbacks (pinned by Task 3 `test_gdb_stub.cpp` test with a counting `mtime` callback).
- **Zero per-hart heap allocations / memory bloat in `CsrBank`**: `CsrBank` must drop both `index_by_addr_` (8 KiB) and `descriptors_`, keeping `sizeof(CsrBank) < 2048` and `custom_descriptors_` empty in production (pinned by Task 2 `static_assert` / `test_csr_trap.cpp`).

---

### Task 1: Add `src/ir/ir_ops.def` & Adopt Enriched Flags Across IR and JIT

**Files:**
- Create: `src/ir/ir_ops.def`
- Modify: `src/ir/ir_op.hpp`
- Modify: `src/ir/ir_block.hpp` (stale PascalCase comments only)
- Modify: `src/ir/ir_optimizer.cpp`
- Modify: `src/ir/ir_interpreter.cpp`
- Modify: `src/ir/ir_printer.cpp`
- Modify: `src/jit/reg_alloc.cpp`
- Modify: `src/jit/target_reg_info.hpp`
- Modify: `src/jit/arm64/arm64_folding.cpp`
- Modify: `src/jit/x86_64/x86_64_folding.cpp`
- Modify: `src/jit/arm64/arm64_lower.cpp`
- Modify: `src/jit/x86_64/x86_64_lower.cpp`
- Modify: `tests/unit/test_ir.cpp`

**Interfaces:**
- Produces:
  - `src/ir/ir_ops.def`: X-macro table `PRISM_IR_OP(ENUM_NAME, "mnemonic", num_srcs, DST_KIND, FLAGS)` for all 72 `IrOp`s in exact existing order.
  - `ir_op_flag::kShift = 1U << 7`, `ir_op_flag::kZext32 = 1U << 8`, `ir_op_flag::kMemSlow = 1U << 9`.
  - `constexpr bool IrOpIsShift(IrOp) noexcept`, `constexpr bool IrOpIsZext32(IrOp) noexcept`, `constexpr bool IrOpIsMemSlow(IrOp) noexcept`.

- [ ] **Step 1: Create `src/ir/ir_ops.def` and refactor `src/ir/ir_op.hpp`**
  - Define all 72 ops in `src/ir/ir_ops.def` with logical section comments and blank lines:
    - Tag 10 shift/rotate ops (`SHL`, `SHR_U`, `SHR_S`, `SHL_W`, `SHR_UW`, `SHR_SW`, `ROL`, `ROR`, `ROL_W`, `ROR_W`) with `ir_op_flag::kShift`.
    - Tag 9 32-bit-zero-extended ops (`ZEXT16`, `ZEXT32`, `CLZ`, `CLZ_W`, `CTZ`, `CTZ_W`, `CPOP`, `CPOP_W`, `SET_COND`) with `ir_op_flag::kZext32`, and also tag `SET_COND` with `ir_op_flag::kSext32`.
    - Tag 3 SoftTLB ops (`GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO`) with `ir_op_flag::kMemSlow`.
  - In `src/ir/ir_op.hpp`: generate `enum class IrOp : uint8_t` (with `COUNT` sentinel) and `kIrOpTable` via `#include "ir/ir_ops.def"`, add the 3 new flags & predicates, add `consteval` / `constexpr` `static_assert` table invariant validation (`COUNT == 72`, binary/unary arity & `dst_kind`, `kShift => kBinaryAlu`, `kMemSlow => kCanTrap | kGprBarrier | kSideEffect`), and fix stale PascalCase comments in `ir_op.hpp` & `ir_block.hpp`.

- [ ] **Step 2: Adopt unified flags across IR passes (`ir_optimizer.cpp`, `ir_interpreter.cpp`, `ir_printer.cpp`)**
  - `ir_optimizer.cpp`:
    - In `FoldAndSimplifyPass`: replace `else if (IrOpIsSext32) / else if (ZEXT32) / else if (SET_COND)` with independent `if (IrOpIsSext32(inst.op))` and `if (IrOpIsZext32(inst.op))` checks in the `else` branch after `CONST_I64`/`MOV`/`GUEST_LOAD`.
    - In `CoalesceGprsAndInsertBarriers`: dispatch `IrOpIsMemSlow(inst.op)` (flush dirty, keep read cache) and, after explicit `CALL_HELPER`, `IrOpIsGprBarrier(inst.op)` (flush dirty + invalidate read cache).
  - `ir_interpreter.cpp`: replace the 56 explicit unary/binary ALU `case` labels with `default:` handling `IrOpIsUnaryAlu(inst.op)` and `IrOpIsBinaryAlu(inst.op)` via `EvalIrAlu`.
  - `ir_printer.cpp`: remove redundant explicit `case IrOp::MOV / SEXT32 / ZEXT32:` already handled by `IrOpIsUnaryAlu` in `default:`.

- [ ] **Step 3: Adopt unified flags across JIT allocator, folding, and lowering**
  - `src/jit/reg_alloc.cpp`: delete local `IsShiftOp(IrOp)`; replace with `IrOpIsShift(inst.op)` and `IrOpIsMemSlow(inst.op)`.
  - `src/jit/target_reg_info.hpp`: in `MakeX86_64TargetRegInfo()`, loop over `0..IrOp::COUNT` applying shift constraints where `IrOpIsShift(op)`.
  - `src/jit/arm64/arm64_folding.cpp` & `src/jit/x86_64/x86_64_folding.cpp`: handle `if (IrOpIsShift(inst.op))` before `switch (inst.op)` and delete the 10 explicit shift/rotate `case` arms.
  - `src/jit/arm64/arm64_lower.cpp` & `src/jit/x86_64/x86_64_lower.cpp`: replace `inst.op != IrOp::GUEST_LOAD && inst.op != IrOp::CALL_HELPER` with `!IrOpHasSideEffects(inst.op)`.

- [ ] **Step 4: Add unit tests in `tests/unit/test_ir.cpp`**
  - Verify `kIrOpTable` counts for `IrOpIsShift` (`10`), `IrOpIsZext32` (`9`), `IrOpIsMemSlow` (`3`), `IrOpIsGprBarrier` (`8`), and `SET_COND` having both `IrOpIsSext32` & `IrOpIsZext32` while `ZEXT32` has only `IrOpIsZext32`.
  - Verify `OptimizeIr` eliminates redundant `ZEXT32` after `CLZ`, `ZEXT16`, and `SET_COND`, and preserves `CALL_HELPER(PRESERVES_GPR)` GPR read-cache reuse across `CoalesceGprsAndInsertBarriers`.

- [ ] **Step 5: Verify & Commit**
  - Run `clang-format --dry-run --Werror` on all modified `.hpp`/`.cpp` files.
  - Run `python3 scripts/check_include_dag.py --verbose`.
  - Run x86_64 `-fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` (Debug & `-O2 -DNDEBUG`) on `src/jit/x86_64/x86_64_folding.cpp` and `src/jit/x86_64/x86_64_lower.cpp`.
  - Build & run `ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit with: `refactor(ir): unify IrOp definitions in ir_ops.def and adopt semantic flags`

---

### Task 2: Replace `CsrBank` Dynamic Registry with Shared `.rodata` `constexpr` Table

**Files:**
- Modify: `src/core/csr.hpp`
- Modify: `src/core/csr.cpp`
- Modify: `src/machine/gdb_adapter.cpp` (minimal update from `Descriptors()` -> `ImplementedCsrs()` so build stays green before Task 3 refines GDB XML)
- Modify: `tests/unit/test_csr_trap.cpp`

**Interfaces:**
- Produces:
  - `struct CsrMeta` (`addr`, `name`, `min_priv`, `read_only`, `required_ext`) in `src/core/csr.hpp`.
  - `CsrBank::BuiltinCsrs() noexcept` -> `std::span<const CsrMeta>` (62 built-in CSRs in `.rodata`).
  - `CsrBank::IsImplementedForIsa(const CsrMeta&, const IsaConfig&) noexcept` -> `bool`.
  - `CsrBank::IsImplemented(uint16_t addr) const noexcept` -> `bool`.
  - `CsrBank::ImplementedCsrs() const` -> `std::vector<CsrMeta>` (ISA-filtered built-ins + custom overlay, deduplicated).
  - Preserves `struct CsrDescriptor` and `Status CsrBank::RegisterCsr(CsrDescriptor desc)` via lazy `custom_descriptors_` (0 allocations in production).

- [ ] **Step 1: Update `src/core/csr.hpp`**
  - Add `struct CsrMeta`, `BuiltinCsrs()`, `IsImplementedForIsa()`, `IsImplemented()`, `ImplementedCsrs()`.
  - Remove `Descriptors()`, `index_by_addr_`, `descriptors_`, `RegisterCsrUnchecked`, `RegisterUnprivilegedCsrs`, `RegisterSupervisorCsrs`, `RegisterMachineCsrs`.
  - Add `std::vector<CsrDescriptor> custom_descriptors_;` and thin private PMP/Trigger CSR helper declarations (`ReadPmpCfg`, `WritePmpCfg`, `ReadPmpAddr`, `WritePmpAddr`, `ReadTselect`, `WriteTselect`, `ReadTdata`, `WriteTdata`, `ReadTinfo`) plus `friend struct CsrStaticTable;` (or nested `StaticCsrEntry` + static handlers) for Track 6 compatibility.

- [ ] **Step 2: Implement `.rodata` static CSR table & `consteval` index in `src/core/csr.cpp`**
  - Define `StaticCsrEntry` (`CsrMeta meta`, `uint8_t write_effects`, `CanAccessFn`, `ReadFn`, `WriteFn` — all taking `uint16_t addr`) and `constexpr std::array<StaticCsrEntry, 62> kBuiltinCsrTable` covering all 62 CSRs (6 unprivileged, 12 supervisor, 44 machine, with all 16 `pmpaddr0..15` sharing `ReadPmpAddr`/`WritePmpAddr`, `pmpcfg0/2` sharing `ReadPmpCfg`/`WritePmpCfg`, `cycle`/`time`/`instret` sharing `CanAccessCounterCsr`, and RO-zero info CSRs sharing `ReadZero`).
  - Build `kBuiltinCsrMetas` (`std::array<CsrMeta, 62>`) and `kBuiltinCsrIndex` (`std::array<int8_t, 4096>`) via `consteval` functions with `static_assert` validation of every invariant (`addr < 4096`, unique `addr`, non-empty `name`, non-null `read`, `read_only == (write == nullptr)`, `size <= 127`).
  - Update `CsrBank::CsrBank(isa)` to only initialize `isa_`, `misa_`, and call `Reset()` (0 heap allocations).
  - Update `RegisterCsr`, `Read`, `WriteWithEffects`, `DebugRead`, `DebugWriteWithEffects`, `IsImplemented`, `ImplementedCsrs` to check `custom_descriptors_` (fast-skipped when empty) before O(1) `kBuiltinCsrIndex[addr]` + `IsImplementedForIsa`.
  - Update `src/machine/gdb_adapter.cpp:83` minimally to iterate `hart0->csrs.ImplementedCsrs()` (and drop the redundant `DebugRead` check right away).

- [ ] **Step 3: Update & extend `tests/unit/test_csr_trap.cpp`**
  - Migrate line 797 from `csrs.Descriptors()` to `csrs.ImplementedCsrs()`.
  - Add tests verifying:
    - `CsrBank::BuiltinCsrs().size() == 62U` and `sizeof(CsrBank) < 2048U` (`static_assert`).
    - Exact ISA-filtered `ImplementedCsrs()` counts & membership: `rv64gc_zicntr_sstc` -> 62, `rv64imac` (with S-mode, without F/Zicntr/Sstc) -> 55, `rv64i` with S-mode disabled (`SetSupervisor(false)`) -> 44 (all 12 S-mode CSRs rejected by both `Read`/`Write` and `DebugRead`/`DebugWrite`).
    - Custom CSR registered via `RegisterCsr` overriding a built-in address (e.g. `mscratch` `0x340`) takes precedence on read/write and appears exactly once in `ImplementedCsrs()`.

- [ ] **Step 4: Verify & Commit**
  - Run `clang-format --dry-run --Werror src/core/csr.hpp src/core/csr.cpp src/machine/gdb_adapter.cpp tests/unit/test_csr_trap.cpp`.
  - Run `python3 scripts/check_include_dag.py --verbose`.
  - Build & run `ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit with: `refactor(core): replace CsrBank dynamic registry with static constexpr table`

---

### Task 3: Extract `src/debug/gdb_target_xml.{hpp,cpp}` Driven by Static CSR Metadata

**Files:**
- Create: `src/debug/gdb_target_xml.hpp`
- Create: `src/debug/gdb_target_xml.cpp`
- Modify: `CMakeLists.txt` (add `src/debug/gdb_target_xml.cpp` to `prism_debug`)
- Modify: `src/debug/gdb_stub.cpp` (delegate `GdbStub::BuildXmlDocuments()` to `BuildGdbTargetXmlMap`)
- Modify: `src/machine/gdb_adapter.cpp` (clean up comments/includes for metadata-only `InitCsrList()`)
- Modify: `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Consumes: `CsrBank::BuiltinCsrs()`, `CsrBank::IsImplementedForIsa()`, `CsrBank::ImplementedCsrs()` from Task 2; `GdbCsrEntry` and `kGdbReg*` constants from `src/debug/gdb_target.hpp`.
- Produces:
  - `std::vector<GdbCsrEntry> BuildDefaultGdbCsrList(const IsaConfig& isa)`
  - `std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap(const IsaConfig& isa, std::span<const GdbCsrEntry> csrs)`

- [ ] **Step 1: Create `src/debug/gdb_target_xml.hpp` and `src/debug/gdb_target_xml.cpp`**
  - `gdb_target_xml.hpp`: includes only `<span/string/unordered_map/vector>`, `"core/isa_config.hpp"`, `"debug/gdb_target.hpp"` (zero third-party headers).
  - `gdb_target_xml.cpp`: implements `BuildDefaultGdbCsrList(isa)` (iterates `CsrBank::BuiltinCsrs()` filtering by `CsrBank::IsImplementedForIsa(meta, isa)` and non-empty `meta.name`) and `BuildGdbTargetXmlMap(isa, csrs)` (generates `target.xml`, `riscv-64bit-cpu.xml`, optional `riscv-64bit-fpu.xml` for F/D, `riscv-64bit-virtual.xml`, and `riscv-64bit-csr.xml` with `regnum = kGdbRegCsrBase + entry.addr`).
  - Register `src/debug/gdb_target_xml.cpp` in `prism_debug` inside `CMakeLists.txt`.

- [ ] **Step 2: Simplify `src/debug/gdb_stub.cpp` and clean up `src/machine/gdb_adapter.cpp`**
  - In `src/debug/gdb_stub.cpp`: include `"debug/gdb_target_xml.hpp"`, replace the 100-line body of `GdbStub::BuildXmlDocuments()` with `xml_docs_ = BuildGdbTargetXmlMap(target_.Isa(), target_.CsrList());`.
  - In `src/machine/gdb_adapter.cpp`: ensure `InitCsrList()` clearly documents that it builds `gdb_csr_list_` purely from `hart0->csrs.ImplementedCsrs()` with zero live `DebugRead` callbacks.

- [ ] **Step 3: Add unit tests in `tests/unit/test_gdb_stub.cpp`**
  - Test `BuildDefaultGdbCsrList(isa)` across `rv64gc_zicntr_sstc` (62 CSRs, contains `fflags`/`satp`/`stimecmp`/`cycle`/`mstatus`/`pmpaddr15`), `rv64imac` (55 CSRs, excludes FP/`Zicntr`/`stimecmp`), and M/U-only `rv64i` with S-mode disabled (44 CSRs, excludes `satp`/`sstatus`/`stimecmp`).
  - Test `BuildGdbTargetXmlMap(isa, csrs)` directly: F+D emits `riscv_double` 64-bit FPU XML, F-only emits `ieee_single` 32-bit FPU XML, no-F omits `riscv-64bit-fpu.xml` and its `<xi:include>`, and `riscv-64bit-csr.xml` encodes `regnum = 65 + addr`.
  - Test that `MachineGdbAdapter` construction (`InitCsrList()`) does **not** invoke a Hart 0 `SetMtimeSource` callback (proving zero live `DebugRead` side effects).

- [ ] **Step 4: Verify & Commit**
  - Run `clang-format --dry-run --Werror src/debug/gdb_target_xml.hpp src/debug/gdb_target_xml.cpp src/debug/gdb_stub.cpp src/machine/gdb_adapter.cpp tests/unit/test_gdb_stub.cpp`.
  - Run `python3 scripts/check_include_dag.py --verbose`.
  - Build & run `ctest --preset default --output-on-failure --timeout 120 -j 8`.
  - Commit with: `refactor(debug): extract static-CSR-driven GDB target XML builder`

---

### Task 4: Whole-Branch Final Review & Full Verification Matrix

- [ ] **Step 1: Dispatch Whole-Branch Final Reviewer (`pro`)** over all Track 5B commits against the spec and plan.
- [ ] **Step 2: Run complete verification matrix**:
  - `python3 scripts/check_include_dag.py --verbose`
  - `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only`
  - `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v`
  - Repo-wide `clang-format --dry-run --Werror` across `src/` and `tests/`
  - x86_64 `-fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` on `src/jit/x86_64/*.cpp` (Debug & `-O2 -DNDEBUG` Release)
  - All 4 CMake presets (`default`, `debug`, `asan-ubsan`, `tsan`) with `-DPRISM_WARNINGS_AS_ERRORS=ON` and `ctest --output-on-failure --timeout 120 -j 8`
  - Clean `git status --short`.
