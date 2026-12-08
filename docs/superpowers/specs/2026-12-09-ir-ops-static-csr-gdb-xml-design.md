# Table-Driven IR Ops (`ir_ops.def`), Static `CsrBank` Table & GDB Target XML Design

**Date:** 2026-12-09
**Scope:** Track 5B — X-macro single source of truth for flat IR opcodes (`src/ir/ir_ops.def`) with enriched semantic flags (`kShift`, `kZext32`, `kMemSlow`) adopted across IR/JIT passes; zero-allocation `constexpr` static CSR dispatch table in `src/core/csr.{hpp,cpp}`; and static-table-driven GDB Target XML generation (`src/debug/gdb_target_xml.{hpp,cpp}`).

---

## 1. Intent & Why

Three core metadata registries in `prism-rv` currently suffer from parallel-definition drift, unnecessary runtime overhead, or side-effectful discovery:

1. **Flat IR opcodes (`src/ir/ir_op.hpp`)**:
   - `enum class IrOp : uint8_t` (72 enumerators) and `kIrOpTable` (72 `IrOpDesc` rows) are maintained as two separate parallel lists; inserting or reordering in one silently misaligns the other.
   - Missing semantic flags force downstream passes to duplicate opcode whitelists:
     - The 10 shift/rotate ops (`SHL..SHR_SW`, `ROL..ROR_W`) are hand-listed identically in **4 files** (`reg_alloc.cpp`, `target_reg_info.hpp`, `arm64_folding.cpp`, `x86_64_folding.cpp`).
     - SoftTLB memory ops (`GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO`) are hand-checked in `reg_alloc.cpp` and `ir_optimizer.cpp`.
     - `ir_optimizer.cpp` uses a mutually exclusive `else if` chain for `IrOpIsSext32` vs `ZEXT32` vs `SET_COND`, leaving `is_zext32` unset for `ZEXT16`, `CLZ*`, `CTZ*`, and `CPOP*`.
     - `ir_op_flag::kGprBarrier` is populated for 8 ops but never read anywhere.
     - `ir_interpreter.cpp` hand-lists all 14 unary and 42 binary ALU `case` labels instead of dispatching via `IrOpIsUnaryAlu` / `IrOpIsBinaryAlu`.
     - Both JIT lowering backends (`arm64_lower.cpp`, `x86_64_lower.cpp`) manually check `op != GUEST_LOAD && op != CALL_HELPER` instead of `!IrOpHasSideEffects(op)`.

2. **`CsrBank` per-hart dynamic registry (`src/core/csr.{hpp,cpp}`)**:
   - Every `CsrBank` instance allocates a per-hart `std::array<int16_t, 4096> index_by_addr_` (**8 KiB**) and a heap `std::vector<CsrDescriptor> descriptors_` (**62 entries × 4 `std::function`s ≈ 12 KiB + 6–7 reallocations per hart**), even though the 62 built-in RV64 CSRs are completely static and identical across all harts.
   - Moving the 62 built-in CSRs into a shared process-wide `.rodata` `constexpr` table using plain function pointers eliminates **~20 KiB and all heap allocations per hart** while catching duplicate addresses or missing handlers at compile time.

3. **GDB Target XML & CSR discovery (`src/debug/gdb_stub.cpp`, `src/machine/gdb_adapter.cpp`)**:
   - `MachineGdbAdapter::InitCsrList()` currently discovers which CSRs are active by calling live `hart0->csrs.DebugRead(desc.addr, hart0->cpu)` on every descriptor — invoking runtime callbacks like `ReadMtime()` and `EffectiveMip()` just to check ISA availability.
   - `GdbStub::BuildXmlDocuments()` embeds ~100 lines of XML assembly inline inside the 1,239-line `gdb_stub.cpp`.
   - Extracting pure `src/debug/gdb_target_xml.{hpp,cpp}` driven directly by `CsrBank`'s static metadata (`CsrMeta` + `IsImplementedForIsa`) removes live read side effects and makes adding a CSR to `CsrBank` automatically publish it to GDB.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. Create `src/ir/ir_ops.def` as the single X-macro source of truth generating both `enum class IrOp : uint8_t` and `kIrOpTable` in lockstep.
2. Add `ir_op_flag::kShift`, `ir_op_flag::kZext32`, and `ir_op_flag::kMemSlow` (with `IrOpIsShift`, `IrOpIsZext32`, `IrOpIsMemSlow`), plus `kSext32 | kZext32` on `SET_COND` and `kZext32` on `ZEXT16`/`ZEXT32`/`CLZ*`/`CTZ*`/`CPOP*`.
3. Adopt the unified `IrOp` flags across `ir_optimizer.cpp`, `ir_interpreter.cpp`, `ir_printer.cpp`, `reg_alloc.cpp`, `target_reg_info.hpp`, `arm64_folding.cpp`, `x86_64_folding.cpp`, `arm64_lower.cpp`, and `x86_64_lower.cpp`, actively enforcing `kGprBarrier` in `ir_optimizer.cpp`.
4. Replace `CsrBank`'s per-hart `index_by_addr_` + `descriptors_` dynamic `std::function` table with a shared `.rodata` `constexpr` `StaticCsrEntry` table (62 built-in CSRs using plain function pointers) and a `consteval`-validated `constexpr std::array<int8_t, 4096>` lookup table (**0 heap allocations per hart** in production).
5. Preserve `CsrBank::RegisterCsr(CsrDescriptor)` via an empty-by-default `custom_descriptors_` overlay vector so dynamic test CSRs (including overriding built-in addresses) continue working with zero production cost.
6. Keep PMP (`pmpcfg0/2`, `pmpaddr0..15`) and Trigger (`tselect`, `tdata1..3`, `tinfo`) CSR handlers routed through thin `CsrBank` member functions so Track 6's `PmpUnit`/`TriggerUnit` extraction requires zero changes to the static CSR table.
7. Extract `src/debug/gdb_target_xml.{hpp,cpp}` (`BuildGdbTargetXmlMap`, `BuildDefaultGdbCsrList`), switch `GdbStub::BuildXmlDocuments()` to it, and switch `MachineGdbAdapter::InitCsrList()` to pure metadata enumeration (`hart0->csrs.ImplementedCsrs()`) with zero live `DebugRead` calls.

### Non-Goals
- **Extracting `PmpUnit` or `TriggerUnit` from `CsrBank`**: deferred to Track 6A (Track 5B only keeps CSR callbacks compatible with that split).
- **Adding new IR opcodes or new CSRs** (e.g., `mhpmcounter*`, vector CSRs): out of scope.
- **Replacing exhaustive JIT `EmitInstBody` domain switches**: `arm64_lower.cpp` and `x86_64_lower.cpp` keep their no-`default:` `switch (inst.op)` routers so `-Wswitch -Werror` continues to enforce JIT backend coverage of every `IrOp`.
- **Changing `GdbTarget` virtual interface** (`CsrList()` still returns `std::span<const GdbCsrEntry>` so `MockGdbTarget` in `test_gdb_stub.cpp` keeps injecting synthetic CSRs like `csr#$special` for RSP escape testing).

### Anti-Goals
- Do **not** use Python build-time codegen for `ir_ops.def` or `CsrBank` where standard C++20 X-macro / `consteval` tables achieve the same guarantee with zero build overhead.
- Do **not** weaken `scripts/check_include_dag.py` (`debug -> core` and `ir -> core` are already valid Layer 1 -> Layer 0 edges).
- Do **not** alter any architectural CSR read/write semantics, privilege checks, `csr_effect::*` masks, or GDB `regnum` assignments (`65 + csr_addr`).

---

## 3. Constraints

1. **Include-DAG Gate (`scripts/check_include_dag.py`)**:
   - `src/ir/ir_ops.def` is included from `src/ir/ir_op.hpp` as `"ir/ir_ops.def"` (intra-module `ir -> ir`; `.def` is not scanned as `.hpp`/`.cpp`, and `ir_op.hpp` remains Layer 1 -> Layer 0 `core`).
   - `src/debug/gdb_target_xml.hpp` may only include `core/*` and `debug/*` (Layer 1 -> Layer 0; no `spdlog/`, `fmt/` in `.hpp`, no `machine/`). `fmt/format.h` stays confined to `src/debug/gdb_target_xml.cpp`.
2. **Compiler & Sanitizer Gates**:
   - Must compile cleanly under `-DPRISM_WARNINGS_AS_ERRORS=ON` (`-Wall -Wextra -Wpedantic -Werror`) across Clang and GCC, Debug and Release, ASan+UBSan, and TSan.
   - `src/jit/x86_64/x86_64_folding.cpp` and `src/jit/x86_64/x86_64_lower.cpp` must be syntax-verified locally on macOS ARM64 with `clang++ -fsyntax-only -DPRISM_HOST_X86_64=1 -Wall -Wextra -Wpedantic -Werror` (Debug + `-O2 -DNDEBUG`).
3. **Supervisor-Mode CSR Gating Invariant**:
   - Verified in `src/core/csr.cpp`: all **12** S-mode CSRs (`sstatus`, `sie`, `stvec`, `scounteren`, `senvcfg`, `sscratch`, `sepc`, `scause`, `stval`, `sip`, `stimecmp`, `satp`) are the exact set of built-in CSRs with `min_priv == PrivMode::SUPERVISOR`. When `!isa.HasSupervisor()`, all 12 must be treated as unimplemented across `Read`, `WriteWithEffects`, `DebugRead`, `DebugWriteWithEffects`, `IsImplemented`, `ImplementedCsrs`, and `BuildDefaultGdbCsrList`.

---

## 4. Approaches Considered

### 4.1 `IrOp` Single Source of Truth

| Approach | Description | Trade-offs |
|---|---|---|
| **X-macro `src/ir/ir_ops.def` (Selected)** | `PRISM_IR_OP(ENUM, NAME, NUM_SRCS, DST_KIND, FLAGS)` included twice in `src/ir/ir_op.hpp` to emit `enum class IrOp` and `kIrOpTable`. | Zero build-system complexity, instant compile-time lockstep, readable tabular layout, zero external tooling. |
| **Python codegen (Rejected)** | Generate `ir_op_gen.hpp` from a `.def` file via CMake. | Over-engineered for 72 flat metadata rows that have no bit-pattern math, overlap solver, or test-encoder synthesis. |

### 4.2 Static `CsrBank` Table & Custom CSR Support

| Approach | Description | Trade-offs |
|---|---|---|
| **Static `.rodata` function-pointer table + lazy `custom_descriptors_` overlay (Selected)** | All 62 built-in CSRs live in one `constexpr` table in `src/core/csr.cpp` indexed by a `consteval` `std::array<int8_t, 4096>`. `RegisterCsr` stores overrides/extensions in an empty-by-default `std::vector<CsrDescriptor> custom_descriptors_`. | 0 heap allocations & > 20 KiB saved per hart in production; compile-time duplicate/null validation; 100% compatible with existing `RegisterCsr` unit tests and future Track 6 `PmpUnit`/`TriggerUnit` delegation. |
| **Remove `RegisterCsr` completely (Rejected)** | Delete dynamic registration and rewrite custom-CSR tests. | Breaks intentional extensibility API tested in `test_csr_trap.cpp` (`0x8F0`, `0x8F1`) for negligible gain (an empty `std::vector` is 24 bytes and 0 allocations). |

### 4.3 GDB Target XML Construction

| Approach | Description | Trade-offs |
|---|---|---|
| **Extract `src/debug/gdb_target_xml.{hpp,cpp}` driven by `CsrBank::BuiltinCsrs()` + `CsrBank::ImplementedCsrs()` (Selected)** | Pure XML builders in `prism_debug`; `BuildDefaultGdbCsrList(isa)` reads `CsrBank::BuiltinCsrs()`; `MachineGdbAdapter::InitCsrList()` reads `hart0->csrs.ImplementedCsrs()`. | Eliminates live `DebugRead` side effects (`ReadMtime`/`EffectiveMip`), slims `gdb_stub.cpp` by ~100 lines, makes XML generation directly unit-testable, and keeps `MockGdbTarget` working untouched. |
| **Keep XML building inline in `GdbStub` (Rejected)** | Only replace `InitCsrList()` loop. | Leaves 100 lines of unrelated XML string formatting inside `gdb_stub.cpp` and prevents direct unit testing of static-CSR-to-XML generation without spinning up a full `GdbStub`. |

---

## 5. Detailed Design

### 5.1 `src/ir/ir_ops.def` & `src/ir/ir_op.hpp`

#### Macro Schema (`src/ir/ir_ops.def`)
Each row invokes:
```cpp
PRISM_IR_OP(ENUM_NAME, "mnemonic", num_srcs, IrOpDstKind::<KIND>, <flags_expr>)
```
All 72 existing opcodes remain in their exact current order (so `CONST_I64 = 0` .. `FENCE = 71`, `COUNT = 72`, and every mnemonic string is preserved byte-for-byte).

#### New Semantic Flags (`namespace prism::ir_op_flag` in `src/ir/ir_op.hpp`)
| Flag | Bit | Tagged Opcodes | Predicate |
|---|---|---|---|
| `kShift` | `1U << 7` | 10 ops: `SHL`, `SHR_U`, `SHR_S`, `SHL_W`, `SHR_UW`, `SHR_SW`, `ROL`, `ROR`, `ROL_W`, `ROR_W` | `IrOpIsShift(IrOp)` |
| `kZext32` | `1U << 8` | 9 ops: `ZEXT16`, `ZEXT32`, `CLZ`, `CLZ_W`, `CTZ`, `CTZ_W`, `CPOP`, `CPOP_W`, `SET_COND` | `IrOpIsZext32(IrOp)` |
| `kMemSlow` | `1U << 9` | 3 ops: `GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO` | `IrOpIsMemSlow(IrOp)` |

Additionally, `SET_COND` receives `ir_op_flag::kSext32 | ir_op_flag::kZext32` (since its result is strictly `0` or `1`, satisfying both 32-bit sign- and zero-extension invariants).

Compile-time sanity `static_assert`s in `src/ir/ir_op.hpp` verify:
- `kIrOpTable.size() == static_cast<size_t>(IrOp::COUNT)` (guaranteed by X-macro, plus `COUNT == 72` sanity).
- Every `kBinaryAlu` op has `num_srcs == 2` and `dst_kind == REQUIRED`; every `kUnaryAlu` op has `num_srcs == 1` and `dst_kind == REQUIRED`; every `kShift` op has `kBinaryAlu`; every `kMemSlow` op has `kCanTrap | kGprBarrier | kSideEffect`.

#### Downstream Consumer Updates
1. **`src/ir/ir_optimizer.cpp`**:
   - In `FoldAndSimplifyPass` (`lines 297-326`): replace the `else if (IrOpIsSext32) / else if (ZEXT32) / else if (SET_COND)` chain with a unified fallback after `CONST_I64`/`MOV`/`GUEST_LOAD`:
     ```cpp
     if (IrOpIsSext32(inst.op)) {
       s.is_sext32[inst.dst] = 1U;
     }
     if (IrOpIsZext32(inst.op)) {
       s.is_zext32[inst.dst] = 1U;
     }
     ```
     This automatically propagates `is_zext32` for `ZEXT16`, `CLZ*`, `CTZ*`, `CPOP*`, `ZEXT32`, and `SET_COND`, allowing redundant `ZEXT32` elimination after any of them.
   - In `CoalesceGprsAndInsertBarriers` (`lines 487-523`): replace explicit 3-op memory and 4-op branch/exit `case` lists with `if (IrOpIsMemSlow(inst.op))` (flush dirty, preserve read cache) and `else if (IrOpIsGprBarrier(inst.op))` (flush dirty + invalidate read cache — reached by `BRANCH_COND` and `EXIT_*` after handling `CALL_HELPER` explicitly), actively consuming `kGprBarrier`.
2. **`src/ir/ir_interpreter.cpp`**:
   - Replace the 60-line hand-enumerated 14 unary + 42 binary ALU `case` waterfall (`lines 79-139`) with a clean `default:` branch dispatching `IrOpIsUnaryAlu(inst.op)` -> `EvalIrAlu(inst.op, temps[inst.src1], 0ULL)` and `IrOpIsBinaryAlu(inst.op)` -> `EvalIrAlu(inst.op, temps[inst.src1], temps[inst.src2])`.
3. **`src/ir/ir_printer.cpp`**:
   - Remove the redundant explicit `case IrOp::MOV / SEXT32 / ZEXT32:` block (`lines 53-58`) already handled generically by `IrOpIsUnaryAlu` in `default:`.
4. **`src/jit/reg_alloc.cpp`**:
   - Delete local `IsShiftOp(IrOp)` helper (`lines 42-46`); use `IrOpIsShift(inst.op)` (`line 141`) and `IrOpIsMemSlow(inst.op)` (`lines 125-126`).
5. **`src/jit/target_reg_info.hpp`**:
   - In `MakeX86_64TargetRegInfo()` (`lines 150-156`), iterate `0..IrOp::COUNT` and apply `tie_dst_to_src1`, `fixed_src2 = kRcx`, `clobber_mask = 1ULL << kRcx` whenever `IrOpIsShift(op)`.
6. **`src/jit/arm64/arm64_folding.cpp`** & **`src/jit/x86_64/x86_64_folding.cpp`**:
   - Replace the 10-case shift/rotate switch arms with `if (IrOpIsShift(inst.op)) { return s2_const ? FoldSlot::SRC2 : FoldSlot::NONE; }`.
7. **`src/jit/arm64/arm64_lower.cpp`** & **`src/jit/x86_64/x86_64_lower.cpp`**:
   - Replace `inst.op != IrOp::GUEST_LOAD && inst.op != IrOp::CALL_HELPER` with `!IrOpHasSideEffects(inst.op)` in the dead-dst skip guard (`arm64_lower.cpp:1245`, `x86_64_lower.cpp:1505`).
8. **Stale comment cleanup**: update old PascalCase names (`SetCond`/`BranchCond`/`Sext32`) in `src/ir/ir_op.hpp` and `src/ir/ir_block.hpp`.

---

### 5.2 Static `constexpr` `CsrBank` Table (`src/core/csr.{hpp,cpp}`)

#### Public Metadata & API (`src/core/csr.hpp`)
Add a lightweight, trivially copyable metadata struct (zero `std::function`s, zero heap allocations):
```cpp
struct CsrMeta {
  uint16_t addr = 0;                                  // 12-bit CSR address (`0x000..0xFFF`).
  const char* name = "";                              // Canonical non-null CSR name.
  PrivMode min_priv = PrivMode::MACHINE;              // Minimum architectural privilege level.
  bool read_only = false;                             // True for `addr[11:10] == 0b11` CSRs.
  std::optional<IsaExt> required_ext = std::nullopt;  // Optional gating ISA extension.
};
```
Keep `struct CsrDescriptor` and `Status CsrBank::RegisterCsr(CsrDescriptor desc)` intact for dynamic test/extension CSRs.

Replace `CsrBank::Descriptors()` with clean static + instance metadata APIs:
```cpp
// Returns the process-wide static table of all 62 built-in RV64 CSR descriptors
// in `.rodata` (declaration order: unprivileged -> supervisor -> machine).
static std::span<const CsrMeta> BuiltinCsrs() noexcept;

// Pure static ISA availability predicate shared by `CsrBank` and GDB Target XML:
// enforces supervisor-mode presence for S-mode CSRs and `required_ext` gating.
// Kept non-`constexpr` because `IsaConfig::Has()` is out-of-line in `isa_config.cpp`
// (leaving `isa_config.{hpp,cpp}` untouched).
static inline bool IsImplementedForIsa(const CsrMeta& meta, const IsaConfig& isa) noexcept {
  if (meta.min_priv == PrivMode::SUPERVISOR && !isa.HasSupervisor()) {
    return false;
  }
  if (meta.required_ext.has_value() && !isa.Has(*meta.required_ext)) {
    return false;
  }
  return true;
}

// True if `addr` is implemented by this `CsrBank` (either as a custom overlay
// CSR whose `required_ext` is enabled, or an ISA-enabled built-in CSR).
bool IsImplemented(uint16_t addr) const noexcept;

// Returns all CSRs implemented on this hart (ISA-filtered built-ins plus any
// custom-registered overrides/additions, with no duplicate addresses).
std::vector<CsrMeta> ImplementedCsrs() const;
```

#### Internal `.rodata` Table & Lookup (`src/core/csr.cpp`)
Define a `friend struct CsrStaticTable;` (or private nested `struct StaticCsrEntry` + static handler methods on `CsrBank`) holding:
```cpp
struct StaticCsrEntry {
  using ReadFn = uint64_t (*)(const CsrBank&, const CpuState&, uint16_t addr);
  using WriteFn = uint8_t (*)(CsrBank&, CpuState&, uint16_t addr, uint64_t val);
  using CanAccessFn = bool (*)(const CsrBank&, const CpuState&, uint16_t addr);

  CsrMeta meta;
  uint8_t write_effects;  // Baseline static `csr_effect::*` OR'd with `write(...)` return.
  CanAccessFn can_access; // Nullable dynamic runtime gate.
  ReadFn read;            // Non-null for all built-in CSRs.
  WriteFn write;          // Null iff `meta.read_only == true`.
};
```
- **All 62 built-in CSRs** live in one `constexpr std::array<StaticCsrEntry, 62> kBuiltinCsrTable` in `src/core/csr.cpp`:
  - **Unprivileged (6)**: `fflags`, `frm`, `fcsr` (`CanAccessFpCsr`), `cycle`, `time`, `instret` (`CanAccessCounterCsr` parameterized by `addr`).
  - **Supervisor (12)**: `sstatus`, `sie`, `stvec`, `scounteren`, `senvcfg`, `sscratch`, `sepc`, `scause`, `stval`, `sip`, `stimecmp` (`CanAccessStimecmp`), `satp` (`CanAccessSatp`).
  - **Machine (44)**: `mvendorid`, `marchid`, `mimpid`, `mhartid`, `mconfigptr`; `mstatus`, `misa`, `medeleg`, `mideleg`, `mie`, `mtvec`, `mcounteren`, `menvcfg`, `mcountinhibit`, `mscratch`, `mepc`, `mcause`, `mtval`, `mip`, `mcycle`, `minstret`; PMP `pmpcfg0`, `pmpcfg2`, `pmpaddr0..15` (all 16 sharing one `ReadPmpAddr`/`WritePmpAddr` parameterized by `addr`); `Sdtrig` `tselect`, `tdata1..3`, `tinfo`.
- **Compile-time `consteval` table builders & `static_assert`s**:
  1. `BuildBuiltinCsrMetaTable()` extracts `constexpr std::array<CsrMeta, 62> kBuiltinCsrMetas` directly from `kBuiltinCsrTable` (single source of truth).
  2. `BuildBuiltinCsrIndex()` builds `constexpr std::array<int8_t, kCsrSpaceSize> kBuiltinCsrIndex` (`-1` for unmapped slots) and sets `valid = false` if any entry has:
     - `addr >= kCsrSpaceSize`
     - duplicate `addr`
     - `name == nullptr || name[0] == '\0'`
     - `read == nullptr`
     - `read_only && write != nullptr` or `!read_only && write == nullptr`
     - `table.size() > 127`
     Verified with `static_assert(kBuiltinCsrIndexResult.valid, ...)`.
- **Per-hart `CsrBank` storage reduction**:
  - Delete `std::array<int16_t, kCsrSpaceSize> index_by_addr_{};` (**-8 KiB per hart**).
  - Delete `std::vector<CsrDescriptor> descriptors_;` and `RegisterUnprivilegedCsrs` / `RegisterSupervisorCsrs` / `RegisterMachineCsrs` / `RegisterCsrUnchecked` (**-12 KiB and 0 heap allocations per hart**).
  - Add `std::vector<CsrDescriptor> custom_descriptors_;` (empty in production -> **0 heap allocations**).
  - `CsrBank::CsrBank(const IsaConfig& isa)` only initializes `isa_`, `misa_`, and calls `Reset()`.
- **Dispatch Precedence (`Read`, `WriteWithEffects`, `DebugRead`, `DebugWriteWithEffects`)**:
  1. Reject `addr >= kCsrSpaceSize`.
  2. If `!custom_descriptors_.empty()`, linearly search `custom_descriptors_` for `desc.addr == addr`; if found, execute custom descriptor semantics (matching existing behavior exactly, including `RegisterCsr` overriding a built-in CSR address!).
  3. Otherwise look up `const int8_t idx = kBuiltinCsrIndex[addr]`; if `idx < 0`, return failed result.
  4. Check `IsImplementedForIsa(entry.meta, isa_)`; if false, return failed result (enforces S-mode & `required_ext` consistently on both architectural and `Debug*` paths).
  5. On architectural `Read`/`WriteWithEffects`, enforce `cpu.priv >= entry.meta.min_priv` and optional `entry.can_access(*this, cpu, addr)`. On writes, reject `entry.meta.read_only` and combine `entry.write_effects | entry.write(*this, cpu, addr, val)`.
- **Track 6 Compatibility (`PmpUnit` & `TriggerUnit`)**:
  - PMP handlers call thin private methods on `CsrBank` (`ReadPmpCfg`, `WritePmpCfg`, `ReadPmpAddr`, `WritePmpAddr`), and Trigger handlers call thin private methods (`ReadTselect`, `WriteTselect`, `ReadTdata`, `WriteTdata`, `ReadTinfo`). When Track 6 moves state into `PmpUnit pmp_` and `TriggerUnit triggers_`, only those thin method bodies change.

---

### 5.3 GDB Target XML Driven by Static CSR Metadata (`src/debug/gdb_target_xml.{hpp,cpp}`)

Create `src/debug/gdb_target_xml.hpp` & `src/debug/gdb_target_xml.cpp` inside `prism_debug` (`CMakeLists.txt` adds `src/debug/gdb_target_xml.cpp` to `prism_debug`):

```cpp
namespace prism {

// Builds the default list of GDB-visible architectural CSRs for `isa` directly
// from `CsrBank::BuiltinCsrs()` without instantiating a hart or invoking live
// CSR read callbacks.
std::vector<GdbCsrEntry> BuildDefaultGdbCsrList(const IsaConfig& isa);

// Generates the complete map of GDB Remote Serial Protocol `qXfer:features:read`
// XML annexes (`target.xml`, `riscv-64bit-cpu.xml`, optional
// `riscv-64bit-fpu.xml`, `riscv-64bit-virtual.xml`, and `riscv-64bit-csr.xml`).
std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap(
    const IsaConfig& isa, std::span<const GdbCsrEntry> csrs);

}  // namespace prism
```

Consumer updates:
1. **`src/debug/gdb_stub.cpp`**:
   - `GdbStub::BuildXmlDocuments()` reduces from 100 lines to 1 line:
     `xml_docs_ = BuildGdbTargetXmlMap(target_.Isa(), target_.CsrList());`
2. **`src/machine/gdb_adapter.cpp`**:
   - `MachineGdbAdapter::InitCsrList()` iterates `hart0->csrs.ImplementedCsrs()` and appends `GdbCsrEntry{meta.addr, meta.name}` for every non-empty name — **zero live `DebugRead` calls** (`ReadMtime()` / `EffectiveMip()` are no longer invoked during GDB setup), while still reflecting both ISA-filtered built-in CSRs and any custom CSR registered on Hart 0.

---

## 6. Verification Plan & What Is Left to the Builder

### Left to the Builder
- Exact comment wording and grouping inside `src/ir/ir_ops.def` and `kBuiltinCsrTable` (must maintain logical blank lines and detailed comments, zero `phase*`/`track*` jargon).
- Exact unit test names and assertion structure in `test_ir.cpp`, `test_csr_trap.cpp`, and `test_gdb_stub.cpp` (must cover every new invariant listed below).
- Logical commit grouping (expected 3–4 small Conventional Commits: (1) `src/ir/ir_ops.def` + enriched flags + IR/JIT consumer adoption + `test_ir.cpp` tests, (2) static `constexpr` `CsrBank` table + `test_csr_trap.cpp` updates/tests, (3) `src/debug/gdb_target_xml.{hpp,cpp}` + `gdb_stub.cpp`/`gdb_adapter.cpp` + `test_gdb_stub.cpp` tests).

### Verification Gates
1. **New/Updated Unit Tests**:
   - `tests/unit/test_ir.cpp`: verify `kIrOpTable` invariants (`kShift` == 10 ops, `kZext32` == 9 ops, `kMemSlow` == 3 ops, `SET_COND` has `kSext32 | kZext32`) and optimizer elimination of redundant `ZEXT32` after `CLZ`/`ZEXT16`/`SET_COND`.
   - `tests/unit/test_csr_trap.cpp`: update `Descriptors()` -> `ImplementedCsrs()`; verify `CsrBank::BuiltinCsrs().size() == 62U`, `sizeof(CsrBank) < 2048U` (confirming 8 KiB per-hart array is gone), exact ISA-filtered counts (`rv64gc_zicntr_sstc` -> 62, `rv64i` without S/F/Zicntr/Sstc -> 44), and custom CSR overriding a built-in CSR address + appearing once in `ImplementedCsrs()`.
   - `tests/unit/test_gdb_stub.cpp`: direct unit tests for `BuildDefaultGdbCsrList(isa)` (comparing `rv64gc_zicntr_sstc` vs `rv64imac` vs `rv64i` without S-mode) and `BuildGdbTargetXmlMap(isa, csrs)` (`target.xml`, FPU single vs double vs absent, `riscv-64bit-csr.xml` `regnum = 65 + addr`), plus verifying `MachineGdbAdapter::InitCsrList()` does NOT invoke `mtime_source`!
2. **Static & Cross-Arch Checks**:
   - `python3 scripts/check_include_dag.py --verbose` → 0 violations.
   - `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only` & `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v` → pass.
   - Repo-wide `clang-format --dry-run --Werror` across `src/` and `tests/` → 0 issues.
   - x86_64 static syntax check (`clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1 ...`) on `src/jit/x86_64/*.cpp` in both Debug and `-O2 -DNDEBUG` Release → 0 warnings/errors.
3. **4-Preset Full Build & CTest**:
   - `default`, `debug`, `asan-ubsan`, `tsan` with `-DPRISM_WARNINGS_AS_ERRORS=ON` and `ctest --output-on-failure --timeout 120 -j 8` → 100% pass.
