# Frontend ISA Table, Decoder Codegen & Unified Test Assembler Design

**Date:** 2026-12-09
**Scope:** Track 5A — Table-driven 32-bit RV64 ISA definition (`src/frontend/rv64_isa.def`), build-time Python code generator (`scripts/gen_decoder.py`), CMake/CI integration, and unified test assembler (`tests/common/rv64_asm.hpp`) retiring duplicated test encoders across 8 test files.

---

## 1. Intent & Why

Today, every 32-bit RV64 instruction in `prism-rv` is defined in **three separate hand-maintained places** that can silently drift:

1. `enum class RvOpcode : uint16_t` (`src/frontend/decoded_inst.hpp`, 210 entries).
2. `constexpr std::string_view RvOpcodeName(RvOpcode)` (`src/frontend/decoded_inst.hpp`, 425-line hand-written `switch`).
3. Eight `inline constexpr std::array<DecodeEntry, N>` tables (`src/frontend/decode_table.hpp`, 209 entries using raw hex `(mask, match)` pairs) plus an 8-element `kExtensionTables` registry in `src/frontend/decode_table.cpp`.

Because the tables are manually wired across files, `tests/unit/test_decoder.cpp` already suffered a real maintenance drift: `IsaExtensionGatingAndDisjointTables` checks pairwise disjointness over only 7 of the 8 tables and silently omitted `kRvbTable` when Bitmanip was added.

On the testing side, **8 test files** (`test_ir_vs_jit.cpp`, `test_smp.cpp`, `test_machine_elf.cpp`, `test_translator_tb.cpp`, `test_chaining.cpp`, `test_translators.cpp`, `test_gdb_stub.cpp`, `test_decoder.cpp`) duplicate **~738 lines** of ad-hoc RISC-V instruction encoders — including subtly divergent signatures (`EncodeU` in `test_chaining.cpp` takes a pre-shifted immediate while the other 6 files take an unshifted 20-bit immediate).

Replacing these parallel definitions with a single declarative ISA table (`src/frontend/rv64_isa.def`) and a zero-dependency Python 3 generator (`scripts/gen_decoder.py`) gives us:
- **Single source of truth** for `RvOpcode`, `RvOpcodeName`, `kAllDecodeEntries`, and typed test encoders.
- **Build-time and CI-time conflict detection** over all 32-bit encodings (impossible to forget an extension table again).
- **Human-readable QEMU `decodetree`-style bit patterns** instead of opaque hex masks (`0xFFF07FFFU`).
- **One shared test assembler** (`tests/common/rv64_asm.hpp`) retiring all 8 duplicated encoder blocks.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. Define all **209** 32-bit RV64 instructions currently supported (`RV64IMAFD`, `Zicsr`, `Zifencei`, `Priv`, `Zba`, `Zbb`, `Zbc`, `Zbs`, `Zicond`, `Zicbom`, `Zicboz`) in `src/frontend/rv64_isa.def`.
2. Implement `scripts/gen_decoder.py` (Python 3 standard library only) with strict validation: bit-pattern syntax, opcode `[6:0]` fixed + low bits `0b11`, format-vs-mask invariants, duplicate mnemonic/opcode rejection, and full $O(N^2)$ pairwise encoding disjointness with a concrete witness word on conflict.
3. Generate 3 self-contained C++20 headers at CMake build time under `${CMAKE_CURRENT_BINARY_DIR}/generated/`:
   - `frontend/rv64_opcodes_gen.hpp` (`RvOpcode`, `RvOpcodeName`)
   - `frontend/rv64_decode_table_gen.hpp` (`kAllDecodeEntries`)
   - `tests/rv64_asm_gen.hpp` (209 typed `constexpr` instruction encoders in `namespace prism::test_asm`)
4. Wire CMake (`prism_generate_isa` + `prism_isa_codegen` `INTERFACE` library) so all targets consuming generated headers build deterministically with parallel Ninja and zero race conditions, without widening module link boundaries.
5. Wire CI `Format & Lint` to run `python3 scripts/gen_decoder.py --validate-only` and a Python unit-test suite (`tests/scripts/test_gen_decoder.py`) verifying conflict/malformed-input detection without requiring a C++ build.
6. Consolidate all 8 test files onto `tests/common/rv64_asm.hpp`, retiring their duplicated format encoders, RVC encoders, named wrappers, and inline encoding lambdas.
7. Preserve 100% decode equivalence across every existing instruction, illegal encoding, and ISA gating rule; zero runtime overhead vs. the current 32-bucket major-opcode decoder.

### Non-Goals
- **16-bit RVC decoder (`src/frontend/rvc_decoder.cpp`)**: stays hand-written. RVC's 322-line switch handles non-zero immediate constraints (`C.ADDI4SPN`, `C.ADDI16SP`, `C.LUI`), register-value disambiguation (`rd == 2`, `rd == 0` HINT vs reserved, `f0` legal in `C.FLDSP`), and Q2 `funct3 = 100` 5-way disambiguation cleanly without needing a custom constraint DSL.
- **IR `ir_ops.def`, static `CsrBank` table, GDB Target XML**: deferred to Track 5B (zero file overlap).
- **Adding new RISC-V ISA extensions** (e.g., `Zfh`, `RVV`, `H`): out of scope; this track establishes the table infrastructure that makes adding them trivial later.
- **Replacing the 32-bucket runtime dispatch** (`MajorOpBuckets` in `src/frontend/decode_table.cpp`): keep the existing L1-contiguous compile-time 32-bucket index over `kAllDecodeEntries`; it is already O(1) to bucket and well-benchmarked.

### Anti-Goals
- Do **not** check generated `.hpp` files into git or require manual re-generation when editing `rv64_isa.def`.
- Do **not** introduce third-party Python packages (must run on stock `python3` 3.10+ across macOS and Ubuntu).
- Do **not** couple `prism_machine_gdb_tests` to `prism_frontend` just to include `tests/common/rv64_asm.hpp` (keep Track 4's strict layered test linking intact).
- Do **not** break `scripts/check_include_dag.py` or `clang-format --dry-run --Werror`.

---

## 3. Constraints

1. **Include-DAG Gate (`scripts/check_include_dag.py`)**:
   - Scans only `src/` (not `tests/` or `${CMAKE_CURRENT_BINARY_DIR}`).
   - Every top-level directory under `src/` must be registered in `ALLOWED_EDGES`; no new top-level `src/` directory is added.
   - `#include "frontend/rv64_opcodes_gen.hpp"` inside `src/frontend/decoded_inst.hpp` and `#include "frontend/rv64_decode_table_gen.hpp"` inside `src/frontend/decode_table.hpp` resolve as intra-module `frontend -> frontend` includes (permitted).
2. **CMake Layered Test Linking**:
   - `prism_machine_gdb_tests` (which contains `test_gdb_stub.cpp`, `test_machine_elf.cpp`, `test_smp.cpp`) links `prism_machine`, which links `prism_frontend` **`PRIVATE`** — so `prism_machine_gdb_tests` does **not** inherit `prism_frontend`'s include dirs or custom-target dependencies.
   - `prism_diff_tests` (`tests/diff/test_ir_vs_jit.cpp`) currently lacks `${CMAKE_CURRENT_SOURCE_DIR}/tests` in its include directories; it must be added so it can `#include "common/rv64_asm.hpp"`.
3. **Compiler Warnings (`-DPRISM_WARNINGS_AS_ERRORS=ON`)**:
   - All generated headers must compile cleanly under `-Wall -Wextra -Wpedantic -Werror` on Clang (macOS/Linux) and GCC (Linux), in both Debug and Release (`-DNDEBUG`).
4. **RVC & Translator Compatibility**:
   - All 210 `RvOpcode` enumerator names (`ILLEGAL` + 209 instructions) and `RvOpcodeName()` lowercase strings (`op.lower().replace('_', '.')`) must remain byte-for-byte identical so zero translator or RVC code breaks.

---

## 4. Approaches Considered

### 4.1 Codegen Output Strategy

| Approach | Description | Trade-offs |
|---|---|---|
| **Option A (Selected): Build-time CMake generation into `${CMAKE_CURRENT_BINARY_DIR}/generated/`** | `CMakeLists.txt` runs `scripts/gen_decoder.py` via `add_custom_command` whenever `rv64_isa.def` or `gen_decoder.py` changes. CI `Format & Lint` runs `gen_decoder.py --validate-only` + Python unit tests. | **Pros:** Zero git diff noise, impossible for generated code to drift from `.def`, never collides with `clang-format` in CI, `compile_commands.json` wires IDE/clangd indexing automatically. **Cons:** Requires `python3` at CMake configure/build time (already present on macOS, Ubuntu CI, and Linux dev hosts). |
| **Option B (Rejected): Checked-in generated headers + CI `--check` gate** | Commit `rv64_isa_gen.hpp` / `rv64_asm_gen.hpp` into `src/frontend/` & `tests/common/` and enforce freshness via `gen_decoder.py --check`. | **Pros:** Zero Python dependency in CMake; greppable on GitHub without building. **Cons:** Pollutes git diffs on every `.def` edit, requires manual script invocation, and generated code must conform strictly to `.clang-format`. |

**Decision:** **Option A** (chosen by user).

### 4.2 Generated Header Layout

| Approach | Description | Trade-offs |
|---|---|---|
| **3 focused `.hpp` headers (Selected)** | Generate `frontend/rv64_opcodes_gen.hpp`, `frontend/rv64_decode_table_gen.hpp`, and `tests/rv64_asm_gen.hpp` in a single `gen_decoder.py` invocation. | Clean C++20 declarations (zero `#define`/`#undef` X-macro boilerplate), `decoded_inst.hpp` stays light without pulling in `kAllDecodeEntries`, and IDE go-to-definition lands directly on real C++ symbols. |
| **Single X-macro `.inc` file (Rejected)** | Generate one `RV64_ISA_OP(...)` macro table included multiple times with different macro definitions. | Obscures IDE navigation, complicates per-format typed assembler generation, and makes compiler diagnostics harder to read. |

---

## 5. Detailed Design

### 5.1 Declarative ISA Definition (`src/frontend/rv64_isa.def`)

Plain text, UTF-8, line-oriented format. Blank lines and `# ...` comments (full-line or trailing) are ignored. Every instruction record has **exactly 5 whitespace-separated fields**:

```text
# mnemonic      pattern                                   group   ext       format
lui             ........................._0110111         RVI     I         U
add             0000000_....._....._000_....._0110011     RVI     I         R
slli            000000_......_....._001_....._0010011     RVI     I         I_SHAMT6
slliw           0000000_....._....._001_....._0011011     RVI     I         I_SHAMT5
lr.w            00010_.._00000_....._010_....._0101111    RVA     A         AMO
sc.w            00011_.._....._....._010_....._0101111    RVA     A         AMO
fmadd.s         ....._00_....._....._..._....._1000011    RVF     F         R4
fadd.s          0000000_....._....._..._....._1010011     RVF     F         R_RM
fsqrt.s         0101100_00000_....._..._....._1010011     RVF     F         R_RM
fmv.x.w         1110000_00000_....._000_....._1010011     RVF     F         R
csrrw           ............_....._001_....._1110011      ZICSR   ZICSR     CSR
fence           ............_....._000_....._0001111      RVI     I         FENCE
fence.i         ............_....._001_....._0001111      PRIV    ZIFENCEI  NONE
cbo.zero        000000000100_....._010_00000_0001111      PRIV    ZICBOZ    I
ecall           000000000000_00000_000_00000_1110011      PRIV    I         NONE
sfence.vma      0001001_....._....._000_00000_1110011     PRIV    I         RS1_RS2
```

**Field rules:**
1. **`mnemonic`**: canonical lowercase RISC-V mnemonic matching `[a-z][a-z0-9.]*`.
   - `RvOpcode` enumerator name is derived deterministically as `mnemonic.upper().replace('.', '_')` (verified 100% exact across all 209 existing instructions).
   - C++ typed assembler function name in `prism::test_asm` is derived as PascalCase over `.` segments: e.g. `add` → `Add`, `add.uw` → `AddUw`, `sfence.vma` → `SfenceVma`, `fadd.s` → `FaddS`, `fmv.x.w` → `FmvXW`, `lr.d` → `LrD`, `cbo.zero` → `CboZero`, `fence.i` → `FenceI`.
2. **`pattern`**: 32-bit MSB-to-LSB (`bit 31 .. bit 0`) bit string composed of `0`, `1`, `.` (wildcard), and optional `_` visual separators (stripped before bit parsing).
   - `mask` has `1` where pattern is `0` or `1`, and `0` where pattern is `.`.
   - `match` has `1` where pattern is `1`, and `0` elsewhere.
3. **`group`**: one of `{RVI, RVM, RVA, RVB, RVF, RVD, ZICSR, PRIV}` (maps to `InstGroup::<group>`).
4. **`ext`**: one of `{I, M, A, F, D, C, ZICSR, ZIFENCEI, ZICNTR, SSTC, ZBA, ZBB, ZBC, ZBS, ZICOND, ZICBOM, ZICBOZ}` (maps to `IsaExt::<ext>`).
5. **`format`**: one of `{R, I, I_SHAMT6, I_SHAMT5, S, B, U, J, AMO, CSR, FENCE, RS1_RS2, R_RM, R4, NONE}` (maps to `InstFormat::<format>`).

Section ordering in `rv64_isa.def` follows logical ISA grouping (`RV64I`, `Zicond`, `RV64M`, `RV64A`, `RV64F`, `RV64D`, `Zicsr`, `Zifencei & Priv & Zicbom/Zicboz`, `RV64B: Zba/Zbb/Zbc/Zbs`), preserving exact declaration comments (such as why RV32-only `zext.h`/`rev8` are excluded and why `LR` fixes `rs2 == 0`).

### 5.2 Code Generator (`scripts/gen_decoder.py`)

Pure Python 3 standard library (`argparse`, `dataclasses`, `pathlib`, `re`, `sys`). Executable (`chmod +x`).

#### CLI Interface
```text
scripts/gen_decoder.py \
  --input src/frontend/rv64_isa.def \
  [--out-opcodes <path>/frontend/rv64_opcodes_gen.hpp] \
  [--out-table <path>/frontend/rv64_decode_table_gen.hpp] \
  [--out-asm <path>/tests/rv64_asm_gen.hpp] \
  [--validate-only]
```
- When `--validate-only` is passed, validates `--input` completely and exits 0 (or non-zero with diagnostics to `stderr`) without writing any files.
- When generating files, writes outputs **atomically and conditionally** (only overwrites an output file if its content changed, preventing unnecessary Ninja rebuilds when comments/formatting in `rv64_isa.def` or `gen_decoder.py` don't alter generated C++).

#### Mandatory Validation Checks (Hard Build Failure on Violation)
1. **Syntax & arity**: every non-empty, non-comment line has exactly 5 tokens; valid `mnemonic`, `group`, `ext`, `format`.
2. **Bit-pattern integrity**: after stripping `_`, length is exactly 32 and all characters are in `{'0', '1', '.'}`.
3. **32-bit RISC-V major-opcode invariant**: `(mask & 0x7F) == 0x7F` and `(match & 0x3) == 0x3` (matching `MajorOpBuckets`'s `static_assert`).
4. **Uniqueness**: no duplicate `mnemonic`, derived `RvOpcode` enumerator, or derived `test_asm` PascalCase identifier.
5. **Format-vs-mask consistency**: verifies that each instruction's variable (unmasked) bit fields are compatible with its `InstFormat` so neither decoder extraction nor typed assembler generation can silently mask off an operand or leave fixed bits unset:
   - `R`: `rd` `[11:7]` and `rs1` `[19:15]` must be unmasked; `rs2` `[24:20]` must be either completely unmasked (binary `R`) or completely fixed (unary `R`, e.g., `clz`, `sext.b`, `fmv.x.w`, `fclass.s`, `rev8`).
   - `I`: `rs1` `[19:15]` must be unmasked; either (`rd` `[11:7]` & `imm12` `[31:20]` both unmasked — standard `I`), OR (`rd` `[11:7]` & `imm12` `[31:20]` both fixed — `cbo.*`).
   - `I_SHAMT6`: `rd` `[11:7]`, `rs1` `[19:15]`, and `shamt` `[25:20]` must be unmasked; `[31:26]` must be fixed.
   - `I_SHAMT5`: `rd` `[11:7]`, `rs1` `[19:15]`, and `shamt` `[24:20]` must be unmasked; `[31:25]` must be fixed.
   - `S` / `B`: `rs1` `[19:15]`, `rs2` `[24:20]`, and immediate bits `[31:25]` & `[11:7]` must be unmasked.
   - `U` / `J`: `rd` `[11:7]` and `[31:12]` must be unmasked.
   - `AMO`: `rd` `[11:7]`, `rs1` `[19:15]`, `aq/rl` `[26:25]` must be unmasked; `rs2` `[24:20]` must be either completely unmasked (`sc.*`/`amo*`) or completely fixed (`lr.*`).
   - `CSR`: `rd` `[11:7]`, `rs1` `[19:15]`, and `csr` `[31:20]` must be unmasked.
   - `FENCE`: `[31:20]` (`{fm, pred, succ}`) must be unmasked.
   - `RS1_RS2`: `rs1` `[19:15]` and `rs2` `[24:20]` must be unmasked; `rd` `[11:7]` must be fixed.
   - `R_RM`: `rd` `[11:7]`, `rs1` `[19:15]`, and `rm` `[14:12]` must be unmasked; `rs2` `[24:20]` must be either completely unmasked (binary FP) or completely fixed (unary FP `fsqrt.*`/`fcvt.*`).
   - `R4`: `rd` `[11:7]`, `rs1` `[19:15]`, `rs2` `[24:20]`, `rs3` `[31:27]`, and `rm` `[14:12]` must be unmasked; `fmt` `[26:25]` must be fixed.
   - `NONE`: all non-wildcard bits valid (note `fence.i` intentionally leaves `[31:15]` & `[11:7]` unmasked per RV spec while `ecall`/`ebreak`/`sret`/`mret`/`wfi` fix all 32 bits).
6. **Pairwise disjointness across ALL entries**:
   - For every pair `(i, j)` with `i < j`, compute `common = mask_i & mask_j`.
   - If `((match_i ^ match_j) & common) == 0`, fail immediately with both mnemonics, `.def` line numbers, and a concrete **witness word** `witness = match_i | match_j` that matches both entries!

### 5.3 Generated C++ Outputs

#### 1. `generated/frontend/rv64_opcodes_gen.hpp`
Included by `src/frontend/decoded_inst.hpp` (inside `namespace prism` or declaring `namespace prism` itself with `#pragma once`, `<array>`, `<cstddef>`, `<cstdint>`, `<string_view>`):
- `enum class RvOpcode : uint16_t { ILLEGAL = 0, LUI, AUIPC, ..., CBO_ZERO };`
- `inline constexpr size_t kRvOpcodeCount = 210;` (1 `ILLEGAL` + 209 defined instructions)
- `inline constexpr std::array<std::string_view, kRvOpcodeCount> kRvOpcodeNames = {{ "illegal", "lui", "auipc", ... }};`
- `constexpr std::string_view RvOpcodeName(RvOpcode op) noexcept` performing O(1) bounds-checked lookup into `kRvOpcodeNames` (returning `"unknown"` for out-of-range casts, matching existing behavior).

#### 2. `generated/frontend/rv64_decode_table_gen.hpp`
Included by `src/frontend/decode_table.hpp` (after `InstFormat` and `DecodeEntry` are defined):
- `inline constexpr std::array<DecodeEntry, 209> kAllDecodeEntries = {{ ... }};`
- Each entry is emitted as `{0xMASKU, 0xMATCHU, RvOpcode::OP, InstGroup::GROUP, IsaExt::EXT, InstFormat::FORMAT}`.

#### 3. `generated/tests/rv64_asm_gen.hpp`
Included by `tests/common/rv64_asm.hpp`. Declares `constexpr uint32_t` functions in `namespace prism::test_asm` for all **209** instructions using **one consistent, RISC-V-natural parameter convention**:

| Format (Subcase) | Generated Signature | Encoding Rule |
|---|---|---|
| `R` (binary) | `Add(RegIdx rd, RegIdx rs1, RegIdx rs2)` | `match \| (rs2 << 20) \| (rs1 << 15) \| (rd << 7)` |
| `R` (unary, fixed `rs2`) | `Clz(RegIdx rd, RegIdx rs1)` | `match \| (rs1 << 15) \| (rd << 7)` |
| `I` (standard) | `Addi(RegIdx rd, RegIdx rs1, int32_t imm12)` | `match \| ((u32(imm12) & 0xFFF) << 20) \| (rs1 << 15) \| (rd << 7)` |
| `I` (fixed `rd` & `imm12`, e.g. `cbo.*`) | `CboZero(RegIdx rs1)` | `match \| (rs1 << 15)` |
| `I_SHAMT6` | `Slli(RegIdx rd, RegIdx rs1, uint32_t shamt)` | `match \| ((shamt & 0x3F) << 20) \| (rs1 << 15) \| (rd << 7)` |
| `I_SHAMT5` | `Slliw(RegIdx rd, RegIdx rs1, uint32_t shamt)` | `match \| ((shamt & 0x1F) << 20) \| (rs1 << 15) \| (rd << 7)` |
| `S` | `Sd(RegIdx rs2, RegIdx rs1, int32_t imm12)` | Matches RISC-V `sd rs2, imm(rs1)`: `match \| imm[11:5]<<25 \| rs2<<20 \| rs1<<15 \| imm[4:0]<<7` |
| `B` | `Beq(RegIdx rs1, RegIdx rs2, int32_t offset)` | Matches RISC-V `beq rs1, rs2, offset`: standard B-type bit scatter |
| `U` | `Lui(RegIdx rd, uint32_t imm20)` | Unshifted 20-bit upper imm: `match \| ((imm20 & 0xFFFFF) << 12) \| (rd << 7)` |
| `J` | `Jal(RegIdx rd, int32_t offset)` | Standard J-type bit scatter |
| `AMO` (fixed `rs2`, i.e. `lr.*`) | `LrD(RegIdx rd, RegIdx rs1, bool aq = false, bool rl = false)` | `match \| (aq<<26) \| (rl<<25) \| (rs1<<15) \| (rd<<7)` |
| `AMO` (`sc.*` / `amo*`) | `AmoaddD(RegIdx rd, RegIdx rs1, RegIdx rs2, bool aq = false, bool rl = false)` | `match \| (aq<<26) \| (rl<<25) \| (rs2<<20) \| (rs1<<15) \| (rd<<7)` |
| `CSR` | `Csrrw(RegIdx rd, uint16_t csr, RegIdx rs1_or_zimm)` | Matches RISC-V `csrrw rd, csr, rs1/zimm`: `match \| ((csr & 0xFFF)<<20) \| (rs1<<15) \| (rd<<7)` |
| `FENCE` | `Fence(uint32_t pred = 0xFU, uint32_t succ = 0xFU, uint32_t fm = 0U)` | `match \| ((fm&0xF)<<28) \| ((pred&0xF)<<24) \| ((succ&0xF)<<20)` |
| `RS1_RS2` | `SfenceVma(RegIdx rs1 = 0, RegIdx rs2 = 0)` | `match \| (rs2<<20) \| (rs1<<15)` |
| `R_RM` (binary) | `FaddS(RegIdx rd, RegIdx rs1, RegIdx rs2, uint32_t rm = 7U)` | `match \| (rs2<<20) \| (rs1<<15) \| ((rm&0x7)<<12) \| (rd<<7)` |
| `R_RM` (unary, fixed `rs2`) | `FsqrtS(RegIdx rd, RegIdx rs1, uint32_t rm = 7U)` | `match \| (rs1<<15) \| ((rm&0x7)<<12) \| (rd<<7)` |
| `R4` | `FmaddS(RegIdx rd, RegIdx rs1, RegIdx rs2, RegIdx rs3, uint32_t rm = 7U)` | `match \| (rs3<<27) \| (rs2<<20) \| (rs1<<15) \| ((rm&0x7)<<12) \| (rd<<7)` |
| `NONE` | `Ecall()` | `return match;` |

All register arguments are masked to 5 bits (`& 0x1FU`) and shifts operate on `uint32_t` (zero signed-shift UB under UBSan).

### 5.4 Frontend Refactor (`decoded_inst.hpp`, `decode_table.hpp`, `decode_table.cpp`)

1. **`src/frontend/decoded_inst.hpp`**:
   - Keeps `InstGroup`, `DecodedInst`, `BitSlice`, `SignExtend`, `InstGroupName`.
   - Replaces the hand-written 210-entry `enum class RvOpcode` and 425-line `RvOpcodeName` switch with `#include "frontend/rv64_opcodes_gen.hpp"`.
   - File drops from **780 lines to ~115 lines**.
2. **`src/frontend/decode_table.hpp`**:
   - Keeps `InstFormat`, `DecodeEntry`, `DecodeRv32`, `DecodeInstruction`.
   - Replaces the 8 hand-written `kRviTable..kRvbTable` arrays (~340 lines) with `#include "frontend/rv64_decode_table_gen.hpp"`, exposing `kAllDecodeEntries`.
   - File drops from **412 lines to ~70 lines**.
3. **`src/frontend/decode_table.cpp`**:
   - Deletes `kExtensionTables` and `kTotalDecodeEntries` sum; builds `MajorOpBuckets` directly from `kAllDecodeEntries` (`kAllDecodeEntries.size()`).
   - Fixes stale comment `"160 entries"` → references `kAllDecodeEntries` dynamically.
   - Keeps `static_assert(kMajorOpBuckets.valid, ...)`, `DecodeMatchedEntry`, `DecodeRv32`, `DecodeInstruction` unchanged in behavior.

### 5.5 CMake & CI Integration

#### CMake (`CMakeLists.txt`)
```cmake
find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(PRISM_ISA_DEF ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/rv64_isa.def)
set(PRISM_GEN_DECODER ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_decoder.py)
set(PRISM_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(PRISM_GEN_OPCODES_HPP ${PRISM_GENERATED_DIR}/frontend/rv64_opcodes_gen.hpp)
set(PRISM_GEN_DECODE_TABLE_HPP ${PRISM_GENERATED_DIR}/frontend/rv64_decode_table_gen.hpp)
set(PRISM_GEN_ASM_HPP ${PRISM_GENERATED_DIR}/tests/rv64_asm_gen.hpp)

add_custom_command(
  OUTPUT
    ${PRISM_GEN_OPCODES_HPP}
    ${PRISM_GEN_DECODE_TABLE_HPP}
    ${PRISM_GEN_ASM_HPP}
  COMMAND ${Python3_EXECUTABLE} ${PRISM_GEN_DECODER}
    --input ${PRISM_ISA_DEF}
    --out-opcodes ${PRISM_GEN_OPCODES_HPP}
    --out-table ${PRISM_GEN_DECODE_TABLE_HPP}
    --out-asm ${PRISM_GEN_ASM_HPP}
  DEPENDS
    ${PRISM_ISA_DEF}
    ${PRISM_GEN_DECODER}
  COMMENT "Generating RV64 ISA opcode, decode table, and test assembler headers"
  VERBATIM
)

add_custom_target(prism_generate_isa
  DEPENDS
    ${PRISM_GEN_OPCODES_HPP}
    ${PRISM_GEN_DECODE_TABLE_HPP}
    ${PRISM_GEN_ASM_HPP}
)

# Header-only INTERFACE target propagating both the generated include root and
# build-order dependency to `prism_frontend` and test binaries without linking
# `prism_frontend` into unrelated test layers (e.g., `prism_machine_gdb_tests`).
add_library(prism_isa_codegen INTERFACE)
add_dependencies(prism_isa_codegen prism_generate_isa)
target_include_directories(prism_isa_codegen INTERFACE ${PRISM_GENERATED_DIR})
```

Target wiring:
- `prism_frontend` links `PUBLIC prism_isa_codegen` (transitively reaches `prism_frontend_ir_tests`, `prism_jit_tests`, `prism_diff_tests`, and `prism_machine`).
- `prism_machine_gdb_tests` links `PRIVATE prism_isa_codegen` (so `test_gdb_stub.cpp`, `test_machine_elf.cpp`, `test_smp.cpp` can `#include "common/rv64_asm.hpp"` cleanly without linking `prism_frontend`).
- `prism_diff_tests` adds `target_include_directories(prism_diff_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)` so `tests/diff/test_ir_vs_jit.cpp` can `#include "common/rv64_asm.hpp"`.

#### CI (`.github/workflows/ci.yml`)
In the `format` job (renamed `Format & Lint (clang-format + include DAG + ISA table)`):
1. Existing `clang-format --dry-run --Werror` over `src/` and `tests/`.
2. Existing `python3 scripts/check_include_dag.py --verbose`.
3. New `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only`.
4. New `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v` (runs `tests/scripts/test_gen_decoder.py`).

### 5.6 Unified Test Assembler (`tests/common/rv64_asm.hpp`) & 8-File Migration

`tests/common/rv64_asm.hpp` (checked-in header, depends only on `<cstdint>`, `core/types.hpp`, and `"tests/rv64_asm_gen.hpp"`) provides in `namespace prism::test_asm`:
1. **All 209 generated typed 32-bit encoders** (`#include "tests/rv64_asm_gen.hpp"`).
2. **8 low-level raw bit-field format encoders** (preserved for negative/illegal/reserved encoding tests and arbitrary funct3/funct7 sweeps):
   - `EncodeR(uint32_t funct7, RegIdx rs2, RegIdx rs1, uint32_t funct3, RegIdx rd, uint32_t opcode)`
   - `EncodeR4(RegIdx rs3, uint32_t fmt, RegIdx rs2, RegIdx rs1, uint32_t rm, RegIdx rd, uint32_t opcode)`
   - `EncodeI(int32_t imm12, RegIdx rs1, uint32_t funct3, RegIdx rd, uint32_t opcode)`
   - `EncodeS(int32_t imm12, RegIdx rs2, RegIdx rs1, uint32_t funct3, uint32_t opcode)`
   - `EncodeB(int32_t imm13, RegIdx rs2, RegIdx rs1, uint32_t funct3, uint32_t opcode)`
   - `EncodeU(uint32_t imm20, RegIdx rd, uint32_t opcode)` (unshifted 20-bit immediate)
   - `EncodeJ(int32_t imm21, RegIdx rd, uint32_t opcode)`
   - `EncodeAmo(uint32_t funct5, bool aq, bool rl, RegIdx rs2, RegIdx rs1, uint32_t funct3, RegIdx rd)`
3. **13 canonical 16-bit RVC encoders** (consolidating the superset from `test_ir_vs_jit.cpp`, `test_translator_tb.cpp`, and `test_chaining.cpp`):
   - `EncodeCNop`, `EncodeCLi`, `EncodeCAddi`, `EncodeCAddi16sp`, `EncodeCMv`, `EncodeCAdd`, `EncodeCSub`, `EncodeCLdsp`, `EncodeCSdsp`, `EncodeCBnez`, `EncodeCJ`, `EncodeCJr`, `EncodeCJalr`.
4. **Convenience aliases**:
   - `Nop()` (`Addi(0, 0, 0)`), `FenceRwRw()` (`Fence(0x3U, 0x3U, 0U)`).

#### Migration Across All 8 Test Files
1. **`tests/unit/test_decoder.cpp`**:
   - Delete local `EncodeR..EncodeAmo` and both duplicate `encode_r4` lambdas; include `"common/rv64_asm.hpp"`.
   - Update `IsaExtensionGatingAndDisjointTables` and `MajorOpcodeBucketsMatchEveryTableEntryAndPriority` to iterate `prism::kAllDecodeEntries` directly (automatically covering all **209** entries including Bitmanip `RVB`).
   - Update `DecodeRvbAll43InstructionsGatingAndRv32Rejections` to filter `kAllDecodeEntries` by `entry.group == InstGroup::RVB` and assert `rvb_count == 43U`.
   - Add a **round-trip test** verifying representative generated `test_asm::*` encoders across all 15 `InstFormat` variants (including unary `R`, `cbo.*`, `I_SHAMT6`, `I_SHAMT5`, `S`, `B`, `U`, `J`, `LR`/`AMO`, `CSR`, `FENCE`, `RS1_RS2`, binary & unary `R_RM`, `R4`, `NONE`) decode back to their exact `RvOpcode`, registers, and immediates.
2. **`tests/unit/test_translators.cpp`** & **`tests/unit/test_translator_tb.cpp`**:
   - Delete local `EncodeR..EncodeAmo`, RVC encoders, `EncodeCsrr*`, `EncodeSfenceVma`, and inline `enc_r/u/sh` lambdas; use `prism::test_asm`.
3. **`tests/unit/test_chaining.cpp`**:
   - Delete local encoders (`EncodeR..EncodeU`, `EncodeEbreak`, `EncodeCAddi`, `EncodeSfenceVma`, `EncodeFenceI`, `EncodeEcall`).
   - Fix the 2 pre-shifted `EncodeU` call sites (`0x3000` → `Auipc(5, 0x3U)`, `0x5000` → `Auipc(10, 0x5U)`).
4. **`tests/diff/test_ir_vs_jit.cpp`**:
   - Delete all 171 lines of duplicated format encoders, CSR/SFENCE encoders, 13 RVC encoders, and inline `encode_r4`/`enc_r`/`enc_u`/`enc_sh`/`enc_cbo` lambdas; use `prism::test_asm`.
5. **`tests/unit/test_smp.cpp`** & **`tests/unit/test_machine_elf.cpp`**:
   - Delete all local format encoders, 20 per-instruction wrappers (`EncodeAdd..EncodeNop`), and inline lambdas; migrate call sites directly to canonical `prism::test_asm::*` (explicitly reconciling the old `(imm, rs1, rd)` / `(imm, rs2, rs1)` wrapper argument order to canonical `Addi(rd, rs1, imm)`, `Lui(rd, imm20)`, `Sd(rs2, rs1, imm)`, `Beq(rs1, rs2, imm)`).
6. **`tests/unit/test_gdb_stub.cpp`**:
   - Delete local `EncI..EncJ` and inline `enc_ld`/`enc_sd`/`enc_amoadd_d`/`enc_cbo_zero`/`enc_lr_d`/`enc_sc_d` lambdas; migrate to `prism::test_asm`.

---

## 6. Verification Plan & What Is Left to the Builder

### Left to the Builder
- Exact comment layout and section formatting inside `src/frontend/rv64_isa.def` (keeping logical blank lines and clear ISA section banners).
- Exact error-message formatting in `scripts/gen_decoder.py` and test cases in `tests/scripts/test_gen_decoder.py` (must cover at minimum: valid `.def`, encoding conflict with witness word, wrong bit-length, bad bit char, unfixed opcode bits `[6:0]`, non-`0b11` low bits, duplicate mnemonic/opcode, unknown group/ext/format, format-vs-mask mismatch).
- Logical commit grouping (expected 4 small Conventional Commits: (1) `rv64_isa.def` + `gen_decoder.py` + Python tests + CMake/CI wiring, (2) frontend `decoded_inst.hpp`/`decode_table.{hpp,cpp}` + `test_decoder.cpp` switchover, (3) `tests/common/rv64_asm.hpp` + frontend/JIT/diff test migration, (4) machine/SMP/GDB test migration).

### Verification Gates
1. `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only` → exit 0.
2. `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v` → all pass.
3. `python3 scripts/check_include_dag.py --verbose` → 0 violations.
4. `clang-format --dry-run --Werror` across all `src/` and `tests/` `.hpp`/`.cpp` files → 0 issues.
5. `ruby -ryaml -e "YAML.load_file('.github/workflows/ci.yml')"` → valid YAML.
6. All 4 CMake presets (`default`, `debug`, `asan-ubsan`, `tsan`) built cleanly with `-DPRISM_WARNINGS_AS_ERRORS=ON` and full `ctest --output-on-failure --timeout 120` passing (0 regressions across all 6 layered unit test targets + `prism_diff_tests`).
