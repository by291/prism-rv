# Frontend ISA Table, Decoder Codegen & Unified Test Assembler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the duplicated hand-maintained RV64 opcode enums, 8 decode tables, 425-line `RvOpcodeName` switch, and 8 test-local instruction encoders with a single declarative `src/frontend/rv64_isa.def`, a build-time Python 3 code generator (`scripts/gen_decoder.py`), and a shared `tests/common/rv64_asm.hpp`.

**Architecture:** `scripts/gen_decoder.py` parses and strictly validates all 209 32-bit RV64 instructions in `src/frontend/rv64_isa.def` (including $O(N^2)$ pairwise overlap detection) and writes 3 self-contained headers into `${CMAKE_CURRENT_BINARY_DIR}/generated/` (`frontend/rv64_opcodes_gen.hpp`, `frontend/rv64_decode_table_gen.hpp`, `tests/rv64_asm_gen.hpp`). CMake wires them via a header-only `INTERFACE` library `prism_isa_codegen` depending on `prism_generate_isa` so `prism_frontend`, `prism_machine_gdb_tests`, and `prism_diff_tests` get deterministic build ordering and include roots without widening Track 4's layered library boundaries.

**Tech Stack:** C++20, Python 3 (stdlib only), CMake 3.25+ / Ninja, GoogleTest, GitHub Actions CI.

**Spec:** `docs/superpowers/specs/2026-12-09-frontend-isa-codegen-design.md`

## Global Constraints
- Follow `.clang-format` across all checked-in C++ files (`clang-format --dry-run --Werror`).
- Use logical blank lines separating logical blocks and detailed comments explaining invariants, bit-field layouts, and CMake/CI wiring.
- Zero third-party Python packages; `scripts/gen_decoder.py` and `tests/scripts/test_gen_decoder.py` use Python 3 stdlib only.
- Generated `.hpp` files MUST NOT be checked into git; they live exclusively under `${CMAKE_CURRENT_BINARY_DIR}/generated/`.
- All C++ code (including generated headers) must compile cleanly with `-DPRISM_WARNINGS_AS_ERRORS=ON` (`-Wall -Wextra -Wpedantic -Werror`) across `default`, `debug`, `asan-ubsan`, and `tsan`.
- `scripts/check_include_dag.py --verbose` must report 0 violations; `prism_machine_gdb_tests` must NOT link `prism_frontend`.
- Commit in small, logically grouped Conventional Commits without meaningless `phase*`/`track*` labels.

## Review Focus
- **Bit-pattern transcription fidelity**: Every single one of the 209 `(mask, match, op, group, ext, format)` tuples generated from `src/frontend/rv64_isa.def` must match the pre-refactor tables in `src/frontend/decode_table.hpp` bit-for-bit, and every `RvOpcodeName` string must match `decoded_inst.hpp` verbatim (pinned by Task 1 validation + Task 2 `test_decoder.cpp` exhaustive verification).
- **Conditional atomic write in `gen_decoder.py`**: Writing generated headers unconditionally on every invocation would invalidate Ninja timestamps; `gen_decoder.py` must write via temp-file/in-memory compare and skip touching unchanged outputs, while still creating missing parent directories (pinned by Task 1 `test_gen_decoder.py`).
- **Negative signed-immediate / UBSan hygiene in generated `test_asm` encoders**: `I`, `S`, `B`, `J` encoders take signed `int32_t` immediates; all bit extraction and shifting must cast to `uint32_t` before masking/shifting to avoid signed-shift UB under UBSan (pinned by Task 3 `test_decoder.cpp` round-trip test with negative immediates + `asan-ubsan` preset).
- **Pre-shifted `EncodeU` and reversed wrapper argument order during test migration**: `test_chaining.cpp` previously passed pre-shifted `0x3000`/`0x5000` to `EncodeU` (must become unshifted `0x3U`/`0x5U` via `Auipc(rd, imm20)`), and `test_smp.cpp`/`test_machine_elf.cpp` wrappers used `(imm, rs1, rd)` / `(imm, rs2, rs1)` / `(imm, rs2, rs1)` for `Addi`/`Lui`/`Sd`/`Beq` (must match canonical `Addi(rd, rs1, imm)`, `Lui(rd, imm20)`, `Sd(rs2, rs1, imm)`, `Beq(rs1, rs2, imm)` — pinned by Task 3 & Task 4 full `ctest` runs).
- **Parallel Ninja build ordering for non-`prism_frontend` test targets**: `prism_machine_gdb_tests` does not link `prism_frontend`; it must link `PRIVATE prism_isa_codegen` so `tests/rv64_asm_gen.hpp` is guaranteed to exist before compiling `test_gdb_stub.cpp`, `test_machine_elf.cpp`, and `test_smp.cpp` from a clean build directory (pinned by Task 1 & Task 4 clean configure/build).

---

### Task 1: Declarative ISA Table, Python Generator, Unit Tests, CMake & CI Wiring

**Files:**
- Create: `src/frontend/rv64_isa.def`
- Create: `scripts/gen_decoder.py` (executable)
- Create: `tests/scripts/test_gen_decoder.py`
- Modify: `CMakeLists.txt` (add `Python3`, `add_custom_command`, `prism_generate_isa`, `prism_isa_codegen`, link `prism_frontend` / `prism_machine_gdb_tests` / `prism_diff_tests`, add `tests` include dir on `prism_diff_tests`)
- Modify: `.github/workflows/ci.yml` (add `--validate-only` and Python `unittest` steps to `format` job)

**Interfaces:**
- Produces:
  - `src/frontend/rv64_isa.def`: 209 32-bit instruction records (`mnemonic pattern group ext format`), exact 1:1 parity with `kRviTable..kRvbTable`.
  - `scripts/gen_decoder.py`: CLI `--input`, `--out-opcodes`, `--out-table`, `--out-asm`, `--validate-only`.
  - Generated `${CMAKE_CURRENT_BINARY_DIR}/generated/frontend/rv64_opcodes_gen.hpp`: `enum class RvOpcode : uint16_t` (210 enumerators: `ILLEGAL = 0` + 209 ops), `kRvOpcodeCount = 210`, `kRvOpcodeNames`, `constexpr std::string_view RvOpcodeName(RvOpcode) noexcept`.
  - Generated `${CMAKE_CURRENT_BINARY_DIR}/generated/frontend/rv64_decode_table_gen.hpp`: `inline constexpr std::array<DecodeEntry, 209> kAllDecodeEntries`.
  - Generated `${CMAKE_CURRENT_BINARY_DIR}/generated/tests/rv64_asm_gen.hpp`: 209 `constexpr uint32_t` typed encoders in `namespace prism::test_asm` matching Spec Section 5.3 table.
  - CMake `INTERFACE` library `prism_isa_codegen` exposing `${CMAKE_CURRENT_BINARY_DIR}/generated` and depending on `prism_generate_isa`.

- [ ] **Step 1: Write `src/frontend/rv64_isa.def` covering all 209 instructions**
  Transcribe every entry from `kRviTable` (52), `kRvmTable` (13), `kRvaTable` (22), `kRvfTable` (30), `kRvdTable` (32), `kZicsrTable` (6), `kPrivTable` (11), and `kRvbTable` (43) into readable 32-bit QEMU-decodetree bit patterns with `_` field separators, grouped by ISA extension with detailed section comments (including why `LR` fixes `rs2 == 0`, why `CBO.*` fixes `rd == 0`, and why RV32-only `zext.h`/`rev8` are excluded).

- [ ] **Step 2: Write `tests/scripts/test_gen_decoder.py` (TDD — tests fail before generator exists)**
  Cover:
  1. Valid parsing & validation of the real `src/frontend/rv64_isa.def` (asserts 209 entries, zero errors).
  2. Exact bit-for-bit cross-check of all 209 parsed `(mask, match, opcode, group, ext, format)` entries against `src/frontend/decode_table.hpp` (during Task 1 before `decode_table.hpp` is simplified; after Task 2, retain a focused structural invariant test checking counts per group/ext and representative encodings).
  3. Pairwise overlap rejection: two overlapping patterns fail with non-zero exit / exception and report both mnemonics, line numbers, and a witness word matching both.
  4. Malformed input rejections: wrong token count, invalid bit length (31 or 33 bits), invalid bit character (`x`), unfixed opcode `[6:0]`, low bits != `11`, duplicate mnemonic, duplicate derived `RvOpcode`, unknown `group`/`ext`/`format`, and format-vs-mask mismatch (e.g., `R` with fixed `rd`, `I_SHAMT6` with unfixed bit 26, `RS1_RS2` with unfixed `rd`).
  5. Conditional write idempotency: running generation twice into a temp dir preserves mtime on the second run when content is unchanged.

- [ ] **Step 3: Implement `scripts/gen_decoder.py`**
  Pure Python 3 stdlib, well-structured with logical blank lines and detailed docstrings/comments:
  - `parse_isa_def(path)` -> `list[IsaEntry]`
  - `validate_entries(entries)` -> raises `ValidationError` listing all errors cleanly (including witness word `match_i | match_j` on overlap)
  - `render_opcodes_header(entries)`, `render_decode_table_header(entries)`, `render_asm_header(entries)` (all shifts cast to `uint32_t`, all generated files prefixed with clear `// AUTO-GENERATED — DO NOT EDIT` banners)
  - `write_if_changed(path, content)` (creates parent dirs, compares existing content, writes atomically via temp file + `os.replace` only when changed)
  - Mark `scripts/gen_decoder.py` executable (`chmod +x`).

- [ ] **Step 4: Run Python validation & unit tests**
  Run:
  - `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only`
  - `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v`
  Verify exact 209/209 bit-for-bit parity with existing `src/frontend/decode_table.hpp` and `decoded_inst.hpp` before touching C++ files.

- [ ] **Step 5: Wire `CMakeLists.txt` and `.github/workflows/ci.yml`**
  - In `CMakeLists.txt`: add `find_package(Python3 COMPONENTS Interpreter REQUIRED)`, `add_custom_command` generating the 3 headers into `${CMAKE_CURRENT_BINARY_DIR}/generated/`, `add_custom_target(prism_generate_isa ...)`, `add_library(prism_isa_codegen INTERFACE)` with `add_dependencies` + `target_include_directories`. Link `PUBLIC prism_isa_codegen` on `prism_frontend`, `PRIVATE prism_isa_codegen` on `prism_machine_gdb_tests`, and add `target_include_directories(prism_diff_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)`.
  - In `.github/workflows/ci.yml`: update `format` job name and add `--validate-only` + `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v`.
  - Verify configure + build of `prism_generate_isa` + full `default` preset build and `ruby -ryaml` YAML validation.

- [ ] **Step 6: Commit**
  ```bash
  git add src/frontend/rv64_isa.def scripts/gen_decoder.py tests/scripts/test_gen_decoder.py CMakeLists.txt .github/workflows/ci.yml
  git commit -m "build(frontend): add declarative rv64_isa.def and decoder codegen pipeline"
  ```

---

### Task 2: Switch Frontend Decoder & `test_decoder.cpp` to Generated Headers

**Files:**
- Modify: `src/frontend/decoded_inst.hpp`
- Modify: `src/frontend/decode_table.hpp`
- Modify: `src/frontend/decode_table.cpp`
- Modify: `tests/unit/test_decoder.cpp` (table iteration & `kAllDecodeEntries` coverage; encoder migration happens in Task 3)
- Modify: `tests/scripts/test_gen_decoder.py` (if Step 2 of Task 1 parsed old `decode_table.hpp`, switch that test to assert self-contained ISA table counts & representative bitmasks)

**Interfaces:**
- Consumes: `generated/frontend/rv64_opcodes_gen.hpp`, `generated/frontend/rv64_decode_table_gen.hpp` from Task 1.
- Produces:
  - `prism::RvOpcode`, `prism::kRvOpcodeCount`, `prism::RvOpcodeName` (via `decoded_inst.hpp`).
  - `prism::kAllDecodeEntries` (209 entries, via `decode_table.hpp`), retiring `kRviTable..kRvbTable`.

- [ ] **Step 1: Slim `src/frontend/decoded_inst.hpp`**
  Replace the hand-written `enum class RvOpcode` and 425-line `RvOpcodeName` switch with `#include "frontend/rv64_opcodes_gen.hpp"`. Update file header comments to reflect codegen from `rv64_isa.def` (remove stale Phase comments). Preserve `InstGroup`, `DecodedInst`, `BitSlice`, `SignExtend`, and `InstGroupName` untouched.

- [ ] **Step 2: Slim `src/frontend/decode_table.hpp` and simplify `src/frontend/decode_table.cpp`**
  - In `decode_table.hpp`: keep `InstFormat`, `DecodeEntry`, `DecodeRv32`, `DecodeInstruction`; replace all 8 `k*Table` arrays with `#include "frontend/rv64_decode_table_gen.hpp"`.
  - In `decode_table.cpp`: delete `kExtensionTables` and `kTotalDecodeEntries` sum; build `MajorOpBuckets` directly over `kAllDecodeEntries` (`kAllDecodeEntries.size()`), keeping `static_assert(kMajorOpBuckets.valid, ...)`, `DecodeMatchedEntry`, `DecodeRv32`, and `DecodeInstruction`.

- [ ] **Step 3: Update `tests/unit/test_decoder.cpp` to use `prism::kAllDecodeEntries`**
  - In `IsaExtensionGatingAndDisjointTables`: iterate `prism::kAllDecodeEntries` directly (asserting `kAllDecodeEntries.size() == 209U`, fixing the previous `kRvbTable` omission) and test `RvOpcodeName` bounds fallback (`static_cast<RvOpcode>(9999)` -> `"unknown"`).
  - In `MajorOpcodeBucketsMatchEveryTableEntryAndPriority`: iterate `prism::kAllDecodeEntries` directly.
  - In `DecodeRvbAll43InstructionsGatingAndRv32Rejections`: filter `prism::kAllDecodeEntries` by `entry.group == InstGroup::RVB` and assert `rvb_count == 43U`.

- [ ] **Step 4: Build & verify**
  Run:
  - `python3 scripts/check_include_dag.py --verbose` (verify 0 violations)
  - `clang-format --dry-run --Werror src/frontend/decoded_inst.hpp src/frontend/decode_table.hpp src/frontend/decode_table.cpp tests/unit/test_decoder.cpp`
  - `cmake --build --preset default --parallel` and `ctest --preset default --output-on-failure --timeout 120 -j 8`
  - `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v`

- [ ] **Step 5: Commit**
  ```bash
  git add src/frontend/decoded_inst.hpp src/frontend/decode_table.hpp src/frontend/decode_table.cpp tests/unit/test_decoder.cpp tests/scripts/test_gen_decoder.py
  git commit -m "refactor(frontend): drive RvOpcode and decode table from generated rv64_isa headers"
  ```

---

### Task 3: Add `tests/common/rv64_asm.hpp` and Migrate Frontend, JIT & Diff Tests

**Files:**
- Create: `tests/common/rv64_asm.hpp`
- Modify: `tests/unit/test_decoder.cpp`
- Modify: `tests/unit/test_translators.cpp`
- Modify: `tests/unit/test_translator_tb.cpp`
- Modify: `tests/unit/test_chaining.cpp`
- Modify: `tests/diff/test_ir_vs_jit.cpp`

**Interfaces:**
- Consumes: `generated/tests/rv64_asm_gen.hpp` (from Task 1), `core/types.hpp` (`RegIdx`).
- Produces: `tests/common/rv64_asm.hpp` (`namespace prism::test_asm`) exporting:
  - All 209 generated typed encoders (`Add`, `Addi`, `Sd`, `Beq`, `Lui`, `Jal`, `LrD`, `AmoaddD`, `Csrrw`, `Fence`, `SfenceVma`, `FaddS`, `FsqrtS`, `FmaddS`, `CboZero`, `Ecall`, etc.)
  - 8 low-level raw format encoders (`EncodeR`, `EncodeR4`, `EncodeI`, `EncodeS`, `EncodeB`, `EncodeU`, `EncodeJ`, `EncodeAmo`) with unsigned-safe bit ops and unshifted `imm20` on `EncodeU`
  - 13 RVC 16-bit encoders (`EncodeCNop`, `EncodeCLi`, `EncodeCAddi`, `EncodeCAddi16sp`, `EncodeCMv`, `EncodeCAdd`, `EncodeCSub`, `EncodeCLdsp`, `EncodeCSdsp`, `EncodeCBnez`, `EncodeCJ`, `EncodeCJr`, `EncodeCJalr`)
  - Convenience aliases `Nop()` and `FenceRwRw()`.

- [ ] **Step 1: Create `tests/common/rv64_asm.hpp`**
  Write clean header with detailed doc-header documenting exact parameter conventions per `InstFormat` (especially `S`-type `rs2, rs1, imm12`, `B`-type `rs1, rs2, offset`, unshifted `imm20` for `U`-type, and `CSR` `rd, csr, rs1_or_zimm`), include `"tests/rv64_asm_gen.hpp"`, and provide the 8 raw format encoders, 13 RVC encoders, and `Nop()`/`FenceRwRw()` with logical blank lines and comments.

- [ ] **Step 2: Migrate `tests/unit/test_decoder.cpp` and add generated-encoder round-trip test**
  - Replace local `EncodeR..EncodeAmo` and both inline `encode_r4` lambdas with `#include "common/rv64_asm.hpp"` (`using namespace prism::test_asm;` inside anonymous namespace or test scope).
  - Add `TEST(DecoderTest, GeneratedTestAsmEncodersRoundTripAcrossAllFormats)` verifying representative generated encoders across all 15 `InstFormat` variants (including negative immediates for `I`/`S`/`B`/`J`, unary `R` `Clz`/`FmvXW`, fixed-`rd` `CboZero`, `I_SHAMT6` `Slli`, `I_SHAMT5` `Slliw`, `U` `Lui`, `AMO` `LrD` & `AmoaddD` with `aq/rl`, `CSR` `Csrrw`, `FENCE`, `RS1_RS2` `SfenceVma`, binary & unary `R_RM` `FaddS`/`FsqrtS`, `R4` `FmaddS`, `NONE` `Ecall`) decode back to their exact `RvOpcode`, registers, and immediates.

- [ ] **Step 3: Migrate `test_translators.cpp`, `test_translator_tb.cpp`, `test_chaining.cpp`, and `test_ir_vs_jit.cpp`**
  - Delete all local duplicated format encoders, RVC encoders, named CSR/Priv helpers, and inline encoding lambdas (`encode_r4`, `enc_r`, `enc_u`, `enc_sh`, `enc_cbo`).
  - In `test_chaining.cpp`: convert the 2 pre-shifted `EncodeU` sites (`EncodeU(0x3000, 5, 0x17U)` -> `Auipc(5, 0x3U)` and `EncodeU(0x5000, 10, 0x17U)` -> `Auipc(10, 0x5U)`).

- [ ] **Step 4: Format, build, and test**
  Run:
  - `clang-format --dry-run --Werror tests/common/rv64_asm.hpp tests/unit/test_decoder.cpp tests/unit/test_translators.cpp tests/unit/test_translator_tb.cpp tests/unit/test_chaining.cpp tests/diff/test_ir_vs_jit.cpp`
  - `cmake --build --preset default --parallel`
  - `ctest --preset default --output-on-failure --timeout 120 -j 8`

- [ ] **Step 5: Commit**
  ```bash
  git add tests/common/rv64_asm.hpp tests/unit/test_decoder.cpp tests/unit/test_translators.cpp tests/unit/test_translator_tb.cpp tests/unit/test_chaining.cpp tests/diff/test_ir_vs_jit.cpp
  git commit -m "test(frontend): add shared rv64_asm.hpp and deduplicate frontend, JIT, and diff test encoders"
  ```

---

### Task 4: Migrate Machine, SMP & GDB Tests to `tests/common/rv64_asm.hpp`

**Files:**
- Modify: `tests/unit/test_smp.cpp`
- Modify: `tests/unit/test_machine_elf.cpp`
- Modify: `tests/unit/test_gdb_stub.cpp`

**Interfaces:**
- Consumes: `tests/common/rv64_asm.hpp` (via `prism_isa_codegen` on `prism_machine_gdb_tests` from Task 1).

- [ ] **Step 1: Migrate `tests/unit/test_smp.cpp`**
  Delete local `EncodeR..EncodeAmo`, all 20 named wrappers (`EncodeAdd..EncodeNop`), and inline lambdas (`encode_or/slli/csrrsi/jalr`). Migrate call sites to `prism::test_asm::*`, carefully reconciling parameter orders (`Addi(rd, rs1, imm)`, `Lui(rd, imm20)`, `Slli(rd, rs1, shamt)`, `Lbu(rd, rs1, imm)`, `Ld(rd, rs1, imm)`, `Sb(rs2, rs1, imm)`, `Sw(rs2, rs1, imm)`, `Sd(rs2, rs1, imm)`, `Beq(rs1, rs2, imm)`, `Bne(rs1, rs2, imm)`, `Jal(rd, imm)`, `Jalr(rd, rs1, imm)`, `Csrrw`/`Csrrs`/`Csrrc`/`Csrrsi`, `FenceRwRw`, `Wfi`, `Mret`, `Nop`).

- [ ] **Step 2: Migrate `tests/unit/test_machine_elf.cpp`**
  Delete local `EncodeI..EncodeJ`, all 20 named wrappers (`EncodeLui..EncodeJalr`), and inline lambdas (`encode_r`, `encode_or/ld/cbo_zero/amoadd_d`). Migrate call sites to canonical `prism::test_asm::*` (reconciling old `(imm, rs1, rd)` / `(imm, rs2, rs1)` argument orders).

- [ ] **Step 3: Migrate `tests/unit/test_gdb_stub.cpp`**
  Delete local `EncI..EncJ` and all inline encoding lambdas (`enc_ld/sd/amoadd_d/cbo_zero`, `enc_lr_d/sc_d`, `enc_sd`). Migrate call sites to `prism::test_asm::*`.

- [ ] **Step 4: Format, build, and verify**
  Run:
  - `clang-format --dry-run --Werror tests/unit/test_smp.cpp tests/unit/test_machine_elf.cpp tests/unit/test_gdb_stub.cpp`
  - `cmake --build --preset default --parallel`
  - `ctest --preset default --output-on-failure --timeout 120 -j 8`

- [ ] **Step 5: Commit**
  ```bash
  git add tests/unit/test_smp.cpp tests/unit/test_machine_elf.cpp tests/unit/test_gdb_stub.cpp
  git commit -m "test(machine): deduplicate SMP, ELF boot, and GDB stub instruction encoders"
  ```

---

### Task 5: Whole-Branch Review & 4-Preset Verification

- [ ] **Step 1: Dispatch fresh Whole-Branch Final Reviewer (`pro`)** reviewing the full Track 5A diff against the spec, CMake/CI wiring, include DAG, `-Werror`, and test migrations.
- [ ] **Step 2: Run full verification matrix**:
  - `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only`
  - `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v`
  - `python3 scripts/check_include_dag.py --verbose`
  - Repo-wide `clang-format --dry-run --Werror` across `src/` and `tests/`
  - `ruby -ryaml -e "YAML.load_file('.github/workflows/ci.yml'); puts 'YAML_OK'"`
  - Configure + build + `ctest --output-on-failure --timeout 120 -j 8` across all 4 presets (`default`, `debug`, `asan-ubsan`, `tsan`) with `-DPRISM_WARNINGS_AS_ERRORS=ON`
  - Verify `git status --short` is clean (zero generated files tracked or untracked in repo).
