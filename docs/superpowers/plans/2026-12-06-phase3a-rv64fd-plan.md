# `prism-rv` Phase 3A — Full `RV64F` + `RV64D` Floating-Point Extension Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement full IEEE 754-2008 `RV64F` (30 ops) + `RV64D` (32 ops) + `RV64C` FP (4 ops) floating-point support in `prism-rv` with native ARM64 lowering for loads/stores/`FMV`/`FSGNJ`, Berkeley SoftFloat-3 (`source/RISCV/`) C-ABI helpers via a local `vcpkg` overlay port, exact `mstatus.FS`/`SD` + `fcsr` semantics, and 100% pass on official `rv64uf-{p,v}-*` and `rv64ud-{p,v}-*` `riscv-tests` in both `jit` and `ir-interp` modes.

**Architecture:** Extend `CpuState` with `fpr[32]` and `fcsr`; extend `CsrBank` with `fflags`/`frm`/`fcsr` and `F`-gated `mstatus`/`sstatus` `FS` & derived `SD`; encode `fs_state` and `frm_invalid` in `TbKey::flags` for zero-overhead `FS == Dirty` steady-state execution and compile-time `FS == Off` / invalid-`rm` trapping; add `READ_FPR`/`WRITE_FPR` IR ops lowered to single-instruction `[x19, #off]` ARM64 loads/stores without altering `RegAlloc` or `Arm64Trampoline`; and route all rounding/flag/comparison/FMA/conversion ops through 5 C-ABI helpers backed by `berkeley-softfloat-riscv::softfloat` (`PRIVATE` to `prism_runtime`).

**Tech Stack:** C++20, CMake + Ninja + `vcpkg` manifest mode with local overlay port (`cmake/vcpkg-ports/berkeley-softfloat-riscv/`), AsmJit (ARM64), Berkeley SoftFloat-3 (`ucb-bar/berkeley-softfloat-3`, `source/RISCV/`), GoogleTest, pytest + `riscv64-elf-gcc` + `riscv-tests`.

**Spec:** [2026-12-06-phase3a-rv64fd-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-06-phase3a-rv64fd-design.md)

## Global Constraints

- C++20 (`-Wall -Wextra -Wpedantic`), zero compiler warnings on all first-party targets.
- Zero C++ exceptions (`throw`/`try`/`catch`) anywhere in `src/` — use `Status`/`Result<T>`.
- Zero `std::vector<bool>` in any newly written or modified code — use `std::vector<uint8_t>`.
- `rocksql`-aligned 4-space style (`clang-format --dry-run --Werror` clean): `#pragma once` on line 1, closed `// ===...===` file banners, `PascalCase` functions/methods, `SCREAMING_SNAKE_CASE` enum values, right-aligned trailing struct/enum comments.
- Keep `#include <softfloat.h>` strictly private inside `src/core/fp_helpers.cpp`; link `berkeley-softfloat-riscv::softfloat` `PRIVATE` to `prism_runtime` only.
- Preserve `CpuState` standard-layout, trivially-copyable, `offsetof(CpuState, gpr) == 0`, `offsetof(CpuState, pc) == 256`, and `sizeof(CpuState) <= 4096`.
- Do NOT alter `Arm64Trampoline` ABI, `RegAlloc`'s single integer register pool, or the 4-arg `HelperFn` C-ABI signature.
- Never flush `SoftTlb` when only `mstatus.FS` or `fcsr.frm` changes — use `FlushTranslationAndExitSlice(..., /*flush_tlb=*/false)` (`FlushVaddrJit()`).
- Build commands (`cmake --preset default`, `cmake --build --preset default`) require `BypassSandbox: true`; keep `ctest`, `pytest`, `clang-format`, and `git` sandboxed (`BypassSandbox: false`).

## Review Focus

1. **Faulting `FLW`/`FLD` with `mstatus.FS == Initial/Clean`**: A page/access fault on `FLW`/`FLD` must raise the precise load trap and leave `mstatus.FS` unchanged (NOT `Dirty`), verified in Task 6 (`test_translators.cpp`) and Task 7 (`test_ir_vs_jit.cpp`).
2. **`FSGNJ*.S` and `FCLASS.S` on unboxed 64-bit FPRs vs `FSW` and `FMV.X.W` raw pass-through**: Unboxed upper 32 bits (`!= 0xFFFFFFFF`) must canonicalize inputs to `0x7FC00000` for `FSGNJ*.S`/`FCLASS.S`/arithmetic, while `FSW` and `FMV.X.W` must preserve raw low 32 bits without NaN-box substitution (pinned in Tasks 3, 6, 7).
3. **`f0` is NOT hardwired zero**: `READ_FPR f0`, `WRITE_FPR f0`, `IrOptimizer` FPR coalescing, and `C.FLDSP f0` must all read/write `cpu.fpr[0]` faithfully without dropping or zeroing `f0` (pinned in Tasks 4, 5, 6).
4. **Dynamic `frm` transitioning to/from reserved values (`5..7`) across cached TBs**: Writing `frm = 5` via `csrw frm/fcsr` must invalidate `vaddr_slots_`/`JumpCache` so a cached TB previously compiled with `frm_invalid == false` traps `IllegalInstruction` on the next dynamic-`rm` FP instruction, and restoring `frm = 0` must resume normal execution (pinned in Tasks 2, 6, 7).
5. **`FCVT.WU.{S,D}` 64-bit sign-extension & `C.FLD`/`C.FSD` gating under `rv64imafc`**: `FCVT.WU.{S,D}` returning `>= 0x80000000` (including NaN/`+Inf` saturation `0xFFFFFFFF`) must sign-extend bit 31 into `[63:32]` (`0xFFFFFFFFFFFFFFFF`), and `C.FLD`/`C.FSD`/`C.FLDSP`/`C.FSDSP` must decode as `ILLEGAL` when `IsaExt::C` and `IsaExt::F` are enabled without `IsaExt::D` (pinned in Tasks 3, 4, 7).

---

### File Structure Overview

- **vcpkg overlay & build**:
  - Create: `cmake/vcpkg-ports/berkeley-softfloat-riscv/{vcpkg.json,portfile.cmake,CMakeLists.txt,platform.h,berkeley-softfloat-riscv-config.cmake.in}`
  - Modify: `vcpkg.json`, `CMakePresets.json`, `CMakeLists.txt`
- **Core state, CSRs, & SoftFloat helpers**:
  - Modify: `src/core/types.hpp`, `src/core/cpu_state.hpp`, `src/core/isa_config.cpp`, `src/core/csr.{hpp,cpp}`, `src/core/runtime_helpers.{hpp,cpp}`, `src/core/machine.{hpp,cpp}`, `src/main.cpp`
  - Create: `src/core/fp_helpers.cpp`
- **Frontend decoder & translators**:
  - Modify: `src/frontend/decoded_inst.hpp`, `src/frontend/decode_table.{hpp,cpp}`, `src/frontend/rvc_decoder.cpp`, `src/frontend/trans_context.hpp`, `src/frontend/translator.cpp`
  - Create: `src/frontend/trans_rvf.cpp`, `src/frontend/trans_rvd.cpp`
- **Flat IR & ARM64 JIT backend**:
  - Modify: `src/ir/{ir_op.hpp,ir_builder.hpp,ir_builder.cpp,ir_verifier.cpp,ir_printer.cpp,ir_interpreter.cpp,ir_optimizer.cpp}`, `src/jit/reg_alloc.cpp`, `src/jit/arm64/arm64_backend.cpp`
- **Tests & Docs**:
  - Create: `tests/unit/test_fp_helpers.cpp`
  - Modify: `tests/unit/{test_core.cpp,test_csr_trap.cpp,test_decoder.cpp,test_ir.cpp,test_reg_alloc.cpp,test_jit_runtime.cpp,test_translators.cpp,test_translator_tb.cpp,test_machine_elf.cpp}`, `tests/diff/test_ir_vs_jit.cpp`, `tests/system/{conftest.py,README.md}`, `docs/ROADMAP.md`

---

### Task 1: `berkeley-softfloat-riscv` Local `vcpkg` Overlay Port & Build Wiring

**Files:**
- Create: `cmake/vcpkg-ports/berkeley-softfloat-riscv/vcpkg.json`
- Create: `cmake/vcpkg-ports/berkeley-softfloat-riscv/portfile.cmake`
- Create: `cmake/vcpkg-ports/berkeley-softfloat-riscv/CMakeLists.txt`
- Create: `cmake/vcpkg-ports/berkeley-softfloat-riscv/platform.h`
- Create: `cmake/vcpkg-ports/berkeley-softfloat-riscv/berkeley-softfloat-riscv-config.cmake.in`
- Modify: `vcpkg.json`, `CMakePresets.json`, `CMakeLists.txt`

**Interfaces:**
- Produces: CMake imported static library target `berkeley-softfloat-riscv::softfloat` providing `<berkeley-softfloat-riscv/softfloat.h>` and `<berkeley-softfloat-riscv/softfloat_types.h>` compiled with `source/RISCV/specialize.h`, `-DLITTLEENDIAN`, `-DSOFTFLOAT_FAST_INT64`, `-DTHREAD_LOCAL=_Thread_local`, `-DINLINE="static inline"`.

- [ ] **Step 1: Create the overlay port files in `cmake/vcpkg-ports/berkeley-softfloat-riscv/`**
  - `vcpkg.json`: name `berkeley-softfloat-riscv`, version-string `3e-riscv.1`, dependencies `vcpkg-cmake` (`host: true`), `vcpkg-cmake-config` (`host: true`).
  - `portfile.cmake`: `vcpkg_from_github(OUT_SOURCE_PATH SOURCE_PATH REPO ucb-bar/berkeley-softfloat-3 REF b64af41c3276f97f0e181920400ee056b9c88037 SHA512 <verified-hash> HEAD_REF master)`, copy port-bundled `CMakeLists.txt`, `platform.h`, and `berkeley-softfloat-riscv-config.cmake.in` into `${SOURCE_PATH}`, call `vcpkg_cmake_configure`, `vcpkg_cmake_install`, `vcpkg_cmake_config_fixup(PACKAGE_NAME berkeley-softfloat-riscv CONFIG_PATH lib/cmake/berkeley-softfloat-riscv)`, install `COPYING.txt` as copyright, and remove empty `debug/include` / `debug/share`.
  - `platform.h`: 64-bit little-endian Clang/GCC definitions (`LITTLEENDIAN`, `INLINE static inline`, `SOFTFLOAT_FAST_INT64`, `SOFTFLOAT_ROUND_ODD`, `THREAD_LOCAL _Thread_local`).
  - `CMakeLists.txt`: compiles `source/RISCV` specialization files + `source/` primitives + `f32_*`, `f64_*`, `{i,ui}{32,64}_to_f{32,64}`, `softfloat_state.c`, `softfloat_raiseFlags.c`, exports `berkeley-softfloat-riscv::softfloat`, installs headers to `include/berkeley-softfloat-riscv/`.
- [ ] **Step 2: Wire `vcpkg.json`, `CMakePresets.json`, and root `CMakeLists.txt`**
  - Add `"berkeley-softfloat-riscv"` to `vcpkg.json`.
  - Add `"VCPKG_OVERLAY_PORTS": "${sourceDir}/cmake/vcpkg-ports"` to `CMakePresets.json`'s `default` preset.
  - Add `find_package(berkeley-softfloat-riscv CONFIG REQUIRED)` and target verification for `berkeley-softfloat-riscv::softfloat` in `CMakeLists.txt`; link it `PRIVATE` to `prism_runtime`.
- [ ] **Step 3: Configure, build, and verify**
  - Run (unsandboxed): `cmake --preset default` (capture exact archive `SHA512` on first fetch if needed, update `portfile.cmake`, re-run `cmake --preset default` cleanly) and `cmake --build --preset default`.
  - Run (sandboxed): `ctest --preset default --output-on-failure`.
  - Expected: Clean configure + 0 warnings + `2/2` tests pass.
- [ ] **Step 4: Commit**
  - `git commit -m "build(vcpkg): add berkeley-softfloat-riscv overlay port for RV64F/D"`

---

### Task 2: Architectural FP State (`CpuState`, `IsaConfig`, `CsrBank`, `HelperCsr` FS/frm Coherence)

**Files:**
- Modify: `src/core/types.hpp`
- Modify: `src/core/cpu_state.hpp`
- Modify: `src/core/isa_config.cpp`
- Modify: `src/core/csr.hpp`
- Modify: `src/core/csr.cpp`
- Modify: `src/core/runtime_helpers.cpp`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_csr_trap.cpp`

**Interfaces:**
- Produces:
  - `prism::kNumFprs = 32`
  - `CpuState::fpr[kNumFprs]`, `CpuState::fcsr`
  - `prism::csr::{kFflags, kFrm, kFcsr, kFflagsMask, kFrmShift, kFrmMask, kFcsrMask, kMstatusFsShift, kMstatusFsMask, kMstatusFsOff, kMstatusFsInitial, kMstatusFsClean, kMstatusFsDirty, kMstatusSd, kSstatusFsMask, kSstatusSd}`
  - `bool CsrBank::MarkFsDirty() noexcept` (returns `true` iff `FS` transitioned to `Dirty`)
  - `uint8_t CsrBank::FsState() const noexcept` (`0=Off`, `1=Initial/Clean`, `2=Dirty`)

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_core.cpp` and `tests/unit/test_csr_trap.cpp`**
  - `test_core.cpp`:
    - `IsaConfig::Parse("rv64id")` fails with `ErrorCode::INVALID_ARGUMENT`; `IsaConfig::Parse("rv64gc_zicntr_sstc")` succeeds with `F`, `D`, `C`, `ZICSR`, `ZIFENCEI`, `ZICNTR`, `SSTC`.
    - `CpuStateTest`: assert `offsetof(CpuState, fpr) % 8 == 0`, `offsetof(CpuState, fcsr) % 4 == 0`, `sizeof(CpuState) <= 4096`, and existing `offsetof(CpuState, pc) == 256` unchanged.
  - `test_csr_trap.cpp`:
    - `FpCsrsAndMstatusFsDisabledWithoutF`: under `rv64imac_...`, `mstatus`/`sstatus` ignore writes to `FS`/`SD`, and `fflags`/`frm`/`fcsr` reads/writes return `ok == false`.
    - `FpCsrsAndMstatusFsLifecycleWithF`: under `rv64gc_...`, reset `FS == Off` and `SD == 0`; `fflags`/`frm`/`fcsr` reads and writes trap when `FS == Off`; setting `mstatus.FS = Initial` via `mstatus` or `sstatus` enables reads without dirtying `FS`; writing `fflags`/`frm`/`fcsr` sets `mstatus.FS = Dirty` and `mstatus.SD == 1` (`sstatus.SD == 1`); `sstatus` exposes `FS` and read-only `SD`; writing `mstatus.FS = Clean` clears `SD`; `MarkFsDirty()` transitions `Initial`/`Clean` → `Dirty` and returns `true`, then returns `false` when already `Dirty`.
    - `HelperCsrFlushesVaddrOnFsAndFrmInvalidTransitionsWithoutFlushingTlb`: writing `mstatus.FS` or changing `frm` across `0..4 <-> 5..7` via `HelperCsr` triggers `on_flush_vaddr_cache` and zeroes `exec_budget` without flushing `SoftTlb`.
- [ ] **Step 2: Run unit tests to verify failure**
  - Build + `ctest --preset default -R prism_unit_tests --output-on-failure`.
- [ ] **Step 3: Implement `types.hpp`, `cpu_state.hpp`, `isa_config.cpp`, `csr.{hpp,cpp}`, and `HelperCsr` updates**
  - Add `kNumFprs`, append `fpr[kNumFprs]` and `fcsr` to `CpuState`.
  - Enforce `D` implies `F` in `IsaConfig::Parse`.
  - Implement `FS`/`SD` handling in `WriteMstatusValue`, `CsrBank::Sstatus()`, `sstatus` write callback, `MarkFsDirty()`, `FsState()`, and `fflags`/`frm`/`fcsr` descriptors + `IsDynamicAccessAllowed` (`FS != Off`).
  - Update `HelperCsr` in `src/core/runtime_helpers.cpp` to flush `vaddr_cache` (not `SoftTlb`) when `mstatus.FS` changes or when `frm`/`fcsr` writes flip `frm_invalid` or `FS`.
- [ ] **Step 4: Build, format check, and run tests**
  - `clang-format --dry-run --Werror`, build (0 warnings), `ctest --preset default --output-on-failure` -> all pass.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(core,csr): add CpuState FPR/fcsr, mstatus.FS/SD, and FP CSRs"`

---

### Task 3: SoftFloat-3 C-ABI FP Helpers (`fp_helpers.cpp`) & `RuntimeHelperTable`

**Files:**
- Modify: `src/core/runtime_helpers.hpp`
- Modify: `src/core/runtime_helpers.cpp` (`MakeDefaultRuntimeHelpers`)
- Create: `src/core/fp_helpers.cpp`
- Modify: `CMakeLists.txt` (add `src/core/fp_helpers.cpp` to `prism_runtime`, `tests/unit/test_fp_helpers.cpp` to `prism_unit_tests`)
- Create: `tests/unit/test_fp_helpers.cpp`

**Interfaces:**
- Consumes: `CpuState::fcsr`, `CsrBank::MarkFsDirty()`, `RuntimeEnv`, `berkeley-softfloat-riscv::softfloat`.
- Produces:
  - `enum class FpArithOp : uint8_t { ADD, SUB, MUL, DIV, SQRT, MIN, MAX }`
  - `enum class FpFmaOp : uint8_t { MADD, MSUB, NMSUB, NMADD }`
  - `enum class FpCmpOp : uint8_t { EQ, LT, LE, CLASS }`
  - `enum class FpCvtOp : uint8_t { W_S, WU_S, L_S, LU_S, S_W, S_WU, S_L, S_LU, W_D, WU_D, L_D, LU_D, D_W, D_WU, D_L, D_LU, S_D, D_S }`
  - `PackFpArg(uint8_t op, bool is_double, uint8_t rm)` + `UnpackFpOp`, `UnpackFpIsDouble`, `UnpackFpRm`
  - `RuntimeHelperTable::{fp_arith, fp_fma, fp_cmp, fp_cvt, fp_mark_dirty}`
  - `extern "C" uint64_t HelperFp{Arith,Fma,Cmp,Cvt,MarkDirty}(CpuState*, uint64_t, uint64_t, uint64_t, uint64_t)`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_fp_helpers.cpp`**
  - `SinglePrecisionArithmeticAndNanBoxing`: `FADD.S`/`FSUB.S`/`FMUL.S`/`FDIV.S`/`FSQRT.S` produce NaN-boxed results (`upper 32 == 0xFFFFFFFF`), unboxed input (`0x00000000_3F800000`) canonicalizes to `0xFFFFFFFF_7FC00000`, `1.0f / 0.0f` sets `DZ` (`0x08`), `sqrt(-1.0f)` sets `NV` (`0x10`) and returns canonical qNaN, `fcsr.fflags` accumulates stickily.
  - `RoundingModesIncludingRmmAndDynamicFrm`: verify `RNE` (0), `RTZ` (1), `RDN` (2), `RUP` (3), `RMM` (4, e.g. `2.5` -> `3`, `-2.5` -> `-3`), and `DYN` (7 reading `cpu.fcsr >> 5`).
  - `FminFmaxSignedZeroAndNanSemantics`: `FMIN(-0.0, +0.0) == -0.0`, `FMAX(-0.0, +0.0) == +0.0`, `(qNaN, 1.0) -> 1.0` with no `NV`, `(sNaN, 1.0) -> 1.0` with `NV`, `(qNaN, qNaN) -> canonical qNaN` with no `NV`.
  - `FmaFourVariantsSingleAndDouble`: `FMADD`/`FMSUB`/`FNMSUB`/`FNMADD` exact fused rounding (no intermediate rounding) and exact signed-zero signs.
  - `ComparisonsAndFclass`: `FEQ` quiet on qNaN / sets `NV` on sNaN; `FLT`/`FLE` set `NV` on both qNaN and sNaN; `FCLASS.S`/`FCLASS.D` test all 10 bits (`-inf`, `-norm`, `-sub`, `-0`, `+0`, `+sub`, `+norm`, `+inf`, `sNaN`, `qNaN`), unboxed `.S` classifies as `qNaN` (`0x200`), and `FCLASS` never dirties `mstatus.FS` or `fflags`.
  - `ConversionsSaturationAndRv64SignExtension`: `FCVT.WU.{S,D}` on `NaN`/`+Inf`/`0x80000000` returns sign-extended 64-bit (`0xFFFFFFFFFFFFFFFF` / `0xFFFFFFFF80000000`), negative -> `0` + `NV`; `FCVT.W.{S,D}` on `NaN`/`+Inf` -> `0x7FFFFFFF`, `-Inf` -> `0xFFFFFFFF80000000`; `FCVT.{L,LU}.{S,D}` saturation; `FCVT.S.D` / `FCVT.D.S` (including unboxed `.S` and sNaN `NV`).
  - `FsDirtyTrackingAndMarkDirtyHelper`: `HelperFpMarkDirty` transitions `Initial`/`Clean` → `Dirty`, calls `on_flush_vaddr_cache`, and zeroes `exec_budget`; `FEQ` with no flags keeps `FS == Clean`, while `FEQ` with sNaN (`NV`) transitions `FS` → `Dirty`.
- [ ] **Step 2: Run build/tests to verify failure**
- [ ] **Step 3: Implement `runtime_helpers.hpp`, `src/core/fp_helpers.cpp`, and wire `MakeDefaultRuntimeHelpers()` + `CMakeLists.txt`**
  - Include `<berkeley-softfloat-riscv/softfloat.h>` only in `src/core/fp_helpers.cpp` (inside `extern "C"`).
  - Add `static_assert`s verifying SoftFloat flag bit values match RISC-V `fflags` (`NX=1, UF=2, OF=4, DZ=8, NV=16`).
  - Always set `softfloat_detectTininess = softfloat_tininess_afterRounding` and `softfloat_exceptionFlags = 0` before each operation.
- [ ] **Step 4: Build, format check, and run tests**
  - `clang-format --dry-run --Werror`, build (0 warnings), `ctest --preset default -R prism_unit_tests --output-on-failure` -> all pass.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(runtime): add Berkeley SoftFloat-3 RV64F/D C-ABI helpers"`

---

### Task 4: Complete RV64F + RV64D + RV64C FP Decoder (`DecodedInst`, `DecodeTable`, `RvcDecoder`)

**Files:**
- Modify: `src/frontend/decoded_inst.hpp`
- Modify: `src/frontend/decode_table.hpp`
- Modify: `src/frontend/decode_table.cpp`
- Modify: `src/frontend/rvc_decoder.cpp`
- Test: `tests/unit/test_decoder.cpp`

**Interfaces:**
- Produces:
  - `InstGroup::RVF`, `InstGroup::RVD`
  - 62 new `RvOpcode` enumerators (`FLW`..`FMV_W_X` and `FLD`..`FMV_D_X`) + `RvOpcodeName`
  - `DecodedInst::rs3`, `DecodedInst::rm`
  - `InstFormat::R_RM`, `InstFormat::R4`
  - `kRvfTable` (30 entries), `kRvdTable` (32 entries)
  - RV64C expansion for `C.FLD`, `C.FSD`, `C.FLDSP`, `C.FSDSP`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_decoder.cpp`**
  - `DecodeRvfAll30InstructionsAndReservedRejections`: decode every RV64F opcode verifying `op`, `group == RVF`, `ext == F`, `rd`/`rs1`/`rs2`/`rs3`/`rm`/`imm`; reject reserved `rs2 != 0` on `FSQRT.S`/`FMV.X.W`/`FCLASS.S`/`FMV.W.X`, reserved `funct3` on `FMIN`/`FSGNJ`/`FEQ`, and gate all 30 as `ILLEGAL` when `IsaExt::F` is disabled.
  - `DecodeRvdAll32InstructionsAndReservedRejections`: decode every RV64D opcode (including `FCVT.S.D` `rs2=1` and `FCVT.D.S` `rs2=0`), verify `group == RVD`, `ext == D`, reject reserved `rs2`/`funct3`, and gate all 32 as `ILLEGAL` when `IsaExt::F` is on but `IsaExt::D` is off.
  - `DecodeRvcFpInstructionsAndGating`: verify `C.FLD`, `C.FSD`, `C.FLDSP` (explicitly testing `rd == 0` / `f0` is legal!), `C.FSDSP` offsets and register mappings under `rv64gc`; verify all 4 return `ILLEGAL` under `rv64imafc` (`C+F` without `D`).
  - Extend table-overlap self-check to cover `kRvfTable` and `kRvdTable` alongside all existing tables.
- [ ] **Step 2: Run build/tests to verify failure**
- [ ] **Step 3: Implement `decoded_inst.hpp`, `decode_table.{hpp,cpp}`, and `rvc_decoder.cpp`**
  - Note: in `src/frontend/trans_context.hpp`, add placeholder `RVF`/`RVD` cases returning `ILLEGAL` (or forward-declared stubs) if `-Wswitch` requires exhaustive switch handling before Task 6; keep build 0-warning at every commit!
- [ ] **Step 4: Build, format check, and run tests**
  - `clang-format --dry-run --Werror`, build (0 warnings), `ctest --preset default --output-on-failure` -> all pass.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(frontend): add RV64F, RV64D, and RV64C FP instruction decoders"`

---

### Task 5: Flat IR `READ_FPR`/`WRITE_FPR`, Optimizer FPR Coalescing, `RegAlloc`, & `Arm64Backend` Lowering

**Files:**
- Modify: `src/ir/ir_op.hpp`
- Modify: `src/ir/ir_builder.hpp`, `src/ir/ir_builder.cpp`
- Modify: `src/ir/ir_verifier.cpp`
- Modify: `src/ir/ir_printer.cpp`
- Modify: `src/ir/ir_interpreter.cpp`
- Modify: `src/ir/ir_optimizer.cpp`
- Modify: `src/jit/reg_alloc.cpp`
- Modify: `src/jit/arm64/arm64_backend.cpp`
- Test: `tests/unit/test_ir.cpp`, `tests/unit/test_reg_alloc.cpp`, `tests/unit/test_jit_runtime.cpp`

**Interfaces:**
- Consumes: `CpuState::fpr`, `kNumFprs`.
- Produces:
  - `IrOp::READ_FPR`, `IrOp::WRITE_FPR`
  - `IrTemp IrBuilder::EmitReadFpr(RegIdx reg)`
  - `void IrBuilder::EmitWriteFpr(RegIdx reg, IrTemp val)`
  - Full verifier, printer, interpreter, optimizer (FPR coalescing across `f0..f31` with trap/call barriers), `RegAlloc`, and single-instruction ARM64 `ldr`/`str [x19, #kFprOffset + reg*8]` lowering.

- [ ] **Step 1: Write failing unit tests in `test_ir.cpp`, `test_reg_alloc.cpp`, and `test_jit_runtime.cpp`**
  - `test_ir.cpp`:
    - `ReadWriteFprVerifierPrinterInterpreterIncludingF0`: verify `READ_FPR f0` reads `cpu.fpr[0]` (non-zero!), `WRITE_FPR f0` writes `cpu.fpr[0]`, `subop >= 32` fails `VerifyIr`, `PrintIr` outputs `read_fpr f0` / `write_fpr f31`.
    - `OptimizerCoalescesFprsIncludingF0AndFlushesAtBarriers`: `WRITE_FPR f0, t0; READ_FPR f0` coalesces `READ_FPR f0` into `MOV` without dropping `WRITE_FPR f0`; dirty `f0` and `f5` flush before `GUEST_LOAD`, `GUEST_STORE`, and `CALL_HELPER`, and `READ_FPR` after `CALL_HELPER` reloads from `cpu.fpr`.
  - `test_reg_alloc.cpp`: `ReadWriteFprLiveIntervals` verifies `WRITE_FPR` marks `src1` live and `READ_FPR` defines `dst`.
  - `test_jit_runtime.cpp`: `Arm64BackendReadWriteFprAndLiveNzcvPreservation` compiles an `IrBlock` reading/writing `f0` and `f31` across `SET_COND` + `WRITE_FPR` + `BRANCH_COND`, executes via `Arm64Trampoline`, and checks exact `cpu.fpr[0]`/`cpu.fpr[31]` values and live NZCV branch result.
- [ ] **Step 2: Run build/tests to verify failure**
- [ ] **Step 3: Implement `READ_FPR`/`WRITE_FPR` across IR, optimizer, `RegAlloc`, and `Arm64Backend`**
  - In `src/ir/ir_optimizer.cpp`, replace touched `std::vector<bool>` usages with `std::vector<uint8_t>` and cache `fpr[0..31]` (starting from index `0`!).
  - In `src/jit/arm64/arm64_backend.cpp`, add `kFprOffset` `static_assert`s and emit `ldr`/`str` `[x19, #kFprOffset + reg * 8]`, preserving `LiveNzcv` across `WRITE_FPR` (identical to `WRITE_GPR`).
- [ ] **Step 4: Build, format check, and run tests**
  - `clang-format --dry-run --Werror`, build (0 warnings), `ctest --preset default --output-on-failure` -> all pass.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(ir,jit): add READ_FPR/WRITE_FPR ops, FPR coalescing, and ARM64 lowering"`

---

### Task 6: RV64F/RV64D Translators (`trans_rvf.cpp`, `trans_rvd.cpp`), `Translator`, `Machine`, & Default ISA Upgrade

**Files:**
- Create: `src/frontend/trans_rvf.cpp`
- Create: `src/frontend/trans_rvd.cpp`
- Modify: `src/frontend/trans_context.hpp`
- Modify: `src/frontend/translator.cpp`
- Modify: `src/core/machine.hpp`, `src/core/machine.cpp`
- Modify: `src/main.cpp`
- Modify: `CMakeLists.txt` (add `trans_rvf.cpp` and `trans_rvd.cpp` to `prism_frontend`)
- Test: `tests/unit/test_translators.cpp`, `tests/unit/test_translator_tb.cpp`, `tests/unit/test_machine_elf.cpp`

**Interfaces:**
- Consumes: `DecodedInst` (Task 4), `IrBuilder::Emit{Read,Write}Fpr` (Task 5), `RuntimeHelperTable::fp_*` (Task 3), `CsrBank::FsState()` (Task 2).
- Produces:
  - `TransContext::fs_state`, `TransContext::frm_invalid`
  - `TransStatus TranslateRvf(TransContext&, const DecodedInst&)`
  - `TransStatus TranslateRvd(TransContext&, const DecodedInst&)`
  - Updated `BuildTbFlags(csrs, cpu, pc)` with `fs_state` (`[3:2]`) and `frm_invalid` (`[4]`)
  - Default `--isa` = `"rv64gc_zicntr_sstc"` in `MachineConfig` and `src/main.cpp`

- [ ] **Step 1: Write failing unit tests in `test_translators.cpp`, `test_translator_tb.cpp`, and `test_machine_elf.cpp`**
  - `test_translators.cpp`:
    - `TranslateRvfNativeLoadStoreFmvFsgnjAndUnbox`: verify `FLW` NaN-boxes, `FSW` & `FMV.X.W` pass raw low 32 bits (`FMV.X.W` sign-extended) even when unboxed, `FMV.W.X` NaN-boxes, `FSGNJ*.S` unboxes unboxed inputs to `0x7FC00000` and NaN-boxes output, `FSGNJ*.D` / `FLD` / `FSD` / `FMV.{X,D}.{D,X}` work natively with zero helper calls under `fs_state == 2`.
    - `TranslateRvfRvdFsOffAndInvalidRmTrap`: verify `fs_state == 0` traps `IllegalInstruction` on ALL FP ops (including `FLW`/`FSW`/`FMV.X.W`/`FCLASS`); static `rm ∈ {5,6}` traps; dynamic `rm == 7` traps iff `frm_invalid == true`.
    - `TranslateRvfCleanToDirtyAndFaultingLoadPreservesClean`: under `fs_state == 1 (Clean)`, a faulting `FLW` traps `LOAD_PAGE_FAULT` / `LOAD_ACCESS_FAULT` and leaves `mstatus.FS == Clean` (`SD == 0`), whereas a succeeding `FLW` marks `mstatus.FS == Dirty` (`SD == 1`).
  - `test_translator_tb.cpp` & `test_machine_elf.cpp`:
    - `MachineDefaultIsaIsRv64gcAndRunsFpProgram`: default `MachineConfig` executes `FLW`/`FADD.S`/`FMADD.D`/`FCVT.W.D`/`C.FLD`/`C.FSD` end-to-end under both `JIT` and `IR_INTERP`; verify `--isa rv64imac_zicsr_zifencei_zicntr_sstc` still traps FP ops as `IllegalInstruction`.
    - `MachineTbCacheSeparatesFsAndFrmInvalidFlags`: verify a loop executing dynamic-`rm` `FADD.D` runs cleanly with `frm = 0`, traps `IllegalInstruction` immediately after `csrw frm, 5` (no stale TB hit), and resumes cleanly after `csrw frm, 0`; verify `mstatus.FS` `Dirty -> Off -> Clean -> Dirty` transitions never execute stale cached TBs.
- [ ] **Step 2: Run build/tests to verify failure**
- [ ] **Step 3: Implement `trans_rvf.cpp`, `trans_rvd.cpp`, `trans_context.hpp`, `translator.cpp`, `machine.{hpp,cpp}`, `main.cpp`, and `CMakeLists.txt`**
  - Keep `TranslateRvf` and `TranslateRvd` crisp and DRY (e.g., shared local helper for native `FSGNJ.S` branchless unbox + NaN-box, and `FinishFprWrite` helper that emits `fp_mark_dirty` + `EmitSerializedExit` iff `ctx.fs_state == 1`).
  - Check if any existing test in `test_machine_elf.cpp` asserts `misa` without `F`/`D` under default `MachineConfig` and update if needed.
- [ ] **Step 4: Build, format check, and run tests**
  - `clang-format --dry-run --Werror`, build (0 warnings), `ctest --preset default --output-on-failure` -> all pass.
- [ ] **Step 5: Commit**
  - `git commit -m "feat(frontend,machine): add RV64F/D translators, FS/frm TB flags, and RV64GC default"`

---

### Task 7: Differential IR-vs-JIT FP Tests, Official `rv64uf`/`rv64ud` `riscv-tests`, & Full Regression Verification

**Files:**
- Modify: `tests/diff/test_ir_vs_jit.cpp`
- Modify: `tests/system/conftest.py`
- Modify: `tests/system/README.md`
- Modify: `docs/ROADMAP.md`

**Interfaces:**
- Consumes: Complete Phase 3A emulator (`prism-rv` + `prism_diff_tests`).
- Produces: Full IR-vs-JIT FP differential coverage + `rv64uf-p-*`, `rv64uf-v-*`, `rv64ud-p-*`, `rv64ud-v-*` integrated into `tests/system/test_riscv_tests.py`.

- [ ] **Step 1: Extend `tests/diff/test_ir_vs_jit.cpp` with FPR/fcsr/mstatus parity & RV64FD differential tests**
  - Update the differential harness comparison to assert bit-identical `cpu.fpr[0..31]`, `cpu.fcsr`, and `csrs.Mstatus()`.
  - Add differential tests covering:
    1. `Rv64fLoadStoreMoveSignInjectAndUnboxParity` (aligned/unaligned/page-crossing `FLW`/`FSW`, `FMV.X.W`/`FMV.W.X`, `FSGNJ*.S` on both boxed & unboxed inputs, `f0` read/write).
    2. `Rv64dAndRvcFpArithmeticFmaMinMaxCmpCvtParity` (`FLD`/`FSD`/`C.FLD`/`C.FSD`/`C.FLDSP f0`/`C.FSDSP`, `FADD`/`FSUB`/`FMUL`/`FDIV`/`FSQRT`, 4 FMAs, `FMIN`/`FMAX` signed zeros & NaNs, `FEQ`/`FLT`/`FLE`/`FCLASS`, all 18 `FCVT.*`, sticky `fflags`, all 5 rounding modes).
    3. `Rv64fdFsLifecycleFaultingLoadAndDynamicFrmTrapParity` (`FS == Off` trap, `Initial -> Dirty` on succeeding `FLW`, faulting `FLW` preserving `FS == Clean`, `FEQ` quiet vs signaling `FS` transition, dynamic `frm = 5` trap and recovery).
- [ ] **Step 2: Build official `rv64uf-{p,v}-*` and `rv64ud-{p,v}-*` `riscv-tests` ELFs and enable them in `conftest.py`**
  - In `/tmp/prism-rv-workloads/riscv-tests/isa`, build `rv64uf` and `rv64ud` targets with `riscv64-elf-gcc` (using the same toolchain already installed at `/opt/homebrew/bin/riscv64-elf-gcc`).
  - Add `"rv64uf-p-"`, `"rv64uf-v-"`, `"rv64ud-p-"`, `"rv64ud-v-"` to `RISCV_TESTS_SUITES` in `tests/system/conftest.py` and document them in `tests/system/README.md`.
- [ ] **Step 3: Run full verification suite**
  - `ctest --preset default --output-on-failure` (all unit + diff tests 100% pass).
  - `RISCV_TESTS_DIR=/tmp/prism-rv-workloads/riscv-tests/isa .venv/bin/pytest tests/system/test_riscv_tests.py -q` (all `rv64ui/um/ua/uc/uf/ud/mi/si` ELFs in BOTH `jit` and `ir-interp` 100% pass!).
  - `XV6_DIR=/tmp/prism-rv-workloads/xv6-riscv .venv/bin/pytest tests/system/test_xv6.py -k "not full_usertests" -q` (boot + `usertests -q` 100% pass with zero regressions under new default `rv64gc_zicntr_sstc`).
  - `clang-format --dry-run --Werror` across all `src/` and `tests/` C++ files.
  - Static check: zero `throw`/`try`/`catch` in `src/`, zero `std::vector<bool>` in Phase 3A diff, zero compiler warnings.
- [ ] **Step 4: Update `docs/ROADMAP.md` marking Phase 3A complete with verified test counts and commit**
  - `git commit -m "test(fp): add RV64F/D differential tests, enable rv64uf/ud riscv-tests, and update roadmap"`
