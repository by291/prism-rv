# `prism-rv` Phase 3A — Full `RV64F` + `RV64D` Floating-Point Extension Design

- **Date**: 2026-12-06
- **Status**: Approved
- **Prerequisite**: Phase 2 complete (`ff79d51`, `docs/ROADMAP.md` updated in `18fecce`)

---

## 1. Intent & Why

Phases 1 and 2 delivered a fast, spec-accurate `RV64IMAC` ARM64 JIT emulator (`335/335` `riscv-tests`, full `xv6-riscv` `usertests` at `2.72×` QEMU TCG speed, `compute_bench` at `153%` QEMU TCG). To advance toward standard `RV64GC` Linux/ELF workloads and full floating-point ISA compliance, Phase 3 is split into two focused milestones:

- **Phase 3A (this design)**: Complete **IEEE 754-2008 `RV64F` + `RV64D` + `RV64C` FP** support with bit-exact NaN-boxing, canonical NaN payloads, dynamic/static rounding modes, sticky `fflags` accumulation, `mstatus.FS` / `SD` lifecycle tracking, and official `rv64uf-{p,v}-*` + `rv64ud-{p,v}-*` verification.
- **Phase 3B (next)**: GDB Remote Serial Protocol (RSP) Stub.

The primary engineering risk in floating-point emulation is subtle IEEE 754 / RISC-V divergence from host ARM64 hardware FPU semantics: RISC-V mandates `after-rounding` tininess detection, canonical quiet NaNs (`0x7FC00000` / `0x7FF8000000000000`), strict NaN-boxing of single-precision values inside 64-bit FPRs, RISC-V-specific `FMIN`/`FMAX` signed-zero/NaN semantics, and exact integer conversion saturation (`INT_MAX`/`UINT_MAX` on NaN). Native host ARM64 `fadd`/`fcvt` instructions differ on NaN payload propagation, tininess, `RMM` rounding, and overflow saturation.

Therefore, Phase 3A adopts **Approach 1**:
1. **Native ARM64 lowering** (through flat IR `READ_FPR` / `WRITE_FPR` and existing `GUEST_LOAD` / `GUEST_STORE` SoftTLB paths) for bit-level FP data movement that never rounds or raises flags: `FLW`, `FLD`, `FSW`, `FSD`, `C.FLD`, `C.FSD`, `C.FLDSP`, `C.FSDSP`, `FMV.X.W`, `FMV.W.X`, `FMV.X.D`, `FMV.D.X`, `FSGNJ{,N,X}.S`, `FSGNJ{,N,X}.D`.
2. **Berkeley SoftFloat-3 (`ucb-bar/berkeley-softfloat-3`, compiled with `source/RISCV/specialize.h`)** invoked via the existing 4-argument C-ABI runtime helper mechanism for all rounding, comparison, classification, FMA, min/max, and conversion instructions.
3. **Unified `vcpkg` dependency management**: package `berkeley-softfloat-3` as a lightweight local `vcpkg` overlay port (`cmake/vcpkg-ports/berkeley-softfloat-riscv/`) declared in `vcpkg.json` and wired via `VCPKG_OVERLAY_PORTS` in `CMakePresets.json`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Complete `RV64F` (30 ops) + `RV64D` (32 ops) + `RV64C` FP (4 ops) = 66 instructions**: full decode, ISA gating (`F`, `D`, `C+D`), IR translation, reference `IrInterpreter` execution, and ARM64 JIT lowering.
- **Architectural FP CSRs & `mstatus.FS`/`SD` state machine**:
  - `fflags` (`0x001`), `frm` (`0x002`), `fcsr` (`0x003`) gated by `IsaExt::F` and `mstatus.FS != Off`.
  - Writable `mstatus.FS` / `sstatus.FS` (`bits [14:13]`: `0=Off, 1=Initial, 2=Clean, 3=Dirty`) when `IsaExt::F` is enabled; read-only `0` when `IsaExt::F` is disabled.
  - Derived read-only `mstatus.SD` / `sstatus.SD` (`bit 63 = (FS == Dirty)`).
  - Exact dirty-tracking transitions (`Initial`/`Clean` → `Dirty`) on FPR writes, FP CSR writes, and non-zero `fflags` updates, with zero per-instruction `FS` overhead in the `FS == Dirty` steady state.
- **Bit-exact IEEE 754 / RISC-V compliance via Berkeley SoftFloat-3 (`source/RISCV/`)**:
  - Canonical NaNs, `after-rounding` tininess, all 5 rounding modes (`RNE`, `RTZ`, `RDN`, `RUP`, `RMM`) + dynamic `DYN` (`frm`) + `IllegalInstruction` trapping on reserved `rm ∈ {5, 6}` or `rm == 7 && frm >= 5`.
  - Exact single-precision NaN-boxing on writes and NaN-box checking on `.S` reads (with spec-mandated raw pass-through on `FSW` and `FMV.X.W`, and spec-mandated NaN-box checking on `FSGNJ*.S` and `FCLASS.S`).
  - Exact RV64 sign-extension of 32-bit integer outputs (`FCVT.W.{S,D}`, `FCVT.WU.{S,D}`, `FMV.X.W`).
- **Default ISA upgrade**: change default `--isa` in `MachineConfig` and `src/main.cpp` to `rv64gc_zicntr_sstc`, while enforcing `D` requires `F` in `IsaConfig::Parse` and keeping `--isa rv64imac_zicsr_zifencei_zicntr_sstc` strictly trapping all FP instructions and FP CSRs as `IllegalInstruction`.
- **Verification exit criteria**:
  - Official `riscv-tests`: **100% pass** on `rv64uf-p-*`, `rv64uf-v-*`, `rv64ud-p-*`, `rv64ud-v-*` in BOTH `--exec=jit` and `--exec=ir-interp`, alongside all existing 335 tests.
  - Unit tests (`prism_unit_tests`) covering FP decode, `RvcDecoder` FP ops, `mstatus.FS`/`SD`, `fflags`/`frm`/`fcsr`, SoftFloat corner cases (NaN-boxing, sNaN/qNaN, `-0.0/+0.0`, `FMIN`/`FMAX`, `RMM`, saturation, `frm >= 5` trap), and IR optimizer FPR coalescing.
  - Differential tests (`prism_diff_tests`) asserting bit-identical `gpr[32]`, `fpr[32]`, `fcsr`, `mstatus`, `pc`, `instret`, traps, and DRAM between `IrInterpreter` and `Arm64Backend` across all RV64FD instruction categories.
  - Zero regressions on `xv6-riscv` `usertests`, zero compiler warnings (`-Wall -Wextra -Wpedantic`), zero C++ exceptions in `src/`, zero `std::vector<bool>` in new/modified code.

### Non-Goals (Deferred)
- Native ARM64 NEON/FP register allocation (`d0..d31` / dual-pool `RegAlloc`) or native ARM64 `fadd`/`fmul` fast-path lowering with `FPSR` flag shadowing (Approach 2; can be added cleanly later without changing `CpuState`, CSRs, or the decoder).
- `Zfh` (half-precision FP16), `Zfa`, `Zfinx`, `Q` (FP128), or `RVV` (`V`) vector FP.
- GDB Remote Stub (Phase 3B).

### Anti-Goals
- Never expose `softfloat.h` or SoftFloat global state in any public `prism-rv` header; isolate all SoftFloat calls inside `src/core/fp_helpers.cpp`.
- Never alter `Arm64Trampoline` ABI, `RegAlloc` single integer register pool, or the 4-argument `HelperFn` C-ABI signature.
- Never flush `SoftTlb` when only `mstatus.FS` or `fcsr.frm` changes (only flush `vaddr_slots_` + `JumpCache` + cross-page chains via `FlushVaddrJit()`).

---

## 3. Approaches Considered

1. **Approach 1 (Selected): Native Load/Store/FMV/FSGNJ + Berkeley SoftFloat-3 (`source/RISCV/`) Helpers via Local `vcpkg` Overlay Port**
   - *Design*: Extend `CpuState` with `fpr[32]` and `fcsr`; add `READ_FPR`/`WRITE_FPR` IR ops; lower FP loads/stores (`FLW`/`FLD`/`FSW`/`FSD` + RV64C FP), `FMV.*`, and `FSGNJ*` directly through flat IR and existing ARM64 integer/SoftTLB lowering; invoke Berkeley SoftFloat-3 (`source/RISCV/`) via 5 C-ABI helpers (`fp_arith`, `fp_fma`, `fp_cmp`, `fp_cvt`, `fp_mark_dirty`). Package SoftFloat-3 cleanly as a local `vcpkg` overlay port (`cmake/vcpkg-ports/berkeley-softfloat-riscv/`).
   - *Trade-offs*: Near-zero IEEE 754 bug surface (same reference library used by Spike), single-pool `RegAlloc` and `Arm64Trampoline` untouched, 100% shared semantics between `IrInterpreter` and `Arm64Backend`, fast FP memory/move operations, clean upgrade path to native ARM64 FP lowering later if compute-heavy FP benchmarks ever need it.

2. **Approach 2 (Deferred): Native ARM64 FP Register Pool + Inline `fadd`/`fmul`/`fmadd` with SoftFloat Fallback**
   - *Design*: Add a second FP register pool (`d0..d15`, `d8..d15` callee-saved in `Arm64Trampoline`), typed `IrTemp` classes, ARM64 `FPCR`/`FPSR` save/restore on TB boundaries, and per-op NaN-boxing/canonicalization/rounding guards.
   - *Trade-offs*: Higher peak FP compute MIPS, but 3–4× implementation and debugging complexity across `RegAlloc`, `Arm64Trampoline`, `Arm64Backend`, and `FPSR`/`FPCR` corner cases (ARM64 has no hardware `RMM` rounding mode, uses before-rounding tininess, propagates non-canonical NaN payloads, and saturates NaN→`0` instead of `INT_MAX`).

---

## 4. Detailed Design

### 4.1 Unified `vcpkg` Overlay Port for `berkeley-softfloat-3`

Because `microsoft/vcpkg` has no upstream SoftFloat port, we manage `ucb-bar/berkeley-softfloat-3` through `vcpkg` manifest mode via an in-repo overlay port so all third-party libraries remain unified under `vcpkg`:

- **Overlay port directory**: `cmake/vcpkg-ports/berkeley-softfloat-riscv/`
  - `vcpkg.json`: package name `berkeley-softfloat-riscv`, version `3e-riscv.1`, dependencies `vcpkg-cmake`, `vcpkg-cmake-config`.
  - `portfile.cmake`: downloads `ucb-bar/berkeley-softfloat-3` pinned to commit `b64af41c3276f97f0e181920400ee056b9c88037` (Release 3e + Apple Clang `commonNaN` fix; exact `SHA512` verified during implementation), copies our port-bundled `CMakeLists.txt` and `berkeley-softfloat-riscv-config.cmake.in` into the source tree, builds a static C library `softfloat`, and installs headers (`include/berkeley-softfloat-riscv/{softfloat.h,softfloat_types.h}`) + CMake config exporting `berkeley-softfloat-riscv::softfloat` + `LICENSE.txt`.
  - `CMakeLists.txt` (inside the overlay port):
    - Compiles **only** the C sources required for RV64F + RV64D (primitives, `source/RISCV/s_propagateNaNF{32,64}UI.c`, `s_commonNaNToF{32,64}UI.c`, `s_f{32,64}UIToCommonNaN.c`, `softfloat_raiseFlags.c`, `softfloat_state.c`, `s_*` core routines, and all `f32_*`, `f64_*`, `i32_to_f*`, `ui32_to_f*`, `i64_to_f*`, `ui64_to_f*` routines; omits unused `f16`/`extF80`/`f128` sources for fast builds).
    - Include paths: `source/RISCV`, `source/include`, `build/Linux-x86_64-GCC` (or a minimal port-supplied `platform.h` tailored for 64-bit little-endian Clang/GCC with `LITTLEENDIAN`, `INLINE static inline`, `SOFTFLOAT_FAST_INT64`, `SOFTFLOAT_ROUND_ODD`, and `THREAD_LOCAL _Thread_local`).
    - **Critical compile definitions** (matching RISC-V Spike):
      - `-DLITTLEENDIAN`
      - `-DSOFTFLOAT_FAST_INT64`
      - `-DTHREAD_LOCAL=_Thread_local` (makes `softfloat_roundingMode`, `softfloat_detectTininess`, `softfloat_exceptionFlags` thread-local for future multi-hart safety)
      - `-DINLINE="static inline"`
      - `-DSOFTFLOAT_FAST_DIV64TO32` (optional, standard on 64-bit targets)
    - Compiles SoftFloat without `-Wpedantic`/`-Werror` on third-party C99 code while keeping `prism_warnings` strict on all first-party `src/` targets.
- **Root project wiring**:
  - `vcpkg.json`: add `"berkeley-softfloat-riscv"` to `"dependencies"`.
  - `CMakePresets.json`: add `"VCPKG_OVERLAY_PORTS": "${sourceDir}/cmake/vcpkg-ports"` to the `default` preset (`debug` inherits it).
  - `CMakeLists.txt`:
    - `find_package(berkeley-softfloat-riscv CONFIG REQUIRED)` and verify `berkeley-softfloat-riscv::softfloat` in the dependency target check loop.
    - Link `berkeley-softfloat-riscv::softfloat` **`PRIVATE`** to `prism_runtime` ONLY (add `src/core/fp_helpers.cpp` to `prism_runtime`).
    - Enable `LANGUAGES C CXX` only if needed by the top-level project (not needed since the overlay port builds inside `vcpkg`, keeping root `project(prism-rv ... LANGUAGES CXX)` clean).

---

### 4.2 Architectural State (`CpuState`, `IsaConfig`, `CsrBank`)

#### 1. `src/core/types.hpp` & `src/core/cpu_state.hpp`
- Add `inline constexpr std::size_t kNumFprs = 32;` in `src/core/types.hpp`.
- Append two fields at the **end** of `CpuState` (preserving `offsetof(CpuState, gpr) == 0` and `offsetof(CpuState, pc) == 256` asserted by `test_core.cpp`):
  ```cpp
  uint64_t fpr[kNumFprs]{};  // RISC-V FP registers f0..f31 (F values NaN-boxed in [63:32])
  uint32_t fcsr = 0;         // Floating-point control/status: frm[7:5] | fflags[4:0]
  ```
- Add `static_assert`s verifying `offsetof(CpuState, fpr) % 8 == 0`, `offsetof(CpuState, fcsr) % 4 == 0`, and `sizeof(CpuState) <= 4096` (total size is ~664 bytes, well within ARM64's 12-bit scaled `[x19, #off]` offset range).

#### 2. `src/core/isa_config.cpp`
- Enforce the RISC-V Unprivileged Spec §12.1 dependency in `IsaConfig::Parse`: if `cfg.Has(IsaExt::D) && !cfg.Has(IsaExt::F)`, return `Status::Errorf(ErrorCode::INVALID_ARGUMENT, ...)`.
- `G` already expands to `IMAFD + Zicsr + Zifencei` and `MisaValue()` already emits bits `'F'` (5) and `'D'` (3).
- Update default `MachineConfig::isa_str` (`src/core/machine.hpp`) and CLI `--isa` default (`src/main.cpp`) to `"rv64gc_zicntr_sstc"`.

#### 3. `src/core/csr.hpp` & `src/core/csr.cpp`
- Add CSR addresses and bitmasks in `namespace prism::csr`:
  - `kFflags = 0x001`, `kFrm = 0x002`, `kFcsr = 0x003`
  - `kFflagsMask = 0x1FULL`, `kFrmShift = 5`, `kFrmMask = 0x7ULL`, `kFcsrMask = 0xFFULL`
  - `kMstatusFsShift = 13`, `kMstatusFsMask = uint64_t{3} << 13`
  - `kMstatusFsOff = 0`, `kMstatusFsInitial = 1 << 13`, `kMstatusFsClean = 2 << 13`, `kMstatusFsDirty = 3 << 13`
  - `kMstatusSd = uint64_t{1} << 63`
  - `kSstatusFsMask = kMstatusFsMask`, `kSstatusSd = kMstatusSd`
- **`mstatus` / `sstatus` `FS` and `SD` semantics**:
  - Helper `ComputeMstatusSd(uint64_t mstatus, const IsaConfig& isa)`: returns `csr::kMstatusSd` iff `isa.Has(IsaExt::F)` and `(mstatus & csr::kMstatusFsMask) == csr::kMstatusFsDirty`; otherwise `0`.
  - Keep `mstatus_` bit 63 synchronized on every write to `mstatus`, `sstatus`, and `MarkFsDirty()` so `Mstatus()` and `Sstatus()` are O(1) and always agree on `SD`.
  - In `WriteMstatusValue`: include `csr::kMstatusFsMask` in `writable_mask` **iff** `isa.Has(IsaExt::F)`. Recompute `SD` bit 63 (never directly writable).
  - In `sstatus` read/write:
    - `SstatusReadMask`: `kSstatusBaseReadMask | (isa_.Has(IsaExt::F) ? (csr::kSstatusFsMask | csr::kSstatusSd) : 0ULL)`.
    - `SstatusWriteMask`: `kSstatusBaseWriteMask | (isa_.Has(IsaExt::F) ? csr::kSstatusFsMask : 0ULL)`.
    - After writing `sstatus`, recompute `mstatus_` bit 63 (`SD`).
  - Reset value of `mstatus.FS` is `0 (Off)` (spec-compliant; `riscv-tests` explicitly enables `mstatus.FS` and verifies `FS == Off` traps).
  - Add `CsrBank::MarkFsDirty() noexcept`: if `isa_.Has(IsaExt::F)` and `(mstatus_ & csr::kMstatusFsMask) != csr::kMstatusFsDirty`, sets `mstatus_ = (mstatus_ & ~csr::kMstatusFsMask) | csr::kMstatusFsDirty | csr::kMstatusSd` and returns `true` (meaning `FS` transitioned to `Dirty`); otherwise returns `false`.
  - Add `CsrBank::FsState() const noexcept`: returns `0` (`Off`), `1` (`Initial` or `Clean`), or `2` (`Dirty`).
- **FP CSR registration (`RegisterUnprivilegedCsrs`)**:
  - Register `kFflags` (`0x001`), `kFrm` (`0x002`), `kFcsr` (`0x003`) with `min_priv = PrivMode::USER`, `read_only = false`, `required_ext = IsaExt::F`.
  - In `CsrBank::IsDynamicAccessAllowed`: for `kFflags`, `kFrm`, `kFcsr`, return `(mstatus_ & csr::kMstatusFsMask) != 0ULL` (enforces `IllegalInstruction` on BOTH reads and writes when `FS == Off`!).
  - Callbacks operate directly on `cpu.fcsr`:
    - `fflags`: read `cpu.fcsr & 0x1FU`; write `cpu.fcsr = (cpu.fcsr & ~0x1FU) | static_cast<uint32_t>(val & 0x1FU); bank.MarkFsDirty();`
    - `frm`: read `(cpu.fcsr >> 5) & 0x7U`; write `cpu.fcsr = (cpu.fcsr & ~0xE0U) | static_cast<uint32_t>((val & 0x7U) << 5); bank.MarkFsDirty();`
    - `fcsr`: read `cpu.fcsr & 0xFFU`; write `cpu.fcsr = static_cast<uint32_t>(val & 0xFFU); bank.MarkFsDirty();`
  - Notice that pure reads (`CSRRS`/`CSRRC` with `rs1 == 0`) only invoke `Read()`, so they do **NOT** call `MarkFsDirty()`; any actual write (`should_write == true`) invokes `Write()` and marks `FS = Dirty` per spec.
- **`HelperCsr` cache coherence (`src/core/runtime_helpers.cpp`)**:
  - Before `csrs->Write(...)`, record `old_mstatus = csrs->Mstatus()` and `old_frm_invalid = (((cpu->fcsr >> 5) & 7U) >= 5U)`.
  - On `mstatus`/`sstatus` write:
    - If `(changed_bits & csr::kMstatusTranslationMask) != 0`: `FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/true)` (existing behavior).
    - Else if `(changed_bits & csr::kMstatusFsMask) != 0`: `FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/false)` (flushes `vaddr_slots_` + `JumpCache` + cross-page chains, **never** `SoftTlb`!).
  - On `fflags`/`frm`/`fcsr` write:
    - If `((old_mstatus ^ env->csrs->Mstatus()) & csr::kMstatusFsMask) != 0` or `old_frm_invalid != (((cpu->fcsr >> 5) & 7U) >= 5U)`: call `FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/false)`.
    - Note: `TranslateZicsr` already terminates the TB with `EmitSerializedExit` on every CSR write.

---

### 4.3 `TbKey::flags` & Zero-Overhead `FS` / `frm` Specialization

Extend `BuildTbFlags(const CsrBank& csrs, const CpuState& cpu, Addr pc)` in `src/core/machine.cpp`:
- Bit `0`: `satp_active` (`(satp >> 60) != 0`)
- Bit `1`: `straddle` (`(pc & 0xFFF) == 0xFFE`)
- Bits `[3:2]`: `fs_state` (`0 = Off`, `1 = Initial/Clean`, `2 = Dirty`)
- Bit `4`: `frm_invalid` (`(((cpu.fcsr >> 5) & 7U) >= 5U) ? 1U : 0U`)

Pass `uint8_t fs_state` and `bool frm_invalid` into `TransContext` (computed fresh inside `Translator::TranslateBlock(cpu, csrs, mmu, start_pc)` from `csrs.FsState()` and `cpu.fcsr`, so both `Machine` JIT/IR-interp and direct `Translator` unit tests behave identically!).

**Invariant & lifecycle**:
1. **`fs_state == 0 (Off)`**: Every RV64F/RV64D instruction emits `EmitTrapExit(ILLEGAL_INSTRUCTION, inst.raw)` directly at translate time.
2. **`fs_state == 2 (Dirty)`** *(steady state — 99.99% of FP code)*:
   - Native FP loads/stores/FMV/FSGNJ emit **zero** `FS`-checking or `FS`-dirtying instructions.
   - SoftFloat helpers do **not** touch `mstatus` or flush caches.
3. **`fs_state == 1 (Initial or Clean)`** *(first FP state mutation after context switch / reset)*:
   - Read-only FP ops (`FSW`, `FSD`, `C.FSD`, `C.FSDSP`, `FMV.X.W`, `FMV.X.D`, `FCLASS.S`, `FCLASS.D`): emit normally, do **not** dirty `FS`.
   - Native FPR-writing ops (`FLW`, `FLD`, `C.FLD`, `C.FLDSP`, `FMV.W.X`, `FMV.D.X`, `FSGNJ*`): emit the load/op + `WRITE_FPR`, then emit `CALL_HELPER(helpers.fp_mark_dirty)` + `EmitSerializedExit(ctx, inst.len)`. Placing `fp_mark_dirty` **after** `GUEST_LOAD` guarantees a faulting `FLW`/`FLD` never dirties `mstatus.FS`!
   - SoftFloat FPR-writing ops (`FADD`..`FMAX`, FMAs, `FCVT.{S,D}.*`): the helper calls `MarkFsDirty()` + `FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/false)` when `FS != Dirty`, and the translator emits `EmitSerializedExit(ctx, inst.len)` when `ctx.fs_state == 1`.
   - SoftFloat GPR-writing flag-producing ops (`FEQ`, `FLT`, `FLE`, `FCVT.{W,WU,L,LU}.{S,D}`): the helper accumulates `fflags`, and **iff** `raised_flags != 0` calls `MarkFsDirty()` + `FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/false)` (zeroing `cpu->exec_budget`, so even if the current TB continues or chains, any chained TB's entry budget gate `cmp x20, #0; b.le` immediately returns to the dispatcher, which re-resolves under `fs_state == 2`).
4. **Rounding mode validation (`rm` / `frm_invalid`)**:
   - Static `inst.rm == 5` or `inst.rm == 6`: immediately emits `EmitTrapExit(ILLEGAL_INSTRUCTION, inst.raw)` at translate time.
   - Dynamic `inst.rm == 7 (DYN)` when `ctx.frm_invalid == true`: immediately emits `EmitTrapExit(ILLEGAL_INSTRUCTION, inst.raw)` at translate time.
   - Dynamic `inst.rm == 7 (DYN)` when `ctx.frm_invalid == false`: `fcsr.frm` is guaranteed in `0..4` for the entire TB (since any CSR write to `frm`/`fcsr` exits the TB and flushes `vaddr_cache` if `frm_invalid` flips). Therefore, **no SoftFloat helper can ever trap at runtime**, and `HelperFpFma` fits all 3 operands + packed metadata cleanly inside the existing 4-arg helper signature!

---

### 4.4 Frontend Decoder (`DecodedInst`, `DecodeTable`, `RvcDecoder`)

#### 1. `src/frontend/decoded_inst.hpp`
- Add `InstGroup::RVF` and `InstGroup::RVD` (update `InstGroupName`).
- Add all 62 canonical 32-bit FP opcodes to `RvOpcode` (and `RvOpcodeName`):
  - **RV64F (30)**:
    - `FLW`, `FSW`
    - `FMADD_S`, `FMSUB_S`, `FNMSUB_S`, `FNMADD_S`
    - `FADD_S`, `FSUB_S`, `FMUL_S`, `FDIV_S`, `FSQRT_S`
    - `FSGNJ_S`, `FSGNJN_S`, `FSGNJX_S`
    - `FMIN_S`, `FMAX_S`
    - `FCVT_W_S`, `FCVT_WU_S`, `FCVT_L_S`, `FCVT_LU_S`
    - `FMV_X_W`, `FCLASS_S`, `FEQ_S`, `FLT_S`, `FLE_S`
    - `FCVT_S_W`, `FCVT_S_WU`, `FCVT_S_L`, `FCVT_S_LU`, `FMV_W_X`
  - **RV64D (32)**:
    - `FLD`, `FSD`
    - `FMADD_D`, `FMSUB_D`, `FNMSUB_D`, `FNMADD_D`
    - `FADD_D`, `FSUB_D`, `FMUL_D`, `FDIV_D`, `FSQRT_D`
    - `FSGNJ_D`, `FSGNJN_D`, `FSGNJX_D`
    - `FMIN_D`, `FMAX_D`
    - `FCVT_S_D`, `FCVT_D_S`
    - `FCVT_W_D`, `FCVT_WU_D`, `FCVT_L_D`, `FCVT_LU_D`
    - `FMV_X_D`, `FCLASS_D`, `FEQ_D`, `FLT_D`, `FLE_D`
    - `FCVT_D_W`, `FCVT_D_WU`, `FCVT_D_L`, `FCVT_D_LU`, `FMV_D_X`
- Extend `DecodedInst` with:
  ```cpp
  RegIdx rs3 = 0;  // Third FP source register for R4-type FMA (`word[31:27]`)
  uint8_t rm = 0;  // 3-bit rounding mode (`word[14:12]`) for FP ops
  ```

#### 2. `src/frontend/decode_table.{hpp,cpp}`
- Add `InstFormat::R_RM` (`rd`, `rs1`, `rs2`, `rm = word[14:12]`) and `InstFormat::R4` (`rd`, `rs1`, `rs2`, `rs3 = word[31:27]`, `rm = word[14:12]`).
- Add declarative tables `kRvfTable` (30 entries, `IsaExt::F`, `InstGroup::RVF`) and `kRvdTable` (32 entries, `IsaExt::D`, `InstGroup::RVD`) and register them in `kExtensionTables`.
- Encoding precision checks in `kRvfTable`/`kRvdTable`:
  - `OP-FP` (`0x53`): fixed `rs2` fields (`FSQRT` `rs2=0`, `FMV.X.*`/`FCLASS`/`FMV.*.X` `rs2=0`, `FCVT.{W,WU,L,LU}.*` / `FCVT.*.{W,WU,L,LU}` `rs2 ∈ {0,1,2,3}`, `FCVT.S.D` `rs2=1`, `FCVT.D.S` `rs2=0`) MUST be included in `DecodeEntry::mask` / `match` so reserved encodings cleanly decode as `RvOpcode::ILLEGAL`!
  - `FMIN`/`FMAX` (`funct3 = 0/1`), `FSGNJ`/`FSGNJN`/`FSGNJX` (`funct3 = 0/1/2`), `FEQ`/`FLT`/`FLE` (`funct3 = 2/1/0`), `FMV.X.*` (`funct3 = 0`), `FCLASS.*` (`funct3 = 1`), `FMV.*.X` (`funct3 = 0`) include `funct3` in `mask`/`match` so reserved `funct3` values decode as `ILLEGAL`.
  - Rounding-mode instructions (`FADD`, `FSUB`, `FMUL`, `FDIV`, `FSQRT`, `FCVT.*`, `FMADD`..`FNMADD`) leave `funct3` unmasked (`rm` extracted into `inst.rm`) and validate `rm` in the translator (after/alongside `mstatus.FS` check).
  - Verify `kRvfTable` and `kRvdTable` have zero overlapping `(mask, match)` entries (unit-tested alongside existing decode tables).

#### 3. `src/frontend/rvc_decoder.cpp`
- Add the 4 RV64C double-precision load/store instructions, each strictly requiring `isa.Has(IsaExt::C) && isa.Has(IsaExt::D)` (returning `ILLEGAL` if `D` is disabled):
  - **Q0 `funct3 = 001` (`C.FLD`)**: `RvOpcode::FLD`, `InstGroup::RVD`, `IsaExt::D`, `rd = rd' + 8`, `rs1 = rs1' + 8`, `imm = (BitSlice(hw, 10, 3) << 3) | (BitSlice(hw, 5, 2) << 6)`.
  - **Q0 `funct3 = 101` (`C.FSD`)**: `RvOpcode::FSD`, `InstGroup::RVD`, `IsaExt::D`, `rs1 = rs1' + 8`, `rs2 = rs2' + 8`, `imm = (BitSlice(hw, 10, 3) << 3) | (BitSlice(hw, 5, 2) << 6)`.
  - **Q2 `funct3 = 001` (`C.FLDSP`)**: `RvOpcode::FLD`, `InstGroup::RVD`, `IsaExt::D`, `rd = BitSlice(hw, 7, 5)` (**`rd == 0` (`f0`) is LEGAL!**), `rs1 = 2 (sp)`, `imm = (BitSlice(hw, 5, 2) << 3) | (BitSlice(hw, 12, 1) << 5) | (BitSlice(hw, 2, 3) << 6)`.
  - **Q2 `funct3 = 101` (`C.FSDSP`)**: `RvOpcode::FSD`, `InstGroup::RVD`, `IsaExt::D`, `rs1 = 2 (sp)`, `rs2 = BitSlice(hw, 2, 5)`, `imm = (BitSlice(hw, 10, 3) << 3) | (BitSlice(hw, 7, 3) << 6)`.
- Note: `C.FLW` / `C.FSW` / `C.FLWSP` / `C.FSWSP` do not exist in RV64C (their encodings are `C.LD` / `C.SD` / `C.LDSP` / `C.SDSP`, already implemented).

---

### 4.5 Flat IR Extensions (`READ_FPR` / `WRITE_FPR`) & Optimizer

#### 1. `src/ir/ir_op.hpp` & `src/ir/ir_builder.{hpp,cpp}`
- Add two opcodes to `IrOp` immediately after `WRITE_GPR` (keeping `CALL_HELPER` as the final enumerator for `IsValidIrOp`):
  - `READ_FPR`: `dst = cpu.fpr[subop]` (`subop ∈ 0..31`; **`f0` is a normal read-write register, NEVER hardwired 0!**)
  - `WRITE_FPR`: `cpu.fpr[subop] = src1` (`subop ∈ 0..31`; **`f0` writes are NEVER dropped!**)
- Update `IrOpName` (`"read_fpr"`, `"write_fpr"`), `IrOpRequiresDst` (add `READ_FPR`), `IrOpHasSideEffects` (add `WRITE_FPR`).
- Add `IrBuilder::EmitReadFpr(RegIdx reg)` and `IrBuilder::EmitWriteFpr(RegIdx reg, IrTemp val)`.

#### 2. `IrVerifier`, `IrPrinter`, `IrInterpreter`, `IrOptimizer`
- **`IrVerifier`** (`src/ir/ir_verifier.cpp`): validate `READ_FPR` (`subop < kNumFprs`) and `WRITE_FPR` (`subop < kNumFprs` + `src1` defined).
- **`IrPrinter`** (`src/ir/ir_printer.cpp`): print `t0 = read_fpr f3` and `write_fpr f3, t0`.
- **`IrInterpreter`** (`src/ir/ir_interpreter.cpp`):
  - `READ_FPR`: `temps[inst.dst] = cpu.fpr[inst.subop];`
  - `WRITE_FPR`: `cpu.fpr[inst.subop] = temps[inst.src1];`
- **`IrOptimizer`** (`src/ir/ir_optimizer.cpp`):
  - Extend `CoalesceGprsAndInsertBarriers` to cache `fpr[0..31]` symmetrically alongside `gpr[1..31]`, with **one critical difference**: FPR caching covers **all 32 indices `0..31`** (including `f0`!).
  - Flush dirty FPRs before every `GUEST_LOAD`, `GUEST_STORE`, `CALL_HELPER`, `BRANCH_COND`, `EXIT_DIRECT`, `EXIT_INDIRECT`, and branch-target join point, and invalidate the FPR cache after `CALL_HELPER` and control-flow barriers.
  - Note: in any code we touch in `ir_optimizer.cpp`, prefer `std::vector<uint8_t>` over `std::vector<bool>`.

#### 3. `RegAlloc` & `Arm64Backend`
- **`RegAlloc`** (`src/jit/reg_alloc.cpp`): add `READ_FPR` to no-use ops (next to `READ_GPR`) and `WRITE_FPR` to 1-use (`src1`) ops (next to `WRITE_GPR`). No register pool changes needed — FP bit patterns live in regular 64-bit integer temporaries!
- **`Arm64Backend`** (`src/jit/arm64/arm64_backend.cpp`):
  - Add `constexpr int32_t kFprOffset = static_cast<int32_t>(offsetof(CpuState, fpr));` with `static_assert(kFprOffset % 8 == 0 && kFprOffset + 32 * 8 <= 4096)`.
  - Add `READ_FPR` / `WRITE_FPR` to `AnalyzeArm64Folding` (`READ_FPR` no uses; `WRITE_FPR` uses `src1`, and never clobbers NZCV flags!).
  - Lowering:
    - `READ_FPR`: `a.ldr(dst_reg, ptr(x19, kFprOffset + reg * 8))` (single ARM64 instruction!).
    - `WRITE_FPR`: `a.str(src_reg, ptr(x19, kFprOffset + reg * 8))` (single ARM64 instruction, preserves live NZCV just like `WRITE_GPR`!).

---

### 4.6 Per-Extension Translators (`trans_rvf.cpp`, `trans_rvd.cpp`)

Register `TranslateRvf` and `TranslateRvd` in `src/frontend/trans_context.hpp` (with `ctx.fs_state` and `ctx.frm_invalid` populated by `Translator::TranslateBlock`) and add both files to `prism_frontend` in `CMakeLists.txt`.

#### 1. Common Prologue in `TranslateRvf` / `TranslateRvd`
1. If `ctx.fs_state == 0` (`mstatus.FS == Off`): return `EmitTrapExit(ctx, ILLEGAL_INSTRUCTION, inst.raw)`.
2. For instructions carrying a rounding mode (`rm`):
   - If `inst.rm == 5 || inst.rm == 6 || (inst.rm == 7 && ctx.frm_invalid)`: return `EmitTrapExit(ctx, ILLEGAL_INSTRUCTION, inst.raw)`.

#### 2. Native IR Lowering (Zero Helper Calls in `FS == Dirty` Steady State)
- **`FLW rd, imm(rs1)`**:
  - `addr = ADD(READ_GPR(rs1), CONST(imm))`
  - `raw32 = GUEST_LOAD(MemWidth::U32, addr)`
  - `boxed = OR(raw32, CONST(0xFFFF'FFFF'0000'0000ULL))`
  - `WRITE_FPR(rd, boxed)`
  - If `ctx.fs_state == 1`: emit `CALL_HELPER(helpers.fp_mark_dirty)` + `EmitSerializedExit(ctx, inst.len)`.
- **`FLD rd, imm(rs1)`** *(including `C.FLD` and `C.FLDSP`)*:
  - `addr = ADD(READ_GPR(rs1), CONST(imm))`
  - `raw64 = GUEST_LOAD(MemWidth::U64, addr)`
  - `WRITE_FPR(rd, raw64)`
  - If `ctx.fs_state == 1`: emit `CALL_HELPER(helpers.fp_mark_dirty)` + `EmitSerializedExit(ctx, inst.len)`.
- **`FSW rs2, imm(rs1)`** / **`FSD rs2, imm(rs1)`** *(including `C.FSD` and `C.FSDSP`)*:
  - `addr = ADD(READ_GPR(rs1), CONST(imm))`
  - `val = READ_FPR(rs2)` (raw low 32 bits for `FSW` without NaN-box check; full 64 bits for `FSD`)
  - `GUEST_STORE(MemWidth::U32 or U64, addr, val)`
  - Does **not** dirty `mstatus.FS`.
- **`FMV.X.W rd, rs1`**: `WRITE_GPR(rd, SEXT32(READ_FPR(rs1)))` (raw low 32 bits sign-extended to 64 bits, no NaN-box check, does not dirty `FS`).
- **`FMV.W.X rd, rs1`**: `WRITE_FPR(rd, OR(ZEXT32(READ_GPR(rs1)), CONST(0xFFFF'FFFF'0000'0000ULL)))` (+ `fp_mark_dirty` & serialized exit if `fs_state == 1`).
- **`FMV.X.D rd, rs1`**: `WRITE_GPR(rd, READ_FPR(rs1))` (does not dirty `FS`).
- **`FMV.D.X rd, rs1`**: `WRITE_FPR(rd, READ_GPR(rs1))` (+ `fp_mark_dirty` & serialized exit if `fs_state == 1`).
- **`FSGNJ.D` / `FSGNJN.D` / `FSGNJX.D`**:
  - `a = READ_FPR(rs1)`, `b = (rs2 == rs1) ? a : READ_FPR(rs2)`
  - `mag = AND(a, CONST(0x7FFF'FFFF'FFFF'FFFFULL))`
  - `sgn_b = AND(b, CONST(0x8000'0000'0000'0000ULL))`
  - `FSGNJ.D`: `res = OR(mag, sgn_b)`
  - `FSGNJN.D`: `res = OR(mag, XOR(sgn_b, CONST(0x8000'0000'0000'0000ULL)))`
  - `FSGNJX.D`: `res = XOR(a, sgn_b)`
  - `WRITE_FPR(rd, res)` (+ `fp_mark_dirty` & serialized exit if `fs_state == 1`).
- **`FSGNJ.S` / `FSGNJN.S` / `FSGNJX.S`** *(branchless spec-exact NaN-unboxing + NaN-boxing)*:
  - Helper `EmitUnboxF32(ir, v)`:
    - `hi = SHR_U(v, CONST(32))`
    - `is_boxed = SET_COND(EQ, hi, CONST(0xFFFF'FFFFULL))`
    - `mask = SUB(CONST(0), is_boxed)` (`~0ULL` if boxed, `0` otherwise)
    - `qnan = CONST(0x7FC0'0000ULL)`
    - `unboxed = XOR(qnan, AND(XOR(v, qnan), mask))` (low 32 bits exact; upper 32 bits zero or ignored via final mask)
  - If `rs1 == rs2` (the `FMV.S`/`FABS.S`/`FNEG.S` common case), call `EmitUnboxF32` once; otherwise unbox both `a` and `b`.
  - Compute 32-bit sign-injected result (`mag = AND(a, 0x7FFF'FFFFULL)`, `sgn_b = AND(b, 0x8000'0000ULL)`, etc.), then NaN-box: `OR(res32, CONST(0xFFFF'FFFF'0000'0000ULL))`.
  - `WRITE_FPR(rd, boxed)` (+ `fp_mark_dirty` & serialized exit if `fs_state == 1`).

#### 3. SoftFloat-3 Helper Calls (`CALL_HELPER`)
All remaining 48 instructions dispatch through 4 unified SoftFloat C-ABI helpers in `RuntimeHelperTable` (plus `fp_mark_dirty`):
- `fp_arith`: `FADD`, `FSUB`, `FMUL`, `FDIV`, `FSQRT`, `FMIN`, `FMAX` (`.S` & `.D`) -> `WRITE_FPR(rd, res)` (+ serialized exit if `ctx.fs_state == 1`).
- `fp_fma`: `FMADD`, `FMSUB`, `FNMSUB`, `FNMADD` (`.S` & `.D`) -> `WRITE_FPR(rd, res)` (+ serialized exit if `ctx.fs_state == 1`).
- `fp_cmp`: `FEQ`, `FLT`, `FLE`, `FCLASS` (`.S` & `.D`) -> `WRITE_GPR(rd, res)`.
- `fp_cvt`: all 18 `FCVT.*` ops -> `WRITE_FPR(rd, res)` (+ serialized exit if `ctx.fs_state == 1`) for FP destinations, or `WRITE_GPR(rd, res)` for integer destinations.

---

### 4.7 SoftFloat-3 C-ABI Runtime Helpers (`src/core/runtime_helpers.hpp`, `src/core/fp_helpers.cpp`)

#### 1. Packed Argument Codecs in `src/core/runtime_helpers.hpp`
Add 5 `HelperFn` slots to `RuntimeHelperTable` (`fp_arith`, `fp_fma`, `fp_cmp`, `fp_cvt`, `fp_mark_dirty`) and 4 compact `constexpr` enum/pack helpers:
- `FpArithOp` (`ADD`, `SUB`, `MUL`, `DIV`, `SQRT`, `MIN`, `MAX`), `FpFmaOp` (`MADD`, `MSUB`, `NMSUB`, `NMADD`), `FpCmpOp` (`EQ`, `LT`, `LE`, `CLASS`), `FpCvtOp` (`W_S`, `WU_S`, `L_S`, `LU_S`, `S_W`, `S_WU`, `S_L`, `S_LU`, `W_D`, `WU_D`, `L_D`, `LU_D`, `D_W`, `D_WU`, `D_L`, `D_LU`, `S_D`, `D_S`).
- `PackFpArg(uint8_t op, bool is_double, uint8_t rm)`:
  - `[7:0]` = `op`, `[8]` = `is_double`, `[11:9]` = `rm`.
- Signatures (strictly preserving `HelperFn` 4-arg C-ABI):
  - `HelperFpArith(cpu, packed, rs1, rs2, 0) -> fp_bits`
  - `HelperFpFma(cpu, packed, rs1, rs2, rs3) -> fp_bits`
  - `HelperFpCmp(cpu, packed, rs1, rs2, 0) -> gpr_val`
  - `HelperFpCvt(cpu, packed, src, 0, 0) -> fp_or_gpr_val`
  - `HelperFpMarkDirty(cpu, 0, 0, 0, 0) -> 0`

#### 2. Exact IEEE 754 / RISC-V Rules in `src/core/fp_helpers.cpp`
- **SoftFloat setup per call**:
  - `softfloat_detectTininess = softfloat_tininess_afterRounding;`
  - `softfloat_exceptionFlags = 0;`
  - `softfloat_roundingMode = MapRoundingMode(rm, cpu->fcsr);` (mapping `0→near_even`, `1→minMag`, `2→min`, `3→max`, `4→near_maxMag`, `7→(cpu->fcsr >> 5) & 7`).
- **NaN-boxing helpers**:
  - `BoxF32(uint32_t v) = 0xFFFF'FFFF'0000'0000ULL | v`
  - `UnboxF32(uint64_t raw) = ((raw >> 32) == 0xFFFF'FFFFULL) ? static_cast<uint32_t>(raw) : 0x7FC0'0000U`
- **Flag & `FS` commit helper (`CommitFpEffects(cpu, writes_fpr)`)**:
  - Extract `raised` from `softfloat_exceptionFlags` (with `static_assert`s verifying `softfloat_flag_{inexact,underflow,overflow,infinite,invalid}` equal `0x01, 0x02, 0x04, 0x08, 0x10`).
  - If `raised != 0`: `cpu->fcsr |= raised;`.
  - If `writes_fpr || raised != 0`: if `env && env->csrs && env->csrs->MarkFsDirty()`, call `env->on_flush_vaddr_cache()` (if set) and set `cpu->exec_budget = 0`.
- **FMA sign-flip mapping**:
  - `MADD`: `mulAdd(a, b, c)`
  - `MSUB`: `mulAdd(a, b, c ^ sign_bit)`
  - `NMSUB`: `mulAdd(a ^ sign_bit, b, c)`
  - `NMADD`: `mulAdd(a ^ sign_bit, b, c ^ sign_bit)`
- **`FMIN` / `FMAX` exact rules**:
  - Check `IsSNaN(a) || IsSNaN(b)` → set `softfloat_flag_invalid`.
  - Both NaN → return canonical qNaN (`0x7FC00000` / `0x7FF8000000000000`).
  - One NaN → return the other (non-NaN) operand unchanged.
  - Otherwise compare using `f{32,64}_lt_quiet`: for `FMIN`, choose `a` if `lt_quiet(a, b) || (a_is_neg_zero && b_is_pos_zero)` (equivalently `(a == b) ? (is_neg(a) ? a : b) : (lt_quiet(a, b) ? a : b)`); symmetrically for `FMAX` (`(a == b) ? (is_neg(a) ? b : a) : (lt_quiet(b, a) ? a : b)`).
- **`FCLASS.S` / `FCLASS.D`**:
  - Unbox `.S` via `UnboxF32`. Compute the 10-bit one-hot mask from sign, biased exponent, and significand (distinguishing `sNaN` bit `8` vs `qNaN` bit `9` via quiet bit `0x00400000U` / `0x0008000000000000ULL`). Never calls `CommitFpEffects`.
- **`FCVT` RV64 sign-extension & `exact = true`**:
  - Always pass `exact = true` to `f{32,64}_to_{i,ui}{32,64}`.
  - Wrap `f{32,64}_to_i32` AND `f{32,64}_to_ui32` results with `Sext32(...)` per RISC-V Unprivileged Spec §11.7.
  - Pass `static_cast<int32_t>(src)` / `static_cast<uint32_t>(src)` to `{i,ui}32_to_f{32,64}`.

---

## 5. Verification Plan

1. **Unit tests (`prism_unit_tests`)**:
   - `test_core.cpp`: verify `IsaConfig::Parse` rejects `rv64id` (D without F) and accepts `rv64gc_zicntr_sstc`; verify `CpuState::fpr`/`fcsr` offsets and standard-layout/trivially-copyable invariants.
   - `test_csr_trap.cpp`: test `mstatus.FS`/`SD` & `sstatus.FS`/`SD` (both F-enabled and F-disabled), `fflags`/`frm`/`fcsr` trapping when `FS == Off`, pure reads not dirtying `FS`, writes dirtying `FS` and setting `SD = 1`.
   - `test_decoder.cpp`: test every RV64F (30) + RV64D (32) + RV64C FP (4) encoding, zero mask/match ambiguity, reserved `rs2`/`funct3` rejection, and `IsaExt::F`/`D` gating (including `C.FLD`/`C.FSD`/`C.FLDSP`/`C.FSDSP` returning `ILLEGAL` when `C+F` without `D`, and `C.FLDSP f0` accepted).
   - `test_ir.cpp`: test `READ_FPR`/`WRITE_FPR` verifier, printer, interpreter, and optimizer coalescing (specifically verifying `f0` is NOT treated as hardwired zero and dirty FPRs flush before `GUEST_LOAD`/`GUEST_STORE`/`CALL_HELPER`).
   - `test_translators.cpp` & new FP helper tests: test NaN-boxing/unboxing (`FLW`, `FSW`, `FMV.X.W`, `FMV.W.X`, `FSGNJ*.S`, `FCLASS.S`), `FMIN`/`FMAX` signed zeros & NaNs, all 4 FMAs, all 5 rounding modes including `RMM`, `FCVT.WU.{S,D}` sign-extension and NaN/overflow saturation, `rm ∈ {5,6}` and `rm == 7 && frm >= 5` `IllegalInstruction` trapping, and faulting `FLW` not dirtying `mstatus.FS`.
2. **Differential IR-vs-JIT tests (`prism_diff_tests`, `tests/diff/test_ir_vs_jit.cpp`)**:
   - Extend differential state comparison to assert bit-identical `cpu.fpr[0..31]`, `cpu.fcsr`, and `csrs.Mstatus()` in addition to GPRs/PC/instret/traps/DRAM.
   - Add RV64FD + RV64C FP differential programs exercising: loads/stores (aligned, unaligned, page-crossing, faulting), `FMV.*`, `FSGNJ*.{S,D}` (boxed & unboxed), arithmetic/FMA/div/sqrt, `FMIN`/`FMAX`, `FEQ`/`FLT`/`FLE`/`FCLASS`, all 18 `FCVT.*`, dynamic `frm` switching (including `frm = 5` trap), and `mstatus.FS` `Off → Initial → Dirty → Clean → Dirty` transitions.
3. **Official `riscv-tests` (`tests/system/test_riscv_tests.py` & `tests/system/conftest.py`)**:
   - Build `rv64uf-p-*`, `rv64uf-v-*`, `rv64ud-p-*`, `rv64ud-v-*` in `/tmp/prism-rv-workloads/riscv-tests/isa`.
   - Add `"rv64uf-p-"`, `"rv64uf-v-"`, `"rv64ud-p-"`, `"rv64ud-v-"` to `RISCV_TESTS_SUITES` in `tests/system/conftest.py` (and update `tests/system/README.md`).
   - Run full `pytest tests/system/test_riscv_tests.py` covering **both `jit` and `ir-interp`** modes -> 100% pass.
4. **Regression check**:
   - `ctest --preset default --output-on-failure` (all C++ unit + diff tests).
   - `xv6-riscv` smoke + `usertests -q` regression check under new default `rv64gc_zicntr_sstc`.
   - `clang-format --dry-run --Werror`, zero compiler warnings, zero `throw`/`try`/`catch` in `src/`.
