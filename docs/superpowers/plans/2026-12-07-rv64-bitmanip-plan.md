# RV64 Bitmanip (`Zba` / `Zbb` / `Zbc` / `Zbs`) Implementation Plan

**Design Spec:** `docs/superpowers/specs/2026-12-07-rv64-bitmanip-design.md`

---

## Task 1 — `IsaConfig`, `misa.B`, Devicetree, Default `--isa`, & 43-Instruction Decoder
- Update `src/core/isa_config.{hpp,cpp}`:
  - Add `IsaExt::{ZBA, ZBC, ZBS}` alongside `ZBB`, update `kIsaExtTable` (`zba`, `zbb`, `zbc`, `zbs` after `zicntr`), add all four to `ImplementedMask()`.
  - Add single-letter `B` shorthand (`ZBA | ZBB | ZBS`), set `misa.B` (bit 1) when `Has(ZBA) && Has(ZBB) && Has(ZBS)`, emit `"b"` in `FormatFdtIsa` extensions list when all three are enabled.
- Update default `--isa` in `src/machine/machine.hpp` and `src/main.cpp` to `"rv64gc_zba_zbb_zbc_zbs_zicntr_sstc"`.
- Update `src/frontend/decoded_inst.hpp` & `src/frontend/decode_table.{hpp,cpp}`:
  - Add `InstGroup::RVB`, 43 `RvOpcode` enumerators + opcode names, and `kRvbTable` appended to `kExtensionTables`.
- Update existing `IsaConfig` / default-ISA unit tests (`tests/unit/test_core.cpp`, `tests/unit/test_fdt_boot.cpp`, `tests/unit/test_machine_elf.cpp`) and add comprehensive 43-instruction decoder + gating + RV32-illegal tests in `tests/unit/test_decoder.cpp`.
- Verify & commit (`feat(isa): add Zba/Zbb/Zbc/Zbs IsaConfig, B shorthand, and 43-instruction decoder`).

## Task 2 — Flat IR Opcodes, `EvalIrAlu` Reference Semantics, & `trans_rvb.cpp` Frontend
- Update `src/ir/ir_op.hpp`:
  - Add 25 pure ALU `IrOp` enumerators (14 binary: `ANDN`, `ORN`, `XNOR`, `MIN`, `MIN_U`, `MAX`, `MAX_U`, `ROL`, `ROR`, `ROL_W`, `ROR_W`, `CLMUL`, `CLMUL_H`, `CLMUL_R`; 11 unary: `SEXT8`, `SEXT16`, `ZEXT16`, `CLZ`, `CLZ_W`, `CTZ`, `CTZ_W`, `CPOP`, `CPOP_W`, `REV8`, `ORC_B`).
  - Add `kIrOpTable` descriptors and exact `constexpr` reference implementations in `EvalIrAlu`.
- Verify `IrVerifier`, `IrPrinter`, `IrOptimizer`, and `IrInterpreter` handle all 25 new ops cleanly (updating any switch statements).
- Create `src/frontend/trans_rvb.cpp` (`TranslateRvb`), wire into `src/frontend/trans_context.hpp`, `src/frontend/translator.cpp`, and `CMakeLists.txt`.
- Add IR / optimizer / interpreter / translator tests in `tests/unit/test_ir.cpp` and `tests/unit/test_translators.cpp`.
- Verify & commit (`feat(frontend): add Bitmanip IR ops, EvalIrAlu semantics, and trans_rvb translator`).

## Task 3 — ARM64 Native Bitmanip Lowering & Shifted-Add Fusion
- Update `src/jit/target_reg_info.hpp`: mark `CLMUL`/`CLMUL_H`/`CLMUL_R` with `early_clobber_dst = true` on ARM64.
- Update `src/jit/arm64/arm64_emitter.hpp`, `arm64_folding.cpp`, `arm64_backend.{hpp,cpp}`, and `arm64_lower.cpp`:
  - Add immediate folding for `ROL`/`ROR`/`ROL_W`/`ROR_W` and single-use shifted-add fusion `ADD(SHL(x, 1..3), y) -> add d, y, x, lsl #k`.
  - Cache `has_pmull` via `asmjit::CpuInfo::host().features()` (with optional `Arm64BackendConfig::force_scalar_clmul` test toggle).
  - Lower all 25 new `IrOp`s natively (`bic`/`orn`/`eon`, `sxtb`/`sxth`/`uxth`, `cmp+csel`, `clz`, `rbit+clz`, NEON `cnt+addv`, `rev`, NEON `cmtst` for `orc.b`, `ror`/`neg+ror`, `pmull`+`extr` + 3-reg inline scalar fallback).
- Add comprehensive IR-vs-JIT differential tests for all 43 Bitmanip instructions (including edge cases, aliasing, spilled operands, shifted-add fusion, and `force_scalar_clmul` fallback) in `tests/diff/test_ir_vs_jit.cpp`.
- Verify & commit (`feat(jit): lower Bitmanip natively on ARM64 with shifted-add fusion and pmull`).

## Task 4 — `x86_64` Native Bitmanip Lowering, `RCX` Rotate Constraints, & Feature Probing
- Update `src/jit/target_reg_info.hpp` & `src/jit/reg_alloc.cpp`:
  - Register `ROL`/`ROR`/`ROL_W`/`ROR_W` as shift/rotate `RCX` ops (and in `IsShiftOp()` so immediate rotates skip `RCX` clobber).
  - Add `tie_dst_to_src1` for `ANDN`/`ORN`/`XNOR`/`MIN*`/`MAX*` and `early_clobber_dst` for `CLMUL*`.
- Update `src/jit/x86_64/x86_64_emitter.hpp`, `x86_64_folding.cpp`, `x86_64_backend.{hpp,cpp}`, and `x86_64_lower.cpp`:
  - Add immediate rotate folding and single-use shifted-add fusion `ADD(SHL(x, 1..3), y) -> lea d, [y + x*{2,4,8}]`.
  - Cache `has_bmi1`, `has_lzcnt`, `has_popcnt`, `has_pclmulqdq` via `asmjit::CpuInfo::host().features()` (with optional `X86_64BackendConfig::force_baseline_bitmanip` test toggle).
  - Lower all 25 new `IrOp`s natively with 100% baseline AMD64 fallbacks (`bsr`+`127^63`, `bsf`, SWAR popcount, SSE2 `pcmpeqb` for `orc.b`, counterless 3-reg `clmul*` loop).
- Add `RegAlloc` unit tests for `x86_64` variable vs. immediate rotate `RCX` clobber skipping in `tests/unit/test_reg_alloc.cpp`.
- Verify & commit (`feat(jit): lower Bitmanip natively on x86_64 with CPUID probing and baseline fallbacks`).

## Task 5 — Full Verification Gate & Docs Update
- Verify `clang-format --dry-run --Werror` and zero warnings across Release (`default`), Debug (`debug`), and ASan+UBSan (`asan-ubsan`).
- Run full CTest across all 3 presets, `427/427 riscv-tests`, `8/8 test_linux_boot.py` (confirming Linux 6.12 boots cleanly with default `rv64gc_zba_zbb_zbc_zbs_zicntr_sstc`), `test_xv6_smp.py`, and `test_gdb_stub.py`.
- Update `docs/QEMU_GAPS.md` (checking off Bitmanip `Zba`/`Zbb`/`Zbc`/`Zbs`) and commit (`docs(gaps): mark RV64 Bitmanip Zba/Zbb/Zbc/Zbs extensions complete`).
