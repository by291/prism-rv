# Tier 1 — Track 2: Frontend & IR Architectural Cleanup Design

**Date:** 2026-12-06
**Status:** Approved (Option A: Strict SSA enforcement in `VerifyIr`)
**Scope:** Tier 1 Debt Cleanup — Track 2 of 5 (Frontend, Flat IR, Verifier, Optimizer, FP Lowering)

## Intent & Why

Over Phases 1–5 (`RV64IMAC` -> `RV64FD` -> SMP `FENCE` -> PC-relative ASLR TBs), the Frontend and IR pipeline accumulated 7 forms of structural rot: `IrOp` metadata scattered across 8 files with fragile enum-range predicates, dummy `EXIT_DIRECT` stubs emitted on every trap TB, non-SSA legacy fallback code running 3× per TB even though `IrBuilder` is strictly SSA, ambient `block.pcrel` dual-interpretation of absolute VAs, duplicated TB-specialization logic across 5 files, a 160-entry linear decoder scan + double 2B fetch, and heavy F32/F64 duplication across `trans_rvf`/`trans_rvd`/`fp_helpers`. Track 2 restores single sources of truth and clean invariants across the entire frontend-to-IR boundary.

## Goals

1. **Table-Driven `IrOp` Single Source of Truth (`src/ir/ir_op.hpp`, `src/ir/ir_block.hpp`)**:
   - Centralize opcode names, source arity, destination kind (`NONE`/`REQUIRED`/`OPTIONAL`), and semantic flags (`BINARY_ALU`, `UNARY_ALU`, `SEXT32`, `CAN_TRAP`, `TERMINATOR`, `GPR_BARRIER`, `SIDE_EFFECT`) in a `constexpr std::array<IrOpDesc, kIrOpCount> kIrOpTable` indexed by `IrOp` with an `IrOp::COUNT` sentinel.
   - Provide a single shared `ForEachIrUse(const IrInst&, Fn&&)` helper used by `IrVerifier`, `IrOptimizer`, `RegAlloc`, and `Arm64Backend`, eliminating all duplicate `IrOp` operand switches and enum-order range predicates (`<= FENCE`, `ADD..SHR_SW`, `ADD_W..SHR_SW`).
2. **`IrOp::EXIT_TRAP` Terminator + Strict-SSA, Path-Sensitive `IrVerifier`**:
   - Add `IrOp::EXIT_TRAP` so `EmitTrapExit` terminates trap TBs cleanly without emitting a dummy patchable `EXIT_DIRECT` and ~40-byte dead `DIRECT_UNCHAINED` stub.
   - Enforce **strict SSA** (reject duplicate `dst` definitions of the same `IrTemp`, Option A approved), **path-sensitive definedness across `BRANCH_COND`** (a temp defined only on a skipped path is not defined at or after the branch target), **unique `EXIT_DIRECT` slots** (at most one slot `0` and one slot `1`), and **`pcrel` same-page `guest_pc`** validation; remove the tautological `temp_count > kInvalidTemp` check.
3. **Shared `TbSpecFlags` Contract & Explicit Page-Relative `pcrel` Offsets**:
   - Introduce `TbSpecFlags` (`src/core/tb_spec_flags.hpp`) encapsulating `satp_active`, `fs_state`, `frm_invalid`, `pcrel`, `straddle`, plus `IsFrmInvalid(fcsr)` and `IsStraddlePc(pc)`, shared by `Machine`, `TbCache`, `Translator`, and `runtime_helpers.cpp`.
   - When `block.pcrel == true`, store the signed page-relative offset (`next_pc - (start_pc & ~kPageMask)`) directly in `EXIT_DIRECT::imm`, eliminating implicit `imm - start_page` reinterpretation across `IrInterpreter`, `IrPrinter`, and `Arm64Backend`.
4. **Side-Effect-Free `Mmu::FetchNoTrap` & Single 4B Non-Straddle Fetch**:
   - Add `FetchResult Mmu::FetchNoTrap(const CpuState&, const CsrBank&, uint64_t vaddr, uint8_t size)` that never mutates `cpu.trap_pending`/`cpu.pending_trap`.
   - Update `Translator::TranslateBlock` to accept `const CpuState&` and perform a single 4-byte fetch whenever `(pc & kPageMask) <= kPageSize - 4ULL` (falling back to 2-byte fetch at `0xFFE` or mapped-end boundaries).
5. **O(1) 32-Bucket Major-Opcode Dispatch in `DecodeRv32`**:
   - Index all 160 `DecodeEntry` rules into a static 32-bucket table keyed by `(word >> 2) & 0x1FU` (zero heap allocation, zero runtime lock), preserving exact match priority within each bucket.
6. **FP Translator & Helper Deduplication**:
   - Extract `src/frontend/trans_fp_common.hpp` shared by `trans_rvf.cpp` and `trans_rvd.cpp` (adding `imm == 0` effective-address elision and `rd != 0` guards).
   - Templatize F32/F64 helpers in `src/core/fp_helpers.cpp` via `FpTraits<float>` / `FpTraits<double>`.
7. **Pure-SSA `IrOptimizer` Cleanup & `CallHelperEffect::PRESERVES_GPR`**:
   - Delete `CountTempDefs` and non-SSA fallback paths in `IrOptimizer` and `Arm64Backend::AnalyzeArm64Folding`.
   - Unify duplicated GPR/FPR register caching in `IrOptimizer` into a shared `RegCacheBank` helper.
   - Use `CALL_HELPER::subop` for `CallHelperEffect` (`CLOBBER_ALL = 0` default; `PRESERVES_GPR = 1` for pure SoftFloat FP helpers `fp_arith`/`fp_fma`/`fp_cmp`/`fp_cvt` so GPR cache stays warm across FP calls), and enrich `is_sext32`/`is_zext32` tracking for `SET_COND` and `GUEST_LOAD`.

## Non-Goals & Anti-Goals

- **Non-Goal**: Typed IR (`F32`/`F64`/`V128`), multi-block CFG/Phi nodes, or `IrInst` side-table layout redesign (Tier 3).
- **Non-Goal**: `CsrDescriptor` overhaul (Track 3) or `Machine` decomposition (Track 4).
- **Anti-Goal**: Any performance regression on `xv6` or Linux workloads, compiler warnings under `-Wall -Wextra -Wpedantic`, or C++ exceptions in `src/`.

## Approaches Considered

- **Approach A (Chosen): Strict SSA in `VerifyIr` + table-driven `IrOp` + incremental surgical cleanups** — Matches what `IrBuilder` already emits, eliminates 3× redundant `CountTempDefs` passes per TB, replaces one legacy synthetic non-SSA unit test with strict SSA rejection tests, and keeps every IR/backend consumer simple.
- **Approach B (Rejected): Keep non-SSA tolerated in `VerifyIr`** — Forces every optimizer pass and every future backend (`x86_64`) to carry `CountTempDefs` and non-SSA fallback complexity for a case no translator ever produces.

## Constraints

- Work directly on `main` with frequent, focused commits and `clang-format` cleanliness.
- Follow repository code style: logical blank lines and detailed comments.
- Zero C++ exceptions in `src/`, zero warnings under `-Wall -Wextra -Wpedantic`.
- Full verification gate: `ctest` (default + ASan/UBSan), `riscv-tests` (427/427), `test_gdb_stub.py`, `test_linux_boot.py` (`smp1`/`smp3`), `test_xv6_smp.py`, plus fresh whole-branch review.
