# RV64 `Sv48` / `Sv57` + `Zicond` + `Zicboz` / `Zicbom` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task inline, keeping grouped commits per subsystem without meaningless `phaseXXX` commit messages.

**Goal:** Add full `Sv48` & `Sv57` virtual memory, `Zicond` (`czero.eqz` / `czero.nez`), and `Zicboz` / `Zicbom` (`cbo.zero` with ARM64/`x86_64` inline SoftTLB fast paths + `cbo.clean`/`flush`/`inval` with `menvcfg`/`senvcfg` privilege gating), upgrading default `--isa` and FDT `mmu-type`.

**Architecture:** Parameterize `Mmu::WalkPagedCore` on 3/4/5 levels (`Sv39`/`Sv48`/`Sv57`), expose `menvcfg`/`senvcfg` CMO enable bits and `TbSpecFlags::cboz_enabled` (Bit 6), add pure `CZERO_EQZ`/`CZERO_NEZ` plus memory-barrier `CBO_ZERO` IR opcodes, and reuse `EmitSoftTlbFastPath` + `MemSlowStub` for zero-call inline 64-byte clearing on both JIT backends.

**Tech Stack:** C++20, AsmJit (ARM64 + `x86_64`), GoogleTest, CMake/Ninja/CTest, pytest (`riscv-tests`, Linux 6.12, xv6 SMP, GDB stub).

**Spec:** `docs/superpowers/specs/2026-12-08-sv48-sv57-zicond-cmo-design.md`

## Global Constraints
- Follow `.clang-format`, include logical blank lines and detailed comments explaining non-obvious invariants.
- Group commits by subsystem; never use meaningless `phaseXXX` text in commit messages; do not push to remote.
- Never use `std::vector<int>` in `tests/unit/*.cpp` (ASan COMDAT collision with vcpkg `libgtest.a`).
- Zero compiler warnings across `default` (Release), `debug`, `asan-ubsan`, and `-DPRISM_HOST_X86_64=1 -Wall -Wextra -Wpedantic -fsyntax-only`.

## Review Focus
1. **Mid-TB precise trap on `cbo.zero`:** Dirty GPR/FPR writes before a faulting `cbo.zero` in the same TB must survive (`IrOptimizer::CoalesceGprsAndInsertBarriers` flushes dirty shadow registers before `CBO_ZERO`, tested in `IrVsJitDiffTest`).
2. **`pcrel` U-mode TB fault PC relocation on `cbo.zero`:** Both `IrInterpreter` and JIT `MemSlowStub` must compute `cpu.pc_page_base + (inst.guest_pc & kPageMask)` so `sepc` matches across IR and JIT when `cbo.zero` faults in a relocated TB.
3. **`MPRV == 1` instruction fetches under `Sv48` / `Sv57`:** `Mmu::CanUseTlb` must reject SoftTLB for M-mode fetches whenever `satp.MODE != Bare` (not just `== Sv39`).
4. **Spilled address + aliasing on `x86_64` `CZERO_*` and `CBO_ZERO`:** `CZERO_*` uses `test a2, a2` → `mov d, a1` → `mov r11d, 0` → `cmovz/cmovnz d, r11` (preserving EFLAGS even when `d == a2`); `CBO_ZERO` computes `(vaddr & ~63) + host_addend` directly so arbitrary host DRAM alignment works.
5. **`menvcfg`/`senvcfg` `CBIE` WARL (`0b10 → 0b00`) and `CBIE=01` vs `CBIE=11` on read-only pages:** `cbo.inval` with `CBIE=01` degrades to flush (succeeds on R-only page), whereas `CBIE=11` requires W permission and raises `STORE_AMO_PAGE_FAULT` (`tval == rs1`).

---

### Task 1: `Sv48` / `Sv57` Virtual Memory & `satp.MODE` Support

**Files:**
- Modify: `src/core/csr.hpp`, `src/core/csr.cpp`
- Modify: `src/mmu/mmu.hpp`, `src/mmu/mmu.cpp`
- Modify: `src/loader/fdt_builder.cpp`
- Test: `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_csr_trap.cpp`, `tests/unit/test_fdt_boot.cpp`

**Interfaces:**
- Produces: `csr::kSatpModeSv48 = 9`, `csr::kSatpModeSv57 = 10`, parameterized `Mmu::WalkPagedCore`, FDT `"mmu-type" = "riscv,sv57"`.

- [ ] **Step 1:** Add `kSatpModeSv48 = 9` and `kSatpModeSv57 = 10` in `src/core/csr.hpp` and allow `Bare`/`Sv39`/`Sv48`/`Sv57` in `satp` write legalization in `src/core/csr.cpp`.
- [ ] **Step 2:** Parameterize `Mmu::WalkSv39Core` → `Mmu::WalkPagedCore` in `src/mmu/mmu.{hpp,cpp}` on `(root_level, va_bits)` for `Sv39`/`Sv48`/`Sv57`, and update `Mmu::CanUseTlb` to test `mode != csr::kSatpModeBare`.
- [ ] **Step 3:** Update `BuildVirtFdt` in `src/loader/fdt_builder.cpp` to emit `"mmu-type", "riscv,sv57"`.
- [ ] **Step 4:** Add unit tests in `tests/unit/test_mmu_tlb.cpp` (Sv48 4-level 4 KiB/2 MiB/1 GiB/512 GiB + misaligned + non-canonical bit 47 + hardware A/D + `MPRV` fetch; Sv57 5-level + 256 TiB superpage + non-canonical bit 56; mode switches), `tests/unit/test_csr_trap.cpp` (`satp` WARL acceptance/rejection), and update `tests/unit/test_fdt_boot.cpp` for `"riscv,sv57"`.
- [ ] **Step 5:** Format, build `prism_unit_tests`, run `ctest --preset default -R "MmuTlbTest|CsrTrapTest|FdtBootTest" --output-on-failure`, and commit:
  `feat(mmu): add Sv48 and Sv57 multi-level virtual memory support`

---

### Task 2: `Zicond`, `Zicboz`, `Zicbom` ISA Config, `menvcfg`/`senvcfg`, `TbSpecFlags`, & FDT

**Files:**
- Modify: `src/core/isa_config.hpp`, `src/core/isa_config.cpp`
- Modify: `src/core/csr.hpp`, `src/core/csr.cpp`
- Modify: `src/core/tb_spec_flags.hpp`
- Modify: `src/loader/fdt_builder.cpp`
- Modify: `src/machine/machine.hpp`, `src/main.cpp`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_csr_trap.cpp`, `tests/unit/test_fdt_boot.cpp`, `tests/unit/test_machine_elf.cpp`

**Interfaces:**
- Produces: `IsaExt::{ZICOND, ZICBOZ, ZICBOM}`, `csr::{kEnvcfgCbieShift, kEnvcfgCbieMask, kEnvcfgCbcfe, kEnvcfgCbze, kCacheBlockSize, kCacheBlockMask}`, `CsrBank::{Senvcfg, CanExecuteCboZero, CanExecuteCboCleanFlush, EffectiveCboInvalMode}`, `TbSpecFlags::cboz_enabled` (Bit 6), FDT `riscv,cboz-block-size` / `riscv,cbom-block-size`.

- [ ] **Step 1:** Add `IsaExt::ZICOND`, `ZICBOZ`, `ZICBOM` (keeping `V` reserved) to `src/core/isa_config.{hpp,cpp}`, update `ImplementedMask()`, `Parse()`, `FormatFdtIsa()`, and upgrade default `--isa` in `src/machine/machine.hpp` & `src/main.cpp` to `"rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc"`.
- [ ] **Step 2:** Implement `menvcfg`/`senvcfg` CMO bits (`CBIE` WARL `0b10 → 0b00`, `CBCFE`, `CBZE`), `senvcfg_` storage + `kFlushVaddr | kExitSlice` write effects, and M/S/U gating helpers on `CsrBank`.
- [ ] **Step 3:** Add `TbSpecFlags::cboz_enabled` (Bit 6) captured from `csrs.CanExecuteCboZero(cpu.priv)` in `src/core/tb_spec_flags.hpp`.
- [ ] **Step 4:** Emit `riscv,cboz-block-size = <64>` and `riscv,cbom-block-size = <64>` in `src/loader/fdt_builder.cpp` when enabled.
- [ ] **Step 5:** Update & add tests in `test_core.cpp`, `test_csr_trap.cpp`, `test_fdt_boot.cpp`, `test_machine_elf.cpp`, build and run `ctest --preset default -R "IsaConfigTest|TbSpecFlagsTest|CsrTrapTest|FdtBootTest|MachineElfTest"`, and commit:
  `feat(isa): add Zicond/Zicboz/Zicbom IsaConfig, envcfg gating, TbSpecFlags, and FDT`

---

### Task 3: Decoder, IR Opcodes (`CZERO_*`, `CBO_ZERO`), Translators, & Runtime/MMU Helpers

**Files:**
- Modify: `src/frontend/decoded_inst.hpp`, `src/frontend/decode_table.hpp`
- Modify: `src/frontend/trans_context.hpp`, `src/frontend/translator.cpp`, `src/frontend/trans_rvi.cpp`, `src/frontend/trans_priv.cpp`
- Modify: `src/ir/ir_op.hpp`, `src/ir/ir_builder.{hpp,cpp}`, `src/ir/ir_verifier.cpp`, `src/ir/ir_optimizer.cpp`, `src/ir/ir_printer.cpp`, `src/ir/ir_interpreter.{hpp,cpp}`
- Modify: `src/mmu/mmu.{hpp,cpp}` (`Mmu::CboZero`, `Mmu::CheckCboM`)
- Modify: `src/core/runtime_helpers.{hpp,cpp}` (`HelperCboZero`, `HelperCboM`, `PackCboMArg`)
- Modify: `src/machine/execution_engine.cpp` (`SharedIrRuntimeHooks` `cbo_zero` wiring)
- Modify: `tests/unit/test_decoder.cpp`, `tests/unit/test_ir.cpp`, `tests/unit/test_translators.cpp`, `tests/unit/test_translator_tb.cpp`, `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Produces: `InstId::{CZERO_EQZ, CZERO_NEZ, CBO_INVAL, CBO_CLEAN, CBO_FLUSH, CBO_ZERO}`, `IrOp::{CZERO_EQZ, CZERO_NEZ, CBO_ZERO}`, `IrBuilder::EmitCboZero`, `RuntimeHelperTable::{cbo_zero, cbo_m}`, `IrRuntimeHooks::cbo_zero`, `Mmu::{CboZero, CheckCboM}`.

- [ ] **Step 1:** Add `InstId` entries and `DecodeEntry` rules in `decoded_inst.hpp` & `decode_table.hpp` (`czero.*` in `kRviTable` gated by `ZICOND`; `cbo.*` in `kPrivTable` gated by `ZICBOZ`/`ZICBOM` with `rd == 0` mask).
- [ ] **Step 2:** Add `IrOp::{CZERO_EQZ, CZERO_NEZ, CBO_ZERO}` in `ir_op.hpp` (`EvalIrAlu` for `CZERO_*`; `kCanTrap | kGprBarrier | kSideEffect` for `CBO_ZERO`), wire `IrBuilder`, `IrVerifier`, `IrOptimizer` (`CoalesceGprsAndInsertBarriers` `flush_dirty()` on `CBO_ZERO`), `IrPrinter`, and `IrInterpreter` (`block.pcrel` `fault_pc` relocation + `hooks.cbo_zero`).
- [ ] **Step 3:** Implement `Mmu::CboZero` (64B DRAM clear + SMC + SoftTLB write-tag install + MMIO `STORE_AMO_ACCESS_FAULT`) and `Mmu::CheckCboM` (`STORE_AMO_PAGE_FAULT` / `STORE_AMO_ACCESS_FAULT` + `bus_.IsPhysMapped(paddr_base, 64)`), plus `HelperCboZero` (with LR/SC reservation invalidation) and `HelperCboM`.
- [ ] **Step 4:** Wire `TransContext::cboz_enabled`, translate `czero.*` in `trans_rvi.cpp` and `cbo.*` in `trans_priv.cpp`, and wire `IrRuntimeHooks::cbo_zero` in `execution_engine.cpp`, `test_translator_tb.cpp`, and `test_ir_vs_jit.cpp`. Add temporary `UNIMPLEMENTED` `default:` handling in ARM64/`x86_64` lowerers only if needed during this commit (or keep clean switch until Task 4).
- [ ] **Step 5:** Add comprehensive unit tests across `test_decoder.cpp`, `test_ir.cpp`, `test_translators.cpp`, `test_translator_tb.cpp`, `test_mmu_tlb.cpp`, build and run `ctest --preset default -R "DecoderTest|IrTest|TranslatorExtTest|TranslatorTbTest|MmuTlbTest"`, and commit:
  `feat(frontend): add Zicond and Zicboz/Zicbom decoder, IR ops, translators, and helpers`

---

### Task 4: Native ARM64 & `x86_64` JIT Lowering (`Zicond` + Inline SoftTLB `cbo.zero`)

**Files:**
- Modify: `src/jit/target_reg_info.hpp`, `src/jit/reg_alloc.cpp`
- Modify: `src/jit/arm64/arm64_lower.cpp`, `src/jit/arm64/arm64_stubs.cpp`
- Modify: `src/jit/x86_64/x86_64_lower.cpp`, `src/jit/x86_64/x86_64_stubs.cpp`
- Test: `tests/unit/test_reg_alloc.cpp`, `tests/diff/test_ir_vs_jit.cpp`

**Interfaces:**
- Consumes: `IrOp::{CZERO_EQZ, CZERO_NEZ, CBO_ZERO}`, `RuntimeHelperTable::cbo_zero`.

- [ ] **Step 1:** Update `target_reg_info.hpp` (`tie_dst_to_src1` on `x86_64` for `CZERO_*`) and `reg_alloc.cpp` (include `IrOp::CBO_ZERO` in `mem_slow_sites` / `call_sites`; update `test_reg_alloc.cpp` invariant checker + add `CBO_ZERO` `mem_slow_live_caller_masks` test).
- [ ] **Step 2:** Implement ARM64 lowering in `arm64_lower.cpp` (`CZERO_*` via `cmp + csel`, `CBO_ZERO` via `EmitSoftTlbFastPath` + `and x16, vaddr, #-64; add x16, x17, x16;` + 4× `stp xzr, xzr`) and `arm64_stubs.cpp` (`EmitSoftTlbFastPath` skipping cross-page check for `CBO_ZERO`, `EmitOutOfLineStubs` calling `ctx.helpers.cbo_zero`).
- [ ] **Step 3:** Implement `x86_64` lowering in `x86_64_lower.cpp` (`CZERO_*` via `test a2, a2; mov d, a1; mov r11d, 0; cmovz/cmovnz d, r11`, `CBO_ZERO` via `EmitSoftTlbFastPath` + `pxor xmm0, xmm0` + 4× `movups`) and `x86_64_stubs.cpp` (`EmitSoftTlbFastPath` computing `(vaddr & ~63) + host_addend` and skipping cross-page check for `CBO_ZERO`, `EmitOutOfLineStubs` calling `ctx.helpers.cbo_zero`).
- [ ] **Step 4:** Add thorough IR-vs-JIT diff tests in `tests/diff/test_ir_vs_jit.cpp` covering `Zicond` (edge cases, aliasing, spills), `Zicboz` (cold miss → warm inline hit, unaligned `rs1`, surrounding-byte preservation, spilled address + live caller-saved temps across slow path, mid-TB faulting `cbo.zero` with prior dirty GPR writes & `pcrel` relocation, SMC code-page invalidation, LR/SC reservation invalidation, `CBZE == 0` trap), and `Zicbom` (`clean`/`flush`/`inval`, `CBIE=01` vs `CBIE=11` on R-only page, execute-only page fault).
- [ ] **Step 5:** Format, syntax-check all `src/jit/x86_64/*.cpp` + `tests/diff/test_ir_vs_jit.cpp` under `-DPRISM_HOST_X86_64=1 -Wall -Wextra -Wpedantic`, build `prism_unit_tests prism_diff_tests`, run `ctest --preset default -R "RegAllocTest|IrVsJitDiffTest"`, and commit:
  `feat(jit): lower Zicond and inline SoftTLB cbo.zero natively on ARM64 and x86_64`

---

### Task 5: Full Multi-Preset Verification, Linux 6.12 Proof, Benchmark, & Docs Update

**Files:**
- Modify: `docs/QEMU_GAPS.md`

- [ ] **Step 1:** Verify `find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -exec clang-format --dry-run --Werror {} +`.
- [ ] **Step 2:** Build & pass 100% CTest across `default` (Release), `debug`, and `asan-ubsan` (non-socket sandboxed + socket unsandboxed).
- [ ] **Step 3:** Run full system tests: `riscv-tests` (`427/427`), Linux 6.12 (`8/8` + inspect `/proc/cpuinfo` confirming `sv57`/`sv48` + `zicond`/`zicboz`/`zicbom`), `test_xv6_smp.py`, and `test_gdb_stub.py`.
- [ ] **Step 4:** Run `./scripts/bench-qemu.sh --runs 3` to measure Linux 6.12 impact of `Sv57` + `Zicboz` `clear_page`.
- [ ] **Step 5:** Update `docs/QEMU_GAPS.md` (`Sv48`/`Sv57` + `Zicond`/`Zicboz`/`Zicbom` progress) and commit:
  `docs(gaps): record Sv48/Sv57, Zicond, and Zicboz/Zicbom completion`
