# RV64 `Sv48` / `Sv57` + `Zicond` + `Zicboz` / `Zicbom` Design

**Date:** 2026-12-08
**Target:** `prism-rv` (C++20 RV64GC multi-hart JIT full-system RISC-V emulator on ARM64 & `x86_64`)

---

## 1. Intent & Goals

Close the next major RVA22/modern-Linux ISA & MMU gaps in `prism-rv` (`docs/QEMU_GAPS.md` §2):

1. **`Sv48` & `Sv57` Virtual Memory:** Upgrade the MMU page-table walker, `satp.MODE` WARL gating, and FDT `mmu-type` (`riscv,sv57`) from fixed 3-level Sv39 to parameterized 3/4/5-level translation (`Sv39`/`Sv48`/`Sv57`) with full superpage support (4 KiB, 2 MiB, 1 GiB, 512 GiB, 256 TiB), canonical VA enforcement, and hardware `A`/`D` updates.
2. **`Zicond` (Conditional Operations v1.0):** Implement `czero.eqz` and `czero.nez` end-to-end with pure ALU IR ops and branchless 1:1 native lowering on both ARM64 (`cmp + csel`) and `x86_64` (`test + mov + cmovz/cmovnz`).
3. **`Zicboz` & `Zicbom` (Cache Block Operations v1.0.1):**
   - Implement `cbo.zero` (`Zicboz`) and `cbo.clean` / `cbo.flush` / `cbo.inval` (`Zicbom`) with a 64-byte cache block size (`riscv,cboz-block-size = <64>`, `riscv,cbom-block-size = <64>`).
   - Upgrade `menvcfg` (`0x30A`) and `senvcfg` (`0x10A`) with spec-compliant `CBZE`, `CBCFE`, and `CBIE` WARL bits and M/S/U privilege gating so upstream OpenSBI + Linux 6.12 automatically activate `Zicboz` (`clear_page` / `memset` alternatives) and `Zicbom`.
   - Give `cbo.zero` an inline SoftTLB fast path on both ARM64 (4× `stp xzr, xzr`) and `x86_64` (4× `movups xmm0`) with out-of-line `MemSlowStub` fallback to `HelperCboZero`, while keeping `Zicbom` in a lightweight permission-checking helper (`HelperCboM`).
4. **Default ISA Upgrade:** Upgrade default `--isa` to `rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc` while preserving full per-extension gating via `--isa`.

### Non-Goals & Anti-Goals
- **No scalar crypto (`Zkn*` / `Zks*`) or `RVV` in this milestone** — kept separate for clean scope.
- **No `Svpbmt` / `Svnapot` in this milestone** — PTE bits `[63:54]` remain strictly reserved (non-zero raises Page Fault).
- **Zero SoftTLB / JumpCache hot-path regression:** `Sv48`/`Sv57` must reuse the existing 64-bit `SoftTlb` / `JumpCache` tags with zero extra runtime branches on hits.
- **Zero silent coherence bugs:** `cbo.zero` must honor SMC code-page invalidation (`on_code_page_write`) and local LR/SC reservation invalidation on every path (fast path via `SoftTlb` `write_tag` + `reservation_valid` check; slow path inside `Mmu::CboZero` / `HelperCboZero`).

---

## 2. Approaches Considered

For `cbo.zero` execution, two approaches were evaluated:

- **Approach A — `CALL_HELPER` (`HelperCboZero` only):** Translate `cbo.zero` to `IrOp::CALL_HELPER`. Inside `HelperCboZero`, check `menvcfg`/`senvcfg`, probe `SoftTlb`, and `memset(ptr, 0, 64)`. Simple (~40 lines, zero new `IrOp`), ~1.8× faster than 512 inline `sd`s per 4 KiB page, but pays C-ABI call + caller-saved pressure on every 64B cache line.
- **Approach B — Inline SoftTLB Fast Path (`IrOp::CBO_ZERO`) + Out-of-Line `MemSlowStub` (Chosen):**
  Specialize `cbo.zero` privilege permission into 1 bit (`cboz_enabled`) of `TbSpecFlags`, emit `IrOp::CBO_ZERO` (treated like `GUEST_STORE` by `RegAlloc`, `IrOptimizer`, and `MemSlowStub`), reuse `EmitSoftTlbFastPath` (`reservation_valid == 0` + `write_tag` hit guarantees writable non-code DRAM), and emit 4× `stp xzr, xzr` (ARM64) or `pxor xmm0, xmm0` + 4× `movups` (`x86_64`) inline. On miss/reservation/MMIO/fault, branch out-of-line to `HelperCboZero`. ~5× faster than 512 inline `sd`s per 4 KiB page (~2.5× faster than Approach A) with only ~35 lines per JIT backend.

**Decision:** **Approach B** for `cbo.zero`, combined with a clean `HelperCboM` C++ helper for infrequent `Zicbom` (`cbo.clean`/`flush`/`inval`) operations.

---

## 3. Architectural Specification

### 3.1 `Sv48` & `Sv57` Virtual Memory

#### `satp.MODE` & Canonical VA Rules (RISC-V Privileged Spec §4.1.11, §4.4–§4.6)

| `satp.MODE` | Value | Page-Table Levels | Root Level | Canonical VA Bits | Sign-Check Mask | Superpage Sizes |
|---|---:|---:|---:|---:|---|---|
| `Bare` | `0` | — | — | 64 (bypass) | — | — |
| `Sv39` | `8` | 3 | `2` | 39 (`[63:39] == [38]`) | `~((1ULL << 38) - 1)` | 4 KiB, 2 MiB, 1 GiB |
| `Sv48` | `9` | 4 | `3` | 48 (`[63:48] == [47]`) | `~((1ULL << 47) - 1)` | + 512 GiB |
| `Sv57` | `10` | 5 | `4` | 57 (`[63:57] == [56]`) | `~((1ULL << 56) - 1)` | + 256 TiB |

- `src/core/csr.hpp`: Add `kSatpModeSv48 = 9` and `kSatpModeSv57 = 10` alongside `kSatpModeBare = 0`, `kSatpModeSv39 = 8`.
- `src/core/csr.cpp`: `satp` write WARL check accepts `Bare`, `Sv39`, `Sv48`, `Sv57` (any other mode write is silently ignored per spec).
- `src/mmu/mmu.cpp`:
  - Parameterize `WalkSv39Core` (renamed internally or kept cleanly as `WalkPagedCore`) on `(root_level, va_bits)` resolved from `satp.MODE`:
    - `Sv39` → `(2, 39)`
    - `Sv48` → `(3, 48)`
    - `Sv57` → `(4, 57)`
  - Canonical VA check:
    ```cpp
    const uint64_t sign_mask = ~((uint64_t{1} << (va_bits - 1U)) - 1ULL);
    const uint64_t sign_bits = vaddr & sign_mask;
    if (sign_bits != 0ULL && sign_bits != sign_mask) { /* PageFault */ }
    ```
  - Loop `for (int level = root_level; level >= 0; --level)` uses identical 9-bit VPN slicing `(vaddr >> (12 + level * 9)) & 0x1FF`, identical 44-bit PPN & `[63:54]` reserved-bit check, identical superpage alignment check `low_ppn_bits = level * 9` (max `level = 4` → `36` bits, `12 + 36 = 48 < 64`, no shift overflow), and identical atomic CAS hardware `A`/`D` updates.
  - Fix `Mmu::CanUseTlb`: replace `(satp >> kSatpModeShift) == kSatpModeSv39` with `(satp >> kSatpModeShift) != kSatpModeBare` so `MPRV == 1` instruction fetches remain Bare under `Sv48` and `Sv57` as well.
  - `SoftTlb` and `BankContext` already store full 64-bit `vaddr` tags and full 64-bit `satp` (including `MODE`), so switching between `Sv39`/`Sv48`/`Sv57` automatically invalidates stale bank entries.
- `src/loader/fdt_builder.cpp`: Change CPU node `"mmu-type"` from `"riscv,sv39"` to `"riscv,sv57"` (matching QEMU `virt` default).

---

### 3.2 `IsaConfig`, `menvcfg`/`senvcfg`, `TbSpecFlags`, and FDT

#### `IsaConfig` (`src/core/isa_config.{hpp,cpp}`)
- Add `IsaExt::ZICOND = 14`, `IsaExt::ZICBOZ = 15`, `IsaExt::ZICBOM = 16`, shifting reserved `IsaExt::V = 17`.
- Add all three to `ImplementedMask()`, `Parse()`, and `FormatFdtIsa()` metadata table (canonical order: after `zbs`, before `sstc`: `"zicond"`, `"zicboz"`, `"zicbom"`).
- Default `--isa` in `src/machine/machine.hpp` and `src/main.cpp`:
  `"rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc"`.

#### `menvcfg` (`0x30A`) & `senvcfg` (`0x10A`) (`src/core/csr.{hpp,cpp}`)
- Add constants in `namespace csr`:
  - `kEnvcfgCbieShift = 4`, `kEnvcfgCbieMask = uint64_t{3} << 4`
    - `kEnvcfgCbieOff = 0`, `kEnvcfgCbieFlush = 1`, `kEnvcfgCbieInval = 3` (value `2` is reserved WARL and legalized to `0`)
  - `kEnvcfgCbcfe = uint64_t{1} << 6`
  - `kEnvcfgCbze = uint64_t{1} << 7`
  - `kCacheBlockSize = 64ULL`, `kCacheBlockMask = 63ULL`
- Add `uint64_t senvcfg_ = 0;` member to `CsrBank` (reset to `0` in `CsrBank::Reset()`).
- Legalization helper `LegalizeEnvcfg(uint64_t val, const IsaConfig& isa, bool is_machine)`:
  - Writable mask:
    - If `is_machine && isa.Has(IsaExt::SSTC)`: `kMenvcfgStce`
    - If `isa.Has(IsaExt::ZICBOZ)`: `kEnvcfgCbze`
    - If `isa.Has(IsaExt::ZICBOM)`: `kEnvcfgCbcfe | kEnvcfgCbieMask`
  - Mask `val &= writable`; if `((val & kEnvcfgCbieMask) >> kEnvcfgCbieShift) == 2ULL`, clear `kEnvcfgCbieMask` (reserved `0b10` → `0b00`, matching QEMU).
- `senvcfg` write effects: `csr_effect::kFlushVaddr | csr_effect::kExitSlice` (matching `menvcfg`), so changing `senvcfg.CBZE` immediately drops cached U-mode TBs whose `TbSpecFlags::cboz_enabled` changed.
- Helper methods on `CsrBank`:
  - `uint64_t Senvcfg() const noexcept { return senvcfg_; }`
  - `bool CanExecuteCboZero(PrivMode priv) const noexcept`:
    - `!isa_.Has(IsaExt::ZICBOZ)` → `false`
    - `MACHINE` → `true`
    - `SUPERVISOR` → `(menvcfg_ & kEnvcfgCbze) != 0`
    - `USER` → `((menvcfg_ & senvcfg_) & kEnvcfgCbze) != 0`
  - `bool CanExecuteCboCleanFlush(PrivMode priv) const noexcept`: same using `kEnvcfgCbcfe` & `IsaExt::ZICBOM`.
  - `uint8_t EffectiveCboInvalMode(PrivMode priv) const noexcept`:
    - `!isa_.Has(IsaExt::ZICBOM)` → `0` (illegal)
    - `MACHINE` → `3` (invalidate)
    - `SUPERVISOR` → `(menvcfg_ & kEnvcfgCbieMask) >> kEnvcfgCbieShift` (`0`, `1`, or `3`)
    - `USER`: if either `menvcfg.CBIE == 0` or `senvcfg.CBIE == 0`, return `0` (illegal); else if either is `1`, return `1` (degraded to flush); else return `3` (invalidate).

#### `TbSpecFlags` (`src/core/tb_spec_flags.hpp`) & `TransContext` (`src/frontend/trans_context.hpp`)
- Add `bool cboz_enabled = false;` at **Bit 6** (`1U << 6`) of `TbSpecFlags`:
  - `Capture(csrs, cpu, pc, allow_pcrel)` sets `.cboz_enabled = csrs.CanExecuteCboZero(cpu.priv)`.
  - Pass `spec.cboz_enabled` into `TransContext` (`bool cboz_enabled = false;`).
  - `TbSpecFlags` unit tests updated for Bit 6 round-trip.

#### FDT CPU Properties (`src/loader/fdt_builder.cpp`)
Inside each `/cpus/cpu@h` node:
- `fdt.PropString("mmu-type", "riscv,sv57");`
- If `cfg.isa.Has(IsaExt::ZICBOZ)`: `fdt.PropU32("riscv,cboz-block-size", 64U);`
- If `cfg.isa.Has(IsaExt::ZICBOM)`: `fdt.PropU32("riscv,cbom-block-size", 64U);`

---

### 3.3 Instruction Decoding (`src/frontend/decoded_inst.hpp`, `decode_table.{hpp,cpp}`)

Add 6 instructions:

| Mnemonic | Extension | `InstGroup` | `InstFormat` | `match` | `mask` |
|---|---|---|---|---|---|
| `czero.eqz` | `ZICOND` | `RVI` | `R` | `0x0E005033` | `0xFE00707F` |
| `czero.nez` | `ZICOND` | `RVI` | `R` | `0x0E007033` | `0xFE00707F` |
| `cbo.inval` | `ZICBOM` | `PRIV` | `I` | `0x0000200F` | `0xFFF07FFF` |
| `cbo.clean` | `ZICBOM` | `PRIV` | `I` | `0x0010200F` | `0xFFF07FFF` |
| `cbo.flush` | `ZICBOM` | `PRIV` | `I` | `0x0020200F` | `0xFFF07FFF` |
| `cbo.zero` | `ZICBOZ` | `PRIV` | `I` | `0x0040200F` | `0xFFF07FFF` |

- `czero.eqz` / `czero.nez` sit in `kRviTable` (`InstGroup::RVI`, gated by `required_ext = IsaExt::ZICOND`, translated in `trans_rvi.cpp`) — avoids an extra 20-line translation unit while remaining strictly extension-gated.
- `cbo.inval` / `cbo.clean` / `cbo.flush` / `cbo.zero` sit in `kPrivTable` (`InstGroup::PRIV`, translated in `trans_priv.cpp`) with `InstFormat::I` (extracts `rs1`; `rd` is masked to `0` by `mask = 0xFFF07FFF` so non-zero `rd` traps as `IllegalInstruction`).

---

### 3.4 IR Opcodes, Semantics, Verifier, Optimizer & Interpreter

Add 3 `IrOp`s in `src/ir/ir_op.hpp`:

1. `IrOp::CZERO_EQZ` (`has_dst = true, num_srcs = 2, pure = true`): `EvalIrAlu`: `(b == 0ULL) ? 0ULL : a`
2. `IrOp::CZERO_NEZ` (`has_dst = true, num_srcs = 2, pure = true`): `EvalIrAlu`: `(b != 0ULL) ? 0ULL : a`
3. `IrOp::CBO_ZERO` (`has_dst = false, num_srcs = 1, flags = kCanTrap | kGprBarrier | kSideEffect`):
   - `src1 = vaddr`, `guest_pc`, `insns_so_far`.
   - `IrBuilder::EmitCboZero(IrTemp addr)` mirrors `EmitGuestStore`.
   - `IrVerifier`: validates `dst == kInvalidTemp`, `src1` valid.
   - `IrOptimizer`: non-pure (never DCE'd or CSE'd); add `case IrOp::CBO_ZERO:` alongside `GUEST_LOAD` / `GUEST_STORE` in `CoalesceGprsAndInsertBarriers` so dirty GPR/FPR shadow writes are flushed to `CpuState` before `CBO_ZERO` (preserving precise mid-TB traps) while clean cached reads remain valid.
   - `IrPrinter`: prints `cbo.zero [tN]`.
   - `IrInterpreter`: computes `fault_pc = block.pcrel ? (cpu.pc_page_base + (inst.guest_pc & kPageMask)) : inst.guest_pc` (identical to `GUEST_LOAD` / `GUEST_STORE`); if `hooks.cbo_zero` is unset, raises `STORE_AMO_ACCESS_FAULT` with `tval = vaddr`; otherwise invokes `hooks.cbo_zero(cpu, vaddr, inst.insns_so_far, fault_pc)` and stops immediately if `cpu.trap_pending`. Wire `hooks.cbo_zero` in all three `IrRuntimeHooks` factories (`SharedIrRuntimeHooks()` in `src/machine/execution_engine.cpp`, `MakeRealIrHooks()` in `tests/diff/test_ir_vs_jit.cpp`, and `MakeRealIrHooks()` in `tests/unit/test_translator_tb.cpp`).

#### Frontend Translation
- **`czero.eqz` / `czero.nez`**: If `rd == 0`, no-op; else read `rs1`, `rs2`, emit `IrOp::CZERO_EQZ` / `IrOp::CZERO_NEZ`, write `rd`.
- **`cbo.zero`**:
  - Check `ctx.cboz_enabled`:
    - If `false`: emit `EmitTrapExit(ctx, ILLEGAL_INSTRUCTION, inst.raw_word, /*tval_is_pc=*/false)` and return `true` (ends TB cleanly).
    - If `true`: emit `builder.EmitCboZero(ReadReg(ctx, inst.rs1))` and continue TB (does NOT terminate TB, so `clear_page` loops stay in one chained TB!).
- **`cbo.clean` / `cbo.flush` / `cbo.inval`**:
  - Emit `CALL_HELPER` to `helpers.cbo_m` with `a0 = vaddr`, `a1 = PackCboMArg(cbo_op, insns_so_far)`, `a2 = guest_pc`, `a3 = raw_word` (used as `tval` if `menvcfg`/`senvcfg` raises `IllegalInstruction`).
  - Use existing `CallHelperEffect::PRESERVES_GPR` (no new `CallHelperEffect` enum value needed for infrequent `Zicbom`; mid-TB trap handled identically to other helpers).

---

### 3.5 Runtime Helpers & MMU CMO Operations

#### `RuntimeHelperTable` (`src/core/runtime_helpers.hpp`) & `IrRuntimeHooks` (`src/ir/ir_interpreter.hpp`)
- Add `HelperFn cbo_zero = nullptr;` (`HelperCboZero`) and `HelperFn cbo_m = nullptr;` (`HelperCboM`) to `RuntimeHelperTable` and register both in `MakeRuntimeHelperTable()`.
- Add `std::function<bool(CpuState&, Addr vaddr, uint16_t insns, Addr pc)> cbo_zero;` to `IrRuntimeHooks` (matching `guest_load` / `guest_store`).

#### `Mmu::CboZero` & `HelperCboZero(CpuState* cpu, uint64_t vaddr, uint64_t insns_so_far, uint64_t pc, uint64_t a3)`
- Re-checks `csrs.CanExecuteCboZero(cpu->priv)` defensively (only reachable via direct helper calls or hand-built IR, since normal translated TBs gate `cbo.zero` via `TbSpecFlags::cboz_enabled` with exact `inst.raw_word`); if false, raises `ILLEGAL_INSTRUCTION` with `tval = a3` (`0` when invoked from `MemSlowStub`).
- Inside `Mmu::CboZero(cpu, csrs, vaddr, paddr_out)`:
  1. Effective block base: `vaddr_base = vaddr & ~uint64_t{63}` (always within the same 4 KiB page as `vaddr`).
  2. Synchronize active `SoftTlb` bank (`SyncTlbContext`).
  3. Translate `vaddr_base` with `AccessType::STORE` (walks Sv39/Sv48/Sv57, enforces `W` permission, `U`/`SUM`/`MPRV`, commits atomic `A`/`D` update). On failure, replace `fault.tval` with `vaddr` (so `stval`/`mtval` matches the exact faulting operand `rs1`) and raise trap (`STORE_AMO_PAGE_FAULT` or `STORE_AMO_ACCESS_FAULT`).
  4. Resolve `uint8_t* ptr = bus_.DramHostPtr(paddr_base, 64)`:
     - If `ptr == nullptr` (MMIO or unmapped physical address): raise `STORE_AMO_ACCESS_FAULT` with `tval = vaddr` (per CMO spec §2.3, MMIO does not support `cbo.zero`).
  5. `std::memset(ptr, 0, 64);`
  6. Call `HandleStoreTlbAndSmc(vaddr_base, paddr_base, use_tlb)` (invalidates SMC code page via `on_code_page_write_` if `bus_.IsCodePage(paddr_base)`, or populates `SoftTlb` `write_tag` so subsequent `cbo.zero` instructions in the same 4 KiB page hit the JIT inline fast path!).
  7. Return `paddr_base` via `paddr_out`.
- Back in `HelperCboZero`: if `cpu->reservation_valid`, call `InvalidateReservationIfOverlap(*cpu, paddr_base, 64)`!

#### `Mmu::CheckCboM` & `HelperCboM(CpuState* cpu, uint64_t vaddr, uint64_t packed_op_insns, uint64_t pc, uint64_t raw_word)`
- Decode `CboMOp` (`CLEAN`, `FLUSH`, `INVAL`) and `insns_so_far` from `packed_op_insns`.
- Privilege gating:
  - `CLEAN` / `FLUSH`: if `!csrs.CanExecuteCboCleanFlush(cpu->priv)` → `RaiseTrap(ILLEGAL_INSTRUCTION, raw_word, pc, insns_so_far)`.
  - `INVAL`: `mode = csrs.EffectiveCboInvalMode(cpu->priv)`. If `mode == 0` → `RaiseTrap(ILLEGAL_INSTRUCTION, raw_word, pc, insns_so_far)`.
- Permission check (`Mmu::CheckCboM(cpu, csrs, vaddr, require_write)`):
  - `require_write = (op == INVAL && mode == 3)`.
  - Effective privilege via `ResolveEffectivePriv(cpu, csrs, AccessType::STORE)` (honors `MPRV`/`MPP`).
  - If Bare or M-mode: `paddr_base = vaddr & ~63ULL`; validate `bus_.IsPhysMapped(paddr_base, 64)` (raises `STORE_AMO_ACCESS_FAULT` with `tval = vaddr` if unmapped).
  - If paged (`Sv39`/`Sv48`/`Sv57`): walk page table with `debug_mode = false` permission checks:
    - Canonical VA, valid leaf PTE, `PTE.U`/`SUM`, superpage alignment, reserved bits.
    - If `require_write`: require `PTE.W == 1`.
    - Else (`CLEAN`/`FLUSH` or `INVAL` with `CBIE=01`): require `PTE.R == 1 || (mxr && PTE.X == 1) || PTE.W == 1`.
    - After translation succeeds, validate `bus_.IsPhysMapped(paddr_base, 64)` uniformly.
    - On any translation or permission failure: raise **`STORE_AMO_PAGE_FAULT`** (or **`STORE_AMO_ACCESS_FAULT`** on bad PTE read / unmapped PA) with `tval = vaddr`!
    - Note: per CMO spec §2.3, `cbo.clean`/`flush`/`inval` do not require `D` to be set and do not need to write back `D` (they may leave PTE `A`/`D` untouched).
  - On success: architectural no-op, return `0`.

---

### 3.6 Native JIT Lowering (`RegAlloc`, ARM64, `x86_64`)

#### `RegAlloc` & `TargetRegInfo`
- `src/jit/reg_alloc.cpp`: treat `IrOp::CBO_ZERO` alongside `GUEST_LOAD` / `GUEST_STORE` (`mem_slow_sites` when `target.preserve_caller_saved_in_mem_slow_stub`, else `call_sites`) so caller-saved registers live across `cbo.zero` are preserved cleanly on the cold `MemSlowStub` path without hurting fast-path register allocation!
- `src/jit/target_reg_info.hpp`: mark `IrOp::CZERO_EQZ` and `IrOp::CZERO_NEZ` with `tie_dst_to_src1 = true` on `x86_64` so `dst` coalesces into `src1`.

#### ARM64 Backend (`src/jit/arm64/`)
- **`CZERO_EQZ` / `CZERO_NEZ`** (`arm64_lower.cpp`):
  ```asm
  cmp   a2, #0
  csel  d, xzr, a1, eq   ; (ne for CZERO_NEZ)
  ```
- **`CBO_ZERO`** (`arm64_lower.cpp` + `arm64_stubs.cpp`):
  - `EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label)` (skips cross-page check when `inst.op == IrOp::CBO_ZERO`): checks `reservation_valid == 0`, checks `SoftTlb` `write_tag == (vaddr & ~0xFFF)`, returns `{vaddr_reg, x17 = host_addend}`.
  - Fast path (6 instructions):
    ```asm
    and   x16, vaddr_reg, #-64
    add   x16, x17, x16
    stp   xzr, xzr, [x16, #0]
    stp   xzr, xzr, [x16, #16]
    stp   xzr, xzr, [x16, #32]
    stp   xzr, xzr, [x16, #48]
    ```
  - Slow path (`MemSlowStub` in `arm64_stubs.cpp`): saves `live_mask`, passes `(x0=cpu, x1=vaddr, x2=insns_so_far, x3=guest_pc, x4=0)`, calls `ctx.helpers.cbo_zero` via `EmitHelperBlrAndTrapCheck`, restores `live_mask`, branches to `resume_label`.

#### `x86_64` Backend (`src/jit/x86_64/`)
- **`CZERO_EQZ` / `CZERO_NEZ`** (`x86_64_lower.cpp`):
  ```asm
  test  a2, a2
  mov   d, a1        ; omitted when d == a1 (preserves EFLAGS!)
  mov   r11d, 0      ; zero-extends r11 to 0 without clobbering EFLAGS!
  cmovz d, r11       ; (cmovnz for CZERO_NEZ)
  ```
- **`CBO_ZERO`** (`x86_64_lower.cpp` + `x86_64_stubs.cpp`):
  - `EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label)` (skips cross-page check when `inst.op == IrOp::CBO_ZERO` and computes `r11 = host_addend + (vaddr & ~63)` directly so `r11` points to the exact 64B-aligned guest block regardless of host DRAM alignment!).
  - Fast path (5 instructions, baseline SSE2):
    ```asm
    pxor   xmm0, xmm0
    movups [r11 + 0],  xmm0
    movups [r11 + 16], xmm0
    movups [r11 + 32], xmm0
    movups [r11 + 48], xmm0
    ```
  - Slow path (`MemSlowStub` in `x86_64_stubs.cpp`): saves `live_mask`, passes `(rdi=cpu, rsi=vaddr, rdx=insns_so_far, rcx=guest_pc, r8=0)`, calls `ctx.helpers.cbo_zero` via `EmitHelperCallAndTrapCheck`, restores `live_mask`, jumps to `resume_label`.

---

## 4. Verification Plan

1. **Unit Tests:**
   - `IsaConfigTest` / `FdtBootTest`: parse & FDT emit for `zicond`, `zicboz`, `zicbom`, `mmu-type = "riscv,sv57"`, `riscv,cboz-block-size = 64`, `riscv,cbom-block-size = 64`.
   - `MmuTlbTest`: 4-level `Sv48` (4 KiB, 2 MiB, 1 GiB, 512 GiB superpages, misaligned superpage fault, bit-47 non-canonical VA fault, hardware `A`/`D`), 5-level `Sv57` (including 256 TiB superpage & bit-56 non-canonical VA fault), `Sv39 ↔ Sv48 ↔ Sv57` mode switching, `MPRV == 1` fetch under `Sv48`/`Sv57`, and `Mmu::CboZero` / `Mmu::CheckCboM` (aligned masking, SMC code-page callback, MMIO access fault, read-only vs write-only `cbo.inval`/`flush`/`clean` fault rules).
   - `CsrTrapTest`: `satp` WARL acceptance for `Bare`/`Sv39`/`Sv48`/`Sv57` and rejection of reserved modes; `menvcfg` & `senvcfg` `CBZE`/`CBCFE`/`CBIE` WARL legalization (`0b10 → 0b00`), M/S/U privilege gating, and `TbSpecFlags::cboz_enabled` Bit 6 round-trip.
   - `DecoderTest` / `IrTest` / `TranslatorExtTest` / `RegAllocTest`: all 6 instructions decode/gate, `EvalIrAlu` for `CZERO_*`, `cbo.zero` trap vs `IrOp::CBO_ZERO` specialization, `CBO_ZERO` `mem_slow_live_caller_masks` in `RegAlloc`.
2. **IR vs JIT Diff Tests (`tests/diff/test_ir_vs_jit.cpp`):**
   - `Zicond` edge inputs, register aliasing (`rd == rs1`, `rd == rs2`, `rs1 == rs2`), and spilled operands.
   - `Zicboz` (`cbo.zero`): cold SoftTLB miss → warm inline SoftTLB hit (verifying exact 64B zeroing without touching surrounding bytes `[base-8, base)` or `[base+64, base+72)`), unaligned `rs1` inside cache block, spilled address + live caller-saved temps across slow path, code-page SMC invalidation, active LR/SC reservation invalidation, read-only page `STORE_AMO_PAGE_FAULT` (`tval == rs1`), and `menvcfg`/`senvcfg` `CBZE == 0` `IllegalInstruction` trap.
   - `Zicbom` (`cbo.clean`/`flush`/`inval`): M/S/U gating, `CBIE=01` vs `CBIE=11` on read-only page, execute-only page fault.
3. **Host Cross-Check & Full Regression Gate:**
   - `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -DPRISM_HOST_X86_64=1` on all `src/jit/x86_64/*.cpp` + `tests/diff/test_ir_vs_jit.cpp`.
   - `clang-format --dry-run --Werror`, Release + Debug + ASan+UBSan full CTest, `427/427` `riscv-tests`, Linux 6.12 `8/8` (verifying `/proc/cpuinfo` reports `mmu : sv57` or kernel-selected mode + `zicond_zicboz_zicbom`!), `xv6` SMP, and GDB stub tests.
   - Update `docs/QEMU_GAPS.md` and re-run `./scripts/bench-qemu.sh --runs 3`.
