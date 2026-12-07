# RV64 Bitmanip (`Zba` / `Zbb` / `Zbc` / `Zbs`) & Native ARM64/`x86_64` JIT Design

**Date:** 2026-12-07
**Status:** Approved
**Scope:** End-to-end support for all 43 ratified RV64 Bitmanip instructions (`Zba`, `Zbb`, `Zbc`, `Zbs` + standard single-letter `B` shorthand) across `IsaConfig`, Devicetree, decoder, flat IR, optimizer, IR interpreter, and native ARM64 & `x86_64` JIT backends, upgrading the default `--isa` profile to `rv64gc_zba_zbb_zbc_zbs_zicntr_sstc`.

---

## 1. Intent & Why

Modern RISC-V toolchains (RVA22/RVA23 profiles, GCC/LLVM `-march=rv64gcb`) and upstream Linux 6.12 (`arch/riscv/kernel/cpufeature.c`) probe and patch Bitmanip instructions (`Zba`, `Zbb`, `Zbc`, `Zbs`) at boot time for hot routines such as `strlen`, `strcmp`, `bswap`, `fls`/`ffs`, `hweight`, array address scaling, and CRC/polynomial hashing.

Today `prism-rv` ships `rv64gc_zicntr_sstc` with `IsaExt::ZBB` reserved as an unimplemented placeholder (`Machine::Create` rejects it). Adding full `Zba`/`Zbb`/`Zbc`/`Zbs` support with native ARM64 and `x86_64` lowering:
- Closes the Bitmanip ISA gap in `docs/QEMU_GAPS.md` and aligns our default CPU profile with QEMU `virt` (`rv64`).
- Unlocks upstream Linux 6.12 `Zbb` runtime alternatives automatically via `IsaConfig::FormatFdtIsa()`.
- Adds shifted-add fusion (`ADD(SHL(x, 1..3), y)` → ARM64 `add ..., lsl #k` / `x86_64` `lea [y + x*scale]`) that also accelerates ordinary RV64I address arithmetic.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Complete Ratified RV64 Bitmanip Coverage (43 instructions):**
  - `Zba` (8): `add.uw`, `sh1add`, `sh1add.uw`, `sh2add`, `sh2add.uw`, `sh3add`, `sh3add.uw`, `slli.uw`.
  - `Zbb` (24): `andn`, `orn`, `xnor`, `clz`, `clzw`, `ctz`, `ctzw`, `cpop`, `cpopw`, `max`, `maxu`, `min`, `minu`, `sext.b`, `sext.h`, `zext.h`, `rol`, `rolw`, `ror`, `rori`, `roriw`, `rorw`, `orc.b`, `rev8`.
  - `Zbc` (3): `clmul`, `clmulh`, `clmulr`.
  - `Zbs` (8): `bclr`, `bclri`, `bext`, `bexti`, `binv`, `binvi`, `bset`, `bseti`.
- **Strict Per-Extension Gating & `B` Shorthand:**
  - Each sub-extension (`Zba`, `Zbb`, `Zbc`, `Zbs`) is independently toggleable via `--isa`; instructions belonging to a disabled sub-extension trap cleanly with `IllegalInstruction`.
  - Support ratified single-letter `B` shorthand (`B = Zba + Zbb + Zbs`, NOT `Zbc`), setting `misa.B` (bit 1) whenever `Zba && Zbb && Zbs` are all enabled.
  - Upgrade default `--isa` to `rv64gc_zba_zbb_zbc_zbs_zicntr_sstc` while preserving `--isa rv64gc_zicntr_sstc` for strict baseline testing.
- **Native ARM64 & `x86_64` JIT Lowering (Zero `CALL_HELPER` Overhead):**
  - Lower every Bitmanip operation natively in both JIT backends with full `IrOptimizer` constant folding and zero `kGprBarrier` side effects.
  - Runtime-probe optional host CPU features via `asmjit::CpuInfo::host().features()` (ARM64 `kPMULL`; `x86_64` `kBMI`, `kLZCNT`, `kPOPCNT`, `kPCLMULQDQ`) with deterministic pure-integer inline fallbacks on baseline hosts.
- **Exact IR-vs-JIT Parity:** Every one of the 43 instructions must pass bit-identical differential testing against `IrInterpreter` across edge cases (`0`, `-1`, `INT64_MIN/MAX`, `INT32_MIN/MAX`, shift counts `0/31/32/63/64`, `rd == rs1`, `rd == rs2`, `rs1 == rs2`, `rd == x0`, spilled operands) and boot Linux 6.12 cleanly with kernel `Zbb` alternatives enabled.

### Non-Goals
- RV32-only Bitmanip encodings (`zext.h` under `0x33`, `rev8` with `imm12 = 0x698`). `prism-rv` is RV64-only; RV32-specific encodings must remain illegal instructions.
- `Zbkb`, `Zbkc`, `Zbkx` (scalar crypto bitmanip subsets) or `Zicond` (can be added cleanly in a small follow-up).
- Compressed `Zcb` 16-bit instructions (separate extension).

### Anti-Goals
- **No Unconditional Optional Host Instructions:** Never emit `x86_64` `lzcnt`/`tzcnt`/`popcnt`/`andn`/`pclmulqdq` or ARM64 `pmull` without checking runtime host feature flags, so binaries never raise `SIGILL` on older CPUs.
- **No Divergent Semantics:** Never duplicate Bitmanip semantics between `IrOptimizer` and `IrInterpreter`; all pure ALU evaluation must live in `EvalIrAlu` in `src/ir/ir_op.hpp`.
- **No `CALL_HELPER` for Pure Bitmanip Ops:** Keep all Bitmanip IR ops pure (`kBinaryAlu` / `kUnaryAlu`) so register allocation keeps guest GPRs live across them.

---

## 3. Hard Constraints & Codebase Facts

Verified directly in this repository:
1. **Declarative Major-Opcode Bucket Decoder (`src/frontend/decode_table.{hpp,cpp}`):** `BuildMajorOpBuckets()` validates `(mask & 0x7F) == 0x7F && (match & 0x3) == 0x3` at compile time and partitions all `DecodeEntry` rows into 32 L1-contiguous buckets. Adding `kRvbTable` requires only appending one `constexpr` array and `InstGroup::RVB`.
2. **Unified `IrOp` Metadata (`src/ir/ir_op.hpp`):** `kIrOpTable` drives verifier, printer, DCE, constant folding, and register-allocator table sizing (`static_cast<size_t>(IrOp::COUNT)`).
3. **`x86_64` Shift/Rotate `RCX` Clobber Protocol (`src/jit/target_reg_info.hpp`, `src/jit/reg_alloc.cpp`):** Variable shifts require count in `CL` (`RCX`) with `clobber_mask = (1ULL << kRcx)` and `fixed_src2 = kRcx`, automatically skipped by `IsShiftOp()` in `reg_alloc.cpp` when `src2` is an elided constant. Variable `ROL`/`ROR`/`ROL_W`/`ROR_W` share this exact hardware constraint and MUST be registered in both `MakeX86_64TargetRegInfo()` and `IsShiftOp()`.
4. **Free Scratch SIMD Registers:** Neither `Arm64Backend` nor `X86_64Backend` pins live guest values in SIMD/FP registers (guest FPRs live in `CpuState::fpr[]`). Caller-saved `v0`/`v1` (ARM64) and `xmm0`/`xmm1` (`x86_64`) are 100% available as scratch registers for `CPOP`/`CPOP_W` (`cnt` + `addv`) and `CLMUL*` (`pmull` / `pclmulqdq`).
5. **AsmJit Host Feature Probing:** Installed `asmjit` exposes `asmjit::CpuInfo::host().features().has(...)` with `asmjit::CpuFeatures::ARM::kPMULL` and `asmjit::CpuFeatures::X86::{kBMI, kLZCNT, kPOPCNT, kPCLMULQDQ}`, plus native emitters `a.pmull(...)` and `a.pclmulqdq(...)`.

---

## 4. Approaches Considered

| Approach | Description | Trade-offs |
|---|---|---|
| **Approach B1 — Compact Native IR + Frontend Composition + Runtime Feature Probing (Selected)** | Compose `Zba` & `Zbs` in `trans_rvb.cpp` from existing/new IR ops + add shifted-add fusion (`ADD(SHL(x, 1..3), y)`) in ARM64/`x86_64` folding; add 21 compact native `IrOp`s for `Zbb` + `Zbc` (`ANDN`/`ORN`/`XNOR`, `CLZ`/`CTZ`/`CPOP` 64/32, `MIN`/`MAX` signed/unsigned, `ROL`/`ROR` 64/32, `SEXT8`/`SEXT16`/`ZEXT16`, `REV8`/`ORC_B`, `CLMUL`/`CLMUL_H`/`CLMUL_R`); lower all natively on ARM64 & `x86_64` with runtime feature probing and inline scalar fallback. | Optimal 1–6 instruction native codegen for every Bitmanip op; zero `CALL_HELPER` register-pressure penalty; shifted-add fusion also speeds up RV64I; automatic constant folding & IR-vs-JIT differential verification. |
| **Approach B2 — Helper-Heavy Minimal IR** | Lower `Zba`/`Zbs`/rotates/min-max natively, but dispatch `clz`/`ctz`/`cpop`/`orc.b`/`rev8`/`clmul*` via `CALL_HELPER`. | Fewer backend emitter lines, but pays C-ABI spill/call overhead on hot Linux `Zbb` alternatives (`strlen`, `bswap`, `fls`, `hweight`). |

**Decision:** Selected **Approach B1**.

---

## 5. Detailed Design

### 5.1 `IsaConfig`, `misa.B`, Default `--isa`, & Devicetree (`src/core/isa_config.{hpp,cpp}`)

1. **Extend `IsaExt` enum:** Add `ZBA`, `ZBC`, `ZBS` alongside existing `ZBB` (keeping `V` as the remaining reserved unimplemented extension).
2. **`kIsaExtTable` canonical order:** Place `{ZBA, "zba"}`, `{ZBB, "zbb"}`, `{ZBC, "zbc"}`, `{ZBS, "zbs"}` after `ZICNTR` and before `SSTC`. Existing `rv64gc_zicntr_zbb_sstc` formatting stays identical.
3. **`ImplementedMask()`:** Add `ZBA | ZBB | ZBC | ZBS` (only `V` remains unimplemented).
4. **Standard `B` Shorthand & `misa.B`:**
   - In `EnableSingleLetterExt(cfg, 'b')`: enable `ZBA`, `ZBB`, and `ZBS` (matching ratified RISC-V `B` v1.0; does NOT enable `ZBC`).
   - In `IsaConfig::MisaValue()`: set bit `'B'` (`1ULL << 1`) whenever `Has(ZBA) && Has(ZBB) && Has(ZBS)`.
   - In `IsaConfig::FormatFdtIsa()`: emit `_zba_zbb_zbc_zbs` in `riscv,isa` and `"zba"`, `"zbb"`, `"zbc"`, `"zbs"` in `riscv,isa-extensions` (and append `"b"` to `extensions` when `Has(ZBA) && Has(ZBB) && Has(ZBS)` so Linux 6.12 detects both `B` and individual `Zb*` caps).
5. **Default `--isa`:** Update `MachineConfig::isa_str` (`src/machine/machine.hpp`) and CLI `--isa` default (`src/main.cpp`) to `"rv64gc_zba_zbb_zbc_zbs_zicntr_sstc"`. Update existing unit tests that explicitly asserted `ZBB` was unimplemented or checked default `cfg.isa_str`.

### 5.2 Decoder Table (`src/frontend/decoded_inst.hpp`, `src/frontend/decode_table.{hpp,cpp}`)

Add `InstGroup::RVB`, 43 `RvOpcode` enumerators, and `kRvbTable` (`std::array<DecodeEntry, 43>`) appended to `kExtensionTables`:

| Ext | Mnemonic | `mask` | `match` | `InstFormat` | Notes |
|---|---|---|---|---|---|
| `Zba` | `ADD_UW` | `0xFE00707F` | `0x0800003B` | `R` | `zext32(rs1) + rs2` |
| `Zba` | `SH1ADD` | `0xFE00707F` | `0x20002033` | `R` | `(rs1 << 1) + rs2` |
| `Zba` | `SH1ADD_UW` | `0xFE00707F` | `0x2000203B` | `R` | `(zext32(rs1) << 1) + rs2` |
| `Zba` | `SH2ADD` | `0xFE00707F` | `0x20004033` | `R` | `(rs1 << 2) + rs2` |
| `Zba` | `SH2ADD_UW` | `0xFE00707F` | `0x2000403B` | `R` | `(zext32(rs1) << 2) + rs2` |
| `Zba` | `SH3ADD` | `0xFE00707F` | `0x20006033` | `R` | `(rs1 << 3) + rs2` |
| `Zba` | `SH3ADD_UW` | `0xFE00707F` | `0x2000603B` | `R` | `(zext32(rs1) << 3) + rs2` |
| `Zba` | `SLLI_UW` | `0xFC00707F` | `0x0800101B` | `I_SHAMT6` | `zext32(rs1) << shamt[5:0]` |
| `Zbb` | `ANDN` | `0xFE00707F` | `0x40007033` | `R` | `rs1 & ~rs2` |
| `Zbb` | `ORN` | `0xFE00707F` | `0x40006033` | `R` | `rs1 \| ~rs2` |
| `Zbb` | `XNOR` | `0xFE00707F` | `0x40004033` | `R` | `~(rs1 ^ rs2)` |
| `Zbb` | `CLZ` | `0xFFF0707F` | `0x60001013` | `R` | 64-bit leading zeros (`0 -> 64`) |
| `Zbb` | `CTZ` | `0xFFF0707F` | `0x60101013` | `R` | 64-bit trailing zeros (`0 -> 64`) |
| `Zbb` | `CPOP` | `0xFFF0707F` | `0x60201013` | `R` | 64-bit popcount (`0..64`) |
| `Zbb` | `CLZW` | `0xFFF0707F` | `0x6000101B` | `R` | 32-bit leading zeros (`0 -> 32`) |
| `Zbb` | `CTZW` | `0xFFF0707F` | `0x6010101B` | `R` | 32-bit trailing zeros (`0 -> 32`) |
| `Zbb` | `CPOPW` | `0xFFF0707F` | `0x6020101B` | `R` | 32-bit popcount (`0..32`) |
| `Zbb` | `MIN` | `0xFE00707F` | `0x0A004033` | `R` | Signed 64-bit min |
| `Zbb` | `MINU` | `0xFE00707F` | `0x0A005033` | `R` | Unsigned 64-bit min |
| `Zbb` | `MAX` | `0xFE00707F` | `0x0A006033` | `R` | Signed 64-bit max |
| `Zbb` | `MAXU` | `0xFE00707F` | `0x0A007033` | `R` | Unsigned 64-bit max |
| `Zbb` | `SEXT_B` | `0xFFF0707F` | `0x60401013` | `R` | Sign-extend low 8 bits |
| `Zbb` | `SEXT_H` | `0xFFF0707F` | `0x60501013` | `R` | Sign-extend low 16 bits |
| `Zbb` | `ZEXT_H` | `0xFFF0707F` | `0x0800403B` | `R` | RV64 zero-extend low 16 bits (`OP-32`) |
| `Zbb` | `ROL` | `0xFE00707F` | `0x60001033` | `R` | 64-bit rotate left by `rs2 & 63` |
| `Zbb` | `ROR` | `0xFE00707F` | `0x60005033` | `R` | 64-bit rotate right by `rs2 & 63` |
| `Zbb` | `RORI` | `0xFC00707F` | `0x60005013` | `I_SHAMT6` | 64-bit rotate right by `shamt[5:0]` |
| `Zbb` | `ROLW` | `0xFE00707F` | `0x6000103B` | `R` | 32-bit rotate left, `sext32` |
| `Zbb` | `RORW` | `0xFE00707F` | `0x6000503B` | `R` | 32-bit rotate right, `sext32` |
| `Zbb` | `RORIW` | `0xFE00707F` | `0x6000501B` | `I_SHAMT5` | 32-bit rotate right by `shamt[4:0]`, `sext32` |
| `Zbb` | `ORC_B` | `0xFFF0707F` | `0x28705013` | `R` | Per-byte `b ? 0xFF : 0x00` |
| `Zbb` | `REV8` | `0xFFF0707F` | `0x6B805013` | `R` | RV64 64-bit byte-reverse (`imm12 = 0x6B8`) |
| `Zbc` | `CLMUL` | `0xFE00707F` | `0x0A001033` | `R` | Low 64 bits of 128-bit carry-less product |
| `Zbc` | `CLMULR` | `0xFE00707F` | `0x0A002033` | `R` | Bits `[126:63]` of carry-less product |
| `Zbc` | `CLMULH` | `0xFE00707F` | `0x0A003033` | `R` | High 64 bits of carry-less product |
| `Zbs` | `BSET` | `0xFE00707F` | `0x28001033` | `R` | `rs1 \| (1ULL << (rs2 & 63))` |
| `Zbs` | `BSETI` | `0xFC00707F` | `0x28001013` | `I_SHAMT6` | `rs1 \| (1ULL << shamt)` |
| `Zbs` | `BCLR` | `0xFE00707F` | `0x48001033` | `R` | `rs1 & ~(1ULL << (rs2 & 63))` |
| `Zbs` | `BCLRI` | `0xFC00707F` | `0x48001013` | `I_SHAMT6` | `rs1 & ~(1ULL << shamt)` |
| `Zbs` | `BINV` | `0xFE00707F` | `0x68001033` | `R` | `rs1 ^ (1ULL << (rs2 & 63))` |
| `Zbs` | `BINVI` | `0xFC00707F` | `0x68001013` | `I_SHAMT6` | `rs1 ^ (1ULL << shamt)` |
| `Zbs` | `BEXT` | `0xFE00707F` | `0x48005033` | `R` | `(rs1 >> (rs2 & 63)) & 1` |
| `Zbs` | `BEXTI` | `0xFC00707F` | `0x48005013` | `I_SHAMT6` | `(rs1 >> shamt) & 1` |

All 43 entries are 100% disjoint from existing `kRviTable`..`kPrivTable` entries.

### 5.3 Flat IR Extensions (`src/ir/ir_op.hpp`)

Add **25 pure ALU `IrOp`s** (with `kIrOpTable` descriptors and exact `EvalIrAlu` constexpr reference semantics, automatically covering `IrVerifier`, `IrPrinter`, `IrOptimizer` constant folding + DCE, and `IrInterpreter`):

- **Binary ALU (`kBinaryAlu`, 14 ops):**
  - `ANDN` (`a & ~b`), `ORN` (`a | ~b`), `XNOR` (`~(a ^ b)`)
  - `MIN` (signed), `MIN_U` (unsigned), `MAX` (signed), `MAX_U` (unsigned)
  - `ROL` (`std::rotl(a, b & 63)`), `ROR` (`std::rotr(a, b & 63)`)
  - `ROL_W` (`sext32(std::rotl(uint32(a), b & 31))`, flag `kSext32`), `ROR_W` (`sext32(std::rotr(uint32(a), b & 31))`, flag `kSext32`)
  - `CLMUL`, `CLMUL_H`, `CLMUL_R` (exact 64-bit carry-less product loop in `EvalIrAlu`: `CLMUL` = low 64, `CLMUL_H` = high 64, `CLMUL_R` = bits `[126:63]`)
- **Unary ALU (`kUnaryAlu`, 11 ops):**
  - `SEXT8` (`int64(int8(a))`), `SEXT16` (`int64(int16(a))`), `ZEXT16` (`uint64(uint16(a))`)
  - `CLZ` (`std::countl_zero(a)`), `CLZ_W` (`std::countl_zero(uint32(a))`, flag `kSext32`)
  - `CTZ` (`std::countr_zero(a)`), `CTZ_W` (`std::countr_zero(uint32(a))`, flag `kSext32`)
  - `CPOP` (`std::popcount(a)`), `CPOP_W` (`std::popcount(uint32(a))`, flag `kSext32`)
  - `REV8` (`byteswap64(a)`), `ORC_B` (per-byte `byte ? 0xFF : 0x00`)

*(Note: 14 binary + 11 unary = 25 new `IrOp` entries — all pure `kBinaryAlu`/`kUnaryAlu`, zero side effects, zero barriers.)*

### 5.4 Frontend Translator (`src/frontend/trans_rvb.cpp`)

New modular translator `TranslateRvb(TransContext& ctx, const DecodedInst& inst)` wired into `translator.cpp` under `InstGroup::RVB`:
- **`rd == 0` early return:** Since all 43 Bitmanip ops are pure side-effect-free integer instructions, `rd == 0` immediately returns `TransStatus::Continue` (emitting zero IR!).
- **`Zba` composition:**
  - `ADD_UW`: `ADD(ZEXT32(rs1), rs2)`
  - `SH{1,2,3}ADD`: `ADD(SHL(rs1, Const(1/2/3)), rs2)`
  - `SH{1,2,3}ADD_UW`: `ADD(SHL(ZEXT32(rs1), Const(1/2/3)), rs2)`
  - `SLLI_UW`: `SHL(ZEXT32(rs1), Const(shamt))`
- **`Zbs` composition:**
  - `BSETI` / `BCLRI` / `BINVI`: `OR(rs1, Const(1ULL << shamt))`, `AND(rs1, Const(~(1ULL << shamt)))`, `XOR(rs1, Const(1ULL << shamt))` — note that every single-bit mask `1ULL << k` and its complement `~(1ULL << k)` is natively ARM64 logical-immediate encodable (`IsArm64LogicalImm64 == true`!) AND lowers to 1 single ARM64 `orr`/`and`/`eor` instruction!
  - `BEXTI`: `AND(SHR_U(rs1, Const(shamt)), Const(1ULL))`
  - `BSET` / `BCLR` / `BINV`: `mask = SHL(Const(1ULL), rs2)`, then `OR(rs1, mask)` / `ANDN(rs1, mask)` / `XOR(rs1, mask)`
  - `BEXT`: `AND(SHR_U(rs1, rs2), Const(1ULL))`
- **`Zbb` & `Zbc`:** Direct 1-to-1 emission of the native IR ops (`RORI`/`RORIW` emit `ROR`/`ROR_W` with `Const(shamt)`).

### 5.5 ARM64 JIT Backend (`src/jit/arm64/`)

1. **Folding (`arm64_folding.cpp`):**
   - Immediate folding for `ROR` and `ROR_W` (`src2` constant → `ror d, a1, #imm` / `ror d.w, a1.w, #imm; sxtw d, d.w`), and `ROL`/`ROL_W` (`src2` constant → `ror d, a1, #(64-imm)&63`!).
   - **Shifted-Add Fusion (`ADD(SHL(x, 1..3), y)`):** When an `ADD` consumes a single-use `SHL(x, const k)` with `k ∈ {1, 2, 3}` (and `SHL` is not a branch target), elide the `SHL` temp and lower `ADD` directly as `add d, y, x, lsl #k` (1 instruction for `sh1add`/`sh2add`/`sh3add` AND RV64I scaled indexing!).
2. **Native Lowering (`arm64_lower.cpp`):**
   - `ANDN` / `ORN` / `XNOR`: `bic d, a1, a2` / `orn d, a1, a2` / `eon d, a1, a2` (1 insn each!).
   - `SEXT8` / `SEXT16` / `ZEXT16`: `sxtb d, a1.w()` / `sxth d, a1.w()` / `uxth d.w(), a1.w()` (1 insn each!).
   - `MIN` / `MIN_U` / `MAX` / `MAX_U`: `cmp a1, a2; csel d, a1, a2, kLT/kLO/kGT/kHI` (2 insns!).
   - `CLZ` / `CLZ_W`: `clz d, a1` / `clz d.w(), a1.w()` (1 insn — zero-extended 0..32 is already sign-extended!).
   - `CTZ` / `CTZ_W`: `rbit d, a1; clz d, d` / `rbit d.w(), a1.w(); clz d.w(), d.w()` (2 insns!).
   - `CPOP` / `CPOP_W`: `fmov d0, a1` (or `fmov s0, a1.w()` zero-extending high bits); `cnt v0.b8(), v0.b8(); addv b0, v0.b8(); umov d.w(), v0.b(0)` (4 insns, 100% baseline ARMv8-A NEON!).
   - `REV8`: `rev d, a1` (1 insn!).
   - `ORC_B`: SWAR branchless 6-instruction ARM64 sequence (or NEON `fmov d0, a1; cmtst v0.b8(), v0.b8(), v0.b8(); fmov d, d0` — **ONLY 3 INSTRUCTIONS!!** Wait: verify NEON `cmtst`! For each byte `b`, `cmtst(b, b)` tests `(b & b) != 0` → `0xFF` if `b != 0`, `0x00` if `b == 0`!! **3 instructions total (`fmov` + `cmtst.8b` + `fmov`)** and 100% baseline ARMv8-A NEON!).
   - `ROR` / `ROR_W`: `ror d, a1, a2` (or `#imm`) / `ror d.w(), a1.w(), a2.w(); sxtw d, d.w()`.
   - `ROL` / `ROL_W`: `neg tmp, a2; ror d, a1, tmp` / `neg tmp.w(), a2.w(); ror d.w(), a1.w(), tmp.w(); sxtw d, d.w()` (2–3 insns; constant rotates fold to 1 `ror #imm`!).
   - `CLMUL` / `CLMUL_H` / `CLMUL_R`:
     - Cache `const bool has_pmull = asmjit::CpuInfo::host().features().has(asmjit::CpuFeatures::ARM::kPMULL);` in `Arm64Backend`.
     - Fast path (`has_pmull`): `fmov d0, a1; fmov d1, a2; pmull v0.q1(), v0.d1(), v1.d1()` + `umov` (+ `extr d, hi, lo, 63` for `CLMUL_R`).
     - Fallback (`!has_pmull`): compact inline 64-iteration shift-xor loop using scratch regs `x16`, `x17`, `x28` (and mark `early_clobber_dst` on `CLMUL*` so `d` never aliases `a1`/`a2`).

### 5.6 `x86_64` JIT Backend (`src/jit/x86_64/`, `src/jit/target_reg_info.hpp`, `src/jit/reg_alloc.cpp`)

1. **Register Allocator & Constraints:**
   - Add `ROL`, `ROR`, `ROL_W`, `ROR_W` to `MakeX86_64TargetRegInfo()` (`tie_dst_to_src1 = true`, `fixed_src2 = kRcx`, `clobber_mask = 1ULL << kRcx`) and to `IsShiftOp()` in `src/jit/reg_alloc.cpp`.
   - Add `ANDN`, `ORN`, `XNOR`, `MIN`, `MIN_U`, `MAX`, `MAX_U` to `tie_dst_to_src1 = true` in `MakeX86_64TargetRegInfo()`.
   - Add `CLMUL`, `CLMUL_H`, `CLMUL_R` with `early_clobber_dst = true` so scalar fallback / `shrd` never clobbers live inputs.
2. **Folding (`x86_64_folding.cpp`):**
   - Immediate folding for `ROL`, `ROR`, `ROL_W`, `ROR_W` (`src2` constant → `rol/ror reg, imm8`, skipping `RCX` clobber!).
   - **Shifted-Add Fusion (`ADD(SHL(x, 1..3), y)`):** Elide single-use `SHL(x, 1/2/3)` and emit `lea d, [y + x*{2,4,8}]` (1 instruction for `sh1add`/`sh2add`/`sh3add`!).
3. **Host Feature Detection & Native Lowering (`x86_64_lower.cpp`):**
   - Cache host features once in `X86_64Backend` (with optional override in `X86_64BackendConfig` so unit tests can test BOTH native and baseline fallback paths on any x86_64 CI runner!):
     - `has_bmi1` (`kBMI`), `has_lzcnt` (`kLZCNT`), `has_popcnt` (`kPOPCNT`), `has_pclmulqdq` (`kPCLMULQDQ`).
   - `ANDN`: `has_bmi1` → `andn d, a2, a1` (note x86 `andn dst, src1, src2` computes `~src1 & src2`!); fallback → `mov tmp, a2; not tmp; and d, tmp`.
   - `ORN` / `XNOR`: `mov tmp, a2; not tmp; or d, tmp` / `xor d, a2; not d`.
   - `SEXT8` / `SEXT16` / `ZEXT16`: `movsx d, a1.r8Lo()` / `movsx d, a1.r16()` / `movzx d.r32(), a1.r16()`.
   - `MIN` / `MIN_U` / `MAX` / `MAX_U`: alias-safe `mov d, a1; cmp d, a2; cmovg/cmova/cmovl/cmovb d, a2` (handle `d == a2 && d != a1` cleanly via scratch `r10`).
   - `CLZ` / `CLZ_W`: `has_lzcnt` → `lzcnt d, a1` / `lzcnt d.r32(), a1.r32()`; fallback → branchless `bsr d, a1; mov r11, 127/63; cmovz d, r11; xor d, 63/31` (`127 ^ 63 == 64`, `63 ^ 31 == 32`, preserving `bsr`'s `ZF` until `cmovz`!).
   - `CTZ` / `CTZ_W`: `has_bmi1` (`tzcnt` is BMI1!) → `tzcnt d, a1` / `tzcnt d.r32(), a1.r32()`; fallback → `bsf d, a1; mov r11, 64/32; cmovz d, r11`.
   - `CPOP` / `CPOP_W`: `has_popcnt` → `popcnt d, a1` / `popcnt d.r32(), a1.r32()`; fallback → branchless SWAR 64-bit popcount using only `d`/`r10`/`r11` (with `mov d.r32(), a1.r32()` zero-extension for `CPOP_W`).
   - `REV8`: `mov d, a1; bswap d`.
   - `ORC_B`: SSE2 (100% baseline AMD64!) 5-instruction sequence: `movq xmm0, a1; pxor xmm1, xmm1; pcmpeqb xmm0, xmm1; pcmpeqb xmm1, xmm1; pxor xmm0, xmm1; movq d, xmm0` (`pcmpeqb(x, 0)` produces `0xFF` for zero bytes and `0x00` for non-zero bytes, then `pxor` with all-1s inverts it to `0x00` / `0xFF`!).
   - `ROL` / `ROR` / `ROL_W` / `ROR_W`: reuse variable/immediate shift helpers (`rol`/`ror` + `movsxd d, d.r32()` for `*_W`).
   - `CLMUL` / `CLMUL_H` / `CLMUL_R`: `has_pclmulqdq` → `movq xmm0, a1; movq xmm1, a2; pclmulqdq xmm0, xmm1, 0` + `movq` / `psrldq 8; movq` / `shrd d, tmp, 63`; fallback → counterless inline shift-xor loop using only `d` (`early_clobber_dst`), `r10`, `r11` (works even when both `a1` and `a2` are spilled!).

---

## 6. Verification Plan

1. **Unit Tests:**
   - `tests/unit/test_core.cpp`: verify `ZBA`/`ZBB`/`ZBC`/`ZBS`, `B` shorthand (`rv64gcb`), `misa.B` bit 1 rule (set iff `Zba && Zbb && Zbs`), `UnimplementedMask()` (only `V` remaining), and `FormatFdtIsa()`.
   - `tests/unit/test_decoder.cpp`: verify all 43 Bitmanip encodings decode to exact `RvOpcode`/`IsaExt`/`InstFormat`, RV32-only encodings (`0x08004033` / `0x69805013`) remain `ILLEGAL`, and per-extension disabling traps cleanly.
   - `tests/unit/test_ir.cpp` & `tests/unit/test_translators.cpp`: verify IR verifier, printer, constant folding (`EvalIrAlu`), and `trans_rvb` composition + `rd == x0` elision.
   - `tests/diff/test_ir_vs_jit.cpp`: comprehensive IR-vs-JIT differential test executing all 43 Bitmanip instructions (plus shifted-add fusion, spilled operands, `rd == rs1`, `rd == rs2`, `rs1 == rs2`, `clmul*` fallback path via config override, and boundary inputs `0`, `-1`, `INT64_MIN/MAX`, `INT32_MIN/MAX`, shift counts `0/31/32/63/64`).
2. **Full Regression & Linux Bring-Up Gate:**
   - `clang-format --dry-run --Werror`, zero warnings across Release (`default`), Debug (`debug`), and ASan+UBSan (`asan-ubsan`).
   - Full CTest (all 3 presets), `427/427 riscv-tests`, `8/8 test_linux_boot.py` (verifying Linux 6.12 boots cleanly with default `rv64gc_zba_zbb_zbc_zbs_zicntr_sstc` and logs `zba`/`zbb`/`zbc`/`zbs` in `/proc/cpuinfo` or DTB!), `test_xv6_smp.py`, and `test_gdb_stub.py`.
3. **Update `docs/QEMU_GAPS.md`:** Check off `Bit-manipulation extensions: Zba / Zbb / Zbc / Zbs`.

---

## 7. Items Left to the Builder

- Exact placement of `AddShifted` fusion fields inside `Arm64FoldingPlan` and `X86_64FoldingPlan` (preserving zero heap allocations per compile via scratch vectors).
- Optional `X86_64BackendConfig` / `Arm64BackendConfig` boolean overrides (`force_scalar_clmul`, etc.) to deterministically exercise both hardware-accelerated and scalar-fallback lowering in unit/diff tests on CI hosts.
