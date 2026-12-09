# RISC-V ISA, Frontend Decoder Codegen, CSRs, PMP, Triggers & MMU

This document specifies `prism-rv`'s supported RV64 extensions, declarative instruction decoder code generation, static CSR bank, hardware PMP and `Sdtrig` engines, Sv39/Sv48/Sv57 MMU with `Svnapot` and `Svpbmt`, and the 4-bank `SoftTLB` / `AddressSpace` memory model.

---

## 1. Supported ISA Matrix & Floating-Point Semantics

### Implemented Extensions (`src/core/isa_config.{hpp,cpp}`)

`IsaConfig` defines 19 implemented `IsaExt` bits (`0..18`) plus one reserved unimplemented slot (`V = 19`, parsed so `Machine::Create` rejects it explicitly via `UnimplementedMask()`):

- **Single-letter standard:** `I`, `M`, `A`, `F`, `D`, `C` (`G` expands to `IMAFD + Zicsr + Zifencei`; `B` expands to `Zba + Zbb + Zbs` per ratified B v1.0, excluding `Zbc`).
- **Multi-letter `Z*`:** `Zicsr`, `Zifencei`, `Zicntr`, `Zba`, `Zbb`, `Zbc`, `Zbs`, `Zicond`, `Zicboz`, `Zicbom`.
- **Multi-letter `S*`:** `Sstc`, `Svnapot`, `Svpbmt`.
- **Default `--isa` profile:** `rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt`.
- **Validation & `misa`:** Requires `rv64` + `I` (or `G`); `D` requires `F` (Unprivileged Spec §12.1). `IalignMask()` returns `~1ULL` when `C` is enabled and `~3ULL` otherwise. `misa` reports `MXL = 2` (bits `[63:62]`), single-letter bits, `B` (bit 1) iff `Zba && Zbb && Zbs`, and privilege bits `S` (18) / `U` (20).
- **Single-source Devicetree formatting (`IsaConfig::FormatFdtIsa`):** Projects `kIsaExtTable[20]` in canonical RISC-V order into `/cpus/cpu@h` (`mmu-type = "riscv,sv57"`, `riscv,isa-base = "rv64i"`, `riscv,isa`, `riscv,isa-extensions` with `"b"` appended whenever `Zba && Zbb && Zbs`, and 64-byte `riscv,cboz-block-size` / `riscv,cbom-block-size`).

### RV64FD Floating-Point (`src/frontend/trans_{rvf,rvd}.cpp`, `src/runtime/fp_helpers.cpp`)

- **Coverage:** 30 RV64F + 32 RV64D + 4 RV64C FP (`C.FLD`, `C.FSD`, `C.FLDSP`, `C.FSDSP`) = **66 instructions**. `CpuState` stores `uint64_t fpr[32]` (`f0` is normal read/write) and `uint32_t fcsr` (`frm[7:5] | fflags[4:0]`).
- **Hybrid lowering:**
  - *Native IR* (zero helper calls in `FS == Dirty` steady state): FP loads/stores (`FLW`/`FLD`/`FSW`/`FSD`/`C.FLD*`/`C.FSD*`), integer/FP bit moves (`FMV.X.*`/`FMV.*.X`), and sign injections (`FSGNJ{,N,X}.{S,D}` with branchless 64-bit NaN-unboxing).
  - *C-ABI helpers* (`HelperFpArith`, `HelperFpFma`, `HelperFpCmp`, `HelperFpCvt`, `HelperFpMarkDirty`) marked `CallHelperEffect::PRESERVES_GPR` so `IrOptimizer` keeps GPR caches warm across FP calls.
- **Berkeley SoftFloat-3 + Hardfloat Fast Path:**
  - `berkeley-softfloat-riscv` (`3e-riscv.1`, local vcpkg overlay compiled with RISC-V `specialize.h` and `-DTHREAD_LOCAL=_Thread_local`) is linked `PRIVATE` to `prism_runtime` only (`softfloat.h` confined to `fp_helpers.cpp`).
  - Forces `softfloat_tininess_afterRounding` (Spec §11.2) and asserts 1:1 bit parity with `fcsr.fflags[4:0]`.
  - When effective `rm == RNE (0)` and sticky `fflags.NX` is already set, finite/normal `ADD`/`SUB`/`MUL`/`DIV`/`SQRT`/`FMA` run on the host FPU with bit-identical IEEE 754-2008 results, falling back to `[[gnu::noinline]]` SoftFloat tail-calls on edge cases.
- **Single-precision NaN-boxing (Spec §12.2):** All `.S` FPR writes set `[63:32] = 0xFFFF'FFFF`; `.S` arithmetic/compare/convert/sign-inject/classify reads verify `(raw >> 32) == 0xFFFF'FFFF` and substitute canonical 32-bit qNaN (`0x7FC0'0000U`) if unboxed. `FSW` and `FMV.X.W` read raw low 32 bits without checking NaN-boxing (`FMV.X.W` sign-extends bit 31). `FCVT.{W,WU}.{S,D}` sign-extend bit 31 to 64 bits (Spec §11.7).
- **`mstatus.FS` & Dynamic `frm` TB Specialization:**
  - `TbSpecFlags` packs 3-state `fs_state` (`0 = Off`, `1 = Initial/Clean`, `2 = Dirty`) and `frm_invalid` (`fcsr.frm >= 5`).
  - `fs_state == 0`, static `rm ∈ {5, 6}`, or `rm == 7 && frm_invalid` trap `ILLEGAL_INSTRUCTION` at **translate time**, guaranteeing SoftFloat helpers never trap at runtime.
  - In `fs_state == 1`, FPR-writing native ops emit `HelperFpMarkDirty` *after* potentially faulting `GUEST_LOAD`s (so faulting loads never dirty `FS`), flushing vaddr TB/JumpCache only (never `SoftTLB`) to enter zero-overhead `fs_state == 2`.

---

## 2. Declarative Frontend Decoder Codegen & RVC Expansion

### Single Source of Truth (`src/frontend/rv64_isa.def` + `scripts/gen_decoder.py`)

All **209** uncompressed 32-bit RV64 instructions are declared in `src/frontend/rv64_isa.def` using a 5-field schema (`<mnemonic> <32-bit MSB..LSB pattern> <InstGroup> <IsaExt> <InstFormat>`) across 8 `InstGroup`s (`RVI`: 52, `RVM`: 13, `RVA`: 22, `RVF`: 30, `RVD`: 32, `ZICSR`: 6, `PRIV`: 11, `RVB`: 43) and 15 `InstFormat`s (`R`, `R_RM`, `AMO`, `I`, `I_SHAMT6`, `R4`, `B`, `S`, `CSR`, `NONE`, `I_SHAMT5`, `U`, `J`, `FENCE`, `RS1_RS2`).

At build time (`CMakeLists.txt` target `prism_generate_isa` → `prism_isa_codegen`) and in CI (`--validate-only` + `tests/scripts/test_gen_decoder.py`), `scripts/gen_decoder.py` (Python 3 stdlib only) enforces six hard validations:
1. Syntax, mnemonic regex, and valid group/extension/format enums.
2. Exact 32-bit pattern length (`0`/`1`/`.` after stripping `_`).
3. 32-bit RISC-V major-opcode invariant (`(mask & 0x7F) == 0x7F`, `(match & 0x3) == 0x3`).
4. Global uniqueness of mnemonics, `RvOpcode` enumerators, and PascalCase test encoder names.
5. Format-vs-mask operand consistency across all 15 `InstFormat`s.
6. **Full $O(N^2)$ pairwise disjointness:** verifies `((a.match ^ b.match) & (a.mask & b.mask)) != 0` for every pair, printing a concrete witness word on conflict.

Using atomic `write_if_changed`, it generates three headers under `${CMAKE_CURRENT_BINARY_DIR}/generated/` (never committed to git):
- `frontend/rv64_opcodes_gen.hpp` (`RvOpcode`, `kRvOpcodeNames`, O(1) `constexpr RvOpcodeName`)
- `frontend/rv64_decode_table_gen.hpp` (`kAllDecodeEntries[209]`)
- `tests/rv64_asm_gen.hpp` (209 typed `constexpr uint32_t` encoders in `prism::test_asm`, wrapped by `tests/common/rv64_asm.hpp` alongside 16-bit RVC and low-level format helpers)

### Runtime Dispatch & 16-Bit RVC (`src/frontend/decode_table.cpp`, `rvc_decoder.{hpp,cpp}`)

- `constexpr MajorOpBuckets` partitions `kAllDecodeEntries` at compile time into **32 L1-contiguous buckets** indexed by `word[6:2]` in O(1), verified by `static_assert(kMajorOpBuckets.valid)`.
- `DecodeInstruction(raw_bytes, isa)` routes `(raw_bytes & 0x3) != 0x3` to `DecodeRvc` (when `IsaExt::C` is enabled) or `DecodeRv32`, then enforces `isa.Has(inst.ext)`.
- `rvc_decoder.cpp` remains intentionally hand-written because RVC requires non-zero immediate guards (`C.ADDI4SPN`, `C.ADDI16SP`, `C.LUI`), register-value disambiguation (`rd == x2` vs `x0` HINT vs reserved, `f0` legal in `C.FLDSP`), and Q2 `funct3 == 100` 5-way dispatch. It expands all Quadrants `0..2` into canonical `DecodedInst`s (`len = 2`, `is_compressed = true`).

---

## 3. Static `CsrBank`, `csr_change::*`, `PmpUnit` & `TriggerUnit`

### Static `.rodata` `CsrBank` (`src/core/csr.{hpp,cpp}`)

- All **62 built-in RV64 CSRs** (6 U, 12 S, 44 M) reside in one process-wide `constexpr std::array<StaticCsrEntry, 62> kBuiltinCsrTable` using plain function pointers, indexed by a `consteval`-validated 4 KiB `.rodata` `std::array<int8_t, 4096> kBuiltinCsrIndex`.
- Achieves **zero per-hart heap allocations** in production (`static_assert(sizeof(CsrBank) < 2048U)`). An optional `RegisterCsr(CsrDescriptor)` dynamic overlay (`custom_descriptors_`, empty by default) takes precedence at the same 12-bit address.
- `sstatus`, `sie`, and `sip` are live masked views over `mstatus`, `mie`, and `EffectiveMip() & mideleg`. `EffectiveMip()` dynamically ORs `STIP` (bit 5) when `Sstc && menvcfg.STCE && mtime >= stimecmp`, while `SoftwareMip()` exposes only the software latch so `CSRRS`/`CSRRC` RMW never latches external PLIC `SEIP` lines (Priv Spec §3.1.9).
- Architectural reads/writes enforce dynamic gates (`CanAccessFpCsr`, `CanAccessCounterCsr`, `CanAccessStimecmp`, `CanAccessSatp`); `DebugRead`/`DebugWriteWithChanges` bypass privilege/dynamic gates while still enforcing `IsImplementedForIsa()` and `read_only`.

### Pure Architectural `csr_change::*` & `ApplyCsrChanges`

Layer 0 `CsrBank::WriteWithChanges` returns a pure architectural bitmask (`namespace prism::csr_change`), decoupled from JIT/TLB internals:

| Bit | Architectural Domain | Triggering CSRs | Layer 2 `ApplyCsrChanges` Action (`src/runtime/runtime_helpers.cpp`) |
|---|---|---|---|
| `kAddressTranslation` | Paged translation schema | `satp`, `menvcfg.PBMTE` | Flush paged 3-bank SoftTLB, sync active bank, flush vaddr/JumpCache, exit slice |
| `kTranslationMode` | Effective data priv / `SUM` | `mstatus.{SUM,MPRV,MPP}` | O(1) active SoftTLB bank switch (0 flushes), exit slice |
| `kMxr` | Execute-as-read toggle | `mstatus.MXR` | Sync active SoftTLB bank (flushes affected paged bank only), exit slice |
| `kPmp` | Hardware PMP rules | `pmpcfg*`, `pmpaddr*` | Full 4-bank SoftTLB flush, sync active bank, flush vaddr/JumpCache, exit slice |
| `kTriggers` | `Sdtrig` triggers | `tdata1`, `tdata2` | Full 4-bank SoftTLB flush, flush vaddr/JumpCache, exit slice |
| `kExecMode` | TB specialization mode | `mstatus.FS`, `frm_invalid`, `{m,s}envcfg.CBZE` | Flush vaddr/JumpCache only (no SoftTLB flush), exit slice |
| `kInterruptOrTrapCtrl` | IRQ/trap control | `mie`/`mip`/`sie`/`sip`/`mideleg`/`stimecmp`/`STCE`/`MIE↑`/`SIE↑`/`TVM`/`TW`/`TSR` | Exit slice only (`cpu.exec_budget = 0`; clearing `MIE`/`SIE` 1→0 returns `kNone`) |

### `PmpUnit` (`src/core/pmp_unit.{hpp,cpp}`)

- **16 regions (`pmpcfg0`, `pmpcfg2`, `pmpaddr0..15`, `G = 0`, 4-byte granularity):** Supports `OFF` (`0x00`), `TOR` (`0x08`), `NA4` (`0x10`), and `NAPOT` (`0x18`, overflow-safe for `tz >= 54`). Enforces WPRI mask `0x9F`, base-PMP `R=0 && W=1` WARL clearing `W`, and `L`-bit locking (locking both `pmpcfg`/`pmpaddr[i]` and `pmpaddr[i-1]` when locked with `TOR`; enforced in M-mode and cleared only on hardware `Reset()`).
- **0-rule passthrough vs. default-deny:** Matches QEMU — when `active_count_ == 0`, S/U-mode bypasses PMP; once any entry has `A != OFF`, unmatched S/U accesses strictly fault while unmatched M-mode accesses pass.
- **Priority & partial overlap:** Lowest-index rule wins. Partial overlap across a PMP boundary fails for S/U-mode and for M-mode touching a locked rule; M-mode partially overlapping an unlocked rule recursively checks uncovered prefix/suffix against `idx + 1..15`.
- **O(1) disjoint `R|W|X` fast span:** `RebuildRules()` precomputes `[fast_rwx_start_, fast_rwx_end_]` inside a single `R|W|X` rule disjoint from all higher-priority rules, resolving 99.99%+ of Linux DRAM checks inline in O(1).
- **4 KiB SoftTLB uniformity gating & sub-page fallback:** `Mmu` installs a page in `SoftTLB` only when `CheckPmpPageUniform` succeeds. For sub-page `FETCH` boundaries, `ResolveTbFrontend` falls back to 1-instruction IR interpretation (`RunIrInterpBlock(..., 1U)`) without caching or chaining TBs.

### `TriggerUnit` (`src/core/trigger_unit.{hpp,cpp}`)

- **4 per-hart `mcontrol6` (`type = 6`) triggers:** `tselect` (`0x7A0`), `tdata1` (`0x7A1`), `tdata2` (`0x7A2`), `tdata3` (`0x7A3`, WARL `0`), `tinfo` (`0x7A4` = `0x0100'0040`). Supports `match = 0` (exact) and `match = 1` (NAPOT), `m`/`s`/`u` privilege bits, `execute`/`load`/`store`, `timing = 0`, `action = 0` (`ExceptionCode::BREAKPOINT`, cause 3), and `hit0` latching.
- **Cached per-privilege fast-skip masks:** `exec_priv_mask_`, `load_priv_mask_`, `store_priv_mask_` give O(1) skips when unarmed. `HasExecOnPage`/`HasDataOnPage` conservatively ignore `MIE`/`SIE` so toggling interrupts never flushes caches.
- **Re-entrancy suppression (Debug Spec §5.2.3):** Suppresses `action = 0` firing when `(cur_priv == M && mstatus.MIE == 0)` or `(cur_priv == S && medeleg[3] && mstatus.SIE == 0)`. Strictly isolated from host GDB watchpoints (`Z2`–`Z4`).

---

## 4. `Mmu` Decomposition, Sv39/Sv48/Sv57, `Svnapot`, `Svpbmt` & CMO

### 3-Class Decomposition (`src/mmu/`)

- **`PageTableWalker` (`page_table_walker.{hpp,cpp}`):** Parameterized by `WalkAccessPolicy` (`FETCH`, `LOAD`, `STORE`, `CBO_READ_OR_WRITE`, `CBO_WRITE`, `DEBUG`). Implements multi-level walks, `DecodeLeafPte`, atomic CAS `CommitAdUpdate`, `Translate`, and `CheckCboM`. Never mutates `CpuState` or `SoftTlb`.
- **`GuestMemoryInspector` (`guest_memory_inspector.{hpp,cpp}`):** Side-effect-free `TranslateDebug`, `DebugRead`, and two-pass atomic `DebugWrite` (with SMC `on_code_page_write_` notification) for GDB and tests. Inspects `cpu.priv` directly (ignoring `MPRV`), bypasses PTE/PMP permissions, never updates A/D bits, and reads MMIO via `PeekPhys`.
- **`Mmu` (`mmu.{hpp,cpp}`):** Composes `walker_` and `inspector_` (declared after `bus_`, `on_code_page_write_`, `smp_mode_`), managing 4-bank `SoftTlb` contexts, unaligned cross-page splitting, `CboZero`, watchpoint/trigger gating, and SMC hooks.

### Virtual Memory Modes (`satp.MODE` WARL)

| `satp.MODE` | Encoding | Levels | Canonical VA Check | Page & Superpage Sizes |
|---|---:|---:|---|---|
| `Bare` | `0` | — | Bypass (64-bit) | — |
| `Sv39` | `8` | 3 (`2→0`) | `[63:39] == [38]` | 4 KiB, 2 MiB, 1 GiB |
| `Sv48` | `9` | 4 (`3→0`) | `[63:48] == [47]` | + 512 GiB |
| `Sv57` | `10` | 5 (`4→0`) | `[63:57] == [56]` | + 256 TiB |

- **PTE validation & PMP:** Every 8-byte implicit PTE read checks S-mode PMP `R` (Access Fault on denial) and reads via `std::atomic_ref<uint64_t>` acquire. Validates `V`, `R=0&&W=1`, reserved non-leaf/leaf bits, superpage PPN alignment, `U`/`SUM`/`MXR`, and `MPRV`/`MPP` (`FETCH` always uses `cpu.priv` and forbids S-mode execution of `U` pages regardless of `SUM`).
- **`Svnapot` (64 KiB contiguous pages):** Leaf `PTE[63]` (`N = 1`) is legal iff `IsaExt::SVNAPOT && level == 0 && (ppn & 0xF) == 0b1000`. `Mmu` tracks `has_napot_tlb_entry_`; on `sfence.vma rs1 != 0`, `FlushTlbVaddr(vaddr)` flushes all **16** constituent 4 KiB slots of `vaddr & ~0xFFFF` whenever any NAPOT entry has been cached.
- **`Svpbmt`:** Leaf `PTE[62:61]` (`0 = PMA`, `1 = NC`, `2 = IO`, `3 = Reserved`) requires `IsaExt::SVPBMT && menvcfg.PBMTE == 1 && PBMT != 3` when non-zero; non-leaf non-zero PBMT always page-faults.
- **Hardware A/D CAS & cross-page store atomicity:** Final `[paddr, paddr + len)` PMP checks run *before* `CommitAdUpdate`. `CommitAdUpdate` checks S-mode PMP `W` on `pte_addr`, updates `A`/`D` via an atomic CAS loop (retrying the full walk if non-`A`/`D` bits changed concurrently), and emits a `seq_cst` fence before checking `IsCodePage(pte_addr)` in SMP mode. Cross-page `Mmu::Store` validates **both** `walk1` and `walk2` (including PMP + `IsPhysMapped` on both payloads and both PTEs) before committing either A/D bit or any payload byte — guaranteeing zero partial mutation on a page-2 fault (`tval == vaddr2`).
- **`Zicboz` & `Zicbom` (64-byte blocks):**
  - Privilege gating follows CMO Spec §2.4 via `menvcfg` / `senvcfg` (`CBZE`, `CBCFE`, `CBIE`).
  - `cbo.zero` uses `TbSpecFlags::cboz_enabled` + `IrOp::CBO_ZERO` (inline SoftTLB fast path + `HelperCboZero` / `Mmu::CboZero`, rejecting MMIO with `STORE_AMO_ACCESS_FAULT`, zeroing via 8× relaxed atomic 8-byte stores, and invalidating overlapping LR/SC reservations).
  - `cbo.{clean,flush,inval}` invoke `HelperCboM` → `PageTableWalker::CheckCboM` (pure permission/mapping check with `require_write = true` only for true `CBIE == 11` `cbo.inval`; never mutates memory, `SoftTLB`, or PTE `A`/`D`; reports `STORE_AMO_*_FAULT` with `tval = vaddr`).

---

## 5. 4-Bank `SoftTlb` & `AddressSpace`

### 4-Bank `SoftTlb` (`src/mmu/soft_tlb.{hpp,cpp}`)

- **Geometry:** 4 direct-mapped banks × 1,024 entries × 32 bytes = **128 KiB per hart**:
  - `TlbBank::USER = 0`, `SUPERVISOR = 1`, `SUPERVISOR_SUM = 2`, `MACHINE = 3`.
  - `TlbBank::MACHINE` is strictly isolated to `data_priv == MACHINE` so bare-mode S/U accesses never inherit M-mode entries bypassing PMP.
  - Per-bank `BankContext{satp, mxr, valid}` in `Mmu` and `dirty_[4]` flags in `SoftTlb` allow O(1) privilege switches and zero-work flushes of clean banks (`FlushSv39()` keeps `MACHINE` warm across `satp`/`sfence.vma`).
- **32-byte `SoftTlbEntry` ABI (`alignas(32)`):** `read_tag` (`+0`), `write_tag` (`+8`), `exec_tag` (`+16`), `host_addend` (`+24`). Invalid sentinel `kInvalidTlbTag = ~0ULL` (bit 0 = 1, impossible for any 4 KiB-aligned page). `host_addend = uintptr_t(page_host_ptr) - uintptr_t(page_vaddr)` (modulo $2^{64}$) resolves guest VA → host pointer in one addition even for high-half canonical kernel VAs.
- **SMP atomic `write_tag`:** `ClearWriteTagAtomic(vaddr)` and `InvalidateAllWriteTags()` update only `write_tag` via `std::atomic_ref<uint64_t>` (`release`), enabling wait-free remote Dekker SMC shootdowns without touching owner-private `read_tag`, `exec_tag`, `host_addend`, or `dirty_`.
- **Caching exclusions:** A page never receives a `write_tag` if `bus.IsCodePage(paddr)`, and never caches if `!CheckPmpPageUniform(...)` or if covered by an active `Sdtrig` data trigger or host GDB watchpoint.

### `AddressSpace` (`src/mmu/address_space.{hpp,cpp}`, `dram_atomic.hpp`)

- **`AlignedDramBuffer`:** Move-only 4 KiB-aligned DRAM backing allocated via `::operator new(size, std::align_val_t{kPageSize})` (preserving exact-size ASan redzones while remaining portable across macOS and Linux).
- **MMIO & relaxed-atomic DRAM access:** `RegisterMmio` enforces disjointness and maintains sorted regions for O(log M) `std::upper_bound` dispatch (`PeekPhys` delegates to side-effect-free `MmioDevice::Peek`). C++ DRAM accesses route through `DramLoadRelaxed` / `DramStoreRelaxed` (`std::atomic_ref` on aligned 1/2/4/8 B, byte-wise fallback on unaligned; compiled with `-fno-strict-aliasing`) for C++20/TSan soundness alongside concurrent atomic PTE/AMO/VirtIO/HTIF accesses.
- **Per-4-KiB-page atomic code-page bitmap (`code_page_harts_`):** `std::atomic<uint32_t>` per DRAM page:
  - Bits `0..30` (`kMaxHartBits = 31`): per-hart TB residency (`MarkCodePage` / `UnmarkCodePage` / `ClearAllCodePages`).
  - Bit `31` (`kSharedCodePageBit = 31`): reserved exclusively for `SharedTbStore` (`MarkSharedCodePage` / `UnmarkSharedCodePage` / `ClearAllSharedCodePages`), ensuring `IsCodePage()` never drops prematurely while a shared TB still spans the page.
