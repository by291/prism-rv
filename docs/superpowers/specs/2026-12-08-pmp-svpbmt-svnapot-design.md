# Hardware PMP, Svpbmt, and Svnapot Design

**Date:** 2026-12-08  
**Target:** `prism-rv` RV64GC+ Multi-Hart JIT Full-System Emulator (`main` branch)  
**Scope:** Real Physical Memory Protection (`PMP`) enforcement + `Svpbmt` + `Svnapot` (`Sdtrig` hardware debug triggers deferred to a separate follow-up batch).

---

## 1. Intent & Why

Today `prism-rv` boots OpenSBI + Linux 6.12 LTS in `Sv57` mode with `Zba`/`Zbb`/`Zbc`/`Zbs`/`Zicond`/`Zicboz`/`Zicbom`/`Zicntr`/`Sstc`, but three core RISC-V privileged/MMU capabilities remain incomplete:

1. **Physical Memory Protection (`PMP`):** `CsrBank` currently stores `pmpcfg0`, `pmpcfg2`, and `pmpaddr0..15` with `L`-bit write locking (`src/core/csr.cpp`), yet `Mmu` performs zero PMP permission checks. As a result, S/U-mode code could read/write/execute OpenSBI's locked M-mode firmware region (`0x8000'0000..0x8004'0000`), and PMP conformance tests cannot be validated.
2. **`Svpbmt` (Page-Based Memory Types):** `Mmu::WalkPagedCore` and `Mmu::CheckCboM` reject all PTE bits `[63:54]` as reserved. Supporting `menvcfg.PBMTE` (bit 62) and leaf `PTE[62:61]` (`PMA`/`NC`/`IO`, reserving `3`) enables Linux 6.12's `svpbmt` support and aligns PTE validation with RVA22/RVA23.
3. **`Svnapot` (NAPOT Translation Contiguity):** Supporting level-0 leaf `PTE[63]` (`N=1`) with `PPN[3:0] == 0b1000` (64 KiB contiguous mappings) and matching `sfence.vma` invalidation completes the standard RV64 MMU extensions alongside `Sv39`/`Sv48`/`Sv57`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Spec-accurate 16-region RV64 PMP enforcement (`G = 0`, 4-byte minimum granularity):**
  - Support all four address-matching modes (`OFF`, `TOR`, `NA4`, `NAPOT`), lowest-index priority, `R`/`W`/`X` checks, `L` lock enforcement for M-mode, `R=0 && W=1` WARL legalization in `pmpcfg*`, and partial-overlap rejection.
  - Enforce PMP across all architectural memory accesses: `Load`, `Store` (including cross-page atomicity), `Fetch`/`FetchNoTrap`, `HelperLr`/`HelperSc`/`HelperAmo`, `CboZero`/`CheckCboM`, and implicit page-table PTE reads and hardware `A`/`D` writes (checked at S-mode privilege).
  - Adopt **QEMU's 0-active-rule policy**: when all 16 PMP entries have `A == OFF` (`active_count == 0`), S/U-mode accesses are permitted (preserving direct bare-metal ELF and existing unit test ergonomics); as soon as `>= 1` entry is active (`A != OFF`), unmatched S/U-mode accesses strictly fail with Access Fault per RISC-V Privileged Spec §3.7.1.
  - Maintain **zero JIT hot-path overhead** for 4 KiB-aligned PMP regions (the OpenSBI/Linux/xv6 norm) while staying 100% byte-accurate for sub-page (`NA4` / sub-4 KiB `TOR`/`NAPOT`) PMP boundaries, including sub-page `FETCH` boundaries under both single-hart `JitExecutionEngine` and SMP `SharedJitExecutionEngine`.
- **`Svpbmt` extension (`IsaExt::SVPBMT`):**
  - Parse/format `svpbmt` in `IsaConfig` and advertise it in Devicetree (`riscv,isa` and `riscv,isa-extensions`).
  - Implement `menvcfg.PBMTE` (bit 62, WARL gated by `IsaExt::SVPBMT`) with TLB/vaddr invalidation on transitions.
  - Validate `PTE[62:61]` on leaf PTEs (`0=PMA`, `1=NC`, `2=IO` legal when `SVPBMT && menvcfg.PBMTE == 1`; `3` always Page Fault; non-leaf PTEs with non-zero `[62:61]` always Page Fault).
- **`Svnapot` extension (`IsaExt::SVNAPOT`):**
  - Parse/format `svnapot` in `IsaConfig` and advertise it in Devicetree.
  - Validate and translate level-0 leaf PTEs with `N == 1` (`PTE[63]`) and `PPN[3:0] == 0b1000` (64 KiB contiguous block); reject non-leaf, `level > 0`, or `PPN[3:0] != 0b1000` with Page Fault.
  - Invalidate all 16 constituent 4 KiB `SoftTlb` slots on `sfence.vma rs1 != 0` when a `Svnapot` translation may be cached.
- **Upgrade default `--isa`** to `rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt` and verify OpenSBI + Linux 6.12 LTS boots cleanly with `svpbmt` and `svnapot` enabled in `/proc/cpuinfo` and real OpenSBI PMP rules actively enforced.

### Non-Goals
- `Sdtrig` hardware debug triggers / GDB watchpoints (deferred to a separate batch).
- `Smepmp` (`mseccfg` / M-mode-only `R=0,W=1` encodings) — base RV64 PMP only (`pmpcfg0`/`pmpcfg2`, `pmpaddr0..15`).
- Emulating non-cacheable host memory reordering for `PBMT=NC`/`IO` (host DRAM is cache-coherent; `PBMT` values are validated architecturally just like QEMU TCG).
- `Svadu` / `Svvptc` / `PMP` beyond 16 regions (`pmpcfg4..15` / `pmpaddr16..63`).

### Anti-Goals
- Do **not** expand `SoftTlbEntry` beyond 32 bytes or add branches/range-checks to the ARM64 / `x86_64` JIT inline SoftTLB fast paths.
- Do **not** regress Linux 6.12 cold boot or `sha256` throughput.
- Do **not** break GDB memory inspection (`TranslateDebug`, `DebugRead`, `DebugWrite` must continue bypassing PMP and PTE permissions without mutating `A`/`D`).

---

## 3. Approaches Considered

### Approach 1: Precomputed `PmpState` + Page-Uniformity Gating on Existing 32-Byte `SoftTlb` (**Selected**)
- `CsrBank` stores a precomputed 16-entry `PmpState` (`[start, end]` inclusive ranges, `active_count`, `has_locked_rule`) rebuilt only on `pmpcfg*`/`pmpaddr*` writes or `Reset()`.
- `SoftTlb` keeps its exact 32-byte `SoftTlbEntry` layout and untouched ARM64/`x86_64` JIT inline fast paths. Before installing any 4 KiB page into `SoftTlb`, `Mmu` runs `CheckPmp(page_paddr, kPageSize, eff_priv, type)`:
  - If the entire 4 KiB page is uniformly permitted, install normally (zero hot-path overhead).
  - If a sub-page PMP boundary splits the 4 KiB page, skip `SoftTlb` installation so every access on that page routes through the C++ `Mmu` slow path with exact `[paddr, paddr + len - 1]` checking.
- `TlbBank::MACHINE` is strictly isolated to `data_priv == PrivMode::MACHINE` so S/U-mode bare (`satp.MODE == Bare`) accesses never hit cached M-mode entries and bypass PMP.
- For sub-page PMP boundaries on executable code pages, `JitExecutionEngine` and `SharedJitExecutionEngine` check `IsPmpPageUniform(phys_page, priv, FETCH)` on TB resolution miss and fall back to single-instruction `RunIrInterpBlock(..., max_insns=1)` without caching or chaining TBs on split pages.

### Approach 2: Extend `SoftTlbEntry` with Sub-Page PMP Bounds Checked Inline in JIT
- Add `[pmp_lo, pmp_hi]` metadata into `SoftTlbEntry` and emit range comparisons in both ARM64 and `x86_64` JIT inline load/store/cbo.zero paths.
- **Rejected:** breaks the 32-byte `SoftTlbEntry` (`lsl #5`) invariant, slows 99.99% of normal 4 KiB-aligned guest accesses, and duplicates PMP logic across both JIT backends for a corner case (sub-4 KiB PMP) that real OSes do not use on hot paths.

### Approach 3: Check PMP in C++ on Every Guest Memory Access (Disable SoftTLB When PMP Active)
- Bypass `SoftTlb` whenever `active_count > 0`.
- **Rejected:** OpenSBI always configures PMP before booting Linux; disabling `SoftTlb` when PMP is active would destroy JIT performance on Linux and xv6.

**Decision:** Approach 1 gives 100% architectural precision (including sub-page `NA4` data and 2-byte RVC fetch boundaries) with zero JIT hot-path cost on 4 KiB-aligned PMP regions, mirroring QEMU's `tlb_set_page_full` design.

---

## 4. Detailed Architecture & Contracts

### 4.1 `IsaConfig` & Devicetree (`src/core/isa_config.{hpp,cpp}`, `src/machine/machine.hpp`, `src/main.cpp`)
- Add `IsaExt::SVNAPOT = 17` and `IsaExt::SVPBMT = 18`, shifting reserved `IsaExt::V` to `19`.
- Add both to `IsaConfig::ImplementedMask()` and `kIsaExtTable` (at the `S*` tail in alphabetical order: `"sstc"`, `"svnapot"`, `"svpbmt"`).
- Update default ISA string in `MachineConfig::isa_str` and CLI `--isa` default to:
  `rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt`
- `FormatFdtIsa` automatically emits `svnapot` and `svpbmt` in both `riscv,isa` and `riscv,isa-extensions` without special cases in `fdt_builder.cpp`.

### 4.2 `CsrBank`: `menvcfg.PBMTE`, `pmpcfg*` WARL, `PmpState`, and `csr_effect::kFlushAllTlb` (`src/core/csr.{hpp,cpp}`)

#### New CSR Constants & Effects
- `csr::kMenvcfgPbmte = uint64_t{1} << 62;`
- `csr_effect::kFlushAllTlb = 1U << 5;` — flushes **all 4** `SoftTlb` banks (including `TlbBank::MACHINE`) and resets `Mmu`'s `bank_ctx_`. Included in `csr_effect::kContextChangedMask` (`kFlushSv39Tlb | kSyncTlb | kFlushVaddr | kFlushAllTlb`).
- Update `ApplyCsrWriteEffects` in `src/core/runtime_helpers.cpp`:
  - If `effects & csr_effect::kFlushAllTlb`: call `mmu->FlushAllTlb()` (or `tlb->FlushAll()` if `mmu == nullptr`).
  - Else if `effects & csr_effect::kFlushSv39Tlb`: call `mmu->FlushSv39Tlb()` (or `tlb->FlushSv39()`).

#### `menvcfg` Updates
- When `isa_.Has(IsaExt::SVPBMT)`, include `csr::kMenvcfgPbmte` in `menvcfg` writable mask.
- Dynamic `write_with_effects` for `menvcfg` (`diff = old ^ next`):
  - If `(diff & csr::kMenvcfgPbmte) != 0ULL`: include `kFlushSv39Tlb | kFlushVaddr | kExitSlice` (toggling `PBMTE` changes leaf PTE validity in S/U-mode).
  - If `(diff & (csr::kEnvcfgCbze | csr::kMenvcfgStce)) != 0ULL`: include `kFlushVaddr | kExitSlice`.
  - No-op writes return `csr_effect::kNone`.

#### `pmpcfg0` / `pmpcfg2` / `pmpaddr0..15` Updates
- **WARL legalization (`R=0 && W=1`):** In `WritePmpcfgRespectingLock`, for each unlocked byte in `val & 0x9F9F9F9F9F9F9F9FULL`, if `(byte & 0x03U) == 0x02U` (`R=0, W=1`), clear `W` (`byte &= ~0x02U`) per RISC-V Privileged Spec §3.7.1 (base PMP without Smepmp).
- **Precomputed `PmpState` inside `CsrBank`:**
  ```cpp
  struct PmpRule {
    uint64_t start = 0;      // Inclusive physical start byte.
    uint64_t end = 0;        // Inclusive physical end byte (`start <= end` when enabled).
    uint8_t cfg = 0;         // Raw legalized pmpcfg byte (`L`, `A[4:3]`, `X`, `W`, `R`).
    bool enabled = false;    // True iff `A != OFF` and non-empty (`TOR` with `start < end_excl`).
  };
  ```
  - `RebuildPmpRules()` recomputes `pmp_rules_[16]`, `pmp_active_count_` (count of entries with `A != OFF` — **important:** even an empty TOR entry with `A == TOR` and `start >= end_excl` counts as an active configured entry for the 0-rule vs >=1-rule distinction? **Builder call:** count entries where `(cfg & kPmpcfgAddrModeMask) != 0`, matching QEMU `pmp_get_num_rules()`!), and `pmp_has_locked_` (true iff any entry has `L == 1 && A != OFF`).
  - Address decoding per entry `i` (`0..15`, `pmpaddr` stores 54 bits `[55:2]`):
    - `OFF (0)`: `enabled = false`.
    - `TOR (1)`: `lo = (i == 0) ? 0ULL : (pmpaddr_[i - 1] << 2)`, `hi_excl = pmpaddr_[i] << 2`. If `lo < hi_excl`, `start = lo`, `end = hi_excl - 1`, `enabled = true`; else `enabled = false`.
    - `NA4 (2)`: `start = pmpaddr_[i] << 2`, `end = start + 3ULL`, `enabled = true`.
    - `NAPOT (3)`: let `a = pmpaddr_[i] & kPmpaddrMask`, `tz = std::countr_one(a)`.
      - If `tz >= 54`: `start = 0ULL`, `end = ~uint64_t{0}`, `enabled = true` (covers entire 56-bit+ physical address space without shift overflow).
      - Else (`0 <= tz <= 53`): `size = uint64_t{1} << (tz + 3)`, `low_mask = (uint64_t{1} << tz) - 1ULL`, `start = (a & ~low_mask) << 2`, `end = start + (size - 1ULL)`, `enabled = true`.
  - **Write effects for `pmpcfg0`, `pmpcfg2`, `pmpaddr0..15`:**
    - Use `.write_with_effects`: save `old` register value; apply lock-respecting write; if value actually changed, call `bank.RebuildPmpRules()` and return `csr_effect::kFlushAllTlb | csr_effect::kSyncTlb | csr_effect::kFlushVaddr | csr_effect::kExitSlice`. If locked or unchanged (no-op write), return `csr_effect::kNone`.
  - `CsrBank::Reset()` zeroes `pmpcfg0_`, `pmpcfg2_`, `pmpaddr_` and calls `RebuildPmpRules()`.

#### PMP Query API on `CsrBank`
Expose clean `uint8_t` permission mask constants (`kPmpR = 0x1`, `kPmpW = 0x2`, `kPmpX = 0x4`, `kPmpL = 0x80`) and two inline/fast methods on `CsrBank`:
- `bool HasActivePmp() const noexcept { return pmp_active_count_ != 0U; }`
- `bool CheckPmpRange(uint64_t paddr, uint64_t len, PrivMode priv, uint8_t req_perm, bool any_perm = false) const noexcept`:
  - `len == 0` -> `true`.
  - Fast path 1: if `pmp_active_count_ == 0U` -> `true` (Approach A: 0 configured rules = passthrough).
  - Fast path 2: if `priv == PrivMode::MACHINE && !pmp_has_locked_` -> `true` (M-mode unaffected when no locked rule exists).
  - Overflow guard: if `paddr > ~uint64_t{0} - (len - 1ULL)` -> `false`.
  - Let `req_start = paddr`, `req_end = paddr + (len - 1ULL)`.
  - Scan `i = 0 .. 15`:
    - Skip if `!rule.enabled`.
    - Check overlap: `if (rule.end < req_start || rule.start > req_end) continue;`
    - **Full containment** (`rule.start <= req_start && req_end <= rule.end`):
      - Lowest-numbered matching entry wins!
      - If `priv == PrivMode::MACHINE && (rule.cfg & kPmpL) == 0U`: return `true`.
      - If `any_perm`: return `(rule.cfg & req_perm) != 0U` (used by `cbo.clean`/`cbo.flush`/`CBIE=01 cbo.inval`, which pass `req_perm = kPmpR | kPmpW, any_perm = true`!).
      - Else: return `(rule.cfg & req_perm) == req_perm`.
    - **Partial overlap** (some bytes inside `rule`, some outside):
      - For S/U-mode: per RISC-V Priv Spec §3.7.1, partial match **always fails** -> return `false`.
      - For M-mode:
        - If `(rule.cfg & kPmpL) != 0U`: a locked entry partially overlaps the access -> return `false` (strict spec enforcement; also guarantees `CanCachePageInTlb` rejects split pages for M-mode when a locked rule cuts across a 4 KiB page!).
        - If `(rule.cfg & kPmpL) == 0U`: unlocked entry does not restrict M-mode; however, to guarantee a lower-priority locked entry behind the uncovered portion is still checked, continue scanning (or, more cleanly, check whether the uncovered sub-range(s) pass starting from `i + 1`! Since `len <= 4096` and at most 16 entries, a tiny recursive/iterative residual check on `[req_start, rule.start - 1]` and `[rule.end + 1, req_end]` starting at `i + 1` handles M-mode straddling an unlocked entry onto a locked entry with 100% precision and zero false positives or false negatives!).
  - No rule overlapped:
    - Return `priv == PrivMode::MACHINE` (M-mode defaults to allow; S/U-mode defaults to deny because `pmp_active_count_ > 0`).
- Convenience helper:
  - `bool CheckPmpPageUniform(uint64_t page_paddr, PrivMode priv, uint8_t req_perm) const noexcept` -> simply calls `CheckPmpRange(page_paddr & ~kPageMask, kPageSize, priv, req_perm, /*any_perm=*/false)`.
    - Because `CheckPmpRange` rejects partial overlaps (for S/U and locked M-mode), returning `true` on `[page_paddr, page_paddr + 4095]` proves **every single byte** in the 4 KiB page is permitted under `(priv, req_perm)` with no sub-page boundary inside the page!

### 4.3 `Mmu` & `SoftTlb` Integration (`src/mmu/mmu.{hpp,cpp}`, `src/mmu/soft_tlb.hpp`)

#### 1. `SoftTlb` Bank Isolation & Full Flush
- Update `Mmu::PrepareTlbBank`:
  - `TlbBank::MACHINE` is selected **only** when `data_priv == PrivMode::MACHINE`.
  - When `data_priv == PrivMode::USER` -> `TlbBank::USER` (for both `Bare` and paged `satp`).
  - When `data_priv == PrivMode::SUPERVISOR` -> `((sstatus & kSstatusSum) != 0 && mode != kSatpModeBare) ? TlbBank::SUPERVISOR_SUM : TlbBank::SUPERVISOR` (or simply `SUPERVISOR_SUM` whenever `SUM == 1`, keeping `BankContext{satp, mxr, valid}` so switching `Bare <-> Sv39/48/57` flushes only that bank automatically!).
- Update `Mmu::CanUseTlb`:
  - Bypass `SoftTlb` on `AccessType::FETCH` when `cpu.priv == PrivMode::MACHINE && data_priv != PrivMode::MACHINE && (mode != kSatpModeBare || csrs.HasActivePmp())`, because `cpu.tlb_ptr` tracks `MPP`'s data bank while M-mode fetch uses M-mode bare/PMP permissions.
- Add `Mmu::FlushAllTlb() noexcept`: calls `tlb_.FlushAll()`, resets all `bank_ctx_` entries (`valid = false`), and clears `has_napot_tlb_entry_ = false`.

#### 2. Unified PTE Validation & `Svpbmt` / `Svnapot` Translation Helper
Factor a shared private/internal helper `DecodeLeafAndValidatePte(...)` used by **both** `WalkPagedCore` and `CheckCboM` so PTE semantics can never diverge:
- On **every** PTE read in `WalkPagedCore` and `CheckCboM` (when `!debug_mode`):
  - Before calling `ReadPteAtomic(bus_, pte_addr, pte)`, check `csrs.CheckPmpRange(pte_addr, 8, PrivMode::SUPERVISOR, csr::kPmpR)`. If denied, return `AccessFaultFor(type, vaddr)` (or `STORE_AMO_ACCESS_FAULT` with `tval = vaddr` in `CheckCboM`)!
- On **invalid PTE / non-leaf PTE**:
  - `V == 0` or (`R == 0 && W == 1`): Page Fault.
  - Non-leaf (`R == 0 && X == 0`): ALL upper bits `[63:54]` MUST be 0 (neither `PBMT` nor `N` is permitted on non-leaf PTEs) and `level > 0`, else Page Fault.
- On **leaf PTE (`R == 1 || X == 1`)**:
  - Reserved bits `[60:54]` (`uint64_t{0x7F} << 54`) MUST be 0 -> else Page Fault.
  - **`Svpbmt` (`bits [62:61]`):**
    - `pbmt = (pte >> 61) & 0x3ULL`.
    - If `pbmt != 0ULL`: require `csrs.Isa().Has(IsaExt::SVPBMT) && (csrs.Menvcfg() & csr::kMenvcfgPbmte) != 0ULL && pbmt != 3ULL`; else Page Fault.
  - **`Svnapot` (`bit 63`):**
    - `napot = (pte & (uint64_t{1} << 63)) != 0ULL`.
    - If `napot`:
      - Require `csrs.Isa().Has(IsaExt::SVNAPOT) && level == 0 && (ppn & 0xFULL) == 0x8ULL`; else Page Fault.
      - Resolved physical address: `paddr = ((ppn & ~uint64_t{0xF}) << kPageShift) | (vaddr & 0xFFFFULL)`.
      - Mark `WalkResult::is_napot = true`.
    - Else:
      - Standard misaligned superpage check (`ppn & ((1ULL << (level * 9)) - 1) == 0`) and `paddr` computation.
- **Hardware `A`/`D` writeback (`CommitAdUpdate`):**
  - Before writing the updated PTE back to DRAM/bus (when `walk.needs_ad_write` is true), verify `csrs.CheckPmpRange(walk.pte_addr, 8, PrivMode::SUPERVISOR, csr::kPmpW)`. If denied, return `false` with `retry_walk = false` so caller raises `AccessFaultFor(type, vaddr)`!

#### 3. Final Physical Access PMP Checks & `SoftTlb` Gating
- Add optional `size_t access_len = 1` (default `1`) and optional `bool* is_napot_out = nullptr` (or internal helper) to `Mmu::Translate(cpu, csrs, vaddr, type, access_len)`:
  - Inside `Translate`: after `WalkPaged` succeeds, check `csrs.CheckPmpRange(walk.translate.paddr, access_len, eff_priv, PmpPermFor(type))` **before** `CommitAdUpdate(walk)`! If PMP denies, immediately return `TranslateResult{false, 0, AccessFaultFor(type, vaddr)}` (without mutating PTE `A`/`D` bits!).
  - Notice this automatically covers bare mode AND M-mode locked PMP entries too (because `WalkPaged` returns `paddr = vaddr` in Bare/M-mode, and then `Translate` checks PMP!).
- Call sites passing exact `access_len`:
  - `Mmu::ReadSinglePageSliceCore`: calls `Translate(cpu, csrs, vaddr, type, len)`. When installing into `SoftTlb`, installs ONLY if `csrs.CheckPmpPageUniform(res.paddr, eff_priv, PmpPermFor(type))` is true (and sets `has_napot_tlb_entry_ = true` if `is_napot`).
  - `Mmu::Store` (single-page): calls `Translate(cpu, csrs, vaddr, AccessType::STORE, size)`. Passes `can_install_tlb = use_tlb && csrs.CheckPmpPageUniform(res.paddr, eff_priv, csr::kPmpW)` to `HandleStoreTlbAndSmc` (note: SMC `on_code_page_write_` still fires even when `can_install_tlb == false`!).
  - `Mmu::Store` (cross-page): checks BOTH `CheckPmpRange(walk1.paddr, first_len, eff_priv, kPmpW)` and `CheckPmpRange(walk2.paddr, second_len, eff_priv, kPmpW)` **before** either `CommitAdUpdate` or payload writes, reporting `tval = vaddr` / `vaddr2` respectively, and passes per-page `can_install_tlb` to `HandleStoreTlbAndSmc`.
  - `Mmu::CboZero`: calls `Translate(cpu, csrs, vaddr_base, AccessType::STORE, csr::kCacheBlockSize)` (preserving `fault.tval = vaddr` on trap!), and gates `HandleStoreTlbAndSmc` with `CheckPmpPageUniform(res.paddr, eff_priv, csr::kPmpW)`.
  - `Mmu::CheckCboM`: checks PMP on the 64-byte block `[paddr, paddr + 64)` in **both** Bare/M-mode and paged mode:
    - If `require_write`: `csrs.CheckPmpRange(paddr, 64, eff_priv, csr::kPmpW, /*any_perm=*/false)`.
    - Else (`cbo.clean`/`cbo.flush`/`CBIE=01 cbo.inval`): `csrs.CheckPmpRange(paddr, 64, eff_priv, csr::kPmpR | csr::kPmpW, /*any_perm=*/true)` (per CMO Spec §2.3, clean/flush require either R or W!).
    - On failure, raises `STORE_AMO_ACCESS_FAULT` with `tval = vaddr`.
  - `HelperLr` / `HelperSc` / `HelperAmo` (`src/core/runtime_helpers.cpp`): pass `size` (4 or 8) to `env->mmu->Translate(*cpu, *env->csrs, vaddr, ..., size)`. Note: `HelperAmo` reads AND writes atomically — per RISC-V Priv Spec §3.7.1, AMO instructions require **both R and W** PMP permissions (`AccessType::STORE` checks `W`; for `HelperAmo` also verify `csrs.CheckPmpRange(tr.paddr, size, eff_priv, csr::kPmpR | csr::kPmpW)` — note that since `R=0,W=1` is already legalized out of `pmpcfg`, `W=1` implies `R=1` in base PMP, and explicitly checking `R | W` documents and enforces the spec invariant!).
  - `Mmu::TranslateDebug` / `DebugRead` / `DebugWrite`: keep `debug_mode = true` bypassing PMP and PTE permissions so GDB remains unaffected.

#### 4. `Svnapot` `sfence.vma` Invalidation (`src/core/runtime_helpers.cpp`, `src/mmu/mmu.{hpp,cpp}`)
- Track `bool has_napot_tlb_entry_ = false;` on `Mmu` (set whenever a `Svnapot` 64 KiB page is installed into `SoftTlb`; cleared on `FlushSv39Tlb()` and `FlushAllTlb()`).
- Add `Mmu::FlushTlbVaddr(uint64_t vaddr) noexcept`:
  - If `has_napot_tlb_entry_`: flush all 16 4 KiB slots of the containing 64 KiB block (`base = vaddr & ~0xFFFFULL`, `tlb_.FlushVaddr(base + k * kPageSize)` for `k = 0..15`).
  - Else: `tlb_.FlushVaddr(vaddr)` (1 slot, zero overhead when `Svnapot` isn't used).
- Update `HelperSfenceVma` (`rs1 != 0` branch) to call `env->mmu->FlushTlbVaddr(vaddr)` when `env->mmu != nullptr` (falling back to `env->tlb->FlushVaddr(vaddr)` in unit harnesses without `mmu`).

### 4.4 Sub-Page Executable PMP Protection in `ExecutionEngine` (`src/machine/execution_engine.cpp`)
- In both `JitExecutionEngine::ResolveTb` and `SharedJitExecutionEngine::ResolveTb`:
  - Pass `access_len = 2` to `hart.mmu.Translate(hart.cpu, hart.csrs, pc, AccessType::FETCH, 2)` (and `access_len = 2` for `pc + 2` on `0x...FFE` straddles).
  - Right after verifying `bus_.IsPhysMapped(tr.paddr, 2)`, check:
    ```cpp
    if (!hart.csrs.CheckPmpPageUniform(tr.paddr, hart.cpu.priv, csr::kPmpX)) {
      // A sub-page PMP boundary splits this 4 KiB code page. Execute a single
      // instruction via the IR interpreter (which checks exact 2-byte parcel
      // PMP permissions via `FetchNoTrap`) without caching or chaining TBs.
      RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U);
      return static_cast<CachedTb*>(nullptr);
    }
    ```
  - Also check `straddle_paddr2`: if a `0x...FFE` 32-bit instruction straddles into a second page where `!hart.csrs.CheckPmpPageUniform(*straddle_paddr2, hart.cpu.priv, csr::kPmpX)`, take the same single-instruction interpreter fallback!
  - Because `pmpcfg*`/`pmpaddr*` writes return `kFlushAllTlb | kSyncTlb | kFlushVaddr | kExitSlice`, any previously cached `vaddr`/JumpCache/cross-page chain is invalidated immediately, forcing re-entry into `ResolveTb` where both full-page `X=0` and newly sub-page-split `X` pages are caught immediately on the next instruction (even across harts in `SharedJitExecutionEngine`).

---

## 5. Verification Plan

1. **Unit Tests (`tests/unit/`):**
   - `test_core.cpp`: `IsaConfig::Parse` & `FormatFdtIsa` with `svpbmt` and `svnapot` + updated default ISA string.
   - `test_fdt_boot.cpp`: DTB contains `svpbmt` and `svnapot` in `riscv,isa` and `riscv,isa-extensions`.
   - `test_csr_trap.cpp`:
     - `pmpcfg*` `R=0,W=1` WARL legalization (`0x02 -> 0x00`), `L`-bit locking, write effects (`kFlushAllTlb | kSyncTlb | kFlushVaddr | kExitSlice` on change, `kNone` on locked/no-op write).
     - `menvcfg.PBMTE` gating by `IsaExt::SVPBMT`, `kFlushSv39Tlb | kFlushVaddr | kExitSlice` on toggle, `kNone` on no-op.
     - `CsrBank::CheckPmpRange`: 0-rule passthrough, `OFF`/`TOR`/`NA4`/`NAPOT` (including 8B, 4 KiB, full-space `all-1s` NAPOT, empty `TOR` with `addr[i-1] >= addr[i]`), lowest-index priority, M-mode unlocked allow vs locked enforce, M-mode straddling unlocked-onto-locked region, partial-overlap denial, and `CheckPmpPageUniform`.
   - `test_mmu_tlb.cpp`:
     - PMP enforcement on `Load`/`Store`/`Fetch`/`FetchNoTrap`, cross-page store atomicity when page 2 fails PMP, implicit PTE read & `A`/`D` write PMP failures (Access Fault, not Page Fault), `CboZero` & `CheckCboM` (`R|W` vs `W`) PMP failures, M-mode `TlbBank::MACHINE` isolation from S/U-mode `Bare`, sub-page `NA4` PMP skipping `SoftTlb` installation while 4 KiB-aligned PMP installs normally, and `TranslateDebug`/`DebugRead`/`DebugWrite` bypassing PMP.
     - `Svpbmt`: `PBMT = 0/1/2` pass when `SVPBMT && menvcfg.PBMTE == 1`, `PBMT = 3` Page Fault, `PBMT != 0` Page Fault when `PBMTE == 0` or `SVPBMT` disabled, non-leaf `PBMT != 0` Page Fault, and `CheckCboM` parity.
     - `Svnapot`: level-0 leaf `N=1, PPN[3:0]=0b1000` maps all 16 × 4 KiB sub-pages cleanly, `N=1` rejected on non-leaf / level>0 / `PPN[3:0] != 0b1000` / `SVNAPOT` disabled, `sfence.vma rs1` invalidates all 16 4 KiB slots of the 64 KiB NAPOT block, and `CheckCboM` parity.
2. **IR vs JIT Diff Tests (`tests/diff/test_ir_vs_jit.cpp`):**
   - End-to-end execution parity across `IrInterpreter` and JIT for:
     - Locked M-mode PMP trap, S/U-mode PMP load/store/fetch/AMO/cbo.zero traps, sub-page `NA4` data & executable PMP boundaries (including mid-page `csrw pmpcfg0` revoking execute permission on the next instruction!), and `Svpbmt`/`Svnapot` paged accesses.
3. **Full Regression & System Suites:**
   - Release / Debug / ASan+UBSan CTest (all unit + diff + socket tests).
   - `riscv-tests` (427/427 PASS).
   - Linux 6.12 LTS boot tests (all 8 tests, verifying OpenSBI PMP rules active AND `/proc/cpuinfo` contains `svpbmt` and `svnapot`).
   - `xv6` SMP (`test_xv6_smp.py`) and GDB stub (`test_gdb_stub.py`).
   - `./scripts/bench-qemu.sh --runs 3` regression check confirming zero hot-path regression.

---

## 6. Left to Builder
- Exact internal helper names and private struct placement inside `csr.hpp`/`csr.cpp` and `mmu.cpp`.
- Grouping commits cleanly by subsystem (`isa`/`csr` -> `mmu` -> `engine`/helpers -> tests & docs).
