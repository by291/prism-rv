# Architectural `Sdtrig` Debug Triggers & GDB Hardware Watchpoints Design

**Date:** 2026-12-08  
**Status:** Draft (Pending User Approval)  
**Target:** `prism-rv` (`--smp 1..8`, JIT on ARM64 / `x86_64` & Reference IR Interpreter)

---

## 1. Intent & Motivation

With multi-hart All-Stop GDB debugging (`--smp > 1`) complete, two closely related debugging capabilities remain open in `docs/QEMU_GAPS.md`:

1. **GDB data watchpoints (`Z2` write, `Z3` read, `Z4` access):** `GdbStub` currently supports only instruction breakpoints (`Z0`/`Z1`) and returns `""` (unsupported) for `Z2`/`Z3`/`Z4`, so `watch`, `rwatch`, and `awatch` in `riscv64-elf-gdb` fall back to slow single-step software watchpoints or fail.
2. **RISC-V `Sdtrig` Debug Triggers (`tselect`, `tdata1` `mcontrol6`, `tdata2`, `tdata3`, `tinfo`):** `CsrBank` currently exposes zero-trigger stubs (`tdata1 == 0`), so guest OSes, firmware, and architectural tests cannot arm hardware instruction or data triggers.

Both features rely on the same underlying mechanism: **zero-overhead page-granular `SoftTlb` gating** combined with **precise pre-access slow-path interception**. Implementing them together closes both gaps cleanly while keeping the JIT hot path untouched for normal pages.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Host GDB Watchpoints (`Z2`/`Z3`/`Z4`, `z2`/`z3`/`z4`):**
  - Support write (`Z2`), read (`Z3`), and access (`Z4`) watchpoints with arbitrary byte lengths (`kind`), arbitrary count, and byte-range overlap matching across `[addr, addr + len)`.
  - Enforce across all harts under both `--smp 1` and `--smp > 1`, and across both JIT (`JitExecutionEngine`, `SharedJitExecutionEngine`) and `IrInterpExecutionEngine`.
  - Stop **before** the watched memory access commits (matching GNU GDB RISC-V's `have_nonsteppable_watchpoint == 1`), report `T05watch:<hex>;thread:<tid>;` / `T05rwatch:<hex>;thread:<tid>;` / `T05awatch:<hex>;thread:<tid>;`, preserve `lr`/`sc` reservations across GDB watchpoint stops, and support safe single-step/continue resume for both GNU GDB (which removes `z2` before stepping) and raw RSP clients (which may step/continue with `Z2` still inserted).
  - Clean up all watchpoints and flush `SoftTlb` on all harts on `D` detach, `k` kill, and abrupt client disconnect strictly inside `SmpCoordinator::RunAtSafepoint`.
- **Architectural `Sdtrig` Debug Triggers (per-hart):**
  - Implement 4 hardware triggers per hart (`kNumTriggers = 4`) via `tselect` (`0x7A0`), `tdata1` (`0x7A1`, `mcontrol6` `type = 6`), `tdata2` (`0x7A2`), `tdata3` (`0x7A3`, WARL `0`), and `tinfo` (`0x7A4`, `0x01000040` = version 1, `mcontrol6` supported).
  - Support `mcontrol6` address matching (`select = 0`, `timing = 0`, `action = 0` Breakpoint Exception `cause = 3`, `dmode = 0`, `match = 0` exact address and `match = 1` NAPOT range, `m`/`s`/`u` privilege filtering, `execute`/`load`/`store`, and optional `hit0` latching/clearing).
  - Honor `mstatus.MPRV`/`MPP` effective privilege for `load`/`store` triggers and `cpu.priv` for `execute` triggers.
  - Cover all memory operations identically across JIT and IR: `LOAD`/`STORE` (including cross-page unaligned), `LR`, `SC`, `AMO` (both read & write), and `Zicboz` `cbo.zero` (64-byte block).
- **Zero Performance Regression:**
  - Zero changes to `CpuState` layout or ARM64/`x86_64` JIT codegen.
  - Unwatched 4 KiB pages stay 100% on the existing inline `SoftTlb` JIT fast path.

### Non-Goals
- Hardware Debug Mode (`dmode = 1`, `action = 1`, `dcsr`/`dpc`/`dscratch*`).
- Data-value triggers (`select = 1`), after-execution timing (`timing = 1`), chained triggers (`chain = 1`), context-ID triggers (`tdata3` `textra64`), `icount`/`itrigger`/`etrigger` trigger types (`type = 3/4/5`), and Hypervisor `vs`/`vu` filtering.
- Physical-address GDB watchpoints (GDB RSP watchpoints are virtual addresses in the active address space, matching QEMU `target/riscv` and existing `Z0`/`Z1` breakpoints).

### Anti-Goals
- Do NOT share the 4 guest `Sdtrig` CSR slots with host GDB `Z1`–`Z4` packets (guest OS writes to `tselect`/`tdata1` must never clobber GDB watchpoints, and GDB watchpoints must not be artificially capped at 4 slots or NAPOT alignment).
- Do NOT add locks or atomic operations on the JIT fast path.
- Do NOT modify `CpuState` field offsets or JIT emitter code.

---

## 3. Approaches Considered

### Approach 1 (Selected): Separate Host GDB Watchpoints + Per-Hart Guest `Sdtrig`, Sharing One Zero-Overhead Page-Gating & Slow-Path Interception Layer
- **Host GDB watchpoints** live in `MachineGdbAdapter` (read-only across all harts while running; mutated strictly inside `SmpCoordinator::RunAtSafepoint`), matching QEMU `target/riscv`'s separation between host debugger watchpoints and guest `Sdtrig` triggers.
- **Guest `Sdtrig` triggers** live per-hart in `CsrBank` (4 `mcontrol6` slots), with cached per-privilege active masks (`active_exec_mask_`, `active_load_mask_`, `active_store_mask_`).
- **Shared interception:** `Mmu` skips `SoftTlb` `read_tag`/`write_tag` installation on any 4 KiB page covered by an active watchpoint or `Sdtrig` data trigger; the existing `HelperLoadSlow` / `HelperStoreSlow` / `HelperLr` / `HelperSc` / `HelperAmo` / `HelperCboZero` slow paths check watchpoints and `Sdtrig` triggers before committing memory accesses and reuse the existing `cpu->trap_pending` mid-TB abort path.
- **Trade-off:** ~4 clean subsystem commits; closes both GDB hardware watchpoints and `Sdtrig` in `docs/QEMU_GAPS.md` with zero JIT backend churn.

### Approach 2 (Rejected): Host GDB Watchpoints Only (`Sdtrig` Remains 0-Trigger Stub)
- Smaller scope (~2 commits), but leaves `Sdtrig` unchecked in `docs/QEMU_GAPS.md` and omits guest hardware trigger support.

### Rejected Alternative: Backing GDB `Z1`–`Z4` Directly onto Guest `Sdtrig` Slots
- Breaks isolation between guest OS `Sdtrig` usage and external GDB sessions, imposes a hard 4-trigger limit and NAPOT-only range restriction on GDB, and diverges from QEMU `target/riscv`.

---

## 4. Detailed Architecture

### 4.1 `Sdtrig` CSRs & Matching Semantics (`src/core/csr.{hpp,cpp}`)

#### CSR Map
All five trigger CSRs are M-mode (`min_priv = PrivMode::MACHINE`):

| Address | Name | Access | Behavior |
|---|---|---|---|
| `0x7A0` | `tselect` | RW (WARL) | Selects trigger index `0..kNumTriggers-1` (`kNumTriggers = 4`). Reset to `0`. Writes with `val < kNumTriggers` update `tselect_`; writes `>= kNumTriggers` are ignored (WARL keeps previous valid value, so standard probe loops `0, 1, 2, 3, 4` read `tselect != 4` and discover 4 triggers). |
| `0x7A1` | `tdata1` | RW (WARL) | `mcontrol6` (`type = 6`) for `triggers_[tselect_]`. Reset value: `6ULL << 60` (all enable bits `0` = disabled). |
| `0x7A2` | `tdata2` | RW | 64-bit match address or NAPOT encoding for `triggers_[tselect_]`. Reset to `0`. |
| `0x7A3` | `tdata3` | RW (WARL) | Hardwired `0` (no `textra64` context matching). |
| `0x7A4` | `tinfo` | RO (`read_only = true`) | Constant `(1ULL << 24) | (1ULL << 6)` (`0x0100'0040ULL`: Debug Spec v1.0 `version = 1`, `mcontrol6` type `6` supported). |

#### `mcontrol6` Bit Layout (RV64, `XLEN = 64`)
- `[63:60]` `type`: fixed `6` (WARL). If software writes `tdata1` with `type != 6` (e.g. `type == 0` or `type == 15` to disable), legalize to disabled `mcontrol6` (`6ULL << 60`, clearing `hit0`, `match`, `m`, `s`, `u`, `execute`, `store`, `load`).
- `[59]` `dmode`: WARL `0`.
- `[25:23]` `vs`, `vu`, `hit1`: WARL `0`.
- `[22]` `hit0`: RW0/RW1 (latched to `1` by hardware when the trigger fires; software writes `0` to clear or `1` to set/keep).
- `[21]` `select`: WARL `0` (address match only).
- `[20]` `timing`: WARL `0` (fire before execution/commit).
- `[19:16]` `size`: WARL `0` (match accesses of any size).
- `[15:12]` `action`: WARL `0` (`Breakpoint Exception`, `cause = 3`).
- `[11]` `chain`: WARL `0`.
- `[10:7]` `match`: WARL `0` (exact address) or `1` (NAPOT); any value other than `0` or `1` legalizes to `0`.
- `[6]` `m`: RW (enable in M-mode).
- `[5]` `uncertain`: RO `0`.
- `[4]` `s`: RW gated by `isa_.HasSupervisor()` (WARL `0` if no S-mode).
- `[3]` `u`: RW gated by `isa_.HasUser()` (WARL `0` if no U-mode).
- `[2]` `execute`: RW.
- `[1]` `store`: RW.
- `[0]` `load`: RW.

#### Address Range Decoding & Matching
For each trigger `i`:
- Precompute `[base, end]` (inclusive 64-bit bounds) whenever `tdata1` or `tdata2` changes:
  - `match == 0` (exact): `base = tdata2`, `end = tdata2`.
  - `match == 1` (NAPOT):
    - `mask = tdata2 ^ (tdata2 + 1ULL)` (lowest zero bit selects power-of-two size; if `tdata2 == ~0ULL`, `mask = ~0ULL` covering `[0, ~0ULL]` cleanly without overflow).
    - `base = tdata2 & ~mask`, `end = base | mask`.
- A trigger is active for privilege `priv` and access kind iff its corresponding `m`/`s`/`u` bit is `1` and `execute`/`load`/`store` bit is `1`.
- **Fast-path cached bitmasks** (recomputed on any `tdata1`/`tdata2` write and `Reset()`):
  - `uint8_t trigger_exec_priv_mask_` (bits 0..3 indexed by `static_cast<uint8_t>(PrivMode)`).
  - `uint8_t trigger_load_priv_mask_`
  - `uint8_t trigger_store_priv_mask_`
  - When the relevant bit is `0`, `HasExecTriggerOnPage`, `MatchExecTrigger`, `HasDataTriggerOnPage`, and `MatchDataTrigger` return `false` in a single branch!
- **Page overlap check (`HasExecTriggerOnPage` / `HasDataTriggerOnPage`):**
  - Given `page_vaddr = vaddr & ~0xFFFULL`, `page_end = page_vaddr | 0xFFFULL`:
  - Overlaps trigger `[base, end]` iff `base <= page_end && end >= page_vaddr`.
  - For execute triggers, an instruction at `0x...FFE` (32-bit straddling) executes at `pc = 0x...FFE`, so its `pc` belongs to `pc & ~0xFFFULL`; checking `HasExecTriggerOnPage(pc, priv)` is exact.
- **Byte-range overlap check (`MatchDataTrigger` / `MatchExecTrigger`):**
  - For an access `[vaddr, vaddr + len)` (`len >= 1`): compute `access_end = (vaddr <= ~0ULL - (len - 1)) ? (vaddr + len - 1) : ~0ULL`.
  - Overlaps trigger `[base, end]` iff `vaddr <= end && access_end >= base`.
  - Matched address for `mtval`/`stval`: `matched_addr = std::max(vaddr, base)`.
  - On match, set `hit0` bit (`1ULL << 22`) on every matching active trigger in `CsrBank` (`MatchExecTrigger` / `MatchDataTrigger` are non-const methods on `CsrBank`).

#### Trap-Handler Re-entrancy Gating (RISC-V Debug Spec §5.2.3)
Because `tcontrol` (`0x7A5`) is intentionally omitted (keeping `medeleg[3]` writable so S-mode breakpoint delegation works), native `action = 0` triggers enforce the spec's `MIE`/`SIE` re-entrancy rule so a trap handler touching a triggered address cannot infinitely recurse:
- An `action = 0` trigger is **suppressed** whenever:
  - `cpu.priv == PrivMode::MACHINE && (csrs.Mstatus() & csr::kMstatusMie) == 0`, OR
  - `cpu.priv == PrivMode::SUPERVISOR && (csrs.Medeleg() & (1ULL << 3)) != 0 && (csrs.Mstatus() & csr::kMstatusSie) == 0`.
- When not suppressed:
  - Execute triggers match against `cpu.priv`.
  - Data (`load`/`store`) triggers match against `eff_priv` (honoring `mstatus.MPRV`/`MPP`).
- **Zero-flush optimization:** `HasExecTriggerOnPage` and `HasDataTriggerOnPage` stay conservatively independent of `MIE`/`SIE` (checking only `m`/`s`/`u` + address bounds), so toggling `mstatus.MIE` / `sstatus.SIE` in `ComputeMstatusWriteEffects` never flushes `SoftTlb`, `TbCache`, or `JumpCache`. When no trigger is armed, the cached masks are `0` (zero overhead); when a trigger is armed, `MatchExecTrigger` / `MatchDataTrigger` observes `MIE`/`SIE` transitions immediately on the very next instruction or memory access.

#### Write Effects & `Reset()`
- Writing `tdata1` or `tdata2` (when the legalized value actually changes) returns:
  `csr_effect::kFlushAllTlb | csr_effect::kFlushVaddr | csr_effect::kExitSlice`.
  - `kFlushAllTlb`: evicts any cached `SoftTlb` `read_tag`/`write_tag` on newly watched pages across all 4 banks (`USER`/`SUPERVISOR`/`SUPERVISOR_SUM`/`MACHINE`).
  - `kFlushVaddr`: evicts hart-local `TbCache`/`LocalVaddrCache` and `JumpCache` entries so no previously compiled/chained TB spans a newly armed execute trigger.
  - `kExitSlice`: zeroes `cpu.exec_budget` so the TB exits immediately after `csrw tdata1`/`tdata2`, ensuring the very next instruction sees the updated trigger state.
- `CsrBank::Reset()` resets `tselect_ = 0`, all 4 triggers to disabled `mcontrol6` (`tdata1 = 6ULL << 60`, `tdata2 = 0`), and clears all cached masks.
- `GdbStub` CSR XML (`CsrBank::Descriptors()`): automatically exposes `tinfo` alongside existing `tselect`/`tdata1`/`tdata2`/`tdata3` (and `MachineGdbAdapter::WriteReg` already calls `ApplyCsrWriteEffects`, so debugger writes to `tdata1`/`tdata2` also apply full TLB/vaddr invalidation!).

---

### 4.2 Host GDB Watchpoints (`src/debug/gdb_target.hpp`, `src/debug/gdb_stub.{hpp,cpp}`, `src/machine/gdb_adapter.{hpp,cpp}`)

#### Types & `GdbTarget` Interface
In `src/debug/gdb_target.hpp`:
- Extend `GdbStopReason`:
  ```cpp
  enum class GdbStopReason : uint8_t {
    NONE,
    TRAP,
    SW_BREAK,
    HW_BREAK,
    WATCH_WRITE,   // `Z2` (`T05watch:<hex>;thread:<tid>;`)
    WATCH_READ,    // `Z3` (`T05rwatch:<hex>;thread:<tid>;`)
    WATCH_ACCESS,  // `Z4` (`T05awatch:<hex>;thread:<tid>;`)
    INTERRUPT,
    EXITED,
  };
  ```
- Define watchpoint types:
  ```cpp
  enum class GdbWatchType : uint8_t {
    WRITE = 2,   // `Z2`
    READ = 3,    // `Z3`
    ACCESS = 4,  // `Z4`
  };

  struct GdbWatchpoint {
    Addr addr = 0;
    uint64_t len = 1;
    GdbWatchType type = GdbWatchType::WRITE;

    bool operator==(const GdbWatchpoint&) const = default;
  };
  ```
- Add virtual methods to `GdbTarget` (with default `false` implementations for mocks that don't use watchpoints):
  - `virtual bool AddWatchpoint(Addr vaddr, uint64_t len, GdbWatchType type)`
  - `virtual bool RemoveWatchpoint(Addr vaddr, uint64_t len, GdbWatchType type)`
  - `ClearAllBreakpoints()` continues clearing ALL debugger breakpoints AND watchpoints (kept backward-compatible in name, documented as clearing both breakpoints and watchpoints).

#### RSP Wire Protocol (`GdbStub`)
- `HandleBreakpoint(payload, insert)` (`Z<type>,<addr>,<kind>` / `z<type>,<addr>,<kind>`):
  - `type == '0'` / `'1'`: existing SW/HW breakpoint handling.
  - `type == '2'` / `'3'` / `'4'`:
    - Parse `addr` (hex) and `kind` (hex byte length; strip optional `;...` condition suffix before parsing `kind`, or reject malformed hex with `E01`).
    - Validate `len > 0` (reject `0` with `E01`).
    - Map `'2'` → `WRITE`, `'3'` → `READ`, `'4'` → `ACCESS`.
    - Call `target_.AddWatchpoint(addr, len, watch_type)` / `target_.RemoveWatchpoint(addr, len, watch_type)` and return `"OK"` or `"E01"`.
  - Any other type: return `""`.
- `ServeUntilResume(stop_reason, stop_hart, exit_code, should_abort, watch_addr = 0)`:
  - Stores `stop_watch_addr_ = watch_addr` (reset to `0` on `CloseClient` / `TryAcceptClient`).
  - `FormatStopReply(reason, stop_hart, exit_code, watch_addr)`:
    - `WATCH_WRITE` → `fmt::format("T05watch:{:x};thread:{};", watch_addr, tid)`
    - `WATCH_READ` → `fmt::format("T05rwatch:{:x};thread:{};", watch_addr, tid)`
    - `WATCH_ACCESS` → `fmt::format("T05awatch:{:x};thread:{};", watch_addr, tid)`
    - `?` (status query while stopped on a watchpoint) reproduces the same `T05{watch,rwatch,awatch}:<hex>;thread:<tid>;` reply via `stop_watch_addr_`.

#### `MachineGdbAdapter` Watchpoint Storage & Cache Coherence
- Stores `std::vector<GdbWatchpoint> watchpoints_` (linear scan is optimal for typical 1–16 active watchpoints; `empty()` check is 1 branch!).
- Deduplicates on `(addr, len, type)` on `AddWatchpoint`; erases matching entry on `RemoveWatchpoint` (idempotent if already absent, matching `RemoveBreakpoint`).
- Holds callback `on_flush_all_tlb_` (invoked on every `AddWatchpoint` / `RemoveWatchpoint` / `ClearAllBreakpoints` that changes `watchpoints_`, flushing `h->mmu.FlushAllTlb()` across all harts inside the active safepoint).
- Exposes `const std::vector<GdbWatchpoint>& Watchpoints() const noexcept` (read lock-free by running harts because mutation happens strictly at global safepoints).

---

### 4.3 Shared Page Gating & Slow-Path Interception (`Mmu`, `RuntimeEnv`, `RuntimeHelpers`)

#### Shared Watchpoint Page & Range Helpers
In a small shared header (or `src/core/runtime_helpers.hpp` / `src/debug/gdb_target.hpp` — `GdbWatchpoint` is lightweight POD in `core` or `debug`; let's place `WatchpointKind` / `GdbWatchpoint` in `src/core/watchpoint.hpp` so `core`, `mmu`, `debug`, and `machine` depend cleanly downward without circular includes!):
- **Dependency check:** `core` has zero dependency on `debug` or `machine`. Placing `struct Watchpoint { Addr addr; uint64_t len; WatchpointType type; };` and `struct WatchpointHit { WatchpointType type; Addr addr; };` in `src/core/watchpoint.hpp` lets `core/runtime_helpers`, `mmu/mmu`, `debug/gdb_target`, and `machine/*` share one zero-overhead POD type with clean DAG layering!
- Helper functions in `src/core/watchpoint.hpp`:
  - `WatchpointsCoverPage(std::span<const Watchpoint> wps, Addr page_vaddr, bool is_write)`:
    - For each `wp` in `wps`: if `(is_write && (wp.type == WRITE || wp.type == ACCESS))` or `(!is_write && (wp.type == READ || wp.type == ACCESS))`:
      - Compute `wp_end = (wp.addr <= ~0ULL - (wp.len - 1)) ? (wp.addr + wp.len - 1) : ~0ULL`.
      - If `wp.addr <= (page_vaddr | 0xFFFULL) && wp_end >= page_vaddr`, return `true`.
  - `MatchWatchpoint(std::span<const Watchpoint> wps, Addr vaddr, uint64_t access_len, bool is_read, bool is_write, WatchpointHit& out)`:
    - First matching `wp` whose type matches `(is_read / is_write)` and whose range overlaps `[vaddr, vaddr + access_len)`:
      - `out.type = wp.type;`
      - `out.addr = std::max(vaddr, wp.addr);` (exact byte address inside `[wp.addr, wp.addr + wp.len)` touched by the access).
      - Return `true`.

#### `Mmu` Zero-Overhead `SoftTlb` Gating (`src/mmu/mmu.{hpp,cpp}`)
- `Mmu` stores `const std::vector<Watchpoint>* gdb_watchpoints_ = nullptr;` (bound via `Mmu::SetWatchpoints(const std::vector<Watchpoint>*)` during `Machine::Create`).
- In `Mmu::ReadSinglePageSliceCore` (when `type == AccessType::LOAD`, right alongside `csrs.CheckPmpPageUniform`):
  - Skip `tlb_.InstallRead(vaddr, page_host)` if:
    - `csrs.HasDataTriggerOnPage(page_vaddr, eff_priv, /*is_write=*/false)`, OR
    - `gdb_watchpoints_ != nullptr && !gdb_watchpoints_->empty() && WatchpointsCoverPage(*gdb_watchpoints_, page_vaddr, /*is_write=*/false)`.
- In `Mmu::Store` and `Mmu::CboZero` (when computing `can_install_tlb` before `HandleStoreTlbAndSmc`, right alongside `csrs.CheckPmpPageUniform`):
  - Skip `tlb_.InstallWrite(vaddr, page_host)` if:
    - `csrs.HasDataTriggerOnPage(page_vaddr, eff_priv, /*is_write=*/true)`, OR
    - `gdb_watchpoints_ != nullptr && !gdb_watchpoints_->empty() && WatchpointsCoverPage(*gdb_watchpoints_, page_vaddr, /*is_write=*/true)`.
- Note: `AccessType::FETCH` (`InstallExec`) is NOT gated by data watchpoints/triggers; execute triggers use the `ExecutionEngine` page check (§4.4).
- When `gdb_watchpoints_` is empty and `csrs` has no active data triggers, the extra cost on `SoftTlb` refill is two inline null/zero checks; on `SoftTlb` hits, the cost is **strictly zero**.

#### `RuntimeEnv` & Slow-Path Interception (`src/core/runtime_helpers.{hpp,cpp}`)
Add to `RuntimeEnv` (no changes to `CpuState`!):
```cpp
const std::vector<Watchpoint>* gdb_watchpoints = nullptr;
bool suppress_gdb_watchpoints_once = false;
bool gdb_watch_hit = false;
WatchpointHit gdb_watch_info{};
```
Add internal helper `CheckDataWatchOrTrigger(CpuState* cpu, RuntimeEnv* env, uint64_t vaddr, uint64_t len, bool is_read, bool is_write, uint64_t pc, uint16_t insns)`:
1. **Host GDB Watchpoint** (higher priority than guest `Sdtrig`):
   - If `!env->suppress_gdb_watchpoints_once && env->gdb_watchpoints != nullptr && !env->gdb_watchpoints->empty()`:
     - If `MatchWatchpoint(*env->gdb_watchpoints, vaddr, len, is_read, is_write, hit)`:
       - `env->gdb_watch_hit = true;`
       - `env->gdb_watch_info = hit;`
       - `cpu->trap_pending = true;`
       - `cpu->pending_trap = {};`
       - `cpu->pc = pc;`
       - `cpu->instret += insns;`
       - **Do NOT clear `cpu->reservation_valid`** (so `sc.w`/`sc.d` preserves its reservation across GDB's remove-step-reinsert cycle).
       - Return `true`.
2. **Guest `Sdtrig` Data Trigger**:
   - Check the `action = 0` re-entrancy gate (§4.1): if suppressed by `MIE`/`SIE`, skip matching.
   - Compute `eff_priv`: if `cpu->priv == PrivMode::MACHINE && (env->csrs->Mstatus() & csr::kMstatusMprv) != 0ULL`, use `MPP`; else `cpu->priv`.
   - If `env->csrs->MatchDataTrigger(vaddr, len, cpu->priv, eff_priv, is_read, is_write, matched_addr)`:
     - Call `RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::BREAKPOINT, matched_addr), pc, insns)`.
     - Return `true`.
3. Return `false`.

Call `CheckDataWatchOrTrigger` at the start of all 6 memory helpers (after pointer/size validation, and for `HelperCboZero` after `CanExecuteCboZero` illegal-instruction check, matching RISC-V Spec Table 3.7 exception priority where Illegal Instruction > Load/Store Address Breakpoint > Address Misaligned > Access Fault > Page Fault):
- `HelperLoadSlow`: `(vaddr, MemWidthBytes(width), is_read=true, is_write=false)`
- `HelperStoreSlow`: `(vaddr, MemWidthBytes(width), is_read=false, is_write=true)`
- `HelperLr`: `(vaddr, size, is_read=true, is_write=false)`
- `HelperSc`: `(vaddr, size, is_read=false, is_write=true)`
- `HelperAmo`: `(vaddr, size, is_read=true, is_write=true)` (triggers read, write, and access watchpoints/triggers!)
- `HelperCboZero`: `(vaddr & ~csr::kCacheBlockMask, csr::kCacheBlockSize, is_read=false, is_write=true)`

> **Note on `Mmu::Store` cross-page / `SoftTlb` consistency:** Because `HelperLoadSlow` and `HelperStoreSlow` check `CheckDataWatchOrTrigger` BEFORE calling `Mmu::Load`/`Mmu::Store`, even if a cross-page unaligned load/store starts on an unwatched page `P0` and ends on a watched page `P1`, the JIT inline fast path already rejects cross-page accesses (`(vaddr & 0xFFF) + size > 0x1000`) to `HelperLoadSlow`/`HelperStoreSlow`, which immediately catches the overlap on `P1`!

---

### 4.4 Execution Engine Integration (`src/machine/execution_engine.{hpp,cpp}`)

1. **`SliceOutcome` Extension:**
   - Add `bool hit_watchpoint = false;` to `SliceOutcome`.
2. **Handling `env.gdb_watch_hit` on Mid-TB Abort (all 3 engines):**
   - In `RunIrInterpBlock` (`IrInterpExecutionEngine`), `JitExecutionEngine::RunSlice`, and `SharedJitExecutionEngine::RunSlice`:
     - Whenever `hart.cpu.trap_pending` is true:
       - If `hart.env.gdb_watch_hit` is true:
         - Clear `hart.cpu.trap_pending = false; hart.cpu.pending_trap = {};`
         - **Do NOT call `DeliverTrapToHart`**!
         - In `RunSlice`, set `hit_watchpoint = true` and `break` immediately.
         - In `StepOne` (`IrInterpExecutionEngine::StepOne`, `JitExecutionEngine::StepOne`, `SharedJitExecutionEngine::StepOne`), leave `hart.env.gdb_watch_hit = true` intact so `ServeGdbSession` can detect a watchpoint hit during `StepOneInstruction` if desired (or clear before `StepOne`).
       - Otherwise, deliver the architectural trap (including `Sdtrig` `ExceptionCode::BREAKPOINT`) via `DeliverTrapToHart` as before.
3. **`Sdtrig` Execute Triggers (Page-Scoped Single-Step Fallback):**
   - In `RunIrInterpBlock` (for `IrInterpExecutionEngine` and `StepOne`):
     - Before translating/fetching at `hart.cpu.pc`, check:
       ```cpp
       Addr trigger_tval = 0;
       if (hart.csrs.MatchExecTrigger(hart.cpu.pc, hart.cpu.priv, trigger_tval)) {
         DeliverTrapToHart(hart, TrapCause::Exception(ExceptionCode::BREAKPOINT, trigger_tval),
                           opts.trace_trap, opts.logger.get());
         return;
       }
       ```
     - Also inside `IrInterpExecutionEngine::RunSlice`: if `hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)`, pass `max_insns_override = 1U` to `RunIrInterpBlock` so it executes one instruction at a time on the trigger page and re-checks `MatchExecTrigger` before every instruction!
   - In `JitExecutionEngine::RunSlice` and `SharedJitExecutionEngine::RunSlice`:
     - At the top of each `hop` (right after `breakpoints->contains(hart.cpu.pc)` so host GDB breakpoints take precedence over guest `Sdtrig` execute triggers):
       - If `hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv)`:
         - Check `MatchExecTrigger(hart.cpu.pc, hart.cpu.priv, trigger_tval)`: if matched, deliver `ExceptionCode::BREAKPOINT` (`tval = trigger_tval`) and `break`.
         - Otherwise, execute 1 instruction via `RunIrInterpBlock(hart, opts_, breakpoints, /*max_insns_override=*/1U)` (with `hart.env.gdb_watch_hit` checked right after!), decrement `hart.cpu.exec_budget` by 1, and `continue` (or `break` if `exec_budget <= 0` or `hit_watchpoint` or trap delivered).
     - On `DIRECT_UNCHAINED` and `INDIRECT_MISS` fast-hop transitions:
       - If `hart.csrs.HasExecTriggerOnPage(target_pc, hart.cpu.priv)`, do **not** chain or install into `JumpCache`; `break` back to the loop so the trigger page always enters the check above.
   - **Why this is SMP-safe and zero-overhead:**
     - `HasExecTriggerOnPage` checks a single cached 4-bit `trigger_exec_priv_mask_` first — zero overhead when no execute triggers are armed.
     - Sibling harts in `--smp > 1` are completely unaffected and never suffer `SharedTbStore` flushes or cross-hart false triggers!

---

### 4.5 Machine Session & SMP Resume Flow (`src/machine/machine.{hpp,cpp}`)

1. **Wiring in `Machine::Create`:**
   - Pass `&gdb_adapter_->Watchpoints()` to every hart's `hart->mmu.SetWatchpoints(...)` and `hart->env.gdb_watchpoints = ...`.
   - Wire `MachineGdbAdapter`'s `on_flush_all_tlb_` callback to flush `h->mmu.FlushAllTlb()` across all harts (called strictly inside a safepoint or entry pause).
2. **`RunHartLoop` Watchpoint Handling & Stale-Hit Epoch Guard:**
   - Capture `const uint64_t slice_stop_epoch = gdb_stop_epoch_.load(std::memory_order_acquire);` and clear `hart.env.gdb_watch_hit = false` immediately before `RunSlice`.
   - After `RunSlice`, `smp_->CheckSafepoint()`, and `SyncAfterSlice`:
     - If `gdb_stub_ != nullptr && slice_res.Value().hit_watchpoint && hart.env.gdb_watch_hit`:
       - Copy `const WatchpointHit hit = hart.env.gdb_watch_info;` and clear `hart.env.gdb_watch_hit = false`.
       - If `gdb_stop_epoch_.load(std::memory_order_acquire) != slice_stop_epoch`: a sibling hart ran an interactive GDB session while we were parked at `CheckSafepoint()` (which may have deleted this watchpoint or edited this hart's `$pc`/registers), so drop the stale hit and `continue` (this hart cleanly re-executes its pre-access `pc`, re-triggering if still armed).
       - Otherwise map `hit.type` (`WRITE`/`READ`/`ACCESS`) → `GdbStopReason::{WATCH_WRITE, WATCH_READ, WATCH_ACCESS}` and call `EnterGdbStop(hart.hart_id, stop_reason, hit.addr, slice_stop_epoch)`.
3. **`EnterGdbStop(hart_id, reason, watch_addr = 0, expected_stop_epoch = 0)`:**
   - For watchpoint stops (`WATCH_WRITE`/`WATCH_READ`/`WATCH_ACCESS`):
     - Inside `RunAtSafepoint(..., /*wake_wfi_after=*/true)`:
       - If `!gdb_stub_->HasClient()`: clear stale breakpoints & watchpoints + `SyncGdbWatch(true)` and return (same disconnect-race guard as breakpoints).
       - Re-verify `gdb_stop_epoch_.load(std::memory_order_acquire) == expected_stop_epoch` AND `!gdb_adapter_->Watchpoints().empty()`. If a sibling hart won an earlier GDB stop in the meantime, drop this stale watchpoint hit and return so this hart re-evaluates its pre-access `pc` cleanly on resume.
       - Otherwise call `ServeGdbSession(hart_id, reason, watch_addr)`.
4. **`ServeGdbSession(initial_stop_hart, initial_reason, initial_watch_addr = 0)`:**
   - Track `std::array<std::optional<Addr>, kMaxHarts> reported_watch_pc_{}` alongside `reported_bp_harts_{}`:
     - When `IsWatchStopReason(initial_reason)`: set `reported_watch_pc_[cur_hart] = harts_[cur_hart]->cpu.pc`.
     - Helper `is_at_reported_watch(uint32_t hid)`: returns `hid < harts_.size() && reported_watch_pc_[hid].has_value() && *reported_watch_pc_[hid] == harts_[hid]->cpu.pc`. (Keying on the exact stopped `pc` guarantees that if GDB edits `$pc` via `P20=...` / `set $pc = ...`, suppression never leaks onto the newly selected instruction!)
   - Helper `step_over_if_bp_or_watch(uint32_t hid, bool& hit_new_watch, WatchpointHit& new_watch)`:
     - `hit_new_watch = false;`
     - If `is_at_reported_watch(hid)`:
       - Clear `reported_watch_pc_[hid].reset()`.
       - Set `target.env.suppress_gdb_watchpoints_once = true`, clear `target.env.gdb_watch_hit = false`, call `StepOneInstruction(target, exit_code)`, clear `target.env.suppress_gdb_watchpoints_once = false`.
       - (If the instruction was also breakpointed, `StepOneInstruction` steps over both cleanly.)
       - Return `true` if `StepOneInstruction` triggered machine exit (calling `notify_exit_once`).
     - Else if `hid < harts_.size() && active_bps->contains(harts_[hid]->cpu.pc)`:
       - Clear `target.env.gdb_watch_hit = false` and call `StepOneInstruction(target, exit_code)` **without** suppressing watchpoints.
       - If `target.env.gdb_watch_hit` is `true` (co-located breakpoint + watchpoint on the same load/store instruction): clear `target.env.gdb_watch_hit = false`, set `hit_new_watch = true`, `new_watch = target.env.gdb_watch_info`, and return `false` so `GdbAction::CONTINUE` immediately loops back to `ServeUntilResume` and reports the watchpoint hit (`T05{watch,rwatch,awatch}:...`) instead of infinitely re-hitting the breakpoint!
       - Return `true` if `StepOneInstruction` triggered machine exit.
   - On `GdbAction::STEP`:
     - Determine `const bool stepping_reported_watch = is_at_reported_watch(target_id);`
     - Clear `reported_bp_harts_[target_id] = false` and `reported_watch_pc_[target_id].reset()`.
     - **IRQ suppression on watchpoint step-over:** When `stepping_reported_watch` is `true`, skip `DeliverPendingIrq(target)` for this single step so a pending timer/IPI/UART IRQ (especially on SMP `xv6`) cannot divert GNU GDB's non-steppable `rwatch`/`awatch` `z3`/`z4` + `vCont;s` step-over into a trap handler. Normal `stepi` (when `stepping_reported_watch == false`) continues checking `DeliverPendingIrq(target)` first.
     - Set `target.env.suppress_gdb_watchpoints_once = stepping_reported_watch`, clear `target.env.gdb_watch_hit = false`, execute `StepOneInstruction(target, exit_code)`, clear `target.env.suppress_gdb_watchpoints_once = false`.
     - If `target.env.gdb_watch_hit` is `true` (stepped an unsuppressed hart onto a watchpoint): clear `target.env.gdb_watch_hit = false`, set `cur_hart = target_id`, `reason = WatchReasonFor(target.env.gdb_watch_info.type)`, `watch_addr = target.env.gdb_watch_info.addr`, `reported_watch_pc_[target_id] = target.cpu.pc`, and `continue`.
     - Otherwise set `cur_hart = target_id`, `reason = GdbStopReason::TRAP`, `watch_addr = 0`, and `continue`.
   - On `GdbAction::CONTINUE`:
     - Run `step_over_if_bp_or_watch(cur_hart, hit_new_watch, new_watch)`:
       - If machine exited, return.
       - If `hit_new_watch`, switch `cur_hart`, `reason`, `watch_addr`, `reported_watch_pc_[cur_hart] = harts_[cur_hart]->cpu.pc`, and `continue` to report the co-located watchpoint stop immediately.
     - If `initial_stop_hart < harts_.size() && initial_stop_hart != cur_hart && (reported_bp_harts_[initial_stop_hart] || is_at_reported_watch(initial_stop_hart))`:
       - Run `step_over_if_bp_or_watch(initial_stop_hart, hit_new_watch, new_watch)` with the same exit / `hit_new_watch` handling.
5. **`PerformWarmReboot()`:**
   - Reset `hart->env.gdb_watch_hit = false`, `hart->env.suppress_gdb_watchpoints_once = false`, `hart->env.gdb_watch_info = {}` on every hart (while preserving active GDB watchpoints across warm reboot, matching breakpoints).

---

## 5. Verification Plan

1. **Unit Tests — `Sdtrig` (`tests/unit/test_csr_trap.cpp` & `tests/unit/test_machine_elf.cpp`):**
   - `tselect` WARL discovery (`0..3` valid, `>= 4` rejected), `tinfo == 0x01000040`, `tdata1` `mcontrol6` WARL legalization (`type`, `dmode`, `match`, `m/s/u`, `hit0`), `tdata3 == 0`, `Reset()` restoration.
   - End-to-end execution tests across **both JIT and IR interpreter**:
     - `execute = 1` exact & NAPOT trigger firing `ExceptionCode::BREAKPOINT` (`cause = 3`, `tval = pc`) with `m`/`s`/`u` privilege filtering.
     - `load = 1` and `store = 1` triggers on `LD`/`SD`, cross-page unaligned accesses, `LR`/`SC`/`AMO`, and `cbo.zero`, verifying pre-commit semantics (store did not modify memory), `hit0` latching, `medeleg` S-mode delegation, and `mstatus.MPRV` privilege matching.
     - Multi-hart isolation (`--smp 2`): Hart 1 arms an `Sdtrig` execute/data trigger without affecting Hart 0 executing the same shared code/data pages.
2. **Unit Tests — GDB Watchpoints (`tests/unit/test_gdb_stub.cpp`):**
   - RSP protocol unit test: `Z2`/`z2`, `Z3`/`z3`, `Z4`/`z4` parsing, invalid length `0` rejected with `E01`, stop replies `T05watch:<hex>;thread:<tid>;` / `rwatch` / `awatch`, `?` replay.
   - Full `Machine` dual-backend (`JIT` + `IR_INTERP`) tests:
     - Single-hart `Z2` write, `Z3` read, `Z4` access (including wide range overlap, `AMO`, `cbo.zero`, and raw RSP step/continue without removing `Z2`).
     - Multi-hart (`--smp 2`) watchpoint: Hart 1 writes a watched address → stops all harts with `T05watch:<hex>;thread:02;`, memory still holds old value (before-access), remove-step-reinsert commits new value, abrupt disconnect clears watchpoints and flushes `SoftTlb` cleanly.
3. **System Test — Real `riscv64-elf-gdb` (`tests/system/test_gdb_stub.py`):**
   - Extend `test_gdb_stub.py` with real `riscv64-elf-gdb` `watch` (write watchpoint) and `rwatch` (read watchpoint) on `xv6-riscv` (including under `--smp 3`), verifying GDB prints `Hardware watchpoint` with `Old value` / `New value` (proving `have_nonsteppable_watchpoint` remove-step-reinsert works end-to-end!), then `delete` + `detach` boots to `$ `.
4. **Full Regression & Sanitizer Matrix:**
   - `clang-format --dry-run --Werror`
   - Release, Debug, and ASan+UBSan full CTest
   - `test_riscv_tests.py` (427/427), `test_linux_boot.py` (8/8), `test_gdb_stub.py`, `test_xv6_smp.py`
   - Update `docs/QEMU_GAPS.md` to check off `Debug Triggers (Sdtrig)` and note GDB `Z2`/`Z3`/`Z4` watchpoint support.

---

## 6. Left to the Builder
- Exact internal helper names and private struct layout inside `CsrBank` and `MachineGdbAdapter`.
- Exact test ELF instruction sequences in `test_machine_elf.cpp` and `test_gdb_stub.cpp`.
- Whether to share a single `FlushAllDebugCaches` callback or separate `on_flush_all_jit_` / `on_flush_all_tlb_` callbacks in `MachineGdbAdapter`.
