# Core (`CsrBank`), MMU & Machine Decomposition Design

**Date:** 2026-12-09
**Scope:** Track 6A — Decompose the three remaining Core/MMU/Machine god classes without changing architectural behavior:
1. **`CsrBank`**: extract `PmpUnit` and `TriggerUnit` value sub-objects, and replace micro-architectural `csr_effect::*` with pure architectural `csr_change::*` mapped in Layer 2 `ApplyCsrChanges`.
2. **`Mmu` & `CpuState`**: extract parameterized `PageTableWalker` (collapsing `CheckCboM`'s 102-line duplicate walk) and `GuestMemoryInspector`, and add a dedicated `CpuState::debug_exit_pending` flag so GDB watchpoints never hijack `trap_pending` / empty `pending_trap`.
3. **`Machine` & `HartContext`**: extract `GdbSessionController`, unify boot/warm-reboot reset into `HartContext::ResetToBoot()` (fixing stale `Mmu::bank_ctx_` / `has_napot_tlb_entry_` across warm reboots), group `MachineConfig` into four semantic sub-structs, and harden `Machine` member declaration/destruction order.

---

## 1. Intent & Why

Three central classes have accumulated orthogonal responsibilities over the course of bringing up full-system Linux, SMP, PMP, `Sdtrig`, Sv39/48/57, and multi-hart GDB:

1. **`CsrBank` (`src/core/csr.hpp` 658L / `src/core/csr.cpp` 1,896L)**:
   - Inline PMP (`~240L`, 100% self-contained) and `Sdtrig` trigger (`~190L`, only needing `isa_` and `(mstatus_, medeleg_)`) subsystems bloat `csr.{hpp,cpp}` even though Track 5B already isolated their CSR callbacks behind 9 thin methods.
   - `csr_effect::*` leaks micro-architectural JIT/SoftTLB invalidation commands (`kFlushSv39Tlb`, `kSyncTlb`, `kFlushVaddr`, `kExitSlice`, `kFlushAllTlb`) into Layer 0 `core`, forcing `CsrBank` to know about 4-bank SoftTLB flushing and vaddr TB caches.
2. **`Mmu` (`src/mmu/mmu.hpp` 254L / `src/mmu/mmu.cpp` 1,187L)**:
   - `CheckCboM` (`mmu.cpp:1084–1185`, 102 lines) duplicates the entire multi-level Sv39/Sv48/Sv57 page-table walk, PMP PTE read checks, `DecodeLeafPte`, and `U`/`SUM` checks from `WalkPagedCore`.
   - Debugger memory inspection (`TranslateDebug`, `DebugRead`, `DebugWrite`) is fused into `Mmu` even though it is strictly side-effect-free inspection used only by GDB and unit tests.
   - GDB watchpoint hits currently hijack `cpu->trap_pending = true` with an empty `cpu->pending_trap = {}` plus a separate `RuntimeEnv::gdb_watch_hit` flag (`runtime_helpers.cpp:78–81`), coupling host debugger stops to architectural trap state.
3. **`Machine` (`src/machine/machine.hpp` 209L / `src/machine/machine.cpp` 1,266L)**:
   - GDB session orchestration (`SyncGdbWatch`, `ServeGdbSession`, `EnterGdbStop`, `ClearGdbBreakpointsAtSafepoint`, plus 8 state fields) accounts for ~430 lines (~34%) of `machine.cpp`.
   - Hart boot-state initialization is duplicated between `Machine::Create` and `Machine::PerformWarmReboot`; the warm-reboot copy calls `hart->tlb.FlushAll()` directly instead of `hart->mmu.FlushAllTlb()`, leaving `Mmu::bank_ctx_` and `Mmu::has_napot_tlb_entry_` stale across warm reboots.
   - `HartContext::~HartContext()` lives out of place in `src/machine/execution_engine.cpp:40` (no `hart_context.cpp`).
   - `MachineConfig` is a flat 26-field bag mixing boot images, platform/device topology, debug/tracing, and runtime/embedding knobs.
   - `Machine` declares `io_loop_` *after* `console_` and `user_net_` (destroying `io_loop_` first, relying on manual teardown before `Run()` returns) and declares `gdb_stub_` *after* `io_loop_` without RAII unwatch on destruction.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. Extract `PmpUnit` (`src/core/pmp_unit.{hpp,cpp}`) and `TriggerUnit` (`src/core/trigger_unit.{hpp,cpp}`) as value members of `CsrBank`, keeping `CsrBank`'s existing public query methods (`HasActivePmp`, `CheckPmpRange`, `CheckPmpPageUniform`, `HasExecTriggerOnPage`, `HasDataTriggerOnPage`, `MatchExecTrigger`, `MatchDataTrigger`) as thin inline delegations (zero churn in `mmu.cpp` / `execution_engine.cpp`).
2. Replace `csr_effect::*` with pure architectural `csr_change::*` in Layer 0 `src/core/csr.hpp`, mapping architectural mutation bits to SoftTLB/TB/slice-exit actions in Layer 2 `ApplyCsrChanges` (`src/runtime/runtime_helpers.cpp`).
3. Extract parameterized `PageTableWalker` (`src/mmu/page_table_walker.{hpp,cpp}`) unifying `Mmu::Translate` and `Mmu::CheckCboM`, and `GuestMemoryInspector` (`src/mmu/guest_memory_inspector.{hpp,cpp}`) owning side-effect-free `TranslateDebug` / `DebugRead` / `DebugWrite` (with `Mmu` retaining thin forwarding methods so existing `test_mmu_tlb.cpp` stays clean).
4. Add a dedicated 1-byte `CpuState::debug_exit_pending` flag (`src/core/cpu_state.hpp`) + `kDebugExitPendingOffset` (`src/jit/jit_abi_offsets.hpp`), update ARM64/x86_64 slow-path helper stubs, `IrInterpreter`, `RuntimeHelpers`, and `ExecutionEngine`, and delete `RuntimeEnv::gdb_watch_hit` — completely separating host GDB watchpoint stops from `trap_pending` / `pending_trap`.
5. Extract `GdbSessionController` (`src/machine/gdb_session_controller.{hpp,cpp}`), add `src/machine/hart_context.cpp` with `HartContext::ResetToBoot()` (moving `~HartContext()` out of `execution_engine.cpp` and fixing the warm-reboot `Mmu` cache sync bug), structure `MachineConfig` into 4 semantic sub-structs (`BootConfig`, `PlatformConfig`, `DebugConfig`, `RuntimeConfig`) migrating all 46 sites across `src/main.cpp` and 4 test files, and fix `Machine` member declaration/destruction order.

### Non-Goals
- **`FuseServer` and VirtIO decomposition** (`FuseCodec`, `SandboxInodeTable`, `FuseHandleTable`, `VirtioAsyncDispatcher`, `VirtqChain` scatter/gather): deferred to Track 6B (zero file overlap).
- **Adding new CSRs, paging modes, or GDB RSP commands**: pure structural refactor plus fixing the discovered warm-reboot `Mmu` stale-state bug.
- **Changing `Machine::Create` / `Machine::Run` observable semantics, CLI flags, or JIT hot-path instruction count**: inline SoftTLB fast paths remain untouched.

### Anti-Goals
- Do **not** break `scripts/check_include_dag.py` (`core` remains Layer 0 with 0 outgoing module edges; `mmu` remains Layer 1 -> `core`; `machine` cannot include `src/runtime/`; no `spdlog/*`, `uv.h`, `asmjit/*` in `.hpp`).
- Do **not** alter `CpuState` standard-layout / trivially-copyable POD invariants or break ARM64 12-bit `[x19, #off]` offsets.
- Do **not** leave flat compatibility alias fields on `MachineConfig` (clean cutover across all 46 call sites).
- Do **not** churn 150 lines of `cpu.trap_pending` assertions across 8 test files (use a dedicated 1-byte `debug_exit_pending` flag alongside `bool trap_pending`).

---

## 3. Constraints

1. **Include-DAG & Header Hygiene (`scripts/check_include_dag.py`)**:
   - New files stay strictly inside existing modules (`src/core/`, `src/mmu/`, `src/machine/`).
   - `src/machine/gdb_session_controller.hpp` must forward-declare `spdlog::logger` (never `#include <spdlog/...>` in `.hpp`).
   - `src/core/csr.hpp` must stay Layer 0 (`{}` outgoing edges); `ApplyCsrChanges` remains declared in `src/core/runtime_helpers.hpp` and implemented in `src/runtime/runtime_helpers.cpp`.
2. **CMake Explicit Sources & `-fno-strict-aliasing`**:
   - New `.cpp` files must be added explicitly to `prism_core`, `prism_mmu`, and `prism_machine` in `CMakeLists.txt`.
   - `prism_mmu` already carries `PRIVATE -fno-strict-aliasing` (covering `PageTableWalker`'s `std::atomic_ref<uint64_t>` PTE A/D CAS).
3. **Cross-Architecture Verification**:
   - Because `src/jit/x86_64/x86_64_stubs.cpp` is touched for `kDebugExitPendingOffset`, it must be verified locally on macOS ARM64 with `clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1` in both Debug and `-O2 -DNDEBUG` Release (alongside all other `src/jit/x86_64/*.cpp` files).
4. **Compiler Warnings & Sanitizers**:
   - Zero warnings under `-DPRISM_WARNINGS_AS_ERRORS=ON` across `default`, `debug`, `asan-ubsan`, and `tsan`, with `ctest --output-on-failure --timeout 120 -j 8` 100% green.

---

## 4. Approaches Considered

### 4.1 Watchpoint Exit State on `CpuState`

| Approach | Description | Trade-offs |
|---|---|---|
| **Dedicated 1-byte `bool debug_exit_pending` alongside `bool trap_pending` (Selected)** | Add `bool debug_exit_pending = false;` on `CpuState` (`kDebugExitPendingOffset`), check both bytes in cold C-ABI slow-path helper returns (`arm64_stubs.cpp`/`x86_64_stubs.cpp`) and `IrInterpreter`, delete `RuntimeEnv::gdb_watch_hit`. | Zero hot-path overhead (never checked in inline SoftTLB fast path), `trap_pending` becomes 100% pure architectural traps, zero churn to 150 lines of `cpu.trap_pending` tests across 8 test files. |
| **Replace `bool trap_pending` with `enum class PendingExitKind : uint8_t` (Rejected)** | Single 1-byte enum (`NONE`, `TRAP`, `DEBUG_WATCHPOINT`). | Forces mechanical rewrites of ~150 `cpu.trap_pending` call sites across 8 test files and all JIT stub tests for no hot-path gain (since helper-return checks are already cold after a C-ABI call). |

### 4.2 `MachineConfig` Grouping

| Approach | Description | Trade-offs |
|---|---|---|
| **Option A (Selected): Four semantic sub-structs + clean migration of all 46 sites** | `BootConfig boot`, `PlatformConfig platform`, `DebugConfig debug`, `RuntimeConfig runtime`; update `main.cpp` (1 site) and 4 test files (45 sites). | Clean, self-documenting configuration API with zero legacy compatibility clutter. |
| **Option B (Rejected): Flat fields with comments** | Keep all 26 flat fields. | Leaves the 26-field flat bag intact and fails to meaningfully group config responsibilities. |

### 4.3 `csr_effect::*` -> Pure Architectural `csr_change::*`

| Approach | Description | Trade-offs |
|---|---|---|
| **Pure architectural `csr_change::*` in Layer 0 + mapping in Layer 2 `ApplyCsrChanges` (Selected)** | `CsrBank` reports which architectural domains mutated (`kAddressTranslation`, `kTranslationMode`, `kMxr`, `kPmp`, `kTriggers`, `kExecMode`, `kInterruptOrTrapCtrl`); `ApplyCsrChanges` decides SoftTLB/vaddr-TB/exec_budget actions. | Completely removes micro-architectural policy from Layer 0 `core`; `CsrBank` unit tests assert architectural meaning rather than JIT cache mechanics. |
| **Keep `csr_effect::*` in `src/core/csr.hpp` (Rejected)** | Leave `kFlushSv39Tlb`/`kSyncTlb`/`kFlushVaddr`/`kExitSlice` in Layer 0. | Perpetuates the Layer 0 -> Layer 2 micro-architecture leak. |

---

## 5. Detailed Design

### 5.1 `CsrBank` Decomposition (`src/core/pmp_unit.{hpp,cpp}`, `src/core/trigger_unit.{hpp,cpp}`, `src/core/csr.{hpp,cpp}`)

#### 1. `PmpUnit` (`src/core/pmp_unit.hpp` & `src/core/pmp_unit.cpp`)
Owns all 16-region PMP state and lookup logic (zero dependencies on `CsrBank` or `CpuState`):
- **State**: `kNumRegions = 16`, `PmpRule` struct, `pmpcfg0_`, `pmpcfg2_`, `pmpaddr_[16]`, `rules_[16]`, `fast_rwx_start_`, `fast_rwx_end_`, `active_count_`, `has_locked_`.
- **Public API**:
  - `void Reset() noexcept;`
  - `uint64_t ReadCfg(uint16_t addr) const noexcept;` (`kPmpcfg0` / `kPmpcfg2`)
  - `bool WriteCfg(uint16_t addr, uint64_t val) noexcept;` (returns `true` iff any effective cfg bit changed and rules were rebuilt)
  - `uint64_t ReadAddr(uint16_t addr) const noexcept;` (`kPmpaddr0..15`)
  - `bool WriteAddr(uint16_t addr, uint64_t val) noexcept;` (enforces self-lock and next-region TOR-lock; returns `true` iff mutated)
  - `bool HasActive() const noexcept;`
  - `bool CheckRange(uint64_t paddr, uint64_t len, PrivMode priv, uint8_t req_perm, bool any_perm = false) const noexcept;` (inline fast-path + out-of-line `CheckRangeSlow` / `CheckRangeFrom`)
  - `bool CheckPageUniform(uint64_t page_base, PrivMode priv, uint8_t req_perm) const noexcept;`
- **`CsrBank` integration**: holds `PmpUnit pmp_;` as a value member; `CsrBank::Reset()` calls `pmp_.Reset()`; `CsrBank`'s existing inline `HasActivePmp` / `CheckPmpRange` / `CheckPmpPageUniform` forward directly to `pmp_`; `WritePmpCfg` / `WritePmpAddr` return `pmp_.Write*(...) ? csr_change::kPmp : csr_change::kNone`.

#### 2. `TriggerUnit` (`src/core/trigger_unit.hpp` & `src/core/trigger_unit.cpp`)
Owns all `Sdtrig` (`tselect`, `tdata1..3`, `tinfo`) state and matching logic:
- **State**: `DebugTrigger` struct, `tselect_`, `triggers_[csr::kNumTriggers]`, `exec_priv_mask_`, `load_priv_mask_`, `store_priv_mask_`.
- **Public API**:
  - `void Reset() noexcept;`
  - `uint64_t ReadTselect() const noexcept;`
  - `void WriteTselect(uint64_t val) noexcept;`
  - `uint64_t ReadTdata(uint16_t addr) const noexcept;`
  - `bool WriteTdata(uint16_t addr, uint64_t val, const IsaConfig& isa) noexcept;` (legalizes `mcontrol6` against `isa`, rebuilds cache, returns `true` iff active trigger config changed)
  - `static constexpr uint64_t ReadTinfo() noexcept;`
  - `bool HasExecOnPage(Addr vaddr, PrivMode priv) const noexcept;`
  - `bool HasDataOnPage(Addr vaddr, PrivMode priv, bool is_write) const noexcept;`
  - `bool MatchExec(Addr pc, PrivMode priv, uint64_t mstatus, uint64_t medeleg) const noexcept;`
  - `bool MatchData(Addr vaddr, uint64_t len, PrivMode cur_priv, PrivMode eff_priv, bool is_read, bool is_write, uint64_t mstatus, uint64_t medeleg, Addr& out_tval) const noexcept;`
- **Cross-coupling eliminated**: `IsNativeTriggerSuppressed(cur_priv, mstatus, medeleg)` becomes a pure static helper inside `trigger_unit.cpp` taking `(cur_priv, mstatus, medeleg)`, keeping `TriggerUnit` decoupled from `CsrBank`!
- **`CsrBank` integration**: holds `TriggerUnit triggers_;` as a value member; `CsrBank::Reset()` calls `triggers_.Reset()`; existing `HasExecTriggerOnPage` / `HasDataTriggerOnPage` / `MatchExecTrigger` / `MatchDataTrigger` forward directly to `triggers_` passing `(mstatus_, medeleg_)`; `WriteTdata` returns `triggers_.WriteTdata(addr, val, isa_) ? csr_change::kTriggers : csr_change::kNone`.

#### 3. Pure Architectural `csr_change::*` (`src/core/csr.hpp`, `src/runtime/runtime_helpers.cpp`)
Replace `namespace csr_effect` with `namespace csr_change` in `src/core/csr.hpp`:
```cpp
namespace csr_change {

inline constexpr uint8_t kNone = 0U;
inline constexpr uint8_t kAddressTranslation = 1U << 0;  // `satp` or `menvcfg.PBMTE` changed.
inline constexpr uint8_t kTranslationMode = 1U << 1;     // `mstatus.{SUM,MPRV,MPP}` changed.
inline constexpr uint8_t kMxr = 1U << 2;                 // `mstatus.MXR` changed.
inline constexpr uint8_t kPmp = 1U << 3;                 // `pmpcfg*` or `pmpaddr*` mutated.
inline constexpr uint8_t kTriggers = 1U << 4;            // `tdata1` or `tdata2` mutated.
inline constexpr uint8_t kExecMode = 1U << 5;            // `mstatus.FS`, `frm_invalid`, or `{m,s}envcfg.CBZE` changed.
inline constexpr uint8_t kInterruptOrTrapCtrl = 1U << 6; // `mie`/`mip`/`sie`/`sip`/`mideleg`/`stimecmp`/`menvcfg.STCE`/`mstatus.{MIE↑,SIE↑,TVM,TW,TSR}`.

// Summary mask indicating that translation or TB-specialization context changed
// (used by `Write(..., bool& context_changed)` convenience API).
inline constexpr uint8_t kContextChangedMask =
    kAddressTranslation | kTranslationMode | kMxr | kPmp | kTriggers | kExecMode;

}  // namespace csr_change
```
- Rename `CsrWriteResult::effects` -> `changes`, `CsrDescriptor::{write_effects, write_with_effects}` -> `{write_changes, write_with_changes}`, `CsrBank::{WriteWithEffects, DebugWriteWithEffects}` -> `{WriteWithChanges, DebugWriteWithChanges}`, and `ApplyCsrWriteEffects` -> `ApplyCsrChanges` uniformly across all 8 caller files (`src/core/csr.{hpp,cpp}`, `src/core/runtime_helpers.hpp`, `src/runtime/runtime_helpers.cpp`, `src/machine/gdb_adapter.cpp`, `tests/unit/test_csr_trap.cpp`, `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_machine_components.cpp`, `tests/diff/test_ir_vs_jit.cpp`) so zero mixed `effect`/`change` naming remains.
- Exact mapping in Layer 2 `ApplyCsrChanges(uint8_t changes, CpuState& cpu, const CsrBank& csrs, Mmu* mmu, SoftTlb* tlb, const std::function<void()>& on_flush_vaddr_cache)` (`src/runtime/runtime_helpers.cpp`):
  - **Flush all 4 SoftTLB banks** (`FlushAllTlb`): `changes & (kPmp | kTriggers)` (exact match: both PMP and Triggers previously set `kFlushAllTlb`).
  - **Else flush 3 paged SoftTLB banks** (`FlushSv39Tlb`): `changes & kAddressTranslation` (exact match: `satp` and `menvcfg.PBMTE`).
  - **Sync active 4-bank SoftTLB** (`SyncActiveTlb`): `changes & (kAddressTranslation | kTranslationMode | kMxr | kPmp)` (note: if `mmu == nullptr` and `(changes & kMxr) != 0`, fall back to `tlb->FlushSv39()` exactly as before; note `menvcfg.PBMTE` previously didn't need `SyncActiveTlb` but calling `SyncActiveTlb` after `FlushSv39Tlb` is an idempotent O(1) bank-pointer refresh!).
  - **Flush vaddr TB & JumpCache** (`on_flush_vaddr_cache()`): `changes & (kAddressTranslation | kPmp | kTriggers | kExecMode)` (exact match: `satp`, `menvcfg.PBMTE`, PMP, Triggers, `FS`/`frm_invalid`/`{m,s}envcfg.CBZE`; note `SUM`/`MPRV`/`MPP`/`MXR` alone do NOT flush vaddr TB cache, preserving exact performance!).
  - **Exit slice** (`cpu.exec_budget = 0`): `changes != csr_change::kNone` (every single non-zero architectural change previously also set `kExitSlice`!).
- In `HelperSfenceVma` (`src/runtime/runtime_helpers.cpp:796–797`), invoke `if (env->on_flush_vaddr_cache) env->on_flush_vaddr_cache(); cpu->exec_budget = 0;` directly instead of synthesizing a fake CSR effect mask.

---

### 5.2 `Mmu` Decomposition & Dedicated Watchpoint Exit (`src/mmu/`, `src/core/cpu_state.hpp`, `src/jit/`)

#### 1. `PageTableWalker` (`src/mmu/page_table_walker.hpp` & `src/mmu/page_table_walker.cpp`)
Encapsulates RISC-V Sv39 / Sv48 / Sv57 page-table walking, leaf PTE decoding (`Svpbmt`, `Svnapot`, superpage alignment), permission checking, and atomic A/D update commit (`CommitAdUpdate`):
- **Parameterized `WalkAccessPolicy` enum**:
  - `FETCH` (requires `X`, rejects `U` in S-mode)
  - `LOAD` (requires `R || (MXR && X)`)
  - `STORE` (requires `W`)
  - `CBO_READ_OR_WRITE` (permits `R || (MXR && X) || W` without mutating A/D bits; used by `cbo.inval` / `cbo.clean` / `cbo.flush` when `!require_write`)
  - `CBO_WRITE` (requires `W` without mutating A/D bits; used by `CheckCboM` when `require_write == true`)
  - `DEBUG` (pure address translation, skips permission checks, PMP checks, and A/D mutations)
- **Public API**:
  - `PageTableWalker(AddressSpace& bus, const std::function<void(uint64_t)>& on_code_page_write, bool smp_mode = false)` (holds a `const` reference to `Mmu::on_code_page_write_` so `Mmu::HandleStoreTlbAndSmc`, `PageTableWalker::CommitAdUpdate`, and `GuestMemoryInspector::DebugWrite` share one callback without copying or moving it away from `Mmu`).
  - `WalkResult Walk(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, WalkAccessPolicy policy, Addr fault_tval, ExceptionCode page_fault_code, ExceptionCode access_fault_code) const;` — pure multi-level PTE walk (no `access_len`, no final physical PMP check, leaving per-operation final PMP + `IsPhysMapped` rules to `Translate`, cross-page `Mmu::Store`, and `CheckCboM`).
  - `bool CommitAdUpdate(const CsrBank& csrs, const WalkResult& walk, bool& retry_walk) const;` — preserves the exact 3-way outcome (committed -> `true`; concurrent OS PTE mutation -> `false` with `retry_walk = true`; S-mode PMP/bus write fault -> `false` with `retry_walk = false`), enabling cross-page `Mmu::Store` to pre-validate both pages and both PTE PMPs before committing either A/D update.
  - `TranslateResult Translate(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, AccessType access, uint64_t access_len) const;` — pure `const CpuState&` retry loop (`Walk` -> final PMP -> `CommitAdUpdate`) returning `TranslateResult` with zero `CpuState` mutation (`Mmu::Load`/`Store`/`CboZero` set `cpu.trap_pending` from `res.fault`).
  - `std::optional<TrapCause> CheckCboM(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, bool require_write) const;` (~25 lines delegating directly to `Walk` with `vaddr & ~63`, `fault_tval = vaddr`, `STORE_AMO_{PAGE,ACCESS}_FAULT`, `CBO_WRITE` vs `CBO_READ_OR_WRITE`, plus 64-byte PMP `any_perm = !require_write` + `bus_.IsPhysMapped` — eliminating the 102-line duplicated walk; `Mmu::CheckCboM` records any returned `TrapCause` into `cpu`).
- **`Mmu` integration**: `Mmu` declares `on_code_page_write_` before value members `PageTableWalker walker_` and `GuestMemoryInspector inspector_` and delegates `Translate`, `FetchNoTrap`, and `CheckCboM` directly to `walker_`, keeping `Mmu` focused on SoftTLB management, unaligned/cross-page load/store/CBO.ZERO execution, and SMC notifications.

#### 2. `GuestMemoryInspector` (`src/mmu/guest_memory_inspector.hpp` & `src/mmu/guest_memory_inspector.cpp`)
Owns side-effect-free debugger memory inspection:
- Constructed with `(AddressSpace& bus, const PageTableWalker& walker, const std::function<void(uint64_t)>& on_code_page_write)`.
- Methods:
  - `std::optional<Addr> TranslateDebug(const CpuState& cpu, const CsrBank& csrs, Addr vaddr) const;`
  - `bool DebugRead(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, size_t len, uint8_t* dst) const;` (uses `bus_.PeekPhys` — zero MMIO read side effects, zero A/D mutations, zero SoftTLB mutations)
  - `bool DebugWrite(const CpuState& cpu, const CsrBank& csrs, Addr vaddr, size_t len, const uint8_t* src) const;` (zero A/D mutations; fires `on_code_page_write` on DRAM code pages)
- **`Mmu` integration**: `Mmu` owns `GuestMemoryInspector inspector_;` (and exposes `const GuestMemoryInspector& Inspector() const noexcept`) while forwarding `Mmu::TranslateDebug` / `DebugRead` / `DebugWrite` as 1-liners so `MachineGdbAdapter` and existing `test_mmu_tlb.cpp` keep clean call sites while `mmu.cpp` shrinks by ~110 lines.

#### 3. Dedicated Watchpoint Exit State (`CpuState::debug_exit_pending`)
- **`src/core/cpu_state.hpp`**:
  - Add `bool debug_exit_pending = false;` immediately after `bool trap_pending = false;`.
  - Add inline `constexpr bool HasPendingExit() const noexcept { return trap_pending || debug_exit_pending; }`.
  - All existing `static_assert`s (`is_standard_layout_v`, `is_trivially_copyable_v`, `offsetof(gpr) == 0`, `fpr`/`fcsr` alignment, `sizeof(CpuState) <= 4096`) remain enforced.
- **`src/core/runtime_helpers.hpp`**:
  - Delete `bool gdb_watch_hit = false;` from `RuntimeEnv` (retain `WatchpointHit gdb_watch_info{}` and `bool suppress_gdb_watchpoints_once = false`).
- **`src/runtime/runtime_helpers.cpp`**:
  - In `CheckDataWatchOrTrigger`: on GDB watchpoint match, set `cpu->debug_exit_pending = true;` and `env->gdb_watch_info = hit;` (plus `cpu->pc = pc; cpu->instret += insns;`) — **never touch `cpu->trap_pending` or `cpu->pending_trap`**, and continue preserving `cpu->reservation_valid`.
- **`src/jit/jit_abi_offsets.hpp`, `src/jit/arm64/arm64_stubs.cpp`, `src/jit/x86_64/x86_64_stubs.cpp`**:
  - Export `kDebugExitPendingOffset = static_cast<int32_t>(offsetof(CpuState, debug_exit_pending))` with `static_assert(kDebugExitPendingOffset <= 4095)`.
  - In `EmitHelperBlrAndTrapCheck` (ARM64): load both `trap_pending` (`w16`) and `debug_exit_pending` (`w17`), `orr w16, w16, w17; cbnz w16, exit_trap_label`.
  - In `EmitHelperCallAndTrapCheck` (x86_64): `cmp byte [r12 + kTrapPendingOffset], 0; jne exit_trap_label; cmp byte [r12 + kDebugExitPendingOffset], 0; jne exit_trap_label`.
- **`src/ir/ir_interpreter.cpp`**:
  - Update **both** outer and inner abort guards in `GUEST_LOAD`, `GUEST_STORE`, `CBO_ZERO`, and `CALL_HELPER`:
    ```cpp
    if (!ok || cpu.HasPendingExit()) {
      if (!cpu.HasPendingExit()) {
        cpu.trap_pending = true;
      }
      return;
    }
    ```
    Updating the inner guard (`!cpu.HasPendingExit()`) is critical so `IR_INTERP` watchpoint hits (`ok == false`, `debug_exit_pending == true`) never re-set `cpu.trap_pending = true`.
- **`src/machine/execution_engine.{hpp,cpp}`**:
  - `SharedIrRuntimeHooks` returns `!cpu.HasPendingExit()`.
  - **Clear-on-exit ownership**: `ExecutionEngine` unconditionally clears `hart.cpu.debug_exit_pending = false` on exit from `RunIrInterpBlock` and `JitExecutionEngine::RunSlice` (symmetric with `trap_pending`, guaranteeing no caller ever receives an armed JIT/IR abort flag!).
  - Change `ExecutionEngine::StepOne` (virtual) return type from `void` to `bool` (`return hit_watchpoint;`, symmetric with `SliceOutcome::hit_watchpoint`), and pass `bool& hit_watchpoint` out of `Machine::StepOneInstruction(HartContext& hart, int& exit_code, bool& hit_watchpoint)` into `GdbSessionController`.
  - In both `RunIrInterpBlock` and `JitExecutionEngine::RunSlice`: check `if (hart.cpu.debug_exit_pending)` first -> clear `hart.cpu.debug_exit_pending = false;` and report `hit_watchpoint = true` (never touching `trap_pending`/`pending_trap`); `else if (hart.cpu.trap_pending)` -> deliver architectural trap via `DeliverTrapToHart`. Direct helper/IR unit tests (`HelperLoadSlow` / `RunIrBlock`) observe `cpu.debug_exit_pending == true && cpu.trap_pending == false` directly before `ExecutionEngine` consumes it.

---

### 5.3 `Machine` & `HartContext` Decomposition (`src/machine/`)

#### 1. `HartContext::ResetToBoot()` (`src/machine/hart_context.hpp` & new `src/machine/hart_context.cpp`)
- Move `HartContext::~HartContext() = default;` from `src/machine/execution_engine.cpp:40` into `src/machine/hart_context.cpp`.
- Add `struct HartBootParams { Addr entry_pc = 0; Addr dtb_addr = 0; Addr fw_dynamic_info_addr = 0; };` and method:
  ```cpp
  void ResetToBoot(const HartBootParams& boot, bool is_warm_reboot);
  ```
- Responsibilities of `ResetToBoot`:
  1. On warm reboot (`is_warm_reboot == true`): drain `pending_smc_pages` / `has_pending_smc` under `smc_mu`, call `mmu.FlushAllTlb()` (**fixing the stale `Mmu::bank_ctx_` and `Mmu::has_napot_tlb_entry_` bug**!), call `csrs.Reset()`, preserve `cpu.tlb_hits`, `cpu.indirect_cache_hits`, `cpu.jump_cache_ptr`, reset `cpu = CpuState{}`, restore preserved counters/pointers, reset `env.{wfi_requested, suppress_gdb_watchpoints_once, gdb_watch_info}`, `last_instret = 0`, `tick_remainder = 0`.
  2. Set boot architectural state uniformly (both cold create and warm reboot): `cpu.pc = boot.entry_pc`, `cpu.priv = PrivMode::MACHINE`, `cpu.mhartid = hart_id`, `cpu.gpr[10] = hart_id`, `cpu.gpr[11] = boot.dtb_addr`, `cpu.gpr[12] = boot.fw_dynamic_info_addr`, `cpu.tlb_ptr = tlb.Data()`, `cpu.machine_ptr = &env`, `mmu.SyncActiveTlb(cpu, csrs)`, and `if (engine) engine->SyncPriv(*this, PrivMode::MACHINE)`.
- Both `Machine::Create` (`machine.cpp:279–287`) and `Machine::PerformWarmReboot` (`machine.cpp:550–593`) call `hart->ResetToBoot(boot, /*is_warm_reboot=*/...)`.

#### 2. Grouped `MachineConfig` (`src/machine/machine.hpp`)
Restructure the 26 flat fields into 4 cohesive sub-structs (keeping `ExecMode`, `ConsoleMode`, `NetMode` enums at `MachineConfig` scope or inside their sub-struct with `using` aliases at `MachineConfig` scope so `MachineConfig::ExecMode::JIT`, `MachineConfig::ConsoleMode::UART`, `MachineConfig::NetMode::USER` remain readable):
```cpp
struct MachineConfig {
  enum class ExecMode { JIT, IR_INTERP };
  enum class ConsoleMode { AUTO, UART, VIRTIO };
  enum class NetMode { NONE, USER };

  struct BootConfig {
    std::string bios_path;
    std::string kernel_path;
    std::string initrd_path;
    std::string cmdline;
    std::string dtb_dump_path;
    std::string disk_path;
  } boot;

  struct PlatformConfig {
    std::string isa_str =
        "rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt";
    size_t ram_mb = 128;
    uint32_t num_harts = 1U;
    ExecMode exec_mode = ExecMode::JIT;
    ConsoleMode console_mode = ConsoleMode::AUTO;
    NetMode net_mode = NetMode::NONE;
    std::vector<HostFwdRule> hostfwd_rules;
    std::vector<ShareConfig> shares;
    bool enable_virtio_rng = true;
    bool no_reboot = false;
  } platform;

  struct DebugConfig {
    std::string gdb_listen;
    bool gdb_wait = true;
    bool dump_ir = false;
    bool dump_asm = false;
    bool print_stats = false;
    bool enable_inline_stats = false;
    std::string trace_channels;
  } debug;

  struct RuntimeConfig {
    bool enable_htif = false;
    uint64_t max_insns = 0;
    bool enable_stdin = true;
    uint64_t insns_per_tick = 1;
    size_t shared_code_cache_bytes = 0;
    std::function<void(uint8_t)> uart_tx_callback;
  } runtime;
};
```
Migrate all 46 construction/assignment sites cleanly (`src/main.cpp`, `tests/unit/test_machine_elf.cpp`, `tests/unit/test_gdb_stub.cpp`, `tests/unit/test_smp.cpp`, `tests/unit/test_fdt_boot.cpp`).

#### 3. `GdbSessionController` (`src/machine/gdb_session_controller.hpp` & `src/machine/gdb_session_controller.cpp`)
Owns all GDB remote debugging lifecycle and stop-loop state previously embedded in `Machine` (~430 lines):
- **Owns**: `std::unique_ptr<MachineGdbAdapter> adapter_`, `std::unique_ptr<GdbStub> stub_`, `gdb_wake_requested_`, `gdb_wfi_interrupted_`, `gdb_stop_epoch_`, `gdb_exit_notified_`, `gdb_watch_id_`, `watched_gdb_fd_`.
- **Narrow host dependency hooks (`GdbHostHooks`)** (avoids coupling `gdb_session_controller.hpp` to `VirtBoard`, `HostConsole`, `SharedTbStore`, or `MachineConfig`):
  - `std::function<bool(HartContext&, int& exit_code, bool& hit_watchpoint)> step_one;` (delegates to `Machine::StepOneInstruction`)
  - `std::function<void(HartContext&)> sync_irq_and_deliver;` (calls `board_->SyncHartIrqLines` + `Machine::DeliverPendingIrq` before `GdbAction::STEP` when not stepping over a reported watchpoint)
  - `std::function<bool()> sigint_received;` (checks `console_->SigintReceived()`)
  - `std::function<void()> flush_all_jit;` (invalidates shared/per-hart JIT caches on software breakpoint mutations)
- **Additional ctor references/params**: `const IsaConfig& isa`, `std::shared_ptr<spdlog::logger> logger` (forward-declared in `.hpp`), `std::vector<std::unique_ptr<HartContext>>& harts`, `SmpCoordinator& smp`, `IoEventLoop& io_loop`, `std::string_view listen_addr`, `bool wait_on_start`, `bool no_reboot`, `uint64_t max_insns`.
- **RAII destructor `~GdbSessionController()`**: calls `SyncWatch(false)` BEFORE `stub_` destroys and closes its `listen_fd_`/`client_fd_` — permanently eliminating the fd-close-before-unwatch lifetime hazard!
- **Public API**:
  - `static Result<std::unique_ptr<GdbSessionController>> Create(...)` (creates `MachineGdbAdapter`, wires watchpoint vector pointers into every `HartContext::{mmu,env}`, starts `GdbStub` listening on `listen_addr`).
  - `uint16_t BoundPort() const noexcept;`
  - `bool WaitOnStart() const noexcept;`
  - `void ResetForRun() noexcept;` / `void ResetForWarmReboot() noexcept;`
  - `void SyncWatch(bool arm);`
  - `const std::unordered_set<Addr>* ActiveBreakpoints() const noexcept;` (passed to `ExecutionEngine::RunSlice` / `StepOne`)
  - `std::optional<GdbStopReason> BreakpointStopReason(Addr pc) const noexcept;`
  - `bool HasPollFd() const noexcept;` (`PollFd() >= 0`, for `Machine::RunHartLoop`'s `has_external_wake_sources`)
  - `bool IsWakeRequested() const noexcept;` (non-consuming atomic load for `SmpCoordinator::HandleWfiIdle`'s CV predicate!)
  - `bool ConsumeWakeRequested() noexcept;` (atomic exchange consumed by `PollPrimarySocket`)
  - `bool ConsumeWfiInterrupted() noexcept;` / `void MarkWfiInterrupted() noexcept;`
  - `uint64_t StopEpoch() const noexcept;`
  - `bool ShouldNotifyExit() const noexcept;` / `void NotifyExit(int exit_code);`
  - `void EnterInitialPause();` (for `--gdb` with `gdb_wait == true`)
  - `void PollPrimarySocket(HartContext& hart);` (non-blocking poll + `Ctrl-C` / packet servicing on primary hart)
  - `void EnterStop(uint32_t hart_id, GdbStopReason reason, Addr watch_addr = 0ULL, uint64_t expected_stop_epoch = 0ULL);`
  - `void ServeSession(uint32_t initial_stop_hart, GdbStopReason initial_reason, Addr initial_watch_addr = 0ULL);`
  - `void ClearBreakpointsAtSafepoint();`

#### 4. `Machine` Member Declaration & Destruction Order (`src/machine/machine.hpp` & `src/machine/machine.cpp`)
Reorder `Machine`'s owning members so reverse-order destruction is **unconditionally safe even if `Run()` was never called or exited early**:
```cpp
  MachineConfig cfg_;
  std::shared_ptr<spdlog::logger> logger_;
  IsaConfig isa_;
  RuntimeHelperTable helpers_;
  std::mutex mmio_amo_mutex_;

  // Destruction order (exact reverse of declaration, after `~Machine()` runs
  // `board_->ShutdownAsyncIo()`, clears RTC alarm hooks, and stops `io_loop_`):
  //   1. `gdb_` (`~GdbSessionController` unwatches fd on `io_loop_` then closes stub)
  //   2. `smp_` (stops any worker coordination referencing `harts_`/`board_`)
  //   3. `harts_` (engines, MMUs, SoftTLBs referencing `shared_tb_store_`/`board_`)
  //   4. `shared_tb_store_` (code-page invalidation hooks into `board_->Bus()`)
  //   5. `board_` (VirtIO-net holds `user_net_.get()`; UART/console hold `console_.get()`)
  //   6. `user_net_` (`~UserNetBackend` detaches cleanly from live `io_loop_`)
  //   7. `console_` (`~HostConsole` detaches cleanly from live `io_loop_`)
  //   8. `io_loop_` (destroyed LAST after every watcher/console/net/gdb has detached)
  std::unique_ptr<IoEventLoop> io_loop_;
  std::unique_ptr<HostConsole> console_;
  std::unique_ptr<UserNetBackend> user_net_;
  std::unique_ptr<VirtBoard> board_;
  std::unique_ptr<SharedTbStore> shared_tb_store_;
  std::vector<std::unique_ptr<HartContext>> harts_;
  std::unique_ptr<SmpCoordinator> smp_;
  std::unique_ptr<GdbSessionController> gdb_;
```
In `~Machine()`:
1. If `board_`, call `board_->ShutdownAsyncIo()` first (so AsyncIoPool workers finish before `smp_`/`harts_`/`board_` tear down), and clear `board_->Rtc().SetAlarmScheduler({}, {})` so no live RTC alarm timer can fire during teardown.
2. If `gdb_`, call `gdb_->SyncWatch(false)`.
3. If `console_`, call `console_->DetachFromEventLoop()`.
4. If `user_net_`, call `user_net_->DetachFromEventLoop()`.
5. If `io_loop_`, call `io_loop_->Stop()`.
Even if any step were skipped or an exception occurred during `Create()`, the declaration order itself guarantees `io_loop_` outlives `console_`, `user_net_`, and `gdb_`!

---

## 6. Verification Plan & What Is Left to the Builder

### Left to the Builder
- Exact file-internal helper names and comment wording inside the new `.hpp`/`.cpp` files (must preserve logical blank lines, detailed invariant comments, zero `phase*`/`track*` jargon).
- Exact unit test names covering the new components and bug fixes (minimum required tests listed below).
- Logical commit grouping (expected 4 small Conventional Commits: (1) `PmpUnit` + `TriggerUnit` + pure architectural `csr_change::*`, (2) `PageTableWalker` + `GuestMemoryInspector` + dedicated `CpuState::debug_exit_pending`, (3) `HartContext::ResetToBoot()` + grouped `MachineConfig` migration, (4) `GdbSessionController` + `Machine` destruction-order hardening).

### Verification Gates
1. **New / Updated Unit Tests**:
   - `tests/unit/test_csr_trap.cpp`: update `csr_effect::*` assertions to pure architectural `csr_change::*` + direct unit tests for `PmpUnit`, `TriggerUnit`, and `ApplyCsrChanges` mapping.
   - `tests/unit/test_mmu_tlb.cpp`: verify `PageTableWalker` (including `CheckCboM` read-or-write vs write-only, Sv39/Sv48, PMP) and `GuestMemoryInspector` (`TranslateDebug`/`DebugRead`/`DebugWrite` zero side effects).
   - `tests/unit/test_gdb_stub.cpp`: verify GDB data watchpoint hit sets `debug_exit_pending` while leaving `cpu.trap_pending == false` and `cpu.pending_trap` untouched, and preserves `reservation_valid`.
   - `tests/unit/test_machine_elf.cpp`: verify warm reboot resets `Mmu` TLB bank context & NAPOT flag cleanly via `HartContext::ResetToBoot()`.
2. **Static & Cross-Arch Gates**:
   - `python3 scripts/check_include_dag.py --verbose` → 0 violations.
   - `python3 scripts/gen_decoder.py --input src/frontend/rv64_isa.def --validate-only` & `python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v` → pass.
   - Repo-wide `clang-format --dry-run --Werror` across `src/` and `tests/` → 0 issues.
   - x86_64 static syntax check (`clang++ -fsyntax-only -std=c++20 -Wall -Wextra -Wpedantic -Werror -DPRISM_HOST_X86_64=1 ...`) on `src/jit/x86_64/*.cpp` (Debug & `-O2 -DNDEBUG` Release) → 0 warnings/errors.
3. **4-Preset Full Build & CTest**:
   - `default`, `debug`, `asan-ubsan`, `tsan` with `-DPRISM_WARNINGS_AS_ERRORS=ON` and `ctest --output-on-failure --timeout 120 -j 8` → 100% pass.
