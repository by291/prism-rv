# Linux & JIT Hot-Path Performance Optimization Design

## 1. Intent & Motivation

Phase 5 brought up upstream OpenSBI v1.8.1 + Linux 6.12.120 LTS + BusyBox 1.37.0 + ext4 `VirtIO-blk` under `--smp 1` and `--smp 3`. While `prism-rv` runs **1.5×–3.2× faster than QEMU TCG** on freestanding compute and `xv6-riscv` workloads, profiling on Linux revealed three specific bottlenecks where `prism-rv` lags `qemu-system-riscv64`:

| Workload (Apple Silicon, `--smp 1`) | `prism-rv` (baseline) | `qemu-system-riscv64` | Root Cause (from `sample` + `--stats`) |
| --- | --- | --- | --- |
| Linux cold boot to `# ` | `0.981 s` (`--smp 3`: `1.267 s`) | `0.650 s` (`--smp 3`: `0.691 s`) | `65k`–`165k` cold TBs compiled; >60% CPU in `IrOptimizer`, `asmjit` allocs, `TbCache` `unordered_map`s, and 96k one-shot `PatchDirectJump` W^X toggles |
| Single-process `sha256sum 64 MiB` | `1.357 s` (`8.39M` TLB misses) | `1.028 s` | Every `read()` flushes single-bank `SoftTlb` + `JumpCache` **4×** (`ecall`, `SUM=1`, `SUM=0`, `sret`) |
| `200× /bin/true` (`fork+exec`) | `0.484 s` | `0.381 s` | Frequent `U↔S` transitions + cold TB compile & chaining overhead |

## 2. Goals, Non-Goals, & Constraints

### Goals
- **Eliminate syscall TLB / JumpCache thrashing** on Linux `ecall` / `sstatus.SUM` / `sret` and OpenSBI `ecall` / `mret` transitions.
- **Cut cold TB compile + chaining latency** across `IrOptimizer`, `RegAlloc`, `Arm64Backend`, `TbCache`, and `Machine::RunJitSlice`.
- **Measure & document concrete before/after speedups** on Linux boot (`--smp 1` & `--smp 3`), `sha256sum 64 MiB`, `200× fork+exec`, `10× e2fsck`, and `xv6-riscv` with zero regressions.

### Non-Goals
- Replacing `asmjit` with a hand-written ARM64 emitter (Approach C — deferred).
- Changing per-hart lock-free `MAP_JIT` `CodeCache` into a shared global SMP `CodeCache` (Approach C — deferred).
- Position-independent (VA-agnostic) TB codegen for ASLR sharing.

### Constraints
- Preserve all architectural invariants: exact Sv39 permissions (`U`/`SUM`/`MXR`/`MPRV`), SMP Dekker SMC write-tag shootdown, `mstatus.FS`/`frm_invalid` TB specialization, `427/427 riscv-tests`, `test_gdb_stub.py`, `test_xv6_smp.py`, and `test_linux_boot.py`.
- Zero C++ exceptions (`throw`/`try`/`catch`) in `src/`, zero `std::vector<bool>` in new/modified code, zero compiler warnings (`-Wall -Wextra -Wpedantic`), strict `clang-format` rocksql 2-space style with logical blank lines and detailed comments.

## 3. Approaches Considered

- **Approach A (Selected — Multi-Bank SoftTLB/JumpCache + Zero-Alloc Compiler & Deferred Chaining):** Targets all top `sample` hotspots cleanly while keeping `prism-rv`'s lock-free per-hart SMP architecture intact.
- **Approach B (Runtime-Only TLB + Chaining):** Lower scope, fixes steady-state `sha256sum`, but leaves ~45% cold-boot compile latency untouched.
- **Approach C (Approach A + Hand-Written ARM64 Emitter + Shared SMP CodeCache):** Highest theoretical cold-boot ceiling, but requires rewriting the backend and adding cross-hart `CodeCache` locking/reclamation complexity.

## 4. Architecture & Detailed Design

### 4.1 4-Bank `SoftTlb` (`USER`, `SUPERVISOR`, `SUPERVISOR_SUM`, `MACHINE`)

- Extend `SoftTlb` ([soft_tlb.hpp](file:///Users/by291/devel/cpp/prism-rv/src/mmu/soft_tlb.hpp)) to hold 4 contiguous 32 KiB `SoftTlbEntry[1024]` banks (`128 KiB` total per hart):
  - `TlbBank::USER (0)`: Sv39 `data_priv == USER`.
  - `TlbBank::SUPERVISOR (1)`: Sv39 `data_priv == SUPERVISOR`, `SUM == 0`.
  - `TlbBank::SUPERVISOR_SUM (2)`: Sv39 `data_priv == SUPERVISOR`, `SUM == 1`.
  - `TlbBank::MACHINE (3)`: Bare mode (`data_priv == MACHINE` or `satp.MODE == Bare`).
- `SoftTlb::SetActiveBank(TlbBank)` switches `active_bank_` in O(1); `SoftTlb::Data()` returns the active bank's `SoftTlbEntry*`, which `Machine` / `Mmu` writes into `cpu.tlb_ptr`.
- Per-bank context tracking in `Mmu` ([mmu.hpp](file:///Users/by291/devel/cpp/prism-rv/src/mmu/mmu.hpp), [mmu.cpp](file:///Users/by291/devel/cpp/prism-rv/src/mmu/mmu.cpp)):
  - Each Sv39 bank `0..2` tracks its own `{satp, mxr, valid}` tuple. Switching between `USER`, `SUPERVISOR`, `SUPERVISOR_SUM`, and `MACHINE` **never flushes** any bank whose `{satp, mxr}` still matches.
  - `satp` change or `sfence.vma x0` flushes Sv39 banks `0..2` (`FlushSv39()`), leaving `MACHINE` bare bank intact.
  - `sfence.vma rs1` (`rs1 != 0`) flushes `vaddr` across Sv39 banks `0..2` (`FlushVaddr(vaddr)`).
  - `InvalidateAllWriteTags()` atomically clears `write_tag` across **all 4 banks** unconditionally via `std::atomic_ref` (preserving wait-free SMP Dekker SMC shootdown).
  - `ClearWriteTagAtomic(vaddr)` clears `write_tag` at `IndexFor(vaddr)` across all 4 banks so a code page cannot keep a stale `write_tag` in an inactive bank.
- `x21` (`cpu.tlb_ptr`) reload invariant: Every operation that can change active `TlbBank` (`TakeTrap`, `HelperMret`, `HelperSret`, `HelperCsr` writing `satp`/`mstatus`/`sstatus` translation bits) already exits the JIT slice (`exec_budget = 0`), so `Arm64Trampoline::Enter` reloads `x21 = cpu.tlb_ptr` before executing the next TB. `HelperCsr` / `HelperSret` / `HelperMret` / `Machine::SyncActiveTlb` immediately sync `cpu.tlb_ptr` on bank change.

### 4.2 Per-Privilege `TbCache` Vaddr & `JumpCache` Banks (`U` / `S` / `M`)

- Extend `TbCache` ([tb_cache.hpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/tb_cache.hpp), [tb_cache.cpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/tb_cache.cpp)) to keep 3 `VaddrBank`s (indexed by `PrivBank(PrivMode)`: `USER -> 0`, `SUPERVISOR -> 1`, `MACHINE -> 2`), each with its own `vaddr_slots_` + generation counter and 32 KiB `JumpCacheEntry[2048]`:
  - `SetActivePriv(PrivMode)` switches the active bank in O(1) and exposes `JumpCacheData()` for the active bank; `Machine` updates `cpu.jump_cache_ptr` on privilege transitions (`TakeTrap`, `ExecMret`, `ExecSret`, GDB priv writes).
  - **Key invariant:** Direct cross-page branches never cross privilege modes (privilege changes always exit via trap/`sret`/`mret`). Thus `ecall` (`U→S`, `S→M`), `sret` (`S→U`), `mret` (`M→S`), and `sstatus.SUM` toggles (`0↔1`) require **zero `FlushVaddrCache()` calls and zero cross-page unchaining**!
  - `FlushVaddrCache()` (called on `satp` write, `sfence.vma`, `mstatus.FS` / `frm_invalid` / `MXR` changes) invalidates all 3 `VaddrBank`s and unchains cross-page patches safely.
  - Note on `sstatus.SUM`: per RISC-V Privileged Spec §4.1.6.1, `SUM` affects data loads/stores only, never instruction fetches — toggling `sstatus.SUM` only switches `TlbBank` (`SUPERVISOR ↔ SUPERVISOR_SUM`) and sets `cpu->exec_budget = 0`, without flushing any `SoftTlb` bank or `TbCache` vaddr bank!

### 4.3 Zero-Allocation JIT Compiler Pipeline & Lean `TbCache`

1. **`IrOptimizer` ([ir_optimizer.hpp](file:///Users/by291/devel/cpp/prism-rv/src/ir/ir_optimizer.hpp), [ir_optimizer.cpp](file:///Users/by291/devel/cpp/prism-rv/src/ir/ir_optimizer.cpp)):**
   - Introduce reusable `IrOptScratch` (owned per hart in `Translator`) holding all temporary vectors (`def_count`, `branch_targets`, `const_val`, `is_const`, `is_sext32`, `is_zext32`, `copy_of`, `out`, `old_to_new`, `keep`, `live_temp`, `temp_remap`) with zero `std::vector<bool>` (using `uint8_t`).
   - Fold `MOV` propagation cleanly inside `CoalesceGprsAndInsertBarriers` (and/or run `Fold → Coalesce → Fold → DCE` without repeating the heavy second `CoalesceGprsAndInsertBarriers` pass, measuring IR quality on `compute_bench` + `xv6` + Linux to verify zero regression in generated code quality).
2. **`RegAlloc` & `Arm64Backend` ([reg_alloc.hpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/reg_alloc.hpp), [arm64_backend.hpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/arm64/arm64_backend.hpp), [arm64_backend.cpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/arm64/arm64_backend.cpp)):**
   - Add scratch-reusing overloads for `AllocateRegisters` and `AnalyzeArm64Folding`.
   - Store a persistent `asmjit::CodeHolder` (reset via `asmjit::ResetPolicy::kSoft` between TBs to reuse internal zone slabs) and `std::vector<uint8_t> emit_buf_` inside `Arm64Backend` (each hart owns its own `Arm64Backend`, so zero contention).
   - Add `bool verify_ir = true;` to `Arm64BackendConfig` (default `true` for standalone unit tests; set `false` in `Machine::Create` so production JIT skips redundant per-TB `VerifyIr` scans).
3. **`TbCache` Data-Structure Slimming ([tb_cache.hpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/tb_cache.hpp), [tb_cache.cpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/tb_cache.cpp)):**
   - Embed `TbKey key` directly inside `CompiledTb` to eliminate `tb_keys_` (`std::unordered_map`).
   - Replace `phys_map_` (`std::unordered_map<TbKey, CompiledTb*>`) with a flat open-addressed hash table (matching `vaddr_slots_`, eliminating per-TB heap node allocations and pointer-chasing cache misses).
   - Replace `JitState::patch_slot_owners` (`std::unordered_map`) with a flat open-addressed table or direct lookup via `TbCache` so `RunJitSlice` avoids `unordered_map` allocations on every compiled TB.

### 4.4 Deferred Direct Chaining for All Edges

- Generalize `JitState::cross_page_hot` in [machine.cpp](file:///Users/by291/devel/cpp/prism-rv/src/core/machine.cpp) into a lightweight direct-mapped `edge_hot` filter covering **both same-page and cross-page edges**:
  - Same-page edges chain on hit **`>= 2`** (hot loops still chain by iteration 2; one-shot cold Linux boot edges never pay `pthread_jit_write_protect_np` + `sys_icache_invalidate` + `active_patches_` insertion).
  - Cross-page edges keep threshold **`>= 4`**.

## 5. Verification & Benchmark Plan

- **Unit tests**: Add dedicated tests for 4-bank `SoftTlb` (`U`/`S`/`S+SUM`/`M` isolation, zero-flush switching, `satp`/`sfence.vma` Sv39-only flush, cross-bank SMP `InvalidateAllWriteTags` + `ClearWriteTagAtomic`), 3-bank `TbCache` (`U`/`S`/`M` `JumpCache` isolation, `SUM` zero-flush), and `IrOptScratch` / `Arm64Backend` reuse parity against `IrInterpreter`.
- **Full regression suite**: `ctest` (`prism_unit_tests` + `prism_diff_tests`), `427/427 riscv-tests`, `test_gdb_stub.py`, `test_xv6_smp.py`, `test_linux_boot.py` (`--smp 1` & `--smp 3`), `clang-format`, zero warnings, zero exceptions, zero `std::vector<bool>`.
- **Before/After Benchmarks vs. QEMU**: Re-measure Linux cold boot (`--smp 1` & `--smp 3`), `sha256sum 64 MiB`, `200× fork+exec`, `10× e2fsck` (`--smp 1` & `--smp 3`), and `xv6-riscv usertests -q`.
