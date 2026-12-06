# `prism-rv` Phase 2 — JIT Performance & Compiler Depth Design

- **Date**: 2026-12-06
- **Status**: Approved
- **Prerequisite**: Phase 1 complete (`7822397`, `docs/ROADMAP.md` committed in `0d216fe`)

---

## 1. Intent & Why

Phase 1 delivered a clean, spec-accurate ARM64 JIT emulator that passes `riscv-tests` (`335/335`) and boots upstream MIT `xv6-riscv` (`CPUS=1`) through full `usertests`. However, real Phase 1 profiling against `qemu-system-riscv64` exposed two clear, high-ROI performance bottlenecks:

1. **Full `CodeCache` flush thrashing on OS workloads:** During `xv6` `usertests -q` (`29.46B` guest insns), `prism-rv` compiled `1,677,470` TBs and triggered **`3,534` full 64 MiB `CodeCache` flushes** (`65.0 s` vs QEMU `43.6 s`, `1.54x`), worsening on full `usertests` to `440 s` vs QEMU `144 s` (`3.05x`, `191 MIPS`). The root cause is in `src/core/machine.cpp`: `on_code_page_write` ignores `paddr`, invokes `FlushAllJit()` (wiping all kernel and user TBs), and never unmarks reused physical pages in `AddressSpace`.
2. **Avoidable per-instruction and per-TB hot-path overhead in `Arm64Backend`:**
   - Every immediate ALU/shift/branch (`ADDI`, `ANDI`, `SLLI`, `BEQ r, x0`, `LD off(sp)`) materializes a `CONST_I64` into an ARM64 register before operating.
   - Every `GUEST_LOAD`/`GUEST_STORE` fast-path hit reloads `tlb_ptr` from `[x19, #kTlbPtrOffset]` and unconditionally executes a 3-instruction `tlb_hits++` sequence even when `--stats` is off.
   - Every `EXIT_DIRECT` and `EXIT_INDIRECT` executes a 3-instruction `ldr/add/str cpu.instret` sequence on every chained TB transition.
   - Every `EXIT_INDIRECT` (`JumpCache` hit — `102M+` hits in `usertests -q`) unconditionally stores `cpu.pc` and `cpu.next_pc` before probing `JumpCache`, even though neither field is read on a hit.

Phase 2 eliminates these bottlenecks cleanly (Roadmap Option A) **without** introducing the complexity of a multi-tier CFG/Trace JIT.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Page-granular TB invalidation (`InvalidatePhysPage`)**: Invalidate and unchain only TBs residing on a modified 4 KiB physical page, and unmark that physical page in `AddressSpace` so reused data/stack pages regain native SoftTLB write fast-path speed immediately.
- **ARM64 immediate folding & NZCV flag reuse**: Fold single-use `CONST_I64` operands directly into ARM64 immediate instructions (`add/sub #imm12`, `lsl/lsr/asr #shamt`, ARM64 logical bitmask immediates, `cmp #imm`/`cbz`/`cbnz`), elide dead `CONST_I64` temps before register allocation, and reuse live ARM64 NZCV flags from `SET_COND` across flag-preserving `WRITE_GPR` (`str`) so real RV64 `slt/slti + beq/bne` idioms lower directly to `b.<cc>` without redundant `cmp`/`cbnz`.
- **Hot-path micro-optimizations**:
  1. Pin callee-saved `x21` to `tlb_ptr` inside `Arm64Trampoline`.
  2. Lazy `instret` accounting using signed `x20` (`exec_budget`) delta across chained TBs, preserving 100% bit-exact `minstret`/`instret` parity with `IrInterpreter`.
  3. Move `cpu.pc` / `cpu.next_pc` stores out of the `JumpCache` hit fast path into the out-of-line miss/budget stub.
  4. Gate inline `tlb_hits++` / `indirect_cache_hits++` emission behind an opt-in `--inline-stats` flag (off by default, even when `--stats` is passed, so timed benchmarks measure pure un-instrumented JIT speed while still reporting `guest_insns`, `wall_sec`, `mips`, `tbs_compiled`, `tlb_misses`, `direct_chain_hits`, `code_cache_flushes`, and `page_invalidations`).
- **Self-contained compute microbenchmark suite**: Add a freestanding RV64IMAC integer compute benchmark (sieve, matrix/CRC/pointer-chasing/string workload) runnable on both `prism-rv` and `qemu-system-riscv64` via `tests/system/benchmark_qemu.py --workload compute`.
- **Measurable exit criteria**:
  - Full `xv6` `usertests` wall time **≤ 1.6x** of `qemu-system-riscv64` (down from `3.05x`), with full `CodeCache` flushes reduced from `3,500+` to near `0`.
  - Compute benchmark throughput **≥ 60%** of `qemu-system-riscv64` TCG.
  - Zero regressions: `ctest` 100%, `riscv-tests` **335 / 335** (`jit` + `ir-interp`), IR-vs-JIT differential parity 100%, zero C++ exceptions in `src/`, zero compiler warnings.

### Non-Goals (Deferred to Phase 2.5+ / Later Roadmap Phases)
- Multi-tier compilation or cross-basic-block Trace / Superblock formation (requires CFG SSA, side-exit deoptimization snapshots, and multi-page trace tracking).
- Changing the ~39-op platform-independent IR opcode set or altering `IrInterpreter` semantics.
- Adding `F`/`D` floating point, GDB stub, SMP, or x86_64 backend (Phases 3–6).

### Anti-Goals
- Sacrificing bit-exact `minstret`/`instret` or precise mid-TB trap semantics for speed.
- Breaking `SoftTlb` / SMC / `0x...FFE` straddle / Sv39 cross-page unchaining soundness.
- Introducing C++ exceptions or violating `prism-rv`'s 4-space `PascalCase` / `SCREAMING_SNAKE_CASE` / `Status`/`Result<T>` conventions.

---

## 3. Approaches Considered

1. **Approach A (Selected): Page-Granular Invalidation + Single-TB ARM64 Lowering & Hot-Path Optimization**
   - *Design*: Keep the clean single-TB flat IR pipeline; eliminate full `CodeCache` thrashing via per-page TB invalidation + reverse edge unchaining; fold immediates and fuse compare-branches inside `Arm64Backend`; remove per-TB `instret` stores, per-load `tlb_ptr` reloads, redundant `JumpCache`-hit PC stores, and unconditional stats increments.
   - *Trade-offs*: High ROI, bounded complexity (~6 clean tasks), preserves simple precise exceptions and fast compile latency ideal for OS workloads (`xv6`), mirrors QEMU TCG's real engineering philosophy.

2. **Approach B (Deferred to Optional Phase 2.5): Tiered JIT + Cross-Block Superblock / Trace Compilation**
   - *Design*: Add profiling counters, multi-block trace recording, CFG liveness, cross-block register allocation, and side-exit state reconstruction stubs.
   - *Trade-offs*: Higher peak ceiling on long compute loops, but 3–4x compiler complexity, high debugging risk for precise Sv39 faults at side exits, and lower ROI on short-lived `xv6` `fork`/`exec` workloads until Approach A's thrashing and hot-path overheads are removed first.

---

## 4. Detailed Design

### 4.1 Page-Granular TB Invalidation (`AddressSpace`, `TbCache`, `Machine`)

1. **`AddressSpace::UnmarkCodePage(uint64_t paddr)`** (`src/mmu/address_space.{hpp,cpp}`):
   - Clears the single 4 KiB page bit in `code_page_bitmap_` for `paddr & ~kPageMask`.
   - When `xv6` frees a user text page and reuses it as stack/heap/page-table memory, clearing this bit allows subsequent `Mmu::Store` calls to re-install `SoftTlbEntry::write_tag` and return to native fast-path stores.

2. **Per-Page & Reverse-Edge Indexing in `TbCache`** (`src/jit/jit_backend.hpp`, `src/jit/tb_cache.{hpp,cpp}`):
   - Extend `CompiledTb` with:
     - `TbKey key{}` (canonical physical lookup key for O(1) removal from `phys_map_`)
     - `uint64_t phys_page0 = kInvalidPhysPage` and `uint64_t phys_page1 = kInvalidPhysPage` (`phys_page1` populated only for `0x...FFE` page-straddling 32-bit instructions)
     - `bool invalidated = false` (allows O(1) stale-owner detection in `Machine`'s `patch_slot_owners` without scanning!)
   - Add two indices inside `TbCache`:
     - `std::unordered_map<uint64_t, std::vector<CompiledTb*>> page_tbs_`: maps 4 KiB aligned physical page address → live `CompiledTb*`s touching that page.
     - `std::unordered_map<void*, std::vector<void*>> incoming_patches_`: maps `target_entry` → list of `patch_addr`s currently patched to branch to `target_entry`.
   - `TbCache::InvalidatePhysPage(uint64_t paddr)` (returns `size_t` count of invalidated TBs):
     1. Align `page = paddr & ~kPageMask`. Look up `page_tbs_.find(page)`; if absent, return `0`.
     2. Open a single `JitMemory::WriteScope` for all branch restores.
     3. For each `CompiledTb* tb` on `page`:
        - Skip if already `tb->invalidated`.
        - Set `tb->invalidated = true`.
        - Erase `tb->key` from `phys_map_`.
        - If `tb->phys_page1 != kInvalidPhysPage`, detach `tb` from its sibling page in `page_tbs_` (so `page_tbs_` holds no dead pointers) and from `straddle_phys_keys_`.
        - **Unchain all incoming edges**: for each `patch_addr` in `incoming_patches_[tb->entry]`, look up `active_patches_[patch_addr]`, restore `orig_insn` via `CodeCache::PatchU32` (re-enabling `B direct_stub`), and erase `patch_addr` from `active_patches_`. Erase `tb->entry` from `incoming_patches_`.
        - **Detach all outgoing edges**: for `slot` in `{0, 1}`, if `tb->exit_patch_addrs[slot]` is in `active_patches_`, remove it from its target's `incoming_patches_` list and erase it from `active_patches_`.
     4. Erase `page` from `page_tbs_`.
     5. Call `InvalidateVaddrSlots()` (O(1) generation bump) and `ClearJumpCache()` (fast 32 KiB reset) so no virtual lookup or inline `JumpCache` entry can ever dispatch an invalidated TB.
     6. Increment `page_invalidation_count_` (and `ExecStats::page_invalidations` if stats pointer is set).
     - **Important**: `CodeCache` is **NOT** reset during `InvalidatePhysPage`. Dead code bytes stay harmlessly unreachable until `CodeCache` (64 MiB) eventually fills up, at which point `FlushAll()` reclaims the entire buffer cleanly.
     - **Self-modifying current TB safety**: Because `CodeCache` bytes are not overwritten, if the currently executing TB writes to its own page via `helper_store_slow`, its remaining bytes stay valid until TB exit, `cpu_.exec_budget` is set to `0` (forcing immediate dispatcher return), and all self-chaining/incoming edges are already restored so the stale TB can never be entered again.

3. **Machine Integration (`src/core/machine.cpp`)**:
   - Replace `FlushAllJit()` inside both `virtio_blk_` and `mmu_` `on_code_page_write` callbacks with `InvalidateCodePage(paddr)`:
     1. Calls `jit_->tb_cache.InvalidatePhysPage(paddr)`.
     2. Calls `bus_.UnmarkCodePage(paddr)`.
     3. Syncs `cpu_.exec_budget = 0` (via `HelperSync` / budget zeroing) so execution returns to the dispatcher immediately.
   - Note: `Mmu::HandleStoreTlbAndSmc` already invalidates the matching `SoftTlb` `write_tag` before invoking `on_code_page_write`; once `UnmarkCodePage(paddr)` runs, the *next* store to that page finds `!bus_.IsCodePage(paddr)` and installs `SoftTlb::write_tag` cleanly!
   - When `Machine::RunJitSlice` attempts `TbCache::Chain(*owner_tb, owner_slot, *next_tb)`: check `!owner_tb->invalidated && !next_tb->invalidated` in addition to `flush_gen` and `vflush_gen` (and track `page_invalidation_count()` so chaining is skipped if an invalidation occurred mid-slice).
   - Add `page_invalidations` to `ExecStats` and `--stats` output.

### 4.2 ARM64 Immediate Folding & Live-NZCV Branch Fusion (`RegAlloc`, `Arm64Backend`)

Keep the platform-independent IR (`src/ir/*`) unchanged so `IrInterpreter` and `IrVerifier` stay completely untouched!

1. **Backend Immediate-Folding Pre-Pass (`AnalyzeArm64Folding`)** in `src/jit/arm64/arm64_backend.cpp`:
   - Scans the verified, optimized `IrBlock` once:
     - Computes `def_count[t]`, `use_count[t]`, and `const_val[t]` for every `IrOp::CONST_I64` with `def_count[t] == 1`.
     - **Immediate folding eligibility** (a `CONST_I64` temp `c` is elided iff `def_count[c] == 1`, `use_count[c] >= 1`, and **every** use of `c` is in a foldable immediate slot!):
       - `ADD`, `SUB`, `ADD_W`, `SUB_W`: `src2` (or `src1` for commutative `ADD`/`ADD_W`) fits unsigned 12-bit `0..4095`, shifted `(imm & ~0xFFF000ULL) == 0`, or negated `-4095..-1` (flipping `add`↔`sub`).
       - `SHL`, `SHR_U`, `SHR_S`: `src2` is constant (`shamt = val & 63`) → immediate `lsl`/`lsr`/`asr` (note `shamt == 0` emits `mov`).
       - `SHL_W`, `SHR_UW`, `SHR_SW`: `src2` is constant (`shamt = val & 31`) → immediate 32-bit `lsl`/`lsr`/`asr` + `sxtw`.
       - `AND`, `OR`, `XOR`: `src2` (or `src1` since commutative) is a valid 64-bit ARM64 logical bitmask immediate (`asmjit::arm::Utils::isLogicalImm(val, 64)` or dedicated helper verified against `asmjit`).
       - `SET_COND`, `BRANCH_COND`: `src2` (or `src1` with inverted condition) fits `0..4095` (`cmp a1, #imm`) or `-4095..-1` (`cmn a1, #-imm`); and for `BRANCH_COND` with `EQ`/`NE` against `0`, emits single-instruction **`cbz` / `cbnz`**!
   - **Register Allocator Elision Hook (`RegAlloc`)**:
     - Extend `AllocateRegisters(const IrBlock& block, const TargetRegInfo& target, const std::vector<bool>* elided_temps = nullptr)` (default `nullptr` preserves full backward compatibility for all existing callers and tests!).
     - Any temp with `(*elided_temps)[t] == true` is skipped by `RegAlloc` (no physical register or spill slot consumed!), dramatically cutting register pressure and spill traffic in `Arm64Backend`.

2. **Live-NZCV Flag Reuse Across `SET_COND` → `WRITE_GPR` → `BRANCH_COND` (Builder-Review Call)**:
   - In real translated RV64 code (`slti a0, a1, 10; bne a0, x0, target`), `SET_COND`'s result temp `d` is consumed by **both** `WRITE_GPR(a0, d)` (to commit architectural `a0` before TB exit) and `BRANCH_COND(NE/EQ, d, 0, target)` — so `use_count[d] >= 2` and `SET_COND` cannot be deleted.
   - Instead, `Arm64Backend` tracks `struct LiveNzcv { IrTemp temp = kInvalidTemp; CondCode cc = CondCode::EQ; };` during emission:
     - `SET_COND(cc, a, b)` emits `cmp a, b` (or immediate `cmp`/`cmn`) + `cset d, cc` and sets `live_nzcv = {d, cc}`.
     - Flag-preserving IR ops (`WRITE_GPR` `str`, `READ_GPR` `ldr`, `MOV`, `CONST_I64` `movz`/`movk`, `SEXT32`/`ZEXT32`, non-flag ALU `add`/`sub`/`and`/`orr`/`eor`/`lsl`/`lsr`/`asr`/`mul`) leave `live_nzcv` intact (unless they redefine `live_nzcv.temp`!); any op that clobbers NZCV (`CALL_HELPER`, `GUEST_LOAD`, `GUEST_STORE`, `DIV*`/`REM*`, `SET_COND`, `BRANCH_COND`, or a branch-target label!) clears `live_nzcv.temp = kInvalidTemp`.
     - When `BRANCH_COND(EQ/NE, d, 0, target)` executes while `live_nzcv.temp == d`: emit **`b.<cc> target`** (for `NE 0`) or **`b.<InvertCc(cc)> target`** (for `EQ 0`) directly — zero `cmp`, zero `cbz`/`cbnz`, and works cleanly on real RV64 `slt/slti + beq/bne` sequences!

### 4.3 Hot-Path Micro-Optimizations (`CpuState`, `Arm64Trampoline`, `Arm64Backend`, `Machine`)

1. **Pinned `x21` = `tlb_ptr` in `Arm64Trampoline`**:
   - Update `MakeArm64TargetRegInfo()`: callee-saved allocatable pool becomes `x22`–`x27` (6 callee-saved regs; `x21` is reserved alongside `x19` = `CpuState*`, `x20` = `exec_budget`).
   - `Arm64Trampoline::Enter` loads `x21 = [x19, #kTlbPtrOffset]` once on JIT entry.
   - `Arm64Backend`'s inline SoftTLB fast path indexes `x21` directly (`add x16, x21, x17, lsl #5`), removing `ldr x16, [x19, #kTlbPtrOffset]` from **every single guest load and store**!
   - Guard with `cbz x21, slow_label` ONLY if `tlb_ptr` could be null? Wait — in `Arm64Trampoline::Enter`, if `cpu.tlb_ptr == nullptr` (only in synthetic unit tests without a `SoftTlb`), `Arm64Backend` can either check `cbz x21, slow_label` OR (even better, zero hot-path overhead!) `SoftTlb` / `Arm64Trampoline` can load a static shared all-invalid dummy `SoftTlbEntry[1024]` table when `cpu.tlb_ptr == nullptr` so `x21` is **NEVER NULL** inside JIT code and the fast path needs **ZERO null checks**! (Proposal — ultra-clean!)

2. **Lazy `instret` Accounting via Signed `x20` (`exec_budget`) Delta**:
   - Change `CpuState::exec_budget` to `int64_t exec_budget = 0;` and add `int64_t slice_start_budget = 0;` (standard-layout POD, `< 4 KiB`).
   - On `Arm64Trampoline::Enter(cpu, tb_entry)`:
     - Sets `cpu.slice_start_budget = cpu.exec_budget` (clamped `>= 0`).
     - Loads `x20 = cpu.exec_budget`.
   - At every TB entry (`tb.entry`): `cmp x20, #0; b.le exit_budget` (handles `<= 0`).
   - At every `EXIT_DIRECT`:
     - Emits ONLY `subs x20, x20, #retired` (single instruction, NO clamp, NO `ldr/add/str cpu.instret`!) followed by the patchable `b direct_stub`.
   - At every `EXIT_INDIRECT`:
     - Emits ONLY `subs x20, x20, #retired; b.le exit_indirect_budget` (2 instructions total!) before probing `JumpCache`!
   - At `Arm64Trampoline` `exit_epilogue` (returning to C++):
     - Stores `x20` to `cpu.exec_budget`, restores registers, returns to C++.
     - Inside `Arm64Trampoline::Enter` right after the native call returns:
       ```cpp
       const int64_t delta = cpu.slice_start_budget - cpu.exec_budget;
       if (delta > 0) {
           cpu.instret += static_cast<uint64_t>(delta);
       }
       if (cpu.exec_budget < 0) {
           cpu.exec_budget = 0;
       }
       cpu.slice_start_budget = cpu.exec_budget;
       ```
   - **Cold Helper / Slow-Path Sync (`EmitHelperBlrAndTrapCheck`)**:
     - Before `blr` to ANY C++ helper (`CallHelper`, `helper_load_slow`, `helper_store_slow`):
       - Emit inline helper sync: compute `delta = cpu.slice_start_budget - x20`, add `delta` to `cpu.instret`, store `x20` to `cpu.exec_budget`, store `x20` to `cpu.slice_start_budget`.
       - Call `blr x16`.
       - After `blr`: reload `x20 = cpu.exec_budget`, store `x20` to `cpu.slice_start_budget`!
       - **Why this is 100% exact even when `helper_csr` reads/writes `minstret` or `helper_mret`/`helper_wfi` zeroes `exec_budget`:**
         - Before `blr`: `cpu.instret` holds the exact retired count of all prior TBs in the slice, so `helper_csr` reading `minstret` sees `cpu.instret + insns_so_far`, and `raise_trap` adds `insns_so_far` to the exact prior `cpu.instret`!
         - If `helper_csr` writes `minstret` or `helper_wfi`/`helper_mret` sets `cpu.exec_budget = 0`, setting `slice_start_budget = x20` right after `blr` ensures `Enter`'s epilogue delta is `0` (zero double-counting and zero clobbering of written `minstret`!).
         - And if `cpu.trap_pending` is set, `exit_trap_label` jumps straight to `exit_epilogue` where `delta == 0`, preserving `raise_trap`'s exact `cpu.instret`!

3. **Defer `pc`/`next_pc` Stores Out of `JumpCache` Hit Fast Path**:
   - In `IrOp::EXIT_INDIRECT`, keep `next_pc` in `x0`, skip `str x0, [x19, #kPcOffset]` and `str x0, [x19, #kNextPcOffset]` on the inline `JumpCache` hit path, and move both stores into `exit_indirect_common` (only executed on `JumpCache` miss or budget expiry).

4. **Stats-Gated Inline Counters (`Arm64BackendConfig` & `--inline-stats`, Builder-Review Call)**:
   - Add `struct Arm64BackendConfig { bool enable_inline_stats = false; };` to `Arm64Backend` and `bool enable_inline_stats = false;` to `MachineConfig`, exposed via a dedicated CLI flag `--inline-stats` (separate from `--stats`!).
   - `--stats` prints all zero-overhead runtime stats (`guest_insns`, `wall_sec`, `mips`, `tbs_compiled`, `tlb_misses`, `direct_chain_hits`, `code_cache_flushes`, `page_invalidations`), while leaving `enable_inline_stats = false` so timed benchmark runs (`benchmark_qemu.py`) run **pure un-instrumented JIT code** with zero per-load `tlb_hits++` / per-ret `indirect_cache_hits++` overhead.
   - Passing `--inline-stats` (implies `--stats` or paired with `--stats`) emits the inline `tlb_hits++` and `indirect_cache_hits++` ARM64 counters so SoftTLB hit rate and `JumpCache` hit counts remain inspectable on demand (and `benchmark_qemu.py` supports `--inline-stats` when hit-rate telemetry is wanted).

### 4.4 Compute Microbenchmark Suite (`tests/system/workloads/compute_bench.c` & `benchmark_qemu.py`)

- Add a compact, self-contained, zero-dependency freestanding C benchmark `tests/system/workloads/compute_bench.c` + minimal `start.S` + `link.ld` (compiled on the fly by `benchmark_qemu.py` using `riscv64-elf-gcc -O2 -march=rv64imac_zicsr_zifencei -mabi=lp64` into a temp directory — never committing compiled ELF binaries to git!).
- Benchmark workload mixes 4 representative integer kernels (producing a deterministic checksum verified on both `prism-rv` and `qemu-system-riscv64`!):
  1. Sieve of Eratosthenes (branch + byte memory + loops)
  2. Integer matrix multiply (multiply-accumulate + strided loads/stores)
  3. CRC32 / bit-twiddling hash (shifts, XORs, immediate masks)
  4. Linked-list / indirect function-pointer dispatch (pointer chasing + `JumpCache` / `JALR`)
- Prints checksum + `rdinstret` over `UART0` (`0x10000000`) and exits cleanly via BOTH `tohost = 1` (for `prism-rv --htif`) and `sifive_test` (`0x100000` write `0x5555`, for `qemu-system-riscv64` clean poweroff — also add a tiny 15-line `SifiveTest` MMIO device at `0x100000` or use `--htif` on `prism-rv` and `-device` / `0x100000` on QEMU; actually adding a tiny optional `0x100000` `sifive_test` poweroff hook in `Machine` lets the EXACT SAME binary exit cleanly on BOTH `prism-rv` and `qemu-system-riscv64` with zero special flags, AND prepares for Phase 5 Linux `poweroff`!).

---

## 5. Verification Plan

1. **Unit tests (`tests/unit/`)**:
   - `TbCache::InvalidatePhysPage`: verifies only target-page TBs are invalidated, sibling-page TBs remain cached and chained, incoming direct branches are restored to `orig_insn`, `0x...FFE` straddle TBs on either page are invalidated, `AddressSpace::UnmarkCodePage` restores fast-path `write_tag`, and self-modifying current TB exits cleanly and re-translates.
   - `RegAlloc` with `elided_temps`: verifies elided constants consume zero physical registers/spill slots.
   - `Arm64Trampoline` with pinned `x21` (`tlb_ptr`) + null-`tlb_ptr` dummy fallback + lazy `instret` delta (including negative `exec_budget` overshoot and helper `minstret` write!).
2. **IR-vs-JIT Differential Tests (`tests/diff/test_ir_vs_jit.cpp`)**:
   - Immediate-folded `ADD`/`SUB`/`ADD_W`/`SUB_W` (positive, negative, shifted 12-bit, out-of-range fallback), immediate shifts (`0`, `1`, `31`, `63`, `65`), ARM64 logical bitmask immediates (valid and invalid bitmasks), fused `SET_COND + BRANCH_COND` (all 6 `CondCode`s + `cbz`/`cbnz`), lazy `instret` exact parity across chained TBs, mid-TB traps, `csrr minstret`, and `csrw minstret`!
3. **System Regression & Benchmark (`tests/system/`)**:
   - `riscv-tests`: **335 / 335** (`jit` + `ir-interp`).
   - `xv6-riscv` (`CPUS=1`): `usertests -q` and full `usertests` (`ALL TESTS PASSED`), comparing wall time, MIPS, and `CodeCache` flush count before vs after Phase 2 and against `qemu-system-riscv64`.
   - Compute microbenchmark (`--workload compute`): checksum parity + side-by-side MIPS vs `qemu-system-riscv64`.
