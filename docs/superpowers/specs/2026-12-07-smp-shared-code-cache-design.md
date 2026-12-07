# SMP Shared `CodeCache` & Physical TB Pool (`SharedTbStore`) Design

**Date:** 2026-12-07
**Status:** Approved
**Scope:** Eliminate multi-hart duplicate JIT compilation (`--smp > 1`) by introducing a shared `CodeCache` + shared physical Translation Block store (`SharedTbStore`) with lock-free per-hart virtual-address / `JumpCache` banks, atomic same-page direct chaining across ARM64 and `x86_64`, and a deadlock-free safepoint flush barrier.

---

## 1. Intent & Why

Fresh head-to-head benchmarks against `qemu-system-riscv64 11.1.4` on Apple Silicon ARM64 (`scripts/bench-qemu.sh`, commit `7f38d54`) show that `prism-rv` already matches or beats QEMU on **4 of 5** Linux workloads (`boot1` `0.99×`, `10× e2fsck` `0.95×`, `200× /bin/true` `0.96×`, `sha256sum 64 MiB` `0.69×`), leaving **one single open performance gap**:

- **P1 — Linux cold boot (`--smp 3`):** `0.910 s` vs. QEMU `0.725 s` (**`1.25×`**).

Profiling (`--stats` + macOS `sample`) pinpointed the exact root cause:
- `--smp 1` compiles **`71,334` TBs** (`527 ms` active CPU → `0.674 s` wall).
- `--smp 3` compiles **`139,439` TBs** (`+68,105` redundant TBs, almost `2×`; `813 ms` summed serial active CPU → `0.910 s` wall) because every hart currently owns a private `CodeCache` and `TbCache`. As Linux schedules boot threads and `insmod` across CPUs `0..2`, identical kernel and BusyBox TBs are cold-compiled 2–3 times.

Introducing a shared `CodeCache` + physical TB store for `--smp > 1` (matching QEMU MTTCG's `tb_ctx` architecture) cuts redundant compilation from $O(N)$ to $O(1)$ across `--smp 2..8` while preserving zero-lock execution on every hart's hot path and zero overhead on `--smp 1`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Eliminate Multi-Hart Duplicate Compilation:** Share one `CodeCache` (default `64 MiB`, matching QEMU's `ram_size / 4` sizing for `256 MiB` guests and staying well within ARM64's `±128 MiB` `B` range) and one physical TB lookup pool (`SharedTbStore`) across all harts when `num_harts > 1`.
- **Parallel Lock-Free Compilation:** Compile IR into thread-private position-independent machine-code bytes (`JitBackend::CompileToBuffer`) completely outside any shared lock; take `SharedTbStore::mu_` only for the sub-microsecond `CodeCache::Emit` + `phys_table_` insertion (re-checking `phys_table_` under the lock to discard duplicate races without wasting code bytes).
- **Zero-Lock Per-Hart Hot Execution:** Keep each hart's 3-bank `PrivVaddrBank` (`vaddr_slots` + `JumpCacheEntry[2048]`) and `edge_hot` table 100% hart-private and lock-free.
- **Cross-Platform Atomic Direct Chaining:** Allow `SAME_PAGE` direct chaining on shared TBs using 4-byte aligned `std::atomic_ref<uint32_t>` instruction/displacement writes on both ARM64 (`B imm26`) and `x86_64` (4-byte-aligned `0xE9 <disp32>` displacement operand, matching QEMU `tcg/i386`). Disallow `CROSS_PAGE` direct chaining in shared SMP mode so `FlushVaddrCache()` stays 100% lock-free per hart with zero cross-process `satp` aliasing hazards.
- **Deadlock-Free Safepoint `FlushAll` & Warm Reboot:** Coordinate full `SharedTbStore` resets (on `CodeCache` exhaustion) through a lightweight `SmpCoordinator` safepoint barrier that accounts for active harts, WFI-parked harts, concurrent flush requesters, and shutdown (`RequestStop`).
- **Zero Regression on `--smp 1` & Parallel SMP Workloads:** Keep `--smp 1` on its existing unshared lock-free `TbCache` path, and verify `boot3` improvement without regressing `boot1`, `xv6 --smp 3`, `427/427 riscv-tests`, Linux 6.12 tests, or ASan/UBSan.

### Non-Goals
- Replacing `asmjit` with a hand-written ARM64 emitter (separate orthogonal optimization tracked independently).
- Enabling cross-page direct chaining across multiple harts in SMP mode.
- Changing single-hart (`--smp 1`) `TbCache` locking or memory footprint.

### Anti-Goals
- **No UAF on Concurrent Execution:** Never reset or overwrite active `CodeCache` bytes while any remote hart may be inside `trampoline_.Enter(...)`. SMC `InvalidatePhysPage` only unlinks from `phys_table_`, unchains incoming edges, and sets `invalidated = true` (atomic), leaving code bytes intact until a safepoint `FlushAll`.
- **No Non-Atomic Cross-Core Code Patching:** Never perform unaligned multi-byte `memcpy` over a jump instruction that another core may concurrently fetch and execute.
- **No Global Lock on Hot Execution:** Never acquire `SharedTbStore::mu_` on `LookupVaddr`, `BindVaddr`, `UpdateJumpCache`, `SetActivePriv`, `FlushVaddrCache`, or `trampoline_.Enter`.

---

## 3. Hard Constraints & Codebase Facts

Verified directly in this repository:
1. **Position-Independent Codegen Already Exists:** Both `Arm64Backend::Compile` ([arm64_backend.cpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/arm64/arm64_backend.cpp#L150-L164)) and `X86_64Backend::Compile` ([x86_64_backend.cpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/x86_64/x86_64_backend.cpp#L153-L167)) already call `code.relocateToBase(0)` and flatten into thread-private `s.emit_buf` before calling `cache.Emit(..., 16)`. Splitting out `CompileToBuffer(const IrBlock&)` requires zero changes to lowering or register allocation.
2. **W^X Memory Semantics:**
   - **macOS ARM64 (`MAP_JIT`):** `pthread_jit_write_protect_np` is strictly **per-thread** ([jit_memory_macos.cpp](file:///Users/by291/devel/cpp/prism-rv/src/jit/jit_memory_macos.cpp#L43-L60)). Toggling write mode on Thread A while Thread B executes earlier TBs in the same `MAP_JIT` region is safe; `sys_icache_invalidate` broadcasts `dc cvau` + `ic ivau` to the Point of Unification across all cores.
   - **Linux (`memfd_create` dual RX/RW views):** Writes occur on `write_base_` (`RW`) while all cores execute from `exec_base_` (`RX`); `__builtin___clear_cache` emits AArch64 cache maintenance (and is a no-op on coherent `x86_64`).
3. **Atomic Direct-Jump Encoding:**
   - **ARM64:** Direct exit slots are 4-byte aligned `B direct_stub` (`0x14xxxxxx`) patched to `B target` (`0x14yyyyyy`). ARMv8 ARM §B2.2.5 explicitly guarantees concurrent modification and execution safety for aligned 32-bit `B` instructions.
   - **`x86_64`:** Direct exit slots are 5-byte `0xE9 <disp32>` (`jmp rel32`). Byte `0` (`0xE9`) never changes between unpatched and patched states; aligning `patch_addr + 1` to a 4-byte boundary (0–3 `nop` bytes before `a.bind(direct_patch_labels[slot])` in `x86_64_lower.cpp`, given 16-byte aligned TB entry) guarantees the 4-byte `<disp32>` never crosses a 4-byte/cache-line boundary and updates via a single 32-bit atomic store.
4. **Build Flags:** `prism_jit` needs `-fno-strict-aliasing` (or `std::atomic_ref<uint32_t>` over `uint32_t*` aligned writable code buffer; add `-fno-strict-aliasing` to `prism_jit` matching `prism_mmu`/`prism_devices`/`prism_runtime`).

---

## 4. Approaches Considered

| Approach | Description | Trade-offs |
|---|---|---|
| **S1 — Split `SharedTbStore` + Per-Hart Lock-Free `Vaddr/JumpCache` (Selected)** | Only `--smp > 1` attaches a machine-owned `SharedTbStore` (shared `CodeCache`, `phys_table_`, `CachedTb` deque, `page_tbs_`, `active_patches_`, `patch_owner_table_`). Each hart keeps private lock-free 3-bank `PrivVaddrBank` (`vaddr_slots` + `JumpCache`), `Translator`, `JitBackend`, and `edge_hot`. `CompileToBuffer` runs lock-free; `SAME_PAGE` chaining patches atomically; `CodeCache` exhaustion uses a safepoint barrier. | Zero lock contention on hot execution & vaddr flushes; parallel compilation of distinct TBs; eliminates ~50%–85% redundant SMP compilation; `--smp 1` untouched. Moderate implementation complexity (~600 lines + thorough SMP stress tests). |
| **S2 — Coarse Global Mutex Around Existing `TbCache`** | Wrap `TbCache` with one `std::mutex` shared by all harts. | Simple, but serializes `LookupVaddr`, `UpdateJumpCache`, `FlushVaddrCache`, and `TranslateBlock` across cores and causes cross-hart `JumpCache` thrashing, regressing parallel workloads (`xv6 --smp 3`). |

**Decision:** Selected **S1**.

---

## 5. Detailed Design

### 5.1 `CodeCache` Atomic Patching & `JitBackend::CompileToBuffer`

1. **`CodeCache::PatchU32Atomic(void* exec_addr, uint32_t value)`** (`src/jit/code_cache.{hpp,cpp}`):
   - Validates `ContainsActiveSpan(exec_addr, sizeof(uint32_t))` and `(reinterpret_cast<uintptr_t>(exec_addr) % 4U) == 0U`.
   - Enters `JitMemory::WriteScope`, computes `auto* w = reinterpret_cast<uint32_t*>(memory_.ToWritable(exec_addr))`, executes `std::atomic_ref<uint32_t>(*w).store(value, std::memory_order_release)`, and calls `JitMemory::InvalidateIcache(exec_addr, sizeof(uint32_t))`.
   - Add `-fno-strict-aliasing` to `prism_jit` in `CMakeLists.txt`.

2. **Atomic `PatchDirectJump` / `UnpatchDirectJump`:**
   - **ARM64 (`src/jit/arm64/arm64_backend.cpp`):** Use `cache.PatchU32Atomic(patch_addr, insn)` in both `PatchDirectJump` and `UnpatchDirectJump` (4-byte aligned `B imm26`).
   - **`x86_64` (`src/jit/x86_64/x86_64_lower.cpp` & `x86_64_backend.cpp`):**
     - In `x86_64_lower.cpp` right before `a.bind(ctx.direct_patch_labels[slot])`: emit `pad = (3U - (a.offset() % 4U)) % 4U` single-byte `nop`s so `(patch_off + 1) % 4 == 0`.
     - In `X86_64Backend::PatchDirectJump`: assert `(reinterpret_cast<uintptr_t>(patch_addr) + 1U) % 4U == 0U` (and byte 0 is `0xE9`), capture 5-byte `PatchBackup`, and update `patch_addr + 1` via `cache.PatchU32Atomic(static_cast<uint8_t*>(patch_addr) + 1, static_cast<uint32_t>(rel32))`.
     - Override `X86_64Backend::UnpatchDirectJump`: extract `uint32_t orig_rel32` from `backup.bytes[1..4]` and call `cache.PatchU32Atomic(static_cast<uint8_t*>(patch_addr) + 1, orig_rel32)` so unpatching is equally atomic on `x86_64`!

3. **`JitBackend::CompileToBuffer(const IrBlock& block)`** (`src/jit/jit_backend.hpp`):
   - Introduce `PreparedTb` struct:
     ```cpp
     struct PreparedTb {
       std::span<const uint8_t> bytes;  // Valid inside backend's scratch until next compile.
       Addr start_pc = 0;
       uint32_t guest_insns = 0;
       uint32_t exit_patch_offsets[2] = {0, 0};
       bool exit_slot_used[2] = {false, false};
       Addr exit_targets[2] = {0, 0};
       bool pcrel = false;
     };
     ```
   - Implement `CompileToBuffer(const IrBlock&)` in `Arm64Backend` and `X86_64Backend` (returning `PreparedTb` referencing `s.emit_buf`), and provide a shared `JitBackend::Materialize(const PreparedTb&, CodeCache&)` helper used by both `Compile(block, cache)` and `SharedTbStore::EmitAndInsert(...)`.

### 5.2 `CachedTb` Thread-Safety & `SharedTbStore` (`src/jit/shared_tb_store.{hpp,cpp}`)

1. **`CachedTb::invalidated` Atomicity:**
   - Replace `bool invalidated = false;` in `CachedTb` with `std::atomic<bool> invalidated{false};` (or provide `IsInvalidated()` / `MarkInvalidated()` with acquire/release ordering so lock-free readers on `vaddr_slots` / `RunSlice` never race with concurrent `InvalidatePhysPage` writers!). Note: `std::deque<CachedTb>` emplaced in-place (`emplace_back`) supports non-movable `std::atomic<bool>` cleanly.

2. **`SharedTbStore` State & API (`src/jit/shared_tb_store.{hpp,cpp}`):**
   - Owns (protected by `std::mutex mu_`):
     - `CodeCache code_cache_` (default `64 MiB`).
     - `JitBackend& patch_backend_` (stateless `PatchDirectJump` / `UnpatchDirectJump` dispatcher — `PatchDirectJump`/`UnpatchDirectJump` touch zero mutable backend state!).
     - `AddressSpace& bus_` (used strictly to set/clear the dedicated shared-store residency bit `kSharedCodePageBit = 31` under `mu_`).
     - Pointer-stable `std::deque<CachedTb> tbs_`.
     - Open-addressed `phys_table_` (`SharedTbKey{TbKey base, uint64_t phys_page1}` → `CachedTb*`). Keying on `phys_page1` (`kInvalidPhysPage` for non-straddles; `paddr2 & ~kPageMask` for `0x...FFE` straddles) eliminates cross-process COW straddle aliasing while keeping `FlushVaddr` 100% per-hart lock-free (`straddle_tbs_` is not needed in `SharedTbStore`).
     - Open-addressed `patch_owner_table_` (`patch_addr` → `{CachedTb*, slot}`).
     - `page_tbs_` (`phys_page_base` → `std::vector<CachedTb*>` covering both `phys_page0` and `phys_page1`).
     - `active_patches_` and `incoming_patches_` (same-page edges only!).
   - Atomic counters readable without lock:
     - `std::atomic<uint64_t> flush_gen_{0}` (incremented on every `FlushAll()`).
     - `std::atomic<uint64_t> smc_write_seq_{0}` (**unconditionally** incremented under `mu_` on every `InvalidatePhysPage()`, even when `page_tbs_` has 0 TBs on that page, so a concurrent lock-free compile cannot publish stale pre-SMC guest bytes!).
     - `std::atomic<uint64_t> page_inv_gen_{0}` (incremented on every `InvalidatePhysPage()` that invalidates `>= 1` TB).
     - `std::atomic<uint64_t> compiled_count_{0}`, `chain_count_{0}`, `page_invalidation_count_{0}`.
   - Public methods:
     - `CachedTb* LookupPhys(const SharedTbKey& key, uint64_t vaddr, bool allow_pcrel)` — acquires `mu_`, probes `phys_table_`, checks `!tb->IsInvalidated()` and `(allow_pcrel || tb->code.start_pc == vaddr)`, returns `CachedTb*` (or `nullptr`).
     - `std::pair<CachedTb*, uint8_t> LookupPatchOwner(void* patch_addr)` — acquires `mu_`, probes `patch_owner_table_`, returns `{tb, slot}` if `!tb->IsInvalidated()`.
     - `enum class EmitStatus { INSERTED, HIT_EXISTING, RETRY_STALE, CACHE_FULL };`
     - `struct EmitResult { EmitStatus status; CachedTb* tb = nullptr; };`
     - `EmitResult EmitAndInsert(const SharedTbKey& key, const PreparedTb& prepared, uint64_t expected_flush_gen, uint64_t expected_smc_seq)`:
       - Acquires `mu_`.
       - If `flush_gen_.load(relaxed) != expected_flush_gen || smc_write_seq_.load(relaxed) != expected_smc_seq`: returns `{EmitStatus::RETRY_STALE, nullptr}` (caller re-marks code pages and re-translates fresh bytes without double-flushing or publishing stale SMC bytes!).
       - Re-checks `phys_table_` for `key` (race deduplication: if another hart just inserted a matching non-invalidated TB with `prepared.pcrel || hit->code.start_pc == prepared.start_pc`, returns `{EmitStatus::HIT_EXISTING, hit}` immediately without touching `code_cache_`!).
       - Calls `JitBackend::Materialize(prepared, code_cache_)`. If `compiled.entry == nullptr`, returns `{EmitStatus::CACHE_FULL, nullptr}` (signals caller to trigger safepoint flush!).
       - Emplaces `CachedTb` into `tbs_`, registers in `phys_table_`, `patch_owner_table_`, and `page_tbs_` (`phys_page0` and optional `phys_page1`), marks `bus_.MarkCodePage(page, kSharedCodePageBit)` on `phys_page0` (and `phys_page1` if valid) so `bus_.IsCodePage(P)` can NEVER drop to `false` while `SharedTbStore` holds live TBs on `P`, and returns `{EmitStatus::INSERTED, &rec}`.
     - `Status ChainSamePage(CachedTb& from_tb, uint8_t slot, const CachedTb& to_tb, uint64_t expected_flush_gen)`:
       - Acquires `mu_`.
       - Re-checks `flush_gen_ == expected_flush_gen`, `!from_tb.IsInvalidated()`, `!to_tb.IsInvalidated()`, and `TbCache::ClassifyChain(from_tb, to_tb) == TbCache::ChainKind::SAME_PAGE`. If not eligible (e.g., concurrently invalidated), returns `Status::Ok()` as a harmless no-op.
       - Patches via `patch_backend_.PatchDirectJump(code_cache_, patch_addr, to_tb.code.entry, &backup)` and records in `active_patches_` / `incoming_patches_`.
     - `size_t InvalidatePhysPage(uint64_t paddr)`:
       - Acquires `mu_`.
       - Unconditionally increments `smc_write_seq_.fetch_add(1U, std::memory_order_release)`.
       - Finds all TBs on `page_base = paddr & ~kPageMask`, opens `CodeCache::BatchPatchScope`, unchains all incoming patches targeting each invalidated TB and outgoing patches owned by it (using atomic `UnpatchDirectJump`), marks `rec.MarkInvalidated()`, removes from `phys_table_`, `patch_owner_table_`, and `page_tbs_`, increments `page_inv_gen_` & `page_invalidation_count_`.
       - Clears `bus_.UnmarkCodePage(page_base, kSharedCodePageBit)` under `mu_` (now guaranteed 0 live TBs remain on `page_base` in `SharedTbStore`).
       - Leaves `tbs_` storage and `code_cache_` bytes untouched so remote harts mid-execution finish safely!
     - `void FlushAll()` (MUST ONLY be called at a global safepoint or while single-threaded during warm reboot!):
       - Acquires `mu_`.
       - Calls `code_cache_.Reset()`, clears `tbs_`, `phys_table_`, `patch_owner_table_`, `page_tbs_`, `active_patches_`, `incoming_patches_`, clears `bus_.ClearAllCodePages(kSharedCodePageBit)`, and increments `flush_gen_` & `smc_write_seq_`.

### 5.3 Per-Hart Local `Vaddr` / `JumpCache` Layer (`JitExecutionEngine`)

- Extract or reuse `PrivVaddrBank[3]` (`LocalVaddrCache` helper or inside `JitExecutionEngine` when `shared_store_ != nullptr`):
  - When `shared_store_ == nullptr` (`--smp 1`): `JitExecutionEngine` owns private `CodeCache` + `TbCache` identically to today (**zero behavior or performance change for `--smp 1`**!).
  - When `shared_store_ != nullptr` (`--smp > 1`):
    - Each hart's `JitExecutionEngine` owns:
      - `std::unique_ptr<JitBackend> backend_` (private scratch/asmjit for lock-free `CompileToBuffer`).
      - 3-bank `LocalVaddrCache` (`vaddr_slots` + `JumpCache[2048]` per privilege mode, 100% lock-free).
      - `uint64_t seen_flush_gen_ = 0` and `uint64_t seen_page_inv_gen_ = 0`.
      - Private `edge_hot_` table.
    - Before `LookupVaddr(pc)` in `ResolveTb`:
      - If `hart.has_pending_smc.load(std::memory_order_acquire)` → drain `pending_smc_pages` first so `local_vaddr_` is never stale on `DIRECT_UNCHAINED` / `INDIRECT_MISS` hops.
      - If `seen_flush_gen_ != shared_store_->FlushGen()` → `local_vaddr_.FlushAll()` and update `seen_flush_gen_`.
    - On `LookupVaddr(pc)` hit:
      - Check `!hit->IsInvalidated()` (acquire load). If invalidated, treat as miss (and clear/overwrite slot on re-bind).
    - On `LookupVaddr(pc)` miss (in a bounded retry loop for `RETRY_STALE` / `CACHE_FULL`):
      1. Translate VA → PA via `hart.mmu.Translate(...)`, mark code page(s) via `callbacks_.mark_code_page` (setting this hart's own bit `0..7` in `AddressSpace` and checking `0x...FFE` straddle `phys_page1`).
      2. Capture `const uint64_t gen = shared_store_->FlushGen();` and `const uint64_t smc_seq = shared_store_->SmcWriteSeq();` **BEFORE** reading guest bytes / probing `SharedTbStore`.
      3. Build `SharedTbKey{TbKey{tr.paddr, hart.cpu.priv, spec.ToRaw()}, straddle_page1}` and probe `shared_store_->LookupPhys(shared_key, pc, spec.pcrel)`:
         - **FAST SHARED HIT!** Bind into `local_vaddr_` (`BindVaddr(pc, *hit)`), return `hit` — **ZERO `TranslateBlock`, ZERO `OptimizeIr`, ZERO `AllocateRegisters`, ZERO `asmjit`, ZERO `CodeCache::Emit`, ZERO I-cache flush!**
      4. On shared miss:
         - Run `TranslateBlock` + `backend_->CompileToBuffer(block)` **completely outside `shared_store_` lock!**
         - Call `EmitResult res = shared_store_->EmitAndInsert(shared_key, prepared, gen, smc_seq)`.
         - `INSERTED`: `++hart.stats.tbs_compiled`, bind in `local_vaddr_`, return `res.tb`.
         - `HIT_EXISTING`: bind in `local_vaddr_`, return `res.tb` (discarding our redundant local buffer).
         - `RETRY_STALE`: another hart performed an SMC write or `FlushAll` while we compiled; flush `local_vaddr_` if `FlushGen()` changed, re-mark code pages, and loop to re-translate fresh guest bytes!
         - `CACHE_FULL`: call `callbacks_.request_shared_flush(hart)` (executes safepoint `SharedTbStore::FlushAll()` + clears all per-hart & shared code-page masks), flush `local_vaddr_`, and loop to re-mark & compile cleanly!
    - Direct chaining in `RunSlice`:
      - Only `TbCache::ChainKind::SAME_PAGE` is eligible when `shared_store_ != nullptr` (threshold `hits >= 2`). Calls `shared_store_->ChainSamePage(*owner_tb, owner_slot, *target_tb, flush_gen)`.
    - `FlushVaddr(hart)`: clears ONLY `local_vaddr_` (100% lock-free, never touches `shared_store_`!).
    - `InvalidatePhysPage(hart, page_base)`: clears `local_vaddr_` (since `SharedTbStore::InvalidatePhysPage` is invoked once globally inside `SmpCoordinator::BroadcastCodePageWrite` before queueing per-hart `pending_smc_pages`!).

### 5.4 `SmpCoordinator` Safepoint Protocol & Shared SMC Coordination

1. **SMC Ordering & `AddressSpace` Shared Residency Bit (`BroadcastCodePageWrite`):**
   - `AddressSpace` (`src/mmu/address_space.{hpp,cpp}`) reserves bit `31` (`kSharedCodePageBit = 31U`, outside `0..kMaxHarts-1`) in `code_page_harts_` exclusively for `SharedTbStore` residency (`MarkCodePage`/`UnmarkCodePage`/`ClearAllCodePages` accept `bit < 32`). Because `IsCodePage(P)` tests `(code_page_harts_[page] != 0)`, `IsCodePage(P)` stays `true` whenever ANY live TB on `P` resides in `SharedTbStore`, even if individual harts unmark their own bit `0..7` during `DrainPendingSmc`.
   - When `shared_store_ != nullptr` in `BroadcastCodePageWrite(paddr, origin_hart_id)`:
     1. Fast-path check: if `board_.Bus().CodePageHartMask(page_base) == 0U`, return immediately (normal data writes pay zero mutex overhead).
     2. Call `shared_store_->InvalidatePhysPage(page_base)` (under `mu_`: unconditionally bumps `smc_write_seq_`, marks all shared TBs on `page_base` invalidated, unchains incoming/outgoing edges, and clears bit `31`).
     3. **Re-load** `const uint32_t hart_mask = board_.Bus().CodePageHartMask(page_base) & ((uint32_t{1} << harts_.size()) - 1U);` **AFTER** `shared_store_->InvalidatePhysPage` so any hart that concurrently marked `page_base` and bound `local_vaddr_` just before invalidation is guaranteed to receive its `pending_smc_pages` flush!
     4. For each hart bit in `hart_mask`: flush `local_vaddr_` + unmark bit synchronously on `origin_hart_id`, and queue `pending_smc_pages` on remote harts.
   - **Why this ordering is exact:** Because `shared_store_->InvalidatePhysPage` runs and increments `smc_write_seq_` BEFORE reloading `hart_mask` and BEFORE any hart can complete `EmitAndInsert`, no hart can ever publish a stale pre-SMC TB or retain a stale `JumpCache` entry!

2. **Deadlock-Free Safepoint Barrier (`SmpCoordinator`):**
   - State protected by `std::mutex safepoint_mu_` + `std::condition_variable safepoint_cv_`:
     - `std::atomic<bool> safepoint_requested_{false}`
     - `uint32_t total_active_harts_ = 0` (initialized to `harts_.size()` in `ResetRunState`/`PrepareForReboot`; decremented by `MarkHartExited()` when any hart exits `RunHartLoop`!).
     - `uint32_t parked_harts_ = 0`
   - **Integration points (4 tiny calls):**
     1. `RunHartLoop` top of loop (and right after `RunSlice` returns): `smp_->CheckSafepoint();` — fast path is a single `if (!safepoint_requested_.load(acquire)) return;` (1 instruction, zero overhead!).
     2. `RunSlice` hop loop: if `callbacks_.safepoint_requested && callbacks_.safepoint_requested()` → `break;` (so a hart running a long chained slice exits within `<= slice_budget` = `4096` insns, ~2 µs!).
     3. `HandleWfiIdle`: right before `wake_cv_.wait_for(...)`, call `EnterWfiSafepoint()` (`++parked_harts_; safepoint_cv_.notify_all();`), and right after `wake_cv_.wait_for(...)` returns, call `LeaveWfiSafepoint()` (waits while `safepoint_requested_`, then `--parked_harts_`). Lock ordering: NEVER hold `wake_mu_` while acquiring `safepoint_mu_`? Wait — to prevent lock-order inversion between `wake_mu_` and `safepoint_mu_`, **NEVER nest them**:
        - Wait: if we call `EnterWfiSafepoint()` *before* locking `wake_mu_`, and `LeaveWfiSafepoint()` *after* unlocking `wake_mu_`, then `safepoint_mu_` and `wake_mu_` are **100% disjoint (never nested!)**!
        - Verify race safety when disjoint:
          - Hart B does `EnterWfiSafepoint()` (`++parked_harts_`) → acquires `wake_mu_` → sleeps on `wake_cv_`. Hart B is ALREADY out of JIT code before `EnterWfiSafepoint()`, and cannot re-enter JIT code until after `LeaveWfiSafepoint()` (which blocks until `!safepoint_requested_`)!
          - Leader Hart A sets `safepoint_requested_ = true` under `safepoint_mu_`, releases nothing needed for `wake_mu_`? Wait: Leader can call `NotifyWakeAll()` *before* or *after* checking `parked_harts_`, never holding `safepoint_mu_` while calling `NotifyWakeAll()` — OR since Hart B ALREADY incremented `parked_harts_` before sleeping in WFI, Leader doesn't even need to wake WFI harts to reach `parked_harts_ == total_active_harts_`!!
          - **WHOA!! Verify that!** If Hart B is in WFI, `parked_harts_` ALREADY includes Hart B! Leader doesn't even need to touch `wake_mu_` at all! Hart B simply stays peacefully asleep in WFI while Leader flushes `SharedTbStore`, and if Hart B happens to wake up mid-flush, `LeaveWfiSafepoint()` waits on `safepoint_cv_` until Leader finishes!
          - **ZERO lock nesting between `safepoint_mu_` and `wake_mu_`! Mathematically deadlock-free!**
     4. `RunHartLoop` exit (RAII guard `HartExitGuard` inside `Machine::Run`): calls `smp_->MarkHartExited()` (`--total_active_harts_; safepoint_cv_.notify_all();`) so a stopping/erroring hart can never stall a concurrent safepoint!
   - `RunAtSafepoint(std::function<void()> action)`:
     - Acquires `safepoint_mu_`.
     - If `safepoint_requested_` is already `true` (another hart is already leading a flush): increment `++parked_harts_; safepoint_cv_.notify_all();`, wait until `!safepoint_requested_`, `--parked_harts_`, return `false`.
     - Otherwise become leader: `safepoint_requested_.store(true, release); ++parked_harts_;`, wait on `safepoint_cv_` until `parked_harts_ >= total_active_harts_`.
     - Run `action()` while all sibling harts are guaranteed parked outside JIT code!
     - Set `safepoint_requested_.store(false, release); --parked_harts_; safepoint_cv_.notify_all();`, return `true`.
   - **Warm Reboot (`Machine::PerformWarmReboot()`):** Already executes single-threaded after all worker threads have been joined, so it simply calls `shared_tb_store_->FlushAll()` directly!

---

## 6. Verification & Benchmark Plan

1. **Unit Tests (`tests/unit/test_shared_tb_store.cpp` + `tests/unit/test_chaining.cpp`):**
   - `AtomicDirectJumpPatching`: verifies ARM64 4-byte `B` and `x86_64` 4-byte aligned `jmp+1` `disp32` atomic patch/unpatch round-trip.
   - `SharedTbStore` deduplication, same-page chaining, cross-page rejection (`DISALLOWED`), SMC `InvalidatePhysPage` (preserving code bytes + unchaining incoming edges), and `FlushAll` generation bump.
   - **4-Hart Tiny-Cache Safepoint Stress Test (`64 KiB` `SharedTbStore`):** Runs 4 concurrent harts hammering distinct & overlapping code pages + WFI + SMC writes + forced repeated `CodeCache` exhaustion flushes under **Release, Debug, and ASan+UBSan** — proving zero deadlocks, zero data races, and zero UAF!
2. **Full Regression Gate:**
   - `clang-format --dry-run --Werror`, zero compiler warnings across Release / Debug / ASan+UBSan.
   - Full CTest (Release, Debug, ASan+UBSan).
   - `427/427 riscv-tests`, `test_gdb_stub.py`, `8/8 test_linux_boot.py` (`--smp 1` & `--smp 3`), and `test_xv6_smp.py` (`--smp 3`).
3. **Head-to-Head Benchmark Verification (`./scripts/bench-qemu.sh`):**
   - Re-measure all 5 Linux workloads (`boot1`, `boot3`, `e2fsck`, `sha256`, `forkexec`) + `boot3 --stats` (`tbs_compiled`) and update `docs/QEMU_GAPS.md` with exact before/after numbers!

---

## 7. Items Left to the Builder

- Exact helper class name for the per-hart 3-bank virtual address / `JumpCache` container (`LocalVaddrCache` vs. reusing a factored sub-struct of `TbCache`).
- Exact initial bucket capacities for `SharedTbStore`'s `phys_table_` and `patch_owner_table_` (matching `TbCache`'s existing power-of-2 growth policy).
