# Tier 2 Architecture Design Spec — Cross-Platform JIT Infrastructure & Register Allocator Upgrade

> **Date:** 2026-12-06
> **Status:** Approved (with Lima Linux VM verification for `jit_memory_linux.cpp`)
> **Prerequisite:** Tier 1 (Tracks 1–5) completed on `main` (`d6285d5`)
> **Target Scope:** Prepare `prism-rv`'s JIT runtime, cache, build system, and register allocator for Phase 6 (`x86_64` backend + Linux host) without leaking host OS/ISA assumptions into platform-independent layers.

---

## 1. Goals & Non-Goals

### Goals
1. **Zero ARM64 / macOS leakage in platform-independent JIT & Machine layers**:
   - `TbCache`, `CodeCache`, `JitBackend`, `JitTrampoline`, `JitMemory`, and `JitExecutionEngine` contain zero Apple Silicon `MAP_JIT` assumptions, zero 4-byte aligned patch assumptions, and zero `#include "jit/arm64/..."` dependencies.
2. **Linux W^X-safe dual-mapping ready out of the box**:
   - Refactor `JitMemory` to an explicit dual-view (`ExecBase()` / `WritableBase()`) + scoped write contract, implement `jit_memory_linux.cpp` (`memfd_create` dual `RX` + `RW` mapping), and wire OS/architecture conditional compilation into `CMakeLists.txt`.
3. **Architecture-neutral variable-length patching & clean TB metadata ownership**:
   - Generalize `CodeCache` from 4-byte `PatchU32` to arbitrary-length `PatchBytes`, move backup/restore behind `JitBackend::PatchDirectJump` / `UnpatchDirectJump` + `PatchBackup`, and separate pure backend `CompiledTb` from `TbCache`-owned `CachedTb`.
4. **Prevent `x86_64` register starvation & eliminate the fatal 512B spill cap**:
   - Upgrade `RegAlloc` to half-open liveness intervals, dead-destination omission, `OpRegConstraint` (two-address `tie_dst_to_src1`, fixed-reg hints, per-op `clobber_mask`, `early_clobber_dst`), and **cold-path `MemSlowStub` live caller-saved preservation**.
   - Upgrade `Arm64Trampoline` + `Arm64Backend` to an `fp`-anchored dynamic spill frame so TBs needing `> 512` bytes never abort with `JIT_ERROR` while normal TBs (`<= 512B`) keep zero prologue/epilogue overhead.

### Non-Goals (Explicitly Deferred)
- Implementing `X86Backend` and `X86Trampoline` code generation itself (belongs to Phase 6; Tier 2 builds and unit-tests the full infrastructure + `MakeX86_64TargetRegInfo()` allocator model so Phase 6 drops straight in).
- Tier 3 on-demand work: multi-queue VirtIO, SMP GDB stop-the-world, Sv48/Sv57, `> 8` harts, typed IR / `RVV`, or CFG/multi-tier JIT.

---

## 2. Track Breakdown

Tier 2 splits cleanly into **two independently shippable tracks**, executed sequentially on `main`:

| Track | Focus | Primary Subsystems |
|---|---|---|
| **Track 6** | JIT Host OS & Host ISA Decoupling | `JitMemory`, `CodeCache`, `JitBackend`, `JitTrampoline`, `JitTarget`, `TbCache`, `Disassembler`, `JitExecutionEngine`, `CMakeLists.txt`, `vcpkg.json` |
| **Track 7** | Cross-Architecture `RegAlloc` Upgrade & Dynamic Spill Frame | `TargetRegInfo`, `RegAlloc`, `Arm64Trampoline`, `Arm64Backend` (`arm64_emitter.hpp`, `arm64_lower.cpp`, `arm64_stubs.cpp`, `arm64_backend.cpp`) |

---

## 3. Part A — Track 6: JIT Host OS & Host ISA Decoupling

### 3.1 `JitMemory`: Dual-View Mapping & Scoped Write Guard

#### Problem Today
- `JitMemory` exposes a single `Base()` pointer used for both writing and execution, plus a parameterless `JitMemory::WriteScope()` assuming macOS Apple Silicon's thread-local `MAP_JIT` W^X register (`pthread_jit_write_protect_np`).
- `TbCache` directly includes `jit/jit_memory.hpp` and instantiates `JitMemory::WriteScope`.
- On Linux (`x86_64` and `aarch64`), toggling `mprotect` on a single mapping causes TLB shootdowns and is unsafe under concurrent multi-hart execution; standard Linux W^X JIT uses dual `RX` + `RW` virtual mappings backed by one anonymous `memfd_create` file descriptor.

#### New Contract (`src/jit/jit_memory.hpp`)
```cpp
class JitMemory {
 public:
  // RAII guard enabling writes to `mem` while in scope.
  // - macOS MAP_JIT: toggles per-thread `pthread_jit_write_protect_np` with
  //   nested `thread_local` depth tracking.
  // - Linux dual-mapping: zero-cost no-op (writes always go via `WritableBase()`).
  class WriteScope {
   public:
    explicit WriteScope(JitMemory& mem) noexcept;
    ~WriteScope() noexcept;
    // Non-copyable, non-movable.
  };

  static Result<JitMemory> Create(size_t size_bytes);

  // Separate executable (`RX` on Linux, `MAP_JIT` on macOS) and writable
  // (`RW` on Linux, same address as `ExecBase()` on macOS) base pointers.
  uint8_t* ExecBase() const noexcept { return exec_base_; }
  uint8_t* WritableBase() const noexcept { return write_base_; }
  size_t Size() const noexcept { return size_; }

  // Translates an executable pointer inside `[ExecBase(), ExecBase() + Size())`
  // to its corresponding writable alias (`nullptr` if out of range).
  uint8_t* ToWritable(void* exec_ptr) const noexcept;

  // Flushes D-cache / invalidates I-cache over executable span `[exec_ptr, exec_ptr + len)`.
  static void InvalidateIcache(void* exec_ptr, size_t len) noexcept;

 private:
  uint8_t* exec_base_ = nullptr;
  uint8_t* write_base_ = nullptr;
  size_t size_ = 0;
};
```

#### Platform Implementations
| Platform | File | Allocation Strategy | `WriteScope(mem)` | `InvalidateIcache` |
|---|---|---|---|---|
| **macOS** | `src/jit/jit_memory_macos.cpp` | `mmap(..., PROT_READ\|WRITE\|EXEC, MAP_PRIVATE\|MAP_ANON\|MAP_JIT)`; `write_base_ = exec_base_` | Nested `thread_local` depth + `pthread_jit_write_protect_np(0/1)` | `sys_icache_invalidate(ptr, len)` |
| **Linux** | `src/jit/jit_memory_linux.cpp` | `memfd_create("prism-jit", MFD_CLOEXEC)` + `ftruncate` (fallback: `shm_open` + immediate `shm_unlink`) → dual `mmap(MAP_SHARED)`: `exec_base_` (`PROT_READ\|PROT_EXEC`) + `write_base_` (`PROT_READ\|PROT_WRITE`), then `close(fd)` | No-op (zero syscall overhead) | `__builtin___clear_cache(begin, end)` (no-op on `x86_64`, `dc cvau`/`ic ivau` on `aarch64`) |

- `JitMemory::~JitMemory()` unmaps `exec_base_`, and if `write_base_ != exec_base_`, also unmaps `write_base_`.
- `Arm64Trampoline::Create()` writes generated stub bytes through `memory.WritableBase()` inside `JitMemory::WriteScope(memory)` and executes from `memory.ExecBase()`.

---

### 3.2 Variable-Length Patch/Unpatch Contract (`CodeCache`, `JitBackend`, `TbCache`)

#### Problem Today
- `CodeCache::PatchU32` requires 4-byte alignment and writes a fixed `uint32_t`.
- `TbCache` bypasses `JitBackend` on unchain: it calls `std::memcpy(&orig_insn, patch_addr, 4)` directly, stores `uint32_t orig_insn`, calls `CodeCache::PatchU32`, and instantiates `JitMemory::WriteScope` directly.
- `PtrHash` (`tb_cache.cpp`) and `edge_hot_` (`execution_engine.cpp`) shift patch addresses by `>> 2`, assuming 4-byte aligned instructions.
- On `x86_64`, `jmp rel32` is **5 bytes** at arbitrary 1-byte alignment.

#### New Contract
1. **`CodeCache` (`src/jit/code_cache.{hpp,cpp}`)**:
   - Replace `PatchU32` with:
     - `Status PatchBytes(void* exec_addr, const void* data, size_t len)`: validates non-null, `len > 0`, and `[exec_addr, exec_addr + len)` within `[ExecBase(), ExecBase() + used_)`; copies into `memory_.ToWritable(exec_addr)` under `JitMemory::WriteScope(memory_)` and calls `JitMemory::InvalidateIcache(exec_addr, len)`. **No alignment restriction.**
     - `Status ReadBytes(const void* exec_addr, void* out, size_t len) const`: validates active range and reads `len` bytes from `exec_addr`.
     - `class BatchPatchScope` returned by `CodeCache::BeginBatchPatch() noexcept`: lightweight RAII wrapper holding `JitMemory::WriteScope(memory_)` so `TbCache` coalesces macOS W^X toggles across batch unchains without touching `JitMemory`.
   - `Emit(...)` writes into `memory_.WritableBase() + aligned_start`, invalidates I-cache on `memory_.ExecBase() + aligned_start`, and returns the executable pointer `memory_.ExecBase() + aligned_start`.
2. **`JitBackend` & `PatchBackup` (`src/jit/jit_backend.hpp`)**:
   ```cpp
   enum class HostArch : uint8_t {
     ARM64 = 0,
     X86_64 = 1,
   };

   // Target-opaque original instruction bytes captured before overwriting a
   // direct-chaining slot (4B on ARM64, 5B on x86_64, up to 16B).
   struct PatchBackup {
     static constexpr size_t kMaxBytes = 16;
     std::array<uint8_t, kMaxBytes> bytes{};
     uint8_t size = 0;

     bool Empty() const noexcept { return size == 0U; }
   };

   class JitBackend {
    public:
     virtual ~JitBackend() = default;
     virtual HostArch Arch() const noexcept = 0;

     virtual Result<CompiledTb> Compile(const IrBlock& block, CodeCache& cache) = 0;

     // Overwrites the direct-exit slot at `patch_addr` to branch to `target_entry`.
     // When `out_backup != nullptr && out_backup->Empty()`, captures the original
     // unpatched bytes from `cache` before overwriting.
     virtual Status PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                                    PatchBackup* out_backup = nullptr) = 0;

     // Restores a direct-exit slot previously overwritten by `PatchDirectJump`.
     virtual Status UnpatchDirectJump(CodeCache& cache, void* patch_addr,
                                      const PatchBackup& backup);
   };
   ```
   - `JitBackend::UnpatchDirectJump` provides a clean default implementation validating `!backup.Empty() && backup.size <= PatchBackup::kMaxBytes` and calling `cache.PatchBytes(patch_addr, backup.bytes.data(), backup.size)`.
   - `Arm64Backend::PatchDirectJump` validates 4-byte alignment & ±128 MiB displacement, reads 4 original bytes via `cache.ReadBytes` if requested, and writes the 32-bit `B` instruction via `cache.PatchBytes`.
3. **Architecture-Neutral Pointer Hashing**:
   - Replace `((v >> 2) * 0x9e3779b97f4a7c15ULL)` in `tb_cache.cpp::PtrHash` and `execution_engine.cpp::edge_hot_` with byte-granular avalanche hashing (`((v ^ (v >> 16)) * 0x9e3779b97f4a7c15ULL)`), preserving uniform distribution for both 4-byte ARM64 and 1-byte `x86_64` patch sites.

---

### 3.3 Separating Pure `CompiledTb` from `TbCache`-Owned `CachedTb`

#### Problem Today
- `CompiledTb` in `jit_backend.hpp` mixes 7 pure codegen outputs (`entry`, `code_size`, `start_pc`, `guest_insns`, `exit_patch_addrs`, `exit_targets`, `pcrel`) with 6 `TbCache`-private fields (`phys_page0`, `phys_page1`, `key_phys_pc`, `key_flags`, `key_priv`, `invalidated`).

#### New Boundary
- **`CompiledTb` (`src/jit/jit_backend.hpp`)**: strictly pure output of `JitBackend::Compile`:
  ```cpp
  struct CompiledTb {
    void* entry = nullptr;
    size_t code_size = 0;
    Addr start_pc = 0;
    uint32_t guest_insns = 0;
    void* exit_patch_addrs[2] = {nullptr, nullptr};
    Addr exit_targets[2] = {0, 0};
    bool pcrel = false;
  };
  ```
- **`CachedTb` (`src/jit/tb_cache.hpp`)**: cache-resident descriptor owned in `std::deque<CachedTb> tbs_`, replacing private `TbRecord`:
  ```cpp
  struct CachedTb {
    CompiledTb code{};
    uint64_t phys_page0 = kInvalidPhysPage;
    uint64_t phys_page1 = kInvalidPhysPage;
    bool invalidated = false;

   private:
    friend class TbCache;
    TbKey key_{};
    uint32_t page0_idx_ = ~uint32_t{0};
    uint32_t page1_idx_ = ~uint32_t{0};
    uint32_t straddle_idx_ = ~uint32_t{0};
  };
  ```
- Benefits:
  - `JitBackend` never sees `TbKey`, `phys_page0/1`, or `invalidated`.
  - `TbCache::Insert`, `LookupVaddr`, `LookupPhys`, `LookupPatchOwner`, `Chain`, `ClassifyChain` operate on `CachedTb` with compile-time type safety (impossible to pass an un-inserted `CompiledTb` into `Chain`).
  - Zero extra indirection (`std::deque<CachedTb>` keeps pointer stability identical to before).

---

### 3.4 `JitTrampoline` Abstraction, Process-Wide Sharing, `JitTarget` Factory, `Disassembler`, & CMake

1. **`JitTrampoline` (`src/jit/jit_trampoline.{hpp,cpp}`)**:
   - Base class with **non-virtual** `Status Enter(CpuState& cpu, void* tb_entry) const` implementing the architecture-independent lazy `instret` accounting:
     - Validates `tb_entry != nullptr`, clamps negative `exec_budget` to 0, anchors `cpu.slice_start_budget = cpu.exec_budget`, invokes protected pure-virtual `EnterRaw(CpuState& cpu, void* tb_entry) const noexcept`, folds unsigned `slice_start_budget - exec_budget` into `cpu.instret`, clamps negative overshoot, and re-anchors `slice_start_budget`.
   - Virtual accessors: `ExitEpilogueAddr()`, `EnterEntryAddr()`, `CodeSize()`, `Arch()`.
   - `Arm64Trampoline final : public JitTrampoline` implements only ARM64 stub generation and `EnterRaw`.
2. **Process-Wide Shared Trampoline + `JitTarget` Factory (`src/jit/jit_target.{hpp,cpp}`)**:
   - `Arm64Trampoline` contains strictly immutable machine code (no per-hart mutable state; `CpuState*` is passed in `x0`).
   - `GetSharedHostTrampoline()` lazily constructs and returns a single process-wide `const JitTrampoline*` (via `std::call_once`), eliminating per-hart 16 KiB `MAP_JIT` duplication. (`Arm64Trampoline::Create()` remains available for standalone unit tests.)
   - `CreateHostJitBackend(const JitTrampoline&, const RuntimeHelperTable&, JitBackendOptions)` instantiates the active host backend (`Arm64Backend` under `PRISM_HOST_ARM64`; returns `UNIMPLEMENTED` placeholder error under `PRISM_HOST_X86_64` until Phase 6).
   - `src/machine/execution_engine.cpp` drops all `#include "jit/arm64/..."` includes and holds `const JitTrampoline&`, `CodeCache`, `std::unique_ptr<JitBackend>`, and `TbCache`.
3. **`Disassembler` (`src/debug/disassembler.{hpp,cpp}`) + `vcpkg.json`**:
   - Add `"x86"` to Capstone features in `vcpkg.json` (`["arm64", "riscv", "x86"]`).
   - Add `Disassembler::DisassembleX86_64(...)` (with its own `thread_local CapstoneHandleGuard(CS_ARCH_X86, CS_MODE_64)`) and `Disassembler::DisassembleHost(HostArch arch, ...)`.
   - `JitExecutionEngine` calls `Disassembler::DisassembleHost(backend_->Arch(), ...)`.
4. **`CMakeLists.txt` OS / Host-Arch Conditional Compilation**:
   - OS check: `APPLE` → `src/jit/jit_memory_macos.cpp`; `UNIX` → `src/jit/jit_memory_linux.cpp`; else `FATAL_ERROR`.
   - Arch check (`CMAKE_SYSTEM_PROCESSOR`): `arm64|aarch64` → compile `src/jit/arm64/*.cpp` + define `PRISM_HOST_ARM64=1`; `x86_64|AMD64` → define `PRISM_HOST_X86_64=1` (backend sources wired in Phase 6).

---

## 4. Part B — Track 7: Cross-Architecture `RegAlloc` Upgrade & Dynamic Spill Frame

### 4.1 Target Register Model (`TargetRegInfo` & `OpRegConstraint`)

#### Problem Today
- `RegAlloc` treats all intervals as closed `[start, end]` (forbidding `dst` from reusing a dying `src1` → extra `mov` before nearly every `x86_64` two-address op).
- No way to express per-op fixed register preferences or clobbered registers (`RCX` variable shifts, `RAX:RDX` `MUL_H`/`DIV`/`REM` on `x86_64`).
- Dead definitions (`inst.dst` never read) still claim physical registers and evict live temps.
- Every `GUEST_LOAD`/`GUEST_STORE` is treated as a full C-ABI call site (`IrOpCanTrap`), forcing all live temps across memory accesses into `callee_saved` (only 2–3 free on `x86_64`, 6 on ARM64).

#### Upgraded `TargetRegInfo` (`src/jit/target_reg_info.hpp`)
```cpp
struct OpRegConstraint {
  uint64_t clobber_mask = 0;        // Host PhysRegs clobbered across this op (forbidden for crossing temps).
  PhysReg fixed_dst = kNoPhysReg;   // Preferred physical register for `inst.dst` (e.g., RAX/RDX).
  PhysReg fixed_src1 = kNoPhysReg;  // Preferred physical register for `inst.src1` (e.g., RAX).
  PhysReg fixed_src2 = kNoPhysReg;  // Preferred physical register for `inst.src2` (e.g., RCX).
  bool tie_dst_to_src1 = false;     // Prefer reusing dying `src1`'s PhysReg for `dst` (x86_64 2-addr).
  bool early_clobber_dst = false;   // Forbid `dst` from reusing any dying `src` of this op.
};

struct TargetRegInfo {
  std::vector<PhysReg> caller_saved;
  std::vector<PhysReg> callee_saved;
  uint32_t spill_slot_bytes = 8;

  // When true, `GUEST_LOAD`/`GUEST_STORE` are treated as cold-path calls rather
  // than hot C-ABI call sites: crossing temps may live in `caller_saved` on the
  // fast path, and `RegAllocResult` emits exact per-instruction live caller-saved
  // masks for out-of-line `MemSlowStub` save/restore.
  bool preserve_caller_saved_in_mem_slow_stub = false;

  // Per-`IrOp` register constraints ($O(1)$ array lookup, zero heap allocations).
  std::array<OpRegConstraint, static_cast<size_t>(IrOp::COUNT)> op_constraints{};
};
```

- Provide **both** `MakeArm64TargetRegInfo()` (with `preserve_caller_saved_in_mem_slow_stub = true`, `early_clobber_dst = true` on `DIV*`/`REM*`) **and** `MakeX86_64TargetRegInfo()` (SysV `x86_64` pools: `caller_saved = {RAX(0), RCX(1), RDX(2), RSI(6), RDI(7), R8(8), R9(9)}`, `callee_saved = {RBX(3), R15(15)}` with `RSP/RBP` frame, `R10/R11` scratch, `R12/R13/R14` pinned to `CpuState*`/`exec_budget`/`tlb_ptr`; `tie_dst_to_src1 = true` on 2-addr ALU/shift ops, `clobber_mask` + `fixed_*` on `DIV*`/`REM*`/`MUL_H*` (`RAX|RDX`) and variable shifts (`RCX`), `preserve_caller_saved_in_mem_slow_stub = true`) so every `x86_64` allocator rule is thoroughly unit-tested in `test_reg_alloc.cpp` immediately!

---

### 4.2 Upgraded Linear-Scan Semantics (`src/jit/reg_alloc.{hpp,cpp}`)

1. **Dead-Destination Omission**:
   - Track `read_count[t]` separately from definitions.
   - Any temporary `t` that is defined (`inst.dst == t`) but **never read** (`read_count[t] == 0`) does **not** create a `LiveInterval`, leaving `locations[t] = TempLocation{}` (`IsUnused() == true`: `!is_spilled && reg == kNoPhysReg`).
   - Temps with `read_count[t] > 0` keep full def+use coverage (preserving non-SSA redefinition safety).
   - Backend lowering (`arm64_lower.cpp`) skips pure dead definitions (0 emitted instructions) while still executing side-effecting ops (`GUEST_LOAD`, `CALL_HELPER`) and discarding their dead results (`DstReg` returns scratch, `CommitDst` is a no-op when `loc.IsUnused()`).
2. **Half-Open Intervals `[start, end)` with `early_clobber_dst` Guard**:
   - Normal intervals expire when `entry.end <= current.start` (instead of `<`), allowing `dst` defined at `i` to reuse a source register whose last read is at `i`.
   - Exception: if `target.op_constraints[block.insts[i].op].early_clobber_dst` is true, any source dying at `i` is excluded from `inst.dst`'s eligible registers (added to `inst.dst`'s `forbidden_reg_mask` or released after `inst.dst` is allocated).
   - **Spill slot coloring (`AssignSpillSlots`)** conservatively retains `slot_ends[slot] < iv.start` so spilled sources and destinations never alias the same stack slot within a single instruction lowering.
3. **Clobber Masks & Preferred Register Allocation**:
   - Record all `clobber_sites` (`{inst_idx, clobber_mask}`) where `op_constraints[op].clobber_mask != 0` (excluding `SHL*`/`SHR*` if `inst.src2` is in `elided_temps`, since immediate shifts on `x86_64` do not clobber `RCX`!).
   - For each interval `iv`, compute `iv.forbidden_reg_mask` = bitwise OR of `clobber_mask` for all `clobber_sites` strictly inside `(iv.start, iv.end)`.
   - Compute `iv.preferred_reg`:
     - If `op_constraints[def_op].fixed_dst != kNoPhysReg`, prefer `fixed_dst`.
     - Else if `op_constraints[def_op].tie_dst_to_src1` and `src1` dies at `iv.start` with an eligible register, prefer `src1`'s just-expired register!
     - Else if `iv` is read by a `fixed_src1` / `fixed_src2` op and that register is not in `iv.forbidden_reg_mask`, prefer that register.
   - `TryAllocateFree` checks `preferred_reg` first (if free, in an allowed pool, and not forbidden), then scans `caller_saved` / `callee_saved` skipping any bit set in `iv.forbidden_reg_mask`.
   - `SpillOrEvict` only considers active victims whose register is NOT in `current.forbidden_reg_mask` (and in `callee_saved` if `current.crosses_call`).
4. **Cold-Path (`MemSlowStub`) Live Caller-Saved Masks**:
   - When `target.preserve_caller_saved_in_mem_slow_stub == true`:
     - Only `IrOp::CALL_HELPER` is added to `call_sites`.
     - `GUEST_LOAD` and `GUEST_STORE` are recorded in `mem_slow_sites`.
     - After register assignment finishes, compute `out_result.mem_slow_live_caller_masks` (a `std::vector<uint64_t>` sized `block.insts.size()`, zero for non-memory instructions) and `out_result.max_mem_slow_save_bytes` (`max_popcount * slot_bytes`, 16-byte aligned).
     - For every interval `iv` assigned to a `caller_saved` physical register `r`, for every `m` in `mem_slow_sites` with `iv.start < m && m < iv.end`, set bit `(1ULL << r)` in `mem_slow_live_caller_masks[m]`.
     - Note strict inequality `iv.start < m < iv.end`: `inst.dst` (`start == m`) and dying `src1`/`src2` (`end == m`) are NOT saved.

---

### 4.3 `Arm64Backend` Cold-Path Caller-Saved Preservation & Dynamic Spill Frame

#### Stack Frame Layout (`Arm64Trampoline` + `Arm64Backend`)
```
  Low addresses
  +----------------------------------------------------------+ <-- sp (16-byte aligned!)
  | Spill Slot Area: [sp, #0 .. #spill_bytes)                |
  +----------------------------------------------------------+
  | Cold MemSlowStub Caller-Save Area:                       |
  |   [sp, #spill_bytes .. #spill_bytes + save_bytes)        |  (<= 128 B on ARM64)
  +----------------------------------------------------------+
  | (Unused padding up to 512 B on normal TBs)               |
  +----------------------------------------------------------+ <-- x29 (fp)
  | [x29, #0..#95]  Saved x29, x30, x19..x28 (96 B)          |
  +----------------------------------------------------------+ <-- caller's SP
  High addresses
```

Let `total_frame_bytes = AlignUp16(regalloc.spill_bytes_needed + regalloc.max_mem_slow_save_bytes)`.

1. **Trampoline Change (`src/jit/arm64/trampoline.cpp`)**:
   - `enter_jit` still allocates the default `kSpillFrameBytes = 512` (`sub sp, sp, #512`).
   - `exit_jit` replaces `add sp, sp, #512` with **`mov sp, x29`** (identical 1-instruction cost!). Because `x29` always points to the saved-register record, `exit_jit` safely unwinds ANY TB frame size, including mid-TB trap exits from mega-TBs!
2. **Fast Path (`total_frame_bytes <= 512`, >99.99% of TBs)**:
   - **Zero** extra prologue or epilogue instructions in the TB!
3. **Dynamic Overflow Path (`512 < total_frame_bytes <= 32768`)**:
   - At TB entry (immediately after the entry budget check `cmp x20, #0; b.le exit_budget_label`):
     - Emit `sub sp, x29, #total_frame_bytes` (1 instruction if `<= 4095` or shifted 12-bit, else `EmitMovU64(x16, total_frame_bytes); sub sp, x29, x16`).
   - Immediately before any tail-chaining transfer to another TB (`EXIT_DIRECT` patchable `B`, and `JumpCache` `br x28` hit):
     - Emit `sub sp, x29, #512` (1 instruction) so the successor TB always enters with the standard 512B frame.
   - Direct exits to `exit_jit` (`exit_budget_label`, `exit_trap_label`, unchained `direct_stub`, `indirect_exit_common`) need **no** SP restore because `exit_jit` executes `mov sp, x29`.
   - Cap maximum dynamic frame at `kMaxDynamicSpillFrameBytes = 32768` (4,096 8-byte slots, keeping every 8-byte slot offset `<= 32760`, which fits ARM64's single-instruction `[sp, #imm]` unsigned 12-bit scaled offset range).
4. **Cold-Path `MemSlowStub` Save/Restore Protocol (`src/jit/arm64/arm64_stubs.cpp`)**:
   Inside each `MemSlowStub` with `live_mask = regalloc.mem_slow_live_caller_masks[stub.inst_idx]`:
   1. **Save** every register `r` with `(live_mask >> r) & 1` into `[sp, #spill_bytes + k*8]`:
      - Use `stp r_a, r_b, [sp, #off]` whenever `off <= 504` (ARM64 signed 7-bit scaled-by-8 `stp` immediate max) and a pair is available; fall back to `str r, [sp, #off]` for odd tails or mega-TB offsets `504 < off <= 32760`.
      - Because we write to fixed offsets inside the TB frame rather than pushing onto `sp`:
        - `sp` never shifts (spill loads inside `EmitMoveArgsToCAbi` remain exact!).
        - A helper trap (`cbnz w16, ctx.exit_trap_label`) exits cleanly to `exit_jit` with zero stack leak!
   2. Run `EmitMoveArgsToCAbi(..., /*zero_unused=*/false)` + setup `packed_arg`/`guest_pc` + `EmitHelperBlrAndTrapCheck(...)`.
   3. For `GUEST_LOAD`:
      - If `(live_mask & (1ULL << 0)) != 0` (another live temp owns `x0`), move `load_slow`'s return value `mov x16, x0` BEFORE restoring `live_mask`, then restore all saved registers via `ldp`/`ldr` from `[sp, #spill_bytes + k*8]`, and finally `ctx.CommitDst(inst.dst, x16)`.
      - Otherwise restore `live_mask` first, then `ctx.CommitDst(inst.dst, x0)` (which is a no-op if `inst.dst` is `IsUnused()`).
   4. For `GUEST_STORE`: restore all saved registers via `ldp`/`ldr` from `[sp, #spill_bytes + k*8]`.
   5. Branch back to `stub.resume_label`.

---

## 5. Verification & Test Plan

### Track 6 Tests
- **`test_jit_runtime.cpp`**:
  - `JitMemory`: `ExecBase()`, `WritableBase()`, `ToWritable()`, nested `WriteScope(mem)`, move semantics.
  - `CodeCache`: `PatchBytes` & `ReadBytes` at arbitrary 1-byte/4-byte/5-byte alignments and lengths (including boundary/out-of-range rejections), `BeginBatchPatch()`.
  - `JitTrampoline`: `Arm64Trampoline::Create()` + `GetSharedHostTrampoline()` process-wide sharing and `Enter()` `instret` accounting.
- **`test_chaining.cpp`**:
  - Variable-length `PatchBackup` capture/restore via mock `JitBackend` simulating **5-byte unaligned `x86_64` `jmp rel32` patches** inside `TbCache::Chain` / `FlushVaddrCache` / `InvalidatePhysPage`!
  - Pure `CompiledTb` vs `CachedTb` isolation.
- **`test_core.cpp`**:
  - `Disassembler::DisassembleX86_64` and `Disassembler::DisassembleHost(HostArch::ARM64 / X86_64)` repeated + multi-threaded tests.
- **Linux Native Verification via Dedicated Lima VM**:
  - Create a fresh, dedicated Lima Linux VM (`prism-linux`, never touching existing user VMs), natively compile & execute a Linux verification harness covering `jit_memory_linux.cpp` (`memfd_create` dual `RX`+`RW` mapping, `ExecBase() != WritableBase()`, `ToWritable()`, `WriteScope` no-op, I-cache flush, executable code invocation, `CodeCache::Emit`/`PatchBytes`/`ReadBytes`), and stop (keep, do not delete) `prism-linux` afterward so future Linux / Phase 6 testing can reuse it.

### Track 7 Tests
- **`test_reg_alloc.cpp`**:
  - Dead-destination temps produce `IsUnused()` without consuming registers or evicting live temps.
  - Half-open `[start, end)` reuses dying `src` register; `early_clobber_dst` blocks reuse.
  - `MakeX86_64TargetRegInfo()` tests: `tie_dst_to_src1` coalescing (`dst == src1`), `RAX|RDX` clobber avoidance across `DIV`/`REM`/`MUL_H`, `RCX` clobber avoidance across non-elided shifts (and no clobber when shift amount is elided!), and cold-path `GUEST_LOAD`/`GUEST_STORE` keeping crossing temps in `caller_saved` with exact `mem_slow_live_caller_masks`.
- **`test_jit_runtime.cpp`**:
  - **Cold-path `MemSlowStub` live caller-saved preservation**: construct a block with 12 live temps crossing `GUEST_LOAD` and `GUEST_STORE` (proving several live in `x0..x15` including `x0`!), verify:
    1. Fast-path SoftTLB hit preserves all 12 temps with 0 slow-path calls.
    2. Slow-path SoftTLB miss (`load_slow` + `store_slow` that aggressively clobber `x0..x15`) preserves all 12 temps (including live `x0`!) AND commits the exact loaded value into `inst.dst`.
    3. Mid-TB trap inside `MemSlowStub` unwinds cleanly via `exit_jit` with exact `instret`/`pc`/`trap_pending`.
  - **Dynamic spill frame (`> 512B`)**: construct a synthetic mega-TB forcing `> 70` simultaneous spilled temps (`spill_bytes > 560B > 512B`), verify it compiles without `JIT_ERROR`, executes accurately across a `CALL_HELPER` and direct-chained exit into a normal TB, and preserves every single spilled value!
- **Full Regression Gate (after each Track)**:
  - `clang-format --dry-run --Werror`, Release CTest, Debug CTest (`#ifndef NDEBUG` active), ASan+UBSan CTest, 430 fast system tests (`riscv-tests` + GDB + Linux boot), `test_xv6_smp.py`, plus fresh `pro` whole-branch code review.

---

## 6. Key Design Decisions for User Confirmation

1. **Two Tracks (Track 6 → Track 7)**: Implement, verify, and review Track 6 first, then Track 7 (matching our proven Tier 1 cadence).
2. **`CodeCache::PatchU32` removal**: Fully replace with `CodeCache::PatchBytes` (and update the 2 unit test call sites + `Arm64Backend::PatchDirectJump`) so no 4-byte assumption survives anywhere in `CodeCache`.
3. **Linux `jit_memory_linux.cpp` verification**: Create a dedicated Lima Linux VM (`prism-linux`, leaving all existing user VMs untouched) during Track 6 verification to natively compile and execute `jit_memory_linux.cpp` + `code_cache.cpp` (dual-mapped `RX`/`RW` allocation, patching, and execution), then stop and retain `prism-linux` for future Linux / Phase 6 testing.
4. **Spill-frame dynamic strategy**: Keep `kDefaultSpillFrameBytes = 512` in `enter_jit` (0% overhead on normal TBs), switch `exit_jit` to `mov sp, x29`, and emit `sub sp, x29, #total_frame_bytes` / restore `sub sp, x29, #512` only on rare mega-TBs (`512 < total_frame_bytes <= 32768`).
