# `prism-rv` Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `prism-rv`, a C++20 QEMU-inspired RISC-V full-system JIT emulator on macOS Apple Silicon (ARM64) that passes official `riscv-tests` (`RV64IMAC + Zicsr + Zifencei + Zicntr + Sstc`) and boots unmodified upstream MIT `xv6-riscv` (`CPUS=1`) through `usertests` with benchmarked JIT performance.

**Architecture:** Modular RISC-V frontend (`IsaConfig` + decoupled `RvcDecoder` + declarative per-extension 32-bit decode tables) translates basic blocks into a platform-independent ~38-op flat IR, verified and optimized (intra-TB GPR caching, constant folding, DCE), then either evaluated by a ~200-line reference `IrInterpreter` (differential testing oracle) or compiled by a linear-scan register allocator + `Arm64Backend` (using `asmjit::a64::Assembler`) into a `MAP_JIT` `CodeCache` with inline SoftTLB fast paths and direct/indirect block chaining. Full-system execution runs on a QEMU `virt`-compatible machine (`CLINT` + `Sstc`, `PLIC`, `NS16550A` UART, `VirtIO-MMIO` v2 block device, 128 MiB DRAM).

**Tech Stack:** C++20 (Apple Clang 21), CMake + Ninja, `vcpkg` manifest (`asmjit`, `capstone`, `spdlog`, `fmt`, `cli11`, `elfio`, `gtest`), Python 3 + `pytest` (`pip` / `.venv` for system/differential/benchmark runners).

**Spec:** [docs/superpowers/specs/2026-12-06-prism-rv-jit-emulator-design.md](../specs/2026-12-06-prism-rv-jit-emulator-design.md)

## Global Constraints

- **Host & Standard:** macOS ARM64 (Apple Silicon), Apple Clang 21, `-std=c++20`, CMake + Ninja, `vcpkg` manifest mode (`VCPKG_ROOT=/Users/by291/vcpkg`).
- **macOS JIT Security:** Allocate executable code via `MAP_JIT`; toggle `pthread_jit_write_protect_np(false)` before writes/patches and `true` before execution; call `sys_icache_invalidate` after every emit or branch patch; isolate OS primitives in `JitMemory`.
- **`asmjit` Boundary:** Use strictly `asmjit::a64::Assembler` + `CodeHolder` for instruction encoding and label binding; **never** use `asmjit::a64::Compiler`.
- **No Standalone RV Interpreter:** Only the IR-level `IrInterpreter` (consuming frontend-produced `IrBlock`) is allowed for testing/differential verification; never duplicate RISC-V instruction semantics outside `src/frontend/`.
- **Code Style & Learning Comments:** Maintain `.clang-format`; separate distinct logical phases inside functions with clear blank lines; write detailed explanatory comments covering *why*, architectural invariants, RISC-V/ARM64 ABI rules, SoftTLB bit layouts, and subtle edge cases.
- **Polyglot Testing:** Use C++ `gtest` for white-box unit & in-process IR-vs-JIT differential tests; use Python 3 + `pytest` (`pip` via `.venv` + `tests/system/requirements.txt`) for `riscv-tests`, headless `xv6-riscv` `usertests`, and QEMU benchmarking.
- **Phase 1 ISA & Exclusions:** `rv64imac_zicsr_zifencei_zicntr_sstc`; read-only `misa`, 0 hardware debug triggers (`tselect`/`tdata1`), non-enforcing `pmpcfg*`/`pmpaddr*` storage; explicit exclusion table for out-of-scope privilege tests in the Python `riscv-tests` runner.

## Review Focus

1. **Cross-page unaligned memory access & cross-page 32-bit instruction fetch (with `Ext::C`):** A 64-bit load at `0x...ffc` or 32-bit instruction at `0x...ffe` spans two 4 KiB pages that may map to discontiguous physical pages or fault on the second page — SoftTLB fast path must reject cross-page accesses to slow path, and TB translation must never straddle a page boundary (reporting the faulting second page in `mtval`/`stval`). *(Pinned in Tasks 4, 7, 10)*
2. **Self-modifying code / code-page writes & `fence.i` / `sfence.vma` invalidation:** Overwriting a physical page containing compiled TBs (via guest stores or VirtIO DMA during `xv6` `exec()`) must clear `write_vpn` fast-path entries / trap to slow path, flush stale TBs, and unchain all direct branches pointing into invalidated code. *(Pinned in Tasks 4, 11)*
3. **Precise architectural state on mid-TB traps:** A mid-TB `GuestLoad`/`GuestStore`/`CallHelper` fault must commit all prior modified GPRs, leave subsequent instructions unexecuted, and populate exact faulting `mepc`/`sepc`, `mtval`/`stval`, and `minstret`. *(Pinned in Tasks 3, 10)*
4. **RV64M division/remainder edge cases & 32-bit `W`-op sign-extension / shift masking:** `DIV(INT64_MIN, -1) == INT64_MIN`, `REM(INT64_MIN, -1) == 0`, `DIV(x, 0) == -1`, `REM(x, 0) == x`, `DIVW`/`REMW` 32-bit equivalents, and 5-bit shift masks for `SLLW`/`SRLW`/`SRAW` sign-extended to 64 bits. *(Pinned in Tasks 6, 10)*
5. **macOS W^X + icache coherency & AAPCS64 ABI integrity across C++ helper calls:** Preserving `x19` (`CpuState*`), `x20` (`exec_budget`), `x21`–`x27`, and 16-byte `sp` alignment across SoftTLB slow paths and `CallHelper`, plus valid W^X toggle and `sys_icache_invalidate` on every direct block-chaining patch. *(Pinned in Tasks 9, 11)*

---

## File Map

- Build & Config: `CMakeLists.txt`, `vcpkg.json`, `.clang-format`
- Core: `src/core/{types.hpp, isa_config.{hpp,cpp}, cpu_state.hpp, trap.{hpp,cpp}, csr.{hpp,cpp}, stats.hpp, runtime_helpers.{hpp,cpp}, machine.{hpp,cpp}}`
- Frontend: `src/frontend/{decoded_inst.hpp, rvc_decoder.{hpp,cpp}, decode_table.{hpp,cpp}, trans_context.hpp, trans_rvi.cpp, trans_rvm.cpp, trans_rva.cpp, trans_zicsr.cpp, trans_priv.cpp, translator.{hpp,cpp}}`
- IR: `src/ir/{ir_op.hpp, ir_block.hpp, ir_builder.{hpp,cpp}, ir_verifier.{hpp,cpp}, ir_printer.{hpp,cpp}, ir_optimizer.{hpp,cpp}, ir_interpreter.{hpp,cpp}}`
- MMU: `src/mmu/{address_space.{hpp,cpp}, soft_tlb.{hpp,cpp}, mmu.{hpp,cpp}}`
- JIT: `src/jit/{target_reg_info.hpp, reg_alloc.{hpp,cpp}, jit_memory.hpp, jit_memory_macos.cpp, code_cache.{hpp,cpp}, jit_backend.hpp, tb_cache.{hpp,cpp}}`, `src/jit/arm64/{trampoline.{hpp,cpp}, arm64_backend.{hpp,cpp}}`
- Devices: `src/devices/{device.hpp, clint.{hpp,cpp}, plic.{hpp,cpp}, uart16550.{hpp,cpp}, virtio_blk.{hpp,cpp}}`
- Loader & Debug: `src/loader/elf_loader.{hpp,cpp}`, `src/debug/disassembler.{hpp,cpp}`, `src/main.cpp`
- Tests: `tests/unit/*.cpp`, `tests/diff/test_ir_vs_jit.cpp`, `tests/system/{requirements.txt, conftest.py, test_riscv_tests.py, test_xv6.py, benchmark_qemu.py}`

---

### Task 1: Project Scaffolding, `vcpkg` Manifest, `.clang-format`, and Core Types

**Files:**
- Create: `CMakeLists.txt`, `vcpkg.json`, `.clang-format`
- Create: `src/core/types.hpp`, `src/core/isa_config.hpp`, `src/core/isa_config.cpp`, `src/core/cpu_state.hpp`, `src/core/trap.hpp`, `src/core/stats.hpp`
- Test: `tests/unit/test_core.cpp`

**Interfaces:**
- Consumes: `vcpkg` packages (`asmjit`, `capstone`, `spdlog`, `fmt`, `cli11`, `elfio`, `gtest`).
- Produces:
  - `namespace prism`: `using Addr = uint64_t; using RegIdx = uint8_t;`
  - `enum class PrivMode : uint8_t { User = 0, Supervisor = 1, Machine = 3 };`
  - `enum class IsaExt : uint32_t { I, M, A, C, Zicsr, Zifencei, Zicntr, Sstc, F, D, Zbb, V };`
  - `class IsaConfig`: `static IsaConfig parse(std::string_view isa_str); bool has(IsaExt) const; uint64_t misa_value() const;`
  - `struct TrapCause`: `bool is_interrupt; uint64_t code; uint64_t tval;` (plus `ExceptionCode` & `InterruptCode` enums matching RISC-V Privileged Spec).
  - `struct CpuState` (standard-layout POD for direct JIT `offsetof` access!): `uint64_t gpr[32]; uint64_t pc; PrivMode priv; uint64_t exec_budget; uint64_t instret; uint64_t mhartid; bool reservation_valid; uint64_t reservation_paddr; bool trap_pending; TrapCause pending_trap; void* tlb_ptr; void* jump_cache_ptr; void* machine_ptr; uint64_t exit_reason; uint64_t exit_slot_addr; uint64_t next_pc;`
  - `struct ExecStats`: `uint64_t guest_insns, tbs_compiled, tlb_hits, tlb_misses, direct_chain_hits, indirect_cache_hits, code_cache_flushes;`

- [ ] **Step 1: Create `vcpkg.json`, `.clang-format`, and `CMakeLists.txt`**

Configure CMake with C++20, `-Wall -Wextra -Wpedantic`, `prism_core` library target, `prism_unit_tests` (`gtest_main`), and `vcpkg` toolchain integration (`-DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake`). Configure `.clang-format` based on Google/LLVM 100-col style with `MaxEmptyLinesToKeep: 1` so intentional logical blank lines are preserved.

- [ ] **Step 2: Write failing unit tests in `tests/unit/test_core.cpp`**

```cpp
TEST(IsaConfigTest, DefaultPhase1StringAndMisa) {
  auto cfg = prism::IsaConfig::parse("rv64imac_zicsr_zifencei_zicntr_sstc");
  EXPECT_TRUE(cfg.has(prism::IsaExt::I));
  EXPECT_TRUE(cfg.has(prism::IsaExt::M));
  EXPECT_TRUE(cfg.has(prism::IsaExt::A));
  EXPECT_TRUE(cfg.has(prism::IsaExt::C));
  EXPECT_TRUE(cfg.has(prism::IsaExt::Sstc));
  EXPECT_FALSE(cfg.has(prism::IsaExt::F));
  EXPECT_EQ(cfg.misa_value() >> 62, 2ULL);  // MXL = 2 (RV64)
  EXPECT_NE(cfg.misa_value() & (1ULL << ('S' - 'A')), 0ULL);
  EXPECT_NE(cfg.misa_value() & (1ULL << ('U' - 'A')), 0ULL);
}

TEST(CpuStateTest, StandardLayoutForJitOffsets) {
  static_assert(std::is_standard_layout_v<prism::CpuState>);
  EXPECT_EQ(offsetof(prism::CpuState, gpr), 0U);
}
```

- [ ] **Step 3: Configure & build to verify tests fail before implementation**

Run: `cmake -B build -G Ninja -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake && cmake --build build --target prism_unit_tests`
Expected: Compile error for missing core headers/symbols.

- [ ] **Step 4: Implement `types.hpp`, `isa_config.{hpp,cpp}`, `cpu_state.hpp`, `trap.hpp`, `stats.hpp`**

Keep `CpuState` strictly standard-layout (`gpr[32]` at offset 0 for clean ARM64 `[x19, #reg*8]` addressing) with clear doc comments on every field's JIT/runtime role.

- [ ] **Step 5: Build and run `prism_unit_tests`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="IsaConfigTest.*:CpuStateTest.*"`
Expected: `PASSED` (2/2 tests).

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt vcpkg.json .clang-format src/core/ tests/unit/test_core.cpp
git commit -m "chore: scaffold CMake/vcpkg build and core CPU/ISA types"
```

---

### Task 2: Extensible CSR Registry & Trap / Privilege Transitions

**Files:**
- Create: `src/core/csr.hpp`, `src/core/csr.cpp`, `src/core/trap.cpp`
- Modify: `src/core/trap.hpp` (declare `take_trap`, `exec_mret`, `exec_sret`, `check_pending_interrupt`)
- Test: `tests/unit/test_csr_trap.cpp`

**Interfaces:**
- Consumes: `CpuState`, `IsaConfig`, `PrivMode`, `TrapCause`.
- Produces:
  - `struct CsrResult { bool ok; uint64_t value; };`
  - `struct CsrDescriptor`: `uint16_t addr; PrivMode min_priv; bool read_only; std::optional<IsaExt> required_ext; std::function<uint64_t(const CsrBank&, const CpuState&)> read; std::function<void(CsrBank&, CpuState&, uint64_t)> write;`
  - `class CsrBank`:
    - `explicit CsrBank(const IsaConfig& isa);`
    - `void register_csr(CsrDescriptor desc);`
    - `CsrResult read(uint16_t addr, const CpuState& cpu) const;`
    - `bool write(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed);`
    - `void set_mtime_source(std::function<uint64_t()> fn);`
    - `void set_irq_bits(uint64_t mask, bool asserted);`
    - `uint64_t effective_mip() const;` (ORs `STIP` dynamically when `Sstc` enabled, `menvcfg.STCE == 1`, and `mtime >= stimecmp`)
    - Direct fast getters (`satp()`, `mstatus()`, `stvec()`, `mtvec()`, `medeleg()`, `mideleg()`, `mie()`, `stimecmp()`, `menvcfg()`).
  - `void take_trap(CpuState& cpu, CsrBank& csrs, const TrapCause& trap);`
  - `bool exec_mret(CpuState& cpu, CsrBank& csrs);`
  - `bool exec_sret(CpuState& cpu, CsrBank& csrs);`
  - `std::optional<TrapCause> check_pending_interrupt(const CpuState& cpu, const CsrBank& csrs);`

- [ ] **Step 1: Write failing tests in `tests/unit/test_csr_trap.cpp`**

Assert:
- `misa` is read-only (writes silently ignored per spec, value unchanged).
- `sstatus` views and masks the architectural subset of `mstatus` (`SIE`, `SPIE`, `SPP`, `SUM`, `MXR`, `UXL`).
- `Sstc`: when `menvcfg.STCE = 1` and `mtime >= stimecmp`, `effective_mip()` asserts `STIP` (bit 5); reading `time` CSR in S-mode succeeds iff `mcounteren.TM == 1` (else illegal instruction).
- `tselect` / `tdata1` return 0 (spec-legal zero hardware triggers); `pmpcfg0` / `pmpaddr0` store/read back in M-mode without faulting.
- `take_trap` delegates S-mode `ecall` to `stvec` when `medeleg` bit 9 is set (saving `sepc`, `scause`, `stval`, `sstatus.SPP/SPIE/SIE`), and `exec_sret` restores `pc` and privilege.
- Attempting `sret` in U-mode or when `mstatus.TSR == 1` in S-mode returns `false` (illegal instruction).

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `csr.hpp` / trap functions.

- [ ] **Step 3: Implement `src/core/csr.{hpp,cpp}` and `src/core/trap.cpp`**

Register all Phase 1 M-mode and S-mode CSRs via `register_csr` grouped cleanly by privilege level and extension (`Zicntr`, `Sstc`, minimal PMP, zero-trigger stubs). Set `context_changed = true` on writes to `satp`, `mstatus`, `sstatus`, `menvcfg`, `stimecmp`.

- [ ] **Step 4: Build and run `CsrTrapTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="CsrTrapTest.*"`
Expected: All `CsrTrapTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/core/csr.hpp src/core/csr.cpp src/core/trap.hpp src/core/trap.cpp tests/unit/test_csr_trap.cpp CMakeLists.txt
git commit -m "feat(core): add extensible CSR registry, Sstc/Zicntr, and trap handling"
```

---

### Task 3: Platform-Independent Flat IR, Verifier, Printer, Optimizer, and Reference IR Interpreter

**Files:**
- Create: `src/ir/ir_op.hpp`, `src/ir/ir_block.hpp`, `src/ir/ir_builder.hpp`, `src/ir/ir_builder.cpp`, `src/ir/ir_verifier.hpp`, `src/ir/ir_verifier.cpp`, `src/ir/ir_printer.hpp`, `src/ir/ir_printer.cpp`, `src/ir/ir_optimizer.hpp`, `src/ir/ir_optimizer.cpp`, `src/ir/ir_interpreter.hpp`, `src/ir/ir_interpreter.cpp`
- Test: `tests/unit/test_ir.cpp`

**Interfaces:**
- Consumes: `CpuState`, `Addr`, `RegIdx`.
- Produces:
  - `using IrTemp = uint16_t;` (`kInvalidTemp = 0xFFFF`)
  - `enum class IrOp : uint8_t` (~38 ops from Spec §5.3: `ConstI64`, `Mov`, `ReadGpr`, `WriteGpr`, `Add`..`ShrSW`, `Sext32`, `Zext32`, `SetCond`, `GuestLoad`, `GuestStore`, `BranchCond`, `ExitDirect`, `ExitIndirect`, `CallHelper`).
  - `enum class CondCode : uint8_t { Eq, Ne, Lt, LtU, Ge, GeU };`
  - `enum class MemWidth : uint8_t { I8, U8, I16, U16, I32, U32, U64 };`
  - `struct IrInst`: `IrOp op; IrTemp dst, src1, src2; uint64_t imm; uint64_t guest_pc; uint16_t insns_so_far; uint8_t subop; uint8_t helper_argc; IrTemp helper_args[4];`
  - `struct IrBlock`: `Addr start_pc; uint32_t guest_insn_count; uint16_t temp_count; std::vector<IrInst> insts;`
  - `class IrBuilder`: typed `emit_*` methods (`emit_const`, `emit_read_gpr`, `emit_write_gpr`, `emit_alu`, `emit_set_cond`, `emit_guest_load`, `emit_guest_store`, `emit_branch_cond`, `emit_exit_direct`, `emit_exit_indirect`, `emit_call_helper`), `set_current_guest_pc(Addr, uint16_t)`.
  - `bool verify_ir(const IrBlock& block, std::string* err = nullptr);`
  - `std::string print_ir(const IrBlock& block);`
  - `void optimize_ir(IrBlock& block);`
  - `struct IrRuntimeHooks`: callbacks for `guest_load(CpuState&, Addr vaddr, MemWidth, Addr pc, uint16_t insns, uint64_t& out)` (returns `bool ok`), `guest_store(...)`, and `invoke_helper(void* fn, CpuState&, uint64_t args[4])`.
  - `void run_ir_block(const IrBlock& block, CpuState& cpu, const IrRuntimeHooks& hooks);`

- [ ] **Step 1: Write failing tests in `tests/unit/test_ir.cpp`**

Include:
- `IrVerifier` rejects use-before-def and missing terminator, accepts valid blocks.
- `IrOptimizer` folds `ConstI64(10) + ConstI64(32) → ConstI64(42)`, eliminates dead temps, and coalesces consecutive `WriteGpr(x5, t1)` / `ReadGpr(x5)` within the same TB.
- **Review Focus #3 (Precise Mid-TB Trap Flush):** Build a TB that does `WriteGpr(x10, 0x1111)`, then `GuestLoad` at `guest_pc = 0x80000004` (mocked to fault), then `WriteGpr(x10, 0x2222)` and `WriteGpr(x11, 0x3333)`. Run `optimize_ir(block)` and execute via `run_ir_block`; assert `cpu.gpr[10] == 0x1111` (first write flushed BEFORE the faulting load!), `cpu.gpr[11] == 0` (second write never ran), and `cpu.trap_pending == true`.
- `IrPrinter` formats a block deterministically (snapshot check).

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `src/ir/*`.

- [ ] **Step 3: Implement `src/ir/*`**

In `optimize_ir`, enforce a strict barrier at every potentially trapping op (`GuestLoad`, `GuestStore`, `CallHelper`) and block exit: flush all cached dirty GPRs in place before the op and invalidate the GPR cache after `CallHelper` (since helpers can mutate `CpuState`). Implement `IrInterpreter` cleanly in ~180–220 lines.

- [ ] **Step 4: Build and run `IrTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="IrTest.*"`
Expected: All `IrTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/ir/ tests/unit/test_ir.cpp CMakeLists.txt
git commit -m "feat(ir): add flat TCG-style IR, verifier, optimizer, printer, and IR interpreter"
```

---

### Task 4: Physical `AddressSpace`, Sv39 `Mmu`, and `SoftTlb`

**Files:**
- Create: `src/devices/device.hpp`
- Create: `src/mmu/address_space.hpp`, `src/mmu/address_space.cpp`, `src/mmu/soft_tlb.hpp`, `src/mmu/soft_tlb.cpp`, `src/mmu/mmu.hpp`, `src/mmu/mmu.cpp`
- Test: `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Consumes: `CpuState`, `CsrBank`, `TrapCause`, `PrivMode`.
- Produces:
  - `class Device`: `virtual uint64_t read(uint64_t offset, uint8_t size) = 0; virtual void write(uint64_t offset, uint8_t size, uint64_t value) = 0;`
  - `class AddressSpace`:
    - `explicit AddressSpace(uint64_t dram_base, size_t dram_size);`
    - `void register_mmio(uint64_t base, uint64_t size, Device* dev);`
    - `uint8_t* dram_host_ptr(uint64_t paddr, size_t len) const;` (`nullptr` if outside DRAM)
    - `bool read_phys(uint64_t paddr, uint8_t size, uint64_t& out);`
    - `bool write_phys(uint64_t paddr, uint8_t size, uint64_t val);`
    - `void mark_code_page(uint64_t paddr); bool is_code_page(uint64_t paddr) const; void clear_all_code_pages();`
  - `struct alignas(32) SoftTlbEntry`: `uint64_t read_tag; uint64_t write_tag; uint64_t exec_tag; uintptr_t host_addend;` (standard-layout POD for direct ARM64 JIT indexing! Invalid tag = `~uint64_t{0}` — bit 0 set can never match a 4 KiB-aligned `vaddr & ~0xFFF`).
  - `class SoftTlb`: fixed `kSize = 1024` entries; `flush_all()`, `flush_vaddr(uint64_t vaddr)`, `invalidate_write_tag(uint64_t vaddr)`, `SoftTlbEntry* data()`.
  - `enum class AccessType : uint8_t { Fetch, Load, Store };`
  - `struct TranslateResult { bool ok; uint64_t paddr; TrapCause fault; };`
  - `class Mmu`:
    - `Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t paddr)> on_code_page_write);`
    - `TranslateResult translate(const CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, AccessType type);`
    - `bool load(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out);`
    - `bool store(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t val);`
    - `bool fetch(CpuState& cpu, const CsrBank& csrs, uint64_t vaddr, uint8_t size, uint64_t& out);`

- [ ] **Step 1: Write failing tests in `tests/unit/test_mmu_tlb.cpp`**

Include:
- Sv39 3-level 4 KiB page, 2 MiB megapage, and 1 GiB gigapage translation + hardware `A`/`D` bit updates.
- Permission checks: U-page accessed from S-mode fails unless `sstatus.SUM == 1`; X-only page readable iff `sstatus.MXR == 1`; `mstatus.MPRV == 1` uses `mstatus.MPP` for loads/stores.
- MMIO address (`0x1000_0000`) routes to mock `Device` and does **not** install a SoftTLB RAM tag.
- **Review Focus #1 (Cross-page unaligned load/store):** Map virtual page `0x1000` → phys `0x8000_2000` and virtual page `0x2000` → phys `0x8000_5000` (discontiguous!). Perform an 8-byte store/load at `0x1ffc` and verify all 8 bytes split cleanly across both physical pages; unmap page `0x2000` and verify `load(0x1ffc, 8)` raises `LoadPageFault` with `stval == 0x2000` (the faulting second page!).
- **Review Focus #2 (Code-page write tracking):** Mark physical page `0x8000_1000` as a code page via `bus.mark_code_page(...)`. Verify `mmu.store` into that page NEVER populates `write_tag` in `SoftTlb` and invokes `on_code_page_write(0x8000_1000)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `src/mmu/*`.

- [ ] **Step 3: Implement `device.hpp`, `address_space.{hpp,cpp}`, `soft_tlb.{hpp,cpp}`, `mmu.{hpp,cpp}`**

Document the SoftTLB `host_addend = reinterpret_cast<uintptr_t>(dram_ptr) - page_vaddr` trick and invalid-tag invariant thoroughly in comments.

- [ ] **Step 4: Build and run `MmuTlbTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="MmuTlbTest.*"`
Expected: All `MmuTlbTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/devices/device.hpp src/mmu/ tests/unit/test_mmu_tlb.cpp CMakeLists.txt
git commit -m "feat(mmu): add AddressSpace, Sv39 MMU, and SoftTLB with code-page tracking"
```

---

### Task 5: Modular RISC-V Decoder Infrastructure (`RvcDecoder` + Declarative `DecodeTable`)

**Files:**
- Create: `src/frontend/decoded_inst.hpp`, `src/frontend/rvc_decoder.hpp`, `src/frontend/rvc_decoder.cpp`, `src/frontend/decode_table.hpp`, `src/frontend/decode_table.cpp`
- Test: `tests/unit/test_decoder.cpp`

**Interfaces:**
- Consumes: `IsaConfig`, `IsaExt`, `RegIdx`.
- Produces:
  - `enum class RvOpcode : uint16_t` (all RV64I, RV64M, RV64A, Zicsr, Zifencei, Privileged opcodes + `Illegal`).
  - `struct DecodedInst`: `RvOpcode op; IsaExt ext; uint8_t len; RegIdx rd, rs1, rs2; int64_t imm; uint32_t raw; bool aq, rl;`
  - `std::optional<DecodedInst> decode_rvc(uint16_t halfword);` (returns `len = 2` expanded into canonical `RvOpcode` with `ext = IsaExt::C`, or `std::nullopt` if illegal/reserved).
  - `DecodedInst decode_rv32(uint32_t word);` (table-driven mask/match lookup grouped by extension).
  - `DecodedInst decode_instruction(uint32_t raw_bytes, const IsaConfig& isa);` (checks `Ext::C` for 16-bit instructions, enforces `isa.has(inst.ext)`, returns `RvOpcode::Illegal` with `raw` preserved if disabled or unrecognized).

- [ ] **Step 1: Write failing tests in `tests/unit/test_decoder.cpp`**

Assert exact decoding of representative RV64I (`addi`, `auipc`, `jal`, `beq`, `ld`, `sd`, `srai`, `addiw`), RV64M (`mul`, `divw`), RV64A (`lr.d.aq`, `amoswap.w.rl`), Zicsr (`csrrw`, `csrrsi`), Privileged (`ecall`, `mret`, `sret`, `sfence.vma`, `fence.i`), and RVC 16-bit compressed instructions (`c.addi`, `c.addi16sp`, `c.ldsp`, `c.sdsp`, `c.mv`, `c.add`, `c.beqz`, `c.j`, `c.jr`, `c.jalr`, `c.ebreak`) verifying `len == 2`. Also verify that disabling `IsaExt::M` or `IsaExt::C` in `IsaConfig` decodes `mul` / `c.addi` as `RvOpcode::Illegal`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `src/frontend/*`.

- [ ] **Step 3: Implement `decoded_inst.hpp`, `rvc_decoder.{hpp,cpp}`, `decode_table.{hpp,cpp}`**

Organize 32-bit decode entries as declarative `constexpr` tables partitioned by extension (`kRviTable`, `kRvmTable`, `kRvaTable`, `kZicsrTable`, `kPrivTable`) so adding future extensions (`F/D`, `Zbb`, `V`) appends a new table without modifying existing ones.

- [ ] **Step 4: Build and run `DecoderTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="DecoderTest.*"`
Expected: All `DecoderTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/frontend/decoded_inst.hpp src/frontend/rvc_decoder.* src/frontend/decode_table.* tests/unit/test_decoder.cpp CMakeLists.txt
git commit -m "feat(frontend): add modular RVC expander and declarative 32-bit decode tables"
```

---

### Task 6: Per-Extension Translators (`RV64I`, `RV64M`, `RV64A`, `Zicsr`, Privileged)

**Files:**
- Create: `src/core/runtime_helpers.hpp` (C-ABI helper table struct & declarations), `src/frontend/trans_context.hpp`, `src/frontend/trans_rvi.cpp`, `src/frontend/trans_rvm.cpp`, `src/frontend/trans_rva.cpp`, `src/frontend/trans_zicsr.cpp`, `src/frontend/trans_priv.cpp`
- Test: `tests/unit/test_translators.cpp`

**Interfaces:**
- Consumes: `DecodedInst`, `IrBuilder`, `IsaConfig`.
- Produces:
  - `struct RuntimeHelperTable` (in `src/core/runtime_helpers.hpp` — C-ABI `extern "C"` function pointer table for slow load/store, CSR, AMO, LR/SC, trap, `mret`/`sret`, `sfence.vma`, `fence.i`, `wfi`; implemented in Task 7).
  - `enum class TransStatus : uint8_t { Continue, EndBlock };`
  - `struct TransContext`: `IrBuilder& ir; const RuntimeHelperTable& helpers; Addr pc; uint16_t insns_so_far;`
  - Extension translation entry points dispatched by `DecodedInst::ext`:
    - `TransStatus translate_rvi(TransContext& ctx, const DecodedInst& inst);`
    - `TransStatus translate_rvm(TransContext& ctx, const DecodedInst& inst);`
    - `TransStatus translate_rva(TransContext& ctx, const DecodedInst& inst);`
    - `TransStatus translate_zicsr(TransContext& ctx, const DecodedInst& inst);`
    - `TransStatus translate_priv(TransContext& ctx, const DecodedInst& inst);`

- [ ] **Step 1: Write failing tests in `tests/unit/test_translators.cpp`**

Translate individual instructions into `IrBlock`, verify with `verify_ir`, and execute via `run_ir_block`:
- RV64I: `auipc`, `lui`, `jal` (writes `pc + len` into `rd` and emits `ExitDirect`), `jalr` (clears bit 0 of target, handles `rd == rs1`!), `beq`/`bltu` (emits `BranchCond` + two `ExitDirect` slots), `ld`/`sd`, `sllw`/`srlw`/`sraw` (5-bit shift mask + sign-extend 32→64).
- **Review Focus #4 (RV64M edge cases):** Execute translated `div`, `divu`, `rem`, `remu`, `divw`, `remw`, `mulh`, `mulhu`, `mulhsu` on `INT64_MIN / -1`, `x / 0`, `INT32_MIN / -1`, and high-64-bit signed×unsigned products; assert exact RISC-V spec outputs.
- RV64A / Zicsr / Privileged: verify `lr.d`/`sc.d`/`amoswap.w`, `csrrw` (with `rd == x0` skipping read side-effects, `rs1 == x0` on `csrrs` skipping write side-effects), `ecall`/`mret`/`sfence.vma`/`fence.i` emit valid `CallHelper` + `EndBlock`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `trans_*.cpp`.

- [ ] **Step 3: Implement `trans_context.hpp` and `trans_{rvi,rvm,rva,zicsr,priv}.cpp`**

Ensure `x0` writes are skipped cleanly, `jalr` evaluates target before overwriting `rd`, and `csrrw`/`csrrs`/`csrrc` honor the RISC-V spec's `rd == 0` / `rs1 == 0` side-effect suppression rules.

- [ ] **Step 4: Build and run `TranslatorExtTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="TranslatorExtTest.*"`
Expected: All `TranslatorExtTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/frontend/trans_* tests/unit/test_translators.cpp CMakeLists.txt
git commit -m "feat(frontend): implement per-extension RV64IMAC/Zicsr/Priv IR translators"
```

---

### Task 7: Translation Block Driver, Runtime Helpers & End-to-End IR-Interpreter Execution

**Files:**
- Create: `src/core/runtime_helpers.cpp`, `src/frontend/translator.hpp`, `src/frontend/translator.cpp`
- Test: `tests/unit/test_translator_tb.cpp`

**Interfaces:**
- Consumes: `CpuState`, `CsrBank`, `Mmu`, `RuntimeHelperTable`, `decode_instruction`, `translate_*`, `IrBuilder`, `verify_ir`, `optimize_ir`, `run_ir_block`.
- Produces:
  - `RuntimeHelperTable make_default_runtime_helpers();` (populates all C-ABI `extern "C"` helpers declared in `src/core/runtime_helpers.hpp`, callable identically from both `IrInterpreter` and ARM64 JIT):
    - `helper_load_slow(CpuState*, uint64_t vaddr, uint64_t width_and_pc, uint64_t insns)`
    - `helper_store_slow(CpuState*, uint64_t vaddr, uint64_t val, uint64_t width_and_pc)`
    - `helper_csr(CpuState*, uint64_t packed_op_addr_rd_rs1, uint64_t rs1_val, uint64_t pc)`
    - `helper_amo(CpuState*, uint64_t packed_op_width, uint64_t vaddr, uint64_t src_val)`
    - `helper_lr(CpuState*, uint64_t vaddr, uint64_t width, uint64_t pc)`
    - `helper_sc(CpuState*, uint64_t vaddr, uint64_t val, uint64_t width)`
    - `helper_trap(CpuState*, uint64_t cause, uint64_t tval, uint64_t pc)`
    - `helper_mret(CpuState*, uint64_t pc)` / `helper_sret(CpuState*, uint64_t pc)`
    - `helper_sfence_vma(CpuState*, uint64_t vaddr, uint64_t asid, uint64_t pc)`
    - `helper_fence_i(CpuState*)` / `helper_wfi(CpuState*, uint64_t next_pc)`
  - `class Translator`:
    - `Translator(const IsaConfig& isa, const RuntimeHelperTable& helpers, uint32_t max_tb_insns = 64);`
    - `IrBlock translate_block(CpuState& cpu, const CsrBank& csrs, Mmu& mmu, Addr start_pc);`

- [ ] **Step 1: Write failing tests in `tests/unit/test_translator_tb.cpp`**

Include:
- Translate & run a multi-block RV64I+RVC loop (e.g., sum 1..100) via `Translator` + `IrInterpreter` and verify exact final register value and `instret`.
- **Review Focus #1 (Cross-page instruction fetch boundary):** Place a 16-bit `c.nop` at `0x8000_0ffc` and a 32-bit `addi` at `0x8000_0ffe` (straddling the 4 KiB boundary `0x8000_1000`). Verify `translate_block(0x8000_0ffc)` terminates after `0x8000_0ffc` without straddling, and translating `0x8000_0ffe` fetches both halfwords across the two pages (and raises `InstPageFault` with `stval == 0x8000_1000` if page 2 is unmapped).
- Verify `lr.d`/`sc.d` succeeds when uncontested and fails (`rd = 1`) after a trap or conflicting store.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `runtime_helpers.*` / `translator.*`.

- [ ] **Step 3: Implement `runtime_helpers.{hpp,cpp}` and `translator.{hpp,cpp}`**

Keep all helper functions `extern "C"` taking `CpuState*` in `x0` and at most 3 additional `uint64_t` arguments (`x1`–`x3`), returning `uint64_t` in `x0` so AAPCS64 calling from ARM64 JIT is completely uniform. Have `Translator` run `optimize_ir` + `verify_ir` (asserting in debug builds).

- [ ] **Step 4: Build and run `TranslatorTbTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="TranslatorTbTest.*"`
Expected: All `TranslatorTbTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/core/runtime_helpers.* src/frontend/translator.* tests/unit/test_translator_tb.cpp CMakeLists.txt
git commit -m "feat(frontend): add TB Translator driver and C-ABI runtime helpers"
```

---

### Task 8: Target-Agnostic Linear-Scan Register Allocator (`RegAlloc`)

**Files:**
- Create: `src/jit/target_reg_info.hpp`, `src/jit/reg_alloc.hpp`, `src/jit/reg_alloc.cpp`
- Test: `tests/unit/test_reg_alloc.cpp`

**Interfaces:**
- Consumes: `IrBlock`, `IrTemp`, `IrOp`.
- Produces:
  - `using PhysReg = uint8_t;`
  - `struct TargetRegInfo`: `std::vector<PhysReg> caller_saved; std::vector<PhysReg> callee_saved; uint32_t spill_slot_bytes = 8;`
  - `struct TempLocation`: `bool is_spilled; PhysReg reg; int32_t spill_offset;`
  - `struct RegAllocResult`: `std::vector<TempLocation> locations;` (indexed by `IrTemp`), `uint32_t spill_bytes_needed; uint32_t used_callee_saved_mask;`
  - `RegAllocResult allocate_registers(const IrBlock& block, const TargetRegInfo& target);`

- [ ] **Step 1: Write failing tests in `tests/unit/test_reg_alloc.cpp`**

Assert:
- Non-overlapping live ranges reuse the same physical register.
- A temp whose live interval spans a `CallHelper` (or `GuestLoad`/`GuestStore` slow-path call) is preferentially assigned a **callee-saved** register (or spilled if no callee-saved registers remain), never left live in a caller-saved register across the call!
- High register pressure (e.g., 20 simultaneously live temps on a synthetic `TargetRegInfo` with only 4 physical registers) spills cleanly to distinct 8-byte stack offsets with `spill_bytes_needed` aligned to 16 bytes.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `src/jit/reg_alloc.*`.

- [ ] **Step 3: Implement `target_reg_info.hpp` and `reg_alloc.{hpp,cpp}`**

Compute `[first_def, last_use]` intervals and a `crosses_call` bit per `IrTemp` (marking `CallHelper`, `GuestLoad`, and `GuestStore` as call sites — since SoftTLB misses invoke a C++ slow-path helper!). Run classic Poletto & Sarkar linear scan, prioritizing callee-saved regs for `crosses_call` temps and caller-saved regs for short-lived temps.

- [ ] **Step 4: Build and run `RegAllocTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="RegAllocTest.*"`
Expected: All `RegAllocTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/jit/target_reg_info.hpp src/jit/reg_alloc.* tests/unit/test_reg_alloc.cpp CMakeLists.txt
git commit -m "feat(jit): add target-agnostic linear-scan register allocator"
```

---

### Task 9: macOS `MAP_JIT` Memory Abstraction, `CodeCache`, and ARM64 Shared Trampoline

**Files:**
- Create: `src/jit/jit_memory.hpp`, `src/jit/jit_memory_macos.cpp`, `src/jit/code_cache.hpp`, `src/jit/code_cache.cpp`, `src/jit/jit_backend.hpp`, `src/jit/arm64/trampoline.hpp`, `src/jit/arm64/trampoline.cpp`
- Test: `tests/unit/test_jit_runtime.cpp`

**Interfaces:**
- Consumes: `CpuState`, `asmjit::a64::Assembler`, `asmjit::CodeHolder`.
- Produces:
  - `class JitMemory`: `explicit JitMemory(size_t size_bytes); ~JitMemory(); uint8_t* base() const; size_t size() const;` + RAII `class WriteScope` (calls `pthread_jit_write_protect_np(false)` on enter and `true` on exit) + `static void invalidate_icache(void* ptr, size_t len);`
  - `class CodeCache`:
    - `explicit CodeCache(size_t capacity_bytes = 64 * 1024 * 1024);`
    - `uint8_t* emit(const uint8_t* bytes, size_t len, size_t align = 16);` (`nullptr` if full)
    - `void patch_u32(void* target_addr, uint32_t insn);` (uses `WriteScope` + `invalidate_icache`)
    - `void reset(); size_t used_bytes() const; size_t capacity_bytes() const;`
  - `struct CompiledTb`: `void* entry; size_t code_size; Addr start_pc; uint32_t guest_insns; void* exit_patch_addrs[2]; Addr exit_targets[2];`
  - `class JitBackend`: `virtual CompiledTb compile(const IrBlock& block, CodeCache& cache) = 0; virtual void patch_direct_jump(CodeCache& cache, void* patch_addr, void* target_entry) = 0;`
  - `class Arm64Trampoline`: generates `enter_jit` (saves AAPCS64 `x19`–`x28`, `x29`, `x30`, allocates 16-byte-aligned spill frame of e.g. 512 bytes, sets `x19 = CpuState*`, `x20 = cpu->exec_budget`, jumps to `tb_entry`) and `exit_jit` epilogue (writes `x20` back to `cpu->exec_budget`, restores callee-saved regs, returns to C++).
    - `void enter(CpuState& cpu, void* tb_entry) const;`
    - `void* exit_epilogue_addr() const;`

- [ ] **Step 1: Write failing tests in `tests/unit/test_jit_runtime.cpp`**

Include **Review Focus #5 (macOS W^X, icache, AAPCS64 ABI & 16-byte stack alignment):**
- Emit a tiny ARM64 snippet via `asmjit::a64::Assembler` into `CodeCache` that invokes an `extern "C"` C++ callback asserting `reinterpret_cast<uintptr_t>(__builtin_frame_address(0)) % 16 == 0`, reads/mutates `cpu.gpr[1]` via `x19`, decrements `x20`, and branches to `trampoline.exit_epilogue_addr()`.
- Execute via `trampoline.enter(cpu, snippet)` and verify `cpu.gpr[1]`, updated `cpu.exec_budget`, and zero crashes/corruption.
- Patch a 32-bit `MOVZ x0, #1` instruction in place to `MOVZ x0, #2` via `CodeCache::patch_u32` and verify re-execution observes `2` (proving W^X + `sys_icache_invalidate` work!).

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `jit_memory*` / `code_cache*` / `trampoline*`.

- [ ] **Step 3: Implement `jit_memory*`, `code_cache*`, `jit_backend.hpp`, and `trampoline*`**

Document the exact ARM64 register map (`x19 = CpuState*`, `x20 = exec_budget`, `x21`–`x27` callee-saved allocatable, `x0`–`x15` caller-saved allocatable, `x16`/`x17` scratch) and trampoline stack frame layout with an ASCII diagram in `trampoline.cpp`.

- [ ] **Step 4: Build and run `JitRuntimeTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="JitRuntimeTest.*"`
Expected: All `JitRuntimeTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/jit/jit_memory* src/jit/code_cache* src/jit/jit_backend.hpp src/jit/arm64/trampoline* tests/unit/test_jit_runtime.cpp CMakeLists.txt
git commit -m "feat(jit): add macOS MAP_JIT CodeCache and ARM64 shared trampoline"
```

---

### Task 10: ARM64 JIT Backend (`Arm64Backend` via `asmjit::a64::Assembler`) & `capstone` Disassembler

**Files:**
- Create: `src/jit/arm64/arm64_backend.hpp`, `src/jit/arm64/arm64_backend.cpp`, `src/debug/disassembler.hpp`, `src/debug/disassembler.cpp`
- Test: `tests/diff/test_ir_vs_jit.cpp`

**Interfaces:**
- Consumes: `IrBlock`, `allocate_registers`, `CodeCache`, `Arm64Trampoline`, `RuntimeHelperTable`, `SoftTlbEntry`, `CpuState`, `asmjit::a64::Assembler`, `capstone`.
- Produces:
  - `class Arm64Backend final : public JitBackend`:
    - `Arm64Backend(const Arm64Trampoline& trampoline, const RuntimeHelperTable& helpers);`
    - `CompiledTb compile(const IrBlock& block, CodeCache& cache) override;`
    - `void patch_direct_jump(CodeCache& cache, void* patch_addr, void* target_entry) override;`
  - `class Disassembler`:
    - `static std::string disassemble_rv64(const uint8_t* code, size_t size, Addr start_pc);`
    - `static std::string disassemble_arm64(const uint8_t* code, size_t size, uint64_t start_addr);`

- [ ] **Step 1: Write failing differential tests in `tests/diff/test_ir_vs_jit.cpp`**

Create a helper `run_and_compare(rv64_program_bytes, initial_cpu_state, ram_setup)` that translates and executes the exact same `IrBlock`s under BOTH `IrInterpreter` and `Arm64Backend` JIT and asserts bit-identical `gpr[0..31]`, `pc`, `instret`, `trap_pending`, `pending_trap`, and touched RAM bytes. Cover:
- All RV64I ALU, 32-bit W-ops, shifts, branches, `jal`/`jalr`, RVC instructions.
- **Review Focus #4 (RV64M edge cases):** `div`/`divu`/`rem`/`remu`/`divw`/`remw` on `0`, `-1`, `INT64_MIN`, `INT32_MIN`, plus `mulh`/`mulhu`/`mulhsu`.
- **Review Focus #1 (Inline SoftTLB hit, miss, and cross-page unaligned load/store):** Run loads/stores hitting Warm SoftTLB (verify `stats.tlb_misses` stays 0 on second pass!), missing Cold SoftTLB, accessing MMIO, and crossing a 4 KiB page boundary at `0x...ffc`.
- **Review Focus #3 (Mid-TB trap precision):** Verify mid-TB `GuestLoad` page fault commits prior GPR writes, skips post-fault instructions, and exits JIT cleanly with exact `pending_trap` and `sepc`/`stval`.
- Verify `Disassembler::disassemble_arm64` produces non-empty readable ARM64 assembly for a compiled TB.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_diff_tests`
Expected: Compile failure for missing `arm64_backend.*` / `disassembler.*`.

- [ ] **Step 3: Implement `arm64_backend.{hpp,cpp}` and `disassembler.{hpp,cpp}`**

Key ARM64 lowering details to document clearly in `arm64_backend.cpp`:
- Guard `Div`/`Rem`/`DivW`/`RemW` for divisor `== 0` and `INT_MIN / -1` before ARM64 `sdiv`/`udiv`/`msub`.
- Lower `MulH`/`MulHU` via `smulh`/`umulh`, and `MulHSU` via signed×unsigned adjustment.
- Lower `GuestLoad`/`GuestStore` with the ~8-instruction inline SoftTLB fast path (rejecting cross-page `(vaddr & 0xFFF) + access_size > 0x1000` to out-of-line slow-path stub calling `helper_load_slow`/`helper_store_slow`, checking `cpu->trap_pending` after slow path and jumping to `exit_epilogue` on trap!).
- Emit TB entry budget check (`subs x20, x20, #guest_insns; b.le exit_budget`) and patchable direct exit stubs (`b exit_stub_i`, storing `exit_patch_addrs[i]`).

- [ ] **Step 4: Build and run `prism_diff_tests`**

Run: `cmake --build build --target prism_diff_tests && ./build/prism_diff_tests`
Expected: 100% of IR-vs-JIT differential tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/jit/arm64/arm64_backend.* src/debug/disassembler.* tests/diff/test_ir_vs_jit.cpp CMakeLists.txt
git commit -m "feat(jit): implement Arm64Backend with inline SoftTLB and capstone disassembler"
```

---

### Task 11: Block Chaining (Direct Patching + Inline `JumpCache`) & CodeCache Invalidation

**Files:**
- Create: `src/jit/tb_cache.hpp`, `src/jit/tb_cache.cpp`
- Modify: `src/jit/arm64/arm64_backend.cpp` (wire inline `JumpCache` probe on `ExitIndirect` and chaining entry offset)
- Test: `tests/unit/test_chaining.cpp`

**Interfaces:**
- Consumes: `CompiledTb`, `JitBackend`, `CodeCache`, `CpuState`, `ExecStats`.
- Produces:
  - `struct alignas(16) JumpCacheEntry { uint64_t vaddr; void* tb_entry; };` (`kJumpCacheSize = 2048` direct-mapped array pointed to by `CpuState::jump_cache_ptr`).
  - `struct TbKey { uint64_t phys_pc; PrivMode priv; uint32_t flags; };`
  - `class TbCache`:
    - `explicit TbCache(CodeCache& code_cache, JitBackend& backend);`
    - `CompiledTb* lookup_vaddr(uint64_t vaddr) const;`
    - `CompiledTb* lookup_phys(const TbKey& key) const;`
    - `CompiledTb* insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb);`
    - `void chain(CompiledTb& from_tb, uint8_t slot, const CompiledTb& to_tb);` (patches `from_tb.exit_patch_addrs[slot]` directly to `to_tb.entry` via `backend.patch_direct_jump`)
    - `void flush_vaddr_cache();` (called on `satp` write / `sfence.vma`)
    - `void flush_all();` (called on `fence.i`, code-page write / SMC, or CodeCache exhaustion — resets `CodeCache`, clears `JumpCache`, clears all TB maps)

- [ ] **Step 1: Write failing tests in `tests/unit/test_chaining.cpp`**

Include:
- **Review Focus #5 (Direct Block Chaining W^X + icache + budget preemption):** Compile a tight 2-TB loop (`TB_A → TB_B → TB_A`, running 10,000 iterations). Verify after chaining that execution runs inside native JIT code until `exec_budget` expires (with `stats.direct_chain_hits > 0`) and never infinite-loops past budget.
- Verify `ExitIndirect` (`jalr` / function return) populates and hits `JumpCache` directly in ARM64 assembly.
- **Review Focus #2 (SMC & `fence.i` invalidation):** Execute a chained loop at `0x8000_1000`, then overwrite the instruction in RAM at `0x8000_1000` (triggering `on_code_page_write` → `tb_cache.flush_all()`), re-execute, and assert the **new** instruction executes (not the stale chained TB!).

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `tb_cache.*`.

- [ ] **Step 3: Implement `tb_cache.{hpp,cpp}` and wire `JumpCache` probe in `arm64_backend.cpp`**

Ensure `patch_direct_jump` verifies the signed 28-bit ARM64 `B` displacement fits (`±128 MiB`, guaranteed inside our 64 MiB `CodeCache`) and encodes `0x14000000 | ((offset >> 2) & 0x03FFFFFF)` via `CodeCache::patch_u32`.

- [ ] **Step 4: Build and run `ChainingTest` and `prism_diff_tests`**

Run: `cmake --build build --target prism_unit_tests prism_diff_tests && ./build/prism_unit_tests --gtest_filter="ChainingTest.*" && ./build/prism_diff_tests`
Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add src/jit/tb_cache.* src/jit/arm64/arm64_backend.cpp tests/unit/test_chaining.cpp CMakeLists.txt
git commit -m "feat(jit): add TbCache, direct block chaining, inline JumpCache, and SMC invalidation"
```

---

### Task 12: QEMU `virt` Hardware Devices (`CLINT`, `PLIC`, `UART16550`, `VirtioBlk` v2)

**Files:**
- Create: `src/devices/clint.hpp`, `src/devices/clint.cpp`, `src/devices/plic.hpp`, `src/devices/plic.cpp`, `src/devices/uart16550.hpp`, `src/devices/uart16550.cpp`, `src/devices/virtio_blk.hpp`, `src/devices/virtio_blk.cpp`
- Test: `tests/unit/test_devices.cpp`

**Interfaces:**
- Consumes: `Device`, `AddressSpace` (for VirtIO DMA reads/writes + code-page invalidation hook!).
- Produces:
  - `class Clint final : public Device`: `void advance_ticks(uint64_t ticks); uint64_t mtime() const; bool mtip_pending() const; bool msip_pending() const;`
  - `class Plic final : public Device`: `void set_irq(uint32_t irq, bool level); bool meip_pending() const; bool seip_pending() const;` (context 0 = M-mode, context 1 = S-mode, matching `xv6-riscv`'s `kernel/plic.c`).
  - `class Uart16550 final : public Device`:
    - `explicit Uart16550(Plic& plic, uint32_t irq = 10);`
    - `void set_tx_callback(std::function<void(uint8_t)> cb);`
    - `void push_rx_byte(uint8_t byte);` (raises IRQ 10 if RX interrupt enabled in `IER`).
  - `class VirtioBlk final : public Device`:
    - `VirtioBlk(AddressSpace& bus, Plic& plic, uint32_t irq = 1, std::function<void(uint64_t paddr)> on_code_page_write = {});`
    - `bool attach_image(const std::string& path);` / `void attach_memory_image(std::vector<uint8_t> data);`
    - Implements VirtIO-MMIO **v2** registers (`MagicValue=0x74726976`, `Version=2`, `DeviceID=2`, `VendorID=0x554d4551`, `DeviceFeatures`, `Status`, `QueueSel`, `QueueNumMax`, `QueueNum`, `QueueReady`, `QueueNotify`, `InterruptStatus`, `InterruptACK`, `QueueDescLow/High`, `QueueDriverLow/High`, `QueueDeviceLow/High`) and 3-descriptor virtio-blk read/write requests (`VIRTIO_BLK_T_IN=0`, `VIRTIO_BLK_T_OUT=1`, status byte `0 = OK`), raising PLIC IRQ 1 on completion and notifying `on_dma_write` if DMA writes into a code page.

- [ ] **Step 1: Write failing tests in `tests/unit/test_devices.cpp`**

Assert:
- `Clint`: advancing `mtime` past `mtimecmp` asserts `mtip_pending()`; writing a higher `mtimecmp` clears it.
- `Plic`: setting priority for IRQ 10, enabling in S-mode context 1, setting threshold 0, raising IRQ 10 → `seip_pending() == true`, reading S-context `CLAIM` returns `10` and clears pending, writing `10` to `COMPLETE` completes it.
- `Uart16550`: writing `THR` invokes TX callback and raises TX-empty IRQ when enabled; `push_rx_byte('x')` sets `LSR.DR`, raises IRQ 10, and reading `RBR` returns `'x'`.
- `VirtioBlk`: attach a 64 KiB in-memory disk image, run the exact VirtIO-MMIO v2 handshake (`xv6` `virtio_disk_init` sequence), submit a 3-descriptor sector-write followed by a sector-read through guest DRAM virtqueue rings, verify `InterruptStatus == 1`, PLIC IRQ 1 asserted, status byte `0`, and read data matches written sector byte-for-byte.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing device files.

- [ ] **Step 3: Implement `clint.*`, `plic.*`, `uart16550.*`, `virtio_blk.*`**

Keep VirtIO-MMIO v2 register offsets and Virtqueue descriptor/avail/used ring layouts documented inline with comments referencing VirtIO 1.2 spec & `xv6-riscv`'s `kernel/virtio_disk.c`.

- [ ] **Step 4: Build and run `DevicesTest`**

Run: `cmake --build build --target prism_unit_tests && ./build/prism_unit_tests --gtest_filter="DevicesTest.*"`
Expected: All `DevicesTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/devices/ tests/unit/test_devices.cpp CMakeLists.txt
git commit -m "feat(devices): implement QEMU virt CLINT, PLIC, UART16550, and VirtIO-MMIO v2 blk"
```

---

### Task 13: ELF64 Loader, `Machine` Execution Loop, Interrupts/HTIF, and CLI (`main.cpp`)

**Files:**
- Create: `src/loader/elf_loader.hpp`, `src/loader/elf_loader.cpp`, `src/core/machine.hpp`, `src/core/machine.cpp`, `src/main.cpp`
- Test: `tests/unit/test_machine_elf.cpp`

**Interfaces:**
- Consumes: `AddressSpace`, `CpuState`, `CsrBank`, `Mmu`, `Translator`, `IrInterpreter`, `Arm64Trampoline`, `Arm64Backend`, `TbCache`, `Clint`, `Plic`, `Uart16550`, `VirtioBlk`, `Disassembler`, `elfio`, `cli11`, `spdlog`.
- Produces:
  - `struct LoadedElf { Addr entry_pc; std::optional<Addr> tohost_addr; };`
  - `LoadedElf load_elf64(const std::string& path, AddressSpace& bus);` (loads all `PT_LOAD` segments via `elfio` and optionally extracts the `tohost` symbol address for `riscv-tests`!).
  - `struct MachineConfig`: `std::string kernel_path; std::string disk_path; std::string isa_str = "rv64imac_zicsr_zifencei_zicntr_sstc"; size_t ram_mb = 128; enum class ExecMode { Jit, IrInterp } exec_mode = ExecMode::Jit; bool dump_ir = false; bool dump_asm = false; bool print_stats = false; bool enable_htif = false; uint64_t max_insns = 0; std::string trace_channels;`
  - `class Machine`:
    - `explicit Machine(const MachineConfig& cfg);`
    - `int run();` (executes JIT or IR-interp loop: poll stdin non-blocking → advance CLINT `mtime` & sync `MTIP`/`MSIP`/`MEIP`/`SEIP`/`STIP` → deliver pending interrupt if enabled → look up / translate / compile / chain TB → execute via trampoline or `IrInterpreter` → handle `WFI`, `fence.i`, `sfence.vma`, HTIF `tohost` exit, or `max_insns`).
    - `const ExecStats& stats() const;`
  - Executable target `prism-rv` with CLI flags: `--kernel`, `--drive`, `--ram-mb`, `--isa`, `--exec={jit,ir-interp}`, `--htif`, `--dump-ir`, `--dump-asm`, `--trace`, `--stats`, `--max-insns`.

- [ ] **Step 1: Write failing tests in `tests/unit/test_machine_elf.cpp`**

Compile a tiny freestanding RV64 ELF in-test (or assemble minimal ELF bytes) that writes `"Hi\n"` to `UART0` (`0x10000000`) and writes `1` to `tohost` (HTIF pass), then run `Machine` in BOTH `ExecMode::IrInterp` and `ExecMode::Jit`:
- Assert exit code `0`, UART output `"Hi\n"`, and `stats.guest_insns > 0` in both modes.
- Also test an M-mode → S-mode transition + `Sstc` timer interrupt (`menvcfg.STCE = 1`, `stimecmp = mtime + 50`) firing `STIP` inside `Machine::run()`!

- [ ] **Step 2: Run test to verify it fails**

Run: `cmake --build build --target prism_unit_tests`
Expected: Compile failure for missing `elf_loader.*` / `machine.*`.

- [ ] **Step 3: Implement `elf_loader.*`, `machine.*`, and `main.cpp`**

In `Machine`:
- Put terminal into raw mode (`termios`, restored via RAII on exit) only when `isatty(STDIN_FILENO)` so piped headless Python tests work seamlessly without tty ioctl failures!
- Wire `AddressSpace` / `VirtioBlk` code-page writes and `helper_fence_i` to `tb_cache_.flush_all()`; wire `helper_sfence_vma` and `satp` writes to `tlb_.flush_*()` + `tb_cache_.flush_vaddr_cache()`.
- For `--htif`: inspect the `uint64_t` value at `dram_host_ptr(*tohost_addr, 8)` in `Machine::run()` on every dispatcher return (since `riscv-tests` writes to `tohost` in DRAM and spins on `j self`, exiting with `0` when `tohost == 1` and `(tohost >> 1)` on failure — zero overhead added to the SoftTLB fast path).
- Add clean `--stats` summary output (machine-parseable key=value or structured table for the Python benchmark script).

- [ ] **Step 4: Build `prism-rv` and run `MachineElfTest`**

Run: `cmake --build build --target prism-rv prism_unit_tests && ./build/prism_unit_tests --gtest_filter="MachineElfTest.*"`
Expected: `prism-rv` links cleanly and all `MachineElfTest.*` pass.

- [ ] **Step 5: Commit**

```bash
git add src/loader/ src/core/machine.* src/main.cpp tests/unit/test_machine_elf.cpp CMakeLists.txt
git commit -m "feat(core): add ELF64 loader, Machine execution loop, and prism-rv CLI"
```

---

### Task 14: Python `pytest` System Test Suites (`riscv-tests`, Headless `xv6-riscv` + `usertests`, and QEMU Benchmark)

**Files:**
- Create: `tests/system/requirements.txt`, `tests/system/conftest.py`, `tests/system/test_riscv_tests.py`, `tests/system/test_xv6.py`, `tests/system/benchmark_qemu.py`, `tests/system/README.md`
- Modify: `.gitignore` (ensure `.venv/` and `__pycache__/` are ignored)

**Interfaces:**
- Consumes: `./build/prism-rv` binary (`--kernel`, `--drive`, `--exec={jit,ir-interp}`, `--htif`, `--stats`), local `qemu-system-riscv64`, and user-supplied or env-configured `RISCV_TESTS_DIR` / `XV6_DIR` paths (documented in `tests/system/README.md` with exact build commands using `riscv64-elf-gcc`).
- Produces:
  - `tests/system/requirements.txt`: pins `pytest` and `pytest-xdist` (installed via `python3 -m venv .venv && .venv/bin/pip install -r tests/system/requirements.txt`).
  - `tests/system/conftest.py`: shared fixtures locating `./build/prism-rv`, `RISCV_TESTS_DIR`, and `XV6_DIR` (skipping cleanly with setup instructions if env vars are unset).
  - `tests/system/test_riscv_tests.py`: parametrized `pytest` suite (`@pytest.mark.parametrize`) executing each discovered `rv64ui-p-*`, `rv64ui-v-*`, `rv64um-p-*`, `rv64ua-p-*`, `rv64uc-p-*`, `rv64mi-p-*`, `rv64si-p-*` ELF in **both** `--exec=jit` and `--exec=ir-interp`, asserting exit code 0 (HTIF `tohost == 1`), with an explicit documented `EXCLUDED_TESTS` dictionary explaining any out-of-scope privilege tests (`pmp*`, `instret_overflow`, etc.).
  - `tests/system/test_xv6.py`: headless `pytest` harness spawning `prism-rv --kernel $XV6_DIR/kernel/kernel --drive $XV6_DIR/fs.img --stats`, waiting for `xv6 kernel is booting` and `$ `, running quick sanity commands (`ls\n`, `echo hello\n`) and full `usertests\n`, asserting `ALL TESTS PASSED` within timeout.
  - `tests/system/benchmark_qemu.py`: runs `prism-rv --stats` vs `qemu-system-riscv64` on `xv6` boot + `usertests` (or a specified compute ELF), printing side-by-side wall time, MIPS, SoftTLB hit rate, and chaining stats.

- [ ] **Step 1: Write `tests/system/requirements.txt`, `conftest.py`, `test_riscv_tests.py`, `test_xv6.py`, `benchmark_qemu.py`, and `README.md`**

Configure `.gitignore` to ignore `.venv/`, `__pycache__/`, and `build/`. Make tests skip gracefully via `pytest.skip(...)` if `RISCV_TESTS_DIR` / `XV6_DIR` env vars are not set, and fail loudly when set and any test fails or times out.

- [ ] **Step 2: Create `.venv`, install `pytest` via `pip`, and verify test collection**

Run: `python3 -m venv .venv && .venv/bin/pip install -r tests/system/requirements.txt && .venv/bin/pytest tests/system -v`
Expected: `pytest` collects tests cleanly (passing against configured `RISCV_TESTS_DIR`/`XV6_DIR` or cleanly reporting skipped due to missing env var with setup instructions).

- [ ] **Step 3: Build/run against real `riscv-tests` and `xv6-riscv` (`CPUS=1`), fix any discovered ISA/device edge cases, and record benchmark vs `qemu-system-riscv64`**

Run:
1. `RISCV_TESTS_DIR=<path> .venv/bin/pytest tests/system/test_riscv_tests.py -n auto -v` — Expected: 100% pass across all non-excluded `rv64u{i,m,a,c}-p-*`, `rv64ui-v-*`, `rv64mi-p-*`, `rv64si-p-*` in both `jit` and `ir-interp` modes.
2. `XV6_DIR=<path> .venv/bin/pytest tests/system/test_xv6.py -v` — Expected: `xv6` boots to `$ ` and `usertests` prints `ALL TESTS PASSED`.
3. `XV6_DIR=<path> .venv/bin/python tests/system/benchmark_qemu.py` — Expected: Clean benchmark table showing `prism-rv` MIPS, SoftTLB hit rate (>95% typical), and comparison against `qemu-system-riscv64`.

- [ ] **Step 4: Commit**

```bash
git add .gitignore tests/system/
git commit -m "test(system): add pytest riscv-tests runner, xv6 usertests harness, and QEMU benchmark"
```
