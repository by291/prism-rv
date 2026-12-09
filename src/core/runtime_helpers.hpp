#pragma once

// =============================================================================
// core/runtime_helpers.hpp — Unified 4-Arg C-ABI Runtime Helpers & Packing
// =============================================================================
//
// Defines the shared C-ABI runtime helper table (`RuntimeHelperTable`) and the
// bit-packed argument codecs shared between the frontend IR translators
// (`src/frontend/trans_*.cpp`), JIT SoftTLB slow paths, and the runtime helper
// implementations (`src/runtime/runtime_helpers.cpp`, `src/runtime/fp_helpers.cpp`).
//
// ARCHITECTURAL & ABI INVARIANTS:
// 1. Every runtime helper invoked via `IrOp::CallHelper` or an inline JIT
//    slow-path stub shares one identical 5-parameter C-ABI signature:
//      `uint64_t fn(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)`
//    matching AAPCS64 (`x0` = `CpuState*`, `x1..x4` = `a0..a3`, `x0` = result),
//    System V AMD64 (`rdi` = `CpuState*`, `rsi..r8` = `a0..a3`, `rax` = result),
//    and `IrInterpreter`'s `IrHelperFn` dispatch with zero type-punning UB.
// 2. All bit-packing and unpacking helpers live here as `constexpr` functions
//    so emitters and runtime implementations never duplicate bit offsets.
// 3. HEADER HYGIENE: remains in `src/core/` (Layer 0) and pulls `MemWidth` from
//    `core/types.hpp`, keeping `prism_core` and `prism_runtime` strictly
//    decoupled from `ir/`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "core/types.hpp"
#include "core/watchpoint.hpp"

namespace prism {

class AddressSpace;
struct CpuState;
class CsrBank;
class Mmu;
class SoftTlb;
struct ExecStats;

// Runtime execution environment bound to `CpuState::machine_ptr`, providing
// C-ABI helpers uniform access to CSRs, Sv39 MMU, SoftTLB, shared physical bus,
// stats, and cache invalidation hooks across both `IrInterpreter` and compiled
// ARM64 JIT code.
struct RuntimeEnv {
  CsrBank* csrs = nullptr;
  Mmu* mmu = nullptr;
  SoftTlb* tlb = nullptr;
  AddressSpace* bus = nullptr;
  std::mutex* mmio_amo_mutex = nullptr;
  ExecStats* stats = nullptr;
  std::function<void()> on_flush_vaddr_cache;
  std::function<void(PrivMode)> on_priv_change;
  std::function<void(uint64_t paddr)> on_code_page_write;
  std::function<void()> on_drain_smc;
  // Shared stop flag checked after slow/MMIO stores (`SifiveTest` poweroff) so
  // the initiating hart zeros its own `CpuState::exec_budget` without TLS globals.
  const std::atomic<bool>* stop_requested = nullptr;
  bool wfi_requested = false;

  // Read-only pointer to active host GDB watchpoints (mutated strictly at global
  // safepoints) plus per-hart pre-access watchpoint metadata (paired with
  // `CpuState::debug_exit_pending`).
  const std::vector<Watchpoint>* gdb_watchpoints = nullptr;
  bool suppress_gdb_watchpoints_once = false;
  WatchpointHit gdb_watch_info{};
};

// Unified C-ABI signature shared by every runtime helper callable from both
// `IrInterpreter` (`IrOp::CallHelper`) and compiled ARM64 JIT machine code.
using HelperFn = uint64_t (*)(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);

// Sentinel `cause` passed by `ECALL` to `RuntimeHelperTable::trap` so the
// runtime helper resolves `EnvironmentCallFrom{U,S,M}` (`8 + uint64(cpu->priv)`)
// dynamically at execution time.
inline constexpr uint64_t kTrapCauseEcall = ~uint64_t{0};

// CSR read-modify-write operation kind passed to `RuntimeHelperTable::csr`.
enum class CsrOp : uint8_t {
  WRITE = 0,  // `CSRRW` / `CSRRWI` (skip read side-effects iff `rd == 0`)
  SET = 1,    // `CSRRS` / `CSRRSI` (skip write side-effects iff `rs1/zimm == 0`)
  CLEAR = 2,  // `CSRRC` / `CSRRCI` (skip write side-effects iff `rs1/zimm == 0`)
};

// RV64A atomic operation kind passed to `RuntimeHelperTable::{lr,sc,amo}`.
enum class AmoOp : uint8_t {
  LR = 0,
  SC,
  SWAP,
  ADD,
  XOR,
  AND,
  OR,
  MIN,
  MAX,
  MIN_U,
  MAX_U,
};

// RV64F/D floating-point arithmetic & min/max operation kinds (`fp_arith`).
enum class FpArithOp : uint8_t {
  ADD = 0,  // `FADD.{S,D}`
  SUB,      // `FSUB.{S,D}`
  MUL,      // `FMUL.{S,D}`
  DIV,      // `FDIV.{S,D}`
  SQRT,     // `FSQRT.{S,D}` (unary; ignores `rs2`)
  MIN,      // `FMIN.{S,D}` (IEEE 754-2008 `minNum` with `-0.0 < +0.0`)
  MAX,      // `FMAX.{S,D}` (IEEE 754-2008 `maxNum` with `-0.0 < +0.0`)
};

// RV64F/D fused multiply-add operation kinds (`fp_fma`).
enum class FpFmaOp : uint8_t {
  MADD = 0,  // `+(rs1 * rs2) + rs3`
  MSUB,      // `+(rs1 * rs2) - rs3`
  NMSUB,     // `-(rs1 * rs2) + rs3`
  NMADD,     // `-(rs1 * rs2) - rs3`
};

// RV64F/D comparison & classification operation kinds (`fp_cmp`).
enum class FpCmpOp : uint8_t {
  EQ = 0,  // `FEQ.{S,D}` (quiet equality; signals `NV` only on sNaN)
  LT,      // `FLT.{S,D}` (signaling `<`; signals `NV` on any NaN)
  LE,      // `FLE.{S,D}` (signaling `<=`; signals `NV` on any NaN)
  CLASS,   // `FCLASS.{S,D}` (10-bit one-hot IEEE category; no flags, no FS dirty)
};

// RV64F/D conversion operation kinds (`fp_cvt`).
enum class FpCvtOp : uint8_t {
  W_S = 0,  // `FCVT.W.S`  (f32 -> i32, sign-extended to 64-bit)
  WU_S,     // `FCVT.WU.S` (f32 -> u32, sign-extended from bit 31 to 64-bit)
  L_S,      // `FCVT.L.S`  (f32 -> i64)
  LU_S,     // `FCVT.LU.S` (f32 -> u64)
  S_W,      // `FCVT.S.W`  (i32 -> NaN-boxed f32)
  S_WU,     // `FCVT.S.WU` (u32 -> NaN-boxed f32)
  S_L,      // `FCVT.S.L`  (i64 -> NaN-boxed f32)
  S_LU,     // `FCVT.S.LU` (u64 -> NaN-boxed f32)
  W_D,      // `FCVT.W.D`  (f64 -> i32, sign-extended to 64-bit)
  WU_D,     // `FCVT.WU.D` (f64 -> u32, sign-extended from bit 31 to 64-bit)
  L_D,      // `FCVT.L.D`  (f64 -> i64)
  LU_D,     // `FCVT.LU.D` (f64 -> u64)
  D_W,      // `FCVT.D.W`  (i32 -> f64)
  D_WU,     // `FCVT.D.WU` (u32 -> f64)
  D_L,      // `FCVT.D.L`  (i64 -> f64)
  D_LU,     // `FCVT.D.LU` (u64 -> f64)
  S_D,      // `FCVT.S.D`  (f64 -> NaN-boxed f32)
  D_S,      // `FCVT.D.S`  (NaN-unboxed f32 -> f64)
};

// -----------------------------------------------------------------------------
// RV64F/D Floating-Point Operation Packing (`fp_arith` / `fp_fma` / `fp_cmp` / `fp_cvt`)
// -----------------------------------------------------------------------------
// Layout:
//   [7:0]   Sub-operation enum (`FpArithOp` / `FpFmaOp` / `FpCmpOp` / `FpCvtOp`)
//   [8]     Width flag (`0` = single `.S`, `1` = double `.D`)
//   [11:9]  3-bit RISC-V rounding mode (`0..4` static, `7` dynamic `fcsr.frm`)
// -----------------------------------------------------------------------------

constexpr uint64_t PackFpArg(uint8_t op, bool is_double, uint8_t rm) noexcept {
  return (static_cast<uint64_t>(op) & 0xFFULL) | (is_double ? (uint64_t{1} << 8) : 0ULL) |
         ((static_cast<uint64_t>(rm) & 0x7ULL) << 9);
}

constexpr uint8_t UnpackFpOp(uint64_t packed) noexcept {
  return static_cast<uint8_t>(packed & 0xFFULL);
}

constexpr bool UnpackFpIsDouble(uint64_t packed) noexcept {
  return ((packed >> 8) & 0x1ULL) != 0ULL;
}

constexpr uint8_t UnpackFpRm(uint64_t packed) noexcept {
  return static_cast<uint8_t>((packed >> 9) & 0x7ULL);
}

// -----------------------------------------------------------------------------
// Slow-Path Memory Access Packing (`load_slow` / `store_slow`)
// -----------------------------------------------------------------------------
// Layout:
//   [7:0]   `MemWidth` (`0..6`)
//   [23:8]  `insns_so_far` (`0..65535`) — retired instructions prior to access
//
// `load_slow(cpu, a0 = vaddr, a1 = pack_mem_arg(width, insns), a2 = pc, a3 = 0) -> value`
// `store_slow(cpu, a0 = vaddr, a1 = val, a2 = pack_mem_arg(width, insns), a3 = pc) -> 0`
// -----------------------------------------------------------------------------

constexpr uint64_t PackMemArg(MemWidth width, uint16_t insns_so_far = 0) noexcept {
  return (static_cast<uint64_t>(width) & 0xFFULL) | (static_cast<uint64_t>(insns_so_far) << 8);
}

constexpr MemWidth UnpackMemWidth(uint64_t packed) noexcept {
  return static_cast<MemWidth>(packed & 0xFFULL);
}

constexpr uint16_t UnpackMemInsns(uint64_t packed) noexcept {
  return static_cast<uint16_t>((packed >> 8) & 0xFFFFULL);
}

// -----------------------------------------------------------------------------
// Zicsr Argument Packing (`csr`)
// -----------------------------------------------------------------------------
// Layout:
//   [1:0]   `CsrOp` (`Write=0`, `Set=1`, `Clear=2`)
//   [19:8]  12-bit CSR address (`0x000..0xFFF`)
//   [24:20] 5-bit `rd` index (`0..31`) for `rd == 0` read-suppression
//   [29:25] 5-bit `rs1` index or `zimm` (`0..31`) for `rs1 == 0` write-suppression
//   [47:32] `insns_so_far` (`0..65535`)
//
// `csr(cpu, a0 = pack_csr_arg(...), a1 = rs1_val_or_zimm, a2 = pc, a3 = raw) -> old_csr_val`
// -----------------------------------------------------------------------------

constexpr uint64_t PackCsrArg(CsrOp op, uint16_t addr, RegIdx rd, RegIdx rs1,
                              uint16_t insns_so_far = 0) noexcept {
  return (static_cast<uint64_t>(op) & 0x3ULL) | ((static_cast<uint64_t>(addr) & 0xFFFULL) << 8) |
         ((static_cast<uint64_t>(rd) & 0x1FULL) << 20) |
         ((static_cast<uint64_t>(rs1) & 0x1FULL) << 25) |
         (static_cast<uint64_t>(insns_so_far) << 32);
}

constexpr CsrOp UnpackCsrOp(uint64_t packed) noexcept {
  return static_cast<CsrOp>(packed & 0x3ULL);
}

constexpr uint16_t UnpackCsrAddr(uint64_t packed) noexcept {
  return static_cast<uint16_t>((packed >> 8) & 0xFFFULL);
}

constexpr RegIdx UnpackCsrRd(uint64_t packed) noexcept {
  return static_cast<RegIdx>((packed >> 20) & 0x1FULL);
}

constexpr RegIdx UnpackCsrRs1(uint64_t packed) noexcept {
  return static_cast<RegIdx>((packed >> 25) & 0x1FULL);
}

constexpr uint16_t UnpackCsrInsns(uint64_t packed) noexcept {
  return static_cast<uint16_t>((packed >> 32) & 0xFFFFULL);
}

// -----------------------------------------------------------------------------
// RV64A Atomic Operation Packing (`lr` / `sc` / `amo`)
// -----------------------------------------------------------------------------
// Layout:
//   [7:0]   `AmoOp`
//   [15:8]  `MemWidth` (`MemWidth::I32` for `.W`, `MemWidth::U64` for `.D`)
//   [16]    `aq` (acquire ordering bit)
//   [17]    `rl` (release ordering bit)
//   [47:32] `insns_so_far` (`0..65535`)
//
// `lr(cpu,  a0 = pack_amo_arg(...), a1 = vaddr, a2 = pc, a3 = 0) -> loaded_val`
// `sc(cpu,  a0 = pack_amo_arg(...), a1 = vaddr, a2 = src_val, a3 = pc) -> 0 (ok) | 1 (fail)`
// `amo(cpu, a0 = pack_amo_arg(...), a1 = vaddr, a2 = src_val, a3 = pc) -> old_val`
// -----------------------------------------------------------------------------

constexpr uint64_t PackAmoArg(AmoOp op, MemWidth width, bool aq, bool rl,
                              uint16_t insns_so_far = 0) noexcept {
  return (static_cast<uint64_t>(op) & 0xFFULL) | ((static_cast<uint64_t>(width) & 0xFFULL) << 8) |
         (aq ? (uint64_t{1} << 16) : 0ULL) | (rl ? (uint64_t{1} << 17) : 0ULL) |
         (static_cast<uint64_t>(insns_so_far) << 32);
}

constexpr AmoOp UnpackAmoOp(uint64_t packed) noexcept {
  return static_cast<AmoOp>(packed & 0xFFULL);
}

constexpr MemWidth UnpackAmoWidth(uint64_t packed) noexcept {
  return static_cast<MemWidth>((packed >> 8) & 0xFFULL);
}

constexpr bool UnpackAmoAq(uint64_t packed) noexcept {
  return ((packed >> 16) & 0x1ULL) != 0ULL;
}

constexpr bool UnpackAmoRl(uint64_t packed) noexcept {
  return ((packed >> 17) & 0x1ULL) != 0ULL;
}

constexpr uint16_t UnpackAmoInsns(uint64_t packed) noexcept {
  return static_cast<uint16_t>((packed >> 32) & 0xFFFFULL);
}

// -----------------------------------------------------------------------------
// SFENCE.VMA Argument Packing (`sfence_vma`)
// -----------------------------------------------------------------------------
// Preserves `rs1 == 0` ("all vaddrs") and `rs2 == 0` ("all ASIDs") alongside
// `insns_so_far` and the raw instruction word (for `mstatus.TVM` traps).
// Layout:
//   [4:0]   `rs1` register index (`0..31`)
//   [9:5]   `rs2` register index (`0..31`)
//   [25:10] `insns_so_far` (`0..65535`)
//   [63:32] `raw` 32-bit instruction encoding
//
// `sfence_vma(cpu, a0 = vaddr, a1 = pack_sfence_arg(...), a2 = asid, a3 = pc) -> 0`
// -----------------------------------------------------------------------------

constexpr uint64_t PackSfenceArg(RegIdx rs1, RegIdx rs2, uint16_t insns_so_far,
                                 uint32_t raw) noexcept {
  return (static_cast<uint64_t>(rs1) & 0x1FULL) | ((static_cast<uint64_t>(rs2) & 0x1FULL) << 5) |
         (static_cast<uint64_t>(insns_so_far) << 10) | (static_cast<uint64_t>(raw) << 32);
}

constexpr RegIdx UnpackSfenceRs1(uint64_t packed) noexcept {
  return static_cast<RegIdx>(packed & 0x1FULL);
}

constexpr RegIdx UnpackSfenceRs2(uint64_t packed) noexcept {
  return static_cast<RegIdx>((packed >> 5) & 0x1FULL);
}

constexpr uint16_t UnpackSfenceInsns(uint64_t packed) noexcept {
  return static_cast<uint16_t>((packed >> 10) & 0xFFFFULL);
}

constexpr uint32_t UnpackSfenceRaw(uint64_t packed) noexcept {
  return static_cast<uint32_t>(packed >> 32);
}

// Zicbom cache-block management operation kind passed to `RuntimeHelperTable::cbo_m`.
enum class CboMOp : uint8_t {
  INVAL = 0,  // `cbo.inval`
  CLEAN = 1,  // `cbo.clean`
  FLUSH = 2,  // `cbo.flush`
};

// -----------------------------------------------------------------------------
// Zicbom Argument Packing (`cbo_m`)
// -----------------------------------------------------------------------------
// Layout:
//   [7:0]   `CboMOp` (`INVAL=0`, `CLEAN=1`, `FLUSH=2`)
//   [23:8]  `insns_so_far` (`0..65535`)
//
// `cbo_m(cpu, a0 = vaddr, a1 = PackCboMArg(op, insns), a2 = pc, a3 = raw) -> 0`
// -----------------------------------------------------------------------------

constexpr uint64_t PackCboMArg(CboMOp op, uint16_t insns_so_far = 0) noexcept {
  return (static_cast<uint64_t>(op) & 0xFFULL) | (static_cast<uint64_t>(insns_so_far) << 8);
}

constexpr CboMOp UnpackCboMOp(uint64_t packed) noexcept {
  return static_cast<CboMOp>(packed & 0xFFULL);
}

constexpr uint16_t UnpackCboMInsns(uint64_t packed) noexcept {
  return static_cast<uint16_t>((packed >> 8) & 0xFFFFULL);
}

// -----------------------------------------------------------------------------
// C-ABI Runtime Helper Dispatch Table
// -----------------------------------------------------------------------------
// Populated once by `MakeDefaultRuntimeHelpers()` (or with mock stubs in
// unit tests) and consumed by translators and the ARM64 JIT backend:
//   - `trap`:       `(cpu, cause_or_ecall, tval, pc, insns_so_far) -> 0`
//   - `mret`/`sret`: `(cpu, pc, insns_so_far, raw, 0) -> next_pc`
//   - `fence_i`:    `(cpu, next_pc, pc, insns_so_far, 0) -> 0`
//   - `wfi`:        `(cpu, next_pc, pc, insns_so_far, raw) -> 0`
// -----------------------------------------------------------------------------
struct RuntimeHelperTable {
  HelperFn load_slow = nullptr;
  HelperFn store_slow = nullptr;
  HelperFn cbo_zero = nullptr;
  HelperFn cbo_m = nullptr;
  HelperFn csr = nullptr;
  HelperFn amo = nullptr;
  HelperFn lr = nullptr;
  HelperFn sc = nullptr;
  HelperFn trap = nullptr;
  HelperFn mret = nullptr;
  HelperFn sret = nullptr;
  HelperFn sfence_vma = nullptr;
  HelperFn fence_i = nullptr;
  HelperFn wfi = nullptr;
  HelperFn fp_arith = nullptr;
  HelperFn fp_fma = nullptr;
  HelperFn fp_cmp = nullptr;
  HelperFn fp_cvt = nullptr;
  HelperFn fp_mark_dirty = nullptr;
};

// Default C-ABI runtime helper functions (implemented in
// `src/runtime/runtime_helpers.cpp` and `src/runtime/fp_helpers.cpp`).
extern "C" {
uint64_t HelperLoadSlow(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperStoreSlow(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperCboZero(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperCboM(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperCsr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperAmo(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperLr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperSc(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperTrap(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperMret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperSret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperSfenceVma(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperFenceI(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperWfi(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperFpArith(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperFpFma(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperFpCmp(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperFpCvt(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t HelperFpMarkDirty(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
}

// Maps pure architectural `csr_change::*` mutation bits returned by
// `CsrBank::WriteWithChanges` / `DebugWriteWithChanges` to SoftTLB, MMU,
// vaddr/JumpCache invalidations, and `cpu.exec_budget = 0`. Shared identically
// between `HelperCsr` and `MachineGdbAdapter::WriteReg`.
void ApplyCsrChanges(uint8_t changes, CpuState& cpu, const CsrBank& csrs, Mmu* mmu, SoftTlb* tlb,
                     const std::function<void()>& on_flush_vaddr_cache);

// Returns the default production `RuntimeHelperTable` wired to `Machine`.
RuntimeHelperTable MakeDefaultRuntimeHelpers();

}  // namespace prism
