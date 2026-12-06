// =============================================================================
// core/runtime_helpers.hpp — Unified 4-Arg C-ABI Runtime Helpers & Packing
// =============================================================================
//
// Defines the shared C-ABI runtime helper table (`RuntimeHelperTable`) and the
// bit-packed argument codecs shared between the frontend IR translators
// (`src/frontend/trans_*.cpp`), the ARM64 SoftTLB slow paths (Task 10), and
// the runtime helper implementations (`src/core/runtime_helpers.cpp`, Task 7).
//
// ARCHITECTURAL & ABI INVARIANTS:
// 1. Every runtime helper invoked via `IrOp::CallHelper` or an inline JIT
//    slow-path stub shares one identical 5-parameter C-ABI signature:
//      `uint64_t fn(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)`
//    matching AAPCS64 (`x0` = `CpuState*`, `x1..x4` = `a0..a3`, `x0` = result)
//    and `IrInterpreter`'s `IrHelperFn` dispatch with zero type-punning UB.
// 2. All bit-packing and unpacking helpers live here as `constexpr` functions
//    so emitters and runtime implementations never duplicate bit offsets.
// 3. HEADER HYGIENE: forward-declares `CpuState` and `MemWidth` so `prism_core`
//    remains strictly decoupled from `ir/`.
// =============================================================================

#pragma once

#include <cstdint>
#include <functional>

#include "core/types.hpp"

namespace prism {

struct CpuState;
class CsrBank;
class Mmu;
class SoftTlb;
struct ExecStats;
enum class MemWidth : uint8_t;

// Runtime execution environment bound to `CpuState::machine_ptr`, providing
// C-ABI helpers uniform access to CSRs, Sv39 MMU, SoftTLB, stats, and cache
// invalidation hooks across both `IrInterpreter` and compiled ARM64 JIT code.
struct RuntimeEnv {
    CsrBank* csrs = nullptr;
    Mmu* mmu = nullptr;
    SoftTlb* tlb = nullptr;
    ExecStats* stats = nullptr;
    std::function<void()> on_flush_vaddr_cache;
    std::function<void()> on_flush_all_tbs;
    bool wfi_requested = false;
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
    Write = 0,  // `CSRRW` / `CSRRWI` (skip read side-effects iff `rd == 0`)
    Set = 1,    // `CSRRS` / `CSRRSI` (skip write side-effects iff `rs1/zimm == 0`)
    Clear = 2,  // `CSRRC` / `CSRRCI` (skip write side-effects iff `rs1/zimm == 0`)
};

// RV64A atomic operation kind passed to `RuntimeHelperTable::{lr,sc,amo}`.
enum class AmoOp : uint8_t {
    Lr = 0,
    Sc,
    Swap,
    Add,
    Xor,
    And,
    Or,
    Min,
    Max,
    MinU,
    MaxU,
};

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

constexpr uint64_t pack_mem_arg(MemWidth width, uint16_t insns_so_far = 0) noexcept {
    return (static_cast<uint64_t>(width) & 0xFFULL) | (static_cast<uint64_t>(insns_so_far) << 8);
}

constexpr MemWidth unpack_mem_width(uint64_t packed) noexcept {
    return static_cast<MemWidth>(packed & 0xFFULL);
}

constexpr uint16_t unpack_mem_insns(uint64_t packed) noexcept {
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

constexpr uint64_t pack_csr_arg(CsrOp op, uint16_t addr, RegIdx rd, RegIdx rs1,
                                uint16_t insns_so_far = 0) noexcept {
    return (static_cast<uint64_t>(op) & 0x3ULL) | ((static_cast<uint64_t>(addr) & 0xFFFULL) << 8) |
           ((static_cast<uint64_t>(rd) & 0x1FULL) << 20) |
           ((static_cast<uint64_t>(rs1) & 0x1FULL) << 25) |
           (static_cast<uint64_t>(insns_so_far) << 32);
}

constexpr CsrOp unpack_csr_op(uint64_t packed) noexcept {
    return static_cast<CsrOp>(packed & 0x3ULL);
}

constexpr uint16_t unpack_csr_addr(uint64_t packed) noexcept {
    return static_cast<uint16_t>((packed >> 8) & 0xFFFULL);
}

constexpr RegIdx unpack_csr_rd(uint64_t packed) noexcept {
    return static_cast<RegIdx>((packed >> 20) & 0x1FULL);
}

constexpr RegIdx unpack_csr_rs1(uint64_t packed) noexcept {
    return static_cast<RegIdx>((packed >> 25) & 0x1FULL);
}

constexpr uint16_t unpack_csr_insns(uint64_t packed) noexcept {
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

constexpr uint64_t pack_amo_arg(AmoOp op, MemWidth width, bool aq, bool rl,
                                uint16_t insns_so_far = 0) noexcept {
    return (static_cast<uint64_t>(op) & 0xFFULL) | ((static_cast<uint64_t>(width) & 0xFFULL) << 8) |
           (aq ? (uint64_t{1} << 16) : 0ULL) | (rl ? (uint64_t{1} << 17) : 0ULL) |
           (static_cast<uint64_t>(insns_so_far) << 32);
}

constexpr AmoOp unpack_amo_op(uint64_t packed) noexcept {
    return static_cast<AmoOp>(packed & 0xFFULL);
}

constexpr MemWidth unpack_amo_width(uint64_t packed) noexcept {
    return static_cast<MemWidth>((packed >> 8) & 0xFFULL);
}

constexpr bool unpack_amo_aq(uint64_t packed) noexcept {
    return ((packed >> 16) & 0x1ULL) != 0ULL;
}

constexpr bool unpack_amo_rl(uint64_t packed) noexcept {
    return ((packed >> 17) & 0x1ULL) != 0ULL;
}

constexpr uint16_t unpack_amo_insns(uint64_t packed) noexcept {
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

constexpr uint64_t pack_sfence_arg(RegIdx rs1, RegIdx rs2, uint16_t insns_so_far,
                                   uint32_t raw) noexcept {
    return (static_cast<uint64_t>(rs1) & 0x1FULL) | ((static_cast<uint64_t>(rs2) & 0x1FULL) << 5) |
           (static_cast<uint64_t>(insns_so_far) << 10) | (static_cast<uint64_t>(raw) << 32);
}

constexpr RegIdx unpack_sfence_rs1(uint64_t packed) noexcept {
    return static_cast<RegIdx>(packed & 0x1FULL);
}

constexpr RegIdx unpack_sfence_rs2(uint64_t packed) noexcept {
    return static_cast<RegIdx>((packed >> 5) & 0x1FULL);
}

constexpr uint16_t unpack_sfence_insns(uint64_t packed) noexcept {
    return static_cast<uint16_t>((packed >> 10) & 0xFFFFULL);
}

constexpr uint32_t unpack_sfence_raw(uint64_t packed) noexcept {
    return static_cast<uint32_t>(packed >> 32);
}

// -----------------------------------------------------------------------------
// C-ABI Runtime Helper Dispatch Table
// -----------------------------------------------------------------------------
// Populated once by `make_default_runtime_helpers()` (or with mock stubs in
// unit tests) and consumed by translators and the ARM64 JIT backend:
//   - `trap`:       `(cpu, cause_or_ecall, tval, pc, insns_so_far) -> 0`
//   - `mret`/`sret`: `(cpu, pc, insns_so_far, raw, 0) -> next_pc`
//   - `fence_i`:    `(cpu, next_pc, pc, insns_so_far, 0) -> 0`
//   - `wfi`:        `(cpu, next_pc, pc, insns_so_far, raw) -> 0`
// -----------------------------------------------------------------------------
struct RuntimeHelperTable {
    HelperFn load_slow = nullptr;
    HelperFn store_slow = nullptr;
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
};

// Default C-ABI runtime helper functions (implemented in `runtime_helpers.cpp`).
extern "C" {
uint64_t helper_load_slow(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_store_slow(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_csr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_amo(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_lr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_sc(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_trap(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_mret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_sret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_sfence_vma(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_fence_i(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
uint64_t helper_wfi(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3);
}

// Returns the default production `RuntimeHelperTable` wired to `Machine`.
RuntimeHelperTable make_default_runtime_helpers();

}  // namespace prism
