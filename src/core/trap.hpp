#pragma once

// =============================================================================
// core/trap.hpp — RISC-V Trap Causes & Privilege Transition Declarations
// =============================================================================
//
// Defines RISC-V exception/interrupt cause encodings (`TrapCause`, embedded as
// a standard-layout POD inside `CpuState`) and declares the architectural trap
// entry/return and interrupt arbitration routines (`take_trap`, `exec_mret`,
// `exec_sret`, `check_pending_interrupt`).
//
// HEADER HYGIENE:
// - `cpu_state.hpp` includes `trap.hpp`, so `trap.hpp` forward-declares
//   `CpuState` and `CsrBank` rather than including `cpu_state.hpp` or
//   `csr.hpp`.
// =============================================================================

#include <cstdint>
#include <optional>
#include <type_traits>

namespace prism {

struct CpuState;
class CsrBank;

// Synchronous exception cause codes matching RISC-V Privileged Spec Table 3.6
// (`mcause` / `scause` values when interrupt bit [63] is 0).
enum class ExceptionCode : uint64_t {
    INSTRUCTION_ADDRESS_MISALIGNED = 0,
    INSTRUCTION_ACCESS_FAULT = 1,
    ILLEGAL_INSTRUCTION = 2,
    BREAKPOINT = 3,
    LOAD_ADDRESS_MISALIGNED = 4,
    LOAD_ACCESS_FAULT = 5,
    STORE_AMO_ADDRESS_MISALIGNED = 6,
    STORE_AMO_ACCESS_FAULT = 7,
    ENVIRONMENT_CALL_FROM_U = 8,
    ENVIRONMENT_CALL_FROM_S = 9,
    ENVIRONMENT_CALL_FROM_M = 11,
    INSTRUCTION_PAGE_FAULT = 12,
    LOAD_PAGE_FAULT = 13,
    STORE_AMO_PAGE_FAULT = 15,
};

// Asynchronous interrupt cause codes matching RISC-V Privileged Spec Table 3.6
// (`mcause` / `scause` values when interrupt bit [63] is 1).
enum class InterruptCode : uint64_t {
    SUPERVISOR_SOFTWARE = 1,
    MACHINE_SOFTWARE = 3,
    SUPERVISOR_TIMER = 5,
    MACHINE_TIMER = 7,
    SUPERVISOR_EXTERNAL = 9,
    MACHINE_EXTERNAL = 11,
};

// Architectural trap payload passed between MMU/helpers, JIT exit stubs, and
// privilege transition handlers (`take_trap`).
//
// Kept strictly standard-layout and trivially copyable because `TrapCause` is
// embedded directly inside `CpuState` for offset-based ARM64 JIT inspection.
struct TrapCause {
    bool is_interrupt = false;  // True for asynchronous interrupt (mcause[63] = 1)
    uint64_t code = 0;          // Architectural exception or interrupt code
    uint64_t tval = 0;          // Faulting address, raw instruction, or 0

    static constexpr TrapCause Exception(ExceptionCode exc, uint64_t trap_val = 0) noexcept {
        return TrapCause{false, static_cast<uint64_t>(exc), trap_val};
    }

    static constexpr TrapCause Interrupt(InterruptCode irq) noexcept {
        return TrapCause{true, static_cast<uint64_t>(irq), 0};
    }

    // Encodes the RV64 `mcause` / `scause` register value: bit 63 indicates an
    // interrupt, and bits [62:0] carry the exception or interrupt code.
    constexpr uint64_t EncodedCause() const noexcept {
        return (is_interrupt ? (uint64_t{1} << 63) : 0ULL) | code;
    }
};

static_assert(std::is_standard_layout_v<TrapCause>,
              "TrapCause must remain standard-layout for embedding in CpuState");
static_assert(std::is_trivially_copyable_v<TrapCause>, "TrapCause must remain trivially copyable");

// Delivers a synchronous exception or asynchronous interrupt to M-mode or S-mode
// (honoring `medeleg`/`mideleg`, updating `mepc`/`sepc`, `mcause`/`scause`,
// `mtval`/`stval`, `mstatus`/`sstatus`, `pc`, `priv`, and clearing LR/SC).
void TakeTrap(CpuState& cpu, CsrBank& csrs, const TrapCause& trap);

// Executes `MRET`: returns `false` if `cpu.priv != PrivMode::Machine`; otherwise
// restores `pc = mepc`, `priv = MPP`, `MIE = MPIE`, sets `MPIE = 1`, resets
// `MPP` to the lowest supported mode, clears `MPRV` when `next_priv != M`,
// and invalidates any LR/SC reservation.
bool ExecMret(CpuState& cpu, CsrBank& csrs);

// Executes `SRET`: returns `false` if `cpu.priv == PrivMode::User`, S-mode is
// unsupported, or `cpu.priv == PrivMode::Supervisor && mstatus.TSR == 1`;
// otherwise restores `pc = sepc`, `priv = SPP`, `SIE = SPIE`, sets `SPIE = 1`,
// `SPP = 0`, clears `MPRV = 0`, and invalidates any LR/SC reservation.
bool ExecSret(CpuState& cpu, CsrBank& csrs);

// Checks `effective_mip() & mie()` against `mideleg` and global `MIE`/`SIE`
// enable rules for `cpu.priv`, returning the highest-priority deliverable
// interrupt (`MEI > MSI > MTI > SEI > SSI > STI`) or `std::nullopt`.
std::optional<TrapCause> CheckPendingInterrupt(const CpuState& cpu, const CsrBank& csrs);

}  // namespace prism
