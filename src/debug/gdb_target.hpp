#pragma once

// =============================================================================
// debug/gdb_target.hpp — Abstract Debugger Target Interface & Register Layout
// =============================================================================
//
// Decouples the GDB Remote Serial Protocol server (`GdbStub`) from `Machine`
// internals so protocol dispatch, XML generation, and TCP handling can be
// tested deterministically with a lightweight mock target and later extended
// to Phase 4 multi-hart SMP without rewriting the RSP layer.
//
// CANONICAL RISC-V GDB REGISTER NUMBERING (matches QEMU & GNU GDB `riscv:rv64`):
//   - `0..31`           : GPRs `x0..x31` (`zero`..`t6`, 64-bit LE)
//   - `32`              : `pc` (64-bit LE)
//   - `33..64`          : FPRs `f0..f31` (`ft0`..`ft11`, 64-bit if D else 32-bit)
//   - `65`              : virtual `priv` register (64-bit LE: 0=U, 1=S, 3=M)
//   - `65 + csr_addr`   : architectural 12-bit CSRs (`csr_addr` in `0x001..0xFFF`)
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/isa_config.hpp"
#include "core/types.hpp"

namespace prism {

// Canonical GDB RSP register numbers for RISC-V RV64GC targets.
inline constexpr uint32_t kGdbRegCountGpr = 32U;
inline constexpr uint32_t kGdbRegPc = 32U;
inline constexpr uint32_t kGdbRegCountCore = 33U;  // `x0..x31` + `pc` in `g`/`G` packets.
inline constexpr uint32_t kGdbRegFprBase = 33U;
inline constexpr uint32_t kGdbRegCountFpr = 32U;
inline constexpr uint32_t kGdbRegPriv = 65U;
inline constexpr uint32_t kGdbRegCsrBase = 65U;  // CSR `addr` sits at `65 + addr`.

// Reason the guest transitioned from running/stepping to stopped in `GdbStub`.
enum class GdbStopReason : uint8_t {
  NONE,
  TRAP,       // Entry pause or single-step (`T05thread:01;`).
  SW_BREAK,   // Software breakpoint `Z0` (`T05swbreak:;thread:01;`).
  HW_BREAK,   // Hardware breakpoint `Z1` (`T05hwbreak:;thread:01;`).
  INTERRUPT,  // Asynchronous `Ctrl-C` (`S02`).
  EXITED,     // Guest terminated cleanly (`W<exit_code>`).
};

// Execution command returned by `GdbStub::ServeUntilResume` to `Machine::Run`.
enum class GdbAction : uint8_t {
  NONE,
  CONTINUE,
  STEP,
  DETACH,
  KILL,
};

// Declarative CSR descriptor published in `riscv-64bit-csr.xml`.
struct GdbCsrEntry {
  uint16_t addr = 0;
  const char* name = "";
};

// Abstract target inspected and controlled by `GdbStub`.
class GdbTarget {
 public:
  virtual ~GdbTarget() = default;

  virtual const IsaConfig& Isa() const noexcept = 0;

  // Returns the list of ISA-enabled CSRs to publish in `riscv-64bit-csr.xml`.
  virtual std::span<const GdbCsrEntry> CsrList() const noexcept = 0;

  // Reads register `regnum` into `out` in target little-endian byte order.
  // Returns `false` if `regnum` is not supported under the active ISA.
  virtual bool ReadReg(uint32_t regnum, std::vector<uint8_t>& out) const = 0;

  // Writes register `regnum` from little-endian `data`. Returns `false` if
  // `regnum` is unsupported, read-only, or `data.size()` mismatches width.
  virtual bool WriteReg(uint32_t regnum, std::span<const uint8_t> data) = 0;

  // Side-effect-free virtual/physical guest memory read (`m` packet).
  virtual bool ReadMemory(Addr vaddr, size_t len, std::vector<uint8_t>& out) const = 0;

  // Side-effect-free atomic guest memory write (`M` / `X` packets).
  virtual bool WriteMemory(Addr vaddr, std::span<const uint8_t> data) = 0;

  // Adds/removes software (`is_hw == false`) or hardware (`is_hw == true`)
  // instruction breakpoints at guest virtual PC `vaddr`.
  virtual bool AddBreakpoint(Addr vaddr, bool is_hw) = 0;
  virtual bool RemoveBreakpoint(Addr vaddr, bool is_hw) = 0;
  virtual void ClearAllBreakpoints() = 0;
};

}  // namespace prism
