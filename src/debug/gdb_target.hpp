#pragma once

// =============================================================================
// debug/gdb_target.hpp — Abstract Debugger Target Interface & Register Layout
// =============================================================================
//
// Decouples the GDB Remote Serial Protocol server (`GdbStub`) from `Machine`
// internals so protocol dispatch, XML generation, and TCP handling can be
// tested deterministically with a lightweight mock target and shared across
// single-hart and multi-hart SMP execution without rewriting the RSP layer.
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
#include <string>
#include <vector>

#include "core/isa_config.hpp"
#include "core/types.hpp"
#include "core/watchpoint.hpp"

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
  TRAP,          // Entry pause or single-step (`T05thread:01;`).
  SW_BREAK,      // Software breakpoint `Z0` (`T05swbreak:;thread:01;`).
  HW_BREAK,      // Hardware breakpoint `Z1` (`T05hwbreak:;thread:01;`).
  WATCH_WRITE,   // Write watchpoint `Z2` (`T05watch:<hex>;thread:01;`).
  WATCH_READ,    // Read watchpoint `Z3` (`T05rwatch:<hex>;thread:01;`).
  WATCH_ACCESS,  // Access watchpoint `Z4` (`T05awatch:<hex>;thread:01;`).
  INTERRUPT,     // Asynchronous `Ctrl-C` (`S02` on 1-hart, `T02thread:<tid>;` on SMP).
  EXITED,        // Guest terminated cleanly (`W<exit_code>`).
};

// Execution command returned by `GdbStub::ServeUntilResume` to `Machine::Run`.
enum class GdbAction : uint8_t {
  NONE,
  CONTINUE,
  STEP,
  DETACH,
  KILL,
};

// Resume directive returned by `GdbStub::ServeUntilResume`, pairing the
// requested action with the 0-based guest hart index targeted by `s`/`vCont;s`.
struct GdbResumeRequest {
  GdbAction action = GdbAction::NONE;
  uint32_t target_hart = 0U;
};

// Declarative CSR descriptor published in `riscv-64bit-csr.xml`.
struct GdbCsrEntry {
  uint16_t addr = 0;
  const char* name = "";
};

// Abstract stateless multi-hart target inspected and controlled by `GdbStub`.
// All RSP thread-selection state (`Hg`, `Hc`, stop thread) lives in `GdbStub`,
// which passes the resolved 0-based `hart_id` explicitly on each call.
class GdbTarget {
 public:
  virtual ~GdbTarget() = default;

  virtual const IsaConfig& Isa() const noexcept = 0;

  // Returns the list of ISA-enabled CSRs to publish in `riscv-64bit-csr.xml`.
  virtual std::span<const GdbCsrEntry> CsrList() const noexcept = 0;

  // Number of guest harts exposed as 1-based GDB threads (`1..HartCount()`).
  virtual uint32_t HartCount() const noexcept { return 1U; }

  // Human-readable per-hart summary returned for `qThreadExtraInfo,<tid>`
  // (for example, `"Hart 0 (M)"` or `"Hart 1 (S, WFI)"`).
  virtual std::string ThreadExtraInfo(uint32_t hart_id) const {
    return "Hart " + std::to_string(hart_id);
  }

  // Reads register `regnum` on `hart_id` into `out` in target little-endian
  // byte order. Returns `false` if `hart_id` or `regnum` is unsupported.
  virtual bool ReadReg(uint32_t hart_id, uint32_t regnum, std::vector<uint8_t>& out) const = 0;

  // Writes register `regnum` on `hart_id` from little-endian `data`. Returns
  // `false` if `hart_id`/`regnum` is unsupported, read-only, or size mismatches.
  virtual bool WriteReg(uint32_t hart_id, uint32_t regnum, std::span<const uint8_t> data) = 0;

  // Side-effect-free virtual/physical guest memory read using `hart_id`'s MMU (`m`).
  virtual bool ReadMemory(uint32_t hart_id, Addr vaddr, size_t len,
                          std::vector<uint8_t>& out) const = 0;

  // Side-effect-free atomic guest memory write using `hart_id`'s MMU (`M` / `X`).
  virtual bool WriteMemory(uint32_t hart_id, Addr vaddr, std::span<const uint8_t> data) = 0;

  // Adds/removes software (`is_hw == false`) or hardware (`is_hw == true`)
  // instruction breakpoints at guest virtual PC `vaddr` across all harts.
  virtual bool AddBreakpoint(Addr vaddr, bool is_hw) = 0;
  virtual bool RemoveBreakpoint(Addr vaddr, bool is_hw) = 0;

  // Adds/removes host-managed data watchpoints (`Z2` write, `Z3` read, `Z4`
  // access) over guest virtual byte range `[vaddr, vaddr + len)` across all
  // harts. Default returns `false` for targets without watchpoint support.
  virtual bool AddWatchpoint(Addr /*vaddr*/, uint64_t /*len*/, WatchpointType /*type*/) {
    return false;
  }
  virtual bool RemoveWatchpoint(Addr /*vaddr*/, uint64_t /*len*/, WatchpointType /*type*/) {
    return false;
  }

  // Clears all active breakpoints and watchpoints (called on detach/kill/EOF).
  virtual void ClearAllBreakpoints() = 0;
};

}  // namespace prism
