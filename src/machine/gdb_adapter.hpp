#pragma once

// =============================================================================
// machine/gdb_adapter.hpp — Single-Hart `GdbTarget` Adapter & Breakpoint Table
// =============================================================================
//
// Bridges `GdbStub` to Hart 0's `HartContext` (CPU registers, descriptor-driven
// CSR XML table, side-effect-free MMU reads/writes, and SW/HW breakpoint sets)
// without coupling `GdbStub` to `Machine` internals or needing `friend` access.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_set>
#include <vector>

#include "core/types.hpp"
#include "debug/gdb_target.hpp"

namespace prism {

struct HartContext;
class IsaConfig;

// Adapts Hart 0's `HartContext` to `GdbTarget` and manages active breakpoints.
class MachineGdbAdapter final : public GdbTarget {
 public:
  MachineGdbAdapter(HartContext& hart0, const IsaConfig& isa,
                    std::function<void()> on_flush_all_jit);

  const IsaConfig& Isa() const noexcept override { return isa_; }
  std::span<const GdbCsrEntry> CsrList() const noexcept override { return gdb_csr_list_; }

  bool ReadReg(uint32_t regnum, std::vector<uint8_t>& out) const override;
  bool WriteReg(uint32_t regnum, std::span<const uint8_t> data) override;

  bool ReadMemory(Addr vaddr, size_t len, std::vector<uint8_t>& out) const override;
  bool WriteMemory(Addr vaddr, std::span<const uint8_t> data) override;

  bool AddBreakpoint(Addr vaddr, bool is_hw) override;
  bool RemoveBreakpoint(Addr vaddr, bool is_hw) override;
  void ClearAllBreakpoints() override;

  // Returns the combined set of active software and hardware breakpoint PCs.
  const std::unordered_set<Addr>& AllBreakpoints() const noexcept { return all_breakpoints_; }

  // Classifies an active breakpoint at `pc` as `SW_BREAK`, `HW_BREAK`, or `TRAP`.
  GdbStopReason BreakpointStopReason(Addr pc) const noexcept;

 private:
  void InitCsrList();

  HartContext& hart_;
  const IsaConfig& isa_;
  std::function<void()> on_flush_all_jit_;

  std::vector<GdbCsrEntry> gdb_csr_list_;
  std::unordered_set<Addr> sw_breakpoints_;
  std::unordered_set<Addr> hw_breakpoints_;
  std::unordered_set<Addr> all_breakpoints_;
};

}  // namespace prism
