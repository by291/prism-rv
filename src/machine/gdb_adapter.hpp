#pragma once

// =============================================================================
// machine/gdb_adapter.hpp — Multi-Hart `GdbTarget` Adapter & Breakpoint Table
// =============================================================================
//
// Bridges `GdbStub` to all guest `HartContext` instances (per-hart registers,
// descriptor-driven CSR XML table, side-effect-free MMU reads/writes, thread
// extra info, and shared SW/HW breakpoint sets) without coupling `GdbStub` to
// `Machine` internals or needing `friend` access.
//
// CONCURRENCY CONTRACT:
//   - All `GdbTarget` methods (`ReadReg`, `WriteReg`, `ReadMemory`,
//     `WriteMemory`, `AddBreakpoint`, `RemoveBreakpoint`, `ClearAllBreakpoints`,
//     `ThreadExtraInfo`) are invoked strictly while ALL guest harts are parked
//     inside GDB's all-stop safepoint (or before worker threads spawn).
//   - While harts are running, `AllBreakpoints()` is strictly read-only, so
//     every hart's `RunSlice()` can probe it lock-free without data races.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/types.hpp"
#include "debug/gdb_target.hpp"

namespace prism {

struct HartContext;
class IsaConfig;

// Adapts all guest `HartContext`s to `GdbTarget` and manages active breakpoints
// and host watchpoints.
class MachineGdbAdapter final : public GdbTarget {
 public:
  MachineGdbAdapter(std::vector<std::unique_ptr<HartContext>>& harts, const IsaConfig& isa,
                    std::function<void()> on_flush_all_jit,
                    std::function<void()> on_flush_all_tlb = {});

  const IsaConfig& Isa() const noexcept override { return isa_; }
  std::span<const GdbCsrEntry> CsrList() const noexcept override { return gdb_csr_list_; }

  uint32_t HartCount() const noexcept override { return static_cast<uint32_t>(harts_.size()); }
  std::string ThreadExtraInfo(uint32_t hart_id) const override;

  bool ReadReg(uint32_t hart_id, uint32_t regnum, std::vector<uint8_t>& out) const override;
  bool WriteReg(uint32_t hart_id, uint32_t regnum, std::span<const uint8_t> data) override;

  bool ReadMemory(uint32_t hart_id, Addr vaddr, size_t len,
                  std::vector<uint8_t>& out) const override;
  bool WriteMemory(uint32_t hart_id, Addr vaddr, std::span<const uint8_t> data) override;

  bool AddBreakpoint(Addr vaddr, bool is_hw) override;
  bool RemoveBreakpoint(Addr vaddr, bool is_hw) override;
  bool AddWatchpoint(Addr vaddr, uint64_t len, WatchpointType type) override;
  bool RemoveWatchpoint(Addr vaddr, uint64_t len, WatchpointType type) override;
  void ClearAllBreakpoints() override;

  // Returns the combined set of active software and hardware breakpoint PCs.
  const std::unordered_set<Addr>& AllBreakpoints() const noexcept { return all_breakpoints_; }

  // Returns the active host GDB watchpoints (mutated strictly at safepoints,
  // read lock-free across all harts while running).
  const std::vector<Watchpoint>& Watchpoints() const noexcept { return watchpoints_; }

  // Classifies an active breakpoint at `pc` as `SW_BREAK`, `HW_BREAK`, or `TRAP`.
  GdbStopReason BreakpointStopReason(Addr pc) const noexcept;

 private:
  void InitCsrList();
  HartContext* HartAt(uint32_t hart_id) noexcept;
  const HartContext* HartAt(uint32_t hart_id) const noexcept;

  std::vector<std::unique_ptr<HartContext>>& harts_;
  const IsaConfig& isa_;
  std::function<void()> on_flush_all_jit_;
  std::function<void()> on_flush_all_tlb_;

  std::vector<GdbCsrEntry> gdb_csr_list_;
  std::unordered_set<Addr> sw_breakpoints_;
  std::unordered_set<Addr> hw_breakpoints_;
  std::unordered_set<Addr> all_breakpoints_;
  std::vector<Watchpoint> watchpoints_;
};

}  // namespace prism
