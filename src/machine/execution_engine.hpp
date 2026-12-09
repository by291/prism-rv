#pragma once

// =============================================================================
// machine/execution_engine.hpp — Pluggable Hart Execution Engine (`JIT` / `IR`)
// =============================================================================
//
// Extracts all guest instruction execution, TB resolution, host-agnostic JIT
// slice dispatch, `edge_hot` chaining heuristics, and IR-interpreter stepping
// out of `Machine` behind a clean virtual `ExecutionEngine` boundary:
//   - `CreateJitExecutionEngine(...)`: host JIT engine sharing the process-wide
//     `JitTrampoline` while owning per-hart `CodeCache`, `JitBackend`, `TbCache`,
//     and `edge_hot`.
//   - `CreateIrInterpExecutionEngine(...)`: Reference flat-IR interpreter loop.
//
// HEADER HYGIENE: keeps `JitBackend`, `JitTrampoline`, `CodeCache`, `TbCache`,
// and all host ISA / AsmJit headers strictly private to `execution_engine.cpp`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_set>

#include "core/status.hpp"
#include "core/types.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

class AddressSpace;
struct HartContext;
class IsaConfig;
struct RuntimeHelperTable;
class SharedTbStore;
struct TrapCause;

// Configuration options shared by JIT and IR-interpreter execution engines.
struct ExecutionOptions {
  bool dump_ir = false;
  bool dump_asm = false;
  bool trace_tb = false;
  bool trace_trap = false;
  bool enable_inline_stats = false;
  size_t code_cache_bytes = 0;  // 0 selects `CodeCache::kDefaultCapacityBytes`.
  std::shared_ptr<spdlog::logger> logger;
};

// Host callbacks bridging `ExecutionEngine` to `SmpCoordinator` without
// coupling the execution engine directly to board or SMP internals.
struct ExecutionCallbacks {
  std::function<bool()> should_stop;
  std::function<bool()> safepoint_requested;
  std::function<void(HartContext&)> drain_pending_smc;
  std::function<void(HartContext&, Addr)> mark_code_page;
  std::function<void(HartContext&)> clear_all_code_pages;
  std::function<void(HartContext&)> request_shared_flush;
};

// Summary returned after executing one slice on a hart.
struct SliceOutcome {
  bool hit_breakpoint = false;
  bool hit_watchpoint = false;
  uint64_t max_expected_insns = 0;  // Upper bound for CLINT retired-insn accounting.
};

// Delivers a synchronous exception or asynchronous interrupt to `hart`,
// synchronizing the 4-bank SoftTLB and active JIT privilege bank on mode or
// translation-bit changes.
void DeliverTrapToHart(HartContext& hart, const TrapCause& trap, bool trace_trap,
                       spdlog::logger* logger);

// Abstract per-hart execution engine (`JIT` or `IR_INTERP`).
class ExecutionEngine {
 public:
  virtual ~ExecutionEngine() = default;

  // Executes one bounded slice of up to `slice_budget` guest instructions.
  virtual Result<SliceOutcome> RunSlice(HartContext& hart, uint64_t slice_budget,
                                        const std::unordered_set<Addr>* breakpoints) = 0;

  // Retires exactly one guest instruction via the shared frontend IR without
  // inserting a throwaway 1-insn TB into the JIT cache (used by GDB step).
  // Returns `true` iff a pre-access host GDB watchpoint aborted execution.
  virtual bool StepOne(HartContext& hart, const std::unordered_set<Addr>* breakpoints) = 0;

  // Cache invalidation and privilege-bank synchronization hooks (no-ops on IR).
  virtual void InvalidatePhysPage(HartContext& hart, Addr page_base) = 0;
  virtual void FlushAll(HartContext& hart) = 0;
  virtual void FlushVaddr(HartContext& hart) = 0;
  virtual void SyncPriv(HartContext& hart, PrivMode priv) = 0;
};

// Creates a machine-wide thread-safe `SharedTbStore` (used when `--smp > 1`).
// `capacity_bytes == 0` selects `SharedTbStore::kDefaultCapacityBytes` (`64 MiB`).
Result<std::unique_ptr<SharedTbStore>> CreateSharedTbStore(size_t capacity_bytes, AddressSpace& bus,
                                                           const RuntimeHelperTable& helpers,
                                                           bool enable_inline_stats = false);

// Creates a per-hart host JIT execution engine and binds `hart.cpu.jump_cache_ptr`.
// When `shared_store != nullptr` (`--smp > 1`), shares `CodeCache` and physical
// TBs across all harts while keeping each hart's 3-bank `LocalVaddrCache` lock-free.
Result<std::unique_ptr<ExecutionEngine>> CreateJitExecutionEngine(
    HartContext& hart, const IsaConfig& isa, AddressSpace& bus, const RuntimeHelperTable& helpers,
    ExecutionOptions opts, ExecutionCallbacks callbacks, SharedTbStore* shared_store = nullptr);

// Creates a per-hart reference flat-IR interpreter execution engine.
std::unique_ptr<ExecutionEngine> CreateIrInterpExecutionEngine(ExecutionOptions opts);

}  // namespace prism
