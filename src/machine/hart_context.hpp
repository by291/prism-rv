#pragma once

// =============================================================================
// machine/hart_context.hpp — Per-Hart Isolated Architectural & Execution State
// =============================================================================
//
// Defines `HartContext`, the self-contained per-hart execution bundle shared by
// `Machine`, `ExecutionEngine`, `SmpCoordinator`, and `MachineGdbAdapter`.
//
// CONCURRENCY & CACHE-LINE INVARIANTS:
// 1. Each `HartContext` is heap-allocated individually (`std::unique_ptr`) with
//    `alignas(64) CpuState cpu` at offset 0 to eliminate cross-core false
//    sharing under SMP execution.
// 2. Every hart owns its private `SoftTlb`, `CsrBank`, `Translator`, `Mmu`,
//    `ExecStats`, and `ExecutionEngine`, requiring zero global compilation locks.
// 3. Remote harts NEVER mutate `cpu.exec_budget` or `engine` directly; cross-
//    hart SMC invalidations are pushed onto `pending_smc_pages` under `smc_mu`
//    and drained exclusively on this hart's own thread.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/stats.hpp"
#include "core/types.hpp"
#include "frontend/translator.hpp"
#include "mmu/address_space.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism {

class ExecutionEngine;

// RISC-V M-mode power-on / boot ABI register values applied uniformly on cold
// boot and warm reboot (`a0 = hart_id`, `a1 = dtb_addr`, `a2 = fw_dynamic_info`).
struct HartBootParams {
  Addr entry_pc = 0;
  Addr dtb_addr = 0;
  Addr fw_dynamic_info_addr = 0;
};

// Per-hart isolated execution context owned by `Machine`.
struct HartContext {
  alignas(64) CpuState cpu{};
  uint32_t hart_id = 0;

  SoftTlb tlb;
  CsrBank csrs;
  ExecStats stats{};
  RuntimeEnv env{};
  Translator translator;
  Mmu mmu;

  // Pluggable execution engine (`JitExecutionEngine` or `IrInterpExecutionEngine`).
  std::unique_ptr<ExecutionEngine> engine;

  // Cross-hart SMC invalidation queue populated by remote writers and drained
  // exclusively on this hart's own thread at slice boundaries and `fence.i`.
  std::mutex smc_mu;
  std::vector<uint64_t> pending_smc_pages;
  std::atomic<bool> has_pending_smc{false};

  uint64_t last_instret = 0;
  uint64_t tick_remainder = 0;

  // Out-of-line constructor and destructor keep `ExecutionEngine`
  // forward-declared here so callers do not need `execution_engine.hpp`.
  HartContext(uint32_t id, const IsaConfig& isa, const RuntimeHelperTable& helpers,
              AddressSpace& bus, std::function<void(uint64_t)> on_code_page_write, bool smp_mode);
  ~HartContext();

  // Resets per-hart architectural state to the standard RISC-V M-mode boot ABI
  // (`a0 = hart_id`, `a1 = boot.dtb_addr`, `a2 = boot.fw_dynamic_info_addr`,
  // `pc = boot.entry_pc`, `priv = MACHINE`), synchronizing `Mmu`'s active
  // SoftTLB bank and the execution engine's privilege-keyed caches.
  //
  // When `is_warm_reboot` is `true`, also drains `pending_smc_pages` under
  // `smc_mu`, calls `mmu.FlushAllTlb()` (clearing all 4 SoftTLB banks, cached
  // per-bank `(satp, MXR)` contexts, and `Svnapot` tracking), resets `csrs` and
  // `cpu` (preserving inline JIT counters and `jump_cache_ptr`), and resets
  // `env` and retired-instruction/tick slice bookkeeping.
  void ResetToBoot(const HartBootParams& boot, bool is_warm_reboot);

  HartContext(const HartContext&) = delete;
  HartContext& operator=(const HartContext&) = delete;
};

}  // namespace prism
