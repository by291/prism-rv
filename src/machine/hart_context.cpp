// =============================================================================
// machine/hart_context.cpp — Per-Hart Lifecycle & Boot-ABI Reset
// =============================================================================

#include "machine/hart_context.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <utility>

#include "machine/execution_engine.hpp"

namespace prism {

HartContext::HartContext(uint32_t id, const IsaConfig& isa, const RuntimeHelperTable& helpers,
                         AddressSpace& bus, std::function<void(uint64_t)> on_code_page_write,
                         bool smp_mode)
    : hart_id(id),
      tlb(),
      csrs(isa),
      translator(isa, helpers),
      mmu(bus, tlb, std::move(on_code_page_write), smp_mode) {}

HartContext::~HartContext() = default;

void HartContext::ResetToBoot(const HartBootParams& boot, bool is_warm_reboot) {
  if (is_warm_reboot) {
    // Drain any queued cross-hart SMC notifications left over from the prior
    // boot while worker threads are stopped.
    {
      std::lock_guard<std::mutex> lock(smc_mu);
      pending_smc_pages.clear();
      has_pending_smc.store(false, std::memory_order_release);
    }

    // Flush all 4 SoftTLB banks through `Mmu::FlushAllTlb()` rather than
    // `SoftTlb::FlushAll()` directly so `Mmu`'s cached per-bank `(satp, MXR)`
    // contexts and `Svnapot` tracking flag are cleared together with TLB tags.
    mmu.FlushAllTlb();
    csrs.Reset();

    // Preserve accumulated inline JIT statistics (`tlb_hits`,
    // `indirect_cache_hits`) and the engine-owned `jump_cache_ptr` across warm
    // reboots while zeroing all architectural registers and exit flags.
    const uint64_t saved_tlb_hits = cpu.tlb_hits;
    const uint64_t saved_indirect_hits = cpu.indirect_cache_hits;
    void* const saved_jump_cache = cpu.jump_cache_ptr;

    cpu = CpuState{};
    cpu.tlb_hits = saved_tlb_hits;
    cpu.indirect_cache_hits = saved_indirect_hits;
    cpu.jump_cache_ptr = saved_jump_cache;

    env.wfi_requested = false;
    env.suppress_gdb_watchpoints_once = false;
    env.gdb_watch_info = {};
    last_instret = 0ULL;
    tick_remainder = 0ULL;
  }

  // Standard RISC-V M-mode boot ABI: `a0 = hartid`, `a1 = dtb_paddr`,
  // `a2 = fw_dynamic_info`.
  cpu.pc = boot.entry_pc;
  cpu.priv = PrivMode::MACHINE;
  cpu.mhartid = hart_id;
  cpu.gpr[10] = hart_id;
  cpu.gpr[11] = boot.dtb_addr;
  cpu.gpr[12] = boot.fw_dynamic_info_addr;
  cpu.tlb_ptr = tlb.Data();
  cpu.machine_ptr = &env;

  // Select `TlbBank::MACHINE`, refresh `cpu.tlb_ptr` to the active bank, and
  // synchronize privilege-keyed execution engine caches.
  mmu.SyncActiveTlb(cpu, csrs);
  if (engine != nullptr) {
    engine->SyncPriv(*this, PrivMode::MACHINE);
  }
}

}  // namespace prism
