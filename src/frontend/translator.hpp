#pragma once

// =============================================================================
// frontend/translator.hpp — Translation Block (TB) Driver
// =============================================================================
//
// Defines `Translator`, the frontend driver that fetches guest instructions via
// `Mmu::FetchNoTrap`, decodes RV64IMAC/Zicsr/Privileged parcels, lowers
// straight-line sequences into a flat `IrBlock`, runs `OptimizeIr` + `VerifyIr`,
// enforces QEMU-exact Translation Block termination boundaries:
//   - Any control-flow, trap, privilege-return, serializing, or CSR-write
//     instruction returning `TransStatus::EndBlock`.
//   - Configurable maximum instruction limit (`max_tb_insns`, default 64).
//   - 4 KiB page boundaries: multi-instruction TBs stop before straddling a
//     page boundary (`pc & 0xFFF == 0xFFE` for a 32-bit instruction) and stop
//     immediately after any instruction crossing into the next 4 KiB page.
//     A page-straddling 32-bit instruction at TB index 0 translates alone and
//     reports exact second-page `tval` (`pc + 2`) if page 2 faults on fetch.
// =============================================================================

#include <cstdint>
#include <unordered_set>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/tb_spec_flags.hpp"
#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_optimizer.hpp"
#include "mmu/mmu.hpp"

namespace prism {

// Frontend Translation Block driver producing verified, optimized `IrBlock`s.
class Translator {
 public:
  Translator(const IsaConfig& isa, const RuntimeHelperTable& helpers, uint32_t max_tb_insns = 64);

  // Translates one guest Translation Block starting at `start_pc`.
  // Fetch faults on instruction #0 yield an `IrBlock` that raises the exact
  // synchronous fault when executed (`cpu.trap_pending` is NOT left set by
  // `TranslateBlock` itself); fetch failures on later instructions cleanly
  // terminate the TB at `pc` without speculative faulting.
  //
  // When `breakpoints` is non-null, any instruction at index `> 0` whose PC
  // appears in `*breakpoints` truncates the TB immediately before that PC so
  // no multi-instruction TB spans across a debugger breakpoint. When
  // `max_insns_override > 0`, it caps the TB length (e.g., `1` for single-step).
  // When `pcrel` is true, emitted IR anchors all PC-dependent values on
  // `cpu.pc_page_base` (`READ_PC_PAGE_BASE`) so the compiled block can be
  // reused across distinct ASLR virtual addresses backed by the same physical
  // 4 KiB page.
  IrBlock TranslateBlock(const CpuState& cpu, const CsrBank& csrs, Mmu& mmu, Addr start_pc,
                         const std::unordered_set<Addr>* breakpoints = nullptr,
                         uint32_t max_insns_override = 0, bool pcrel = false);

  // Overload taking pre-captured `TbSpecFlags` so `Machine` and `TbCache`
  // guarantee exact agreement between `TbKey::flags` and frontend specialization.
  IrBlock TranslateBlock(const CpuState& cpu, const CsrBank& csrs, Mmu& mmu, Addr start_pc,
                         const std::unordered_set<Addr>* breakpoints, uint32_t max_insns_override,
                         TbSpecFlags spec);

  uint32_t MaxTbInsns() const noexcept { return max_tb_insns_; }

 private:
  IsaConfig isa_;
  RuntimeHelperTable helpers_;
  uint32_t max_tb_insns_;
  IrOptScratch opt_scratch_;
};

}  // namespace prism
