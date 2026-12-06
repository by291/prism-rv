// =============================================================================
// frontend/translator.cpp — Translation Block (TB) Driver Implementation
// =============================================================================

#include "frontend/translator.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <string>

#include "core/trap.hpp"
#include "frontend/decode_table.hpp"
#include "frontend/decoded_inst.hpp"
#include "frontend/trans_context.hpp"
#include "ir/ir_builder.hpp"
#include "ir/ir_optimizer.hpp"
#include "ir/ir_verifier.hpp"

namespace prism {
namespace {

// Consumes a fetch trap recorded by `Mmu::fetch` so `translate_block` itself
// never leaves `cpu.trap_pending == true`, and either emits a fault-raising TB
// (when instruction #0 faulted) or ends the TB cleanly before the faulting PC.
void HandleFetchFailure(CpuState& cpu, IrBuilder& builder, TransContext& ctx, uint16_t insns) {
  const TrapCause fault = cpu.pending_trap;
  cpu.trap_pending = false;
  cpu.pending_trap = {};

  if (insns == 0U) {
    (void)EmitTrapExit(ctx, fault.code, fault.tval, /*tval_is_pc=*/(fault.tval == ctx.pc));
  } else {
    builder.EmitExitDirect(0, ctx.pc, insns);
  }
}

IrBlock FinalizeBlock(IrBuilder& builder, IrOptScratch& opt_scratch) {
  IrBlock block = builder.TakeBlock();
#ifndef NDEBUG
  std::string pre_err;
  assert(VerifyIr(block, &pre_err) && "IR verification failed before optimization");
#endif
  OptimizeIr(block, opt_scratch);
#ifndef NDEBUG
  std::string post_err;
  assert(VerifyIr(block, &post_err) && "IR verification failed after optimization");
#endif
  return block;
}

}  // namespace

Translator::Translator(const IsaConfig& isa, const RuntimeHelperTable& helpers,
                       uint32_t max_tb_insns)
    : isa_(isa),
      helpers_(helpers),
      max_tb_insns_(std::clamp<uint32_t>(max_tb_insns, 1U, std::numeric_limits<uint16_t>::max())) {}

IrBlock Translator::TranslateBlock(CpuState& cpu, const CsrBank& csrs, Mmu& mmu, Addr start_pc,
                                   const std::unordered_set<Addr>* breakpoints,
                                   uint32_t max_insns_override, bool pcrel) {
  return TranslateBlock(cpu, csrs, mmu, start_pc, breakpoints, max_insns_override,
                        TbSpecFlags::Capture(csrs, cpu, start_pc, pcrel));
}

IrBlock Translator::TranslateBlock(CpuState& cpu, const CsrBank& csrs, Mmu& mmu, Addr start_pc,
                                   const std::unordered_set<Addr>* breakpoints,
                                   uint32_t max_insns_override, TbSpecFlags spec) {
  // Never allow PC-relative compilation for `0x...FFE` page-straddling starts,
  // whose upper parcel and fetch faults depend on the adjacent virtual page.
  const bool pcrel = spec.pcrel && !TbSpecFlags::IsStraddlePc(start_pc);

  IrBuilder builder(start_pc);
  builder.SetPcRel(pcrel);
  TransContext ctx{builder, helpers_, start_pc, 0, spec.fs_state, spec.frm_invalid, pcrel};
  Addr pc = start_pc;
  uint16_t insns = 0;

  const uint32_t limit =
      (max_insns_override > 0U)
          ? std::min<uint32_t>(max_insns_override, std::numeric_limits<uint16_t>::max())
          : max_tb_insns_;

  // Enforce architectural IALIGN (`2` bytes with `C`, `4` bytes without `C`)
  // before touching instruction memory.
  const uint64_t align_mask = isa_.Has(IsaExt::C) ? 1ULL : 3ULL;
  if ((start_pc & align_mask) != 0ULL) {
    builder.SetCurrentGuestPc(start_pc, 0);
    (void)EmitTrapExit(ctx, static_cast<uint64_t>(ExceptionCode::INSTRUCTION_ADDRESS_MISALIGNED),
                       start_pc, /*tval_is_pc=*/true);
    return FinalizeBlock(builder, opt_scratch_);
  }

  while (insns < limit) {
    if (insns > 0U && breakpoints != nullptr && breakpoints->contains(pc)) {
      // Truncate strictly before a later breakpoint PC so control returns to
      // the dispatcher at `pc` before executing the breakpointed instruction.
      builder.EmitExitDirect(0, pc, insns);
      break;
    }

    ctx.pc = pc;
    ctx.insns_so_far = insns;
    builder.SetCurrentGuestPc(pc, insns);

    // Fetch the initial 16-bit parcel to distinguish 16-bit RVC vs 32-bit RV32.
    uint64_t lo_val = 0;
    if (!mmu.Fetch(cpu, csrs, pc, 2, lo_val)) {
      HandleFetchFailure(cpu, builder, ctx, insns);
      break;
    }

    const uint16_t lo16 = static_cast<uint16_t>(lo_val);
    uint32_t raw_bytes = lo16;
    bool straddled_page = false;

    if ((lo16 & 0x3U) == 0x3U) {
      if ((pc & kPageMask) == kStraddlePageOffset) {
        if (insns > 0U) {
          // Stop multi-instruction TBs strictly before a 4 KiB page boundary so
          // a subsequent page fault never hides behind an earlier instruction.
          builder.EmitExitDirect(0, pc, insns);
          break;
        }
        straddled_page = true;
      }

      uint64_t hi_val = 0;
      if (!mmu.Fetch(cpu, csrs, pc + 2ULL, 2, hi_val)) {
        HandleFetchFailure(cpu, builder, ctx, insns);
        break;
      }

      raw_bytes |= (static_cast<uint32_t>(static_cast<uint16_t>(hi_val)) << 16);
    }

    const DecodedInst inst = DecodeInstruction(raw_bytes, isa_);
    if (TranslateInstruction(ctx, inst) == TransStatus::END_BLOCK) {
      break;
    }

    ++insns;
    pc += inst.len;

    // Leave generous headroom below `kInvalidTemp` (`65535`) so no translated TB
    // can ever trigger `IrBlock::temp_overflow` in Release builds (`NDEBUG`).
    constexpr IrTemp kTempFlushThreshold = 60000U;
    if (insns >= limit || straddled_page || (pc & kPageMask) == 0ULL ||
        builder.TempCount() >= kTempFlushThreshold) {
      builder.EmitExitDirect(0, pc, insns);
      break;
    }
  }

  return FinalizeBlock(builder, opt_scratch_);
}

}  // namespace prism
