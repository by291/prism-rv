// =============================================================================
// jit/arm64/arm64_stubs.cpp — ARM64 C-ABI Calls, SoftTLB Fast Path, & Exit Stubs
// =============================================================================
//
// Emits all runtime-boundary code sequences shared across lowered TB bodies:
//   - Parallel-move-safe C-ABI argument setup (`EmitMoveArgsToCAbi`).
//   - Lazy `exec_budget` / `instret` accounting and `blr` trap checks.
//   - Inline SoftTLB fast path (`EmitSoftTlbFastPath`) and deferred slow-path
//     memory stubs (`EmitOutOfLineStubs`).
//   - Inline 2048-entry `JumpCache` tail-jump probe (`EmitIndirectJumpCacheProbe`)
//     and unchained direct, budget-expired, indirect, and trap exit stubs.
// =============================================================================

#include "jit/arm64/arm64_emitter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace prism::arm64_detail {

namespace {

// Saves or restores every caller-saved register (`x0..x15`) whose bit is set
// in `live_mask` at `[sp, #base_off + k * 8]`. Uses paired `stp`/`ldp` while
// `off <= 504` (ARM64 signed 7-bit scaled-by-8 pair-offset limit) and falls
// back cleanly to single `str`/`ldr` (`off <= 32760`) for mega-TBs or a
// trailing odd register.
void EmitCallerRegSaveRestore(EmitCtx& ctx, uint64_t live_mask, uint32_t base_off, bool is_save) {
  if (live_mask == 0ULL) {
    return;
  }

  std::array<uint8_t, 16> regs{};
  size_t count = 0;
  uint64_t remaining = live_mask;
  while (remaining != 0ULL && count < regs.size()) {
    const uint8_t reg = static_cast<uint8_t>(std::countr_zero(remaining));
    regs[count++] = reg;
    remaining &= (remaining - 1ULL);
  }

  asmjit::a64::Assembler& a = ctx.a;
  size_t i = 0;
  while (i < count) {
    const uint32_t off = base_off + static_cast<uint32_t>(i) * 8U;
    if (i + 1U < count && off <= 504U) {
      const asmjit::a64::Mem mem = asmjit::a64::ptr(asmjit::a64::sp, static_cast<int32_t>(off));
      if (is_save) {
        ctx.Check(a.stp(asmjit::a64::x(regs[i]), asmjit::a64::x(regs[i + 1U]), mem),
                  "stp mem_slow save");
      } else {
        ctx.Check(a.ldp(asmjit::a64::x(regs[i]), asmjit::a64::x(regs[i + 1U]), mem),
                  "ldp mem_slow restore");
      }
      i += 2U;
    } else {
      const asmjit::a64::Mem mem = asmjit::a64::ptr(asmjit::a64::sp, static_cast<int32_t>(off));
      if (is_save) {
        ctx.Check(a.str(asmjit::a64::x(regs[i]), mem), "str mem_slow save");
      } else {
        ctx.Check(a.ldr(asmjit::a64::x(regs[i]), mem), "ldr mem_slow restore");
      }
      ++i;
    }
  }
}

}  // namespace

void EmitMovU64(EmitCtx& ctx, const asmjit::a64::GpX& rd, uint64_t val) {
  if (val == 0) {
    ctx.Check(ctx.a.movz(rd, 0), "movz 0");
    return;
  }

  bool first = true;
  for (uint32_t shift = 0; shift < 64; shift += 16) {
    const uint32_t chunk = static_cast<uint32_t>((val >> shift) & 0xFFFFULL);
    if (chunk != 0) {
      if (first) {
        ctx.Check(ctx.a.movz(rd, chunk, shift), "movz chunk");
        first = false;
      } else {
        ctx.Check(ctx.a.movk(rd, chunk, shift), "movk chunk");
      }
    }
  }
}

void EmitLoadPcRelAddr(EmitCtx& ctx, const asmjit::a64::GpX& rd, const asmjit::a64::GpX& scratch,
                       uint64_t delta) {
  ctx.Check(ctx.a.ldr(rd, asmjit::a64::ptr(asmjit::a64::x19, kPcPageBaseOffset)),
            "ldr pc_page_base");
  if (delta == 0ULL) {
    return;
  }
  if (CanFoldAddSub64(delta)) {
    EmitAddSubImm64(ctx, rd, rd, /*is_sub=*/false, delta);
    return;
  }

  EmitMovU64(ctx, scratch, delta);
  ctx.Check(ctx.a.add(rd, rd, scratch), "add pc_page_base delta");
}

void EmitMoveArgsToCAbi(EmitCtx& ctx, const IrTemp* args, uint8_t argc, bool zero_unused) {
  const uint8_t count = std::min<uint8_t>(argc, 4);
  std::array<uint8_t, 4> cur_reg{};
  std::array<bool, 4> is_reg{};
  std::array<bool, 4> done{};

  for (uint8_t i = 0; i < count; ++i) {
    const TempLocation& loc = ctx.regalloc.locations[args[i]];
    if (!loc.is_spilled) {
      is_reg[i] = true;
      cur_reg[i] = loc.reg;
    } else {
      done[i] = true;  // Spilled args are loaded after all register moves finish.
    }
  }

  // Phase 1: Resolve all register-to-register moves (`cur_reg[i]` -> `x(1 + i)`).
  while (true) {
    bool any_pending = false;
    bool progressed = false;

    for (uint8_t i = 0; i < count; ++i) {
      if (!is_reg[i] || done[i]) {
        continue;
      }
      any_pending = true;
      const uint8_t target = static_cast<uint8_t>(1U + i);
      if (cur_reg[i] == target) {
        done[i] = true;
        progressed = true;
        continue;
      }

      bool target_still_needed = false;
      for (uint8_t j = 0; j < count; ++j) {
        if (j != i && is_reg[j] && !done[j] && cur_reg[j] == target) {
          target_still_needed = true;
          break;
        }
      }
      if (!target_still_needed) {
        ctx.Check(ctx.a.mov(asmjit::a64::x(target), asmjit::a64::x(cur_reg[i])), "mov c_arg");
        done[i] = true;
        progressed = true;
      }
    }

    if (!any_pending) {
      break;
    }
    if (!progressed) {
      // Break a permutation cycle in `x1..x4` by staging one operand into `x16`.
      for (uint8_t i = 0; i < count; ++i) {
        if (is_reg[i] && !done[i]) {
          const uint8_t broken_reg = cur_reg[i];
          ctx.Check(ctx.a.mov(asmjit::a64::x16, asmjit::a64::x(broken_reg)), "mov cycle break");
          for (uint8_t j = 0; j < count; ++j) {
            if (is_reg[j] && !done[j] && cur_reg[j] == broken_reg) {
              cur_reg[j] = 16U;
            }
          }
          break;
        }
      }
    }
  }

  // Phase 2: Load spilled arguments directly into `x1..x4`.
  for (uint8_t i = 0; i < count; ++i) {
    if (!is_reg[i]) {
      ctx.LoadSpill(asmjit::a64::x(1U + i), ctx.regalloc.locations[args[i]].spill_offset);
    }
  }

  // Phase 3: Optionally zero unused argument slots and set `x0 = CpuState*` (`x19`)
  // last so `x0` cannot be clobbered before it is read as an argument source.
  if (zero_unused) {
    for (uint8_t i = count; i < 4; ++i) {
      ctx.Check(ctx.a.movz(asmjit::a64::x(1U + i), 0), "zero unused c_arg");
    }
  }
  ctx.Check(ctx.a.mov(asmjit::a64::x0, asmjit::a64::x19), "mov x0, x19");
}

void EmitConsumeBudget(EmitCtx& ctx, uint16_t retired) {
  if (retired == 0U) {
    return;
  }

  if (retired <= 4095U) {
    ctx.Check(ctx.a.subs(asmjit::a64::x20, asmjit::a64::x20, retired), "subs x20 budget");
  } else {
    EmitMovU64(ctx, asmjit::a64::x17, retired);
    ctx.Check(ctx.a.subs(asmjit::a64::x20, asmjit::a64::x20, asmjit::a64::x17), "subs x20 reg");
  }
}

void EmitAllocateDynamicSp(EmitCtx& ctx, uint32_t total_frame_bytes) {
  // Split `total_frame_bytes` (16-byte aligned, <= 32768) into high 4 KiB
  // chunks (`imm12 << 12`) and low 12-bit remainder (`<= 4080`) so `sp` stays
  // 16-byte aligned at every instruction boundary without touching any scratch
  // register.
  const uint32_t hi = total_frame_bytes & ~0xFFFU;
  const uint32_t lo = total_frame_bytes & 0xFFFU;

  if (hi != 0U) {
    ctx.Check(ctx.a.sub(asmjit::a64::sp, asmjit::a64::x29, hi), "sub sp, x29, hi");
    if (lo != 0U) {
      ctx.Check(ctx.a.sub(asmjit::a64::sp, asmjit::a64::sp, lo), "sub sp, sp, lo");
    }
  } else {
    ctx.Check(ctx.a.sub(asmjit::a64::sp, asmjit::a64::x29, lo), "sub sp, x29, lo");
  }
}

void EmitRestoreDefaultSp(EmitCtx& ctx) {
  // Re-anchor `sp` to the trampoline's default 512-byte frame without touching
  // any GPR or NZCV flags (`x0` and `x28` remain live before `br x28`).
  ctx.Check(ctx.a.sub(asmjit::a64::sp, asmjit::a64::x29, Arm64Trampoline::kSpillFrameBytes),
            "sub sp, x29, default_frame");
}

void EmitIndirectJumpCacheProbe(EmitCtx& ctx, uint16_t insns_so_far) {
  asmjit::a64::Assembler& a = ctx.a;
  ctx.needs_indirect_exit = true;

  // Decrement signed `exec_budget` (`x20`) and check `x20 <= 0` BEFORE
  // probing `JumpCache` so budget exhaustion and serializing helpers
  // (`mret`/`sret`/`sfence.vma`/`fence.i`/`wfi`/CSR write setting
  // `exec_budget = 0`) always return directly to the C++ dispatcher.
  // `pc`/`next_pc` stores are deferred into `indirect_exit_common` so
  // `JumpCache` hits avoid writing `pc`/`next_pc`.
  if (insns_so_far > 0U) {
    EmitConsumeBudget(ctx, insns_so_far);
    ctx.Check(a.b_le(ctx.exit_indirect_budget_label), "b.le indirect budget");
  } else {
    ctx.Check(a.cmp(asmjit::a64::x20, 0), "cmp indirect budget");
    ctx.Check(a.b_le(ctx.exit_indirect_budget_label), "b.le indirect budget");
  }

  // Inline 2048-entry direct-mapped `JumpCache` probe:
  //   slot = jump_cache_ptr + (((next_pc >> 1) & 0x7FF) << 4)
  //   ldp {entry.vaddr, entry.tb_entry}, [slot]
  ctx.Check(a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kJumpCachePtrOffset)),
            "ldr jump_cache_ptr");
  ctx.Check(a.cbz(asmjit::a64::x16, ctx.exit_indirect_miss_label), "cbz jump_cache_ptr");
  ctx.Check(a.ubfx(asmjit::a64::x17, asmjit::a64::x0, 1, 11), "ubfx jump_cache_idx");
  ctx.Check(a.add(asmjit::a64::x16, asmjit::a64::x16, asmjit::a64::x17, asmjit::arm::lsl(4)),
            "add jump_cache_slot");
  ctx.Check(a.ldp(asmjit::a64::x17, asmjit::a64::x28, asmjit::a64::ptr(asmjit::a64::x16)),
            "ldp jump_cache_entry");
  ctx.Check(a.cmp(asmjit::a64::x17, asmjit::a64::x0), "cmp jump_cache_vaddr");
  ctx.Check(a.b_ne(ctx.exit_indirect_miss_label), "b.ne jump_cache_miss");
  ctx.Check(a.cbz(asmjit::a64::x28, ctx.exit_indirect_miss_label), "cbz jump_cache_tb");

  // Refresh `cpu.pc_page_base = target_pc & ~0xFFF` on every `JumpCache` hit
  // so transitioning from ANY TB (including non-pcrel `0x...FFE` straddle TBs)
  // into a PC-relative target TB preserves the exact virtual page base.
  ctx.Check(a.and_(asmjit::a64::x16, asmjit::a64::x0, ~kPageMask), "and pc_page_base");
  ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kPcPageBaseOffset)),
            "str pc_page_base");

  // JumpCache hit: optionally increment inline counter, restore the default
  // 512-byte stack frame for mega-TBs, and tail-jump directly.
  if (ctx.enable_inline_stats) {
    ctx.Check(a.ldr(asmjit::a64::x17, asmjit::a64::ptr(asmjit::a64::x19, kIndirectCacheHitsOffset)),
              "ldr indirect_cache_hits");
    ctx.Check(a.add(asmjit::a64::x17, asmjit::a64::x17, 1), "add indirect_cache_hits");
    ctx.Check(a.str(asmjit::a64::x17, asmjit::a64::ptr(asmjit::a64::x19, kIndirectCacheHitsOffset)),
              "str indirect_cache_hits");
  }
  if (ctx.UsesDynamicFrame()) {
    EmitRestoreDefaultSp(ctx);
  }
  ctx.Check(a.br(asmjit::a64::x28), "br jump_cache_tb");
}

void EmitHelperBlrAndTrapCheck(EmitCtx& ctx, uint64_t fn_addr) {
  ctx.needs_trap_exit = true;
  if (fn_addr == 0) {
    // Guard missing runtime hooks cleanly without jumping to address 0.
    ctx.Check(ctx.a.movz(asmjit::a64::w16, 1), "movz trap_pending");
    ctx.Check(ctx.a.strb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kTrapPendingOffset)),
              "strb trap_pending");
    ctx.Check(ctx.a.b(ctx.exit_trap_label), "b exit_trap");
    return;
  }

  // Flush retired instructions from all prior TBs in this slice into
  // `cpu->instret` using scratch registers `x16`/`x17` (preserving C-ABI args
  // `x0`..`x4`) so `csrr minstret`, `csrw minstret`, and `RaiseTrap` observe
  // bit-exact architectural `instret`.
  ctx.Check(
      ctx.a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kSliceStartBudgetOffset)),
      "ldr slice_start_budget");
  ctx.Check(ctx.a.sub(asmjit::a64::x16, asmjit::a64::x16, asmjit::a64::x20), "sub instret delta");
  ctx.Check(ctx.a.ldr(asmjit::a64::x17, asmjit::a64::ptr(asmjit::a64::x19, kInstretOffset)),
            "ldr instret");
  ctx.Check(ctx.a.add(asmjit::a64::x17, asmjit::a64::x17, asmjit::a64::x16), "add instret");
  ctx.Check(ctx.a.str(asmjit::a64::x17, asmjit::a64::ptr(asmjit::a64::x19, kInstretOffset)),
            "str instret");
  ctx.Check(ctx.a.str(asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::x19, kExecBudgetOffset)),
            "flush x20 before helper");
  ctx.Check(
      ctx.a.str(asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::x19, kSliceStartBudgetOffset)),
      "sync slice_start_budget before helper");

  EmitMovU64(ctx, asmjit::a64::x16, fn_addr);
  ctx.Check(ctx.a.blr(asmjit::a64::x16), "blr helper");

  // Re-anchor `slice_start_budget = x20` after reload so any helper that
  // zeroes `cpu->exec_budget` (`satp`/`mret`/`wfi`/`mie`) or writes `minstret`
  // is reflected cleanly without double-counting on trampoline exit.
  ctx.Check(ctx.a.ldr(asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::x19, kExecBudgetOffset)),
            "reload x20 after helper");
  ctx.Check(
      ctx.a.str(asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::x19, kSliceStartBudgetOffset)),
      "sync slice_start_budget after helper");

  // Exit immediately on any helper-raised trap BEFORE checking the non-trapping
  // `x21` TLB-bank invariant, since trapping paths leave JIT directly without
  // executing any further inline SoftTLB probes in this TB.
  ctx.Check(ctx.a.ldrb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kTrapPendingOffset)),
            "ldrb trap_pending");
  ctx.Check(ctx.a.cbnz(asmjit::a64::w16, ctx.exit_trap_label), "cbnz exit_trap");

#ifndef NDEBUG
  // Enforce the `x21` (`tlb_ptr`) reload contract in Debug builds: any
  // non-trapping helper that switches `cpu->tlb_ptr` (`HelperCsr`, `HelperMret`,
  // `HelperSret`) MUST set `cpu->exec_budget = 0` so the TB exits before any
  // subsequent SoftTLB probe runs. Skip when `cpu->tlb_ptr == nullptr` (unit
  // tests using the trampoline's dummy empty TLB fallback).
  const asmjit::Label tlb_ptr_ok = ctx.a.newLabel();
  ctx.Check(ctx.a.cmp(asmjit::a64::x20, 0), "cmp dbg tlb_ptr budget");
  ctx.Check(ctx.a.b_le(tlb_ptr_ok), "b.le dbg tlb_ptr ok");
  ctx.Check(ctx.a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kTlbPtrOffset)),
            "ldr dbg tlb_ptr");
  ctx.Check(ctx.a.cbz(asmjit::a64::x16, tlb_ptr_ok), "cbz dbg null tlb_ptr");
  ctx.Check(ctx.a.cmp(asmjit::a64::x16, asmjit::a64::x21), "cmp dbg tlb_ptr");
  ctx.Check(ctx.a.b_eq(tlb_ptr_ok), "b.eq dbg tlb_ptr ok");
  ctx.Check(ctx.a.brk(0x544CU), "brk dbg stale x21 tlb_ptr");
  ctx.Check(ctx.a.bind(tlb_ptr_ok), "bind dbg tlb_ptr ok");
#endif
}

SoftTlbFastRegs EmitSoftTlbFastPath(EmitCtx& ctx, const IrInst& inst, bool is_store,
                                    const asmjit::Label& slow_label) {
  static_assert((kInvalidTlbTag & 1ULL) != 0ULL,
                "Spilled SoftTLB fast path uses bit 0 to reject kInvalidTlbTag");

  asmjit::a64::Assembler& a = ctx.a;
  const bool is_cbo_zero = (inst.op == IrOp::CBO_ZERO);
  // A 64-byte-aligned `cbo.zero` block never crosses a 4 KiB page boundary, so
  // set `size = 1` to skip the unaligned cross-page check cleanly.
  const uint8_t size = is_cbo_zero ? 1U : MemWidthBytes(static_cast<MemWidth>(inst.subop));
  const TempLocation& src1_loc = ctx.regalloc.locations[inst.src1];
  const asmjit::a64::GpX vaddr_reg =
      src1_loc.is_spilled ? asmjit::a64::x28 : asmjit::a64::x(src1_loc.reg);

  if (src1_loc.is_spilled) {
    ctx.LoadSpill(asmjit::a64::x28, src1_loc.spill_offset);
  }

  // Stores redirect to slow path while an LR/SC reservation is active so
  // `HelperStoreSlow` checks physical overlap accurately.
  if (is_store) {
    ctx.Check(a.ldrb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kReservationValidOffset)),
              "ldrb reservation_valid");
    ctx.Check(a.cbnz(asmjit::a64::w16, slow_label), "cbnz reservation_valid");
  }

  // Reject cross-page unaligned accesses to the slow path.
  if (size > 1U) {
    ctx.Check(a.and_(asmjit::a64::x16, vaddr_reg, uint64_t{kPageMask}), "and page_offset");
    ctx.Check(a.cmp(asmjit::a64::x16, static_cast<uint64_t>(kPageSize - size)), "cmp cross_page");
    ctx.Check(a.b_hi(slow_label), "b.hi slow_path");
  }

  // Direct-mapped SoftTLB lookup via pinned `x21`:
  //   `entry = x21 + (((vaddr >> 12) & 1023) << 5)`.
  ctx.Check(a.ubfx(asmjit::a64::x17, vaddr_reg, kPageShift, 10), "ubfx tlb_idx");
  ctx.Check(a.add(asmjit::a64::x16, asmjit::a64::x21, asmjit::a64::x17, asmjit::arm::lsl(5)),
            "add tlb_slot");
  ctx.Check(a.ldr(asmjit::a64::x17,
                  asmjit::a64::ptr(asmjit::a64::x16, is_store ? kWriteTagOffset : kReadTagOffset)),
            "ldr tlb_tag");

  if (src1_loc.is_spilled) {
    // Preserve `vaddr_reg` (`x28`) across tag comparison so a spilled address
    // never pays a second stack reload:
    //   1. Reject `kInvalidTlbTag` via bit 0 (every valid tag has bits [11:0] == 0).
    //   2. Compare upper page bits `[63:12]` via `eor` + `tst #~0xFFF`.
    ctx.Check(a.tbnz(asmjit::a64::x17, 0, slow_label), "tbnz tlb_invalid");
    ctx.Check(a.eor(asmjit::a64::x17, asmjit::a64::x17, vaddr_reg), "eor tlb_tag");
    ctx.Check(a.tst(asmjit::a64::x17, ~uint64_t{kPageMask}), "tst tlb_page");
    ctx.Check(a.b_ne(slow_label), "b.ne tlb_miss");
  } else {
    ctx.Check(a.and_(asmjit::a64::x28, vaddr_reg, ~uint64_t{kPageMask}), "and page_vaddr");
    ctx.Check(a.cmp(asmjit::a64::x17, asmjit::a64::x28), "cmp tlb_tag");
    ctx.Check(a.b_ne(slow_label), "b.ne tlb_miss");
  }

  ctx.Check(a.ldr(asmjit::a64::x17, asmjit::a64::ptr(asmjit::a64::x16, kHostAddendOffset)),
            "ldr host_addend");

  // Optionally track inline SoftTLB hits when `--inline-stats` is enabled.
  if (ctx.enable_inline_stats) {
    ctx.Check(a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kTlbHitsOffset)),
              "ldr tlb_hits");
    ctx.Check(a.add(asmjit::a64::x16, asmjit::a64::x16, 1), "add tlb_hits");
    ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kTlbHitsOffset)),
              "str tlb_hits");
  }

  return SoftTlbFastRegs{vaddr_reg, asmjit::a64::x17};
}

void EmitOutOfLineStubs(EmitCtx& ctx) {
  asmjit::a64::Assembler& a = ctx.a;

  // 1. Out-of-line SoftTLB miss / cross-page slow-path stubs.
  const uint32_t save_base_off = ctx.regalloc.spill_bytes_needed;
  for (const MemSlowStub& stub : ctx.mem_slow_stubs) {
    ctx.Check(a.bind(stub.slow_label), "bind mem_slow");
    const IrInst& inst = stub.inst;
    const MemWidth width = static_cast<MemWidth>(inst.subop);
    const uint64_t packed_arg = PackMemArg(width, inst.insns_so_far);
    const uint64_t live_mask = (stub.inst_idx < ctx.regalloc.mem_slow_live_caller_masks.size())
                                   ? ctx.regalloc.mem_slow_live_caller_masks[stub.inst_idx]
                                   : 0ULL;

    // Save all live `caller_saved` registers (`x0..x15`) crossing this memory
    // instruction BEFORE setting up C-ABI arguments in `x0..x4`.
    EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/true);

    if (inst.op == IrOp::GUEST_LOAD) {
      // Skip zeroing unused C-ABI slots here because `x2..x4` are explicitly
      // populated immediately below (`packed_arg`, `guest_pc`, and `0`).
      const IrTemp args[1] = {inst.src1};
      EmitMoveArgsToCAbi(ctx, args, 1, /*zero_unused=*/false);
      EmitMovU64(ctx, asmjit::a64::x2, packed_arg);
      if (ctx.block.pcrel) {
        EmitLoadPcRelAddr(ctx, asmjit::a64::x3, asmjit::a64::x16, inst.guest_pc & kPageMask);
      } else {
        EmitMovU64(ctx, asmjit::a64::x3, inst.guest_pc);
      }
      ctx.Check(a.movz(asmjit::a64::x4, 0), "movz load_slow a3");
      EmitHelperBlrAndTrapCheck(ctx, reinterpret_cast<uint64_t>(ctx.helpers.load_slow));

      // If another live temp owns `x0` across this load, preserve `load_slow`'s
      // return value in scratch `x16` before restoring `x0`, then commit `dst`.
      if ((live_mask & 1ULL) != 0ULL) {
        ctx.Check(a.mov(asmjit::a64::x16, asmjit::a64::x0), "mov load_slow ret");
        EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/false);
        ctx.CommitDst(inst.dst, asmjit::a64::x16);
      } else {
        EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/false);
        ctx.CommitDst(inst.dst, asmjit::a64::x0);
      }
    } else if (inst.op == IrOp::CBO_ZERO) {
      // `HelperCboZero(cpu, a0=vaddr, a1=insns_so_far, a2=guest_pc, a3=0)`.
      const IrTemp args[1] = {inst.src1};
      EmitMoveArgsToCAbi(ctx, args, 1, /*zero_unused=*/false);
      EmitMovU64(ctx, asmjit::a64::x2, inst.insns_so_far);
      if (ctx.block.pcrel) {
        EmitLoadPcRelAddr(ctx, asmjit::a64::x3, asmjit::a64::x16, inst.guest_pc & kPageMask);
      } else {
        EmitMovU64(ctx, asmjit::a64::x3, inst.guest_pc);
      }
      ctx.Check(a.movz(asmjit::a64::x4, 0), "movz cbo_zero a3");
      EmitHelperBlrAndTrapCheck(ctx, reinterpret_cast<uint64_t>(ctx.helpers.cbo_zero));
      EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/false);
    } else {
      // Skip zeroing unused C-ABI slots here because `x3` (`packed_arg`) and
      // `x4` (`guest_pc`) are explicitly populated immediately below.
      const IrTemp args[2] = {inst.src1, inst.src2};
      EmitMoveArgsToCAbi(ctx, args, 2, /*zero_unused=*/false);
      EmitMovU64(ctx, asmjit::a64::x3, packed_arg);
      if (ctx.block.pcrel) {
        EmitLoadPcRelAddr(ctx, asmjit::a64::x4, asmjit::a64::x16, inst.guest_pc & kPageMask);
      } else {
        EmitMovU64(ctx, asmjit::a64::x4, inst.guest_pc);
      }
      EmitHelperBlrAndTrapCheck(ctx, reinterpret_cast<uint64_t>(ctx.helpers.store_slow));
      EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/false);
    }

    ctx.Check(a.b(stub.resume_label), "b mem_resume");
  }

  // 2. Unchained direct exit stubs (recording `exit_slot_addr` via PC-relative `adr`).
  for (uint8_t slot = 0; slot < 2; ++slot) {
    if (!ctx.direct_slot_used[slot]) {
      continue;
    }
    ctx.Check(a.bind(ctx.direct_stub_labels[slot]), "bind direct_stub");
    if (ctx.block.pcrel) {
      // Every patchable exit slot on a PC-relative TB is guaranteed same-page.
      EmitLoadPcRelAddr(ctx, asmjit::a64::x16, asmjit::a64::x17,
                        ctx.direct_exit_targets[slot] & kPageMask);
    } else {
      EmitMovU64(ctx, asmjit::a64::x16, ctx.direct_exit_targets[slot]);
    }
    ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kPcOffset)),
              "str direct pc");
    ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kNextPcOffset)),
              "str direct next_pc");
    ctx.Check(a.adr(asmjit::a64::x16, ctx.direct_patch_labels[slot]), "adr exit_slot");
    ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitSlotAddrOffset)),
              "str exit_slot");
    EmitMovU64(ctx, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::DIRECT_UNCHAINED));
    ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitReasonOffset)),
              "str direct exit_reason");
    ctx.Check(a.b(ctx.exit_epilogue_stub_label), "b exit_epilogue");
  }

  // 3. Budget-expired entry exit stub (re-enters dispatcher at `block.start_pc`).
  ctx.Check(a.bind(ctx.exit_budget_label), "bind exit_budget");
  if (ctx.block.pcrel) {
    EmitLoadPcRelAddr(ctx, asmjit::a64::x16, asmjit::a64::x17, ctx.block.start_pc & kPageMask);
  } else {
    EmitMovU64(ctx, asmjit::a64::x16, ctx.block.start_pc);
  }
  ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kPcOffset)),
            "str budget pc");
  ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kNextPcOffset)),
            "str budget next_pc");
  ctx.Check(a.str(asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x19, kExitSlotAddrOffset)),
            "str budget slot_addr");
  EmitMovU64(ctx, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
  ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitReasonOffset)),
            "str budget exit_reason");
  if (ctx.needs_indirect_exit || ctx.needs_trap_exit) {
    ctx.Check(a.b(ctx.exit_epilogue_stub_label), "b exit_epilogue");
  }

  // 4. Out-of-line indirect exit stubs (budget/serialization expiry vs JumpCache miss).
  if (ctx.needs_indirect_exit) {
    const asmjit::Label indirect_exit_common = a.newLabel();
    ctx.Check(a.bind(ctx.exit_indirect_budget_label), "bind exit_indirect_budget");
    EmitMovU64(ctx, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
    ctx.Check(a.b(indirect_exit_common), "b indirect_exit_common");

    ctx.Check(a.bind(ctx.exit_indirect_miss_label), "bind exit_indirect_miss");
    EmitMovU64(ctx, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::INDIRECT_MISS));

    ctx.Check(a.bind(indirect_exit_common), "bind indirect_exit_common");
    // Deferred stores: `x0` still holds the indirect branch target PC from
    // `IrOp::EXIT_INDIRECT`, avoiding two memory writes on `JumpCache` hits.
    ctx.Check(a.str(asmjit::a64::x0, asmjit::a64::ptr(asmjit::a64::x19, kPcOffset)),
              "str indirect pc");
    ctx.Check(a.str(asmjit::a64::x0, asmjit::a64::ptr(asmjit::a64::x19, kNextPcOffset)),
              "str indirect next_pc");
    ctx.Check(a.str(asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x19, kExitSlotAddrOffset)),
              "str indirect slot_addr");
    ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitReasonOffset)),
              "str indirect exit_reason");
    ctx.Check(a.b(ctx.exit_epilogue_stub_label), "b exit_epilogue");
  }

  // 5. Synchronous mid-TB trap exit stub (`RaiseTrap` already updated `pc` & `instret`).
  if (ctx.needs_trap_exit) {
    ctx.Check(a.bind(ctx.exit_trap_label), "bind exit_trap");
    ctx.Check(a.str(asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x19, kExitSlotAddrOffset)),
              "str trap slot_addr");
    ctx.Check(a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kPcOffset)),
              "ldr trap pc");
    ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kNextPcOffset)),
              "str trap next_pc");
    EmitMovU64(ctx, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::TRAP));
    ctx.Check(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitReasonOffset)),
              "str trap exit_reason");
  }

  // 6. Shared tail jump to `JitTrampoline::ExitEpilogueAddr()`.
  ctx.Check(a.bind(ctx.exit_epilogue_stub_label), "bind exit_epilogue_stub");
  EmitMovU64(ctx, asmjit::a64::x16, reinterpret_cast<uint64_t>(ctx.exit_epilogue_addr));
  ctx.Check(a.br(asmjit::a64::x16), "br exit_epilogue");
}

}  // namespace prism::arm64_detail
