// =============================================================================
// jit/x86_64/x86_64_stubs.cpp — x86_64 C-ABI Calls, SoftTLB Fast Path, & Stubs
// =============================================================================
//
// Emits all runtime-boundary code sequences shared across lowered TB bodies:
//   - Immediate materialization (`EmitMovU64`, `EmitLoadPcRelAddr`).
//   - Parallel-move-safe SysV AMD64 C-ABI argument setup (`EmitMoveArgsToCAbi`).
//   - Lazy `exec_budget` / `instret` accounting, `call r10` helper dispatch,
//     precise trap checks, and `#ifndef NDEBUG` `r14` (`tlb_ptr`) verification.
//   - Inline SoftTLB fast path (`EmitSoftTlbFastPath`) and deferred cold
//     `MemSlowStub` handlers preserving live `caller_saved` (`RAX..R9`) regs.
//   - Inline 2048-entry `JumpCache` tail-jump probe (`EmitIndirectJumpCacheProbe`)
//     and unchained direct (RIP-relative `lea`), budget, indirect, & trap stubs.
// =============================================================================

#include "jit/x86_64/x86_64_emitter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>

namespace prism::x86_64_detail {
namespace {

using namespace asmjit;

// SysV AMD64 integer argument registers for helper args `a0..a3`
// (`rdi` is reserved for arg 0 = `CpuState*` copied from `r12` last).
inline constexpr std::array<PhysReg, 4> kCAbiArgRegs = {
    6U,  // RSI (a0)
    2U,  // RDX (a1)
    1U,  // RCX (a2)
    8U,  // R8  (a3)
};

// Saves or restores every `caller_saved` register whose bit is set in
// `live_mask` at `[rsp + base_off + k * 8]`.
void EmitCallerRegSaveRestore(EmitCtx& ctx, uint64_t live_mask, uint32_t base_off, bool is_save) {
  if (live_mask == 0ULL) {
    return;
  }

  x86::Assembler& a = ctx.a;
  uint32_t off = base_off;
  uint64_t remaining = live_mask;
  while (remaining != 0ULL) {
    const uint8_t reg = static_cast<uint8_t>(std::countr_zero(remaining));
    const x86::Mem mem = x86::qword_ptr(x86::rsp, static_cast<int32_t>(off));
    if (is_save) {
      ctx.Check(a.mov(mem, x86::gpq(reg)), "mov mem_slow save");
    } else {
      ctx.Check(a.mov(x86::gpq(reg), mem), "mov mem_slow restore");
    }
    off += 8U;
    remaining &= (remaining - 1ULL);
  }
}

}  // namespace

void EmitMovU64(EmitCtx& ctx, const x86::Gpq& rd, uint64_t val) {
  if (val == 0ULL) {
    // 2-byte `xor r32, r32` breaks false dependencies and zero-extends to 64 bits.
    ctx.Check(ctx.a.xor_(rd.r32(), rd.r32()), "xor zero");
  } else if (val <= std::numeric_limits<uint32_t>::max()) {
    // 5-6 byte `mov r32, imm32` zero-extends into the upper 32 bits of `rd`.
    ctx.Check(ctx.a.mov(rd.r32(), static_cast<uint32_t>(val)), "mov u32");
  } else {
    ctx.Check(ctx.a.mov(rd, val), "mov u64");
  }
}

void EmitLoadPcRelAddr(EmitCtx& ctx, const x86::Gpq& rd, uint64_t delta) {
  ctx.Check(ctx.a.mov(rd, x86::qword_ptr(x86::r12, kPcPageBaseOffset)), "mov pc_page_base");
  if (delta == 0ULL) {
    return;
  }

  if (IsX86_64Imm32(delta)) {
    ctx.Check(ctx.a.add(rd, static_cast<int32_t>(delta)), "add pc_page_base imm32");
    return;
  }

  // `rd` may be any allocatable GPR or scratch `r10`; use `r11` as scratch for
  // full 64-bit deltas (never collides with `rax`, `rcx`, `r8`, or `r10`).
  EmitMovU64(ctx, x86::r11, delta);
  ctx.Check(ctx.a.add(rd, x86::r11), "add pc_page_base u64");
}

void EmitMoveArgsToCAbi(EmitCtx& ctx, const IrTemp* args, uint8_t argc, bool zero_unused) {
  const uint8_t count = std::min<uint8_t>(argc, 4U);
  std::array<PhysReg, 4> cur_reg{};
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

  // Phase 1: Resolve all register-to-register moves (`cur_reg[i]` -> `rsi/rdx/rcx/r8`).
  while (true) {
    bool any_pending = false;
    bool progressed = false;

    for (uint8_t i = 0; i < count; ++i) {
      if (!is_reg[i] || done[i]) {
        continue;
      }
      any_pending = true;
      const PhysReg target = kCAbiArgRegs[i];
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
        ctx.Check(ctx.a.mov(x86::gpq(target), x86::gpq(cur_reg[i])), "mov c_arg");
        done[i] = true;
        progressed = true;
      }
    }

    if (!any_pending) {
      break;
    }
    if (!progressed) {
      // Break a permutation cycle in `rsi`/`rdx`/`rcx`/`r8` via scratch `r10`.
      for (uint8_t i = 0; i < count; ++i) {
        if (is_reg[i] && !done[i]) {
          const PhysReg broken_reg = cur_reg[i];
          ctx.Check(ctx.a.mov(x86::r10, x86::gpq(broken_reg)), "mov cycle break");
          for (uint8_t j = 0; j < count; ++j) {
            if (is_reg[j] && !done[j] && cur_reg[j] == broken_reg) {
              cur_reg[j] = 10U;  // `r10`
            }
          }
          break;
        }
      }
    }
  }

  // Phase 2: Load spilled arguments directly into `rsi`/`rdx`/`rcx`/`r8`.
  for (uint8_t i = 0; i < count; ++i) {
    if (!is_reg[i]) {
      ctx.LoadSpill(x86::gpq(kCAbiArgRegs[i]), ctx.regalloc.locations[args[i]].spill_offset);
    }
  }

  // Phase 3: Optionally zero unused argument slots and populate `rdi = CpuState*`
  // (`r12`) LAST so any argument previously residing in `rdi` was already moved.
  if (zero_unused) {
    for (uint8_t i = count; i < 4U; ++i) {
      const x86::Gpd reg32 = x86::gpd(kCAbiArgRegs[i]);
      ctx.Check(ctx.a.xor_(reg32, reg32), "zero unused c_arg");
    }
  }
  ctx.Check(ctx.a.mov(x86::rdi, x86::r12), "mov rdi, r12");
}

void EmitConsumeBudget(EmitCtx& ctx, uint16_t retired) {
  if (retired == 0U) {
    return;
  }
  ctx.Check(ctx.a.sub(x86::r13, static_cast<int32_t>(retired)), "sub r13 budget");
}

void EmitAllocateDynamicSp(EmitCtx& ctx, uint32_t total_frame_bytes) {
  // Re-anchor `rsp` directly off `rbp` (`rbp - (48 + total_frame_bytes)`),
  // preserving `rsp % 16 == 0` in one instruction without touching any GPR or flags.
  const int32_t disp =
      -static_cast<int32_t>(X86_64Trampoline::kSavedRegsFrameBytes + total_frame_bytes);
  ctx.Check(ctx.a.lea(x86::rsp, x86::ptr(x86::rbp, disp)), "lea rsp dynamic_frame");
}

void EmitRestoreDefaultSp(EmitCtx& ctx) {
  // Restore the trampoline's default 512-byte spill frame (`rsp = rbp - 560`)
  // without clobbering any GPR or EFLAGS (`r11` remains live before `jmp r11`).
  const int32_t disp = -static_cast<int32_t>(X86_64Trampoline::kDefaultRspFromRbp);
  ctx.Check(ctx.a.lea(x86::rsp, x86::ptr(x86::rbp, disp)), "lea rsp default_frame");
}

void EmitIndirectJumpCacheProbe(EmitCtx& ctx, uint16_t insns_so_far) {
  x86::Assembler& a = ctx.a;
  ctx.needs_indirect_exit = true;

  // Decrement signed `exec_budget` (`r13`) and check `r13 <= 0` BEFORE probing
  // `JumpCache` so budget exhaustion and serializing helpers (`mret`/`sret`/
  // `sfence.vma`/`fence.i`/`wfi`/CSR write setting `exec_budget = 0`) always
  // return directly to the C++ dispatcher. `pc`/`next_pc` stores are deferred
  // into `indirect_exit_common` so `JumpCache` hits avoid those two writes.
  if (insns_so_far > 0U) {
    EmitConsumeBudget(ctx, insns_so_far);
    ctx.Check(a.jle(ctx.exit_indirect_budget_label), "jle indirect budget");
  } else {
    ctx.Check(a.test(x86::r13, x86::r13), "test indirect budget");
    ctx.Check(a.jle(ctx.exit_indirect_budget_label), "jle indirect budget");
  }

  // Inline 2048-entry direct-mapped `JumpCache` probe (`rax` holds `next_pc`):
  //   slot = jump_cache_ptr + (((next_pc >> 1) & 0x7FF) << 4)
  ctx.Check(a.mov(x86::r10, x86::qword_ptr(x86::r12, kJumpCachePtrOffset)), "mov jump_cache_ptr");
  ctx.Check(a.test(x86::r10, x86::r10), "test jump_cache_ptr");
  ctx.Check(a.jz(ctx.exit_indirect_miss_label), "jz jump_cache_ptr");

  ctx.Check(a.mov(x86::r11, x86::rax), "mov jump_cache idx");
  ctx.Check(a.shr(x86::r11, 1), "shr jump_cache idx");
  ctx.Check(a.and_(x86::r11d, static_cast<uint32_t>(kJumpCacheSize - 1U)), "and jump_cache idx");
  ctx.Check(a.shl(x86::r11d, 4), "shl jump_cache off");
  ctx.Check(a.add(x86::r10, x86::r11), "add jump_cache slot");

  ctx.Check(a.cmp(x86::qword_ptr(x86::r10, 0), x86::rax), "cmp jump_cache vaddr");
  ctx.Check(a.jne(ctx.exit_indirect_miss_label), "jne jump_cache miss");

  ctx.Check(a.mov(x86::r11, x86::qword_ptr(x86::r10, 8)), "mov jump_cache tb_entry");
  ctx.Check(a.test(x86::r11, x86::r11), "test jump_cache tb_entry");
  ctx.Check(a.jz(ctx.exit_indirect_miss_label), "jz jump_cache tb_entry");

  // Refresh `cpu.pc_page_base = next_pc & ~0xFFF` on every `JumpCache` hit so
  // transitioning from ANY TB (including non-pcrel `0x...FFE` straddle TBs)
  // into a PC-relative target TB preserves the exact virtual page base.
  ctx.Check(a.mov(x86::r10, x86::rax), "mov pc_page_base tmp");
  ctx.Check(a.and_(x86::r10, ~static_cast<int32_t>(kPageMask)), "and pc_page_base");
  ctx.Check(a.mov(x86::qword_ptr(x86::r12, kPcPageBaseOffset), x86::r10), "mov pc_page_base");

  // JumpCache hit: optionally increment inline counter, restore the default
  // 512-byte stack frame for mega-TBs, and tail-jump directly.
  if (ctx.enable_inline_stats) {
    ctx.Check(a.inc(x86::qword_ptr(x86::r12, kIndirectCacheHitsOffset)), "inc indirect_cache_hits");
  }
  if (ctx.UsesDynamicFrame()) {
    EmitRestoreDefaultSp(ctx);
  }
  ctx.Check(a.jmp(x86::r11), "jmp jump_cache_tb");
}

void EmitHelperCallAndTrapCheck(EmitCtx& ctx, uint64_t fn_addr) {
  x86::Assembler& a = ctx.a;
  ctx.needs_trap_exit = true;

  if (fn_addr == 0ULL) {
    // Guard missing runtime hooks cleanly without jumping to address 0.
    ctx.Check(a.mov(x86::byte_ptr(x86::r12, kTrapPendingOffset), 1), "mov trap_pending 1");
    ctx.Check(a.jmp(ctx.exit_trap_label), "jmp exit_trap");
    return;
  }

  // Flush retired instructions from all prior TBs in this slice into
  // `cpu->instret` using scratch `r10` (preserving C-ABI args `rdi`/`rsi`/
  // `rdx`/`rcx`/`r8`/`r9`) so `csrr minstret`, `csrw minstret`, and `RaiseTrap`
  // observe bit-exact architectural `instret`.
  ctx.Check(a.mov(x86::r10, x86::qword_ptr(x86::r12, kSliceStartBudgetOffset)),
            "mov slice_start_budget");
  ctx.Check(a.sub(x86::r10, x86::r13), "sub instret delta");
  ctx.Check(a.add(x86::qword_ptr(x86::r12, kInstretOffset), x86::r10), "add instret");
  ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExecBudgetOffset), x86::r13),
            "flush r13 before helper");
  ctx.Check(a.mov(x86::qword_ptr(x86::r12, kSliceStartBudgetOffset), x86::r13),
            "sync slice_start_budget before helper");

  // `rsp % 16 == 0` at every TB call site, so `call r10` pushes the 8-byte
  // return address and enters the SysV AMD64 callee with `rsp % 16 == 8`.
  EmitMovU64(ctx, x86::r10, fn_addr);
  ctx.Check(a.call(x86::r10), "call helper");

  // Re-anchor `slice_start_budget = r13` after reload so any helper that
  // zeroes `cpu->exec_budget` (`satp`/`mret`/`wfi`/`mie`) or writes `minstret`
  // is reflected cleanly without double-counting on trampoline exit.
  ctx.Check(a.mov(x86::r13, x86::qword_ptr(x86::r12, kExecBudgetOffset)),
            "reload r13 after helper");
  ctx.Check(a.mov(x86::qword_ptr(x86::r12, kSliceStartBudgetOffset), x86::r13),
            "sync slice_start_budget after helper");

  // Exit immediately on any helper-raised trap BEFORE checking the non-trapping
  // `r14` TLB-bank invariant (preserving `rax` helper return value intact).
  ctx.Check(a.cmp(x86::byte_ptr(x86::r12, kTrapPendingOffset), 0), "cmp trap_pending");
  ctx.Check(a.jne(ctx.exit_trap_label), "jne exit_trap");

#ifndef NDEBUG
  // Enforce the `r14` (`tlb_ptr`) reload contract in Debug builds: any
  // non-trapping helper that switches `cpu->tlb_ptr` (`HelperCsr`, `HelperMret`,
  // `HelperSret`) MUST set `cpu->exec_budget = 0` so the TB exits before any
  // subsequent SoftTLB probe runs. Skip when `cpu->tlb_ptr == nullptr` (unit
  // tests using the trampoline's dummy empty TLB fallback).
  const Label tlb_ptr_ok = a.newLabel();
  ctx.Check(a.test(x86::r13, x86::r13), "test dbg tlb_ptr budget");
  ctx.Check(a.jle(tlb_ptr_ok), "jle dbg tlb_ptr ok");
  ctx.Check(a.mov(x86::r10, x86::qword_ptr(x86::r12, kTlbPtrOffset)), "mov dbg tlb_ptr");
  ctx.Check(a.test(x86::r10, x86::r10), "test dbg null tlb_ptr");
  ctx.Check(a.jz(tlb_ptr_ok), "jz dbg null tlb_ptr");
  ctx.Check(a.cmp(x86::r10, x86::r14), "cmp dbg tlb_ptr");
  ctx.Check(a.je(tlb_ptr_ok), "je dbg tlb_ptr ok");
  ctx.Check(a.int3(), "int3 dbg stale r14 tlb_ptr");
  ctx.Check(a.bind(tlb_ptr_ok), "bind dbg tlb_ptr ok");
#endif
}

x86::Gpq EmitSoftTlbFastPath(EmitCtx& ctx, const IrInst& inst, bool is_store,
                             const Label& slow_label) {
  static_assert((kInvalidTlbTag & 1ULL) != 0ULL,
                "SoftTLB fast path relies on valid tags having bits [11:0] == 0");

  x86::Assembler& a = ctx.a;
  const bool is_cbo_zero = (inst.op == IrOp::CBO_ZERO);
  // A 64-byte-aligned `cbo.zero` block never crosses a 4 KiB page boundary.
  const uint8_t size = is_cbo_zero ? 1U : MemWidthBytes(static_cast<MemWidth>(inst.subop));
  const TempLocation& src1_loc = ctx.regalloc.locations[inst.src1];
  const x86::Gpq vaddr_reg = src1_loc.is_spilled ? x86::r11 : x86::gpq(src1_loc.reg);

  if (src1_loc.is_spilled) {
    ctx.LoadSpill(x86::r11, src1_loc.spill_offset);
  }

  // Stores redirect to slow path while an LR/SC reservation is active so
  // `HelperStoreSlow` checks physical overlap accurately.
  if (is_store) {
    ctx.Check(a.cmp(x86::byte_ptr(x86::r12, kReservationValidOffset), 0), "cmp reservation_valid");
    ctx.Check(a.jne(slow_label), "jne reservation_valid");
  }

  // Reject cross-page unaligned accesses to the slow path.
  if (size > 1U) {
    ctx.Check(a.mov(x86::r10d, vaddr_reg.r32()), "mov page_offset");
    ctx.Check(a.and_(x86::r10d, static_cast<uint32_t>(kPageMask)), "and page_offset");
    ctx.Check(a.cmp(x86::r10d, static_cast<uint32_t>(kPageSize - size)), "cmp cross_page");
    ctx.Check(a.ja(slow_label), "ja cross_page");
  }

  // Direct-mapped SoftTLB lookup via pinned `r14`:
  //   `entry_off = ((vaddr >> 12) & 1023) << 5` (32-byte `SoftTlbEntry`).
  ctx.Check(a.mov(x86::r10, vaddr_reg), "mov tlb_idx");
  ctx.Check(a.shr(x86::r10, kPageShift), "shr tlb_idx");
  ctx.Check(a.and_(x86::r10d, static_cast<uint32_t>(SoftTlb::kSize - 1U)), "and tlb_idx");
  ctx.Check(a.shl(x86::r10d, 5), "shl tlb_off");

  // Compute `vaddr & ~0xFFF` in `r11` (note: every valid tag has bits [11:0] == 0,
  // whereas `kInvalidTlbTag` has bit 0 set, so `cmp` automatically rejects invalid
  // entries in a single comparison).
  if (!src1_loc.is_spilled) {
    ctx.Check(a.mov(x86::r11, vaddr_reg), "mov page_vaddr");
  }
  ctx.Check(a.and_(x86::r11, ~static_cast<int32_t>(kPageMask)), "and page_vaddr");

  const int32_t tag_off = is_store ? kWriteTagOffset : kReadTagOffset;
  ctx.Check(a.cmp(x86::qword_ptr(x86::r14, x86::r10, 0, tag_off), x86::r11), "cmp tlb_tag");
  ctx.Check(a.jne(slow_label), "jne tlb_miss");

  // Collapse `host_ptr = host_addend + vaddr` (or `host_addend + (vaddr & ~63)`
  // for `CBO_ZERO`) directly into `r11`, leaving `r10` free for spilled values.
  ctx.Check(a.mov(x86::r11, x86::qword_ptr(x86::r14, x86::r10, 0, kHostAddendOffset)),
            "mov host_addend");
  if (is_cbo_zero) {
    if (src1_loc.is_spilled) {
      ctx.Check(a.mov(x86::r10, x86::qword_ptr(x86::rsp, src1_loc.spill_offset)),
                "mov spilled cbo_zero vaddr");
    } else {
      ctx.Check(a.mov(x86::r10, vaddr_reg), "mov cbo_zero vaddr");
    }
    ctx.Check(a.and_(x86::r10, ~static_cast<int32_t>(63)), "and cbo_zero align");
    ctx.Check(a.add(x86::r11, x86::r10), "add cbo_zero host_ptr");
  } else if (src1_loc.is_spilled) {
    ctx.Check(a.add(x86::r11, x86::qword_ptr(x86::rsp, src1_loc.spill_offset)),
              "add spilled vaddr");
  } else {
    ctx.Check(a.add(x86::r11, vaddr_reg), "add host_ptr");
  }

  // Optionally track inline SoftTLB hits when `--inline-stats` is enabled.
  if (ctx.enable_inline_stats) {
    ctx.Check(a.inc(x86::qword_ptr(x86::r12, kTlbHitsOffset)), "inc tlb_hits");
  }

  return x86::r11;
}

void EmitOutOfLineStubs(EmitCtx& ctx) {
  x86::Assembler& a = ctx.a;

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

    // Save all live `caller_saved` registers (`RAX..R9`) crossing this memory
    // instruction BEFORE setting up SysV C-ABI arguments in `rdi`/`rsi`/`rdx`/`rcx`/`r8`.
    EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/true);

    if (inst.op == IrOp::GUEST_LOAD) {
      // Skip zeroing unused C-ABI slots because `rdx`/`rcx`/`r8` are explicitly
      // populated immediately below (`packed_arg`, `guest_pc`, and `0`).
      const IrTemp args[1] = {inst.src1};
      EmitMoveArgsToCAbi(ctx, args, 1U, /*zero_unused=*/false);
      EmitMovU64(ctx, x86::rdx, packed_arg);
      if (ctx.block.pcrel) {
        EmitLoadPcRelAddr(ctx, x86::rcx, inst.guest_pc & kPageMask);
      } else {
        EmitMovU64(ctx, x86::rcx, inst.guest_pc);
      }
      ctx.Check(a.xor_(x86::r8d, x86::r8d), "xor load_slow a3");
      EmitHelperCallAndTrapCheck(ctx, reinterpret_cast<uint64_t>(ctx.helpers.load_slow));

      // If another live temp owns `RAX` across this load, preserve `load_slow`'s
      // return value in scratch `r10` BEFORE restoring `RAX`, then commit `dst`.
      if ((live_mask & (1ULL << kRaxId)) != 0ULL) {
        ctx.Check(a.mov(x86::r10, x86::rax), "mov load_slow ret");
        EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/false);
        ctx.CommitDst(inst.dst, x86::r10);
      } else {
        EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/false);
        ctx.CommitDst(inst.dst, x86::rax);
      }
    } else if (inst.op == IrOp::CBO_ZERO) {
      // `HelperCboZero(cpu, a0=vaddr, a1=insns_so_far, a2=guest_pc, a3=0)`.
      const IrTemp args[1] = {inst.src1};
      EmitMoveArgsToCAbi(ctx, args, 1U, /*zero_unused=*/false);
      EmitMovU64(ctx, x86::rdx, inst.insns_so_far);
      if (ctx.block.pcrel) {
        EmitLoadPcRelAddr(ctx, x86::rcx, inst.guest_pc & kPageMask);
      } else {
        EmitMovU64(ctx, x86::rcx, inst.guest_pc);
      }
      ctx.Check(a.xor_(x86::r8d, x86::r8d), "xor cbo_zero a3");
      EmitHelperCallAndTrapCheck(ctx, reinterpret_cast<uint64_t>(ctx.helpers.cbo_zero));
      EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/false);
    } else {
      // Skip zeroing unused C-ABI slots because `rcx` (`packed_arg`) and `r8`
      // (`guest_pc`) are explicitly populated immediately below.
      const IrTemp args[2] = {inst.src1, inst.src2};
      EmitMoveArgsToCAbi(ctx, args, 2U, /*zero_unused=*/false);
      EmitMovU64(ctx, x86::rcx, packed_arg);
      if (ctx.block.pcrel) {
        EmitLoadPcRelAddr(ctx, x86::r8, inst.guest_pc & kPageMask);
      } else {
        EmitMovU64(ctx, x86::r8, inst.guest_pc);
      }
      EmitHelperCallAndTrapCheck(ctx, reinterpret_cast<uint64_t>(ctx.helpers.store_slow));
      EmitCallerRegSaveRestore(ctx, live_mask, save_base_off, /*is_save=*/false);
    }

    ctx.Check(a.jmp(stub.resume_label), "jmp mem_resume");
  }

  // 2. Unchained direct exit stubs (recording `exit_slot_addr` via RIP-relative `lea`).
  for (uint8_t slot = 0; slot < 2U; ++slot) {
    if (!ctx.direct_slot_used[slot]) {
      continue;
    }

    ctx.Check(a.bind(ctx.direct_stub_labels[slot]), "bind direct_stub");
    if (ctx.block.pcrel) {
      // Every patchable exit slot on a PC-relative TB is guaranteed same-page.
      EmitLoadPcRelAddr(ctx, x86::r10, ctx.direct_exit_targets[slot] & kPageMask);
    } else {
      EmitMovU64(ctx, x86::r10, ctx.direct_exit_targets[slot]);
    }
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kPcOffset), x86::r10), "mov direct pc");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kNextPcOffset), x86::r10), "mov direct next_pc");
    ctx.Check(a.lea(x86::r10, x86::ptr(ctx.direct_patch_labels[slot])), "lea exit_slot");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExitSlotAddrOffset), x86::r10), "mov exit_slot");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExitReasonOffset),
                    static_cast<int32_t>(JitExitReason::DIRECT_UNCHAINED)),
              "mov direct exit_reason");
    ctx.Check(a.jmp(ctx.exit_epilogue_stub_label), "jmp exit_epilogue");
  }

  // 3. Budget-expired entry exit stub (re-enters dispatcher at `block.start_pc`).
  ctx.Check(a.bind(ctx.exit_budget_label), "bind exit_budget");
  if (ctx.block.pcrel) {
    EmitLoadPcRelAddr(ctx, x86::r10, ctx.block.start_pc & kPageMask);
  } else {
    EmitMovU64(ctx, x86::r10, ctx.block.start_pc);
  }
  ctx.Check(a.mov(x86::qword_ptr(x86::r12, kPcOffset), x86::r10), "mov budget pc");
  ctx.Check(a.mov(x86::qword_ptr(x86::r12, kNextPcOffset), x86::r10), "mov budget next_pc");
  ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExitSlotAddrOffset), 0), "mov budget slot_addr");
  ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExitReasonOffset),
                  static_cast<int32_t>(JitExitReason::BUDGET_EXPIRED)),
            "mov budget exit_reason");
  if (ctx.needs_indirect_exit || ctx.needs_trap_exit) {
    ctx.Check(a.jmp(ctx.exit_epilogue_stub_label), "jmp exit_epilogue");
  }

  // 4. Out-of-line indirect exit stubs (budget/serialization expiry vs JumpCache miss).
  if (ctx.needs_indirect_exit) {
    const Label indirect_exit_common = a.newLabel();
    ctx.Check(a.bind(ctx.exit_indirect_budget_label), "bind exit_indirect_budget");
    EmitMovU64(ctx, x86::r10, static_cast<uint64_t>(JitExitReason::BUDGET_EXPIRED));
    ctx.Check(a.jmp(indirect_exit_common), "jmp indirect_exit_common");

    ctx.Check(a.bind(ctx.exit_indirect_miss_label), "bind exit_indirect_miss");
    EmitMovU64(ctx, x86::r10, static_cast<uint64_t>(JitExitReason::INDIRECT_MISS));

    ctx.Check(a.bind(indirect_exit_common), "bind indirect_exit_common");
    // Deferred stores: `rax` still holds the indirect branch target PC from
    // `IrOp::EXIT_INDIRECT`, avoiding two memory writes on `JumpCache` hits.
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kPcOffset), x86::rax), "mov indirect pc");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kNextPcOffset), x86::rax), "mov indirect next_pc");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExitSlotAddrOffset), 0), "mov indirect slot_addr");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExitReasonOffset), x86::r10),
              "mov indirect exit_reason");
    ctx.Check(a.jmp(ctx.exit_epilogue_stub_label), "jmp exit_epilogue");
  }

  // 5. Synchronous mid-TB trap exit stub (`RaiseTrap` already updated `pc` & `instret`).
  if (ctx.needs_trap_exit) {
    ctx.Check(a.bind(ctx.exit_trap_label), "bind exit_trap");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExitSlotAddrOffset), 0), "mov trap slot_addr");
    ctx.Check(a.mov(x86::r10, x86::qword_ptr(x86::r12, kPcOffset)), "mov trap pc");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kNextPcOffset), x86::r10), "mov trap next_pc");
    ctx.Check(a.mov(x86::qword_ptr(x86::r12, kExitReasonOffset),
                    static_cast<int32_t>(JitExitReason::TRAP)),
              "mov trap exit_reason");
  }

  // 6. Shared tail jump to `JitTrampoline::ExitEpilogueAddr()`.
  ctx.Check(a.bind(ctx.exit_epilogue_stub_label), "bind exit_epilogue_stub");
  EmitMovU64(ctx, x86::r10, reinterpret_cast<uint64_t>(ctx.exit_epilogue_addr));
  ctx.Check(a.jmp(x86::r10), "jmp exit_epilogue");
}

}  // namespace prism::x86_64_detail
