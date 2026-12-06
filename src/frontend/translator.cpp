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

constexpr uint64_t kStraddlePageOffset = kPageSize - 2ULL;  // `0xFFE`

// Consumes a fetch trap recorded by `Mmu::fetch` so `translate_block` itself
// never leaves `cpu.trap_pending == true`, and either emits a fault-raising TB
// (when instruction #0 faulted) or ends the TB cleanly before the faulting PC.
void handle_fetch_failure(CpuState& cpu, IrBuilder& builder, TransContext& ctx, uint16_t insns) {
    const TrapCause fault = cpu.pending_trap;
    cpu.trap_pending = false;
    cpu.pending_trap = {};

    if (insns == 0U) {
        (void)emit_trap_exit(ctx, fault.code, fault.tval);
    } else {
        builder.emit_exit_direct(0, ctx.pc, insns);
    }
}

IrBlock finalize_block(IrBuilder& builder) {
    IrBlock block = builder.take_block();
#ifndef NDEBUG
    std::string pre_err;
    assert(verify_ir(block, &pre_err) && "IR verification failed before optimization");
#endif
    optimize_ir(block);
#ifndef NDEBUG
    std::string post_err;
    assert(verify_ir(block, &post_err) && "IR verification failed after optimization");
#endif
    return block;
}

}  // namespace

Translator::Translator(const IsaConfig& isa, const RuntimeHelperTable& helpers,
                       uint32_t max_tb_insns)
    : isa_(isa),
      helpers_(helpers),
      max_tb_insns_(std::clamp<uint32_t>(max_tb_insns, 1U, std::numeric_limits<uint16_t>::max())) {}

IrBlock Translator::translate_block(CpuState& cpu, const CsrBank& csrs, Mmu& mmu, Addr start_pc) {
    IrBuilder builder(start_pc);
    TransContext ctx{builder, helpers_, start_pc, 0};
    Addr pc = start_pc;
    uint16_t insns = 0;

    // Enforce architectural IALIGN (`2` bytes with `C`, `4` bytes without `C`)
    // before touching instruction memory.
    const uint64_t align_mask = isa_.has(IsaExt::C) ? 1ULL : 3ULL;
    if ((start_pc & align_mask) != 0ULL) {
        builder.set_current_guest_pc(start_pc, 0);
        (void)emit_trap_exit(
            ctx, static_cast<uint64_t>(ExceptionCode::InstructionAddressMisaligned), start_pc);
        return finalize_block(builder);
    }

    while (insns < max_tb_insns_) {
        ctx.pc = pc;
        ctx.insns_so_far = insns;
        builder.set_current_guest_pc(pc, insns);

        // Fetch the initial 16-bit parcel to distinguish 16-bit RVC vs 32-bit RV32.
        uint64_t lo_val = 0;
        if (!mmu.fetch(cpu, csrs, pc, 2, lo_val)) {
            handle_fetch_failure(cpu, builder, ctx, insns);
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
                    builder.emit_exit_direct(0, pc, insns);
                    break;
                }
                straddled_page = true;
            }

            uint64_t hi_val = 0;
            if (!mmu.fetch(cpu, csrs, pc + 2ULL, 2, hi_val)) {
                handle_fetch_failure(cpu, builder, ctx, insns);
                break;
            }

            raw_bytes |= (static_cast<uint32_t>(static_cast<uint16_t>(hi_val)) << 16);
        }

        const DecodedInst inst = decode_instruction(raw_bytes, isa_);
        if (translate_instruction(ctx, inst) == TransStatus::EndBlock) {
            break;
        }

        ++insns;
        pc += inst.len;

        if (insns >= max_tb_insns_ || straddled_page || (pc & kPageMask) == 0ULL) {
            builder.emit_exit_direct(0, pc, insns);
            break;
        }
    }

    return finalize_block(builder);
}

}  // namespace prism
