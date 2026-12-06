// =============================================================================
// jit/arm64/arm64_backend.cpp — ARM64 JIT Compilation Backend Implementation
// =============================================================================
//
// Translates flat `IrBlock` instances into native Apple Silicon ARM64 machine
// code using `asmjit::a64::Assembler` + `asmjit::CodeHolder` (never `Compiler`):
//
// Register & Stack Convention (coordinated with `Arm64Trampoline`):
//   x0  – x15  : Caller-saved allocatable pool (`TargetRegInfo::caller_saved`)
//   x16 – x17  : Backend intra-instruction scratch registers (IP0/IP1)
//   x18        : Apple Darwin platform-reserved register (NEVER touched)
//   x19        : Fixed `CpuState*` base pointer (`gpr[32]` sits at `[x19, #0]`)
//   x20        : Fixed remaining `exec_budget` counter (`uint64_t >= 0`)
//   x21 – x27  : Callee-saved allocatable pool (`TargetRegInfo::callee_saved`)
//   x28        : Third backend scratch register (saved/restored by trampoline)
//   x29 / x30  : AAPCS64 frame/link pointers (`blr` clobbers `x30` inside TB,
//                restored cleanly by `exit_jit` via `[x29, #8]`)
//   [sp, #0..#504] : 512-byte 16-byte-aligned spill slot frame
//
// Execution & Chaining Invariants:
//   1. TB Entry Budget Gate: Every `tb.entry` starts with `cbz x20, exit_budget`
//      so chained TBs immediately return to the C++ dispatcher when budget
//      reaches 0 without retiring an extra TB or miscounting `instret`.
//   2. TB Exit Budget & Instret Accounting: Both `ExitDirect` (before the
//      patchable `B` slot!) and `ExitIndirect` increment `cpu->instret` by
//      `insns_so_far` and decrement `x20` (`subs` + clamp to 0 on borrow), so
//      chained direct transitions continue tracking budget and `instret`.
//   3. C-ABI Helper Budget Sync: Before any `blr` (`CallHelper` or slow path),
//      `x20` is flushed to `cpu->exec_budget` and reloaded afterwards so helpers
//      that request slice termination (`satp`/`mret`/`wfi`/`mie`) take effect.
//   4. Inline SoftTLB Fast Path: `GuestLoad` / `GuestStore` verify single-page
//      bounds (`(vaddr & 0xFFF) + size <= 0x1000`), check `reservation_valid`
//      on stores, probe `tlb_ptr[((vaddr >> 12) & 0x3FF) << 5]` against
//      `vaddr & ~0xFFF`, and index `[vaddr, host_addend]` directly.
// =============================================================================

#include "jit/arm64/arm64_backend.hpp"

#include <asmjit/a64.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/types.hpp"
#include "ir/ir_op.hpp"
#include "ir/ir_verifier.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/target_reg_info.hpp"
#include "jit/tb_cache.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism {
namespace {

// Verified byte offsets into `CpuState` for single-instruction `[x19, #off]` access.
constexpr int32_t kPcOffset = static_cast<int32_t>(offsetof(CpuState, pc));
constexpr int32_t kExecBudgetOffset = static_cast<int32_t>(offsetof(CpuState, exec_budget));
constexpr int32_t kInstretOffset = static_cast<int32_t>(offsetof(CpuState, instret));
constexpr int32_t kReservationValidOffset =
    static_cast<int32_t>(offsetof(CpuState, reservation_valid));
constexpr int32_t kTrapPendingOffset = static_cast<int32_t>(offsetof(CpuState, trap_pending));
constexpr int32_t kTlbPtrOffset = static_cast<int32_t>(offsetof(CpuState, tlb_ptr));
constexpr int32_t kJumpCachePtrOffset = static_cast<int32_t>(offsetof(CpuState, jump_cache_ptr));
constexpr int32_t kExitReasonOffset = static_cast<int32_t>(offsetof(CpuState, exit_reason));
constexpr int32_t kExitSlotAddrOffset = static_cast<int32_t>(offsetof(CpuState, exit_slot_addr));
constexpr int32_t kNextPcOffset = static_cast<int32_t>(offsetof(CpuState, next_pc));
constexpr int32_t kTlbHitsOffset = static_cast<int32_t>(offsetof(CpuState, tlb_hits));
constexpr int32_t kIndirectCacheHitsOffset =
    static_cast<int32_t>(offsetof(CpuState, indirect_cache_hits));

// Verified byte offsets into 32-byte `SoftTlbEntry`.
constexpr int32_t kReadTagOffset = static_cast<int32_t>(offsetof(SoftTlbEntry, read_tag));
constexpr int32_t kWriteTagOffset = static_cast<int32_t>(offsetof(SoftTlbEntry, write_tag));
constexpr int32_t kHostAddendOffset = static_cast<int32_t>(offsetof(SoftTlbEntry, host_addend));

static_assert(sizeof(SoftTlbEntry) == 32 && SoftTlb::kSize == 1024,
              "SoftTLB fast path assumes 1024 entries of 32 bytes each (ubfx #12, #10 + lsl #5)");
static_assert(sizeof(JumpCacheEntry) == 16 && kJumpCacheSize == 2048,
              "JumpCache fast path assumes 2048 entries of 16 bytes each (ubfx #1, #11 + lsl #4)");
static_assert(offsetof(JumpCacheEntry, vaddr) == 0 && offsetof(JumpCacheEntry, tb_entry) == 8,
              "JumpCache fast path assumes ldp {vaddr, tb_entry}");
static_assert(offsetof(CpuState, gpr) == 0, "CpuState::gpr must start at offset 0");
static_assert(kJumpCachePtrOffset % 8 == 0 && kTlbHitsOffset % 8 == 0 &&
                  kIndirectCacheHitsOffset % 8 == 0,
              "CpuState SoftTLB/JumpCache fields must remain 8-byte aligned");
static_assert(kIndirectCacheHitsOffset + 8 <= 4096,
              "CpuState offsets must fit ARM64 single-insn ldr/str");

void check_asm(asmjit::Error err, const char* step) {
    if (err != asmjit::kErrorOk) {
        throw std::runtime_error(std::string("Arm64Backend: AsmJit error at ") + step + " (" +
                                 asmjit::DebugUtils::errorAsString(err) + ")");
    }
}

asmjit::arm::CondCode to_arm_cc(CondCode cc) {
    switch (cc) {
        case CondCode::Eq:
            return asmjit::arm::CondCode::kEQ;
        case CondCode::Ne:
            return asmjit::arm::CondCode::kNE;
        case CondCode::Lt:
            return asmjit::arm::CondCode::kLT;
        case CondCode::LtU:
            return asmjit::arm::CondCode::kLO;
        case CondCode::Ge:
            return asmjit::arm::CondCode::kGE;
        case CondCode::GeU:
            return asmjit::arm::CondCode::kHS;
    }
    throw std::invalid_argument("Arm64Backend: invalid IR CondCode");
}

// Emits an arbitrary 64-bit constant into `rd` using `movz` + non-zero `movk`.
void emit_mov_u64(asmjit::a64::Assembler& a, const asmjit::a64::GpX& rd, uint64_t val) {
    if (val == 0) {
        check_asm(a.movz(rd, 0), "movz 0");
        return;
    }

    bool first = true;
    for (uint32_t shift = 0; shift < 64; shift += 16) {
        const uint32_t chunk = static_cast<uint32_t>((val >> shift) & 0xFFFFULL);
        if (chunk != 0) {
            if (first) {
                check_asm(a.movz(rd, chunk, shift), "movz chunk");
                first = false;
            } else {
                check_asm(a.movk(rd, chunk, shift), "movk chunk");
            }
        }
    }
}

// Deferred out-of-line slow-path stub descriptor for `GuestLoad` / `GuestStore`.
struct MemSlowStub {
    IrInst inst;
    asmjit::Label slow_label;
    asmjit::Label resume_label;
};

// Shared per-TB emission context holding labels, regalloc results, and stubs.
struct EmitCtx {
    asmjit::a64::Assembler& a;
    const IrBlock& block;
    const RegAllocResult& regalloc;
    const RuntimeHelperTable& helpers;
    void* exit_epilogue_addr = nullptr;

    std::vector<asmjit::Label> inst_labels;
    asmjit::Label exit_budget_label;
    asmjit::Label exit_trap_label;
    asmjit::Label exit_indirect_budget_label;
    asmjit::Label exit_indirect_miss_label;
    asmjit::Label exit_epilogue_stub_label;
    std::array<asmjit::Label, 2> direct_patch_labels{};
    std::array<asmjit::Label, 2> direct_stub_labels{};
    std::array<bool, 2> direct_slot_used{};
    std::array<Addr, 2> direct_exit_targets{};
    bool needs_trap_exit = false;
    bool needs_indirect_exit = false;
    std::vector<MemSlowStub> mem_slow_stubs;

    EmitCtx(asmjit::a64::Assembler& assembler, const IrBlock& ir_block, const RegAllocResult& ra,
            const RuntimeHelperTable& helper_table, void* epilogue_addr)
        : a(assembler),
          block(ir_block),
          regalloc(ra),
          helpers(helper_table),
          exit_epilogue_addr(epilogue_addr),
          exit_budget_label(assembler.newLabel()),
          exit_trap_label(assembler.newLabel()),
          exit_indirect_budget_label(assembler.newLabel()),
          exit_indirect_miss_label(assembler.newLabel()),
          exit_epilogue_stub_label(assembler.newLabel()),
          direct_patch_labels{assembler.newLabel(), assembler.newLabel()},
          direct_stub_labels{assembler.newLabel(), assembler.newLabel()} {
        inst_labels.reserve(ir_block.insts.size());
        for (size_t i = 0; i < ir_block.insts.size(); ++i) {
            inst_labels.push_back(assembler.newLabel());
        }
    }

    void load_spill(const asmjit::a64::GpX& rd, int32_t offset) const {
        check_asm(a.ldr(rd, asmjit::a64::ptr(asmjit::a64::sp, offset)), "ldr spill");
    }

    void store_spill(const asmjit::a64::GpX& rs, int32_t offset) const {
        check_asm(a.str(rs, asmjit::a64::ptr(asmjit::a64::sp, offset)), "str spill");
    }

    // Returns a register holding `t` (loading from `[sp, #offset]` into `scratch` if spilled).
    asmjit::a64::GpX read_temp(IrTemp t, const asmjit::a64::GpX& scratch) const {
        const TempLocation& loc = regalloc.locations[t];
        if (loc.is_spilled) {
            load_spill(scratch, loc.spill_offset);
            return scratch;
        }
        return asmjit::a64::x(loc.reg);
    }

    // Chooses a working destination register for `t` (`scratch` when spilled).
    asmjit::a64::GpX dst_reg(IrTemp t, const asmjit::a64::GpX& scratch) const {
        const TempLocation& loc = regalloc.locations[t];
        return loc.is_spilled ? scratch : asmjit::a64::x(loc.reg);
    }

    // Chooses a destination register guaranteed not to alias `avoid1` or `avoid2`.
    asmjit::a64::GpX non_aliasing_dst(IrTemp t, const asmjit::a64::GpX& avoid1,
                                      const asmjit::a64::GpX& avoid2) const {
        const TempLocation& loc = regalloc.locations[t];
        if (!loc.is_spilled && loc.reg != avoid1.id() && loc.reg != avoid2.id()) {
            return asmjit::a64::x(loc.reg);
        }
        return asmjit::a64::x28;
    }

    // Commits `computed_reg` into `t`'s register or stack spill slot.
    void commit_dst(IrTemp t, const asmjit::a64::GpX& computed_reg) const {
        const TempLocation& loc = regalloc.locations[t];
        if (loc.is_spilled) {
            store_spill(computed_reg, loc.spill_offset);
        } else if (computed_reg.id() != loc.reg) {
            check_asm(a.mov(asmjit::a64::x(loc.reg), computed_reg), "mov dst");
        }
    }
};

// Parallel-move-safe argument setup for C-ABI helpers (`x0 = x19`, `x1..x4 = args`).
// Resolves arbitrary register permutations/cycles in `x1..x4` via `x16` before
// loading spilled arguments and finally writing `x0 = x19`.
void emit_move_args_to_c_abi(EmitCtx& ctx, const IrTemp* args, uint8_t argc) {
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
                check_asm(ctx.a.mov(asmjit::a64::x(target), asmjit::a64::x(cur_reg[i])),
                          "mov c_arg");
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
                    check_asm(ctx.a.mov(asmjit::a64::x16, asmjit::a64::x(broken_reg)),
                              "mov cycle break");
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
            ctx.load_spill(asmjit::a64::x(1U + i), ctx.regalloc.locations[args[i]].spill_offset);
        }
    }

    // Phase 3: Zero unused argument slots and set `x0 = CpuState*` (`x19`) last
    // so `x0` cannot be clobbered before it is read as an argument source.
    for (uint8_t i = count; i < 4; ++i) {
        check_asm(ctx.a.movz(asmjit::a64::x(1U + i), 0), "zero unused c_arg");
    }
    check_asm(ctx.a.mov(asmjit::a64::x0, asmjit::a64::x19), "mov x0, x19");
}

// Emits `cpu->instret += retired` and clamps `x20` (`exec_budget`) on subtraction.
void emit_retire_and_consume_budget(EmitCtx& ctx, uint16_t retired) {
    if (retired == 0) {
        return;
    }

    check_asm(ctx.a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kInstretOffset)),
              "ldr instret");
    if (retired <= 4095U) {
        check_asm(ctx.a.add(asmjit::a64::x16, asmjit::a64::x16, retired), "add instret");
    } else {
        emit_mov_u64(ctx.a, asmjit::a64::x17, retired);
        check_asm(ctx.a.add(asmjit::a64::x16, asmjit::a64::x16, asmjit::a64::x17),
                  "add instret reg");
    }
    check_asm(ctx.a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kInstretOffset)),
              "str instret");

    if (retired <= 4095U) {
        check_asm(ctx.a.subs(asmjit::a64::x20, asmjit::a64::x20, retired), "subs x20 budget");
    } else {
        emit_mov_u64(ctx.a, asmjit::a64::x17, retired);
        check_asm(ctx.a.subs(asmjit::a64::x20, asmjit::a64::x20, asmjit::a64::x17), "subs x20 reg");
    }
    check_asm(ctx.a.csel(asmjit::a64::x20, asmjit::a64::xzr, asmjit::a64::x20,
                         asmjit::arm::CondCode::kLO),
              "clamp x20 budget");
}

// Emits a C-ABI `blr` with `x20` (`exec_budget`) synced across `CpuState` and a
// synchronous `cpu->trap_pending` exit check right after return.
void emit_helper_blr_and_trap_check(EmitCtx& ctx, uint64_t fn_addr) {
    ctx.needs_trap_exit = true;
    if (fn_addr == 0) {
        // Guard missing runtime hooks cleanly without jumping to address 0.
        check_asm(ctx.a.movz(asmjit::a64::w16, 1), "movz trap_pending");
        check_asm(
            ctx.a.strb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kTrapPendingOffset)),
            "strb trap_pending");
        check_asm(ctx.a.b(ctx.exit_trap_label), "b exit_trap");
        return;
    }

    check_asm(ctx.a.str(asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::x19, kExecBudgetOffset)),
              "flush x20 before helper");
    emit_mov_u64(ctx.a, asmjit::a64::x16, fn_addr);
    check_asm(ctx.a.blr(asmjit::a64::x16), "blr helper");
    check_asm(ctx.a.ldr(asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::x19, kExecBudgetOffset)),
              "reload x20 after helper");

    check_asm(ctx.a.ldrb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kTrapPendingOffset)),
              "ldrb trap_pending");
    check_asm(ctx.a.cbnz(asmjit::a64::w16, ctx.exit_trap_label), "cbnz exit_trap");
}

// Emits the ~8-instruction inline SoftTLB fast path and returns the register
// holding `vaddr` (`x28` if `inst.src1` was spilled, or its allocated register).
asmjit::a64::GpX emit_soft_tlb_fast_path(EmitCtx& ctx, const IrInst& inst, bool is_store,
                                         const asmjit::Label& slow_label) {
    asmjit::a64::Assembler& a = ctx.a;
    const MemWidth width = static_cast<MemWidth>(inst.subop);
    const uint8_t size = mem_width_bytes(width);
    const TempLocation& src1_loc = ctx.regalloc.locations[inst.src1];
    const asmjit::a64::GpX vaddr_reg =
        src1_loc.is_spilled ? asmjit::a64::x28 : asmjit::a64::x(src1_loc.reg);

    if (src1_loc.is_spilled) {
        ctx.load_spill(asmjit::a64::x28, src1_loc.spill_offset);
    }

    // Stores redirect to slow path while an LR/SC reservation is active so
    // `invalidate_reservation_for_store` checks physical overlap accurately.
    if (is_store) {
        check_asm(
            a.ldrb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kReservationValidOffset)),
            "ldrb reservation_valid");
        check_asm(a.cbnz(asmjit::a64::w16, slow_label), "cbnz reservation_valid");
    }

    // Review Focus #1: reject cross-page unaligned accesses to slow path.
    if (size > 1U) {
        check_asm(a.and_(asmjit::a64::x16, vaddr_reg, uint64_t{kPageMask}), "and page_offset");
        check_asm(a.cmp(asmjit::a64::x16, static_cast<uint64_t>(kPageSize - size)),
                  "cmp cross_page");
        check_asm(a.b_hi(slow_label), "b.hi slow_path");
    }

    // Direct-mapped SoftTLB lookup: `entry = tlb_ptr + (((vaddr >> 12) & 1023) << 5)`.
    check_asm(a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kTlbPtrOffset)),
              "ldr tlb_ptr");
    check_asm(a.ubfx(asmjit::a64::x17, vaddr_reg, kPageShift, 10), "ubfx tlb_idx");
    check_asm(a.add(asmjit::a64::x16, asmjit::a64::x16, asmjit::a64::x17, asmjit::arm::lsl(5)),
              "add tlb_slot");
    check_asm(
        a.ldr(asmjit::a64::x17,
              asmjit::a64::ptr(asmjit::a64::x16, is_store ? kWriteTagOffset : kReadTagOffset)),
        "ldr tlb_tag");
    check_asm(a.and_(asmjit::a64::x28, vaddr_reg, ~uint64_t{kPageMask}), "and page_vaddr");
    check_asm(a.cmp(asmjit::a64::x17, asmjit::a64::x28), "cmp tlb_tag");
    check_asm(a.b_ne(slow_label), "b.ne tlb_miss");
    check_asm(a.ldr(asmjit::a64::x17, asmjit::a64::ptr(asmjit::a64::x16, kHostAddendOffset)),
              "ldr host_addend");

    // Track inline SoftTLB hits in `CpuState::tlb_hits` (`x16` is free scratch).
    check_asm(a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kTlbHitsOffset)),
              "ldr tlb_hits");
    check_asm(a.add(asmjit::a64::x16, asmjit::a64::x16, 1), "add tlb_hits");
    check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kTlbHitsOffset)),
              "str tlb_hits");

    if (src1_loc.is_spilled) {
        // Restore unmasked `vaddr` into `x28` after using `x28` for `page_vaddr`.
        ctx.load_spill(asmjit::a64::x28, src1_loc.spill_offset);
    }

    return vaddr_reg;
}

void emit_signed_div_rem(EmitCtx& ctx, const IrInst& inst, bool is_rem, bool is_w) {
    asmjit::a64::Assembler& a = ctx.a;
    const asmjit::a64::GpX a1 = ctx.read_temp(inst.src1, asmjit::a64::x16);
    const asmjit::a64::GpX a2 = ctx.read_temp(inst.src2, asmjit::a64::x17);
    const asmjit::a64::GpX d = ctx.non_aliasing_dst(inst.dst, a1, a2);

    const asmjit::Label not_zero = a.newLabel();
    const asmjit::Label compute = a.newLabel();
    const asmjit::Label done = a.newLabel();

    if (is_w) {
        // Guard `b32 == 0`: `DivW -> -1`, `RemW -> sext32(a32)`.
        check_asm(a.cbnz(a2.w(), not_zero), "cbnz w_div");
        if (is_rem) {
            check_asm(a.sxtw(d, a1.w()), "sxtw remw_zero");
        } else {
            check_asm(a.movn(d, 0), "movn divw_zero");
        }
        check_asm(a.b(done), "b done");

        check_asm(a.bind(not_zero), "bind not_zero");
        // Guard `a32 == INT32_MIN && b32 == -1`: `DivW -> sext32(INT32_MIN)`, `RemW -> 0`.
        check_asm(a.movz(d.w(), 0x8000, 16), "movz INT32_MIN");
        check_asm(a.cmp(a1.w(), d.w()), "cmp INT32_MIN");
        check_asm(a.b_ne(compute), "b.ne compute");
        check_asm(a.cmn(a2.w(), 1), "cmn -1");
        check_asm(a.b_ne(compute), "b.ne compute");
        if (is_rem) {
            check_asm(a.movz(d, 0), "movz remw_ovf");
        } else {
            check_asm(a.sxtw(d, d.w()), "sxtw divw_ovf");
        }
        check_asm(a.b(done), "b done");

        check_asm(a.bind(compute), "bind compute");
        check_asm(a.sdiv(d.w(), a1.w(), a2.w()), "sdiv w");
        if (is_rem) {
            check_asm(a.msub(d.w(), d.w(), a2.w(), a1.w()), "msub w");
        }
        check_asm(a.sxtw(d, d.w()), "sxtw w_result");
        check_asm(a.bind(done), "bind done");
    } else {
        // Guard `b64 == 0`: `Div -> -1`, `Rem -> a`.
        check_asm(a.cbnz(a2, not_zero), "cbnz div64");
        if (is_rem) {
            if (d.id() != a1.id()) {
                check_asm(a.mov(d, a1), "mov rem_zero");
            }
        } else {
            check_asm(a.movn(d, 0), "movn div_zero");
        }
        check_asm(a.b(done), "b done");

        check_asm(a.bind(not_zero), "bind not_zero");
        // Guard `a64 == INT64_MIN && b64 == -1`: `Div -> INT64_MIN`, `Rem -> 0`.
        check_asm(a.movz(d, 0x8000, 48), "movz INT64_MIN");
        check_asm(a.cmp(a1, d), "cmp INT64_MIN");
        check_asm(a.b_ne(compute), "b.ne compute");
        check_asm(a.cmn(a2, 1), "cmn -1");
        if (is_rem) {
            check_asm(a.b_ne(compute), "b.ne compute");
            check_asm(a.movz(d, 0), "movz rem_ovf");
            check_asm(a.b(done), "b done");
        } else {
            check_asm(a.b_eq(done), "b.eq div_ovf");
        }

        check_asm(a.bind(compute), "bind compute");
        check_asm(a.sdiv(d, a1, a2), "sdiv 64");
        if (is_rem) {
            check_asm(a.msub(d, d, a2, a1), "msub 64");
        }
        check_asm(a.bind(done), "bind done");
    }

    ctx.commit_dst(inst.dst, d);
}

void emit_unsigned_div_rem(EmitCtx& ctx, const IrInst& inst, bool is_rem, bool is_w) {
    asmjit::a64::Assembler& a = ctx.a;
    const asmjit::a64::GpX a1 = ctx.read_temp(inst.src1, asmjit::a64::x16);
    const asmjit::a64::GpX a2 = ctx.read_temp(inst.src2, asmjit::a64::x17);
    const asmjit::a64::GpX d = ctx.non_aliasing_dst(inst.dst, a1, a2);

    const asmjit::Label not_zero = a.newLabel();
    const asmjit::Label done = a.newLabel();

    if (is_w) {
        check_asm(a.cbnz(a2.w(), not_zero), "cbnz udivw");
        if (is_rem) {
            check_asm(a.sxtw(d, a1.w()), "sxtw remuw_zero");
        } else {
            check_asm(a.movn(d, 0), "movn divuw_zero");
        }
        check_asm(a.b(done), "b done");

        check_asm(a.bind(not_zero), "bind not_zero");
        check_asm(a.udiv(d.w(), a1.w(), a2.w()), "udiv w");
        if (is_rem) {
            check_asm(a.msub(d.w(), d.w(), a2.w(), a1.w()), "msub uw");
        }
        check_asm(a.sxtw(d, d.w()), "sxtw uw_result");
        check_asm(a.bind(done), "bind done");
    } else {
        check_asm(a.cbnz(a2, not_zero), "cbnz udiv64");
        if (is_rem) {
            if (d.id() != a1.id()) {
                check_asm(a.mov(d, a1), "mov remu_zero");
            }
        } else {
            check_asm(a.movn(d, 0), "movn divu_zero");
        }
        check_asm(a.b(done), "b done");

        check_asm(a.bind(not_zero), "bind not_zero");
        check_asm(a.udiv(d, a1, a2), "udiv 64");
        if (is_rem) {
            check_asm(a.msub(d, d, a2, a1), "msub u64");
        }
        check_asm(a.bind(done), "bind done");
    }

    ctx.commit_dst(inst.dst, d);
}

void emit_inst(EmitCtx& ctx, size_t idx) {
    asmjit::a64::Assembler& a = ctx.a;
    const IrInst& inst = ctx.block.insts[idx];
    check_asm(a.bind(ctx.inst_labels[idx]), "bind inst_label");

    switch (inst.op) {
        case IrOp::ConstI64: {
            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x16);
            emit_mov_u64(a, d, inst.imm);
            ctx.commit_dst(inst.dst, d);
            return;
        }

        case IrOp::Mov: {
            const TempLocation& dst_loc = ctx.regalloc.locations[inst.dst];
            const TempLocation& src_loc = ctx.regalloc.locations[inst.src1];
            if (!dst_loc.is_spilled && !src_loc.is_spilled) {
                if (dst_loc.reg != src_loc.reg) {
                    check_asm(a.mov(asmjit::a64::x(dst_loc.reg), asmjit::a64::x(src_loc.reg)),
                              "mov");
                }
            } else if (!dst_loc.is_spilled && src_loc.is_spilled) {
                ctx.load_spill(asmjit::a64::x(dst_loc.reg), src_loc.spill_offset);
            } else if (dst_loc.is_spilled && !src_loc.is_spilled) {
                ctx.store_spill(asmjit::a64::x(src_loc.reg), dst_loc.spill_offset);
            } else {
                ctx.load_spill(asmjit::a64::x16, src_loc.spill_offset);
                ctx.store_spill(asmjit::a64::x16, dst_loc.spill_offset);
            }
            return;
        }

        case IrOp::ReadGpr: {
            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x16);
            if (inst.subop == 0) {
                check_asm(a.movz(d, 0), "movz read_x0");
            } else {
                check_asm(a.ldr(d, asmjit::a64::ptr(asmjit::a64::x19,
                                                    static_cast<int32_t>(inst.subop) * 8)),
                          "ldr gpr");
            }
            ctx.commit_dst(inst.dst, d);
            return;
        }

        case IrOp::WriteGpr: {
            if (inst.subop == 0) {
                return;
            }
            const asmjit::a64::GpX s = ctx.read_temp(inst.src1, asmjit::a64::x16);
            check_asm(
                a.str(s, asmjit::a64::ptr(asmjit::a64::x19, static_cast<int32_t>(inst.subop) * 8)),
                "str gpr");
            return;
        }

        case IrOp::Add:
        case IrOp::Sub:
        case IrOp::Mul:
        case IrOp::MulH:
        case IrOp::MulHU:
        case IrOp::And:
        case IrOp::Or:
        case IrOp::Xor:
        case IrOp::Shl:
        case IrOp::ShrU:
        case IrOp::ShrS: {
            const asmjit::a64::GpX a1 = ctx.read_temp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.read_temp(inst.src2, asmjit::a64::x17);
            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x28);
            switch (inst.op) {
                case IrOp::Add:
                    check_asm(a.add(d, a1, a2), "add");
                    break;
                case IrOp::Sub:
                    check_asm(a.sub(d, a1, a2), "sub");
                    break;
                case IrOp::Mul:
                    check_asm(a.mul(d, a1, a2), "mul");
                    break;
                case IrOp::MulH:
                    check_asm(a.smulh(d, a1, a2), "smulh");
                    break;
                case IrOp::MulHU:
                    check_asm(a.umulh(d, a1, a2), "umulh");
                    break;
                case IrOp::And:
                    check_asm(a.and_(d, a1, a2), "and");
                    break;
                case IrOp::Or:
                    check_asm(a.orr(d, a1, a2), "orr");
                    break;
                case IrOp::Xor:
                    check_asm(a.eor(d, a1, a2), "eor");
                    break;
                case IrOp::Shl:
                    check_asm(a.lsl(d, a1, a2), "lsl");
                    break;
                case IrOp::ShrU:
                    check_asm(a.lsr(d, a1, a2), "lsr");
                    break;
                case IrOp::ShrS:
                    check_asm(a.asr(d, a1, a2), "asr");
                    break;
                default:
                    break;
            }
            ctx.commit_dst(inst.dst, d);
            return;
        }

        case IrOp::MulHSU: {
            // `high64(int64(a) * uint64(b)) == umulh(a, b) - ((int64(a) < 0) ? b : 0)`.
            const asmjit::a64::GpX a1 = ctx.read_temp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.read_temp(inst.src2, asmjit::a64::x17);
            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x28);
            check_asm(a.umulh(asmjit::a64::x28, a1, a2), "umulh mulhsu");
            check_asm(a.asr(asmjit::a64::x16, a1, 63), "asr sign_mask");
            check_asm(a.and_(asmjit::a64::x16, asmjit::a64::x16, a2), "and sign_corr");
            check_asm(a.sub(d, asmjit::a64::x28, asmjit::a64::x16), "sub mulhsu");
            ctx.commit_dst(inst.dst, d);
            return;
        }

        case IrOp::Div:
            emit_signed_div_rem(ctx, inst, /*is_rem=*/false, /*is_w=*/false);
            return;
        case IrOp::Rem:
            emit_signed_div_rem(ctx, inst, /*is_rem=*/true, /*is_w=*/false);
            return;
        case IrOp::DivW:
            emit_signed_div_rem(ctx, inst, /*is_rem=*/false, /*is_w=*/true);
            return;
        case IrOp::RemW:
            emit_signed_div_rem(ctx, inst, /*is_rem=*/true, /*is_w=*/true);
            return;
        case IrOp::DivU:
            emit_unsigned_div_rem(ctx, inst, /*is_rem=*/false, /*is_w=*/false);
            return;
        case IrOp::RemU:
            emit_unsigned_div_rem(ctx, inst, /*is_rem=*/true, /*is_w=*/false);
            return;
        case IrOp::DivUW:
            emit_unsigned_div_rem(ctx, inst, /*is_rem=*/false, /*is_w=*/true);
            return;
        case IrOp::RemUW:
            emit_unsigned_div_rem(ctx, inst, /*is_rem=*/true, /*is_w=*/true);
            return;

        case IrOp::AddW:
        case IrOp::SubW:
        case IrOp::MulW:
        case IrOp::ShlW:
        case IrOp::ShrUW:
        case IrOp::ShrSW: {
            const asmjit::a64::GpX a1 = ctx.read_temp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.read_temp(inst.src2, asmjit::a64::x17);
            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x28);
            switch (inst.op) {
                case IrOp::AddW:
                    check_asm(a.add(d.w(), a1.w(), a2.w()), "addw");
                    break;
                case IrOp::SubW:
                    check_asm(a.sub(d.w(), a1.w(), a2.w()), "subw");
                    break;
                case IrOp::MulW:
                    check_asm(a.mul(d.w(), a1.w(), a2.w()), "mulw");
                    break;
                case IrOp::ShlW:
                    check_asm(a.lsl(d.w(), a1.w(), a2.w()), "lslw");
                    break;
                case IrOp::ShrUW:
                    check_asm(a.lsr(d.w(), a1.w(), a2.w()), "lsrw");
                    break;
                case IrOp::ShrSW:
                    check_asm(a.asr(d.w(), a1.w(), a2.w()), "asrw");
                    break;
                default:
                    break;
            }
            check_asm(a.sxtw(d, d.w()), "sxtw");
            ctx.commit_dst(inst.dst, d);
            return;
        }

        case IrOp::Sext32: {
            const asmjit::a64::GpX s = ctx.read_temp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x16);
            check_asm(a.sxtw(d, s.w()), "sxtw");
            ctx.commit_dst(inst.dst, d);
            return;
        }

        case IrOp::Zext32: {
            const asmjit::a64::GpX s = ctx.read_temp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x16);
            check_asm(a.mov(d.w(), s.w()), "zext32");
            ctx.commit_dst(inst.dst, d);
            return;
        }

        case IrOp::SetCond: {
            const asmjit::a64::GpX a1 = ctx.read_temp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.read_temp(inst.src2, asmjit::a64::x17);
            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x28);
            check_asm(a.cmp(a1, a2), "cmp set_cond");
            check_asm(a.cset(d, to_arm_cc(static_cast<CondCode>(inst.subop))), "cset");
            ctx.commit_dst(inst.dst, d);
            return;
        }

        case IrOp::GuestLoad: {
            const asmjit::Label slow_label = a.newLabel();
            const asmjit::Label resume_label = a.newLabel();
            const asmjit::a64::GpX vaddr_reg =
                emit_soft_tlb_fast_path(ctx, inst, /*is_store=*/false, slow_label);

            const asmjit::a64::GpX d = ctx.dst_reg(inst.dst, asmjit::a64::x16);
            const asmjit::a64::Mem mem = asmjit::a64::ptr(vaddr_reg, asmjit::a64::x17);
            switch (static_cast<MemWidth>(inst.subop)) {
                case MemWidth::I8:
                    check_asm(a.ldrsb(d, mem), "ldrsb");
                    break;
                case MemWidth::U8:
                    check_asm(a.ldrb(d.w(), mem), "ldrb");
                    break;
                case MemWidth::I16:
                    check_asm(a.ldrsh(d, mem), "ldrsh");
                    break;
                case MemWidth::U16:
                    check_asm(a.ldrh(d.w(), mem), "ldrh");
                    break;
                case MemWidth::I32:
                    check_asm(a.ldrsw(d, mem), "ldrsw");
                    break;
                case MemWidth::U32:
                    check_asm(a.ldr(d.w(), mem), "ldr w");
                    break;
                case MemWidth::U64:
                    check_asm(a.ldr(d, mem), "ldr x");
                    break;
            }
            ctx.commit_dst(inst.dst, d);
            check_asm(a.bind(resume_label), "bind load_resume");
            ctx.mem_slow_stubs.push_back(MemSlowStub{inst, slow_label, resume_label});
            return;
        }

        case IrOp::GuestStore: {
            const asmjit::Label slow_label = a.newLabel();
            const asmjit::Label resume_label = a.newLabel();
            const asmjit::a64::GpX vaddr_reg =
                emit_soft_tlb_fast_path(ctx, inst, /*is_store=*/true, slow_label);

            const asmjit::a64::GpX val_reg = ctx.read_temp(inst.src2, asmjit::a64::x16);
            const asmjit::a64::Mem mem = asmjit::a64::ptr(vaddr_reg, asmjit::a64::x17);
            switch (static_cast<MemWidth>(inst.subop)) {
                case MemWidth::I8:
                case MemWidth::U8:
                    check_asm(a.strb(val_reg.w(), mem), "strb");
                    break;
                case MemWidth::I16:
                case MemWidth::U16:
                    check_asm(a.strh(val_reg.w(), mem), "strh");
                    break;
                case MemWidth::I32:
                case MemWidth::U32:
                    check_asm(a.str(val_reg.w(), mem), "str w");
                    break;
                case MemWidth::U64:
                    check_asm(a.str(val_reg, mem), "str x");
                    break;
            }
            check_asm(a.bind(resume_label), "bind store_resume");
            ctx.mem_slow_stubs.push_back(MemSlowStub{inst, slow_label, resume_label});
            return;
        }

        case IrOp::BranchCond: {
            const asmjit::a64::GpX a1 = ctx.read_temp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.read_temp(inst.src2, asmjit::a64::x17);
            check_asm(a.cmp(a1, a2), "cmp br_cond");
            check_asm(a.b(to_arm_cc(static_cast<CondCode>(inst.subop)),
                          ctx.inst_labels[static_cast<size_t>(inst.imm)]),
                      "b.cc");
            return;
        }

        case IrOp::ExitDirect: {
            const uint8_t slot = inst.subop;
            emit_retire_and_consume_budget(ctx, inst.insns_so_far);
            ctx.direct_slot_used[slot] = true;
            ctx.direct_exit_targets[slot] = inst.imm;
            // Single patchable 32-bit `B` instruction overwritten in place by
            // `patch_direct_jump` during Task 11 direct block chaining.
            check_asm(a.bind(ctx.direct_patch_labels[slot]), "bind direct_patch");
            check_asm(a.b(ctx.direct_stub_labels[slot]), "b direct_stub");
            return;
        }

        case IrOp::ExitIndirect: {
            ctx.needs_indirect_exit = true;
            const asmjit::a64::GpX target = ctx.read_temp(inst.src1, asmjit::a64::x0);
            if (target.id() != asmjit::a64::x0.id()) {
                check_asm(a.mov(asmjit::a64::x0, target), "mov indirect target");
            }
            check_asm(a.str(asmjit::a64::x0, asmjit::a64::ptr(asmjit::a64::x19, kPcOffset)),
                      "str indirect pc");
            check_asm(a.str(asmjit::a64::x0, asmjit::a64::ptr(asmjit::a64::x19, kNextPcOffset)),
                      "str indirect next_pc");

            // Account retired instructions and check `exec_budget` (`x20`) BEFORE
            // probing `JumpCache` so budget exhaustion and serializing instructions
            // (`mret`/`sret`/`sfence.vma`/`fence.i`/`wfi`/CSR write setting
            // `exec_budget = 0`) always return directly to the C++ dispatcher.
            emit_retire_and_consume_budget(ctx, inst.insns_so_far);
            check_asm(a.cbz(asmjit::a64::x20, ctx.exit_indirect_budget_label),
                      "cbz indirect budget");

            // Inline 2048-entry direct-mapped `JumpCache` probe:
            //   slot = jump_cache_ptr + (((next_pc >> 1) & 0x7FF) << 4)
            //   ldp {entry.vaddr, entry.tb_entry}, [slot]
            check_asm(
                a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kJumpCachePtrOffset)),
                "ldr jump_cache_ptr");
            check_asm(a.cbz(asmjit::a64::x16, ctx.exit_indirect_miss_label), "cbz jump_cache_ptr");
            check_asm(a.ubfx(asmjit::a64::x17, asmjit::a64::x0, 1, 11), "ubfx jump_cache_idx");
            check_asm(
                a.add(asmjit::a64::x16, asmjit::a64::x16, asmjit::a64::x17, asmjit::arm::lsl(4)),
                "add jump_cache_slot");
            check_asm(a.ldp(asmjit::a64::x17, asmjit::a64::x28, asmjit::a64::ptr(asmjit::a64::x16)),
                      "ldp jump_cache_entry");
            check_asm(a.cmp(asmjit::a64::x17, asmjit::a64::x0), "cmp jump_cache_vaddr");
            check_asm(a.b_ne(ctx.exit_indirect_miss_label), "b.ne jump_cache_miss");
            check_asm(a.cbz(asmjit::a64::x28, ctx.exit_indirect_miss_label), "cbz jump_cache_tb");

            // JumpCache hit: increment inline counter and tail-jump directly to target TB.
            check_asm(a.ldr(asmjit::a64::x17,
                            asmjit::a64::ptr(asmjit::a64::x19, kIndirectCacheHitsOffset)),
                      "ldr indirect_cache_hits");
            check_asm(a.add(asmjit::a64::x17, asmjit::a64::x17, 1), "add indirect_cache_hits");
            check_asm(a.str(asmjit::a64::x17,
                            asmjit::a64::ptr(asmjit::a64::x19, kIndirectCacheHitsOffset)),
                      "str indirect_cache_hits");
            check_asm(a.br(asmjit::a64::x28), "br jump_cache_tb");
            return;
        }

        case IrOp::CallHelper: {
            emit_move_args_to_c_abi(ctx, inst.helper_args, inst.helper_argc);
            emit_helper_blr_and_trap_check(ctx, inst.imm);
            if (inst.dst != kInvalidTemp) {
                ctx.commit_dst(inst.dst, asmjit::a64::x0);
            }
            return;
        }
    }
}

void emit_out_of_line_stubs(EmitCtx& ctx) {
    asmjit::a64::Assembler& a = ctx.a;

    // 1. Out-of-line SoftTLB miss / cross-page slow-path stubs.
    for (const MemSlowStub& stub : ctx.mem_slow_stubs) {
        check_asm(a.bind(stub.slow_label), "bind mem_slow");
        const IrInst& inst = stub.inst;
        const MemWidth width = static_cast<MemWidth>(inst.subop);
        const uint64_t packed_arg = pack_mem_arg(width, inst.insns_so_far);

        if (inst.op == IrOp::GuestLoad) {
            const IrTemp args[1] = {inst.src1};
            emit_move_args_to_c_abi(ctx, args, 1);
            emit_mov_u64(a, asmjit::a64::x2, packed_arg);
            emit_mov_u64(a, asmjit::a64::x3, inst.guest_pc);
            check_asm(a.movz(asmjit::a64::x4, 0), "movz load_slow a3");
            emit_helper_blr_and_trap_check(ctx, reinterpret_cast<uint64_t>(ctx.helpers.load_slow));
            ctx.commit_dst(inst.dst, asmjit::a64::x0);
        } else {
            const IrTemp args[2] = {inst.src1, inst.src2};
            emit_move_args_to_c_abi(ctx, args, 2);
            emit_mov_u64(a, asmjit::a64::x3, packed_arg);
            emit_mov_u64(a, asmjit::a64::x4, inst.guest_pc);
            emit_helper_blr_and_trap_check(ctx, reinterpret_cast<uint64_t>(ctx.helpers.store_slow));
        }

        check_asm(a.b(stub.resume_label), "b mem_resume");
    }

    // 2. Unchained direct exit stubs (recording `exit_slot_addr` via PC-relative `adr`).
    for (uint8_t slot = 0; slot < 2; ++slot) {
        if (!ctx.direct_slot_used[slot]) {
            continue;
        }
        check_asm(a.bind(ctx.direct_stub_labels[slot]), "bind direct_stub");
        emit_mov_u64(a, asmjit::a64::x16, ctx.direct_exit_targets[slot]);
        check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kPcOffset)),
                  "str direct pc");
        check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kNextPcOffset)),
                  "str direct next_pc");
        check_asm(a.adr(asmjit::a64::x16, ctx.direct_patch_labels[slot]), "adr exit_slot");
        check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitSlotAddrOffset)),
                  "str exit_slot");
        emit_mov_u64(a, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::DirectUnchained));
        check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitReasonOffset)),
                  "str direct exit_reason");
        check_asm(a.b(ctx.exit_epilogue_stub_label), "b exit_epilogue");
    }

    // 3. Budget-expired entry exit stub (re-enters dispatcher at `block.start_pc`).
    check_asm(a.bind(ctx.exit_budget_label), "bind exit_budget");
    emit_mov_u64(a, asmjit::a64::x16, ctx.block.start_pc);
    check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kPcOffset)),
              "str budget pc");
    check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kNextPcOffset)),
              "str budget next_pc");
    check_asm(a.str(asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x19, kExitSlotAddrOffset)),
              "str budget slot_addr");
    emit_mov_u64(a, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::BudgetExpired));
    check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitReasonOffset)),
              "str budget exit_reason");
    if (ctx.needs_indirect_exit || ctx.needs_trap_exit) {
        check_asm(a.b(ctx.exit_epilogue_stub_label), "b exit_epilogue");
    }

    // 4. Out-of-line indirect exit stubs (budget/serialization expiry vs JumpCache miss).
    if (ctx.needs_indirect_exit) {
        const asmjit::Label indirect_exit_common = a.newLabel();
        check_asm(a.bind(ctx.exit_indirect_budget_label), "bind exit_indirect_budget");
        emit_mov_u64(a, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::BudgetExpired));
        check_asm(a.b(indirect_exit_common), "b indirect_exit_common");

        check_asm(a.bind(ctx.exit_indirect_miss_label), "bind exit_indirect_miss");
        emit_mov_u64(a, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::IndirectMiss));

        check_asm(a.bind(indirect_exit_common), "bind indirect_exit_common");
        check_asm(a.str(asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x19, kExitSlotAddrOffset)),
                  "str indirect slot_addr");
        check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitReasonOffset)),
                  "str indirect exit_reason");
        check_asm(a.b(ctx.exit_epilogue_stub_label), "b exit_epilogue");
    }

    // 5. Synchronous mid-TB trap exit stub (`raise_trap` already updated `pc` & `instret`).
    if (ctx.needs_trap_exit) {
        check_asm(a.bind(ctx.exit_trap_label), "bind exit_trap");
        check_asm(a.str(asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x19, kExitSlotAddrOffset)),
                  "str trap slot_addr");
        check_asm(a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kPcOffset)),
                  "ldr trap pc");
        check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kNextPcOffset)),
                  "str trap next_pc");
        emit_mov_u64(a, asmjit::a64::x16, static_cast<uint64_t>(JitExitReason::Trap));
        check_asm(a.str(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kExitReasonOffset)),
                  "str trap exit_reason");
    }

    // 6. Shared tail jump to `Arm64Trampoline::exit_epilogue_addr()`.
    check_asm(a.bind(ctx.exit_epilogue_stub_label), "bind exit_epilogue_stub");
    emit_mov_u64(a, asmjit::a64::x16, reinterpret_cast<uint64_t>(ctx.exit_epilogue_addr));
    check_asm(a.br(asmjit::a64::x16), "br exit_epilogue");
}

}  // namespace

Arm64Backend::Arm64Backend(const Arm64Trampoline& trampoline, const RuntimeHelperTable& helpers)
    : trampoline_(trampoline), helpers_(helpers) {}

CompiledTb Arm64Backend::compile(const IrBlock& block, CodeCache& cache) {
    std::string verify_err;
    if (!verify_ir(block, &verify_err)) {
        throw std::invalid_argument("Arm64Backend::compile: invalid IrBlock: " + verify_err);
    }
    if (trampoline_.exit_epilogue_addr() == nullptr) {
        throw std::runtime_error("Arm64Backend::compile: trampoline exit epilogue is null");
    }

    const RegAllocResult regalloc = allocate_registers(block, make_arm64_target_reg_info());
    if (regalloc.spill_bytes_needed > Arm64Trampoline::kSpillFrameBytes) {
        throw std::runtime_error("Arm64Backend::compile: spill bytes (" +
                                 std::to_string(regalloc.spill_bytes_needed) +
                                 ") exceed Arm64Trampoline::kSpillFrameBytes");
    }

    asmjit::CodeHolder code;
    check_asm(code.init(asmjit::Environment::host()), "CodeHolder::init");
    asmjit::a64::Assembler a(&code);

    EmitCtx ctx(a, block, regalloc, helpers_, trampoline_.exit_epilogue_addr());

    // TB Entry Budget Check: if remaining `exec_budget` (`x20`) is 0, exit
    // immediately at `block.start_pc` before executing any instruction.
    check_asm(a.cbz(asmjit::a64::x20, ctx.exit_budget_label), "cbz entry budget");

    for (size_t i = 0; i < block.insts.size(); ++i) {
        emit_inst(ctx, i);
    }
    emit_out_of_line_stubs(ctx);

    check_asm(code.flatten(), "CodeHolder::flatten");
    check_asm(code.resolveUnresolvedLinks(), "CodeHolder::resolveUnresolvedLinks");

    const size_t code_size = code.codeSize();
    if (code_size == 0) {
        throw std::runtime_error("Arm64Backend::compile: empty generated machine code");
    }

    // All internal branches and `adr` references are PC-relative; external targets
    // use explicit 64-bit `movz`/`movk` sequences, so relocating to 0 yields
    // position-independent code bytes ready for `CodeCache::emit`.
    check_asm(code.relocateToBase(0), "CodeHolder::relocateToBase");

    std::vector<uint8_t> buf(code_size);
    check_asm(code.copyFlattenedData(buf.data(), code_size), "CodeHolder::copyFlattenedData");

    uint8_t* const entry = cache.emit(buf.data(), code_size, 16);
    if (entry == nullptr) {
        return CompiledTb{};
    }

    CompiledTb tb{};
    tb.entry = entry;
    tb.code_size = code_size;
    tb.start_pc = block.start_pc;
    tb.guest_insns = block.guest_insn_count;
    for (uint8_t slot = 0; slot < 2; ++slot) {
        if (ctx.direct_slot_used[slot]) {
            const size_t patch_off =
                static_cast<size_t>(code.labelOffsetFromBase(ctx.direct_patch_labels[slot]));
            tb.exit_patch_addrs[slot] = entry + patch_off;
            tb.exit_targets[slot] = ctx.direct_exit_targets[slot];
        }
    }
    return tb;
}

void Arm64Backend::patch_direct_jump(CodeCache& cache, void* patch_addr, void* target_entry) {
    if (patch_addr == nullptr || target_entry == nullptr) {
        throw std::invalid_argument("Arm64Backend::patch_direct_jump: addresses must not be null");
    }

    const uintptr_t src = reinterpret_cast<uintptr_t>(patch_addr);
    const uintptr_t dst = reinterpret_cast<uintptr_t>(target_entry);
    if ((src % 4U) != 0U || (dst % 4U) != 0U) {
        throw std::invalid_argument(
            "Arm64Backend::patch_direct_jump: addresses must be 4-byte aligned");
    }

    const int64_t delta =
        (dst >= src) ? static_cast<int64_t>(dst - src) : -static_cast<int64_t>(src - dst);
    constexpr int64_t kMinBranchDisp = -(int64_t{1} << 27);
    constexpr int64_t kMaxBranchDisp = (int64_t{1} << 27) - 4;
    if (delta < kMinBranchDisp || delta > kMaxBranchDisp) {
        throw std::out_of_range(
            "Arm64Backend::patch_direct_jump: target exceeds +-128 MiB ARM64 B range");
    }

    // ARM64 unconditional `B #imm26`: opcode `000101` at [31:26] + signed word offset.
    const uint32_t imm26 = static_cast<uint32_t>(delta >> 2) & 0x03FFFFFFU;
    const uint32_t insn = 0x14000000U | imm26;
    cache.patch_u32(patch_addr, insn);
}

}  // namespace prism
