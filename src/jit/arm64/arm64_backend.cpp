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
//   x20        : Fixed signed remaining `exec_budget` counter (`int64_t`)
//   x21        : Fixed non-null `SoftTlbEntry*` table pointer
//   x22 – x27  : Callee-saved allocatable pool (`TargetRegInfo::callee_saved`)
//   x28        : Third backend scratch register (saved/restored by trampoline)
//   x29 / x30  : AAPCS64 frame/link pointers (`blr` clobbers `x30` inside TB,
//                restored cleanly by `exit_jit` via `[x29, #8]`)
//   [sp, #0..#504] : 512-byte 16-byte-aligned spill slot frame
//
// Execution & Chaining Invariants:
//   1. TB Entry Budget Gate: Every `tb.entry` starts with `cmp x20, #0; b.le
//      exit_budget` so chained TBs immediately return to the C++ dispatcher
//      when signed budget drops to `<= 0` without retiring an extra TB.
//   2. Lazy `instret` Accounting: Both `ExitDirect` (before the patchable `B`
//      slot) and `ExitIndirect` decrement signed `x20` (`subs x20, x20, #n`)
//      without clamping or touching `cpu->instret`. `Arm64Trampoline::Enter`
//      folds `slice_start_budget - x20` once on exit.
//   3. C-ABI Helper Sync: Before any `blr` (`CallHelper` or slow path), the
//      lazy `instret` delta is flushed into `cpu->instret`, `exec_budget` and
//      `slice_start_budget` are synced to `x20`, and both are re-anchored
//      after return so `csrr`/`csrw minstret`, traps, and serializing exits
//      stay bit-exact.
//   4. Inline SoftTLB Fast Path: `GuestLoad` / `GuestStore` verify single-page
//      bounds (`(vaddr & 0xFFF) + size <= 0x1000`), check `reservation_valid`
//      on stores, probe pinned `x21 + (((vaddr >> 12) & 0x3FF) << 5)` against
//      `vaddr & ~0xFFF`, and index `[vaddr, host_addend]` directly.
// =============================================================================

#include "jit/arm64/arm64_backend.hpp"

#include <asmjit/a64.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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
constexpr int32_t kSliceStartBudgetOffset =
    static_cast<int32_t>(offsetof(CpuState, slice_start_budget));
constexpr int32_t kInstretOffset = static_cast<int32_t>(offsetof(CpuState, instret));
constexpr int32_t kReservationValidOffset =
    static_cast<int32_t>(offsetof(CpuState, reservation_valid));
constexpr int32_t kTrapPendingOffset = static_cast<int32_t>(offsetof(CpuState, trap_pending));
constexpr int32_t kJumpCachePtrOffset = static_cast<int32_t>(offsetof(CpuState, jump_cache_ptr));
constexpr int32_t kExitReasonOffset = static_cast<int32_t>(offsetof(CpuState, exit_reason));
constexpr int32_t kExitSlotAddrOffset = static_cast<int32_t>(offsetof(CpuState, exit_slot_addr));
constexpr int32_t kNextPcOffset = static_cast<int32_t>(offsetof(CpuState, next_pc));
constexpr int32_t kTlbHitsOffset = static_cast<int32_t>(offsetof(CpuState, tlb_hits));
constexpr int32_t kIndirectCacheHitsOffset =
    static_cast<int32_t>(offsetof(CpuState, indirect_cache_hits));
constexpr int32_t kFprOffset = static_cast<int32_t>(offsetof(CpuState, fpr));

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
static_assert(kSliceStartBudgetOffset % 8 == 0 && kJumpCachePtrOffset % 8 == 0 &&
                  kTlbHitsOffset % 8 == 0 && kIndirectCacheHitsOffset % 8 == 0,
              "CpuState budget/SoftTLB/JumpCache fields must remain 8-byte aligned");
static_assert(kIndirectCacheHitsOffset + 8 <= 4096,
              "CpuState offsets must fit ARM64 single-insn ldr/str");
static_assert(kFprOffset % 8 == 0 && kFprOffset + static_cast<int32_t>(kNumFprs) * 8 <= 4096,
              "CpuState::fpr must be 8-byte aligned and fit ARM64 single-insn [x19, #off]");

Status MakeAsmError(asmjit::Error err, const char* step) {
    return Status::Errorf(ErrorCode::JIT_ERROR, "Arm64Backend: AsmJit error at {} ({})", step,
                          asmjit::DebugUtils::errorAsString(err));
}

// Which operand slot (if any) of an IR instruction is folded into an inline
// ARM64 immediate operand instead of reading a materialized `CONST_I64` temp.
enum class FoldSlot : uint8_t {
    NONE = 0,  // Neither operand is folded; emit register-register form.
    SRC1 = 1,  // `inst.src1` is folded as an immediate (commutative ops / swapped cmp).
    SRC2 = 2,  // `inst.src2` is folded as an immediate.
};

// Backend-internal immediate-folding and branch-target plan for one `IrBlock`.
struct Arm64FoldingPlan {
    std::vector<uint8_t> elided_temps;  // Non-zero iff `CONST_I64` needs no reg/materialization.
    std::vector<uint8_t> is_const;      // Non-zero iff temp has a single `CONST_I64` def.
    std::vector<uint64_t> const_val;    // Constant value for single-def `CONST_I64` temps.
    std::vector<FoldSlot> fold_slot;    // Per-instruction immediate-folding choice.
    std::vector<uint8_t> is_branch_target;  // Non-zero iff any `BRANCH_COND` targets this inst.
};

// Tracks whether ARM64 NZCV flags currently reflect the comparison of a prior
// `SET_COND` instruction, allowing a subsequent `BRANCH_COND(EQ/NE, dst, 0)`
// (e.g., RV64 `slti a0, a1, 10; bne a0, x0, target`) to branch directly on
// live flags without emitting an extra `cmp` or `cbz`/`cbnz`.
struct LiveNzcv {
    IrTemp temp = kInvalidTemp;                                 // `SET_COND` dst holding 0/1.
    asmjit::arm::CondCode arm_cc = asmjit::arm::CondCode::kEQ;  // Condition where `temp == 1`.

    void Clear() noexcept { temp = kInvalidTemp; }
};

bool IsArm64AddSubImm(uint64_t val) noexcept {
    return asmjit::arm::Utils::isAddSubImm(val);
}

bool CanFoldAddSub64(uint64_t val) noexcept {
    return IsArm64AddSubImm(val) || IsArm64AddSubImm(0ULL - val);
}

bool CanFoldAddSub32(uint64_t val) noexcept {
    const uint32_t imm32 = static_cast<uint32_t>(val);
    const uint32_t neg32 = static_cast<uint32_t>(0U - imm32);
    return IsArm64AddSubImm(imm32) || IsArm64AddSubImm(neg32);
}

bool IsArm64LogicalImm64(uint64_t val) noexcept {
    return asmjit::arm::Utils::isLogicalImm(val, 64);
}

bool CanFoldCmp64(uint64_t val) noexcept {
    // Both `cmp x, #val` (`val` encodable) and `cmn x, #-val` (`-val` encodable,
    // `val != 0`) produce identical N/Z/C/V flags to `cmp x, x_const`.
    return IsArm64AddSubImm(val) || IsArm64AddSubImm(0ULL - val);
}

// Scans a verified `IrBlock` once to identify single-definition `CONST_I64`
// temporaries eligible for ARM64 immediate folding, per-instruction fold slots,
// and branch-target indices (for conservative `LiveNzcv` invalidation).
Arm64FoldingPlan AnalyzeArm64Folding(const IrBlock& block) {
    Arm64FoldingPlan plan{};
    plan.elided_temps.assign(block.temp_count, 0U);
    plan.is_const.assign(block.temp_count, 0U);
    plan.const_val.assign(block.temp_count, 0ULL);
    plan.fold_slot.assign(block.insts.size(), FoldSlot::NONE);
    plan.is_branch_target.assign(block.insts.size(), 0U);

    if (block.temp_count == 0 || block.insts.empty()) {
        return plan;
    }

    std::vector<uint32_t> def_count(block.temp_count, 0U);
    std::vector<uint32_t> use_count(block.temp_count, 0U);

    auto record_use = [&](IrTemp t) {
        if (t != kInvalidTemp && t < block.temp_count) {
            ++use_count[t];
        }
    };

    // Pass 1: count definitions/uses, capture `CONST_I64` values, and mark
    // every `BRANCH_COND` destination index so `LiveNzcv` clears at join points.
    for (const IrInst& inst : block.insts) {
        if (inst.dst != kInvalidTemp && inst.dst < block.temp_count) {
            ++def_count[inst.dst];
            if (inst.op == IrOp::CONST_I64) {
                plan.is_const[inst.dst] = 1U;
                plan.const_val[inst.dst] = inst.imm;
            }
        }

        switch (inst.op) {
            case IrOp::CONST_I64:
            case IrOp::READ_GPR:
            case IrOp::READ_FPR:
            case IrOp::EXIT_DIRECT:
                break;

            case IrOp::MOV:
            case IrOp::SEXT32:
            case IrOp::ZEXT32:
            case IrOp::WRITE_GPR:
            case IrOp::WRITE_FPR:
            case IrOp::GUEST_LOAD:
            case IrOp::EXIT_INDIRECT:
                record_use(inst.src1);
                break;

            case IrOp::BRANCH_COND:
                record_use(inst.src1);
                record_use(inst.src2);
                if (inst.imm < block.insts.size()) {
                    plan.is_branch_target[static_cast<size_t>(inst.imm)] = 1U;
                }
                break;

            case IrOp::CALL_HELPER: {
                const uint8_t argc = std::min<uint8_t>(inst.helper_argc, 4);
                for (uint8_t i = 0; i < argc; ++i) {
                    record_use(inst.helper_args[i]);
                }
                break;
            }

            default:
                record_use(inst.src1);
                record_use(inst.src2);
                break;
        }
    }

    // Only single-definition `CONST_I64` temporaries have an immutable constant
    // value across the entire `IrBlock`.
    for (IrTemp t = 0; t < block.temp_count; ++t) {
        if (plan.is_const[t] != 0U && def_count[t] != 1U) {
            plan.is_const[t] = 0U;
        }
    }

    // Pass 2: pick at most one folded immediate operand per instruction and
    // track how many uses of each constant are satisfied via immediate folding.
    std::vector<uint32_t> folded_use_count(block.temp_count, 0U);
    auto is_single_const = [&](IrTemp t) -> bool {
        return t != kInvalidTemp && t < block.temp_count && plan.is_const[t] != 0U;
    };

    for (size_t i = 0; i < block.insts.size(); ++i) {
        const IrInst& inst = block.insts[i];
        FoldSlot chosen = FoldSlot::NONE;

        switch (inst.op) {
            case IrOp::ADD:
                if (is_single_const(inst.src2) && CanFoldAddSub64(plan.const_val[inst.src2])) {
                    chosen = FoldSlot::SRC2;
                } else if (is_single_const(inst.src1) &&
                           CanFoldAddSub64(plan.const_val[inst.src1])) {
                    chosen = FoldSlot::SRC1;
                }
                break;

            case IrOp::SUB:
                if (is_single_const(inst.src2) && CanFoldAddSub64(plan.const_val[inst.src2])) {
                    chosen = FoldSlot::SRC2;
                }
                break;

            case IrOp::ADD_W:
                if (is_single_const(inst.src2) && CanFoldAddSub32(plan.const_val[inst.src2])) {
                    chosen = FoldSlot::SRC2;
                } else if (is_single_const(inst.src1) &&
                           CanFoldAddSub32(plan.const_val[inst.src1])) {
                    chosen = FoldSlot::SRC1;
                }
                break;

            case IrOp::SUB_W:
                if (is_single_const(inst.src2) && CanFoldAddSub32(plan.const_val[inst.src2])) {
                    chosen = FoldSlot::SRC2;
                }
                break;

            case IrOp::SHL:
            case IrOp::SHR_U:
            case IrOp::SHR_S:
            case IrOp::SHL_W:
            case IrOp::SHR_UW:
            case IrOp::SHR_SW:
                if (is_single_const(inst.src2)) {
                    chosen = FoldSlot::SRC2;
                }
                break;

            case IrOp::AND:
            case IrOp::OR:
            case IrOp::XOR:
                if (is_single_const(inst.src2) && IsArm64LogicalImm64(plan.const_val[inst.src2])) {
                    chosen = FoldSlot::SRC2;
                } else if (is_single_const(inst.src1) &&
                           IsArm64LogicalImm64(plan.const_val[inst.src1])) {
                    chosen = FoldSlot::SRC1;
                }
                break;

            case IrOp::SET_COND:
            case IrOp::BRANCH_COND:
                if (is_single_const(inst.src2) && CanFoldCmp64(plan.const_val[inst.src2])) {
                    chosen = FoldSlot::SRC2;
                } else if (is_single_const(inst.src1) && CanFoldCmp64(plan.const_val[inst.src1])) {
                    chosen = FoldSlot::SRC1;
                }
                break;

            default:
                break;
        }

        plan.fold_slot[i] = chosen;
        if (chosen == FoldSlot::SRC1) {
            ++folded_use_count[inst.src1];
        } else if (chosen == FoldSlot::SRC2) {
            ++folded_use_count[inst.src2];
        }
    }

    // Elide a `CONST_I64` temp iff EVERY use in the block is folded into an
    // immediate slot, ensuring `RegAlloc` skips allocating a register or spill.
    for (IrTemp t = 0; t < block.temp_count; ++t) {
        if (plan.is_const[t] != 0U && use_count[t] > 0U && folded_use_count[t] == use_count[t]) {
            plan.elided_temps[t] = 1U;
        }
    }

    return plan;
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
    const Arm64FoldingPlan& folding;
    const RegAllocResult& regalloc;
    const RuntimeHelperTable& helpers;
    void* exit_epilogue_addr = nullptr;
    bool enable_inline_stats = false;
    Status error = Status::Ok();
    LiveNzcv live_nzcv{};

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

    EmitCtx(asmjit::a64::Assembler& assembler, const IrBlock& ir_block,
            const Arm64FoldingPlan& fold_plan, const RegAllocResult& ra,
            const RuntimeHelperTable& helper_table, void* epilogue_addr, bool inline_stats)
        : a(assembler),
          block(ir_block),
          folding(fold_plan),
          regalloc(ra),
          helpers(helper_table),
          exit_epilogue_addr(epilogue_addr),
          enable_inline_stats(inline_stats),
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

    bool Ok() const noexcept { return error.IsOk(); }

    void Check(asmjit::Error err, const char* step) {
        if (err != asmjit::kErrorOk && error.IsOk()) {
            error = MakeAsmError(err, step);
        }
    }

    void LoadSpill(const asmjit::a64::GpX& rd, int32_t offset) {
        Check(a.ldr(rd, asmjit::a64::ptr(asmjit::a64::sp, offset)), "ldr spill");
    }

    void StoreSpill(const asmjit::a64::GpX& rs, int32_t offset) {
        Check(a.str(rs, asmjit::a64::ptr(asmjit::a64::sp, offset)), "str spill");
    }

    // Returns a register holding `t` (loading from `[sp, #offset]` into `scratch` if spilled).
    asmjit::a64::GpX ReadTemp(IrTemp t, const asmjit::a64::GpX& scratch) {
        const TempLocation& loc = regalloc.locations[t];
        if (loc.is_spilled) {
            LoadSpill(scratch, loc.spill_offset);
            return scratch;
        }
        return asmjit::a64::x(loc.reg);
    }

    // Chooses a working destination register for `t` (`scratch` when spilled).
    asmjit::a64::GpX DstReg(IrTemp t, const asmjit::a64::GpX& scratch) const {
        const TempLocation& loc = regalloc.locations[t];
        return loc.is_spilled ? scratch : asmjit::a64::x(loc.reg);
    }

    // Chooses a destination register guaranteed not to alias `avoid1` or `avoid2`.
    asmjit::a64::GpX NonAliasingDst(IrTemp t, const asmjit::a64::GpX& avoid1,
                                    const asmjit::a64::GpX& avoid2) const {
        const TempLocation& loc = regalloc.locations[t];
        if (!loc.is_spilled && loc.reg != avoid1.id() && loc.reg != avoid2.id()) {
            return asmjit::a64::x(loc.reg);
        }
        return asmjit::a64::x28;
    }

    // Commits `computed_reg` into `t`'s register or stack spill slot.
    void CommitDst(IrTemp t, const asmjit::a64::GpX& computed_reg) {
        const TempLocation& loc = regalloc.locations[t];
        if (loc.is_spilled) {
            StoreSpill(computed_reg, loc.spill_offset);
        } else if (computed_reg.id() != loc.reg) {
            Check(a.mov(asmjit::a64::x(loc.reg), computed_reg), "mov dst");
        }
    }
};

asmjit::arm::CondCode ToArmCc(EmitCtx& ctx, CondCode cc) {
    switch (cc) {
        case CondCode::EQ:
            return asmjit::arm::CondCode::kEQ;
        case CondCode::NE:
            return asmjit::arm::CondCode::kNE;
        case CondCode::LT:
            return asmjit::arm::CondCode::kLT;
        case CondCode::LT_U:
            return asmjit::arm::CondCode::kLO;
        case CondCode::GE:
            return asmjit::arm::CondCode::kGE;
        case CondCode::GE_U:
            return asmjit::arm::CondCode::kHS;
    }
    if (ctx.error.IsOk()) {
        ctx.error = Status::Error(ErrorCode::INVALID_ARGUMENT, "Arm64Backend: invalid IR CondCode");
    }
    return asmjit::arm::CondCode::kEQ;
}

// Returns the ARM64 condition for `(src2 <op> src1)` when the constant operand
// was in `src1` and we emit `cmp/cmn src2, #imm` (`c < a` becomes `a > c`, etc.).
asmjit::arm::CondCode SwapArmCc(EmitCtx& ctx, CondCode cc) {
    switch (cc) {
        case CondCode::EQ:
            return asmjit::arm::CondCode::kEQ;
        case CondCode::NE:
            return asmjit::arm::CondCode::kNE;
        case CondCode::LT:
            return asmjit::arm::CondCode::kGT;
        case CondCode::LT_U:
            return asmjit::arm::CondCode::kHI;
        case CondCode::GE:
            return asmjit::arm::CondCode::kLE;
        case CondCode::GE_U:
            return asmjit::arm::CondCode::kLS;
    }
    if (ctx.error.IsOk()) {
        ctx.error = Status::Error(ErrorCode::INVALID_ARGUMENT, "Arm64Backend: invalid IR CondCode");
    }
    return asmjit::arm::CondCode::kEQ;
}

// Returns the logical inverse of an ARM64 condition code (used when `BRANCH_COND`
// tests `EQ 0` against a live NZCV result from a preceding `SET_COND`).
asmjit::arm::CondCode InvertArmCc(asmjit::arm::CondCode cc) noexcept {
    switch (cc) {
        case asmjit::arm::CondCode::kEQ:
            return asmjit::arm::CondCode::kNE;
        case asmjit::arm::CondCode::kNE:
            return asmjit::arm::CondCode::kEQ;
        case asmjit::arm::CondCode::kLT:
            return asmjit::arm::CondCode::kGE;
        case asmjit::arm::CondCode::kGE:
            return asmjit::arm::CondCode::kLT;
        case asmjit::arm::CondCode::kGT:
            return asmjit::arm::CondCode::kLE;
        case asmjit::arm::CondCode::kLE:
            return asmjit::arm::CondCode::kGT;
        case asmjit::arm::CondCode::kLO:
            return asmjit::arm::CondCode::kHS;
        case asmjit::arm::CondCode::kHS:
            return asmjit::arm::CondCode::kLO;
        case asmjit::arm::CondCode::kHI:
            return asmjit::arm::CondCode::kLS;
        case asmjit::arm::CondCode::kLS:
            return asmjit::arm::CondCode::kHI;
        default:
            return asmjit::arm::negateCond(cc);
    }
}

// Emits a 64-bit immediate `add`/`sub` (switching `add` <-> `sub` for negated
// immediates and using `lsl #12` for shifted 12-bit values).
void EmitAddSubImm64(EmitCtx& ctx, const asmjit::a64::GpX& d, const asmjit::a64::GpX& a1,
                     bool is_sub, uint64_t val) {
    if (val == 0ULL) {
        if (d.id() != a1.id()) {
            ctx.Check(ctx.a.mov(d, a1), "mov addsub_imm0");
        }
        return;
    }

    bool use_sub = is_sub;
    uint64_t mag = val;
    if (!IsArm64AddSubImm(val)) {
        use_sub = !is_sub;
        mag = 0ULL - val;
    }

    if (mag <= 0xFFFULL) {
        if (use_sub) {
            ctx.Check(ctx.a.sub(d, a1, mag), "sub imm64");
        } else {
            ctx.Check(ctx.a.add(d, a1, mag), "add imm64");
        }
    } else {
        if (use_sub) {
            ctx.Check(ctx.a.sub(d, a1, mag >> 12, asmjit::arm::lsl(12)), "sub imm64 lsl12");
        } else {
            ctx.Check(ctx.a.add(d, a1, mag >> 12, asmjit::arm::lsl(12)), "add imm64 lsl12");
        }
    }
}

// Emits a 32-bit immediate `add`/`sub` (prior to `sxtw`) using 32-bit modular
// negation so negative RV64 `addiw` immediates fold into `sub w..., #mag`.
void EmitAddSubImm32(EmitCtx& ctx, const asmjit::a64::GpW& d, const asmjit::a64::GpW& a1,
                     bool is_sub, uint64_t val) {
    const uint32_t imm32 = static_cast<uint32_t>(val);
    if (imm32 == 0U) {
        if (d.id() != a1.id()) {
            ctx.Check(ctx.a.mov(d, a1), "mov addsubw_imm0");
        }
        return;
    }

    bool use_sub = is_sub;
    uint32_t mag = imm32;
    if (!IsArm64AddSubImm(imm32)) {
        use_sub = !is_sub;
        mag = static_cast<uint32_t>(0U - imm32);
    }

    if (mag <= 0xFFFU) {
        if (use_sub) {
            ctx.Check(ctx.a.sub(d, a1, mag), "sub imm32");
        } else {
            ctx.Check(ctx.a.add(d, a1, mag), "add imm32");
        }
    } else {
        if (use_sub) {
            ctx.Check(ctx.a.sub(d, a1, mag >> 12, asmjit::arm::lsl(12)), "sub imm32 lsl12");
        } else {
            ctx.Check(ctx.a.add(d, a1, mag >> 12, asmjit::arm::lsl(12)), "add imm32 lsl12");
        }
    }
}

// Emits `cmp reg, #val` (when `val` is encodable, including `0`) or
// `cmn reg, #-val` (for negative encodable values `-4095..-1` or shifted).
void EmitCmpImm64(EmitCtx& ctx, const asmjit::a64::GpX& reg, uint64_t val) {
    if (IsArm64AddSubImm(val)) {
        if (val <= 0xFFFULL) {
            ctx.Check(ctx.a.cmp(reg, val), "cmp imm64");
        } else {
            // `cmp reg, #imm, lsl #12` is architectural alias for `subs xzr, reg, #imm, lsl #12`.
            ctx.Check(ctx.a.subs(asmjit::a64::xzr, reg, val >> 12, asmjit::arm::lsl(12)),
                      "cmp imm64 lsl12");
        }
        return;
    }

    // `val != 0` is guaranteed because `0` passes `IsArm64AddSubImm(0)` above,
    // so `cmn reg, #neg` sets identical N/Z/C/V flags to `cmp reg, #val`.
    const uint64_t neg = 0ULL - val;
    if (neg <= 0xFFFULL) {
        ctx.Check(ctx.a.cmn(reg, neg), "cmn imm64");
    } else {
        // `cmn reg, #imm, lsl #12` is architectural alias for `adds xzr, reg, #imm, lsl #12`.
        ctx.Check(ctx.a.adds(asmjit::a64::xzr, reg, neg >> 12, asmjit::arm::lsl(12)),
                  "cmn imm64 lsl12");
    }
}

// Emits an arbitrary 64-bit constant into `rd` using `movz` + non-zero `movk`.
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

// Parallel-move-safe argument setup for C-ABI helpers (`x0 = x19`, `x1..x4 = args`).
// Resolves arbitrary register permutations/cycles in `x1..x4` via `x16` before
// loading spilled arguments and finally writing `x0 = x19`.
void EmitMoveArgsToCAbi(EmitCtx& ctx, const IrTemp* args, uint8_t argc) {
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
                ctx.Check(ctx.a.mov(asmjit::a64::x(target), asmjit::a64::x(cur_reg[i])),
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
                    ctx.Check(ctx.a.mov(asmjit::a64::x16, asmjit::a64::x(broken_reg)),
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
            ctx.LoadSpill(asmjit::a64::x(1U + i), ctx.regalloc.locations[args[i]].spill_offset);
        }
    }

    // Phase 3: Zero unused argument slots and set `x0 = CpuState*` (`x19`) last
    // so `x0` cannot be clobbered before it is read as an argument source.
    for (uint8_t i = count; i < 4; ++i) {
        ctx.Check(ctx.a.movz(asmjit::a64::x(1U + i), 0), "zero unused c_arg");
    }
    ctx.Check(ctx.a.mov(asmjit::a64::x0, asmjit::a64::x19), "mov x0, x19");
}

// Decrements signed `x20` (`exec_budget`) by `retired` without clamping or
// touching `cpu->instret`. `Arm64Trampoline::Enter` and cold helper syncs fold
// `slice_start_budget - x20` into `cpu->instret` lazily.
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

// Emits a C-ABI `blr` with lazy `instret` + `exec_budget` / `slice_start_budget`
// synced before and after the call, followed by a synchronous `trap_pending` check.
void EmitHelperBlrAndTrapCheck(EmitCtx& ctx, uint64_t fn_addr) {
    ctx.needs_trap_exit = true;
    if (fn_addr == 0) {
        // Guard missing runtime hooks cleanly without jumping to address 0.
        ctx.Check(ctx.a.movz(asmjit::a64::w16, 1), "movz trap_pending");
        ctx.Check(
            ctx.a.strb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kTrapPendingOffset)),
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

    ctx.Check(ctx.a.ldrb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kTrapPendingOffset)),
              "ldrb trap_pending");
    ctx.Check(ctx.a.cbnz(asmjit::a64::w16, ctx.exit_trap_label), "cbnz exit_trap");
}

// Emits the ~7-instruction inline SoftTLB fast path using pinned `x21`
// (`SoftTlbEntry*`, guaranteed non-null by `Arm64Trampoline`) and returns the
// register holding `vaddr` (`x28` if `inst.src1` was spilled, or its reg).
asmjit::a64::GpX EmitSoftTlbFastPath(EmitCtx& ctx, const IrInst& inst, bool is_store,
                                     const asmjit::Label& slow_label) {
    asmjit::a64::Assembler& a = ctx.a;
    const MemWidth width = static_cast<MemWidth>(inst.subop);
    const uint8_t size = MemWidthBytes(width);
    const TempLocation& src1_loc = ctx.regalloc.locations[inst.src1];
    const asmjit::a64::GpX vaddr_reg =
        src1_loc.is_spilled ? asmjit::a64::x28 : asmjit::a64::x(src1_loc.reg);

    if (src1_loc.is_spilled) {
        ctx.LoadSpill(asmjit::a64::x28, src1_loc.spill_offset);
    }

    // Stores redirect to slow path while an LR/SC reservation is active so
    // `invalidate_reservation_for_store` checks physical overlap accurately.
    if (is_store) {
        ctx.Check(
            a.ldrb(asmjit::a64::w16, asmjit::a64::ptr(asmjit::a64::x19, kReservationValidOffset)),
            "ldrb reservation_valid");
        ctx.Check(a.cbnz(asmjit::a64::w16, slow_label), "cbnz reservation_valid");
    }

    // Review Focus #1: reject cross-page unaligned accesses to slow path.
    if (size > 1U) {
        ctx.Check(a.and_(asmjit::a64::x16, vaddr_reg, uint64_t{kPageMask}), "and page_offset");
        ctx.Check(a.cmp(asmjit::a64::x16, static_cast<uint64_t>(kPageSize - size)),
                  "cmp cross_page");
        ctx.Check(a.b_hi(slow_label), "b.hi slow_path");
    }

    // Direct-mapped SoftTLB lookup via pinned `x21`:
    //   `entry = x21 + (((vaddr >> 12) & 1023) << 5)`.
    ctx.Check(a.ubfx(asmjit::a64::x17, vaddr_reg, kPageShift, 10), "ubfx tlb_idx");
    ctx.Check(a.add(asmjit::a64::x16, asmjit::a64::x21, asmjit::a64::x17, asmjit::arm::lsl(5)),
              "add tlb_slot");
    ctx.Check(
        a.ldr(asmjit::a64::x17,
              asmjit::a64::ptr(asmjit::a64::x16, is_store ? kWriteTagOffset : kReadTagOffset)),
        "ldr tlb_tag");
    ctx.Check(a.and_(asmjit::a64::x28, vaddr_reg, ~uint64_t{kPageMask}), "and page_vaddr");
    ctx.Check(a.cmp(asmjit::a64::x17, asmjit::a64::x28), "cmp tlb_tag");
    ctx.Check(a.b_ne(slow_label), "b.ne tlb_miss");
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

    if (src1_loc.is_spilled) {
        // Restore unmasked `vaddr` into `x28` after using `x28` for `page_vaddr`.
        ctx.LoadSpill(asmjit::a64::x28, src1_loc.spill_offset);
    }

    return vaddr_reg;
}

void EmitSignedDivRem(EmitCtx& ctx, const IrInst& inst, bool is_rem, bool is_w) {
    asmjit::a64::Assembler& a = ctx.a;
    const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
    const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
    const asmjit::a64::GpX d = ctx.NonAliasingDst(inst.dst, a1, a2);

    const asmjit::Label not_zero = a.newLabel();
    const asmjit::Label compute = a.newLabel();
    const asmjit::Label done = a.newLabel();

    if (is_w) {
        // Guard `b32 == 0`: `DivW -> -1`, `RemW -> sext32(a32)`.
        ctx.Check(a.cbnz(a2.w(), not_zero), "cbnz w_div");
        if (is_rem) {
            ctx.Check(a.sxtw(d, a1.w()), "sxtw remw_zero");
        } else {
            ctx.Check(a.movn(d, 0), "movn divw_zero");
        }
        ctx.Check(a.b(done), "b done");

        ctx.Check(a.bind(not_zero), "bind not_zero");
        // Guard `a32 == INT32_MIN && b32 == -1`: `DivW -> sext32(INT32_MIN)`, `RemW -> 0`.
        ctx.Check(a.movz(d.w(), 0x8000, 16), "movz INT32_MIN");
        ctx.Check(a.cmp(a1.w(), d.w()), "cmp INT32_MIN");
        ctx.Check(a.b_ne(compute), "b.ne compute");
        ctx.Check(a.cmn(a2.w(), 1), "cmn -1");
        ctx.Check(a.b_ne(compute), "b.ne compute");
        if (is_rem) {
            ctx.Check(a.movz(d, 0), "movz remw_ovf");
        } else {
            ctx.Check(a.sxtw(d, d.w()), "sxtw divw_ovf");
        }
        ctx.Check(a.b(done), "b done");

        ctx.Check(a.bind(compute), "bind compute");
        ctx.Check(a.sdiv(d.w(), a1.w(), a2.w()), "sdiv w");
        if (is_rem) {
            ctx.Check(a.msub(d.w(), d.w(), a2.w(), a1.w()), "msub w");
        }
        ctx.Check(a.sxtw(d, d.w()), "sxtw w_result");
        ctx.Check(a.bind(done), "bind done");
    } else {
        // Guard `b64 == 0`: `Div -> -1`, `Rem -> a`.
        ctx.Check(a.cbnz(a2, not_zero), "cbnz div64");
        if (is_rem) {
            if (d.id() != a1.id()) {
                ctx.Check(a.mov(d, a1), "mov rem_zero");
            }
        } else {
            ctx.Check(a.movn(d, 0), "movn div_zero");
        }
        ctx.Check(a.b(done), "b done");

        ctx.Check(a.bind(not_zero), "bind not_zero");
        // Guard `a64 == INT64_MIN && b64 == -1`: `Div -> INT64_MIN`, `Rem -> 0`.
        ctx.Check(a.movz(d, 0x8000, 48), "movz INT64_MIN");
        ctx.Check(a.cmp(a1, d), "cmp INT64_MIN");
        ctx.Check(a.b_ne(compute), "b.ne compute");
        ctx.Check(a.cmn(a2, 1), "cmn -1");
        if (is_rem) {
            ctx.Check(a.b_ne(compute), "b.ne compute");
            ctx.Check(a.movz(d, 0), "movz rem_ovf");
            ctx.Check(a.b(done), "b done");
        } else {
            ctx.Check(a.b_eq(done), "b.eq div_ovf");
        }

        ctx.Check(a.bind(compute), "bind compute");
        ctx.Check(a.sdiv(d, a1, a2), "sdiv 64");
        if (is_rem) {
            ctx.Check(a.msub(d, d, a2, a1), "msub 64");
        }
        ctx.Check(a.bind(done), "bind done");
    }

    ctx.CommitDst(inst.dst, d);
}

void EmitUnsignedDivRem(EmitCtx& ctx, const IrInst& inst, bool is_rem, bool is_w) {
    asmjit::a64::Assembler& a = ctx.a;
    const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
    const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
    const asmjit::a64::GpX d = ctx.NonAliasingDst(inst.dst, a1, a2);

    const asmjit::Label not_zero = a.newLabel();
    const asmjit::Label done = a.newLabel();

    if (is_w) {
        ctx.Check(a.cbnz(a2.w(), not_zero), "cbnz udivw");
        if (is_rem) {
            ctx.Check(a.sxtw(d, a1.w()), "sxtw remuw_zero");
        } else {
            ctx.Check(a.movn(d, 0), "movn divuw_zero");
        }
        ctx.Check(a.b(done), "b done");

        ctx.Check(a.bind(not_zero), "bind not_zero");
        ctx.Check(a.udiv(d.w(), a1.w(), a2.w()), "udiv w");
        if (is_rem) {
            ctx.Check(a.msub(d.w(), d.w(), a2.w(), a1.w()), "msub uw");
        }
        ctx.Check(a.sxtw(d, d.w()), "sxtw uw_result");
        ctx.Check(a.bind(done), "bind done");
    } else {
        ctx.Check(a.cbnz(a2, not_zero), "cbnz udiv64");
        if (is_rem) {
            if (d.id() != a1.id()) {
                ctx.Check(a.mov(d, a1), "mov remu_zero");
            }
        } else {
            ctx.Check(a.movn(d, 0), "movn divu_zero");
        }
        ctx.Check(a.b(done), "b done");

        ctx.Check(a.bind(not_zero), "bind not_zero");
        ctx.Check(a.udiv(d, a1, a2), "udiv 64");
        if (is_rem) {
            ctx.Check(a.msub(d, d, a2, a1), "msub u64");
        }
        ctx.Check(a.bind(done), "bind done");
    }

    ctx.CommitDst(inst.dst, d);
}

void EmitInst(EmitCtx& ctx, size_t idx) {
    asmjit::a64::Assembler& a = ctx.a;
    const IrInst& inst = ctx.block.insts[idx];
    const FoldSlot fold = ctx.folding.fold_slot[idx];
    ctx.Check(a.bind(ctx.inst_labels[idx]), "bind inst_label");

    // Any incoming branch target merges control flow from another path whose
    // NZCV flags may differ, so conservatively invalidate `live_nzcv`.
    if (ctx.folding.is_branch_target[idx] != 0U) {
        ctx.live_nzcv.Clear();
    }

    // Helper for flag-preserving ops: keep `live_nzcv` intact unless this
    // instruction overwrites the temp currently associated with NZCV.
    auto clear_nzcv_if_redefined = [&](IrTemp dst) {
        if (dst != kInvalidTemp && dst == ctx.live_nzcv.temp) {
            ctx.live_nzcv.Clear();
        }
    };

    switch (inst.op) {
        case IrOp::CONST_I64: {
            // Constants whose uses are all folded into immediate operands are
            // skipped completely (zero machine instructions, zero registers).
            if (ctx.folding.elided_temps[inst.dst] != 0U) {
                return;
            }
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
            EmitMovU64(ctx, d, inst.imm);
            ctx.CommitDst(inst.dst, d);
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::MOV: {
            const TempLocation& dst_loc = ctx.regalloc.locations[inst.dst];
            const TempLocation& src_loc = ctx.regalloc.locations[inst.src1];
            if (!dst_loc.is_spilled && !src_loc.is_spilled) {
                if (dst_loc.reg != src_loc.reg) {
                    ctx.Check(a.mov(asmjit::a64::x(dst_loc.reg), asmjit::a64::x(src_loc.reg)),
                              "mov");
                }
            } else if (!dst_loc.is_spilled && src_loc.is_spilled) {
                ctx.LoadSpill(asmjit::a64::x(dst_loc.reg), src_loc.spill_offset);
            } else if (dst_loc.is_spilled && !src_loc.is_spilled) {
                ctx.StoreSpill(asmjit::a64::x(src_loc.reg), dst_loc.spill_offset);
            } else {
                ctx.LoadSpill(asmjit::a64::x16, src_loc.spill_offset);
                ctx.StoreSpill(asmjit::a64::x16, dst_loc.spill_offset);
            }
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::READ_GPR: {
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
            if (inst.subop == 0) {
                ctx.Check(a.movz(d, 0), "movz read_x0");
            } else {
                ctx.Check(a.ldr(d, asmjit::a64::ptr(asmjit::a64::x19,
                                                    static_cast<int32_t>(inst.subop) * 8)),
                          "ldr gpr");
            }
            ctx.CommitDst(inst.dst, d);
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::WRITE_GPR: {
            if (inst.subop == 0) {
                return;
            }
            const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
            ctx.Check(
                a.str(s, asmjit::a64::ptr(asmjit::a64::x19, static_cast<int32_t>(inst.subop) * 8)),
                "str gpr");
            return;
        }

        case IrOp::READ_FPR: {
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
            ctx.Check(a.ldr(d, asmjit::a64::ptr(asmjit::a64::x19,
                                                kFprOffset + static_cast<int32_t>(inst.subop) * 8)),
                      "ldr fpr");
            ctx.CommitDst(inst.dst, d);
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::WRITE_FPR: {
            // Unlike `WRITE_GPR`, `f0` is a normal read-write FP register; `str`
            // also preserves live ARM64 NZCV flags just like `WRITE_GPR`.
            const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
            ctx.Check(a.str(s, asmjit::a64::ptr(asmjit::a64::x19,
                                                kFprOffset + static_cast<int32_t>(inst.subop) * 8)),
                      "str fpr");
            return;
        }

        case IrOp::ADD:
        case IrOp::SUB:
        case IrOp::MUL:
        case IrOp::MUL_H:
        case IrOp::MUL_HU:
        case IrOp::AND:
        case IrOp::OR:
        case IrOp::XOR:
        case IrOp::SHL:
        case IrOp::SHR_U:
        case IrOp::SHR_S: {
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);

            if (fold != FoldSlot::NONE) {
                const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
                const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
                const uint64_t imm_val = ctx.folding.const_val[imm_temp];
                const asmjit::a64::GpX a1 = ctx.ReadTemp(var_temp, asmjit::a64::x16);

                switch (inst.op) {
                    case IrOp::ADD:
                        EmitAddSubImm64(ctx, d, a1, /*is_sub=*/false, imm_val);
                        break;
                    case IrOp::SUB:
                        EmitAddSubImm64(ctx, d, a1, /*is_sub=*/true, imm_val);
                        break;
                    case IrOp::AND:
                        ctx.Check(a.and_(d, a1, imm_val), "and imm");
                        break;
                    case IrOp::OR:
                        ctx.Check(a.orr(d, a1, imm_val), "orr imm");
                        break;
                    case IrOp::XOR:
                        ctx.Check(a.eor(d, a1, imm_val), "eor imm");
                        break;
                    case IrOp::SHL:
                    case IrOp::SHR_U:
                    case IrOp::SHR_S: {
                        const uint32_t shamt = static_cast<uint32_t>(imm_val & 63ULL);
                        if (shamt == 0U) {
                            if (d.id() != a1.id()) {
                                ctx.Check(a.mov(d, a1), "mov shift0");
                            }
                        } else if (inst.op == IrOp::SHL) {
                            ctx.Check(a.lsl(d, a1, shamt), "lsl imm");
                        } else if (inst.op == IrOp::SHR_U) {
                            ctx.Check(a.lsr(d, a1, shamt), "lsr imm");
                        } else {
                            ctx.Check(a.asr(d, a1, shamt), "asr imm");
                        }
                        break;
                    }
                    default:
                        break;
                }
                ctx.CommitDst(inst.dst, d);
                clear_nzcv_if_redefined(inst.dst);
                return;
            }

            const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
            switch (inst.op) {
                case IrOp::ADD:
                    ctx.Check(a.add(d, a1, a2), "add");
                    break;
                case IrOp::SUB:
                    ctx.Check(a.sub(d, a1, a2), "sub");
                    break;
                case IrOp::MUL:
                    ctx.Check(a.mul(d, a1, a2), "mul");
                    break;
                case IrOp::MUL_H:
                    ctx.Check(a.smulh(d, a1, a2), "smulh");
                    break;
                case IrOp::MUL_HU:
                    ctx.Check(a.umulh(d, a1, a2), "umulh");
                    break;
                case IrOp::AND:
                    ctx.Check(a.and_(d, a1, a2), "and");
                    break;
                case IrOp::OR:
                    ctx.Check(a.orr(d, a1, a2), "orr");
                    break;
                case IrOp::XOR:
                    ctx.Check(a.eor(d, a1, a2), "eor");
                    break;
                case IrOp::SHL:
                    ctx.Check(a.lsl(d, a1, a2), "lsl");
                    break;
                case IrOp::SHR_U:
                    ctx.Check(a.lsr(d, a1, a2), "lsr");
                    break;
                case IrOp::SHR_S:
                    ctx.Check(a.asr(d, a1, a2), "asr");
                    break;
                default:
                    break;
            }
            ctx.CommitDst(inst.dst, d);
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::MUL_HSU: {
            // `high64(int64(a) * uint64(b)) == umulh(a, b) - ((int64(a) < 0) ? b : 0)`.
            const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);
            ctx.Check(a.umulh(asmjit::a64::x28, a1, a2), "umulh mulhsu");
            ctx.Check(a.asr(asmjit::a64::x16, a1, 63), "asr sign_mask");
            ctx.Check(a.and_(asmjit::a64::x16, asmjit::a64::x16, a2), "and sign_corr");
            ctx.Check(a.sub(d, asmjit::a64::x28, asmjit::a64::x16), "sub mulhsu");
            ctx.CommitDst(inst.dst, d);
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::DIV:
            EmitSignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/false);
            ctx.live_nzcv.Clear();
            return;
        case IrOp::REM:
            EmitSignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/false);
            ctx.live_nzcv.Clear();
            return;
        case IrOp::DIV_W:
            EmitSignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/true);
            ctx.live_nzcv.Clear();
            return;
        case IrOp::REM_W:
            EmitSignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/true);
            ctx.live_nzcv.Clear();
            return;
        case IrOp::DIV_U:
            EmitUnsignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/false);
            ctx.live_nzcv.Clear();
            return;
        case IrOp::REM_U:
            EmitUnsignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/false);
            ctx.live_nzcv.Clear();
            return;
        case IrOp::DIV_UW:
            EmitUnsignedDivRem(ctx, inst, /*is_rem=*/false, /*is_w=*/true);
            ctx.live_nzcv.Clear();
            return;
        case IrOp::REM_UW:
            EmitUnsignedDivRem(ctx, inst, /*is_rem=*/true, /*is_w=*/true);
            ctx.live_nzcv.Clear();
            return;

        case IrOp::ADD_W:
        case IrOp::SUB_W:
        case IrOp::MUL_W:
        case IrOp::SHL_W:
        case IrOp::SHR_UW:
        case IrOp::SHR_SW: {
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);

            if (fold != FoldSlot::NONE) {
                const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
                const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
                const uint64_t imm_val = ctx.folding.const_val[imm_temp];
                const asmjit::a64::GpX a1 = ctx.ReadTemp(var_temp, asmjit::a64::x16);

                switch (inst.op) {
                    case IrOp::ADD_W:
                        EmitAddSubImm32(ctx, d.w(), a1.w(), /*is_sub=*/false, imm_val);
                        ctx.Check(a.sxtw(d, d.w()), "sxtw");
                        break;
                    case IrOp::SUB_W:
                        EmitAddSubImm32(ctx, d.w(), a1.w(), /*is_sub=*/true, imm_val);
                        ctx.Check(a.sxtw(d, d.w()), "sxtw");
                        break;
                    case IrOp::SHL_W:
                    case IrOp::SHR_UW:
                    case IrOp::SHR_SW: {
                        const uint32_t shamt = static_cast<uint32_t>(imm_val & 31ULL);
                        if (shamt == 0U) {
                            ctx.Check(a.sxtw(d, a1.w()), "sxtw shiftw0");
                        } else {
                            if (inst.op == IrOp::SHL_W) {
                                ctx.Check(a.lsl(d.w(), a1.w(), shamt), "lslw imm");
                            } else if (inst.op == IrOp::SHR_UW) {
                                ctx.Check(a.lsr(d.w(), a1.w(), shamt), "lsrw imm");
                            } else {
                                ctx.Check(a.asr(d.w(), a1.w(), shamt), "asrw imm");
                            }
                            ctx.Check(a.sxtw(d, d.w()), "sxtw");
                        }
                        break;
                    }
                    default:
                        break;
                }
                ctx.CommitDst(inst.dst, d);
                clear_nzcv_if_redefined(inst.dst);
                return;
            }

            const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
            switch (inst.op) {
                case IrOp::ADD_W:
                    ctx.Check(a.add(d.w(), a1.w(), a2.w()), "addw");
                    break;
                case IrOp::SUB_W:
                    ctx.Check(a.sub(d.w(), a1.w(), a2.w()), "subw");
                    break;
                case IrOp::MUL_W:
                    ctx.Check(a.mul(d.w(), a1.w(), a2.w()), "mulw");
                    break;
                case IrOp::SHL_W:
                    ctx.Check(a.lsl(d.w(), a1.w(), a2.w()), "lslw");
                    break;
                case IrOp::SHR_UW:
                    ctx.Check(a.lsr(d.w(), a1.w(), a2.w()), "lsrw");
                    break;
                case IrOp::SHR_SW:
                    ctx.Check(a.asr(d.w(), a1.w(), a2.w()), "asrw");
                    break;
                default:
                    break;
            }
            ctx.Check(a.sxtw(d, d.w()), "sxtw");
            ctx.CommitDst(inst.dst, d);
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::SEXT32: {
            const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
            ctx.Check(a.sxtw(d, s.w()), "sxtw");
            ctx.CommitDst(inst.dst, d);
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::ZEXT32: {
            const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
            ctx.Check(a.mov(d.w(), s.w()), "zext32");
            ctx.CommitDst(inst.dst, d);
            clear_nzcv_if_redefined(inst.dst);
            return;
        }

        case IrOp::SET_COND: {
            const CondCode cc = static_cast<CondCode>(inst.subop);
            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);
            asmjit::arm::CondCode arm_cc = ToArmCc(ctx, cc);

            if (fold == FoldSlot::SRC2) {
                const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
                EmitCmpImm64(ctx, a1, ctx.folding.const_val[inst.src2]);
            } else if (fold == FoldSlot::SRC1) {
                const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x16);
                EmitCmpImm64(ctx, a2, ctx.folding.const_val[inst.src1]);
                arm_cc = SwapArmCc(ctx, cc);
            } else {
                const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
                const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
                ctx.Check(a.cmp(a1, a2), "cmp set_cond");
            }

            ctx.Check(a.cset(d, arm_cc), "cset");
            ctx.CommitDst(inst.dst, d);
            // Record the live NZCV flags so a following `BRANCH_COND(EQ/NE, dst, 0)`
            // across flag-preserving `WRITE_GPR` can branch directly on `arm_cc`.
            ctx.live_nzcv = LiveNzcv{inst.dst, arm_cc};
            return;
        }

        case IrOp::GUEST_LOAD: {
            ctx.live_nzcv.Clear();
            const asmjit::Label slow_label = a.newLabel();
            const asmjit::Label resume_label = a.newLabel();
            const asmjit::a64::GpX vaddr_reg =
                EmitSoftTlbFastPath(ctx, inst, /*is_store=*/false, slow_label);

            const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
            const asmjit::a64::Mem mem = asmjit::a64::ptr(vaddr_reg, asmjit::a64::x17);
            switch (static_cast<MemWidth>(inst.subop)) {
                case MemWidth::I8:
                    ctx.Check(a.ldrsb(d, mem), "ldrsb");
                    break;
                case MemWidth::U8:
                    ctx.Check(a.ldrb(d.w(), mem), "ldrb");
                    break;
                case MemWidth::I16:
                    ctx.Check(a.ldrsh(d, mem), "ldrsh");
                    break;
                case MemWidth::U16:
                    ctx.Check(a.ldrh(d.w(), mem), "ldrh");
                    break;
                case MemWidth::I32:
                    ctx.Check(a.ldrsw(d, mem), "ldrsw");
                    break;
                case MemWidth::U32:
                    ctx.Check(a.ldr(d.w(), mem), "ldr w");
                    break;
                case MemWidth::U64:
                    ctx.Check(a.ldr(d, mem), "ldr x");
                    break;
            }
            ctx.CommitDst(inst.dst, d);
            ctx.Check(a.bind(resume_label), "bind load_resume");
            ctx.mem_slow_stubs.push_back(MemSlowStub{inst, slow_label, resume_label});
            return;
        }

        case IrOp::GUEST_STORE: {
            ctx.live_nzcv.Clear();
            const asmjit::Label slow_label = a.newLabel();
            const asmjit::Label resume_label = a.newLabel();
            const asmjit::a64::GpX vaddr_reg =
                EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label);

            const asmjit::a64::GpX val_reg = ctx.ReadTemp(inst.src2, asmjit::a64::x16);
            const asmjit::a64::Mem mem = asmjit::a64::ptr(vaddr_reg, asmjit::a64::x17);
            switch (static_cast<MemWidth>(inst.subop)) {
                case MemWidth::I8:
                case MemWidth::U8:
                    ctx.Check(a.strb(val_reg.w(), mem), "strb");
                    break;
                case MemWidth::I16:
                case MemWidth::U16:
                    ctx.Check(a.strh(val_reg.w(), mem), "strh");
                    break;
                case MemWidth::I32:
                case MemWidth::U32:
                    ctx.Check(a.str(val_reg.w(), mem), "str w");
                    break;
                case MemWidth::U64:
                    ctx.Check(a.str(val_reg, mem), "str x");
                    break;
            }
            ctx.Check(a.bind(resume_label), "bind store_resume");
            ctx.mem_slow_stubs.push_back(MemSlowStub{inst, slow_label, resume_label});
            return;
        }

        case IrOp::BRANCH_COND: {
            const CondCode cc = static_cast<CondCode>(inst.subop);
            const asmjit::Label target_label = ctx.inst_labels[static_cast<size_t>(inst.imm)];

            if (fold != FoldSlot::NONE) {
                const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
                const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
                const uint64_t imm_val = ctx.folding.const_val[imm_temp];

                // Fast path 1: `EQ`/`NE` against `0` can directly reuse live NZCV
                // flags from an earlier `SET_COND` (zero `cmp`, zero `cbz`/`cbnz`),
                // or otherwise emit a single-instruction `cbz`/`cbnz`.
                if (imm_val == 0ULL && (cc == CondCode::EQ || cc == CondCode::NE)) {
                    if (ctx.live_nzcv.temp != kInvalidTemp && ctx.live_nzcv.temp == var_temp) {
                        const asmjit::arm::CondCode br_cc = (cc == CondCode::NE)
                                                                ? ctx.live_nzcv.arm_cc
                                                                : InvertArmCc(ctx.live_nzcv.arm_cc);
                        ctx.Check(a.b(br_cc, target_label), "b.cc live_nzcv");
                        ctx.live_nzcv.Clear();
                        return;
                    }

                    const asmjit::a64::GpX reg = ctx.ReadTemp(var_temp, asmjit::a64::x16);
                    if (cc == CondCode::EQ) {
                        ctx.Check(a.cbz(reg, target_label), "cbz br_cond");
                    } else {
                        ctx.Check(a.cbnz(reg, target_label), "cbnz br_cond");
                    }
                    ctx.live_nzcv.Clear();
                    return;
                }

                // Fast path 2: immediate `cmp`/`cmn` + `b.<cc>`.
                const asmjit::a64::GpX reg = ctx.ReadTemp(var_temp, asmjit::a64::x16);
                EmitCmpImm64(ctx, reg, imm_val);
                const asmjit::arm::CondCode arm_cc =
                    (fold == FoldSlot::SRC2) ? ToArmCc(ctx, cc) : SwapArmCc(ctx, cc);
                ctx.Check(a.b(arm_cc, target_label), "b.cc imm");
                ctx.live_nzcv.Clear();
                return;
            }

            const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
            const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
            ctx.Check(a.cmp(a1, a2), "cmp br_cond");
            ctx.Check(a.b(ToArmCc(ctx, cc), target_label), "b.cc");
            ctx.live_nzcv.Clear();
            return;
        }

        case IrOp::EXIT_DIRECT: {
            ctx.live_nzcv.Clear();
            const uint8_t slot = inst.subop;
            EmitConsumeBudget(ctx, inst.insns_so_far);
            ctx.direct_slot_used[slot] = true;
            ctx.direct_exit_targets[slot] = inst.imm;
            // Single patchable 32-bit `B` instruction overwritten in place by
            // `PatchDirectJump` during direct block chaining.
            ctx.Check(a.bind(ctx.direct_patch_labels[slot]), "bind direct_patch");
            ctx.Check(a.b(ctx.direct_stub_labels[slot]), "b direct_stub");
            return;
        }

        case IrOp::EXIT_INDIRECT: {
            ctx.live_nzcv.Clear();
            ctx.needs_indirect_exit = true;
            const asmjit::a64::GpX target = ctx.ReadTemp(inst.src1, asmjit::a64::x0);
            if (target.id() != asmjit::a64::x0.id()) {
                ctx.Check(a.mov(asmjit::a64::x0, target), "mov indirect target");
            }

            // Decrement signed `exec_budget` (`x20`) and check `x20 <= 0` BEFORE
            // probing `JumpCache` so budget exhaustion and serializing helpers
            // (`mret`/`sret`/`sfence.vma`/`fence.i`/`wfi`/CSR write setting
            // `exec_budget = 0`) always return directly to the C++ dispatcher.
            // `pc`/`next_pc` stores are deferred into `indirect_exit_common` so
            // `JumpCache` hits execute zero `CpuState` memory writes!
            if (inst.insns_so_far > 0U) {
                EmitConsumeBudget(ctx, inst.insns_so_far);
                ctx.Check(a.b_le(ctx.exit_indirect_budget_label), "b.le indirect budget");
            } else {
                ctx.Check(a.cmp(asmjit::a64::x20, 0), "cmp indirect budget");
                ctx.Check(a.b_le(ctx.exit_indirect_budget_label), "b.le indirect budget");
            }

            // Inline 2048-entry direct-mapped `JumpCache` probe:
            //   slot = jump_cache_ptr + (((next_pc >> 1) & 0x7FF) << 4)
            //   ldp {entry.vaddr, entry.tb_entry}, [slot]
            ctx.Check(
                a.ldr(asmjit::a64::x16, asmjit::a64::ptr(asmjit::a64::x19, kJumpCachePtrOffset)),
                "ldr jump_cache_ptr");
            ctx.Check(a.cbz(asmjit::a64::x16, ctx.exit_indirect_miss_label), "cbz jump_cache_ptr");
            ctx.Check(a.ubfx(asmjit::a64::x17, asmjit::a64::x0, 1, 11), "ubfx jump_cache_idx");
            ctx.Check(
                a.add(asmjit::a64::x16, asmjit::a64::x16, asmjit::a64::x17, asmjit::arm::lsl(4)),
                "add jump_cache_slot");
            ctx.Check(a.ldp(asmjit::a64::x17, asmjit::a64::x28, asmjit::a64::ptr(asmjit::a64::x16)),
                      "ldp jump_cache_entry");
            ctx.Check(a.cmp(asmjit::a64::x17, asmjit::a64::x0), "cmp jump_cache_vaddr");
            ctx.Check(a.b_ne(ctx.exit_indirect_miss_label), "b.ne jump_cache_miss");
            ctx.Check(a.cbz(asmjit::a64::x28, ctx.exit_indirect_miss_label), "cbz jump_cache_tb");

            // JumpCache hit: optionally increment inline counter and tail-jump directly.
            if (ctx.enable_inline_stats) {
                ctx.Check(a.ldr(asmjit::a64::x17,
                                asmjit::a64::ptr(asmjit::a64::x19, kIndirectCacheHitsOffset)),
                          "ldr indirect_cache_hits");
                ctx.Check(a.add(asmjit::a64::x17, asmjit::a64::x17, 1), "add indirect_cache_hits");
                ctx.Check(a.str(asmjit::a64::x17,
                                asmjit::a64::ptr(asmjit::a64::x19, kIndirectCacheHitsOffset)),
                          "str indirect_cache_hits");
            }
            ctx.Check(a.br(asmjit::a64::x28), "br jump_cache_tb");
            return;
        }

        case IrOp::CALL_HELPER: {
            ctx.live_nzcv.Clear();
            EmitMoveArgsToCAbi(ctx, inst.helper_args, inst.helper_argc);
            EmitHelperBlrAndTrapCheck(ctx, inst.imm);
            if (inst.dst != kInvalidTemp) {
                ctx.CommitDst(inst.dst, asmjit::a64::x0);
            }
            return;
        }
    }
}

void EmitOutOfLineStubs(EmitCtx& ctx) {
    asmjit::a64::Assembler& a = ctx.a;

    // 1. Out-of-line SoftTLB miss / cross-page slow-path stubs.
    for (const MemSlowStub& stub : ctx.mem_slow_stubs) {
        ctx.Check(a.bind(stub.slow_label), "bind mem_slow");
        const IrInst& inst = stub.inst;
        const MemWidth width = static_cast<MemWidth>(inst.subop);
        const uint64_t packed_arg = PackMemArg(width, inst.insns_so_far);

        if (inst.op == IrOp::GUEST_LOAD) {
            const IrTemp args[1] = {inst.src1};
            EmitMoveArgsToCAbi(ctx, args, 1);
            EmitMovU64(ctx, asmjit::a64::x2, packed_arg);
            EmitMovU64(ctx, asmjit::a64::x3, inst.guest_pc);
            ctx.Check(a.movz(asmjit::a64::x4, 0), "movz load_slow a3");
            EmitHelperBlrAndTrapCheck(ctx, reinterpret_cast<uint64_t>(ctx.helpers.load_slow));
            ctx.CommitDst(inst.dst, asmjit::a64::x0);
        } else {
            const IrTemp args[2] = {inst.src1, inst.src2};
            EmitMoveArgsToCAbi(ctx, args, 2);
            EmitMovU64(ctx, asmjit::a64::x3, packed_arg);
            EmitMovU64(ctx, asmjit::a64::x4, inst.guest_pc);
            EmitHelperBlrAndTrapCheck(ctx, reinterpret_cast<uint64_t>(ctx.helpers.store_slow));
        }

        ctx.Check(a.b(stub.resume_label), "b mem_resume");
    }

    // 2. Unchained direct exit stubs (recording `exit_slot_addr` via PC-relative `adr`).
    for (uint8_t slot = 0; slot < 2; ++slot) {
        if (!ctx.direct_slot_used[slot]) {
            continue;
        }
        ctx.Check(a.bind(ctx.direct_stub_labels[slot]), "bind direct_stub");
        EmitMovU64(ctx, asmjit::a64::x16, ctx.direct_exit_targets[slot]);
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
    EmitMovU64(ctx, asmjit::a64::x16, ctx.block.start_pc);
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

    // 5. Synchronous mid-TB trap exit stub (`raise_trap` already updated `pc` & `instret`).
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

    // 6. Shared tail jump to `Arm64Trampoline::exit_epilogue_addr()`.
    ctx.Check(a.bind(ctx.exit_epilogue_stub_label), "bind exit_epilogue_stub");
    EmitMovU64(ctx, asmjit::a64::x16, reinterpret_cast<uint64_t>(ctx.exit_epilogue_addr));
    ctx.Check(a.br(asmjit::a64::x16), "br exit_epilogue");
}

}  // namespace

Arm64Backend::Arm64Backend(const Arm64Trampoline& trampoline, const RuntimeHelperTable& helpers,
                           Arm64BackendConfig cfg)
    : trampoline_(trampoline), helpers_(helpers), cfg_(cfg) {}

Result<CompiledTb> Arm64Backend::Compile(const IrBlock& block, CodeCache& cache) {
    std::string verify_err;
    if (!VerifyIr(block, &verify_err)) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "Arm64Backend::Compile: invalid IrBlock: " + verify_err);
    }
    if (trampoline_.ExitEpilogueAddr() == nullptr) {
        return Status::Error(ErrorCode::JIT_ERROR,
                             "Arm64Backend::Compile: trampoline exit epilogue is null");
    }

    const Arm64FoldingPlan folding = AnalyzeArm64Folding(block);
    const RegAllocResult regalloc =
        AllocateRegisters(block, MakeArm64TargetRegInfo(), &folding.elided_temps);
    if (regalloc.spill_bytes_needed > Arm64Trampoline::kSpillFrameBytes) {
        return Status::Errorf(
            ErrorCode::JIT_ERROR,
            "Arm64Backend::Compile: spill bytes ({}) exceed Arm64Trampoline::kSpillFrameBytes",
            regalloc.spill_bytes_needed);
    }

    asmjit::CodeHolder code;
    if (const asmjit::Error init_err = code.init(asmjit::Environment::host());
        init_err != asmjit::kErrorOk) {
        return MakeAsmError(init_err, "CodeHolder::init");
    }
    asmjit::a64::Assembler a(&code);

    EmitCtx ctx(a, block, folding, regalloc, helpers_, trampoline_.ExitEpilogueAddr(),
                cfg_.enable_inline_stats);

    // TB Entry Budget Check: if signed `exec_budget` (`x20`) is `<= 0`
    // (including negative overshoot from a chained predecessor TB), exit
    // immediately at `block.start_pc` before executing any instruction.
    ctx.Check(a.cmp(asmjit::a64::x20, 0), "cmp entry budget");
    ctx.Check(a.b_le(ctx.exit_budget_label), "b.le entry budget");

    for (size_t i = 0; i < block.insts.size() && ctx.Ok(); ++i) {
        EmitInst(ctx, i);
    }
    if (ctx.Ok()) {
        EmitOutOfLineStubs(ctx);
    }
    if (!ctx.Ok()) {
        return ctx.error;
    }

    ctx.Check(code.flatten(), "CodeHolder::flatten");
    ctx.Check(code.resolveUnresolvedLinks(), "CodeHolder::resolveUnresolvedLinks");
    if (!ctx.Ok()) {
        return ctx.error;
    }

    const size_t code_size = code.codeSize();
    if (code_size == 0) {
        return Status::Error(ErrorCode::JIT_ERROR,
                             "Arm64Backend::Compile: empty generated machine code");
    }

    // All internal branches and `adr` references are PC-relative; external targets
    // use explicit 64-bit `movz`/`movk` sequences, so relocating to 0 yields
    // position-independent code bytes ready for `CodeCache::emit`.
    ctx.Check(code.relocateToBase(0), "CodeHolder::relocateToBase");
    if (!ctx.Ok()) {
        return ctx.error;
    }

    std::vector<uint8_t> buf(code_size);
    ctx.Check(code.copyFlattenedData(buf.data(), code_size), "CodeHolder::copyFlattenedData");
    if (!ctx.Ok()) {
        return ctx.error;
    }

    uint8_t* const entry = cache.Emit(buf.data(), code_size, 16);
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

Status Arm64Backend::PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry) {
    if (patch_addr == nullptr || target_entry == nullptr) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "Arm64Backend::PatchDirectJump: addresses must not be null");
    }

    const uintptr_t src = reinterpret_cast<uintptr_t>(patch_addr);
    const uintptr_t dst = reinterpret_cast<uintptr_t>(target_entry);
    if ((src % 4U) != 0U || (dst % 4U) != 0U) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "Arm64Backend::PatchDirectJump: addresses must be 4-byte aligned");
    }

    const int64_t delta =
        (dst >= src) ? static_cast<int64_t>(dst - src) : -static_cast<int64_t>(src - dst);
    constexpr int64_t kMinBranchDisp = -(int64_t{1} << 27);
    constexpr int64_t kMaxBranchDisp = (int64_t{1} << 27) - 4;
    if (delta < kMinBranchDisp || delta > kMaxBranchDisp) {
        return Status::Error(
            ErrorCode::OUT_OF_RANGE,
            "Arm64Backend::PatchDirectJump: target exceeds +-128 MiB ARM64 B range");
    }

    // ARM64 unconditional `B #imm26`: opcode `000101` at [31:26] + signed word offset.
    const uint32_t imm26 = static_cast<uint32_t>(delta >> 2) & 0x03FFFFFFU;
    const uint32_t insn = 0x14000000U | imm26;
    return cache.PatchU32(patch_addr, insn);
}

}  // namespace prism
