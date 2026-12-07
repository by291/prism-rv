#pragma once

// =============================================================================
// jit/x86_64/x86_64_emitter.hpp — Internal Shared Types for `X86_64Backend`
// =============================================================================
//
// Backend-private header shared exclusively among the four `X86_64Backend`
// compilation units (`x86_64_folding.cpp`, `x86_64_lower.cpp`,
// `x86_64_stubs.cpp`, `x86_64_backend.cpp`):
//   - Verified `CpuState`, `SoftTlbEntry`, and `JumpCacheEntry` byte offsets.
//   - `X86_64FoldingPlan`, `LiveFlags`, `MemSlowStub`, and per-TB `EmitCtx`.
//   - Internal folding, lowering, and stub-emission helper declarations.
//
// Register & Stack Convention (coordinated with `X86_64Trampoline`):
//   rax(0), rcx(1), rdx(2), rsi(6), rdi(7), r8(8), r9(9)
//              : Caller-saved allocatable pool (`TargetRegInfo::caller_saved`)
//   rbx(3), r15(15)
//              : Callee-saved allocatable pool (`TargetRegInfo::callee_saved`)
//   r10(10), r11(11)
//              : Backend intra-instruction scratch registers (never allocated)
//   r12(12)    : Fixed `CpuState*` base pointer (`gpr[32]` sits at `[r12 + 0]`)
//   r13(13)    : Fixed signed remaining `exec_budget` counter (`int64_t`)
//   r14(14)    : Fixed non-null `SoftTlbEntry*` table pointer
//   rbp(5)     : Frame pointer anchored to `{saved_rbp}` (`rbp % 16 == 0`)
//   [rsp + 0 .. rsp + spill - 8] : 16-byte-aligned spill slots (default 512 B
//                                  frame, or `rbp`-anchored dynamic <= 32 KiB)
//   [rsp + spill .. rsp + spill + save - 8] : Cold `MemSlowStub` live
//                                             `caller_saved` save area
// =============================================================================

#include <asmjit/x86.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/runtime_helpers.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_op.hpp"
#include "jit/jit_backend.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/tb_cache.hpp"
#include "jit/x86_64/trampoline.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism::x86_64_detail {

// Verified byte offsets into `CpuState` for single-instruction `[r12 + off]` access.
inline constexpr int32_t kPcOffset = static_cast<int32_t>(offsetof(CpuState, pc));
inline constexpr int32_t kExecBudgetOffset = static_cast<int32_t>(offsetof(CpuState, exec_budget));
inline constexpr int32_t kSliceStartBudgetOffset =
    static_cast<int32_t>(offsetof(CpuState, slice_start_budget));
inline constexpr int32_t kInstretOffset = static_cast<int32_t>(offsetof(CpuState, instret));
inline constexpr int32_t kReservationValidOffset =
    static_cast<int32_t>(offsetof(CpuState, reservation_valid));
inline constexpr int32_t kTrapPendingOffset =
    static_cast<int32_t>(offsetof(CpuState, trap_pending));
inline constexpr int32_t kTlbPtrOffset = static_cast<int32_t>(offsetof(CpuState, tlb_ptr));
inline constexpr int32_t kJumpCachePtrOffset =
    static_cast<int32_t>(offsetof(CpuState, jump_cache_ptr));
inline constexpr int32_t kExitReasonOffset = static_cast<int32_t>(offsetof(CpuState, exit_reason));
inline constexpr int32_t kExitSlotAddrOffset =
    static_cast<int32_t>(offsetof(CpuState, exit_slot_addr));
inline constexpr int32_t kNextPcOffset = static_cast<int32_t>(offsetof(CpuState, next_pc));
inline constexpr int32_t kPcPageBaseOffset = static_cast<int32_t>(offsetof(CpuState, pc_page_base));
inline constexpr int32_t kTlbHitsOffset = static_cast<int32_t>(offsetof(CpuState, tlb_hits));
inline constexpr int32_t kIndirectCacheHitsOffset =
    static_cast<int32_t>(offsetof(CpuState, indirect_cache_hits));
inline constexpr int32_t kFprOffset = static_cast<int32_t>(offsetof(CpuState, fpr));

// Verified byte offsets into 32-byte `SoftTlbEntry`.
inline constexpr int32_t kReadTagOffset = static_cast<int32_t>(offsetof(SoftTlbEntry, read_tag));
inline constexpr int32_t kWriteTagOffset = static_cast<int32_t>(offsetof(SoftTlbEntry, write_tag));
inline constexpr int32_t kHostAddendOffset =
    static_cast<int32_t>(offsetof(SoftTlbEntry, host_addend));

static_assert(
    sizeof(SoftTlbEntry) == 32 && SoftTlb::kSize == 1024,
    "SoftTLB fast path assumes 1024 entries of 32 bytes each (shr 12 + and 0x3FF + shl 5)");
static_assert(
    sizeof(JumpCacheEntry) == 16 && kJumpCacheSize == 2048,
    "JumpCache fast path assumes 2048 entries of 16 bytes each (shr 1 + and 0x7FF + shl 4)");
static_assert(offsetof(JumpCacheEntry, vaddr) == 0 && offsetof(JumpCacheEntry, tb_entry) == 8,
              "JumpCache fast path assumes vaddr at +0 and tb_entry at +8");
static_assert(offsetof(CpuState, gpr) == 0, "CpuState::gpr must start at offset 0");

// x86_64 physical register encodings matching `MakeX86_64TargetRegInfo()`.
inline constexpr PhysReg kRaxId = 0;
inline constexpr PhysReg kRcxId = 1;
inline constexpr PhysReg kRdxId = 2;

inline Status MakeAsmError(asmjit::Error err, const char* step) {
  return Status::Errorf(ErrorCode::JIT_ERROR, "X86_64Backend: AsmJit error at {} ({})", step,
                        asmjit::DebugUtils::errorAsString(err));
}

// Which operand slot (if any) of an IR instruction is folded into an inline
// x86_64 signed-imm32 / shift-imm8 operand instead of materializing `CONST_I64`.
enum class FoldSlot : uint8_t {
  NONE = 0,  // Neither operand is folded; emit register-register form.
  SRC1 = 1,  // `inst.src1` is folded as an immediate (commutative ops / swapped cmp).
  SRC2 = 2,  // `inst.src2` is folded as an immediate.
};

// Descriptor for an adjacent `ADD(SHL(x, 1..3), y)` fused into a single x86_64
// `lea d, [base + scaled * (1 << shift)]` instruction.
struct ShiftedAddFusion {
  IrTemp base = kInvalidTemp;
  IrTemp scaled = kInvalidTemp;
  uint8_t shift = 0;  // `1..3` when active; `0` when unused.
};

// Runtime-probed optional x86_64 Bitmanip host CPU capabilities.
struct X86_64BitmanipCaps {
  bool has_bmi1 = false;
  bool has_lzcnt = false;
  bool has_popcnt = false;
  bool has_pclmulqdq = false;
};

// Backend-internal immediate-folding and branch-target plan for one `IrBlock`.
struct X86_64FoldingPlan {
  std::vector<uint8_t> elided_temps;  // Non-zero iff `CONST_I64` needs no reg/materialization.
  std::vector<uint8_t> is_const;      // Non-zero iff temp is a `CONST_I64` definition.
  std::vector<uint64_t> const_val;    // Constant value for `CONST_I64` temps.
  std::vector<FoldSlot> fold_slot;    // Per-instruction immediate-folding choice.
  std::vector<uint8_t> elided_shl;    // Non-zero iff `SHL` is fused into the next `ADD`.
  std::vector<ShiftedAddFusion> shifted_add;  // Per-instruction shifted-add fusion metadata.
  std::vector<uint8_t> is_branch_target;      // Non-zero iff any `BRANCH_COND` targets this inst.
  std::vector<uint32_t> use_count;            // Reusable scratch: per-temp use counts.
  std::vector<uint32_t> folded_use_count;     // Reusable scratch: per-temp folded use counts.
};

// Tracks whether x86_64 EFLAGS currently reflect the comparison of a prior
// `SET_COND` instruction, allowing a subsequent `BRANCH_COND(EQ/NE, dst, 0)`
// across flag-preserving `WRITE_GPR`/`WRITE_FPR`/`MOV` to branch directly on
// live EFLAGS without an extra `test`/`cmp`.
struct LiveFlags {
  IrTemp temp = kInvalidTemp;                            // `SET_COND` dst holding 0/1.
  asmjit::x86::CondCode cc = asmjit::x86::CondCode::kE;  // Condition where `temp == 1`.

  void Clear() noexcept { temp = kInvalidTemp; }
};

// Deferred out-of-line slow-path stub descriptor for `GUEST_LOAD` / `GUEST_STORE`.
struct MemSlowStub {
  size_t inst_idx = 0;  // Index into `block.insts` for `mem_slow_live_caller_masks`.
  IrInst inst;
  asmjit::Label slow_label;
  asmjit::Label resume_label;
};

// Shared per-TB emission context holding labels, regalloc results, and stubs.
struct EmitCtx {
  asmjit::x86::Assembler& a;
  const IrBlock& block;
  const X86_64FoldingPlan& folding;
  const RegAllocResult& regalloc;
  const RuntimeHelperTable& helpers;
  void* exit_epilogue_addr = nullptr;
  bool enable_inline_stats = false;
  X86_64BitmanipCaps caps{};
  uint32_t total_frame_bytes = 0;  // `spill_bytes_needed + max_mem_slow_save_bytes` (16B aligned).
  Status error = Status::Ok();
  LiveFlags live_flags{};

  std::vector<asmjit::Label>& inst_labels;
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
  std::vector<MemSlowStub>& mem_slow_stubs;

  EmitCtx(asmjit::x86::Assembler& assembler, const IrBlock& ir_block,
          const X86_64FoldingPlan& fold_plan, const RegAllocResult& ra,
          const RuntimeHelperTable& helper_table, void* epilogue_addr, bool inline_stats,
          X86_64BitmanipCaps bitmanip_caps, uint32_t frame_bytes,
          std::vector<asmjit::Label>& labels_scratch, std::vector<MemSlowStub>& stubs_scratch)
      : a(assembler),
        block(ir_block),
        folding(fold_plan),
        regalloc(ra),
        helpers(helper_table),
        exit_epilogue_addr(epilogue_addr),
        enable_inline_stats(inline_stats),
        caps(bitmanip_caps),
        total_frame_bytes(frame_bytes),
        inst_labels(labels_scratch),
        exit_budget_label(assembler.newLabel()),
        exit_trap_label(assembler.newLabel()),
        exit_indirect_budget_label(assembler.newLabel()),
        exit_indirect_miss_label(assembler.newLabel()),
        exit_epilogue_stub_label(assembler.newLabel()),
        direct_patch_labels{assembler.newLabel(), assembler.newLabel()},
        direct_stub_labels{assembler.newLabel(), assembler.newLabel()},
        mem_slow_stubs(stubs_scratch) {
    // Allocate `asmjit::Label` entries ONLY for actual `BRANCH_COND` targets
    // to keep per-TB compilation overhead minimal.
    inst_labels.resize(ir_block.insts.size());
    for (size_t i = 0; i < ir_block.insts.size(); ++i) {
      if (fold_plan.is_branch_target[i] != 0U) {
        inst_labels[i] = assembler.newLabel();
      }
    }
    mem_slow_stubs.clear();
  }

  bool Ok() const noexcept { return error.IsOk(); }

  // True iff this TB exceeds the trampoline's default 512-byte spill frame and
  // must allocate `lea rsp, [rbp - (48 + total_frame_bytes)]` on entry and
  // restore `lea rsp, [rbp - 560]` before any tail-chaining jump.
  bool UsesDynamicFrame() const noexcept {
    return total_frame_bytes > X86_64Trampoline::kSpillFrameBytes;
  }

  void Check(asmjit::Error err, const char* step) {
    if (err != asmjit::kErrorOk && error.IsOk()) {
      error = MakeAsmError(err, step);
    }
  }

  void LoadSpill(const asmjit::x86::Gpq& rd, int32_t offset) {
    Check(a.mov(rd, asmjit::x86::qword_ptr(asmjit::x86::rsp, offset)), "mov spill load");
  }

  void StoreSpill(const asmjit::x86::Gpq& rs, int32_t offset) {
    Check(a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, offset), rs), "mov spill store");
  }

  // Returns a register holding `t` (loading from `[rsp + offset]` into `scratch` if spilled).
  asmjit::x86::Gpq ReadTemp(IrTemp t, const asmjit::x86::Gpq& scratch) {
    const TempLocation& loc = regalloc.locations[t];
    if (loc.is_spilled) {
      LoadSpill(scratch, loc.spill_offset);
      return scratch;
    }
    return asmjit::x86::gpq(loc.reg);
  }

  // Chooses a working destination register for `t` (`scratch` when spilled or unused/dead).
  asmjit::x86::Gpq DstReg(IrTemp t, const asmjit::x86::Gpq& scratch) const {
    const TempLocation& loc = regalloc.locations[t];
    return (loc.is_spilled || loc.IsUnused()) ? scratch : asmjit::x86::gpq(loc.reg);
  }

  // Commits `computed_reg` into `t`'s register or stack spill slot (no-op for dead `IsUnused()`).
  void CommitDst(IrTemp t, const asmjit::x86::Gpq& computed_reg) {
    const TempLocation& loc = regalloc.locations[t];
    if (loc.IsUnused()) {
      return;
    }
    if (loc.is_spilled) {
      StoreSpill(computed_reg, loc.spill_offset);
    } else if (computed_reg.id() != loc.reg) {
      Check(a.mov(asmjit::x86::gpq(loc.reg), computed_reg), "mov dst");
    }
  }
};

// Immediate-folding analysis (`x86_64_folding.cpp`).
bool IsX86_64Imm32(uint64_t val) noexcept;
void AnalyzeX86_64Folding(const IrBlock& block, X86_64FoldingPlan& plan);

// Shared materialization & runtime-stub helpers (`x86_64_stubs.cpp`).
void EmitMovU64(EmitCtx& ctx, const asmjit::x86::Gpq& rd, uint64_t val);
void EmitLoadPcRelAddr(EmitCtx& ctx, const asmjit::x86::Gpq& rd, uint64_t delta);
void EmitMoveArgsToCAbi(EmitCtx& ctx, const IrTemp* args, uint8_t argc, bool zero_unused = true);
void EmitConsumeBudget(EmitCtx& ctx, uint16_t retired);
void EmitAllocateDynamicSp(EmitCtx& ctx, uint32_t total_frame_bytes);
void EmitRestoreDefaultSp(EmitCtx& ctx);
void EmitIndirectJumpCacheProbe(EmitCtx& ctx, uint16_t insns_so_far);
void EmitHelperCallAndTrapCheck(EmitCtx& ctx, uint64_t fn_addr);

// Emits the inline SoftTLB probe for `GUEST_LOAD`/`GUEST_STORE`, returning a
// single scratch register holding the resolved host pointer (`vaddr + host_addend`)
// so the other scratch register remains free for spilled store values or loads.
asmjit::x86::Gpq EmitSoftTlbFastPath(EmitCtx& ctx, const IrInst& inst, bool is_store,
                                     const asmjit::Label& slow_label);

// Per-instruction lowering (`x86_64_lower.cpp`) and out-of-line stubs (`x86_64_stubs.cpp`).
void EmitInst(EmitCtx& ctx, size_t idx);
void EmitOutOfLineStubs(EmitCtx& ctx);

}  // namespace prism::x86_64_detail
