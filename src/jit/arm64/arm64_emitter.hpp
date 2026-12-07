#pragma once

// =============================================================================
// jit/arm64/arm64_emitter.hpp — Internal Shared Types for `Arm64Backend`
// =============================================================================
//
// Backend-private header shared exclusively among the four `Arm64Backend`
// compilation units (`arm64_folding.cpp`, `arm64_lower.cpp`, `arm64_stubs.cpp`,
// `arm64_backend.cpp`):
//   - Verified `CpuState` and `SoftTlbEntry` byte offsets + `static_assert`s.
//   - `Arm64FoldingPlan`, `LiveNzcv`, `MemSlowStub`, and per-TB `EmitCtx`.
//   - Internal lowering, folding, and stub-emission helper declarations.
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
//   [sp, #0..#spill-8] : 16-byte-aligned spill slots (default 512 B trampoline
//                        frame, or `fp`-anchored dynamic frame up to 32 KiB)
//   [sp, #spill..#spill+save-8] : Cold `MemSlowStub` live `x0`–`x15` save area
// =============================================================================

#include <asmjit/a64.h>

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
#include "jit/arm64/trampoline.hpp"
#include "jit/jit_backend.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/tb_cache.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism::arm64_detail {

// Verified byte offsets into `CpuState` for single-instruction `[x19, #off]` access.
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

static_assert(sizeof(SoftTlbEntry) == 32 && SoftTlb::kSize == 1024,
              "SoftTLB fast path assumes 1024 entries of 32 bytes each (ubfx #12, #10 + lsl #5)");
static_assert(sizeof(JumpCacheEntry) == 16 && kJumpCacheSize == 2048,
              "JumpCache fast path assumes 2048 entries of 16 bytes each (ubfx #1, #11 + lsl #4)");
static_assert(offsetof(JumpCacheEntry, vaddr) == 0 && offsetof(JumpCacheEntry, tb_entry) == 8,
              "JumpCache fast path assumes ldp {vaddr, tb_entry}");
static_assert(offsetof(CpuState, gpr) == 0, "CpuState::gpr must start at offset 0");
static_assert(kSliceStartBudgetOffset % 8 == 0 && kTlbPtrOffset % 8 == 0 &&
                  kJumpCachePtrOffset % 8 == 0 && kPcPageBaseOffset % 8 == 0 &&
                  kTlbHitsOffset % 8 == 0 && kIndirectCacheHitsOffset % 8 == 0,
              "CpuState budget/SoftTLB/JumpCache/pc_page_base fields must remain 8-byte aligned");
static_assert(kIndirectCacheHitsOffset + 8 <= 4096,
              "CpuState offsets must fit ARM64 single-insn ldr/str");
static_assert(kFprOffset % 8 == 0 && kFprOffset + static_cast<int32_t>(kNumFprs) * 8 <= 4096,
              "CpuState::fpr must be 8-byte aligned and fit ARM64 single-insn [x19, #off]");

inline Status MakeAsmError(asmjit::Error err, const char* step) {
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

// Descriptor for an adjacent `ADD(SHL(x, 1..3), y)` fused into a single ARM64
// `add d, base, scaled, lsl #shift` instruction.
struct ShiftedAddFusion {
  IrTemp base = kInvalidTemp;
  IrTemp scaled = kInvalidTemp;
  uint8_t shift = 0;  // `1..3` when active; `0` when unused.
};

// Backend-internal immediate-folding and branch-target plan for one `IrBlock`.
struct Arm64FoldingPlan {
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

// Tracks whether ARM64 NZCV flags currently reflect the comparison of a prior
// `SET_COND` instruction, allowing a subsequent `BRANCH_COND(EQ/NE, dst, 0)`
// to branch directly on live flags without an extra `cmp` or `cbz`/`cbnz`.
struct LiveNzcv {
  IrTemp temp = kInvalidTemp;                                 // `SET_COND` dst holding 0/1.
  asmjit::arm::CondCode arm_cc = asmjit::arm::CondCode::kEQ;  // Condition where `temp == 1`.

  void Clear() noexcept { temp = kInvalidTemp; }
};

// Deferred out-of-line slow-path stub descriptor for `GUEST_LOAD` / `GUEST_STORE`.
struct MemSlowStub {
  size_t inst_idx = 0;  // Index into `block.insts` for `mem_slow_live_caller_masks`.
  IrInst inst;
  asmjit::Label slow_label;
  asmjit::Label resume_label;
};

// Explicit register pair returned by `EmitSoftTlbFastPath` so `GUEST_LOAD` and
// `GUEST_STORE` never rely on an implicit magic scratch register for `host_addend`.
struct SoftTlbFastRegs {
  asmjit::a64::GpX vaddr;
  asmjit::a64::GpX host_addend;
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
  bool has_pmull = false;
  uint32_t total_frame_bytes = 0;  // `spill_bytes_needed + max_mem_slow_save_bytes` (16B aligned).
  Status error = Status::Ok();
  LiveNzcv live_nzcv{};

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

  EmitCtx(asmjit::a64::Assembler& assembler, const IrBlock& ir_block,
          const Arm64FoldingPlan& fold_plan, const RegAllocResult& ra,
          const RuntimeHelperTable& helper_table, void* epilogue_addr, bool inline_stats,
          bool pmull_supported, uint32_t frame_bytes, std::vector<asmjit::Label>& labels_scratch,
          std::vector<MemSlowStub>& stubs_scratch)
      : a(assembler),
        block(ir_block),
        folding(fold_plan),
        regalloc(ra),
        helpers(helper_table),
        exit_epilogue_addr(epilogue_addr),
        enable_inline_stats(inline_stats),
        has_pmull(pmull_supported),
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
    // (typically 0 or 1 per TB), eliminating ~98% of per-instruction label work.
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
  // must allocate `sub sp, x29, #total_frame_bytes` on entry and restore
  // `sub sp, x29, #512` before any tail-chaining jump (`EXIT_DIRECT` / `JumpCache`).
  bool UsesDynamicFrame() const noexcept {
    return total_frame_bytes > Arm64Trampoline::kSpillFrameBytes;
  }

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

  // Chooses a working destination register for `t` (`scratch` when spilled or unused/dead).
  asmjit::a64::GpX DstReg(IrTemp t, const asmjit::a64::GpX& scratch) const {
    const TempLocation& loc = regalloc.locations[t];
    return (loc.is_spilled || loc.IsUnused()) ? scratch : asmjit::a64::x(loc.reg);
  }

  // Chooses a destination register guaranteed not to alias `avoid1` or `avoid2`.
  asmjit::a64::GpX NonAliasingDst(IrTemp t, const asmjit::a64::GpX& avoid1,
                                  const asmjit::a64::GpX& avoid2) const {
    const TempLocation& loc = regalloc.locations[t];
    if (!loc.is_spilled && !loc.IsUnused() && loc.reg != avoid1.id() && loc.reg != avoid2.id()) {
      return asmjit::a64::x(loc.reg);
    }
    return asmjit::a64::x28;
  }

  // Commits `computed_reg` into `t`'s register or stack spill slot (no-op for dead `IsUnused()`).
  void CommitDst(IrTemp t, const asmjit::a64::GpX& computed_reg) {
    const TempLocation& loc = regalloc.locations[t];
    if (loc.IsUnused()) {
      return;
    }
    if (loc.is_spilled) {
      StoreSpill(computed_reg, loc.spill_offset);
    } else if (computed_reg.id() != loc.reg) {
      Check(a.mov(asmjit::a64::x(loc.reg), computed_reg), "mov dst");
    }
  }
};

// Immediate-folding analysis (`arm64_folding.cpp`).
bool IsArm64AddSubImm(uint64_t val) noexcept;
bool CanFoldAddSub64(uint64_t val) noexcept;
bool CanFoldAddSub32(uint64_t val) noexcept;
bool IsArm64LogicalImm64(uint64_t val) noexcept;
bool CanFoldCmp64(uint64_t val) noexcept;
void AnalyzeArm64Folding(const IrBlock& block, Arm64FoldingPlan& plan);

// Shared ALU/materialization & stub helpers (`arm64_lower.cpp` / `arm64_stubs.cpp`).
void EmitAddSubImm64(EmitCtx& ctx, const asmjit::a64::GpX& d, const asmjit::a64::GpX& a1,
                     bool is_sub, uint64_t val);
void EmitMovU64(EmitCtx& ctx, const asmjit::a64::GpX& rd, uint64_t val);
void EmitLoadPcRelAddr(EmitCtx& ctx, const asmjit::a64::GpX& rd, const asmjit::a64::GpX& scratch,
                       uint64_t delta);
void EmitMoveArgsToCAbi(EmitCtx& ctx, const IrTemp* args, uint8_t argc, bool zero_unused = true);
void EmitConsumeBudget(EmitCtx& ctx, uint16_t retired);
void EmitAllocateDynamicSp(EmitCtx& ctx, uint32_t total_frame_bytes);
void EmitRestoreDefaultSp(EmitCtx& ctx);
void EmitIndirectJumpCacheProbe(EmitCtx& ctx, uint16_t insns_so_far);
void EmitHelperBlrAndTrapCheck(EmitCtx& ctx, uint64_t fn_addr);
SoftTlbFastRegs EmitSoftTlbFastPath(EmitCtx& ctx, const IrInst& inst, bool is_store,
                                    const asmjit::Label& slow_label);

// Per-instruction lowering (`arm64_lower.cpp`) and out-of-line stubs (`arm64_stubs.cpp`).
void EmitInst(EmitCtx& ctx, size_t idx);
void EmitOutOfLineStubs(EmitCtx& ctx);

}  // namespace prism::arm64_detail
