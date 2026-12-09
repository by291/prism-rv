// =============================================================================
// jit/arm64/arm64_backend.cpp — ARM64 JIT Compilation Driver & Direct Patcher
// =============================================================================
//
// Coordinates the four ARM64 backend stages (`arm64_folding.cpp`,
// `arm64_lower.cpp`, `arm64_stubs.cpp`, and `RegAlloc`) to compile verified
// flat `IrBlock` instances into Apple Silicon AArch64 machine code inside
// `CodeCache`, and patches 32-bit `B` exit slots for direct TB chaining.
// =============================================================================

#include "jit/arm64/arm64_backend.hpp"

#include <asmjit/a64.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ir/ir_verifier.hpp"
#include "jit/arm64/arm64_emitter.hpp"
#include "jit/arm64/trampoline.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/target_reg_info.hpp"

namespace prism {

using arm64_detail::AnalyzeArm64Folding;
using arm64_detail::Arm64FoldingPlan;
using arm64_detail::EmitAllocateDynamicSp;
using arm64_detail::EmitCtx;
using arm64_detail::EmitInst;
using arm64_detail::EmitOutOfLineStubs;
using arm64_detail::MakeAsmError;
using arm64_detail::MemSlowStub;

struct Arm64Backend::CompileScratch {
  TargetRegInfo target_reg_info = MakeArm64TargetRegInfo();
  bool has_pmull = false;
  Arm64FoldingPlan folding;
  RegAllocScratch regalloc_scratch;
  RegAllocResult regalloc_result;
  asmjit::CodeHolder code;
  std::vector<asmjit::Label> inst_labels;
  std::vector<MemSlowStub> mem_slow_stubs;
  std::vector<uint8_t> emit_buf;
};

Arm64Backend::Arm64Backend(const JitTrampoline& trampoline, const RuntimeHelperTable& helpers,
                           Arm64BackendConfig cfg)
    : trampoline_(trampoline),
      helpers_(helpers),
      cfg_(cfg),
      scratch_(std::make_unique<CompileScratch>()) {
  // Probe host ARM64 PMULL support once at backend construction instead of
  // querying `asmjit::CpuInfo::host()` on every compiled TB.
  scratch_->has_pmull = !cfg_.force_scalar_clmul &&
                        asmjit::CpuInfo::host().features().has(asmjit::CpuFeatures::ARM::kPMULL);
}

Arm64Backend::~Arm64Backend() = default;

Result<PreparedTb> Arm64Backend::CompileToBuffer(const IrBlock& block) {
  if (block.temp_overflow) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Arm64Backend::Compile: IrBlock temporary overflow");
  }

  if (cfg_.verify_ir) {
    std::string verify_err;
    if (!VerifyIr(block, &verify_err)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "Arm64Backend::Compile: invalid IrBlock: " + verify_err);
    }
  }

  if (trampoline_.ExitEpilogueAddr() == nullptr) {
    return Status::Error(ErrorCode::JIT_ERROR,
                         "Arm64Backend::Compile: trampoline exit epilogue is null");
  }

  // Stage 1: Analyze immediate folding / branch targets and allocate registers
  // into reusable per-backend scratch buffers.
  CompileScratch& s = *scratch_;
  AnalyzeArm64Folding(block, s.folding);
  AllocateRegisters(block, s.target_reg_info, RegAllocHints::FromFoldingPlan(s.folding),
                    s.regalloc_scratch, s.regalloc_result);

  // Compute the combined 16-byte-aligned stack frame size covering both regular
  // spill slots `[sp, #0..#spill-8]` and out-of-line `MemSlowStub` live
  // caller-saved register save slots `[sp, #spill..#spill+save-8]`.
  const uint64_t raw_frame_bytes = static_cast<uint64_t>(s.regalloc_result.spill_bytes_needed) +
                                   static_cast<uint64_t>(s.regalloc_result.max_mem_slow_save_bytes);
  const uint64_t aligned_frame_bytes = (raw_frame_bytes + 15ULL) & ~15ULL;
  if (aligned_frame_bytes > Arm64Trampoline::kMaxDynamicSpillFrameBytes) {
    return Status::Errorf(
        ErrorCode::JIT_ERROR,
        "Arm64Backend::Compile: total frame bytes ({} = {} spill + {} slow-stub save) exceed "
        "Arm64Trampoline::kMaxDynamicSpillFrameBytes ({})",
        aligned_frame_bytes, s.regalloc_result.spill_bytes_needed,
        s.regalloc_result.max_mem_slow_save_bytes, Arm64Trampoline::kMaxDynamicSpillFrameBytes);
  }
  const uint32_t total_frame_bytes = static_cast<uint32_t>(aligned_frame_bytes);

  // Stage 2: Soft-reset AsmJit's zone slabs and emit TB entry budget guard,
  // optional dynamic frame expansion, lowered IR body, and deferred stubs.
  s.code.reset(asmjit::ResetPolicy::kSoft);
  if (const asmjit::Error init_err = s.code.init(asmjit::Environment(asmjit::Arch::kAArch64));
      init_err != asmjit::kErrorOk) {
    return MakeAsmError(init_err, "CodeHolder::init");
  }
  asmjit::a64::Assembler a(&s.code);

  EmitCtx ctx(a, block, s.folding, s.regalloc_result, helpers_, trampoline_.ExitEpilogueAddr(),
              cfg_.enable_inline_stats, s.has_pmull, total_frame_bytes, s.inst_labels,
              s.mem_slow_stubs);

  // TB Entry Budget Check: if signed `exec_budget` (`x20`) is `<= 0`
  // (including negative overshoot from a chained predecessor TB), exit
  // immediately at `block.start_pc` before executing any instruction.
  ctx.Check(a.cmp(asmjit::a64::x20, 0), "cmp entry budget");
  ctx.Check(a.b_le(ctx.exit_budget_label), "b.le entry budget");

  // Mega-TBs requiring > 512 bytes expand `sp` directly from `x29` (`fp`) after
  // passing the entry budget guard; normal TBs (`<= 512 B`) emit zero prologue.
  if (ctx.UsesDynamicFrame()) {
    EmitAllocateDynamicSp(ctx, total_frame_bytes);
  }

  for (size_t i = 0; i < block.insts.size() && ctx.Ok(); ++i) {
    EmitInst(ctx, i);
  }
  if (ctx.Ok()) {
    EmitOutOfLineStubs(ctx);
  }
  if (!ctx.Ok()) {
    return ctx.error;
  }

  // Stage 3: Flatten sections, resolve intra-TB labels, and relocate to base 0.
  // All internal branches and `adr` references are PC-relative while external
  // targets use explicit 64-bit `movz`/`movk` sequences, so the resulting bytes
  // are position-independent and ready for `CodeCache::Emit`.
  ctx.Check(s.code.flatten(), "CodeHolder::flatten");
  ctx.Check(s.code.resolveUnresolvedLinks(), "CodeHolder::resolveUnresolvedLinks");
  if (!ctx.Ok()) {
    return ctx.error;
  }

  const size_t code_size = s.code.codeSize();
  if (code_size == 0) {
    return Status::Error(ErrorCode::JIT_ERROR,
                         "Arm64Backend::Compile: empty generated machine code");
  }

  ctx.Check(s.code.relocateToBase(0), "CodeHolder::relocateToBase");
  if (!ctx.Ok()) {
    return ctx.error;
  }

  s.emit_buf.resize(code_size);
  ctx.Check(s.code.copyFlattenedData(s.emit_buf.data(), code_size),
            "CodeHolder::copyFlattenedData");
  if (!ctx.Ok()) {
    return ctx.error;
  }

  // Stage 4: Package position-independent machine code and patch-slot offsets
  // into `PreparedTb` (backed by `s.emit_buf`) without touching any `CodeCache`.
  PreparedTb prepared{};
  prepared.bytes = std::span<const uint8_t>(s.emit_buf.data(), code_size);
  prepared.start_pc = block.start_pc;
  prepared.guest_insns = block.guest_insn_count;
  prepared.pcrel = block.pcrel;

  for (uint8_t slot = 0; slot < 2; ++slot) {
    if (ctx.direct_slot_used[slot]) {
      const size_t patch_off =
          static_cast<size_t>(s.code.labelOffsetFromBase(ctx.direct_patch_labels[slot]));
      prepared.exit_slot_used[slot] = true;
      prepared.exit_patch_offsets[slot] = static_cast<uint32_t>(patch_off);
      prepared.exit_targets[slot] = ctx.direct_exit_targets[slot];
    }
  }
  return prepared;
}

Status Arm64Backend::PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                                     PatchBackup* out_backup) {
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
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "Arm64Backend::PatchDirectJump: target exceeds +-128 MiB ARM64 B range");
  }

  // Capture the original unpatched 4-byte `B direct_stub` encoding before
  // overwriting so `UnpatchDirectJump` can later restore it cleanly.
  PatchBackup captured{};
  const bool need_backup = (out_backup != nullptr && out_backup->Empty());
  if (need_backup) {
    const Status read_st = cache.ReadBytes(patch_addr, captured.bytes.data(), sizeof(uint32_t));
    if (!read_st.IsOk()) {
      return read_st;
    }
    captured.size = static_cast<uint8_t>(sizeof(uint32_t));
  }

  // ARM64 unconditional `B #imm26`: opcode `000101` at [31:26] + signed word offset.
  // ARMv8 ARM §B2.2.5 guarantees aligned 32-bit `B` replacements are safe under
  // concurrent cross-core execution when written atomically.
  const uint32_t imm26 = static_cast<uint32_t>(delta >> 2) & 0x03FFFFFFU;
  const uint32_t insn = 0x14000000U | imm26;
  const Status patch_st = cache.PatchU32Atomic(patch_addr, insn);
  if (!patch_st.IsOk()) {
    return patch_st;
  }

  if (need_backup) {
    *out_backup = captured;
  }
  return Status::Ok();
}

Status Arm64Backend::UnpatchDirectJump(CodeCache& cache, void* patch_addr,
                                       const PatchBackup& backup) {
  if (patch_addr == nullptr || backup.size != sizeof(uint32_t)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Arm64Backend::UnpatchDirectJump: invalid patch_addr or 4-byte backup");
  }

  uint32_t orig_insn = 0U;
  std::memcpy(&orig_insn, backup.bytes.data(), sizeof(orig_insn));
  return cache.PatchU32Atomic(patch_addr, orig_insn);
}

}  // namespace prism
