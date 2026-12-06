// =============================================================================
// jit/x86_64/x86_64_backend.cpp — x86_64 JIT Compilation Driver & Direct Patcher
// =============================================================================
//
// Coordinates the four x86_64 backend stages (`x86_64_folding.cpp`,
// `x86_64_lower.cpp`, `x86_64_stubs.cpp`, and `RegAlloc`) to compile verified
// flat `IrBlock` instances into SysV AMD64 machine code inside `CodeCache`,
// and patches 5-byte `0xE9 rel32` exit slots for direct TB chaining.
// =============================================================================

#include "jit/x86_64/x86_64_backend.hpp"

#include <asmjit/x86.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "ir/ir_verifier.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/target_reg_info.hpp"
#include "jit/x86_64/trampoline.hpp"
#include "jit/x86_64/x86_64_emitter.hpp"

namespace prism {

using x86_64_detail::AnalyzeX86_64Folding;
using x86_64_detail::EmitAllocateDynamicSp;
using x86_64_detail::EmitCtx;
using x86_64_detail::EmitInst;
using x86_64_detail::EmitOutOfLineStubs;
using x86_64_detail::MakeAsmError;
using x86_64_detail::MemSlowStub;
using x86_64_detail::X86_64FoldingPlan;

struct X86_64Backend::CompileScratch {
  TargetRegInfo target_reg_info = MakeX86_64TargetRegInfo();
  X86_64FoldingPlan folding;
  RegAllocScratch regalloc_scratch;
  RegAllocResult regalloc_result;
  asmjit::CodeHolder code;
  std::vector<asmjit::Label> inst_labels;
  std::vector<MemSlowStub> mem_slow_stubs;
  std::vector<uint8_t> emit_buf;
};

X86_64Backend::X86_64Backend(const JitTrampoline& trampoline, const RuntimeHelperTable& helpers,
                             X86_64BackendConfig cfg)
    : trampoline_(trampoline),
      helpers_(helpers),
      cfg_(cfg),
      scratch_(std::make_unique<CompileScratch>()) {}

X86_64Backend::~X86_64Backend() = default;

Result<CompiledTb> X86_64Backend::Compile(const IrBlock& block, CodeCache& cache) {
  if (block.temp_overflow) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "X86_64Backend::Compile: IrBlock temporary overflow");
  }

  if (cfg_.verify_ir) {
    std::string verify_err;
    if (!VerifyIr(block, &verify_err)) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "X86_64Backend::Compile: invalid IrBlock: " + verify_err);
    }
  }

  if (trampoline_.ExitEpilogueAddr() == nullptr) {
    return Status::Error(ErrorCode::JIT_ERROR,
                         "X86_64Backend::Compile: trampoline exit epilogue is null");
  }

  // Stage 1: Analyze immediate folding / branch targets and allocate registers
  // into reusable per-backend scratch buffers.
  CompileScratch& s = *scratch_;
  AnalyzeX86_64Folding(block, s.folding);
  AllocateRegisters(block, s.target_reg_info, &s.folding.elided_temps, s.regalloc_scratch,
                    s.regalloc_result);

  // Compute the combined 16-byte-aligned stack frame size covering both regular
  // spill slots `[rsp + 0 .. rsp + spill - 8]` and out-of-line `MemSlowStub`
  // live caller-saved register save slots `[rsp + spill .. rsp + spill + save - 8]`.
  const uint64_t raw_frame_bytes = static_cast<uint64_t>(s.regalloc_result.spill_bytes_needed) +
                                   static_cast<uint64_t>(s.regalloc_result.max_mem_slow_save_bytes);
  const uint64_t aligned_frame_bytes = (raw_frame_bytes + 15ULL) & ~15ULL;
  if (aligned_frame_bytes > X86_64Trampoline::kMaxDynamicSpillFrameBytes) {
    return Status::Errorf(
        ErrorCode::JIT_ERROR,
        "X86_64Backend::Compile: total frame bytes ({} = {} spill + {} slow-stub save) exceed "
        "X86_64Trampoline::kMaxDynamicSpillFrameBytes ({})",
        aligned_frame_bytes, s.regalloc_result.spill_bytes_needed,
        s.regalloc_result.max_mem_slow_save_bytes, X86_64Trampoline::kMaxDynamicSpillFrameBytes);
  }
  const uint32_t total_frame_bytes = static_cast<uint32_t>(aligned_frame_bytes);

  // Stage 2: Soft-reset AsmJit's zone slabs and emit TB entry budget guard,
  // optional dynamic frame expansion, lowered IR body, and deferred stubs.
  s.code.reset(asmjit::ResetPolicy::kSoft);
  if (const asmjit::Error init_err = s.code.init(asmjit::Environment(asmjit::Arch::kX64));
      init_err != asmjit::kErrorOk) {
    return MakeAsmError(init_err, "CodeHolder::init");
  }
  asmjit::x86::Assembler a(&s.code);

  EmitCtx ctx(a, block, s.folding, s.regalloc_result, helpers_, trampoline_.ExitEpilogueAddr(),
              cfg_.enable_inline_stats, total_frame_bytes, s.inst_labels, s.mem_slow_stubs);

  // TB Entry Budget Check: if signed `exec_budget` (`r13`) is `<= 0`
  // (including negative overshoot from a chained predecessor TB), exit
  // immediately at `block.start_pc` before executing any instruction.
  ctx.Check(a.test(asmjit::x86::r13, asmjit::x86::r13), "test entry budget");
  ctx.Check(a.jle(ctx.exit_budget_label), "jle entry budget");

  // Mega-TBs requiring > 512 bytes expand `rsp` directly off `rbp` after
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
  // All internal branches and RIP-relative `lea` references are PC-relative
  // while external targets use explicit 64-bit `mov` sequences, so the emitted
  // bytes are position-independent and ready for `CodeCache::Emit`.
  ctx.Check(s.code.flatten(), "CodeHolder::flatten");
  ctx.Check(s.code.resolveUnresolvedLinks(), "CodeHolder::resolveUnresolvedLinks");
  if (!ctx.Ok()) {
    return ctx.error;
  }

  const size_t code_size = s.code.codeSize();
  if (code_size == 0U) {
    return Status::Error(ErrorCode::JIT_ERROR,
                         "X86_64Backend::Compile: empty generated machine code");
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

  // Stage 4: Copy executable bytes into `CodeCache` (16-byte aligned) and
  // resolve runtime addresses of any patchable 5-byte `0xE9 rel32` exit slots.
  uint8_t* const entry = cache.Emit(s.emit_buf.data(), code_size, 16);
  if (entry == nullptr) {
    return CompiledTb{};
  }

  CompiledTb tb{};
  tb.entry = entry;
  tb.code_size = code_size;
  tb.start_pc = block.start_pc;
  tb.guest_insns = block.guest_insn_count;
  tb.pcrel = block.pcrel;

  for (uint8_t slot = 0; slot < 2U; ++slot) {
    if (ctx.direct_slot_used[slot]) {
      const size_t patch_off =
          static_cast<size_t>(s.code.labelOffsetFromBase(ctx.direct_patch_labels[slot]));
      tb.exit_patch_addrs[slot] = entry + patch_off;
      tb.exit_targets[slot] = ctx.direct_exit_targets[slot];
    }
  }
  return tb;
}

Status X86_64Backend::PatchDirectJump(CodeCache& cache, void* patch_addr, void* target_entry,
                                      PatchBackup* out_backup) {
  if (patch_addr == nullptr || target_entry == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "X86_64Backend::PatchDirectJump: addresses must not be null");
  }

  // x86_64 `jmp rel32` (`0xE9 <disp32>`) is 5 bytes wide and computes the jump
  // target relative to the next instruction (`patch_addr + 5`); no alignment
  // requirement applies to x86_64 instruction addresses. Validate unsigned
  // distance before converting to `int32_t` to avoid 64-bit signed wraparound.
  constexpr size_t kJmpRel32Size = 5U;
  const uintptr_t next_rip = reinterpret_cast<uintptr_t>(patch_addr) + kJmpRel32Size;
  const uintptr_t dst = reinterpret_cast<uintptr_t>(target_entry);
  int32_t rel32 = 0;
  if (dst >= next_rip) {
    const uint64_t diff = static_cast<uint64_t>(dst - next_rip);
    if (diff > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      return Status::Error(ErrorCode::OUT_OF_RANGE,
                           "X86_64Backend::PatchDirectJump: target exceeds +-2 GiB x86_64 rel32");
    }
    rel32 = static_cast<int32_t>(diff);
  } else {
    const uint64_t diff = static_cast<uint64_t>(next_rip - dst);
    constexpr uint64_t kMaxNegDiff =
        static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1ULL;
    if (diff > kMaxNegDiff) {
      return Status::Error(ErrorCode::OUT_OF_RANGE,
                           "X86_64Backend::PatchDirectJump: target exceeds +-2 GiB x86_64 rel32");
    }
    rel32 = static_cast<int32_t>(0ULL - diff);
  }

  // Capture the original unpatched 5-byte `0xE9 rel32` encoding before
  // overwriting so `UnpatchDirectJump` can later restore it cleanly.
  PatchBackup captured{};
  const bool need_backup = (out_backup != nullptr && out_backup->Empty());
  if (need_backup) {
    const Status read_st = cache.ReadBytes(patch_addr, captured.bytes.data(), kJmpRel32Size);
    if (!read_st.IsOk()) {
      return read_st;
    }
    captured.size = static_cast<uint8_t>(kJmpRel32Size);
  }

  // Assemble little-endian `{0xE9, disp32_le}` and patch atomically via `CodeCache`.
  std::array<uint8_t, kJmpRel32Size> jmp_bytes{};
  jmp_bytes[0] = 0xE9U;
  std::memcpy(&jmp_bytes[1], &rel32, sizeof(rel32));

  const Status patch_st = cache.PatchBytes(patch_addr, jmp_bytes.data(), kJmpRel32Size);
  if (!patch_st.IsOk()) {
    return patch_st;
  }

  if (need_backup) {
    *out_backup = captured;
  }
  return Status::Ok();
}

}  // namespace prism
