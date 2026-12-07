// =============================================================================
// jit/jit_backend.cpp — Default Variable-Length Unpatch Implementation
// =============================================================================
//
// Provides the target-independent default `JitBackend::UnpatchDirectJump`,
// restoring the raw `PatchBackup` byte sequence captured by `PatchDirectJump`
// through `CodeCache::PatchBytes` (preserving W^X and I-cache coherency for
// both 4-byte ARM64 and 5-byte unaligned x86_64 patch slots).
// =============================================================================

#include "jit/jit_backend.hpp"

namespace prism {

Result<PreparedTb> JitBackend::CompileToBuffer(const IrBlock& /*block*/) {
  return Status::Error(ErrorCode::UNIMPLEMENTED,
                       "JitBackend::CompileToBuffer is not implemented by this backend");
}

CompiledTb JitBackend::Materialize(const PreparedTb& prepared, CodeCache& cache) {
  if (prepared.bytes.empty()) {
    return CompiledTb{};
  }

  uint8_t* const entry = cache.Emit(prepared.bytes.data(), prepared.bytes.size(), /*align=*/16U);
  if (entry == nullptr) {
    return CompiledTb{};
  }

  CompiledTb tb{};
  tb.entry = entry;
  tb.code_size = prepared.bytes.size();
  tb.start_pc = prepared.start_pc;
  tb.guest_insns = prepared.guest_insns;
  tb.pcrel = prepared.pcrel;

  for (uint8_t slot = 0U; slot < 2U; ++slot) {
    if (prepared.exit_slot_used[slot]) {
      tb.exit_patch_addrs[slot] = entry + prepared.exit_patch_offsets[slot];
      tb.exit_targets[slot] = prepared.exit_targets[slot];
    }
  }

  return tb;
}

Result<CompiledTb> JitBackend::Compile(const IrBlock& block, CodeCache& cache) {
  auto prep_res = CompileToBuffer(block);
  if (!prep_res.IsOk()) {
    return prep_res.GetStatus();
  }
  return Materialize(prep_res.Value(), cache);
}

Status JitBackend::UnpatchDirectJump(CodeCache& cache, void* patch_addr,
                                     const PatchBackup& backup) {
  if (patch_addr == nullptr || backup.Empty() || backup.size > PatchBackup::kMaxBytes) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "JitBackend::UnpatchDirectJump: invalid patch_addr or PatchBackup");
  }

  return cache.PatchBytes(patch_addr, backup.bytes.data(), backup.size);
}

}  // namespace prism
