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

Status JitBackend::UnpatchDirectJump(CodeCache& cache, void* patch_addr,
                                     const PatchBackup& backup) {
  if (patch_addr == nullptr || backup.Empty() || backup.size > PatchBackup::kMaxBytes) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "JitBackend::UnpatchDirectJump: invalid patch_addr or PatchBackup");
  }

  return cache.PatchBytes(patch_addr, backup.bytes.data(), backup.size);
}

}  // namespace prism
