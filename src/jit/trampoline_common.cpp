// =============================================================================
// jit/trampoline_common.cpp — Shared Trampoline Fallback Table & Finalizer
// =============================================================================
//
// Out-of-line implementation of `NullTlbFallback()` (ensuring exactly one
// 32 KiB static all-invalid `SoftTlbEntry` table exists in the binary) and
// `FinalizeTrampolineMemory(...)` shared by both ARM64 and x86_64 trampolines.
// =============================================================================

#include "jit/trampoline_common.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "jit/jit_abi_offsets.hpp"

namespace prism::jit_trampoline_detail {

const SoftTlbEntry* NullTlbFallback() noexcept {
  alignas(32) static const std::array<SoftTlbEntry, SoftTlb::kSize> kInvalidTlb{};
  return kInvalidTlb.data();
}

Result<FinalizedTrampoline> FinalizeTrampolineMemory(asmjit::CodeHolder& code,
                                                     const asmjit::Label& enter_label,
                                                     const asmjit::Label& exit_label,
                                                     const char* component) {
  auto mem_res = JitMemory::Create(kTrampolineAllocHintBytes);
  if (!mem_res.IsOk()) {
    return mem_res.GetStatus();
  }
  JitMemory memory = std::move(mem_res).Value();

  if (const asmjit::Error err = code.flatten(); err != asmjit::kErrorOk) {
    return jit_abi::MakeJitAsmError(component, err, "CodeHolder::flatten");
  }
  if (const asmjit::Error err = code.resolveUnresolvedLinks(); err != asmjit::kErrorOk) {
    return jit_abi::MakeJitAsmError(component, err, "CodeHolder::resolveUnresolvedLinks");
  }

  const size_t code_size = code.codeSize();
  if (code_size == 0 || code_size > memory.Size()) {
    return Status::Errorf(ErrorCode::JIT_ERROR,
                          "{}: generated stub ({} bytes) invalid for dedicated JitMemory page ({})",
                          component, code_size, memory.Size());
  }

  if (const asmjit::Error err = code.relocateToBase(reinterpret_cast<uint64_t>(memory.ExecBase()));
      err != asmjit::kErrorOk) {
    return jit_abi::MakeJitAsmError(component, err, "CodeHolder::relocateToBase");
  }

  std::vector<uint8_t> buf(code_size);
  if (const asmjit::Error err = code.copyFlattenedData(buf.data(), code_size);
      err != asmjit::kErrorOk) {
    return jit_abi::MakeJitAsmError(component, err, "CodeHolder::copyFlattenedData");
  }

  // Copy stub bytes through the writable alias (`WritableBase()`), then flush
  // host I-cache against the executable view (`ExecBase()`).
  {
    JitMemory::WriteScope write_scope(memory);
    std::memcpy(memory.WritableBase(), buf.data(), code_size);
  }
  JitMemory::InvalidateIcache(memory.ExecBase(), code_size);

  void* const enter_addr = memory.ExecBase() + code.labelOffsetFromBase(enter_label);
  void* const exit_addr = memory.ExecBase() + code.labelOffsetFromBase(exit_label);
  return FinalizedTrampoline{std::move(memory), enter_addr, exit_addr, code_size};
}

}  // namespace prism::jit_trampoline_detail
