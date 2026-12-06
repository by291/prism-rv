// =============================================================================
// jit/jit_target.cpp — Host Architecture JIT Trampoline & Backend Factory
// =============================================================================

#include "jit/jit_target.hpp"

#include <memory>
#include <mutex>
#include <utility>

#if defined(PRISM_HOST_ARM64)
#include "jit/arm64/arm64_backend.hpp"
#include "jit/arm64/trampoline.hpp"
#endif

namespace prism {

HostArch CurrentHostArch() noexcept {
#if defined(PRISM_HOST_ARM64)
  return HostArch::ARM64;
#elif defined(PRISM_HOST_X86_64)
  return HostArch::X86_64;
#else
#error "Unsupported host architecture: expected PRISM_HOST_ARM64 or PRISM_HOST_X86_64"
#endif
}

Result<const JitTrampoline*> GetSharedHostTrampoline() {
#if defined(PRISM_HOST_ARM64)
  static std::once_flag init_once;
  static std::unique_ptr<Arm64Trampoline> shared_trampoline;
  static Status init_status = Status::Ok();

  std::call_once(init_once, []() {
    auto res = Arm64Trampoline::Create();
    if (!res.IsOk()) {
      init_status = res.GetStatus();
      return;
    }
    shared_trampoline = std::make_unique<Arm64Trampoline>(std::move(res).Value());
  });

  if (!init_status.IsOk()) {
    return init_status;
  }
  return static_cast<const JitTrampoline*>(shared_trampoline.get());
#elif defined(PRISM_HOST_X86_64)
  return Status::Error(ErrorCode::UNIMPLEMENTED,
                       "GetSharedHostTrampoline: x86_64 trampoline is scheduled for Phase 6");
#endif
}

Result<std::unique_ptr<JitBackend>> CreateHostJitBackend(const JitTrampoline& trampoline,
                                                         const RuntimeHelperTable& helpers,
                                                         JitBackendOptions opts) {
#if defined(PRISM_HOST_ARM64)
  if (trampoline.Arch() != HostArch::ARM64) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "CreateHostJitBackend: expected ARM64 JitTrampoline");
  }

  const Arm64BackendConfig cfg{
      .enable_inline_stats = opts.enable_inline_stats,
      .verify_ir = opts.verify_ir,
  };
  return std::unique_ptr<JitBackend>(std::make_unique<Arm64Backend>(trampoline, helpers, cfg));
#elif defined(PRISM_HOST_X86_64)
  (void)trampoline;
  (void)helpers;
  (void)opts;
  return Status::Error(ErrorCode::UNIMPLEMENTED,
                       "CreateHostJitBackend: x86_64 JIT backend is scheduled for Phase 6");
#endif
}

}  // namespace prism
