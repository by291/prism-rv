#pragma once

// =============================================================================
// jit/x86_64/trampoline.hpp — Shared SysV x86_64 Enter/Exit JIT Trampoline
// =============================================================================
//
// Owns a dedicated 1-page `JitMemory` region (completely isolated from
// `CodeCache` so `CodeCache::Reset()` on `fence.i` / SMC invalidation never
// destroys the shared trampoline) containing two immutable machine-code stubs:
//   - `enter_jit(CpuState* cpu /* rdi */, void* tb_entry /* rsi */)`: anchors
//     `rbp`, saves SysV callee-saved GPRs (`rbx`, `r12`–`r15`) in a 48-byte
//     16-byte-aligned record `[rbp - 48 .. rbp - 8]`, reserves a 16-byte-aligned
//     `kSpillFrameBytes` default spill area (`rsp = rbp - 560`, guaranteeing
//     `rsp % 16 == 0` at TB entry and before every `call r10`), pins
//     `r12 = cpu`, `r13 = cpu->exec_budget`, and `r14 = non-null SoftTlbEntry*`,
//     and tail-jumps to `tb_entry`.
//   - `exit_jit`: writes `r13` back to `cpu->exec_budget`, restores `rbx` and
//     `r12`–`r15` directly from `[rbp - 8 .. rbp - 40]`, unwinds `rsp` directly
//     from `rbp` (handling both default 512B TBs and dynamic mega-TBs up to
//     `kMaxDynamicSpillFrameBytes`), pops `rbp`, and returns to the C++ caller.
//
// Shared lazy `instret` accounting lives in base class `JitTrampoline::Enter`.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"
#include "jit/jit_memory.hpp"
#include "jit/jit_trampoline.hpp"

namespace prism {

// Generates and owns the shared SysV x86_64 C++ <-> JIT execution trampoline.
class X86_64Trampoline final : public JitTrampoline {
 public:
  // Fixed 16-byte-aligned saved-register record below `rbp`: 5 SysV callee-saved
  // GPRs (`rbx`, `r12`–`r15` = 40 B) plus an 8-byte alignment pad so `rbp - 48`
  // remains 16-byte aligned.
  static constexpr uint32_t kSavedRegsFrameBytes = 48;

  // Default 16-byte-aligned stack spill area reserved by `enter_jit` below the
  // saved-register record (`64` 8-byte slots at `[rsp + 0]`..`[rsp + 504]`).
  // Normal TBs with `total_frame_bytes <= kSpillFrameBytes` emit zero prologue
  // or epilogue stack adjustments.
  static constexpr uint32_t kSpillFrameBytes = JitTrampoline::kDefaultSpillFrameBytes;

  // Default `rbp - rsp` byte distance upon entering any TB (`48 + 512 = 560`).
  static constexpr uint32_t kDefaultRspFromRbp = kSavedRegsFrameBytes + kSpillFrameBytes;

  // Hard upper bound for `rbp`-anchored dynamic spill + slow-stub save frames
  // (`32 KiB`, matching `Arm64Trampoline::kMaxDynamicSpillFrameBytes`).
  static constexpr uint32_t kMaxDynamicSpillFrameBytes = JitTrampoline::kMaxDynamicSpillFrameBytes;

  static Result<X86_64Trampoline> Create();

  X86_64Trampoline(const X86_64Trampoline&) = delete;
  X86_64Trampoline& operator=(const X86_64Trampoline&) = delete;
  X86_64Trampoline(X86_64Trampoline&& other) noexcept;
  X86_64Trampoline& operator=(X86_64Trampoline&& other) noexcept;

  void* ExitEpilogueAddr() const noexcept override { return exit_addr_; }
  void* EnterEntryAddr() const noexcept override { return enter_addr_; }
  size_t CodeSize() const noexcept override { return code_size_; }
  HostArch Arch() const noexcept override { return HostArch::X86_64; }

 protected:
  void EnterRaw(CpuState& cpu, void* tb_entry) const noexcept override;

 private:
  X86_64Trampoline(JitMemory memory, void* enter_addr, void* exit_addr, size_t code_size) noexcept
      : memory_(std::move(memory)),
        enter_addr_(enter_addr),
        exit_addr_(exit_addr),
        code_size_(code_size) {}

  JitMemory memory_;            // Dedicated 1-page executable buffer (isolated from `CodeCache`).
  void* enter_addr_ = nullptr;  // Entry point for `enter_jit(CpuState*, void*)`.
  void* exit_addr_ = nullptr;   // Shared `exit_jit` epilogue branched to by TBs.
  size_t code_size_ = 0;        // Emitted trampoline machine-code size in bytes.
};

}  // namespace prism
