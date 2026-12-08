#pragma once

// =============================================================================
// jit/arm64/trampoline.hpp — Shared ARM64 AAPCS64 Enter/Exit JIT Trampoline
// =============================================================================
//
// Owns a dedicated 1-page `JitMemory` region (completely isolated from
// `CodeCache` so `CodeCache::Reset()` on `fence.i` / SMC invalidation never
// destroys the shared trampoline) containing two immutable machine-code stubs:
//   - `enter_jit(CpuState* cpu, void* tb_entry)`: saves AAPCS64 callee-saved
//     registers (`x19`–`x30`), reserves a 16-byte-aligned `kSpillFrameBytes`
//     spill area at `[sp, #0..#kSpillFrameBytes-8]`, pins `x19 = cpu`,
//     `x20 = cpu->exec_budget`, and `x21 = non-null SoftTlbEntry*`, and
//     tail-branches to `tb_entry`.
//   - `exit_jit`: writes `x20` back to `cpu->exec_budget`, pops the spill
//     frame, restores `x19`–`x30`, and returns cleanly to the C++ caller.
//
// Shared lazy `instret` accounting lives in base class `JitTrampoline::Enter`.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"
#include "jit/jit_memory.hpp"
#include "jit/jit_trampoline.hpp"

namespace prism {

// Generates and owns the shared ARM64 C++ <-> JIT execution trampoline.
class Arm64Trampoline final : public JitTrampoline {
 public:
  // Default 16-byte-aligned stack spill area reserved by `enter_jit` below
  // saved callee-saved registers (`64` 8-byte slots at `[sp, #0]`..`[sp, #504]`).
  // Normal TBs with `total_frame_bytes <= kSpillFrameBytes` emit zero prologue
  // or epilogue stack adjustments.
  static constexpr uint32_t kSpillFrameBytes = JitTrampoline::kDefaultSpillFrameBytes;

  // Hard upper bound for `fp`-anchored dynamic spill + slow-stub save frames
  // (`32 KiB`, matching ARM64 unsigned 12-bit scaled-by-8 `str`/`ldr [sp, #off]`
  // addressing up to offset `32760`).
  static constexpr uint32_t kMaxDynamicSpillFrameBytes = JitTrampoline::kMaxDynamicSpillFrameBytes;

  static Result<Arm64Trampoline> Create();

  Arm64Trampoline(const Arm64Trampoline&) = delete;
  Arm64Trampoline& operator=(const Arm64Trampoline&) = delete;
  Arm64Trampoline(Arm64Trampoline&& other) noexcept;
  Arm64Trampoline& operator=(Arm64Trampoline&& other) noexcept;

  void* ExitEpilogueAddr() const noexcept override { return exit_addr_; }
  void* EnterEntryAddr() const noexcept override { return enter_addr_; }
  size_t CodeSize() const noexcept override { return code_size_; }
  HostArch Arch() const noexcept override { return HostArch::ARM64; }

 protected:
  void EnterRaw(CpuState& cpu, void* tb_entry) const noexcept override;

 private:
  Arm64Trampoline(JitMemory memory, void* enter_addr, void* exit_addr, size_t code_size) noexcept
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
