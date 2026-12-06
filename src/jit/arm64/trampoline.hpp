#pragma once

// =============================================================================
// jit/arm64/trampoline.hpp — Shared ARM64 AAPCS64 Enter/Exit JIT Trampoline
// =============================================================================
//
// Owns a dedicated 1-page `JitMemory` region (completely isolated from
// `CodeCache` so `CodeCache::reset()` on `fence.i` / SMC invalidation never
// destroys the shared trampoline) containing two generated machine-code stubs:
//   - `enter_jit(CpuState* cpu, void* tb_entry)`: saves AAPCS64 callee-saved
//     registers (`x19`–`x30`), reserves a 16-byte-aligned `kSpillFrameBytes`
//     spill area at `[sp, #0..#kSpillFrameBytes-8]`, pins `x19 = cpu`,
//     `x20 = cpu->exec_budget`, and `x21 = non-null SoftTlbEntry*`, and
//     tail-branches to `tb_entry`.
//   - `exit_jit`: writes `x20` back to `cpu->exec_budget`, pops the spill
//     frame, restores `x19`–`x30`, and returns cleanly to the C++ caller.
//   - `Enter()`: anchors `cpu.slice_start_budget`, invokes `enter_jit`, folds
//     lazy retired count (`slice_start_budget - cpu.exec_budget`) into
//     `cpu.instret`, and clamps negative overshoot on `cpu.exec_budget` to 0.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"
#include "jit/jit_memory.hpp"

namespace prism {

struct CpuState;

// Generates and owns the shared ARM64 C++ <-> JIT execution trampoline.
class Arm64Trampoline {
  public:
    // Fixed 16-byte-aligned stack spill area reserved below saved callee-saved
    // registers (`64` 8-byte slots at `[sp, #0]` .. `[sp, #504]`).
    static constexpr uint32_t kSpillFrameBytes = 512;

    static Result<Arm64Trampoline> Create();

    Arm64Trampoline(const Arm64Trampoline&) = delete;
    Arm64Trampoline& operator=(const Arm64Trampoline&) = delete;
    Arm64Trampoline(Arm64Trampoline&& other) noexcept;
    Arm64Trampoline& operator=(Arm64Trampoline&& other) noexcept;

    // Enters compiled JIT machine code at `tb_entry` with `x19 = &cpu` and
    // `x20 = cpu.exec_budget`, returning when the TB jumps to `exit_epilogue_addr()`.
    Status Enter(CpuState& cpu, void* tb_entry) const;

    // Host address of the shared `exit_jit` epilogue branched to by exiting TBs.
    void* ExitEpilogueAddr() const noexcept { return exit_addr_; }

    // Host address of the `enter_jit` stub and its total emitted byte size.
    void* EnterEntryAddr() const noexcept { return enter_addr_; }
    size_t CodeSize() const noexcept { return code_size_; }

  private:
    Arm64Trampoline(JitMemory memory, void* enter_addr, void* exit_addr, size_t code_size) noexcept
        : memory_(std::move(memory)),
          enter_addr_(enter_addr),
          exit_addr_(exit_addr),
          code_size_(code_size) {}

    JitMemory memory_;            // Dedicated 1-page `MAP_JIT` buffer (isolated from `CodeCache`).
    void* enter_addr_ = nullptr;  // Entry point for `enter_jit(CpuState*, void*)`.
    void* exit_addr_ = nullptr;   // Shared `exit_jit` epilogue branched to by TBs.
    size_t code_size_ = 0;        // Emitted trampoline machine-code size in bytes.
};

}  // namespace prism
