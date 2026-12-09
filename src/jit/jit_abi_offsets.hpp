#pragma once

// =============================================================================
// jit/jit_abi_offsets.hpp — Shared CpuState/SoftTlb ABI Offsets & AsmJit Errors
// =============================================================================
//
// Single source of truth consumed by both ARM64 and x86_64 JIT emitters and
// trampolines so every emitted struct-field offset and alignment invariant is
// enforced identically across architectures:
//   - All 16 `CpuState` byte offsets accessed from JIT machine code
//     (`[x19, #off]` on ARM64; `[r12 + off]` on x86_64).
//   - All 3 `SoftTlbEntry` byte offsets accessed by inline SoftTLB fast paths.
//   - Complete `static_assert`s verifying `SoftTlbEntry`, `JumpCacheEntry`,
//     8-byte alignment and ARM64 single-instruction range (`+ 8 <= 4096`) on
//     all 13 8-byte `CpuState` fields, and `<= 4095` on all 3 `bool` fields.
//   - Shared `MakeJitAsmError(...)` formatter for AsmJit emission failures.
// =============================================================================

#include <asmjit/core.h>

#include <cstddef>
#include <cstdint>

#include "core/cpu_state.hpp"
#include "core/status.hpp"
#include "jit/tb_types.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism::jit_abi {

// Verified byte offsets into `CpuState` for single-instruction `[base + off]`
// access (`x19` on ARM64, `r12` on x86_64).
inline constexpr int32_t kPcOffset = static_cast<int32_t>(offsetof(CpuState, pc));
inline constexpr int32_t kExecBudgetOffset = static_cast<int32_t>(offsetof(CpuState, exec_budget));
inline constexpr int32_t kSliceStartBudgetOffset =
    static_cast<int32_t>(offsetof(CpuState, slice_start_budget));
inline constexpr int32_t kInstretOffset = static_cast<int32_t>(offsetof(CpuState, instret));
inline constexpr int32_t kReservationValidOffset =
    static_cast<int32_t>(offsetof(CpuState, reservation_valid));
inline constexpr int32_t kTrapPendingOffset =
    static_cast<int32_t>(offsetof(CpuState, trap_pending));
inline constexpr int32_t kDebugExitPendingOffset =
    static_cast<int32_t>(offsetof(CpuState, debug_exit_pending));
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

// Inline SoftTLB and JumpCache geometry invariants shared by both backends.
static_assert(sizeof(SoftTlbEntry) == 32 && SoftTlb::kSize == 1024,
              "SoftTLB fast path assumes 1024 entries of 32 bytes each");
static_assert(sizeof(JumpCacheEntry) == 16 && kJumpCacheSize == 2048 &&
                  offsetof(JumpCacheEntry, vaddr) == 0 && offsetof(JumpCacheEntry, tb_entry) == 8,
              "JumpCache fast path assumes 2048 entries of 16 bytes {vaddr@0, tb_entry@8}");
static_assert(offsetof(CpuState, gpr) == 0,
              "CpuState::gpr must start at offset 0 for direct [base + reg * 8] access");

// All 13 8-byte/array `CpuState` fields must be 8-byte aligned and fit within
// ARM64's 4 KiB single-instruction scaled `ldr`/`str [x19, #off]` window.
static_assert(kPcOffset % 8 == 0 && kPcOffset + 8 <= 4096,
              "CpuState::pc must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kExecBudgetOffset % 8 == 0 && kExecBudgetOffset + 8 <= 4096,
              "CpuState::exec_budget must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(
    kSliceStartBudgetOffset % 8 == 0 && kSliceStartBudgetOffset + 8 <= 4096,
    "CpuState::slice_start_budget must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kInstretOffset % 8 == 0 && kInstretOffset + 8 <= 4096,
              "CpuState::instret must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kTlbPtrOffset % 8 == 0 && kTlbPtrOffset + 8 <= 4096,
              "CpuState::tlb_ptr must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kJumpCachePtrOffset % 8 == 0 && kJumpCachePtrOffset + 8 <= 4096,
              "CpuState::jump_cache_ptr must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kExitReasonOffset % 8 == 0 && kExitReasonOffset + 8 <= 4096,
              "CpuState::exit_reason must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kExitSlotAddrOffset % 8 == 0 && kExitSlotAddrOffset + 8 <= 4096,
              "CpuState::exit_slot_addr must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kNextPcOffset % 8 == 0 && kNextPcOffset + 8 <= 4096,
              "CpuState::next_pc must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kPcPageBaseOffset % 8 == 0 && kPcPageBaseOffset + 8 <= 4096,
              "CpuState::pc_page_base must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kTlbHitsOffset % 8 == 0 && kTlbHitsOffset + 8 <= 4096,
              "CpuState::tlb_hits must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(
    kIndirectCacheHitsOffset % 8 == 0 && kIndirectCacheHitsOffset + 8 <= 4096,
    "CpuState::indirect_cache_hits must be 8-byte aligned and fit single-insn [x19, #off]");
static_assert(kFprOffset % 8 == 0 && kFprOffset + 8 <= 4096 &&
                  kFprOffset + static_cast<int32_t>(kNumFprs) * 8 <= 4096,
              "CpuState::fpr must be 8-byte aligned and fit single-insn [x19, #off]");

// All 3 1-byte `bool` flags must fit ARM64's unsigned 12-bit byte-offset `ldrb`/`strb`.
static_assert(kReservationValidOffset <= 4095,
              "CpuState::reservation_valid must fit ARM64 single-insn ldrb/strb [x19, #off]");
static_assert(kTrapPendingOffset <= 4095,
              "CpuState::trap_pending must fit ARM64 single-insn ldrb/strb [x19, #off]");
static_assert(kDebugExitPendingOffset <= 4095,
              "CpuState::debug_exit_pending must fit ARM64 single-insn ldrb/strb [x19, #off]");

// Formats a consistent `Status` for any AsmJit assembly or code-buffer error.
inline Status MakeJitAsmError(const char* component, asmjit::Error err, const char* op) {
  return Status::Errorf(ErrorCode::JIT_ERROR, "{}: {} failed ({})", component, op,
                        asmjit::DebugUtils::errorAsString(err));
}

}  // namespace prism::jit_abi
