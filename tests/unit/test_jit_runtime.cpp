// =============================================================================
// tests/unit/test_jit_runtime.cpp — Unit Tests for JIT Memory, CodeCache, & Trampoline
// =============================================================================

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(PRISM_HOST_ARM64)
#include <asmjit/a64.h>
#elif defined(PRISM_HOST_X86_64)
#include <asmjit/x86.h>
#endif

#include "core/cpu_state.hpp"
#include "core/runtime_helpers.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "ir/ir_block.hpp"
#include "ir/ir_builder.hpp"
#include "ir/ir_verifier.hpp"
#if defined(PRISM_HOST_ARM64)
#include "jit/arm64/arm64_backend.hpp"
#include "jit/arm64/trampoline.hpp"
#elif defined(PRISM_HOST_X86_64)
#include "jit/x86_64/trampoline.hpp"
#include "jit/x86_64/x86_64_backend.hpp"
#endif
#include "jit/code_cache.hpp"
#include "jit/jit_backend.hpp"
#include "jit/jit_memory.hpp"
#include "jit/jit_target.hpp"
#include "jit/jit_trampoline.hpp"
#include "jit/reg_alloc.hpp"
#include "jit/target_reg_info.hpp"
#include "jit/tb_cache.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

#if defined(PRISM_HOST_ARM64)

// Helper to emit a full 64-bit constant into `rd` via `movz`/`movk` using
// `asmjit::a64::Assembler` (never `Compiler`).
void EmitMovU64(asmjit::a64::Assembler& a, const asmjit::a64::GpX& rd, uint64_t val) {
  a.movz(rd, static_cast<uint32_t>(val & 0xFFFFULL), 0);
  if ((val >> 16) != 0) {
    a.movk(rd, static_cast<uint32_t>((val >> 16) & 0xFFFFULL), 16);
  }
  if ((val >> 32) != 0) {
    a.movk(rd, static_cast<uint32_t>((val >> 32) & 0xFFFFULL), 32);
  }
  if ((val >> 48) != 0) {
    a.movk(rd, static_cast<uint32_t>((val >> 48) & 0xFFFFULL), 48);
  }
}

// Emits an `extern` sequence that jumps to `trampoline.exit_epilogue_addr()` via `x16`.
void EmitJumpToExit(asmjit::a64::Assembler& a, const prism::Arm64Trampoline& trampoline) {
  const uint64_t exit_addr = reinterpret_cast<uint64_t>(trampoline.ExitEpilogueAddr());
  EmitMovU64(a, asmjit::a64::x16, exit_addr);
  a.br(asmjit::a64::x16);
}

// Assembles `a` cleanly into a contiguous byte vector ready for `CodeCache::emit`.
std::vector<uint8_t> FinalizeBytes(asmjit::CodeHolder& code) {
  EXPECT_EQ(code.flatten(), asmjit::kErrorOk);
  EXPECT_EQ(code.resolveUnresolvedLinks(), asmjit::kErrorOk);
  const size_t size = code.codeSize();
  std::vector<uint8_t> bytes(size);
  EXPECT_EQ(code.copyFlattenedData(bytes.data(), size), asmjit::kErrorOk);
  return bytes;
}

// Shared observation record filled by `extern "C"` callback invoked from JIT code.
struct AbiCallbackLog {
  uint32_t call_count = 0;
  prism::CpuState* seen_cpu = nullptr;
  uint64_t seen_arg1 = 0;
  uintptr_t seen_frame_addr = 0;
  uintptr_t seen_sp = 0;
  bool frame_aligned_16 = false;
  bool sp_aligned_16 = false;
};

AbiCallbackLog g_abi_log{};

extern "C" uint64_t VerifyAbiAndAlignmentCb(prism::CpuState* cpu, uint64_t arg1) {
  uintptr_t frame_addr = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
  uintptr_t sp_val = 0;
  asm volatile("mov %0, sp" : "=r"(sp_val));

  // Clobber volatile / caller-saved registers and apply stack pressure in C++
  // while leaving AAPCS64 callee-saved registers (`x19`–`x28`) and the caller's
  // 512-byte spill area untouched.
  volatile uint64_t scratch_locals[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  uint64_t mix = 0;
  for (uint64_t v : scratch_locals) {
    mix ^= v * 0x9E3779B97F4A7C15ULL;
  }

  g_abi_log.call_count += 1;
  g_abi_log.seen_cpu = cpu;
  g_abi_log.seen_arg1 = arg1;
  g_abi_log.seen_frame_addr = frame_addr;
  g_abi_log.seen_sp = sp_val;
  g_abi_log.frame_aligned_16 = (frame_addr % 16U) == 0U;
  g_abi_log.sp_aligned_16 = (sp_val % 16U) == 0U;

  return arg1 + 0x100ULL + (mix & 0ULL);
}

#endif  // defined(PRISM_HOST_ARM64)

class MockJitBackend final : public prism::JitBackend {
 public:
  prism::HostArch Arch() const noexcept override { return prism::HostArch::ARM64; }

  prism::Result<prism::CompiledTb> Compile(const prism::IrBlock& block,
                                           prism::CodeCache& cache) override {
    prism::CompiledTb tb{};
    const uint32_t nop_insn = 0xD503201FU;
    tb.entry = cache.Emit(reinterpret_cast<const uint8_t*>(&nop_insn), sizeof(nop_insn), 16);
    tb.code_size = sizeof(nop_insn);
    tb.start_pc = block.start_pc;
    tb.guest_insns = block.guest_insn_count;
    return tb;
  }

  prism::Status PatchDirectJump(prism::CodeCache& cache, void* patch_addr, void* target_entry,
                                prism::PatchBackup* out_backup = nullptr) override {
    (void)target_entry;
    if (out_backup != nullptr && out_backup->Empty()) {
      const prism::Status read_st =
          cache.ReadBytes(patch_addr, out_backup->bytes.data(), sizeof(uint32_t));
      if (!read_st.IsOk()) {
        return read_st;
      }
      out_backup->size = static_cast<uint8_t>(sizeof(uint32_t));
    }
    const uint32_t nop_insn = 0xD503201FU;
    return cache.PatchBytes(patch_addr, &nop_insn, sizeof(nop_insn));
  }
};

TEST(JitRuntimeTest, JitMemoryAllocationNestedWriteScopeAndMoveSemantics) {
  // Zero-byte allocation produces an empty region cleanly.
  {
    auto empty_res = prism::JitMemory::Create(0);
    ASSERT_TRUE(empty_res.IsOk()) << empty_res.GetStatus().Message();
    const prism::JitMemory& empty = empty_res.Value();
    EXPECT_EQ(empty.ExecBase(), nullptr);
    EXPECT_EQ(empty.WritableBase(), nullptr);
    EXPECT_EQ(empty.ToWritable(nullptr), nullptr);
    EXPECT_EQ(empty.Size(), 0U);
  }

  const long raw_page = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(raw_page, 0L);
  const size_t page_size = static_cast<size_t>(raw_page);

  // Small allocation rounds up to host OS page size (16 KiB on Apple Silicon).
  auto mem_res = prism::JitMemory::Create(64);
  ASSERT_TRUE(mem_res.IsOk()) << mem_res.GetStatus().Message();
  prism::JitMemory mem = std::move(mem_res).Value();
  ASSERT_NE(mem.ExecBase(), nullptr);
  ASSERT_NE(mem.WritableBase(), nullptr);
  EXPECT_GE(mem.Size(), 64U);
  EXPECT_EQ(mem.Size() % page_size, 0U);

  // `ToWritable()` maps valid executable offsets into the writable view and
  // rejects out-of-range pointers.
  EXPECT_EQ(mem.ToWritable(mem.ExecBase()), mem.WritableBase());
  EXPECT_EQ(mem.ToWritable(mem.ExecBase() + 16), mem.WritableBase() + 16);
  EXPECT_EQ(mem.ToWritable(mem.ExecBase() + mem.Size()), nullptr);
  EXPECT_EQ(mem.ToWritable(nullptr), nullptr);

  // Nested `WriteScope`: exiting inner scope must NOT re-enable write-protect
  // while outer scope is still active.
#if defined(PRISM_HOST_ARM64)
  asmjit::CodeHolder code;
  ASSERT_EQ(code.init(asmjit::Environment::host()), asmjit::kErrorOk);
  asmjit::a64::Assembler a(&code);
  a.movz(asmjit::a64::x0, 42);
  a.ret(asmjit::a64::x30);
  const std::vector<uint8_t> fn_bytes = FinalizeBytes(code);
  ASSERT_EQ(fn_bytes.size(), 8U);

  {
    prism::JitMemory::WriteScope outer(mem);
    {
      prism::JitMemory::WriteScope inner(mem);
      std::memcpy(mem.WritableBase(), fn_bytes.data(), 4);
    }
    // Outer scope is STILL open: writing the second instruction must succeed.
    std::memcpy(mem.WritableBase() + 4, fn_bytes.data() + 4, 4);
  }
  prism::JitMemory::InvalidateIcache(mem.ExecBase(), fn_bytes.size());

  using Fn = uint64_t (*)();
  Fn fn = reinterpret_cast<Fn>(mem.ExecBase());
  EXPECT_EQ(fn(), 42ULL);
#elif defined(PRISM_HOST_X86_64)
  asmjit::CodeHolder code;
  ASSERT_EQ(code.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
  asmjit::x86::Assembler a(&code);
  a.mov(asmjit::x86::eax, 42);
  a.ret();
  ASSERT_EQ(code.flatten(), asmjit::kErrorOk);
  ASSERT_EQ(code.resolveUnresolvedLinks(), asmjit::kErrorOk);
  const size_t fn_size = code.codeSize();
  ASSERT_GE(fn_size, 2U);
  std::vector<uint8_t> fn_bytes(fn_size);
  ASSERT_EQ(code.copyFlattenedData(fn_bytes.data(), fn_size), asmjit::kErrorOk);

  const size_t split = fn_size / 2U;
  {
    prism::JitMemory::WriteScope outer(mem);
    {
      prism::JitMemory::WriteScope inner(mem);
      std::memcpy(mem.WritableBase(), fn_bytes.data(), split);
    }
    // Outer scope is STILL open: writing the remaining bytes must succeed.
    std::memcpy(mem.WritableBase() + split, fn_bytes.data() + split, fn_size - split);
  }
  prism::JitMemory::InvalidateIcache(mem.ExecBase(), fn_bytes.size());

  using Fn = uint64_t (*)();
  Fn fn = reinterpret_cast<Fn>(mem.ExecBase());
  EXPECT_EQ(fn(), 42ULL);
#else
  const std::array<uint8_t, 8> pattern{0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
  {
    prism::JitMemory::WriteScope outer(mem);
    {
      prism::JitMemory::WriteScope inner(mem);
      std::memcpy(mem.WritableBase(), pattern.data(), 4);
    }
    std::memcpy(mem.WritableBase() + 4, pattern.data() + 4, 4);
  }
  prism::JitMemory::InvalidateIcache(mem.ExecBase(), pattern.size());
  EXPECT_EQ(std::memcmp(mem.ExecBase(), pattern.data(), pattern.size()), 0);
#endif

  // Move constructor and move assignment transfer ownership cleanly.
  uint8_t* const expected_exec = mem.ExecBase();
  uint8_t* const expected_write = mem.WritableBase();
  const size_t expected_size = mem.Size();
  prism::JitMemory moved(std::move(mem));
  EXPECT_EQ(mem.ExecBase(), nullptr);
  EXPECT_EQ(mem.WritableBase(), nullptr);
  EXPECT_EQ(mem.Size(), 0U);
  EXPECT_EQ(moved.ExecBase(), expected_exec);
  EXPECT_EQ(moved.WritableBase(), expected_write);
  EXPECT_EQ(moved.Size(), expected_size);

  auto moved_into_res = prism::JitMemory::Create(1);
  ASSERT_TRUE(moved_into_res.IsOk()) << moved_into_res.GetStatus().Message();
  prism::JitMemory moved_into = std::move(moved_into_res).Value();
  moved_into = std::move(moved);
  EXPECT_EQ(moved.ExecBase(), nullptr);
  EXPECT_EQ(moved.WritableBase(), nullptr);
  EXPECT_EQ(moved.Size(), 0U);
  EXPECT_EQ(moved_into.ExecBase(), expected_exec);
  EXPECT_EQ(moved_into.WritableBase(), expected_write);
  EXPECT_EQ(moved_into.Size(), expected_size);
}

TEST(JitRuntimeTest, CodeCacheEmitAlignmentCapacityAndPatchGuards) {
  auto cache_res = prism::CodeCache::Create(64);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();
  EXPECT_EQ(cache.CapacityBytes(), 64U);
  EXPECT_EQ(cache.UsedBytes(), 0U);
  EXPECT_EQ(cache.RemainingBytes(), 64U);

  const std::array<uint8_t, 4> insn_a{0x1F, 0x20, 0x03, 0xD5};  // NOP
  uint8_t* p0 = cache.Emit(insn_a.data(), insn_a.size(), 16);
  ASSERT_NE(p0, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p0) % 16U, 0U);
  EXPECT_EQ(cache.UsedBytes(), 4U);
  EXPECT_TRUE(cache.Contains(p0));

  // Emitting with `align = 32` pads `used_` from 4 to 32, then appends 4 -> 36.
  uint8_t* p1 = cache.Emit(insn_a.data(), insn_a.size(), 32);
  ASSERT_NE(p1, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p1) % 32U, 0U);
  EXPECT_EQ(p1 - p0, 32);
  EXPECT_EQ(cache.UsedBytes(), 36U);

  // Exceeding remaining capacity (`28` bytes) returns `nullptr` without mutation.
  const std::vector<uint8_t> too_big(32, 0x00);
  EXPECT_EQ(cache.Emit(too_big.data(), too_big.size(), 16), nullptr);
  EXPECT_EQ(cache.UsedBytes(), 36U);

  // `PatchBytes` / `ReadBytes` reject null pointers, zero lengths, and out-of-range spans.
  const std::array<uint8_t, 5> x86_jmp{0xE9, 0x11, 0x22, 0x33, 0x44};
  EXPECT_EQ(cache.PatchBytes(nullptr, x86_jmp.data(), x86_jmp.size()).Code(),
            prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(cache.PatchBytes(p0, nullptr, 4).Code(), prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(cache.PatchBytes(p0, x86_jmp.data(), 0).Code(), prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_EQ(cache.PatchBytes(p1 + 4, x86_jmp.data(), 1).Code(), prism::ErrorCode::OUT_OF_RANGE);
  EXPECT_EQ(cache.PatchBytes(p1 + 1, x86_jmp.data(), 4).Code(), prism::ErrorCode::OUT_OF_RANGE);

  uint8_t outside_buf[8]{};
  EXPECT_EQ(cache.PatchBytes(outside_buf, x86_jmp.data(), 4).Code(),
            prism::ErrorCode::OUT_OF_RANGE);
  EXPECT_FALSE(cache.ContainsActiveSpan(p0, 0));
  EXPECT_FALSE(cache.ContainsActiveSpan(p1 + 4, 0));

  // Unaligned 5-byte variable-length patching (`x86_64` `jmp rel32` style) succeeds
  // inside active emitted bytes, including when nested inside `BeginBatchPatch()`.
  {
    auto batch = cache.BeginBatchPatch();
    ASSERT_TRUE(cache.PatchBytes(p0 + 1, x86_jmp.data(), x86_jmp.size()).IsOk());
  }
  std::array<uint8_t, 5> read_back{};
  ASSERT_TRUE(cache.ReadBytes(p0 + 1, read_back.data(), read_back.size()).IsOk());
  EXPECT_EQ(read_back, x86_jmp);
}

// Host-agnostic contract check for `CompiledTb` metadata defaults and the
// `JitBackend` virtual interface (`Compile` + `PatchDirectJump`).
TEST(JitRuntimeTest, CompiledTbAndJitBackendInterface) {
  auto cache_res = prism::CodeCache::Create(4096);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();
  MockJitBackend backend;

  prism::IrBlock block{};
  block.start_pc = 0x80000000ULL;
  block.guest_insn_count = 4;

  const auto tb_res = backend.Compile(block, cache);
  ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
  const prism::CompiledTb& tb = tb_res.Value();
  EXPECT_NE(tb.entry, nullptr);
  EXPECT_EQ(tb.code_size, 4U);
  EXPECT_EQ(tb.start_pc, 0x80000000ULL);
  EXPECT_EQ(tb.guest_insns, 4U);
  EXPECT_EQ(tb.exit_patch_addrs[0], nullptr);
  EXPECT_EQ(tb.exit_patch_addrs[1], nullptr);

  ASSERT_TRUE(backend.PatchDirectJump(cache, tb.entry, tb.entry).IsOk());
}

#if defined(PRISM_HOST_ARM64)

TEST(JitRuntimeTest, TrampolineAbiAlignmentSpillSlotsAndCallback) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  g_abi_log = AbiCallbackLog{};

  prism::CpuState cpu{};
  cpu.gpr[1] = 0x1000ULL;
  cpu.exec_budget = 50ULL;

  // Build an ARM64 snippet that:
  // 1. Populates callee-saved registers `x21..x27` with sentinel constants.
  // 2. Writes sentinel values to the bottom `[sp, #0]` and top
  //    `[sp, #kSpillFrameBytes - 8]` (`[sp, #504]`) of the trampoline spill area.
  // 3. Reads `cpu.gpr[1]` from `[x19, #8]`, adds `0x23`, passes `(x19, x1)` to
  //    `verify_abi_and_alignment_cb` via `blr x16`.
  // 4. Verifies `x21..x27` and spill slots `[sp, #0]` & `[sp, #504]` survived
  //    the C++ call intact, storing diagnostics into `cpu.gpr[2]` & `cpu.gpr[3]`.
  // 5. Mutates `cpu.gpr[1]` via `[x19, #8]`, decrements `x20` (`exec_budget`)
  //    by 7, and branches to `trampoline.exit_epilogue_addr()`.
  asmjit::CodeHolder code;
  ASSERT_EQ(code.init(asmjit::Environment::host()), asmjit::kErrorOk);
  asmjit::a64::Assembler a(&code);

  const asmjit::a64::GpX callee_regs[] = {
      asmjit::a64::x21, asmjit::a64::x22, asmjit::a64::x23, asmjit::a64::x24,
      asmjit::a64::x25, asmjit::a64::x26, asmjit::a64::x27,
  };
  for (size_t i = 0; i < 7; ++i) {
    EmitMovU64(a, callee_regs[i], 0xAA00000000000010ULL + i);
  }

  constexpr uint64_t kSpillLowMagic = 0x1122334455667788ULL;
  constexpr uint64_t kSpillHighMagic = 0x8877665544332211ULL;
  constexpr int32_t kMaxSpillOffset =
      static_cast<int32_t>(prism::Arm64Trampoline::kSpillFrameBytes) - 8;
  static_assert(kMaxSpillOffset == 504, "Expected 512-byte spill frame top slot at #504");

  EmitMovU64(a, asmjit::a64::x9, kSpillLowMagic);
  a.str(asmjit::a64::x9, asmjit::a64::ptr(asmjit::a64::sp, 0));
  EmitMovU64(a, asmjit::a64::x10, kSpillHighMagic);
  a.str(asmjit::a64::x10, asmjit::a64::ptr(asmjit::a64::sp, kMaxSpillOffset));

  // Read `cpu.gpr[1]` via `x19` (`[x19, #8]`), prepare C-ABI args `(x0 = x19, x1 = gpr[1] +
  // 0x23)`.
  a.ldr(asmjit::a64::x1, asmjit::a64::ptr(asmjit::a64::x19, 8));
  a.add(asmjit::a64::x1, asmjit::a64::x1, 0x23);
  a.mov(asmjit::a64::x0, asmjit::a64::x19);
  EmitMovU64(a, asmjit::a64::x16, reinterpret_cast<uint64_t>(&VerifyAbiAndAlignmentCb));
  a.blr(asmjit::a64::x16);

  // Persist callback return value (`x0`) into `cpu.gpr[1]` (`[x19, #8]`).
  a.str(asmjit::a64::x0, asmjit::a64::ptr(asmjit::a64::x19, 8));

  // Combine `[sp, #0] ^ [sp, #504]` into `cpu.gpr[2]` (`[x19, #16]`) to prove
  // the spill frame was preserved across the C++ callback.
  a.ldr(asmjit::a64::x9, asmjit::a64::ptr(asmjit::a64::sp, 0));
  a.ldr(asmjit::a64::x10, asmjit::a64::ptr(asmjit::a64::sp, kMaxSpillOffset));
  a.eor(asmjit::a64::x11, asmjit::a64::x9, asmjit::a64::x10);
  a.str(asmjit::a64::x11, asmjit::a64::ptr(asmjit::a64::x19, 16));

  // XOR `x21..x27` together into `cpu.gpr[3]` (`[x19, #24]`) to verify all 7
  // allocatable callee-saved registers survived the C++ call.
  a.eor(asmjit::a64::x12, asmjit::a64::x21, asmjit::a64::x22);
  a.eor(asmjit::a64::x12, asmjit::a64::x12, asmjit::a64::x23);
  a.eor(asmjit::a64::x12, asmjit::a64::x12, asmjit::a64::x24);
  a.eor(asmjit::a64::x12, asmjit::a64::x12, asmjit::a64::x25);
  a.eor(asmjit::a64::x12, asmjit::a64::x12, asmjit::a64::x26);
  a.eor(asmjit::a64::x12, asmjit::a64::x12, asmjit::a64::x27);
  a.str(asmjit::a64::x12, asmjit::a64::ptr(asmjit::a64::x19, 24));

  // Decrement `x20` (`exec_budget`) by 7 and jump to shared `exit_epilogue`.
  a.sub(asmjit::a64::x20, asmjit::a64::x20, 7);
  EmitJumpToExit(a, trampoline);

  const std::vector<uint8_t> bytes = FinalizeBytes(code);
  uint8_t* entry = cache.Emit(bytes.data(), bytes.size(), 16);
  ASSERT_NE(entry, nullptr);

  const prism::Status bad_enter = trampoline.Enter(cpu, nullptr);
  EXPECT_FALSE(bad_enter.IsOk());
  EXPECT_EQ(bad_enter.Code(), prism::ErrorCode::INVALID_ARGUMENT);

  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());

  EXPECT_EQ(g_abi_log.call_count, 1U);
  EXPECT_EQ(g_abi_log.seen_cpu, &cpu);
  EXPECT_EQ(g_abi_log.seen_arg1, 0x1023ULL);
  EXPECT_TRUE(g_abi_log.frame_aligned_16)
      << "frame address 0x" << std::hex << g_abi_log.seen_frame_addr << " is not 16-byte aligned";
  EXPECT_TRUE(g_abi_log.sp_aligned_16)
      << "sp 0x" << std::hex << g_abi_log.seen_sp << " is not 16-byte aligned";

  EXPECT_EQ(cpu.gpr[1], 0x1123ULL);
  EXPECT_EQ(cpu.gpr[2], kSpillLowMagic ^ kSpillHighMagic);
  uint64_t expected_callee_xor = 0;
  for (size_t i = 0; i < 7; ++i) {
    expected_callee_xor ^= (0xAA00000000000010ULL + i);
  }
  EXPECT_EQ(cpu.gpr[3], expected_callee_xor);
  EXPECT_EQ(cpu.exec_budget, 43ULL);
}

TEST(JitRuntimeTest, PatchBytesUpdatesExecutedCodeWithICacheInvalidation) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  asmjit::CodeHolder code;
  ASSERT_EQ(code.init(asmjit::Environment::host()), asmjit::kErrorOk);
  asmjit::a64::Assembler a(&code);

  const asmjit::Label patch_label = a.newLabel();
  a.bind(patch_label);
  a.movz(asmjit::a64::x0, 1);  // Encodes as `0xD2800020`
  a.str(asmjit::a64::x0, asmjit::a64::ptr(asmjit::a64::x19, 8));
  a.sub(asmjit::a64::x20, asmjit::a64::x20, 1);
  EmitJumpToExit(a, trampoline);

  const std::vector<uint8_t> bytes = FinalizeBytes(code);
  const size_t patch_offset = static_cast<size_t>(code.labelOffsetFromBase(patch_label));
  uint8_t* entry = cache.Emit(bytes.data(), bytes.size(), 16);
  ASSERT_NE(entry, nullptr);

  uint32_t original_insn = 0;
  ASSERT_TRUE(cache.ReadBytes(entry + patch_offset, &original_insn, sizeof(original_insn)).IsOk());
  EXPECT_EQ(original_insn, 0xD2800020U);  // `MOVZ x0, #1`

  prism::CpuState cpu{};
  cpu.exec_budget = 100ULL;
  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());
  EXPECT_EQ(cpu.gpr[1], 1ULL);
  EXPECT_EQ(cpu.exec_budget, 99ULL);

  // Patch `MOVZ x0, #1` -> `MOVZ x0, #2` (`0xD2800040`) in place under W^X + icache flush.
  constexpr uint32_t kMovzX0Imm2 = 0xD2800040U;
  ASSERT_TRUE(cache.PatchBytes(entry + patch_offset, &kMovzX0Imm2, sizeof(kMovzX0Imm2)).IsOk());

  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());
  EXPECT_EQ(cpu.gpr[1], 2ULL);
  EXPECT_EQ(cpu.exec_budget, 98ULL);
}

TEST(JitRuntimeTest, CodeCacheResetPreservesDedicatedTrampolineMemory) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  EXPECT_FALSE(cache.Contains(trampoline.ExitEpilogueAddr()));

  auto emit_set_x1_and_exit = [&](uint16_t val, uint16_t budget_cost) -> uint8_t* {
    asmjit::CodeHolder code;
    EXPECT_EQ(code.init(asmjit::Environment::host()), asmjit::kErrorOk);
    asmjit::a64::Assembler a(&code);
    a.movz(asmjit::a64::x0, val);
    a.str(asmjit::a64::x0, asmjit::a64::ptr(asmjit::a64::x19, 8));
    a.sub(asmjit::a64::x20, asmjit::a64::x20, budget_cost);
    EmitJumpToExit(a, trampoline);
    const std::vector<uint8_t> bytes = FinalizeBytes(code);
    return cache.Emit(bytes.data(), bytes.size(), 16);
  };

  prism::CpuState cpu{};
  cpu.exec_budget = 30ULL;

  uint8_t* tb_a = emit_set_x1_and_exit(111, 3);
  ASSERT_NE(tb_a, nullptr);
  EXPECT_GT(cache.UsedBytes(), 0U);
  ASSERT_TRUE(trampoline.Enter(cpu, tb_a).IsOk());
  EXPECT_EQ(cpu.gpr[1], 111ULL);
  EXPECT_EQ(cpu.exec_budget, 27ULL);

  // Reset `CodeCache` (simulating `fence.i` / SMC flush). Trampoline remains valid!
  cache.Reset();
  EXPECT_EQ(cache.UsedBytes(), 0U);

  uint8_t* tb_b = emit_set_x1_and_exit(222, 5);
  ASSERT_NE(tb_b, nullptr);
  EXPECT_EQ(tb_b, tb_a);  // Cache bumped back to base offset 0.
  ASSERT_TRUE(trampoline.Enter(cpu, tb_b).IsOk());
  EXPECT_EQ(cpu.gpr[1], 222ULL);
  EXPECT_EQ(cpu.exec_budget, 22ULL);
}

TEST(JitRuntimeTest, TrampolinePreservesAllCallerCalleeSavedRegisters) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  // Target TB snippet that intentionally overwrites every allocatable
  // callee-saved register (`x21`–`x27`) plus reserved `x28` and scratch/caller
  // registers (`x0`–`x17`), decrements `x20`, and exits via `exit_epilogue_addr()`.
  asmjit::CodeHolder tb_code;
  ASSERT_EQ(tb_code.init(asmjit::Environment::host()), asmjit::kErrorOk);
  asmjit::a64::Assembler tb_a(&tb_code);
  for (uint32_t r = 0; r <= 15; ++r) {
    tb_a.movz(asmjit::a64::x(r), static_cast<uint32_t>(0xBEEF + r));
  }
  for (uint32_t r = 21; r <= 28; ++r) {
    EmitMovU64(tb_a, asmjit::a64::x(r), 0xDEAD000000000000ULL + r);
  }
  tb_a.sub(asmjit::a64::x20, asmjit::a64::x20, 1);
  EmitJumpToExit(tb_a, trampoline);
  const std::vector<uint8_t> tb_bytes = FinalizeBytes(tb_code);
  uint8_t* const tb_entry = cache.Emit(tb_bytes.data(), tb_bytes.size(), 16);
  ASSERT_NE(tb_entry, nullptr);

  // AsmJit caller harness that preloads `x19`–`x28` with deterministic sentinel
  // values, calls `trampoline.enter_entry_addr()` (`x0 = &cpu`, `x1 = tb_entry`),
  // and verifies that every single register `x19`–`x28` comes back intact,
  // returning a bitmask of corrupted registers (`0` means all preserved).
  asmjit::CodeHolder caller_code;
  ASSERT_EQ(caller_code.init(asmjit::Environment::host()), asmjit::kErrorOk);
  asmjit::a64::Assembler a(&caller_code);

  a.stp(asmjit::a64::x29, asmjit::a64::x30, asmjit::a64::ptr_pre(asmjit::a64::sp, -96));
  a.mov(asmjit::a64::x29, asmjit::a64::sp);
  a.stp(asmjit::a64::x19, asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::sp, 16));
  a.stp(asmjit::a64::x21, asmjit::a64::x22, asmjit::a64::ptr(asmjit::a64::sp, 32));
  a.stp(asmjit::a64::x23, asmjit::a64::x24, asmjit::a64::ptr(asmjit::a64::sp, 48));
  a.stp(asmjit::a64::x25, asmjit::a64::x26, asmjit::a64::ptr(asmjit::a64::sp, 64));
  a.stp(asmjit::a64::x27, asmjit::a64::x28, asmjit::a64::ptr(asmjit::a64::sp, 80));

  for (uint32_t r = 19; r <= 28; ++r) {
    EmitMovU64(a, asmjit::a64::x(r), 0xCA11EE0000000000ULL + r);
  }
  // `x0 = &cpu`, `x1 = tb_entry` stay untouched across our loads above.
  EmitMovU64(a, asmjit::a64::x16, reinterpret_cast<uint64_t>(trampoline.EnterEntryAddr()));
  a.blr(asmjit::a64::x16);

  // Accumulate mismatch bitmask into `x0`.
  a.movz(asmjit::a64::x0, 0);
  for (uint32_t r = 19; r <= 28; ++r) {
    const asmjit::Label ok_label = a.newLabel();
    EmitMovU64(a, asmjit::a64::x9, 0xCA11EE0000000000ULL + r);
    a.cmp(asmjit::a64::x(r), asmjit::a64::x9);
    a.b_eq(ok_label);
    a.orr(asmjit::a64::x0, asmjit::a64::x0, uint64_t{1} << r);
    a.bind(ok_label);
  }

  a.ldp(asmjit::a64::x19, asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::sp, 16));
  a.ldp(asmjit::a64::x21, asmjit::a64::x22, asmjit::a64::ptr(asmjit::a64::sp, 32));
  a.ldp(asmjit::a64::x23, asmjit::a64::x24, asmjit::a64::ptr(asmjit::a64::sp, 48));
  a.ldp(asmjit::a64::x25, asmjit::a64::x26, asmjit::a64::ptr(asmjit::a64::sp, 64));
  a.ldp(asmjit::a64::x27, asmjit::a64::x28, asmjit::a64::ptr(asmjit::a64::sp, 80));
  a.ldp(asmjit::a64::x29, asmjit::a64::x30, asmjit::a64::ptr_post(asmjit::a64::sp, 96));
  a.ret(asmjit::a64::x30);

  const std::vector<uint8_t> caller_bytes = FinalizeBytes(caller_code);
  uint8_t* const caller_fn_addr = cache.Emit(caller_bytes.data(), caller_bytes.size(), 16);
  ASSERT_NE(caller_fn_addr, nullptr);

  prism::CpuState cpu{};
  cpu.exec_budget = 10ULL;

  using HarnessFn = uint64_t (*)(prism::CpuState*, void*);
  const auto harness = reinterpret_cast<HarnessFn>(caller_fn_addr);
  const uint64_t corrupted_mask = harness(&cpu, tb_entry);
  EXPECT_EQ(corrupted_mask, 0ULL);
  EXPECT_EQ(cpu.exec_budget, 9);
}

TEST(JitRuntimeTest, TrampolinePinsX21TlbPtrWithNullFallbackAndLazyInstretOvershoot) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  // Emit a tiny TB snippet that records pinned `x21` (`tlb_ptr`) into
  // `cpu.gpr[5]` (`[x19, #40]`), subtracts `4` from signed `x20`
  // (`exec_budget`) without clamping, and exits to `exit_epilogue_addr()`.
  asmjit::CodeHolder code;
  ASSERT_EQ(code.init(asmjit::Environment::host()), asmjit::kErrorOk);
  asmjit::a64::Assembler a(&code);
  a.str(asmjit::a64::x21, asmjit::a64::ptr(asmjit::a64::x19, 40));
  a.subs(asmjit::a64::x20, asmjit::a64::x20, 4);
  EmitJumpToExit(a, trampoline);

  const std::vector<uint8_t> bytes = FinalizeBytes(code);
  uint8_t* const entry = cache.Emit(bytes.data(), bytes.size(), 16);
  ASSERT_NE(entry, nullptr);

  // 1. Non-null `cpu.tlb_ptr`: `x21` equals `cpu.tlb_ptr`, and negative `x20`
  //    overshoot (`1 - 4 = -3`) advances `cpu.instret` by exact `4` while
  //    clamping `cpu.exec_budget` to `0`.
  alignas(32) std::array<uint8_t, 64> fake_tlb{};
  prism::CpuState cpu{};
  cpu.tlb_ptr = fake_tlb.data();
  cpu.exec_budget = 1;
  cpu.instret = 100;

  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());
  EXPECT_EQ(cpu.gpr[5], reinterpret_cast<uint64_t>(fake_tlb.data()));
  EXPECT_EQ(cpu.instret, 104ULL);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(cpu.slice_start_budget, 0);

  // 2. Null `cpu.tlb_ptr`: `x21` must receive a non-null static all-invalid
  //    fallback SoftTLB table (first word == `~0ULL`), while `cpu.tlb_ptr`
  //    remains `nullptr` and `instret` advances accurately again.
  cpu.tlb_ptr = nullptr;
  cpu.gpr[5] = 0;
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());
  EXPECT_EQ(cpu.tlb_ptr, nullptr);
  ASSERT_NE(cpu.gpr[5], 0ULL);
  const auto* fallback_words = reinterpret_cast<const uint64_t*>(cpu.gpr[5]);
  EXPECT_EQ(fallback_words[0], ~uint64_t{0});  // read_tag == kInvalidTlbTag
  EXPECT_EQ(fallback_words[1], ~uint64_t{0});  // write_tag == kInvalidTlbTag
  EXPECT_EQ(cpu.instret, 108ULL);
  EXPECT_EQ(cpu.exec_budget, 6);
}

TEST(JitRuntimeTest, Arm64BackendReadWriteFprAndLiveNzcvPreservation) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::Arm64Backend backend(trampoline, helpers);

  // Build an IR block that reads `f0` (non-zero!), writes `f31`, computes a
  // `SET_COND` comparison, writes `f0` (must preserve live NZCV flags!), and
  // branches on `SET_COND` dst == 1 to slot 1 (`0x80000020`).
  prism::IrBuilder b(0x80000000ULL);
  const prism::IrTemp v0 = b.EmitReadFpr(0);
  b.EmitWriteFpr(31, v0);
  const prism::IrTemp c1 = b.EmitConst(10ULL);
  const prism::IrTemp c2 = b.EmitConst(20ULL);
  const prism::IrTemp cmp = b.EmitSetCond(prism::CondCode::LT, c1, c2);
  const prism::IrTemp new_f0 = b.EmitConst(0x4009'21FB'5444'2D18ULL);  // pi (f64)
  b.EmitWriteFpr(0, new_f0);
  const prism::IrTemp zero = b.EmitConst(0ULL);
  const size_t br = b.EmitBranchCond(prism::CondCode::NE, cmp, zero, 0);
  b.EmitExitDirect(0, 0x80000010ULL, 1);
  const size_t taken = b.NextInstIndex();
  b.EmitExitDirect(1, 0x80000020ULL, 1);
  b.PatchBranchTarget(br, taken);

  std::string err;
  ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

  auto compiled_res = backend.Compile(b.Block(), cache);
  ASSERT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();

  prism::CpuState cpu{};
  cpu.fpr[0] = 0xFFFF'FFFF'3F80'0000ULL;
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, compiled_res.Value().entry).IsOk());

  EXPECT_EQ(cpu.fpr[31], 0xFFFF'FFFF'3F80'0000ULL);
  EXPECT_EQ(cpu.fpr[0], 0x4009'21FB'5444'2D18ULL);
  EXPECT_EQ(cpu.pc, 0x80000020ULL);
}

TEST(JitRuntimeTest, Arm64BackendLowersFenceToDmbIsh) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::Arm64Backend backend(trampoline, helpers);

  prism::IrBuilder b(0x80000000ULL);
  const prism::IrTemp v = b.EmitConst(77ULL);
  b.EmitWriteGpr(5, v);
  b.EmitFence();
  b.EmitExitDirect(0, 0x80000008ULL, 2);

  std::string err;
  ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

  auto compiled_res = backend.Compile(b.Block(), cache);
  ASSERT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
  const prism::CompiledTb tb = compiled_res.Value();

  // Verify the emitted ARM64 machine code contains `dmb ish` (`0xD5033BBF`).
  constexpr uint32_t kArm64DmbIsh = 0xD503'3BBFU;
  const auto* words = static_cast<const uint32_t*>(tb.entry);
  const size_t num_words = tb.code_size / sizeof(uint32_t);
  bool found_dmb_ish = false;
  for (size_t i = 0; i < num_words; ++i) {
    if (words[i] == kArm64DmbIsh) {
      found_dmb_ish = true;
      break;
    }
  }
  EXPECT_TRUE(found_dmb_ish);

  // Execute the compiled TB and verify architectural side effects.
  prism::CpuState cpu{};
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
  EXPECT_EQ(cpu.gpr[5], 77ULL);
  EXPECT_EQ(cpu.pc, 0x80000008ULL);
}

TEST(JitRuntimeTest, Arm64BackendReuseScratchCleanlyAfterCompileError) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::Arm64Backend backend(trampoline, helpers);

  // 1. Trigger a `VerifyIr` failure (empty block without terminator).
  prism::IrBlock invalid_block{};
  invalid_block.start_pc = 0x80000000ULL;
  auto err_res = backend.Compile(invalid_block, cache);
  ASSERT_FALSE(err_res.IsOk());
  EXPECT_EQ(err_res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);

  // 2. Subsequent valid compiles reusing the same soft-reset `CodeHolder` and
  //    scratch buffers must succeed cleanly with exact execution results.
  for (uint64_t val : {123ULL, 456ULL}) {
    prism::IrBuilder b(0x80000000ULL + val * 4ULL);
    const prism::IrTemp c = b.EmitConst(val);
    b.EmitWriteGpr(10, c);
    b.EmitExitDirect(0, 0x80000100ULL, 1);

    auto ok_res = backend.Compile(b.Block(), cache);
    ASSERT_TRUE(ok_res.IsOk()) << ok_res.GetStatus().Message();

    prism::CpuState cpu{};
    cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu, ok_res.Value().entry).IsOk());
    EXPECT_EQ(cpu.gpr[10], val);
    EXPECT_EQ(cpu.pc, 0x80000100ULL);
  }
}

TEST(JitRuntimeTest, Arm64BackendRejectsOverflowedBlockEvenWithoutVerifyIr) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  // Mirror production `Machine::Create` config where `verify_ir` is disabled.
  prism::Arm64BackendConfig cfg{};
  cfg.verify_ir = false;
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::Arm64Backend backend(trampoline, helpers, cfg);

  prism::IrBlock overflow_block{};
  overflow_block.start_pc = 0x8000'0000ULL;
  overflow_block.temp_count = 4U;
  overflow_block.temp_overflow = true;

  prism::IrInst bad{};
  bad.op = prism::IrOp::CONST_I64;
  bad.dst = prism::kInvalidTemp;
  bad.imm = 42ULL;
  overflow_block.insts.push_back(bad);

  const auto res = backend.Compile(overflow_block, cache);
  ASSERT_FALSE(res.IsOk());
  EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
}

TEST(JitRuntimeTest, Arm64BackendExitTrapEmitsZeroDirectPatchSlots) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::Arm64Backend backend(trampoline, helpers);

  // Synthetic no-op helper that leaves `trap_pending == false`, ensuring the
  // trailing `EXIT_TRAP` path itself still exits cleanly via `JitExitReason::TRAP`
  // and retires `insns_so_far` consistently with `RunIrBlock`.
  static auto noop_helper =
      +[](prism::CpuState*, uint64_t, uint64_t, uint64_t, uint64_t) -> uint64_t { return 0ULL; };

  prism::IrBuilder b(0x8000'0000ULL);
  (void)b.EmitCallHelper(reinterpret_cast<void*>(noop_helper), {}, false);
  b.EmitExitTrap(3);

  auto compiled_res = backend.Compile(b.Block(), cache);
  ASSERT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
  const prism::CompiledTb tb = compiled_res.Value();

  // `EXIT_TRAP` must not allocate any direct-chaining patch slots or dead stubs.
  EXPECT_EQ(tb.exit_patch_addrs[0], nullptr);
  EXPECT_EQ(tb.exit_patch_addrs[1], nullptr);

  prism::CpuState cpu{};
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
  EXPECT_EQ(cpu.exit_reason, static_cast<uint64_t>(prism::JitExitReason::TRAP));
  EXPECT_EQ(cpu.instret, 3ULL);
  EXPECT_EQ(cpu.exec_budget, 7);
}

TEST(JitRuntimeTest, Arm64BackendPcRelBackwardCrossPageExitDirect) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::Arm64Backend backend(trampoline, helpers);

  // Compile a PC-relative block at `VA1 = 0x10000020` with two backward
  // cross-page direct exits:
  //   - fallthrough: `0x0FFFF000` (`rel = -0x1000`, shifted-12-bit `sub` fast path)
  //   - taken:       `0x0FFFEFFC` (`rel = -0x1004`, unencodable imm -> `movz/movk + add`)
  prism::IrBuilder b(0x1000'0020ULL);
  b.SetPcRel(true);
  const prism::IrTemp sel = b.EmitReadGpr(5);
  const prism::IrTemp zero = b.EmitConst(0ULL);
  const size_t br = b.EmitBranchCond(prism::CondCode::NE, sel, zero, 0);
  b.EmitExitDirect(0, 0x0FFF'F000ULL, 2);

  const size_t taken = b.NextInstIndex();
  b.EmitExitDirect(1, 0x0FFF'EFFCULL, 2);
  b.PatchBranchTarget(br, taken);

  auto compiled_res = backend.Compile(b.Block(), cache);
  ASSERT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
  const prism::CompiledTb tb = compiled_res.Value();

  // Neither cross-page exit on a `pcrel` TB allocates a direct-chaining slot.
  EXPECT_EQ(tb.exit_patch_addrs[0], nullptr);
  EXPECT_EQ(tb.exit_patch_addrs[1], nullptr);

  // Relocate to `VA2 = 0x30000000` and execute fallthrough (`rel = -0x1000`).
  prism::CpuState cpu1{};
  cpu1.pc_page_base = 0x3000'0000ULL;
  cpu1.gpr[5] = 0ULL;
  cpu1.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu1, tb.entry).IsOk());
  EXPECT_EQ(cpu1.next_pc, 0x2FFF'F000ULL);
  EXPECT_EQ(cpu1.instret, 2ULL);

  // Relocate to `VA3 = 0x40000000` and execute taken (`rel = -0x1004`).
  prism::CpuState cpu2{};
  cpu2.pc_page_base = 0x4000'0000ULL;
  cpu2.gpr[5] = 1ULL;
  cpu2.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu2, tb.entry).IsOk());
  EXPECT_EQ(cpu2.next_pc, 0x3FFF'EFFCULL);
  EXPECT_EQ(cpu2.instret, 2ULL);
}

TEST(JitRuntimeTest, Arm64BackendSpilledSoftTlbFastPathAndEdgeMisses) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  // Spy slow-path memory helpers that count invocations and record the last
  // `(vaddr, val)` pair instead of faulting, allowing us to distinguish exact
  // inline SoftTLB hits from slow-path misses across edge virtual addresses.
  struct SlowSpy {
    uint32_t load_calls = 0;
    uint32_t store_calls = 0;
    uint64_t last_load_va = 0;
    uint64_t last_store_va = 0;
    uint64_t last_store_val = 0;
    uint64_t return_val = 0xCAFE'BABE'DEAD'BEEFULL;
  };
  static SlowSpy g_spy{};
  g_spy = SlowSpy{};

  prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  helpers.load_slow =
      +[](prism::CpuState*, uint64_t vaddr, uint64_t, uint64_t, uint64_t) -> uint64_t {
    ++g_spy.load_calls;
    g_spy.last_load_va = vaddr;
    return g_spy.return_val;
  };
  helpers.store_slow =
      +[](prism::CpuState*, uint64_t vaddr, uint64_t val, uint64_t, uint64_t) -> uint64_t {
    ++g_spy.store_calls;
    g_spy.last_store_va = vaddr;
    g_spy.last_store_val = val;
    return 0ULL;
  };

  prism::Arm64BackendConfig backend_cfg{};
  backend_cfg.enable_inline_stats = true;
  prism::Arm64Backend backend(trampoline, helpers, backend_cfg);

  // Build an IR block with 26 simultaneously live temps (24 pinned + `vaddr` +
  // `store_val`) so linear-scan regalloc is guaranteed to spill `vaddr` into a
  // stack slot before `GUEST_LOAD` and `GUEST_STORE`.
  prism::IrBuilder b(0x8000'0000ULL);
  std::array<prism::IrTemp, 24> pinned{};
  for (size_t i = 0; i < pinned.size(); ++i) {
    pinned[i] = b.EmitReadGpr(static_cast<uint8_t>(1U + i));
  }
  const prism::IrTemp vaddr = b.EmitReadGpr(25);
  const prism::IrTemp store_val = b.EmitReadGpr(26);

  const prism::IrTemp loaded = b.EmitGuestLoad(prism::MemWidth::U64, vaddr);
  b.EmitWriteGpr(27, loaded);
  b.EmitGuestStore(prism::MemWidth::U64, vaddr, store_val);

  // Consume every pinned temp after both memory ops so all 24 stay live across
  // `GUEST_LOAD` and `GUEST_STORE`, then write `vaddr` last so linear-scan
  // regalloc (which spills the furthest-ending active interval) is guaranteed
  // to spill `vaddr` itself rather than one of the `pinned` temps.
  prism::IrTemp sum = pinned[0];
  for (size_t i = 1; i < pinned.size(); ++i) {
    sum = b.EmitAlu(prism::IrOp::ADD, sum, pinned[i]);
  }
  b.EmitWriteGpr(28, sum);
  b.EmitWriteGpr(29, vaddr);
  b.EmitExitDirect(0, 0x8000'0008ULL, 2);

  // Confirm that `vaddr` is actually spilled (otherwise this test wouldn't
  // exercise the spilled `tbnz` + `eor` + `tst` SoftTLB tag-check path).
  const prism::RegAllocResult alloc =
      prism::AllocateRegisters(b.Block(), prism::MakeArm64TargetRegInfo());
  ASSERT_TRUE(alloc.locations[vaddr].is_spilled)
      << "Expected vaddr temp to be spilled under 26-temp register pressure";

  auto compiled_res = backend.Compile(b.Block(), cache);
  ASSERT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
  const prism::CompiledTb tb = compiled_res.Value();

  alignas(4096) std::array<uint8_t, prism::kPageSize> host_page{};
  prism::SoftTlb tlb{};
  tlb.SetActiveBank(prism::TlbBank::MACHINE);

  auto init_cpu = [&](uint64_t va, uint64_t sval) {
    prism::CpuState cpu{};
    cpu.tlb_ptr = tlb.Data();
    cpu.exec_budget = 10;
    uint64_t expected_sum = 0;
    for (size_t i = 0; i < pinned.size(); ++i) {
      cpu.gpr[1 + i] = 0x100ULL + i;
      expected_sum += cpu.gpr[1 + i];
    }
    cpu.gpr[25] = va;
    cpu.gpr[26] = sval;
    return std::pair{cpu, expected_sum};
  };

  // Case 1: Spilled SoftTLB HIT on both load and store (zero slow-path calls).
  constexpr uint64_t kMappedVa = 0x1000'0080ULL;
  constexpr uint64_t kInitialMemVal = 0x1122'3344'5566'7788ULL;
  constexpr uint64_t kStoreVal = 0x99AA'BBCC'DDEE'FF00ULL;
  std::memcpy(host_page.data() + 0x80U, &kInitialMemVal, sizeof(kInitialMemVal));
  tlb.InstallRead(kMappedVa, host_page.data());
  tlb.InstallWrite(kMappedVa, host_page.data());

  {
    auto [cpu, expected_sum] = init_cpu(kMappedVa, kStoreVal);
    ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
    EXPECT_EQ(g_spy.load_calls, 0U);
    EXPECT_EQ(g_spy.store_calls, 0U);
    EXPECT_EQ(cpu.tlb_hits, 2ULL);
    EXPECT_EQ(cpu.gpr[27], kInitialMemVal);
    EXPECT_EQ(cpu.gpr[28], expected_sum);
    EXPECT_EQ(cpu.gpr[29], kMappedVa);

    uint64_t stored_mem = 0;
    std::memcpy(&stored_mem, host_page.data() + 0x80U, sizeof(stored_mem));
    EXPECT_EQ(stored_mem, kStoreVal);
  }

  // Case 2: Wrong-page alias in the same SoftTLB slot (`idx == 0`) MUST miss.
  constexpr uint64_t kAliasVa = kMappedVa + (prism::SoftTlb::kSize * prism::kPageSize);
  {
    auto [cpu, expected_sum] = init_cpu(kAliasVa, 0x1234ULL);
    ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
    EXPECT_EQ(g_spy.load_calls, 1U);
    EXPECT_EQ(g_spy.store_calls, 1U);
    EXPECT_EQ(g_spy.last_load_va, kAliasVa);
    EXPECT_EQ(g_spy.last_store_va, kAliasVa);
    EXPECT_EQ(g_spy.last_store_val, 0x1234ULL);
    EXPECT_EQ(cpu.tlb_hits, 0ULL);
    EXPECT_EQ(cpu.gpr[27], g_spy.return_val);
    EXPECT_EQ(cpu.gpr[28], expected_sum);
    EXPECT_EQ(cpu.gpr[29], kAliasVa);
  }

  // Case 3: High-canonical VA `0xFFFF_FFFF_FFFF_F000` against `kInvalidTlbTag`
  // (`~0ULL`) shares upper bits `[63:12]` with the invalid sentinel and MUST
  // miss via the bit-0 `tbnz` check rather than false-hitting!
  tlb.FlushAll();
  constexpr uint64_t kHighCanonicalVa = 0xFFFF'FFFF'FFFF'F000ULL;
  {
    auto [cpu, expected_sum] = init_cpu(kHighCanonicalVa, 0x5678ULL);
    ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
    EXPECT_EQ(g_spy.load_calls, 2U);
    EXPECT_EQ(g_spy.store_calls, 2U);
    EXPECT_EQ(g_spy.last_load_va, kHighCanonicalVa);
    EXPECT_EQ(g_spy.last_store_va, kHighCanonicalVa);
    EXPECT_EQ(g_spy.last_store_val, 0x5678ULL);
    EXPECT_EQ(cpu.tlb_hits, 0ULL);
    EXPECT_EQ(cpu.gpr[27], g_spy.return_val);
    EXPECT_EQ(cpu.gpr[28], expected_sum);
    EXPECT_EQ(cpu.gpr[29], kHighCanonicalVa);
  }
}

TEST(JitRuntimeTest, Arm64BackendLiveNzcvClearsAcrossNonWhitelistedOp) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::Arm64Backend backend(trampoline, helpers);

  // Case A: Non-whitelisted `DIV` (which clobbers ARM64 NZCV internally via
  // `cmp x, INT64_MIN`) sits between `SET_COND` and `BRANCH_COND`. `LiveNzcv`
  // must auto-clear so the branch tests the materialized boolean temp rather
  // than stale `DIV` flags.
  prism::IrBuilder b_div(0x8000'1000ULL);
  const prism::IrTemp a = b_div.EmitReadGpr(1);
  const prism::IrTemp b = b_div.EmitReadGpr(2);
  const prism::IrTemp x = b_div.EmitReadGpr(3);
  const prism::IrTemp y = b_div.EmitReadGpr(4);
  const prism::IrTemp cond = b_div.EmitSetCond(prism::CondCode::LT, a, b);
  const prism::IrTemp quot = b_div.EmitAlu(prism::IrOp::DIV, x, y);
  b_div.EmitWriteGpr(5, quot);
  const prism::IrTemp zero = b_div.EmitConst(0ULL);
  const size_t br_div = b_div.EmitBranchCond(prism::CondCode::NE, cond, zero, 0);
  b_div.EmitExitDirect(0, 0x8000'1010ULL, 2);
  const size_t taken_div = b_div.NextInstIndex();
  b_div.EmitExitDirect(1, 0x8000'1020ULL, 2);
  b_div.PatchBranchTarget(br_div, taken_div);

  auto tb_div_res = backend.Compile(b_div.Block(), cache);
  ASSERT_TRUE(tb_div_res.IsOk()) << tb_div_res.GetStatus().Message();
  const prism::CompiledTb tb_div = tb_div_res.Value();

  // Discriminating case 1: `a < b` is TRUE (`1 < 5`), while `DIV(-5, 2)`
  // executes `cmp -5, INT64_MIN` leaving `N=0, V=0` (signed `LT` == FALSE!).
  // If `LiveNzcv` had not been cleared across `DIV`, `b.lt` would wrongly fall
  // through to `0x8000'1010` instead of branching to `0x8000'1020`.
  prism::CpuState cpu1{};
  cpu1.gpr[1] = 1ULL;
  cpu1.gpr[2] = 5ULL;
  cpu1.gpr[3] = static_cast<uint64_t>(-5LL);
  cpu1.gpr[4] = 2ULL;
  cpu1.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu1, tb_div.entry).IsOk());
  EXPECT_EQ(cpu1.gpr[5], static_cast<uint64_t>(-2LL));
  EXPECT_EQ(cpu1.next_pc, 0x8000'1020ULL);

  // Discriminating case 2: `a < b` is FALSE (`9 < 2`), while `DIV(INT64_MIN, 2)`
  // executes `cmp INT64_MIN, INT64_MIN` (`Z=1, N=0, V=0`) and then `cmp 2, -1`
  // leaving distinct flags; must still fall through to `0x8000'1010`.
  prism::CpuState cpu2{};
  cpu2.gpr[1] = 9ULL;
  cpu2.gpr[2] = 2ULL;
  cpu2.gpr[3] = uint64_t{1} << 63;
  cpu2.gpr[4] = 2ULL;
  cpu2.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu2, tb_div.entry).IsOk());
  EXPECT_EQ(cpu2.gpr[5], static_cast<uint64_t>(INT64_MIN / 2));
  EXPECT_EQ(cpu2.next_pc, 0x8000'1010ULL);

  // Case B: Whitelisted flag-preserving ops (`WRITE_GPR`, `FENCE`) between
  // `SET_COND` and `BRANCH_COND` preserve live NZCV and still branch accurately.
  prism::IrBuilder b_keep(0x8000'2000ULL);
  const prism::IrTemp c1 = b_keep.EmitReadGpr(1);
  const prism::IrTemp c2 = b_keep.EmitReadGpr(2);
  const prism::IrTemp keep_cond = b_keep.EmitSetCond(prism::CondCode::LT, c1, c2);
  b_keep.EmitWriteGpr(6, keep_cond);
  b_keep.EmitFence();
  const prism::IrTemp zero_keep = b_keep.EmitConst(0ULL);
  const size_t br_keep = b_keep.EmitBranchCond(prism::CondCode::NE, keep_cond, zero_keep, 0);
  b_keep.EmitExitDirect(0, 0x8000'2010ULL, 2);
  const size_t taken_keep = b_keep.NextInstIndex();
  b_keep.EmitExitDirect(1, 0x8000'2020ULL, 2);
  b_keep.PatchBranchTarget(br_keep, taken_keep);

  auto tb_keep_res = backend.Compile(b_keep.Block(), cache);
  ASSERT_TRUE(tb_keep_res.IsOk()) << tb_keep_res.GetStatus().Message();
  const prism::CompiledTb tb_keep = tb_keep_res.Value();

  prism::CpuState cpu3{};
  cpu3.gpr[1] = 3ULL;
  cpu3.gpr[2] = 8ULL;
  cpu3.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu3, tb_keep.entry).IsOk());
  EXPECT_EQ(cpu3.gpr[6], 1ULL);
  EXPECT_EQ(cpu3.next_pc, 0x8000'2020ULL);

  prism::CpuState cpu4{};
  cpu4.gpr[1] = 8ULL;
  cpu4.gpr[2] = 3ULL;
  cpu4.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu4, tb_keep.entry).IsOk());
  EXPECT_EQ(cpu4.gpr[6], 0ULL);
  EXPECT_EQ(cpu4.next_pc, 0x8000'2010ULL);
}

TEST(JitRuntimeTest, SharedHostTrampolineAndBackendFactoryCompileAndRun) {
  // Process-wide shared trampoline returns the exact same singleton pointer on
  // repeated queries and matches `CurrentHostArch()`.
  const auto tramp_res1 = prism::GetSharedHostTrampoline();
  const auto tramp_res2 = prism::GetSharedHostTrampoline();
  ASSERT_TRUE(tramp_res1.IsOk()) << tramp_res1.GetStatus().Message();
  ASSERT_TRUE(tramp_res2.IsOk()) << tramp_res2.GetStatus().Message();
  ASSERT_NE(tramp_res1.Value(), nullptr);
  EXPECT_EQ(tramp_res1.Value(), tramp_res2.Value());
  EXPECT_EQ(tramp_res1.Value()->Arch(), prism::CurrentHostArch());

  const prism::JitTrampoline& trampoline = *tramp_res1.Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  auto backend_res = prism::CreateHostJitBackend(trampoline, helpers);
  ASSERT_TRUE(backend_res.IsOk()) << backend_res.GetStatus().Message();
  std::unique_ptr<prism::JitBackend> backend = std::move(backend_res).Value();
  ASSERT_NE(backend, nullptr);
  EXPECT_EQ(backend->Arch(), prism::CurrentHostArch());

  auto cache_res = prism::CodeCache::Create(64 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  prism::IrBuilder b(0x8000'3000ULL);
  const prism::IrTemp a = b.EmitReadGpr(1);
  const prism::IrTemp c = b.EmitConst(41ULL);
  const prism::IrTemp sum = b.EmitAlu(prism::IrOp::ADD, a, c);
  b.EmitWriteGpr(2, sum);
  b.EmitExitDirect(0, 0x8000'3004ULL, 1);

  auto tb_res = backend->Compile(b.Block(), cache);
  ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();

  prism::CpuState cpu{};
  cpu.gpr[1] = 1ULL;
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, tb_res.Value().entry).IsOk());
  EXPECT_EQ(cpu.gpr[2], 42ULL);
  EXPECT_EQ(cpu.instret, 1ULL);
  EXPECT_EQ(cpu.exec_budget, 9);

  // `PatchDirectJump` error atomicity: failing patches (unaligned or out-of-range
  // target) must leave `*out_backup` completely untouched (`Empty() == true`).
  prism::PatchBackup backup{};
  void* const patch_slot = tb_res.Value().exit_patch_addrs[0];
  ASSERT_NE(patch_slot, nullptr);
  const prism::Status misalign_st = backend->PatchDirectJump(
      cache, static_cast<uint8_t*>(patch_slot) + 1, tb_res.Value().entry, &backup);
  EXPECT_EQ(misalign_st.Code(), prism::ErrorCode::INVALID_ARGUMENT);
  EXPECT_TRUE(backup.Empty());

  void* const far_target =
      reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(patch_slot) + (uintptr_t{1} << 29));
  const prism::Status range_st = backend->PatchDirectJump(cache, patch_slot, far_target, &backup);
  EXPECT_EQ(range_st.Code(), prism::ErrorCode::OUT_OF_RANGE);
  EXPECT_TRUE(backup.Empty());

  // `JitTrampoline::Enter` on a moved-from trampoline returns `JIT_ERROR`.
  auto owned_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(owned_res.IsOk());
  prism::Arm64Trampoline src_tramp = std::move(owned_res).Value();
  prism::Arm64Trampoline dst_tramp(std::move(src_tramp));
  const prism::Status moved_st = src_tramp.Enter(cpu, tb_res.Value().entry);
  EXPECT_EQ(moved_st.Code(), prism::ErrorCode::JIT_ERROR);
  EXPECT_NE(dst_tramp.EnterEntryAddr(), nullptr);
}

namespace {

// Aggressively poisons ARM64 caller-saved scratch registers `x1`–`x15` to
// verify that `MemSlowStub` saves and restores every live caller-saved temp.
[[gnu::noinline]] void ClobberArm64CallerSavedX1ToX15(uint64_t poison) noexcept {
  asm volatile(
      "mov x1, %0\n"
      "mov x2, %0\n"
      "mov x3, %0\n"
      "mov x4, %0\n"
      "mov x5, %0\n"
      "mov x6, %0\n"
      "mov x7, %0\n"
      "mov x8, %0\n"
      "mov x9, %0\n"
      "mov x10, %0\n"
      "mov x11, %0\n"
      "mov x12, %0\n"
      "mov x13, %0\n"
      "mov x14, %0\n"
      "mov x15, %0\n"
      :
      : "r"(poison)
      : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
        "x15");
}

struct ColdSlowStubState {
  uint64_t load_vaddr = 0;
  uint64_t store_vaddr = 0;
  uint64_t store_val = 0;
  uint64_t load_calls = 0;
  uint64_t store_calls = 0;
  uint64_t load_return = 0;
  bool raise_trap_on_load = false;
  uint64_t trap_pc = 0;
};

ColdSlowStubState g_cold_stub_state{};

uint64_t ClobberingLoadSlow(prism::CpuState* cpu, uint64_t vaddr, uint64_t, uint64_t, uint64_t) {
  ++g_cold_stub_state.load_calls;
  g_cold_stub_state.load_vaddr = vaddr;
  if (g_cold_stub_state.raise_trap_on_load) {
    cpu->trap_pending = true;
    cpu->pc = g_cold_stub_state.trap_pc;
    return 0ULL;
  }
  ClobberArm64CallerSavedX1ToX15(0xBAD0'1111'2222'3333ULL);
  return g_cold_stub_state.load_return;
}

uint64_t ClobberingStoreSlow(prism::CpuState*, uint64_t vaddr, uint64_t val, uint64_t, uint64_t) {
  ++g_cold_stub_state.store_calls;
  g_cold_stub_state.store_vaddr = vaddr;
  g_cold_stub_state.store_val = val;
  ClobberArm64CallerSavedX1ToX15(0xBAD1'4444'5555'6666ULL);
  return 0xDEAD'BEEF'CAFE'BABEULL;  // Also clobbers `x0` on return!
}

uint64_t CheckSpAlignmentHelper(prism::CpuState*, uint64_t a0, uint64_t, uint64_t, uint64_t) {
  uint64_t sp_val = 0;
  asm volatile("mov %0, sp" : "=r"(sp_val));
  return ((sp_val & 15ULL) == 0ULL) ? (a0 + 0x55AAULL) : 0ULL;
}

}  // namespace

TEST(JitRuntimeTest, Arm64BackendColdMemSlowStubPreservesLiveCallerSavedIncludingX0) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  helpers.load_slow = &ClobberingLoadSlow;
  helpers.store_slow = &ClobberingStoreSlow;
  prism::Arm64Backend backend(trampoline, helpers);

  // Build an IR block with 12 simultaneously live temps spanning both
  // `GUEST_LOAD` and `GUEST_STORE`. Because ARM64 has only 6 callee-saved
  // registers (`x22`–`x27`), cold-path slow-stub saving keeps all 12 in
  // `x0`–`x15` with zero spills — including `x0` itself!
  prism::IrBuilder b(0x8000'1000ULL);
  std::array<prism::IrTemp, 12> live{};
  for (size_t i = 0; i < live.size(); ++i) {
    live[i] = b.EmitReadGpr(static_cast<prism::RegIdx>(1 + i));
  }

  const size_t load_idx = b.NextInstIndex();
  const prism::IrTemp loaded = b.EmitGuestLoad(prism::MemWidth::U64, live[0]);
  const size_t store_idx = b.NextInstIndex();
  b.EmitGuestStore(prism::MemWidth::U64, live[1], loaded);

  for (size_t i = 0; i < live.size(); ++i) {
    b.EmitWriteGpr(static_cast<prism::RegIdx>(13 + i), live[i]);
  }
  b.EmitWriteGpr(25, loaded);
  b.EmitExitDirect(0, 0x8000'1020ULL, 2);

  std::string err;
  ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

  // Confirm `RegAlloc` placed live crossing temps into `caller_saved` including
  // `x0` (bit 0) with zero spills.
  const prism::RegAllocResult ra =
      prism::AllocateRegisters(b.Block(), prism::MakeArm64TargetRegInfo());
  EXPECT_EQ(ra.spill_bytes_needed, 0U);
  ASSERT_GT(ra.mem_slow_live_caller_masks.size(), store_idx);
  EXPECT_NE(ra.mem_slow_live_caller_masks[load_idx] & 1ULL, 0ULL)
      << "Expected x0 to be live across GUEST_LOAD to test return-value staging";
  EXPECT_EQ(std::popcount(ra.mem_slow_live_caller_masks[load_idx]), 12);
  // Across `store_idx`, `loaded` is also live (written to `gpr[25]` afterward).
  EXPECT_EQ(std::popcount(ra.mem_slow_live_caller_masks[store_idx]), 13);

  auto compiled_res = backend.Compile(b.Block(), cache);
  ASSERT_TRUE(compiled_res.IsOk()) << compiled_res.GetStatus().Message();
  const prism::CompiledTb tb = compiled_res.Value();

  // Case 1: SoftTLB miss (`tlb_ptr == nullptr`) — slow paths clobber `x0..x15`.
  g_cold_stub_state = ColdSlowStubState{};
  g_cold_stub_state.load_return = 0x1122'3344'5566'7788ULL;

  prism::CpuState cpu{};
  cpu.exec_budget = 10;
  for (size_t i = 0; i < live.size(); ++i) {
    cpu.gpr[1 + i] = 0x1000'0000'0000'0000ULL + static_cast<uint64_t>(i + 1) * 0x1000ULL +
                     static_cast<uint64_t>(i);
  }
  ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());

  EXPECT_EQ(g_cold_stub_state.load_calls, 1ULL);
  EXPECT_EQ(g_cold_stub_state.store_calls, 1ULL);
  EXPECT_EQ(g_cold_stub_state.load_vaddr, cpu.gpr[1]);
  EXPECT_EQ(g_cold_stub_state.store_vaddr, cpu.gpr[2]);
  EXPECT_EQ(g_cold_stub_state.store_val, 0x1122'3344'5566'7788ULL);
  EXPECT_EQ(cpu.gpr[25], 0x1122'3344'5566'7788ULL);
  for (size_t i = 0; i < live.size(); ++i) {
    EXPECT_EQ(cpu.gpr[13 + i], cpu.gpr[1 + i]) << "caller-saved temp #" << i << " corrupted";
  }

  // Case 2: SoftTLB fast-path hit — zero slow-path calls, exact RAM transfer.
  alignas(4096) std::array<uint8_t, 4096> ram_page{};
  const uint64_t initial_val = 0xCAFE'BABE'0123'4567ULL;
  std::memcpy(ram_page.data() + 0x40, &initial_val, sizeof(initial_val));

  prism::SoftTlb tlb;
  tlb.InstallRead(0x8000'2000ULL, ram_page.data());
  tlb.InstallWrite(0x8000'2000ULL, ram_page.data());

  g_cold_stub_state = ColdSlowStubState{};
  prism::CpuState cpu_fast{};
  cpu_fast.tlb_ptr = tlb.Data();
  cpu_fast.exec_budget = 10;
  cpu_fast.gpr[1] = 0x8000'2040ULL;  // load address
  cpu_fast.gpr[2] = 0x8000'2080ULL;  // store address
  for (size_t i = 2; i < live.size(); ++i) {
    cpu_fast.gpr[1 + i] = 0xABCD'0000ULL + static_cast<uint64_t>(i);
  }
  ASSERT_TRUE(trampoline.Enter(cpu_fast, tb.entry).IsOk());

  EXPECT_EQ(g_cold_stub_state.load_calls, 0ULL);
  EXPECT_EQ(g_cold_stub_state.store_calls, 0ULL);
  EXPECT_EQ(cpu_fast.gpr[25], initial_val);
  uint64_t stored_in_ram = 0;
  std::memcpy(&stored_in_ram, ram_page.data() + 0x80, sizeof(stored_in_ram));
  EXPECT_EQ(stored_in_ram, initial_val);
  for (size_t i = 0; i < live.size(); ++i) {
    EXPECT_EQ(cpu_fast.gpr[13 + i], cpu_fast.gpr[1 + i]);
  }

  // Case 3: Dead-destination (`IsUnused()`) `GUEST_LOAD` must still execute
  // and raise synchronous guest traps cleanly without corrupting later state.
  prism::IrBuilder b_dead(0x8000'3000ULL);
  const prism::IrTemp addr = b_dead.EmitReadGpr(1);
  const prism::IrTemp dead_dst = b_dead.EmitGuestLoad(prism::MemWidth::U64, addr);
  const prism::IrTemp sentinel = b_dead.EmitConst(0x9999ULL);
  b_dead.EmitWriteGpr(10, sentinel);
  b_dead.EmitExitDirect(0, 0x8000'3008ULL, 2);

  const prism::RegAllocResult ra_dead =
      prism::AllocateRegisters(b_dead.Block(), prism::MakeArm64TargetRegInfo());
  EXPECT_TRUE(ra_dead.locations[dead_dst].IsUnused());

  auto dead_tb_res = backend.Compile(b_dead.Block(), cache);
  ASSERT_TRUE(dead_tb_res.IsOk()) << dead_tb_res.GetStatus().Message();

  g_cold_stub_state = ColdSlowStubState{};
  g_cold_stub_state.raise_trap_on_load = true;
  g_cold_stub_state.trap_pc = 0x8000'9990ULL;

  prism::CpuState cpu_trap{};
  cpu_trap.gpr[1] = 0xDEAD'0000ULL;
  cpu_trap.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu_trap, dead_tb_res.Value().entry).IsOk());

  EXPECT_EQ(g_cold_stub_state.load_calls, 1ULL);
  EXPECT_TRUE(cpu_trap.trap_pending);
  EXPECT_EQ(cpu_trap.exit_reason, static_cast<uint64_t>(prism::JitExitReason::TRAP));
  EXPECT_EQ(cpu_trap.pc, 0x8000'9990ULL);
  EXPECT_EQ(cpu_trap.gpr[10], 0ULL);
}

TEST(JitRuntimeTest, Arm64BackendDynamicSpillFrameExceeds512BytesAndChainsCleanly) {
  auto trampoline_res = prism::Arm64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::Arm64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(2 * 1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  helpers.load_slow = &ClobberingLoadSlow;
  prism::Arm64Backend backend(trampoline, helpers);

  // Build a normal `<= 512 B` follower TB at `0x8000'5000` that adds `0x1000`
  // to `x30` and stamps `x31 = 0xABCD` so we can verify SP restoration across
  // both direct (`EXIT_DIRECT`) and indirect (`JumpCache`) tail-chaining.
  prism::IrBuilder b_tail(0x8000'5000ULL);
  const prism::IrTemp in_sum = b_tail.EmitReadGpr(30);
  const prism::IrTemp add_k = b_tail.EmitConst(0x1000ULL);
  const prism::IrTemp out_sum = b_tail.EmitAlu(prism::IrOp::ADD, in_sum, add_k);
  b_tail.EmitWriteGpr(30, out_sum);
  const prism::IrTemp tag = b_tail.EmitConst(0xABCDULL);
  b_tail.EmitWriteGpr(31, tag);
  b_tail.EmitExitDirect(0, 0x8000'5004ULL, 1);

  auto tail_res = backend.Compile(b_tail.Block(), cache);
  ASSERT_TRUE(tail_res.IsOk()) << tail_res.GetStatus().Message();
  const prism::CompiledTb tail_tb = tail_res.Value();

  // Part 1: Mega-TB with 80 simultaneously live temps crossing `CALL_HELPER`
  // (`74` spilled temps -> `608 B > 512 B`), plus 4 short-lived caller-saved
  // temps crossing a slow-path `GUEST_LOAD` (save slots at `[sp, #608 + k*8]`,
  // exercising the `> 504 B` `str`/`ldr` fallback!), directly chained into
  // `tail_tb`.
  {
    constexpr size_t kNumLive = 80;
    prism::IrBuilder b(0x8000'4000ULL);
    const prism::IrTemp base = b.EmitReadGpr(1);
    std::vector<prism::IrTemp> live;
    live.reserve(kNumLive);
    for (size_t i = 0; i < kNumLive; ++i) {
      const prism::IrTemp k = b.EmitConst(static_cast<uint64_t>(i + 1));
      live.push_back(b.EmitAlu(prism::IrOp::ADD, base, k));
    }

    // Call a helper that checks 16-byte SP alignment on entry.
    const prism::IrTemp sp_check = b.EmitCallHelper(
        reinterpret_cast<void*>(&CheckSpAlignmentHelper), {live[0]}, /*has_ret=*/true);

    // Keep 4 short-lived caller-saved temps live across a slow-path `GUEST_LOAD`
    // while `spill_bytes_needed > 512` to test `str`/`ldr` save/restore at >504B.
    std::array<prism::IrTemp, 4> short_live{};
    for (size_t i = 0; i < short_live.size(); ++i) {
      short_live[i] = b.EmitReadGpr(static_cast<prism::RegIdx>(2 + i));
    }
    const prism::IrTemp slow_val = b.EmitGuestLoad(prism::MemWidth::U64, short_live[0]);

    prism::IrTemp acc = b.EmitAlu(prism::IrOp::ADD, sp_check, slow_val);
    for (prism::IrTemp t : short_live) {
      acc = b.EmitAlu(prism::IrOp::ADD, acc, t);
    }
    for (prism::IrTemp t : live) {
      acc = b.EmitAlu(prism::IrOp::ADD, acc, t);
    }
    b.EmitWriteGpr(30, acc);
    b.EmitExitDirect(0, 0x8000'5000ULL, 1);

    std::string err;
    ASSERT_TRUE(prism::VerifyIr(b.Block(), &err)) << err;

    const prism::RegAllocResult ra =
        prism::AllocateRegisters(b.Block(), prism::MakeArm64TargetRegInfo());
    EXPECT_GT(ra.spill_bytes_needed, prism::Arm64Trampoline::kSpillFrameBytes);
    EXPECT_GT(ra.max_mem_slow_save_bytes, 0U);

    auto mega_res = backend.Compile(b.Block(), cache);
    ASSERT_TRUE(mega_res.IsOk()) << mega_res.GetStatus().Message();
    const prism::CompiledTb mega_tb = mega_res.Value();

    // Direct-chain `mega_tb` -> `tail_tb`.
    ASSERT_NE(mega_tb.exit_patch_addrs[0], nullptr);
    ASSERT_TRUE(backend.PatchDirectJump(cache, mega_tb.exit_patch_addrs[0], tail_tb.entry).IsOk());

    g_cold_stub_state = ColdSlowStubState{};
    g_cold_stub_state.load_return = 0x777ULL;

    prism::CpuState cpu{};
    cpu.gpr[1] = 100ULL;
    cpu.gpr[2] = 0x2000ULL;
    cpu.gpr[3] = 30ULL;
    cpu.gpr[4] = 40ULL;
    cpu.gpr[5] = 50ULL;
    cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu, mega_tb.entry).IsOk());

    uint64_t expected = (101ULL + 0x55AAULL) + 0x777ULL + 0x2000ULL + 30ULL + 40ULL + 50ULL;
    for (size_t i = 0; i < kNumLive; ++i) {
      expected += 100ULL + static_cast<uint64_t>(i + 1);
    }
    EXPECT_EQ(cpu.gpr[30], expected + 0x1000ULL);
    EXPECT_EQ(cpu.gpr[31], 0xABCDULL);
    EXPECT_EQ(cpu.pc, 0x8000'5004ULL);
    EXPECT_EQ(cpu.instret, 2ULL);
    EXPECT_EQ(cpu.exec_budget, 8);
  }

  // Part 2: Mega-TB exceeding 4 KiB (`560` live temps across `CALL_HELPER` ->
  // `> 4096 B` with non-zero low 12-bit remainder, exercising two-instruction
  // `sub sp, x29, #hi; sub sp, sp, #lo`) chained via `JumpCache` (`EXIT_INDIRECT`)
  // into `tail_tb`.
  {
    constexpr size_t kNumHuge = 560;
    prism::IrBuilder b(0x8000'6000ULL);
    const prism::IrTemp base = b.EmitReadGpr(1);
    std::vector<prism::IrTemp> live;
    live.reserve(kNumHuge);
    for (size_t i = 0; i < kNumHuge; ++i) {
      const prism::IrTemp k = b.EmitConst(static_cast<uint64_t>(i + 1));
      live.push_back(b.EmitAlu(prism::IrOp::ADD, base, k));
    }

    const prism::IrTemp sp_check = b.EmitCallHelper(
        reinterpret_cast<void*>(&CheckSpAlignmentHelper), {live[0]}, /*has_ret=*/true);

    prism::IrTemp acc = sp_check;
    for (prism::IrTemp t : live) {
      acc = b.EmitAlu(prism::IrOp::ADD, acc, t);
    }
    b.EmitWriteGpr(30, acc);
    const prism::IrTemp next_target = b.EmitReadGpr(2);
    b.EmitExitIndirect(next_target, 1);

    const prism::RegAllocResult ra =
        prism::AllocateRegisters(b.Block(), prism::MakeArm64TargetRegInfo());
    EXPECT_GT(ra.spill_bytes_needed, 4096U);
    EXPECT_NE(ra.spill_bytes_needed & 0xFFFU, 0U);

    auto huge_res = backend.Compile(b.Block(), cache);
    ASSERT_TRUE(huge_res.IsOk()) << huge_res.GetStatus().Message();

    std::array<prism::JumpCacheEntry, prism::kJumpCacheSize> jump_cache{};
    const size_t jc_idx = (0x8000'5000ULL >> 1) & (prism::kJumpCacheSize - 1U);
    jump_cache[jc_idx] = prism::JumpCacheEntry{0x8000'5000ULL, tail_tb.entry};

    prism::CpuState cpu{};
    cpu.gpr[1] = 10ULL;
    cpu.gpr[2] = 0x8000'5000ULL;
    cpu.jump_cache_ptr = jump_cache.data();
    cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu, huge_res.Value().entry).IsOk());

    uint64_t expected = 11ULL + 0x55AAULL;
    for (size_t i = 0; i < kNumHuge; ++i) {
      expected += 10ULL + static_cast<uint64_t>(i + 1);
    }
    EXPECT_EQ(cpu.gpr[30], expected + 0x1000ULL);
    EXPECT_EQ(cpu.gpr[31], 0xABCDULL);
    EXPECT_EQ(cpu.pc, 0x8000'5004ULL);
    EXPECT_EQ(cpu.instret, 2ULL);
    EXPECT_EQ(cpu.exec_budget, 8);
  }

  // Part 3: Dynamic-frame edge cases — mixed `stp` (`off <= 504`) + `str`
  // (`off > 504`) slow-stub save boundary, mid-TB trap unwinding via `exit_jit`
  // `mov sp, x29`, entry-budget exhaustion before `EmitAllocateDynamicSp`,
  // PC-relative cross-page `EXIT_DIRECT` chaining, and `> 32 KiB` frame cap.
  {
    // 3a. Mixed `stp` (off = 496 <= 504) + `str` (off = 512, 520 > 504) inside
    // one `EmitCallerRegSaveRestore` call (`68` live temps across `CALL_HELPER`
    // -> `62` spilled temps = `496 B` spill + `4` live caller-saved temps
    // crossing `GUEST_LOAD` = `32 B` save -> `total_frame_bytes = 528 > 512`).
    constexpr size_t kNumMixed = 68;
    prism::IrBuilder b_mix(0x8000'7000ULL);
    b_mix.SetPcRel(true);
    const prism::IrTemp base = b_mix.EmitReadGpr(1);
    std::vector<prism::IrTemp> live;
    live.reserve(kNumMixed);
    for (size_t i = 0; i < kNumMixed; ++i) {
      const prism::IrTemp k = b_mix.EmitConst(static_cast<uint64_t>(i + 1));
      live.push_back(b_mix.EmitAlu(prism::IrOp::ADD, base, k));
    }

    const prism::IrTemp sp_check = b_mix.EmitCallHelper(
        reinterpret_cast<void*>(&CheckSpAlignmentHelper), {live[0]}, /*has_ret=*/true);

    std::array<prism::IrTemp, 4> short_live{};
    for (size_t i = 0; i < short_live.size(); ++i) {
      short_live[i] = b_mix.EmitReadGpr(static_cast<prism::RegIdx>(2 + i));
    }
    const prism::IrTemp slow_val = b_mix.EmitGuestLoad(prism::MemWidth::U64, short_live[0]);

    prism::IrTemp acc = b_mix.EmitAlu(prism::IrOp::ADD, sp_check, slow_val);
    for (prism::IrTemp t : short_live) {
      acc = b_mix.EmitAlu(prism::IrOp::ADD, acc, t);
    }
    for (prism::IrTemp t : live) {
      acc = b_mix.EmitAlu(prism::IrOp::ADD, acc, t);
    }
    b_mix.EmitWriteGpr(30, acc);
    // Cross-page PC-relative `EXIT_DIRECT` (`0x8000'5000`, `tail_tb`; `IrBuilder`
    // encodes the `-0x2000` page-relative delta automatically) routes through
    // `EmitIndirectJumpCacheProbe` -> `EmitRestoreDefaultSp` -> `br x28`.
    b_mix.EmitExitDirect(0, 0x8000'5000ULL, 1);

    const prism::RegAllocResult ra_mix =
        prism::AllocateRegisters(b_mix.Block(), prism::MakeArm64TargetRegInfo());
    EXPECT_EQ(ra_mix.spill_bytes_needed, 496U);
    // 4 `short_live` temps + `sp_check` = 5 caller-saved regs (`40 B -> 48 B`),
    // spanning `[sp, #496]` (`stp`) through `[sp, #512..#528]` (`str`).
    EXPECT_EQ(ra_mix.max_mem_slow_save_bytes, 48U);

    auto mix_res = backend.Compile(b_mix.Block(), cache);
    ASSERT_TRUE(mix_res.IsOk()) << mix_res.GetStatus().Message();
    const prism::CompiledTb mix_tb = mix_res.Value();

    std::array<prism::JumpCacheEntry, prism::kJumpCacheSize> jump_cache{};
    const size_t jc_idx = (0x8000'5000ULL >> 1) & (prism::kJumpCacheSize - 1U);
    jump_cache[jc_idx] = prism::JumpCacheEntry{0x8000'5000ULL, tail_tb.entry};

    // Normal execution: exercises mixed `stp`+`str` restore AND pcrel cross-page chaining.
    g_cold_stub_state = ColdSlowStubState{};
    g_cold_stub_state.load_return = 0x333ULL;

    prism::CpuState cpu_mix{};
    cpu_mix.pc_page_base = 0x8000'7000ULL;
    cpu_mix.gpr[1] = 20ULL;
    cpu_mix.gpr[2] = 0x4000ULL;
    cpu_mix.gpr[3] = 3ULL;
    cpu_mix.gpr[4] = 4ULL;
    cpu_mix.gpr[5] = 5ULL;
    cpu_mix.jump_cache_ptr = jump_cache.data();
    cpu_mix.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu_mix, mix_tb.entry).IsOk());

    uint64_t expected_mix = (21ULL + 0x55AAULL) + 0x333ULL + 0x4000ULL + 3ULL + 4ULL + 5ULL;
    for (size_t i = 0; i < kNumMixed; ++i) {
      expected_mix += 20ULL + static_cast<uint64_t>(i + 1);
    }
    EXPECT_EQ(cpu_mix.gpr[30], expected_mix + 0x1000ULL);
    EXPECT_EQ(cpu_mix.gpr[31], 0xABCDULL);
    EXPECT_EQ(cpu_mix.pc, 0x8000'5004ULL);

    // 3b. Mid-TB trap inside `UsesDynamicFrame()` TB: `load_slow` traps while
    // `sp == x29 - 528`; `exit_jit` MUST unwind cleanly via `mov sp, x29`.
    g_cold_stub_state = ColdSlowStubState{};
    g_cold_stub_state.raise_trap_on_load = true;
    g_cold_stub_state.trap_pc = 0x8000'7777ULL;

    prism::CpuState cpu_trap{};
    cpu_trap.pc_page_base = 0x8000'7000ULL;
    cpu_trap.gpr[1] = 20ULL;
    cpu_trap.gpr[2] = 0x4000ULL;
    cpu_trap.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu_trap, mix_tb.entry).IsOk());
    EXPECT_TRUE(cpu_trap.trap_pending);
    EXPECT_EQ(cpu_trap.exit_reason, static_cast<uint64_t>(prism::JitExitReason::TRAP));
    EXPECT_EQ(cpu_trap.pc, 0x8000'7777ULL);
    EXPECT_EQ(cpu_trap.gpr[30], 0ULL);

    // 3c. Entry budget exhaustion (`exec_budget == 0`) on a `UsesDynamicFrame()`
    // TB exits BEFORE `EmitAllocateDynamicSp` without touching guest state.
    g_cold_stub_state = ColdSlowStubState{};
    prism::CpuState cpu_budget{};
    cpu_budget.pc_page_base = 0x8000'7000ULL;
    cpu_budget.exec_budget = 0;
    ASSERT_TRUE(trampoline.Enter(cpu_budget, mix_tb.entry).IsOk());
    EXPECT_EQ(cpu_budget.exit_reason, static_cast<uint64_t>(prism::JitExitReason::BUDGET_EXPIRED));
    EXPECT_EQ(cpu_budget.pc, 0x8000'7000ULL);
    EXPECT_EQ(g_cold_stub_state.load_calls, 0ULL);

    // 3d. Frame exceeding `kMaxDynamicSpillFrameBytes` (`32768 B`) is rejected
    // cleanly with `ErrorCode::JIT_ERROR`.
    constexpr size_t kNumOverflow = 4110;  // 4104 spilled temps = 32832 B > 32768 B.
    prism::IrBuilder b_over(0x8000'8000ULL);
    const prism::IrTemp over_base = b_over.EmitReadGpr(1);
    std::vector<prism::IrTemp> over_live;
    over_live.reserve(kNumOverflow);
    for (size_t i = 0; i < kNumOverflow; ++i) {
      const prism::IrTemp k = b_over.EmitConst(static_cast<uint64_t>(i + 1));
      over_live.push_back(b_over.EmitAlu(prism::IrOp::ADD, over_base, k));
    }
    (void)b_over.EmitCallHelper(reinterpret_cast<void*>(&CheckSpAlignmentHelper), {over_live[0]},
                                /*has_ret=*/false);
    prism::IrTemp over_acc = over_live[0];
    for (size_t i = 1; i < over_live.size(); ++i) {
      over_acc = b_over.EmitAlu(prism::IrOp::ADD, over_acc, over_live[i]);
    }
    b_over.EmitWriteGpr(30, over_acc);
    b_over.EmitExitDirect(0, 0x8000'8004ULL, 1);

    const auto over_res = backend.Compile(b_over.Block(), cache);
    ASSERT_FALSE(over_res.IsOk());
    EXPECT_EQ(over_res.GetStatus().Code(), prism::ErrorCode::JIT_ERROR);
  }
}

#elif defined(PRISM_HOST_X86_64)

namespace {

// Assembles `code` cleanly into a contiguous byte vector ready for `CodeCache::Emit`.
std::vector<uint8_t> FinalizeX86Bytes(asmjit::CodeHolder& code) {
  EXPECT_EQ(code.flatten(), asmjit::kErrorOk);
  EXPECT_EQ(code.resolveUnresolvedLinks(), asmjit::kErrorOk);
  const size_t size = code.codeSize();
  std::vector<uint8_t> bytes(size);
  EXPECT_EQ(code.copyFlattenedData(bytes.data(), size), asmjit::kErrorOk);
  return bytes;
}

void EmitX86JumpToExit(asmjit::x86::Assembler& a, const prism::X86_64Trampoline& trampoline) {
  const uint64_t exit_addr = reinterpret_cast<uint64_t>(trampoline.ExitEpilogueAddr());
  a.mov(asmjit::x86::r10, exit_addr);
  a.jmp(asmjit::x86::r10);
}

struct X86AbiCallbackLog {
  uint32_t call_count = 0;
  prism::CpuState* seen_cpu = nullptr;
  uint64_t seen_arg1 = 0;
  uintptr_t seen_rsp = 0;
  bool rsp_aligned_16 = false;
};

X86AbiCallbackLog g_x86_abi_log{};

// Emits a tiny SysV wrapper at `CodeCache` that captures the exact caller
// `rsp` prior to `call` (`rsp + 8` at entry, 100% immune to `-O2` leaf-function
// frame-pointer elision or red-zone optimizations) into `rdx` (3rd SysV arg)
// and tail-jumps directly to `target_fn`.
uint8_t* EmitSysvEntryAlignmentWrapper(prism::CodeCache& cache, uint64_t target_fn) {
  asmjit::CodeHolder code;
  EXPECT_EQ(code.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
  asmjit::x86::Assembler a(&code);
  a.lea(asmjit::x86::rdx, asmjit::x86::ptr(asmjit::x86::rsp, 8));
  a.mov(asmjit::x86::r10, target_fn);
  a.jmp(asmjit::x86::r10);
  const std::vector<uint8_t> bytes = FinalizeX86Bytes(code);
  return cache.Emit(bytes.data(), bytes.size(), 16);
}

// Emits a standalone SysV helper `(rdi=cpu, rsi=arg0)` that checks the true
// SysV entry invariant `(rsp + 8) % 16 == 0` at the exact `call` boundary,
// records `1`/`0` into `cpu->gpr[31]`, and returns `arg0 + 7`.
uint8_t* EmitCheckX86EntryRspStub(prism::CodeCache& cache) {
  asmjit::CodeHolder code;
  EXPECT_EQ(code.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
  asmjit::x86::Assembler a(&code);
  a.lea(asmjit::x86::r10, asmjit::x86::ptr(asmjit::x86::rsp, 8));
  a.test(asmjit::x86::r10b, 15);
  a.sete(asmjit::x86::al);
  a.movzx(asmjit::x86::eax, asmjit::x86::al);
  a.mov(asmjit::x86::qword_ptr(asmjit::x86::rdi, 31 * 8), asmjit::x86::rax);
  a.lea(asmjit::x86::rax, asmjit::x86::ptr(asmjit::x86::rsi, 7));
  a.ret();
  const std::vector<uint8_t> bytes = FinalizeX86Bytes(code);
  return cache.Emit(bytes.data(), bytes.size(), 16);
}

extern "C" uint64_t VerifyX86AbiAndAlignmentCb(prism::CpuState* cpu, uint64_t arg1,
                                               uintptr_t entry_caller_rsp) {
  volatile uint64_t scratch_locals[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  uint64_t mix = 0;
  for (uint64_t v : scratch_locals) {
    mix ^= v * 0x9E3779B97F4A7C15ULL;
  }

  g_x86_abi_log.call_count += 1;
  g_x86_abi_log.seen_cpu = cpu;
  g_x86_abi_log.seen_arg1 = arg1;
  g_x86_abi_log.seen_rsp = entry_caller_rsp;
  g_x86_abi_log.rsp_aligned_16 = (entry_caller_rsp % 16U) == 0U;

  return arg1 + 0x100ULL + (mix & 0ULL);
}

// Aggressively poisons SysV x86_64 caller-saved GPRs (`rcx`, `rdx`, `rsi`,
// `rdi`, `r8`, `r9`, `r10`, `r11`) to verify cold `MemSlowStub` save/restore.
[[gnu::noinline]] void ClobberX86CallerSavedRegs(uint64_t poison) noexcept {
#if defined(__x86_64__)
  asm volatile(
      "mov %0, %%rcx\n"
      "mov %0, %%rdx\n"
      "mov %0, %%rsi\n"
      "mov %0, %%rdi\n"
      "mov %0, %%r8\n"
      "mov %0, %%r9\n"
      "mov %0, %%r10\n"
      "mov %0, %%r11\n"
      :
      : "r"(poison)
      : "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11");
#else
  (void)poison;
#endif
}

struct X86ColdStubState {
  uint64_t load_calls = 0;
  uint64_t store_calls = 0;
  uint64_t last_store_vaddr = 0;
  uint64_t last_store_val = 0;
  bool trap_on_load = false;
  uint64_t load_ret_val = 0x5555'AAAA'1234'5678ULL;
};

X86ColdStubState g_x86_cold_state{};

uint64_t X86ClobberingLoadSlow(prism::CpuState* cpu, uint64_t vaddr, uint64_t /*packed*/,
                               uint64_t /*pc*/, uint64_t /*unused*/) {
  ++g_x86_cold_state.load_calls;
  ClobberX86CallerSavedRegs(0xBAD0'1111'2222'3333ULL);
  if (g_x86_cold_state.trap_on_load) {
    cpu->trap_pending = true;
    cpu->pc = 0x8000'DEADULL;
    return 0ULL;
  }
  return g_x86_cold_state.load_ret_val ^ vaddr;
}

uint64_t X86ClobberingStoreSlow(prism::CpuState* /*cpu*/, uint64_t vaddr, uint64_t val,
                                uint64_t /*packed*/, uint64_t /*pc*/) {
  ++g_x86_cold_state.store_calls;
  g_x86_cold_state.last_store_vaddr = vaddr;
  g_x86_cold_state.last_store_val = val;
  ClobberX86CallerSavedRegs(0xBAD1'4444'5555'6666ULL);
  return 0ULL;
}

uint64_t X86NoopHelper(prism::CpuState* /*cpu*/, uint64_t /*a0*/, uint64_t /*a1*/, uint64_t /*a2*/,
                       uint64_t /*a3*/) {
  return 0ULL;
}

}  // namespace

TEST(JitRuntimeTest, X86_64TrampolineAbiAlignmentSpillSlotsAndCalleeSaved) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  g_x86_abi_log = X86AbiCallbackLog{};

  prism::CpuState cpu{};
  cpu.gpr[1] = 0x1000ULL;
  cpu.exec_budget = 50;

  // 1. Verify SysV 16-byte stack alignment at C++ call sites, bottom/top
  //    512-byte spill slots `[rsp + 0]` & `[rsp + 504]`, and callee-saved
  //    `rbx`/`r15` preservation across a C++ callback.
  asmjit::CodeHolder code;
  ASSERT_EQ(code.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
  asmjit::x86::Assembler a(&code);

  constexpr uint64_t kRbxMagic = 0xAA00'0000'0000'0011ULL;
  constexpr uint64_t kR15Magic = 0xAA00'0000'0000'0022ULL;
  constexpr uint64_t kSpillLowMagic = 0x1122'3344'5566'7788ULL;
  constexpr uint64_t kSpillHighMagic = 0x8877'6655'4433'2211ULL;
  constexpr int32_t kMaxSpillOffset =
      static_cast<int32_t>(prism::X86_64Trampoline::kSpillFrameBytes) - 8;
  static_assert(kMaxSpillOffset == 504, "Expected 512-byte spill frame top slot at +504");

  a.mov(asmjit::x86::rbx, kRbxMagic);
  a.mov(asmjit::x86::r15, kR15Magic);
  a.mov(asmjit::x86::r10, kSpillLowMagic);
  a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, 0), asmjit::x86::r10);
  a.mov(asmjit::x86::r11, kSpillHighMagic);
  a.mov(asmjit::x86::qword_ptr(asmjit::x86::rsp, kMaxSpillOffset), asmjit::x86::r11);

  uint8_t* const cb_wrapper =
      EmitSysvEntryAlignmentWrapper(cache, reinterpret_cast<uint64_t>(&VerifyX86AbiAndAlignmentCb));
  ASSERT_NE(cb_wrapper, nullptr);

  a.mov(asmjit::x86::rsi, asmjit::x86::qword_ptr(asmjit::x86::r12, 8));
  a.add(asmjit::x86::rsi, 0x23);
  a.mov(asmjit::x86::rdi, asmjit::x86::r12);
  a.mov(asmjit::x86::r10, reinterpret_cast<uint64_t>(cb_wrapper));
  a.call(asmjit::x86::r10);

  a.mov(asmjit::x86::qword_ptr(asmjit::x86::r12, 8), asmjit::x86::rax);
  a.mov(asmjit::x86::r10, asmjit::x86::qword_ptr(asmjit::x86::rsp, 0));
  a.xor_(asmjit::x86::r10, asmjit::x86::qword_ptr(asmjit::x86::rsp, kMaxSpillOffset));
  a.mov(asmjit::x86::qword_ptr(asmjit::x86::r12, 16), asmjit::x86::r10);
  a.mov(asmjit::x86::r11, asmjit::x86::rbx);
  a.xor_(asmjit::x86::r11, asmjit::x86::r15);
  a.mov(asmjit::x86::qword_ptr(asmjit::x86::r12, 24), asmjit::x86::r11);
  a.sub(asmjit::x86::r13, 7);
  EmitX86JumpToExit(a, trampoline);

  const std::vector<uint8_t> bytes = FinalizeX86Bytes(code);
  uint8_t* const entry = cache.Emit(bytes.data(), bytes.size(), 16);
  ASSERT_NE(entry, nullptr);

  EXPECT_EQ(trampoline.Enter(cpu, nullptr).Code(), prism::ErrorCode::INVALID_ARGUMENT);
  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());

  EXPECT_EQ(g_x86_abi_log.call_count, 1U);
  EXPECT_EQ(g_x86_abi_log.seen_cpu, &cpu);
  EXPECT_EQ(g_x86_abi_log.seen_arg1, 0x1023ULL);
  EXPECT_TRUE(g_x86_abi_log.rsp_aligned_16)
      << "rsp 0x" << std::hex << g_x86_abi_log.seen_rsp << " is not 16-byte aligned";
  EXPECT_EQ(cpu.gpr[1], 0x1123ULL);
  EXPECT_EQ(cpu.gpr[2], kSpillLowMagic ^ kSpillHighMagic);
  EXPECT_EQ(cpu.gpr[3], kRbxMagic ^ kR15Magic);
  EXPECT_EQ(cpu.exec_budget, 43);

  // 2. Outer caller harness verifying `enter_jit` preserves ALL SysV callee-saved
  //    registers (`rbx`, `rbp`, `r12`..`r15`) when a TB clobbers `rax..r15`.
  asmjit::CodeHolder clobber_tb;
  ASSERT_EQ(clobber_tb.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
  asmjit::x86::Assembler tb_a(&clobber_tb);
  tb_a.mov(asmjit::x86::rbx, uint64_t{0xDEAD'0001ULL});
  tb_a.mov(asmjit::x86::r14, uint64_t{0xDEAD'0002ULL});
  tb_a.mov(asmjit::x86::r15, uint64_t{0xDEAD'0003ULL});
  tb_a.sub(asmjit::x86::r13, 1);
  EmitX86JumpToExit(tb_a, trampoline);
  const std::vector<uint8_t> clobber_bytes = FinalizeX86Bytes(clobber_tb);
  uint8_t* const clobber_entry = cache.Emit(clobber_bytes.data(), clobber_bytes.size(), 16);
  ASSERT_NE(clobber_entry, nullptr);

  asmjit::CodeHolder caller_code;
  ASSERT_EQ(caller_code.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
  asmjit::x86::Assembler ca(&caller_code);
  ca.push(asmjit::x86::rbp);
  ca.mov(asmjit::x86::rbp, asmjit::x86::rsp);
  ca.push(asmjit::x86::rbx);
  ca.push(asmjit::x86::r12);
  ca.push(asmjit::x86::r13);
  ca.push(asmjit::x86::r14);
  ca.push(asmjit::x86::r15);
  ca.sub(asmjit::x86::rsp, 8);  // Maintain 16-byte alignment before `call`.

  const std::array<asmjit::x86::Gpq, 5> saved_regs = {
      asmjit::x86::rbx, asmjit::x86::r12, asmjit::x86::r13, asmjit::x86::r14, asmjit::x86::r15,
  };
  for (size_t i = 0; i < saved_regs.size(); ++i) {
    ca.mov(saved_regs[i], uint64_t{0xCA11'EE00'0000'0000ULL} + i);
  }
  ca.mov(asmjit::x86::r10, reinterpret_cast<uint64_t>(trampoline.EnterEntryAddr()));
  ca.call(asmjit::x86::r10);

  ca.xor_(asmjit::x86::eax, asmjit::x86::eax);
  for (size_t i = 0; i < saved_regs.size(); ++i) {
    const asmjit::Label ok = ca.newLabel();
    ca.mov(asmjit::x86::r11, uint64_t{0xCA11'EE00'0000'0000ULL} + i);
    ca.cmp(saved_regs[i], asmjit::x86::r11);
    ca.je(ok);
    ca.or_(asmjit::x86::rax, static_cast<int32_t>(1U << i));
    ca.bind(ok);
  }

  ca.add(asmjit::x86::rsp, 8);
  ca.pop(asmjit::x86::r15);
  ca.pop(asmjit::x86::r14);
  ca.pop(asmjit::x86::r13);
  ca.pop(asmjit::x86::r12);
  ca.pop(asmjit::x86::rbx);
  ca.pop(asmjit::x86::rbp);
  ca.ret();

  const std::vector<uint8_t> caller_bytes = FinalizeX86Bytes(caller_code);
  uint8_t* const caller_fn_addr = cache.Emit(caller_bytes.data(), caller_bytes.size(), 16);
  ASSERT_NE(caller_fn_addr, nullptr);

  prism::CpuState cpu2{};
  cpu2.exec_budget = 10;
  using HarnessFn = uint64_t (*)(prism::CpuState*, void*);
  const auto harness = reinterpret_cast<HarnessFn>(caller_fn_addr);
  EXPECT_EQ(harness(&cpu2, clobber_entry), 0ULL);
  EXPECT_EQ(cpu2.exec_budget, 9);
}

TEST(JitRuntimeTest, X86_64TrampolinePinsR14TlbPtrWithNullFallbackAndLazyInstretOvershoot) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  asmjit::CodeHolder code;
  ASSERT_EQ(code.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
  asmjit::x86::Assembler a(&code);
  a.mov(asmjit::x86::qword_ptr(asmjit::x86::r12, 40), asmjit::x86::r14);
  a.sub(asmjit::x86::r13, 4);
  EmitX86JumpToExit(a, trampoline);

  const std::vector<uint8_t> bytes = FinalizeX86Bytes(code);
  uint8_t* const entry = cache.Emit(bytes.data(), bytes.size(), 16);
  ASSERT_NE(entry, nullptr);

  alignas(32) std::array<uint8_t, 64> fake_tlb{};
  prism::CpuState cpu{};
  cpu.tlb_ptr = fake_tlb.data();
  cpu.exec_budget = 1;
  cpu.instret = 100;

  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());
  EXPECT_EQ(cpu.gpr[5], reinterpret_cast<uint64_t>(fake_tlb.data()));
  EXPECT_EQ(cpu.instret, 104ULL);
  EXPECT_EQ(cpu.exec_budget, 0);
  EXPECT_EQ(cpu.slice_start_budget, 0);

  cpu.tlb_ptr = nullptr;
  cpu.gpr[5] = 0;
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());
  EXPECT_EQ(cpu.tlb_ptr, nullptr);
  ASSERT_NE(cpu.gpr[5], 0ULL);
  const auto* fallback_words = reinterpret_cast<const uint64_t*>(cpu.gpr[5]);
  EXPECT_EQ(fallback_words[0], ~uint64_t{0});
  EXPECT_EQ(fallback_words[1], ~uint64_t{0});
  EXPECT_EQ(cpu.instret, 108ULL);
  EXPECT_EQ(cpu.exec_budget, 6);
}

// Verifies in-place `CodeCache::PatchBytes` updates live x86_64 machine code
// (toggling W^X permissions and invalidating the instruction stream cleanly).
TEST(JitRuntimeTest, X86_64PatchBytesUpdatesExecutedCodeWithICacheInvalidation) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  asmjit::CodeHolder code;
  ASSERT_EQ(code.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
  asmjit::x86::Assembler a(&code);

  // Bracket `mov qword ptr [r12 + 8], 11` (`C7 /0 id`) so the trailing 4-byte
  // little-endian `imm32` offset is derived directly from AsmJit labels.
  const asmjit::Label mov_start = a.newLabel();
  const asmjit::Label mov_end = a.newLabel();
  a.bind(mov_start);
  a.mov(asmjit::x86::qword_ptr(asmjit::x86::r12, 8), int32_t{11});
  a.bind(mov_end);
  a.sub(asmjit::x86::r13, 1);
  EmitX86JumpToExit(a, trampoline);

  const std::vector<uint8_t> bytes = FinalizeX86Bytes(code);
  const size_t mov_begin_off = static_cast<size_t>(code.labelOffsetFromBase(mov_start));
  const size_t mov_end_off = static_cast<size_t>(code.labelOffsetFromBase(mov_end));
  ASSERT_GE(mov_end_off - mov_begin_off, sizeof(uint32_t));
  const size_t imm_offset = mov_end_off - sizeof(uint32_t);

  uint8_t* const entry = cache.Emit(bytes.data(), bytes.size(), 16);
  ASSERT_NE(entry, nullptr);

  uint32_t original_imm = 0;
  ASSERT_TRUE(cache.ReadBytes(entry + imm_offset, &original_imm, sizeof(original_imm)).IsOk());
  EXPECT_EQ(original_imm, 11U);

  prism::CpuState cpu{};
  cpu.exec_budget = 100;
  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());
  EXPECT_EQ(cpu.gpr[1], 11ULL);
  EXPECT_EQ(cpu.exec_budget, 99);

  // Patch the 32-bit immediate (`11` -> `99`, little-endian) in place and re-run.
  constexpr uint32_t kPatchedImm = 99U;
  ASSERT_TRUE(cache.PatchBytes(entry + imm_offset, &kPatchedImm, sizeof(kPatchedImm)).IsOk());

  ASSERT_TRUE(trampoline.Enter(cpu, entry).IsOk());
  EXPECT_EQ(cpu.gpr[1], 99ULL);
  EXPECT_EQ(cpu.exec_budget, 98);
}

// Verifies `CodeCache::Reset()` rewinds TB storage to offset 0 without touching
// the separately mapped `X86_64Trampoline` RX region.
TEST(JitRuntimeTest, X86_64CodeCacheResetPreservesDedicatedTrampolineMemory) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  EXPECT_FALSE(cache.Contains(trampoline.ExitEpilogueAddr()));

  auto emit_set_x1_and_exit = [&](int32_t val, int32_t budget_cost) -> uint8_t* {
    asmjit::CodeHolder code;
    EXPECT_EQ(code.init(asmjit::Environment(asmjit::Arch::kX64)), asmjit::kErrorOk);
    asmjit::x86::Assembler a(&code);
    a.mov(asmjit::x86::qword_ptr(asmjit::x86::r12, 8), val);
    a.sub(asmjit::x86::r13, budget_cost);
    EmitX86JumpToExit(a, trampoline);
    const std::vector<uint8_t> bytes = FinalizeX86Bytes(code);
    return cache.Emit(bytes.data(), bytes.size(), 16);
  };

  prism::CpuState cpu{};
  cpu.exec_budget = 30;

  uint8_t* const tb_a = emit_set_x1_and_exit(0x1111, 3);
  ASSERT_NE(tb_a, nullptr);
  EXPECT_GT(cache.UsedBytes(), 0U);
  ASSERT_TRUE(trampoline.Enter(cpu, tb_a).IsOk());
  EXPECT_EQ(cpu.gpr[1], 0x1111ULL);
  EXPECT_EQ(cpu.exec_budget, 27);

  // Reset `CodeCache` (simulating `fence.i` / SMC flush). Trampoline remains valid.
  cache.Reset();
  EXPECT_EQ(cache.UsedBytes(), 0U);

  uint8_t* const tb_b = emit_set_x1_and_exit(0x2222, 5);
  ASSERT_NE(tb_b, nullptr);
  EXPECT_EQ(tb_b, tb_a);  // Cache bumped back to base offset 0.
  ASSERT_TRUE(trampoline.Enter(cpu, tb_b).IsOk());
  EXPECT_EQ(cpu.gpr[1], 0x2222ULL);
  EXPECT_EQ(cpu.exec_budget, 22);
}

// Verifies `X86_64Backend` soft-resets its reusable `CompileScratch` cleanly
// after a `VerifyIr` failure so subsequent compilations succeed identically.
TEST(JitRuntimeTest, X86_64BackendReuseScratchCleanlyAfterCompileError) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();

  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::X86_64Backend backend(trampoline, helpers);

  // 1. Trigger a `VerifyIr` failure (undefined temporary reference in `WRITE_GPR`).
  prism::IrBlock invalid_block{};
  invalid_block.start_pc = 0x80000000ULL;
  invalid_block.temp_count = 1;
  prism::IrInst bad_write{};
  bad_write.op = prism::IrOp::WRITE_GPR;
  bad_write.subop = 1;
  bad_write.src1 = 0;  // Never defined in `invalid_block`.
  invalid_block.insts.push_back(bad_write);
  prism::IrInst exit_inst{};
  exit_inst.op = prism::IrOp::EXIT_DIRECT;
  exit_inst.imm = 0x80000004ULL;
  exit_inst.insns_so_far = 1;
  invalid_block.insts.push_back(exit_inst);

  auto err_res = backend.Compile(invalid_block, cache);
  ASSERT_FALSE(err_res.IsOk());
  EXPECT_EQ(err_res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);

  // 2. Subsequent valid compiles reusing the same soft-reset `CodeHolder` and
  //    scratch buffers must succeed cleanly with exact execution results.
  for (uint64_t val : {123ULL, 456ULL}) {
    prism::IrBuilder b(0x80000000ULL + val * 4ULL);
    const prism::IrTemp c = b.EmitConst(val);
    b.EmitWriteGpr(10, c);
    b.EmitExitDirect(0, 0x80000100ULL, 1);

    auto ok_res = backend.Compile(b.Block(), cache);
    ASSERT_TRUE(ok_res.IsOk()) << ok_res.GetStatus().Message();

    prism::CpuState cpu{};
    cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu, ok_res.Value().entry).IsOk());
    EXPECT_EQ(cpu.gpr[10], val);
    EXPECT_EQ(cpu.pc, 0x80000100ULL);
  }
}

TEST(JitRuntimeTest, SharedHostTrampolineAndBackendFactoryCompileAndRun) {
  EXPECT_TRUE(prism::HostHasJitBackend());
  EXPECT_EQ(prism::CurrentHostArch(), prism::HostArch::X86_64);

  const auto tramp_res1 = prism::GetSharedHostTrampoline();
  const auto tramp_res2 = prism::GetSharedHostTrampoline();
  ASSERT_TRUE(tramp_res1.IsOk()) << tramp_res1.GetStatus().Message();
  ASSERT_TRUE(tramp_res2.IsOk()) << tramp_res2.GetStatus().Message();
  ASSERT_NE(tramp_res1.Value(), nullptr);
  EXPECT_EQ(tramp_res1.Value(), tramp_res2.Value());
  EXPECT_EQ(tramp_res1.Value()->Arch(), prism::HostArch::X86_64);

  const prism::JitTrampoline& trampoline = *tramp_res1.Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  auto backend_res = prism::CreateHostJitBackend(trampoline, helpers);
  ASSERT_TRUE(backend_res.IsOk()) << backend_res.GetStatus().Message();
  std::unique_ptr<prism::JitBackend> backend = std::move(backend_res).Value();
  ASSERT_NE(backend, nullptr);
  EXPECT_EQ(backend->Arch(), prism::HostArch::X86_64);

  auto cache_res = prism::CodeCache::Create(64 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  prism::IrBuilder b1(0x8000'3000ULL);
  const prism::IrTemp a = b1.EmitReadGpr(1);
  const prism::IrTemp c = b1.EmitConst(41ULL);
  const prism::IrTemp sum = b1.EmitAlu(prism::IrOp::ADD, a, c);
  b1.EmitWriteGpr(2, sum);
  b1.EmitExitDirect(0, 0x8000'3004ULL, 1);

  prism::IrBuilder b2(0x8000'3004ULL);
  const prism::IrTemp k99 = b2.EmitConst(99ULL);
  b2.EmitWriteGpr(3, k99);
  b2.EmitExitDirect(0, 0x8000'3008ULL, 1);

  auto tb1_res = backend->Compile(b1.Block(), cache);
  auto tb2_res = backend->Compile(b2.Block(), cache);
  ASSERT_TRUE(tb1_res.IsOk()) << tb1_res.GetStatus().Message();
  ASSERT_TRUE(tb2_res.IsOk()) << tb2_res.GetStatus().Message();
  const prism::CompiledTb tb1 = tb1_res.Value();
  const prism::CompiledTb tb2 = tb2_res.Value();

  // Verify the patch slot starts with a forced 5-byte `0xE9` opcode.
  ASSERT_NE(tb1.exit_patch_addrs[0], nullptr);
  uint8_t opcode = 0;
  ASSERT_TRUE(cache.ReadBytes(tb1.exit_patch_addrs[0], &opcode, 1).IsOk());
  EXPECT_EQ(opcode, 0xE9U);

  // `PatchDirectJump` error atomicity: out-of-range (> +-2 GiB) leaves `backup` empty.
  prism::PatchBackup backup{};
  void* const far_target = reinterpret_cast<void*>(
      reinterpret_cast<uintptr_t>(tb1.exit_patch_addrs[0]) + (uintptr_t{1} << 33));
  EXPECT_EQ(backend->PatchDirectJump(cache, tb1.exit_patch_addrs[0], far_target, &backup).Code(),
            prism::ErrorCode::OUT_OF_RANGE);
  EXPECT_TRUE(backup.Empty());

  // Patch TB1 -> TB2, verify chained execution, then unpatch and verify unchained exit!
  ASSERT_TRUE(backend->PatchDirectJump(cache, tb1.exit_patch_addrs[0], tb2.entry, &backup).IsOk());
  EXPECT_EQ(backup.size, 5U);

  prism::CpuState cpu{};
  cpu.gpr[1] = 1ULL;
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, tb1.entry).IsOk());
  EXPECT_EQ(cpu.gpr[2], 42ULL);
  EXPECT_EQ(cpu.gpr[3], 99ULL);
  EXPECT_EQ(cpu.pc, 0x8000'3008ULL);

  ASSERT_TRUE(backend->UnpatchDirectJump(cache, tb1.exit_patch_addrs[0], backup).IsOk());
  cpu.gpr[2] = 0ULL;
  cpu.gpr[3] = 0ULL;
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, tb1.entry).IsOk());
  EXPECT_EQ(cpu.gpr[2], 42ULL);
  EXPECT_EQ(cpu.gpr[3], 0ULL);
  EXPECT_EQ(cpu.exit_reason, static_cast<uint64_t>(prism::JitExitReason::DIRECT_UNCHAINED));
  EXPECT_EQ(cpu.exit_slot_addr, reinterpret_cast<uint64_t>(tb1.exit_patch_addrs[0]));

  // Moved-from `X86_64Trampoline::Enter` returns `JIT_ERROR`.
  auto owned_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(owned_res.IsOk());
  prism::X86_64Trampoline src_tramp = std::move(owned_res).Value();
  prism::X86_64Trampoline dst_tramp(std::move(src_tramp));
  EXPECT_EQ(src_tramp.Enter(cpu, tb1.entry).Code(), prism::ErrorCode::JIT_ERROR);
  EXPECT_NE(dst_tramp.EnterEntryAddr(), nullptr);
}

TEST(JitRuntimeTest, X86_64BackendFenceMfenceFprLiveFlagsAndEdgeCases) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  prism::X86_64Backend backend(trampoline, helpers);

  // 1. `FENCE` lowers to x86_64 `mfence` (`0F AE F0`).
  {
    prism::IrBuilder b(0x8000'0000ULL);
    const prism::IrTemp v = b.EmitConst(77ULL);
    b.EmitWriteGpr(5, v);
    b.EmitFence();
    b.EmitExitDirect(0, 0x8000'0008ULL, 2);

    auto tb_res = backend.Compile(b.Block(), cache);
    ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
    const prism::CompiledTb tb = tb_res.Value();

    const auto* raw = static_cast<const uint8_t*>(tb.entry);
    bool found_mfence = false;
    for (size_t i = 0; i + 2U < tb.code_size; ++i) {
      if (raw[i] == 0x0FU && raw[i + 1U] == 0xAEU && raw[i + 2U] == 0xF0U) {
        found_mfence = true;
        break;
      }
    }
    EXPECT_TRUE(found_mfence);

    prism::CpuState cpu{};
    cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
    EXPECT_EQ(cpu.gpr[5], 77ULL);
    EXPECT_EQ(cpu.pc, 0x8000'0008ULL);
  }

  // 2. `READ_FPR`/`WRITE_FPR` + `LiveFlags` preservation across `WRITE_FPR`
  //    and invalidation across non-whitelisted `DIV`.
  {
    prism::IrBuilder b(0x8000'0100ULL);
    const prism::IrTemp f0 = b.EmitReadFpr(0);
    b.EmitWriteFpr(31, f0);
    const prism::IrTemp lhs = b.EmitReadGpr(1);
    const prism::IrTemp rhs = b.EmitReadGpr(2);
    const prism::IrTemp cmp = b.EmitSetCond(prism::CondCode::LT, lhs, rhs);
    b.EmitWriteFpr(0, f0);  // Preserves live EFLAGS!
    const prism::IrTemp zero = b.EmitConst(0ULL);
    const size_t br = b.EmitBranchCond(prism::CondCode::NE, cmp, zero, 0);
    b.EmitExitDirect(0, 0x8000'0110ULL, 1);
    const size_t taken = b.NextInstIndex();
    b.EmitExitDirect(1, 0x8000'0120ULL, 1);
    b.PatchBranchTarget(br, taken);

    auto tb_res = backend.Compile(b.Block(), cache);
    ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();

    prism::CpuState cpu{};
    cpu.fpr[0] = 0x4009'21FB'5444'2D18ULL;
    cpu.gpr[1] = 10ULL;
    cpu.gpr[2] = 20ULL;
    cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu, tb_res.Value().entry).IsOk());
    EXPECT_EQ(cpu.fpr[31], 0x4009'21FB'5444'2D18ULL);
    EXPECT_EQ(cpu.pc, 0x8000'0120ULL);

    // Non-whitelisted `DIV` between `SET_COND` and `BRANCH_COND` clears `LiveFlags`.
    prism::IrBuilder b_div(0x8000'0200ULL);
    const prism::IrTemp a1 = b_div.EmitReadGpr(1);
    const prism::IrTemp a2 = b_div.EmitReadGpr(2);
    const prism::IrTemp c = b_div.EmitSetCond(prism::CondCode::LT, a1, a2);
    const prism::IrTemp q = b_div.EmitAlu(prism::IrOp::DIV, a1, a2);
    b_div.EmitWriteGpr(5, q);
    const prism::IrTemp z = b_div.EmitConst(0ULL);
    const size_t br2 = b_div.EmitBranchCond(prism::CondCode::NE, c, z, 0);
    b_div.EmitExitDirect(0, 0x8000'0210ULL, 1);
    const size_t taken2 = b_div.NextInstIndex();
    b_div.EmitExitDirect(1, 0x8000'0220ULL, 1);
    b_div.PatchBranchTarget(br2, taken2);

    auto tb_div_res = backend.Compile(b_div.Block(), cache);
    ASSERT_TRUE(tb_div_res.IsOk()) << tb_div_res.GetStatus().Message();

    prism::CpuState cpu2{};
    cpu2.gpr[1] = 3ULL;
    cpu2.gpr[2] = 8ULL;
    cpu2.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu2, tb_div_res.Value().entry).IsOk());
    EXPECT_EQ(cpu2.pc, 0x8000'0220ULL);

    prism::CpuState cpu3{};
    cpu3.gpr[1] = 8ULL;
    cpu3.gpr[2] = 3ULL;
    cpu3.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu3, tb_div_res.Value().entry).IsOk());
    EXPECT_EQ(cpu3.gpr[5], 2ULL);
    EXPECT_EQ(cpu3.pc, 0x8000'0210ULL);
  }

  // 3. `EXIT_TRAP` emits zero direct patch slots and exits via `JitExitReason::TRAP`
  //    while retiring `insns_so_far`; `temp_overflow` is rejected even when
  //    `verify_ir == false`; `pcrel` backward cross-page `EXIT_DIRECT` routes
  //    through `JumpCache` / `INDIRECT_MISS` cleanly.
  {
    prism::IrBuilder b_trap(0x8000'0300ULL);
    b_trap.EmitExitTrap(2);
    auto trap_res = backend.Compile(b_trap.Block(), cache);
    ASSERT_TRUE(trap_res.IsOk()) << trap_res.GetStatus().Message();
    EXPECT_EQ(trap_res.Value().exit_patch_addrs[0], nullptr);
    EXPECT_EQ(trap_res.Value().exit_patch_addrs[1], nullptr);

    prism::CpuState trap_cpu{};
    trap_cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(trap_cpu, trap_res.Value().entry).IsOk());
    EXPECT_EQ(trap_cpu.exit_reason, static_cast<uint64_t>(prism::JitExitReason::TRAP));
    EXPECT_EQ(trap_cpu.instret, 2ULL);
    EXPECT_EQ(trap_cpu.exec_budget, 8);

    prism::X86_64Backend fast_backend(trampoline, helpers,
                                      prism::X86_64BackendConfig{.verify_ir = false});
    prism::IrBlock overflow{};
    overflow.start_pc = 0x8000'0400ULL;
    overflow.temp_overflow = true;
    EXPECT_EQ(fast_backend.Compile(overflow, cache).GetStatus().Code(),
              prism::ErrorCode::INVALID_ARGUMENT);

    prism::IrBuilder b_pcrel(0x2000'0000ULL);
    b_pcrel.EmitExitDirect(0, static_cast<uint64_t>(-4LL), 1);  // Backward cross-page!
    prism::IrBlock pcrel_blk = b_pcrel.TakeBlock();
    pcrel_blk.pcrel = true;
    auto pcrel_res = backend.Compile(pcrel_blk, cache);
    ASSERT_TRUE(pcrel_res.IsOk()) << pcrel_res.GetStatus().Message();
    EXPECT_EQ(pcrel_res.Value().exit_patch_addrs[0], nullptr);

    prism::CpuState cpu{};
    cpu.pc_page_base = 0x5000'0000ULL;
    cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu, pcrel_res.Value().entry).IsOk());
    EXPECT_EQ(cpu.next_pc, 0x4FFF'FFFCULL);
    EXPECT_EQ(cpu.exit_reason, static_cast<uint64_t>(prism::JitExitReason::INDIRECT_MISS));
  }
}

TEST(JitRuntimeTest, X86_64BackendColdMemSlowStubPreservesLiveCallerSavedIncludingRax) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  helpers.load_slow = &X86ClobberingLoadSlow;
  helpers.store_slow = &X86ClobberingStoreSlow;
  prism::X86_64Backend backend(trampoline, helpers);

  // Build 7 live temps (2 callee-saved `rbx`/`r15` + 5 caller-saved including
  // `rax`, `rcx`, `rdx`, `rsi`, `rdi`) crossing BOTH a cold `GUEST_LOAD` and a
  // cold `GUEST_STORE`. `RAX` is assigned first in `caller_saved`, exercising
  // `mov r10, rax` staging before restoring `RAX` on `GUEST_LOAD`!
  prism::IrBuilder b(0x8000'4000ULL);
  const prism::IrTemp addr = b.EmitReadGpr(1);
  const prism::IrTemp store_val = b.EmitReadGpr(2);
  std::array<prism::IrTemp, 7> live{};
  for (size_t i = 0; i < live.size(); ++i) {
    live[i] = b.EmitReadGpr(static_cast<prism::RegIdx>(3 + i));
  }

  const prism::IrTemp loaded = b.EmitGuestLoad(prism::MemWidth::U64, addr);
  b.EmitGuestStore(prism::MemWidth::U64, addr, store_val);

  prism::IrTemp sum = loaded;
  for (prism::IrTemp t : live) {
    sum = b.EmitAlu(prism::IrOp::ADD, sum, t);
  }
  b.EmitWriteGpr(20, sum);
  b.EmitExitDirect(0, 0x8000'4004ULL, 1);

  const prism::RegAllocResult ra =
      prism::AllocateRegisters(b.Block(), prism::MakeX86_64TargetRegInfo());
  bool saw_rax_live_on_load = false;
  for (size_t i = 0; i < b.Block().insts.size(); ++i) {
    if (b.Block().insts[i].op == prism::IrOp::GUEST_LOAD &&
        (ra.mem_slow_live_caller_masks[i] & 1ULL) != 0ULL) {
      saw_rax_live_on_load = true;
    }
  }
  EXPECT_TRUE(saw_rax_live_on_load);

  auto tb_res = backend.Compile(b.Block(), cache);
  ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();

  g_x86_cold_state = X86ColdStubState{};
  prism::CpuState cpu{};
  cpu.gpr[1] = 0x1000'0080ULL;
  cpu.gpr[2] = 0xCAFE'BABE'0000'1234ULL;
  uint64_t expected_sum = g_x86_cold_state.load_ret_val ^ cpu.gpr[1];
  for (size_t i = 0; i < live.size(); ++i) {
    cpu.gpr[3 + i] = 0x1000ULL * (i + 1U) + 0x55ULL;
    expected_sum += cpu.gpr[3 + i];
  }
  cpu.exec_budget = 10;

  ASSERT_TRUE(trampoline.Enter(cpu, tb_res.Value().entry).IsOk());
  EXPECT_EQ(g_x86_cold_state.load_calls, 1ULL);
  EXPECT_EQ(g_x86_cold_state.store_calls, 1ULL);
  EXPECT_EQ(g_x86_cold_state.last_store_vaddr, 0x1000'0080ULL);
  EXPECT_EQ(g_x86_cold_state.last_store_val, 0xCAFE'BABE'0000'1234ULL);
  EXPECT_EQ(cpu.gpr[20], expected_sum);

  // Dead-destination `GUEST_LOAD` still executes slow path and traps cleanly!
  prism::IrBuilder b_dead(0x8000'4100ULL);
  const prism::IrTemp d_addr = b_dead.EmitReadGpr(1);
  (void)b_dead.EmitGuestLoad(prism::MemWidth::U64, d_addr);
  b_dead.EmitExitDirect(0, 0x8000'4104ULL, 1);

  auto dead_tb = backend.Compile(b_dead.Block(), cache);
  ASSERT_TRUE(dead_tb.IsOk()) << dead_tb.GetStatus().Message();

  g_x86_cold_state = X86ColdStubState{};
  g_x86_cold_state.trap_on_load = true;
  prism::CpuState trap_cpu{};
  trap_cpu.gpr[1] = 0xDEAD'0000ULL;
  trap_cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(trap_cpu, dead_tb.Value().entry).IsOk());
  EXPECT_TRUE(trap_cpu.trap_pending);
  EXPECT_EQ(trap_cpu.pc, 0x8000'DEADULL);
  EXPECT_EQ(trap_cpu.exit_reason, static_cast<uint64_t>(prism::JitExitReason::TRAP));
}

TEST(JitRuntimeTest, X86_64BackendSpilledSoftTlbFastPathAndEdgeMisses) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  helpers.load_slow = &X86ClobberingLoadSlow;
  helpers.store_slow = &X86ClobberingStoreSlow;
  prism::X86_64Backend backend(trampoline, helpers,
                               prism::X86_64BackendConfig{.enable_inline_stats = true});

  // Allocate 6 long-lived anchors BEFORE defining `vaddr` and `store_val` across
  // a `CALL_HELPER` so both `rbx`/`r15` callee-saved regs are occupied by early
  // anchors and BOTH `vaddr` AND `store_val` are forced to stack spill slots!
  prism::IrBuilder b(0x8000'4500ULL);
  std::array<prism::IrTemp, 6> anchors{};
  for (size_t i = 0; i < anchors.size(); ++i) {
    anchors[i] = b.EmitReadGpr(static_cast<prism::RegIdx>(10 + i));
  }
  const prism::IrTemp vaddr = b.EmitReadGpr(1);
  const prism::IrTemp store_val = b.EmitReadGpr(2);
  (void)b.EmitCallHelper(reinterpret_cast<void*>(&X86NoopHelper), {}, false);

  b.EmitGuestStore(prism::MemWidth::U64, vaddr, store_val);
  const prism::IrTemp loaded = b.EmitGuestLoad(prism::MemWidth::U64, vaddr);

  prism::IrTemp acc = loaded;
  for (prism::IrTemp a : anchors) {
    acc = b.EmitAlu(prism::IrOp::XOR, acc, a);
  }
  // Keep `vaddr` and `store_val` live strictly past `anchors` so linear scan's
  // farthest-end spill heuristic deterministically keeps early anchors in
  // `rbx`/`r15` and spills BOTH `vaddr` and `store_val` across `GUEST_STORE`/`LOAD`.
  acc = b.EmitAlu(prism::IrOp::XOR, acc, vaddr);
  acc = b.EmitAlu(prism::IrOp::XOR, acc, store_val);
  b.EmitWriteGpr(20, acc);
  b.EmitWriteGpr(21, loaded);
  b.EmitExitDirect(0, 0x8000'4504ULL, 1);

  const prism::RegAllocResult ra =
      prism::AllocateRegisters(b.Block(), prism::MakeX86_64TargetRegInfo());
  ASSERT_TRUE(ra.locations[vaddr].is_spilled);
  ASSERT_TRUE(ra.locations[store_val].is_spilled);

  auto tb_res = backend.Compile(b.Block(), cache);
  ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
  const prism::CompiledTb tb = tb_res.Value();

  // Backing 4 KiB guest page + live SoftTLB.
  alignas(4096) std::array<uint8_t, 4096> page{};
  prism::SoftTlb tlb{};
  constexpr uint64_t kGuestPageVa = 0x1000'2000ULL;
  constexpr uint64_t kGuestOff = 0x128ULL;
  tlb.InstallRead(kGuestPageVa, page.data());
  tlb.InstallWrite(kGuestPageVa, page.data());

  // 1. Warm SoftTLB hit with BOTH `vaddr` and `store_val` spilled: zero slow calls!
  g_x86_cold_state = X86ColdStubState{};
  prism::CpuState cpu{};
  cpu.tlb_ptr = tlb.Data();
  cpu.gpr[1] = kGuestPageVa + kGuestOff;
  cpu.gpr[2] = 0xFEED'FACE'CAFE'BABEULL;
  for (size_t i = 0; i < anchors.size(); ++i) {
    cpu.gpr[10 + i] = 0x100ULL * (i + 1U);
  }
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());

  EXPECT_EQ(g_x86_cold_state.load_calls, 0ULL);
  EXPECT_EQ(g_x86_cold_state.store_calls, 0ULL);
  EXPECT_EQ(cpu.tlb_hits, 2ULL);
  EXPECT_EQ(cpu.gpr[21], 0xFEED'FACE'CAFE'BABEULL);
  uint64_t ram_word = 0;
  std::memcpy(&ram_word, page.data() + kGuestOff, sizeof(ram_word));
  EXPECT_EQ(ram_word, 0xFEED'FACE'CAFE'BABEULL);

  // 2. Same SoftTLB index, different upper tag -> must miss to slow path.
  g_x86_cold_state = X86ColdStubState{};
  cpu.tlb_hits = 0;
  cpu.gpr[1] = kGuestPageVa + (static_cast<uint64_t>(prism::SoftTlb::kSize) << 12) + kGuestOff;
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
  EXPECT_EQ(g_x86_cold_state.store_calls, 1ULL);
  EXPECT_EQ(g_x86_cold_state.load_calls, 1ULL);
  EXPECT_EQ(cpu.tlb_hits, 0ULL);

  // 3. High canonical VA `0xFFFF'FFFF'FFFF'F000` against an invalid TLB slot
  //    (`~0ULL`, bit 0 == 1) must reject cleanly to the slow path.
  tlb.FlushAll();
  g_x86_cold_state = X86ColdStubState{};
  cpu.tlb_hits = 0;
  cpu.gpr[1] = 0xFFFF'FFFF'FFFF'F008ULL;
  cpu.exec_budget = 10;
  ASSERT_TRUE(trampoline.Enter(cpu, tb.entry).IsOk());
  EXPECT_EQ(g_x86_cold_state.store_calls, 1ULL);
  EXPECT_EQ(g_x86_cold_state.load_calls, 1ULL);
  EXPECT_EQ(cpu.tlb_hits, 0ULL);
}

TEST(JitRuntimeTest, X86_64BackendDynamicSpillFrameExceeds512BytesAndChainsCleanly) {
  auto trampoline_res = prism::X86_64Trampoline::Create();
  ASSERT_TRUE(trampoline_res.IsOk()) << trampoline_res.GetStatus().Message();
  prism::X86_64Trampoline trampoline = std::move(trampoline_res).Value();
  auto cache_res = prism::CodeCache::Create(2 * 1024 * 1024);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  prism::CodeCache cache = std::move(cache_res).Value();

  prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  helpers.load_slow = &X86ClobberingLoadSlow;
  prism::X86_64Backend backend(trampoline, helpers);

  uint8_t* const check_rsp_stub = EmitCheckX86EntryRspStub(cache);
  ASSERT_NE(check_rsp_stub, nullptr);

  // Normal successor TB (uses default 512B frame) that verifies `(rsp + 8) % 16 == 0`
  // at the `call` boundary after direct 5-byte `0xE9` or indirect `JumpCache` chaining.
  prism::IrBuilder b_succ(0x8000'6000ULL);
  const prism::IrTemp s_arg = b_succ.EmitReadGpr(29);
  const prism::IrTemp s_ret = b_succ.EmitCallHelper(check_rsp_stub, {s_arg}, true);
  b_succ.EmitWriteGpr(28, s_ret);
  b_succ.EmitExitDirect(0, 0x8000'6004ULL, 1);

  auto succ_res = backend.Compile(b_succ.Block(), cache);
  ASSERT_TRUE(succ_res.IsOk()) << succ_res.GetStatus().Message();
  const prism::CompiledTb succ_tb = succ_res.Value();

  // 1. Test BOTH `> 512 B` (72 live temps) and `> 4096 B` (520 live temps)
  //    dynamic spill frames chained directly into `succ_tb`!
  for (size_t num_live : {size_t{72}, size_t{520}}) {
    prism::IrBuilder b(0x8000'5000ULL + num_live * 16ULL);
    const prism::IrTemp base = b.EmitReadGpr(1);
    std::vector<prism::IrTemp> live;
    live.reserve(num_live);
    for (size_t i = 0; i < num_live; ++i) {
      const prism::IrTemp k = b.EmitConst(static_cast<uint64_t>(i + 1U));
      live.push_back(b.EmitAlu(prism::IrOp::ADD, base, k));
    }

    // Call alignment stub mid-TB to force all `num_live` temps into callee-saved
    // + spill slots and verify `rsp % 16 == 0` before `call` inside the dynamic frame.
    const prism::IrTemp h_ret = b.EmitCallHelper(check_rsp_stub, {live[0]}, true);
    prism::IrTemp acc = h_ret;
    for (prism::IrTemp t : live) {
      acc = b.EmitAlu(prism::IrOp::ADD, acc, t);
    }
    b.EmitWriteGpr(29, acc);
    b.EmitExitDirect(0, 0x8000'6000ULL, 1);

    const prism::RegAllocResult ra =
        prism::AllocateRegisters(b.Block(), prism::MakeX86_64TargetRegInfo());
    EXPECT_GT(ra.spill_bytes_needed, prism::X86_64Trampoline::kSpillFrameBytes);

    auto mega_res = backend.Compile(b.Block(), cache);
    ASSERT_TRUE(mega_res.IsOk()) << mega_res.GetStatus().Message();
    const prism::CompiledTb mega_tb = mega_res.Value();
    ASSERT_NE(mega_tb.exit_patch_addrs[0], nullptr);
    ASSERT_TRUE(backend.PatchDirectJump(cache, mega_tb.exit_patch_addrs[0], succ_tb.entry).IsOk());

    prism::CpuState cpu{};
    cpu.gpr[1] = 10ULL;
    cpu.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu, mega_tb.entry).IsOk());

    const uint64_t expected_acc = (10ULL + 1ULL + 7ULL) + static_cast<uint64_t>(num_live) * 10ULL +
                                  static_cast<uint64_t>(num_live * (num_live + 1U) / 2U);
    EXPECT_EQ(cpu.gpr[29], expected_acc);
    EXPECT_EQ(cpu.gpr[28], expected_acc + 7ULL);
    EXPECT_EQ(cpu.gpr[31], 1ULL);
    EXPECT_EQ(cpu.pc, 0x8000'6004ULL);
  }

  // 2. Dynamic frame with indirect `JumpCache` tail-chain + mid-TB trap + entry
  //    budget == 0 + `> 32 KiB` overflow rejection.
  {
    prism::IrBuilder b_ind(0x8000'7000ULL);
    const prism::IrTemp base = b_ind.EmitReadGpr(1);
    const prism::IrTemp target = b_ind.EmitReadGpr(2);
    std::vector<prism::IrTemp> live;
    for (size_t i = 0; i < 72U; ++i) {
      const prism::IrTemp k = b_ind.EmitConst(static_cast<uint64_t>(i + 1U));
      live.push_back(b_ind.EmitAlu(prism::IrOp::ADD, base, k));
    }
    (void)b_ind.EmitGuestLoad(prism::MemWidth::U64, base);
    prism::IrTemp acc = live[0];
    for (size_t i = 1; i < live.size(); ++i) {
      acc = b_ind.EmitAlu(prism::IrOp::ADD, acc, live[i]);
    }
    b_ind.EmitWriteGpr(29, acc);
    b_ind.EmitExitIndirect(target, 1);

    auto ind_res = backend.Compile(b_ind.Block(), cache);
    ASSERT_TRUE(ind_res.IsOk()) << ind_res.GetStatus().Message();

    std::array<prism::JumpCacheEntry, prism::kJumpCacheSize> jc{};
    jc[(0x8000'6000ULL >> 1) & (prism::kJumpCacheSize - 1U)] =
        prism::JumpCacheEntry{0x8000'6000ULL, succ_tb.entry};

    // 2a. Indirect JumpCache tail-chain from mega-TB restores default `rsp`.
    g_x86_cold_state = X86ColdStubState{};
    prism::CpuState cpu_ind{};
    cpu_ind.gpr[1] = 5ULL;
    cpu_ind.gpr[2] = 0x8000'6000ULL;
    cpu_ind.jump_cache_ptr = jc.data();
    cpu_ind.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu_ind, ind_res.Value().entry).IsOk());
    EXPECT_EQ(cpu_ind.gpr[31], 1ULL);
    EXPECT_EQ(cpu_ind.pc, 0x8000'6004ULL);

    // 2b. Mid-TB synchronous trap unwinds cleanly via `mov rsp, rbp`.
    g_x86_cold_state = X86ColdStubState{};
    g_x86_cold_state.trap_on_load = true;
    prism::CpuState cpu_trap{};
    cpu_trap.gpr[1] = 5ULL;
    cpu_trap.gpr[2] = 0x8000'6000ULL;
    cpu_trap.exec_budget = 10;
    ASSERT_TRUE(trampoline.Enter(cpu_trap, ind_res.Value().entry).IsOk());
    EXPECT_TRUE(cpu_trap.trap_pending);
    EXPECT_EQ(cpu_trap.exit_reason, static_cast<uint64_t>(prism::JitExitReason::TRAP));

    // 2c. Entry `exec_budget == 0` exits cleanly before touching dynamic frame.
    g_x86_cold_state = X86ColdStubState{};
    prism::CpuState cpu_budget{};
    cpu_budget.exec_budget = 0;
    ASSERT_TRUE(trampoline.Enter(cpu_budget, ind_res.Value().entry).IsOk());
    EXPECT_EQ(cpu_budget.exit_reason, static_cast<uint64_t>(prism::JitExitReason::BUDGET_EXPIRED));
    EXPECT_EQ(cpu_budget.pc, 0x8000'7000ULL);
    EXPECT_EQ(g_x86_cold_state.load_calls, 0ULL);

    // 2d. Frame exceeding `kMaxDynamicSpillFrameBytes` (`32768 B`) returns `JIT_ERROR`.
    constexpr size_t kNumOverflow = 4110;
    prism::IrBuilder b_over(0x8000'8000ULL);
    const prism::IrTemp over_base = b_over.EmitReadGpr(1);
    std::vector<prism::IrTemp> over_live;
    over_live.reserve(kNumOverflow);
    for (size_t i = 0; i < kNumOverflow; ++i) {
      const prism::IrTemp k = b_over.EmitConst(static_cast<uint64_t>(i + 1U));
      over_live.push_back(b_over.EmitAlu(prism::IrOp::ADD, over_base, k));
    }
    (void)b_over.EmitCallHelper(check_rsp_stub, {over_live[0]}, false);
    prism::IrTemp over_acc = over_live[0];
    for (size_t i = 1; i < over_live.size(); ++i) {
      over_acc = b_over.EmitAlu(prism::IrOp::ADD, over_acc, over_live[i]);
    }
    b_over.EmitWriteGpr(30, over_acc);
    b_over.EmitExitDirect(0, 0x8000'8004ULL, 1);

    const auto over_res = backend.Compile(b_over.Block(), cache);
    ASSERT_FALSE(over_res.IsOk());
    EXPECT_EQ(over_res.GetStatus().Code(), prism::ErrorCode::JIT_ERROR);
  }
}

#else   // !defined(PRISM_HOST_ARM64) && !defined(PRISM_HOST_X86_64)

TEST(JitRuntimeTest, UnimplementedHostJitReportsUnimplementedStatus) {
  EXPECT_FALSE(prism::HostHasJitBackend());

  const auto tramp_res = prism::GetSharedHostTrampoline();
  ASSERT_FALSE(tramp_res.IsOk());
  EXPECT_EQ(tramp_res.GetStatus().Code(), prism::ErrorCode::UNIMPLEMENTED);

  // Also verify `CreateHostJitBackend` reports `ErrorCode::UNIMPLEMENTED`.
  class DummyTrampoline final : public prism::JitTrampoline {
   public:
    void* ExitEpilogueAddr() const noexcept override { return nullptr; }
    void* EnterEntryAddr() const noexcept override { return nullptr; }
    size_t CodeSize() const noexcept override { return 0; }
    prism::HostArch Arch() const noexcept override { return prism::CurrentHostArch(); }

   protected:
    void EnterRaw(prism::CpuState&, void*) const noexcept override {}
  };

  DummyTrampoline dummy_trampoline;
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();
  const auto backend_res = prism::CreateHostJitBackend(dummy_trampoline, helpers);
  ASSERT_FALSE(backend_res.IsOk());
  EXPECT_EQ(backend_res.GetStatus().Code(), prism::ErrorCode::UNIMPLEMENTED);
}

#endif  // defined(PRISM_HOST_ARM64) / defined(PRISM_HOST_X86_64)

}  // namespace
