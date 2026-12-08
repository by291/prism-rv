// =============================================================================
// jit/x86_64/trampoline.cpp — Shared SysV x86_64 Enter/Exit JIT Trampoline
// =============================================================================
//
// Register Convention inside Compiled Translation Blocks (SysV AMD64 ABI):
// -------------------------------------------------------------------------
//   rax(0), rcx(1), rdx(2), rsi(6), rdi(7), r8(8), r9(9)
//              : Caller-saved allocatable pool (`TargetRegInfo::caller_saved`)
//   rbx(3), r15(15)
//              : Callee-saved allocatable pool (`TargetRegInfo::callee_saved`)
//   r10(10), r11(11)
//              : Backend intra-instruction scratch registers (never allocated)
//   r12(12)    : Fixed `CpuState*` base pointer (`gpr[32]` sits at `[r12 + 0]`)
//   r13(13)    : Fixed signed remaining `exec_budget` counter (`int64_t`)
//   r14(14)    : Fixed non-null `SoftTlbEntry*` base pointer (dummy if null)
//   rbp(5)     : Frame pointer anchored at `{saved_rbp}` (`rbp % 16 == 0`)
//   rsp(4)     : 16-byte-aligned stack pointer at spill frame base (`rsp % 16 == 0`)
//
// Trampoline Stack Frame Layout (`enter_jit` -> TB -> `exit_jit`):
// -------------------------------------------------------------------------
//   High addresses
//   +--------------------------------------------------+ <-- caller RSP (16B aligned)
//   | Return address pushed by `call enter_jit` (8 B)  |
//   +--------------------------------------------------+ <-- RBP (`push rbp; mov rbp, rsp`)
//   | [rbp - 8]   saved rbx                            |
//   | [rbp - 16]  saved r12                            |  kSavedRegsFrameBytes = 48 B
//   | [rbp - 24]  saved r13                            |  (5 saved GPRs + 8 B alignment pad)
//   | [rbp - 32]  saved r14                            |
//   | [rbp - 40]  saved r15                            |
//   | [rbp - 48]  8-byte alignment pad                 |
//   +--------------------------------------------------+
//   | Spill Slot Area (`[rsp + 0 .. rsp + spill - 8]`) |  default: 512 B (rsp = rbp - 560)
//   |   + Cold MemSlowStub Save Area (above spill)     |  mega-TB: up to 32 KiB (16B aligned)
//   +--------------------------------------------------+ <-- RSP (16B aligned for `call r10`!)
//   Low addresses
// =============================================================================

#include "jit/x86_64/trampoline.hpp"

#include <asmjit/x86.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "jit/jit_abi_offsets.hpp"
#include "jit/trampoline_common.hpp"

namespace prism {

namespace {

static_assert(X86_64Trampoline::kSavedRegsFrameBytes % 16U == 0U,
              "kSavedRegsFrameBytes must preserve 16-byte SysV stack alignment");
static_assert(X86_64Trampoline::kSpillFrameBytes % 16U == 0U,
              "kSpillFrameBytes must be 16-byte aligned for SysV ABI calls");
static_assert(X86_64Trampoline::kMaxDynamicSpillFrameBytes % 16U == 0U,
              "kMaxDynamicSpillFrameBytes must be 16-byte aligned");

}  // namespace

Result<X86_64Trampoline> X86_64Trampoline::Create() {
  Status asm_err = Status::Ok();
  auto CheckAsm = [&asm_err](asmjit::Error err, const char* step) {
    if (err != asmjit::kErrorOk && asm_err.IsOk()) {
      asm_err = jit_abi::MakeJitAsmError("X86_64Trampoline", err, step);
    }
  };

  asmjit::CodeHolder code;
  CheckAsm(code.init(asmjit::Environment(asmjit::Arch::kX64)), "CodeHolder::init");
  if (!asm_err.IsOk()) {
    return asm_err;
  }

  asmjit::x86::Assembler a(&code);
  const asmjit::Label enter_label = a.newLabel();
  const asmjit::Label exit_label = a.newLabel();

  // -------------------------------------------------------------------------
  // `enter_jit(CpuState* cpu /* rdi */, void* tb_entry /* rsi */)`
  // -------------------------------------------------------------------------
  CheckAsm(a.bind(enter_label), "bind(enter_label)");

  // Establish SysV frame record (`rbp % 16 == 0` right after `push rbp`) and
  // allocate both the 48-byte saved-register area and the 512-byte default
  // spill area (`rsp = rbp - 560`, preserving `rsp % 16 == 0`).
  CheckAsm(a.push(asmjit::x86::rbp), "push rbp");
  CheckAsm(a.mov(asmjit::x86::rbp, asmjit::x86::rsp), "mov rbp, rsp");
  CheckAsm(a.sub(asmjit::x86::rsp, kDefaultRspFromRbp), "sub rsp, default_frame");

  // Save SysV callee-saved GPRs at fixed offsets below `rbp` so `exit_jit` can
  // restore them without depending on the active TB's `rsp` depth.
  CheckAsm(a.mov(asmjit::x86::qword_ptr(asmjit::x86::rbp, -8), asmjit::x86::rbx), "save rbx");
  CheckAsm(a.mov(asmjit::x86::qword_ptr(asmjit::x86::rbp, -16), asmjit::x86::r12), "save r12");
  CheckAsm(a.mov(asmjit::x86::qword_ptr(asmjit::x86::rbp, -24), asmjit::x86::r13), "save r13");
  CheckAsm(a.mov(asmjit::x86::qword_ptr(asmjit::x86::rbp, -32), asmjit::x86::r14), "save r14");
  CheckAsm(a.mov(asmjit::x86::qword_ptr(asmjit::x86::rbp, -40), asmjit::x86::r15), "save r15");

  // Pin `r12 = CpuState*`, load `r13 = cpu->exec_budget`, and pin `r14 = non-null
  // SoftTlbEntry*` (falling back to the static all-invalid table when null).
  CheckAsm(a.mov(asmjit::x86::r12, asmjit::x86::rdi), "mov r12, rdi");
  CheckAsm(
      a.mov(asmjit::x86::r13, asmjit::x86::qword_ptr(asmjit::x86::r12, jit_abi::kExecBudgetOffset)),
      "mov r13, exec_budget");
  CheckAsm(
      a.mov(asmjit::x86::r14, asmjit::x86::qword_ptr(asmjit::x86::r12, jit_abi::kTlbPtrOffset)),
      "mov r14, tlb_ptr");

  const asmjit::Label tlb_ready = a.newLabel();
  CheckAsm(a.test(asmjit::x86::r14, asmjit::x86::r14), "test r14, r14");
  CheckAsm(a.jnz(tlb_ready), "jnz tlb_ready");
  CheckAsm(
      a.mov(asmjit::x86::r14, reinterpret_cast<uint64_t>(jit_trampoline_detail::NullTlbFallback())),
      "mov r14, fallback_tlb");
  CheckAsm(a.bind(tlb_ready), "bind tlb_ready");

  // Tail-jump directly into the compiled Translation Block (`rsi`).
  CheckAsm(a.jmp(asmjit::x86::rsi), "jmp rsi");

  // -------------------------------------------------------------------------
  // `exit_jit` — Shared Epilogue branched to by compiled TBs via `jmp r10`
  // -------------------------------------------------------------------------
  CheckAsm(a.bind(exit_label), "bind(exit_label)");

  // Flush updated remaining `exec_budget` back into `CpuState`.
  CheckAsm(
      a.mov(asmjit::x86::qword_ptr(asmjit::x86::r12, jit_abi::kExecBudgetOffset), asmjit::x86::r13),
      "str r13, exec_budget");

  // Restore all SysV callee-saved GPRs directly from `[rbp - 8 .. rbp - 40]`
  // and unwind `rsp` to `rbp`, safely unwinding both 512B TBs and dynamic
  // mega-TBs (including mid-TB trap exits) without tracking active frame size.
  CheckAsm(a.mov(asmjit::x86::rbx, asmjit::x86::qword_ptr(asmjit::x86::rbp, -8)), "restore rbx");
  CheckAsm(a.mov(asmjit::x86::r12, asmjit::x86::qword_ptr(asmjit::x86::rbp, -16)), "restore r12");
  CheckAsm(a.mov(asmjit::x86::r13, asmjit::x86::qword_ptr(asmjit::x86::rbp, -24)), "restore r13");
  CheckAsm(a.mov(asmjit::x86::r14, asmjit::x86::qword_ptr(asmjit::x86::rbp, -32)), "restore r14");
  CheckAsm(a.mov(asmjit::x86::r15, asmjit::x86::qword_ptr(asmjit::x86::rbp, -40)), "restore r15");
  CheckAsm(a.mov(asmjit::x86::rsp, asmjit::x86::rbp), "mov rsp, rbp");
  CheckAsm(a.pop(asmjit::x86::rbp), "pop rbp");
  CheckAsm(a.ret(), "ret");
  if (!asm_err.IsOk()) {
    return asm_err;
  }

  auto fin_res = jit_trampoline_detail::FinalizeTrampolineMemory(code, enter_label, exit_label,
                                                                 "X86_64Trampoline");
  if (!fin_res.IsOk()) {
    return fin_res.GetStatus();
  }
  jit_trampoline_detail::FinalizedTrampoline fin = std::move(fin_res).Value();
  return X86_64Trampoline(std::move(fin.memory), fin.enter_addr, fin.exit_addr, fin.code_size);
}

X86_64Trampoline::X86_64Trampoline(X86_64Trampoline&& other) noexcept
    : memory_(std::move(other.memory_)),
      enter_addr_(other.enter_addr_),
      exit_addr_(other.exit_addr_),
      code_size_(other.code_size_) {
  other.enter_addr_ = nullptr;
  other.exit_addr_ = nullptr;
  other.code_size_ = 0;
}

X86_64Trampoline& X86_64Trampoline::operator=(X86_64Trampoline&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  memory_ = std::move(other.memory_);
  enter_addr_ = other.enter_addr_;
  exit_addr_ = other.exit_addr_;
  code_size_ = other.code_size_;
  other.enter_addr_ = nullptr;
  other.exit_addr_ = nullptr;
  other.code_size_ = 0;
  return *this;
}

void X86_64Trampoline::EnterRaw(CpuState& cpu, void* tb_entry) const noexcept {
  using EnterFn = void (*)(CpuState*, void*);
  const auto fn = reinterpret_cast<EnterFn>(enter_addr_);
  fn(&cpu, tb_entry);
}

}  // namespace prism
