// =============================================================================
// jit/arm64/trampoline.cpp — Shared ARM64 AAPCS64 Enter/Exit JIT Trampoline
// =============================================================================
//
// Register Convention inside Compiled Translation Blocks (Darwin AAPCS64):
// -------------------------------------------------------------------------
//   x0  – x15  : Caller-saved allocatable pool (`TargetRegInfo::caller_saved`)
//   x16 – x17  : Backend intra-instruction scratch registers (IP0/IP1)
//   x18        : Apple Darwin platform-reserved register (NEVER touched!)
//   x19        : Fixed `CpuState*` pointer (`gpr[32]` sits at `[x19, #0]`)
//   x20        : Fixed signed remaining `exec_budget` counter
//   x21        : Fixed non-null `SoftTlbEntry*` base pointer (dummy table if null)
//   x22 – x27  : Callee-saved allocatable pool (`TargetRegInfo::callee_saved`)
//   x28        : Reserved (saved/restored by trampoline, excluded from pool)
//   x29 (fp)   : AAPCS64 frame pointer -> `{saved_x29, saved_x30}` record
//   x30 (lr)   : AAPCS64 link register (saved on entry, used by helper `blr`)
//   sp         : 16-byte-aligned stack pointer at spill frame base
//
// Trampoline Stack Frame Layout (`enter_jit` -> TB -> `exit_jit`):
// -------------------------------------------------------------------------
//   Low addresses
//   +-----------------------------------------------+  <-- sp (during TB & helper calls)
//   | Spill Slot Area (`kSpillFrameBytes` = 512 B)  |
//   |   [sp, #0]   .. [sp, #504]  (64 x 8-byte)     |  16-byte aligned for `blr` calls!
//   +-----------------------------------------------+  <-- x29 (fp) = sp + 512
//   | [x29, #0]  saved x29 (caller fp)              |
//   | [x29, #8]  saved x30 (caller lr)              |  AAPCS64 frame record (`96` bytes total)
//   | [x29, #16] saved x19                          |
//   | [x29, #24] saved x20                          |
//   | [x29, #32] saved x21                          |
//   | [x29, #40] saved x22                          |
//   | [x29, #48] saved x23                          |
//   | [x29, #56] saved x24                          |
//   | [x29, #64] saved x25                          |
//   | [x29, #72] saved x26                          |
//   | [x29, #80] saved x27                          |
//   | [x29, #88] saved x28                          |
//   +-----------------------------------------------+  <-- SP_entry (caller's sp)
//   High addresses
// =============================================================================

#include "jit/arm64/trampoline.hpp"

#include <asmjit/a64.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "core/cpu_state.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism {

namespace {

// 12 saved GPRs (`x19`–`x30`, 6 register pairs) = 96 bytes (16-byte aligned).
constexpr int32_t kSavedFrameBytes = 96;

// Minimum allocation request for the trampoline's private `JitMemory`; rounds
// up to one host OS page (`16 KiB` on Apple Silicon).
constexpr size_t kTrampolineAllocHintBytes = 4096;

constexpr int32_t kExecBudgetOffset = static_cast<int32_t>(offsetof(CpuState, exec_budget));
constexpr int32_t kTlbPtrOffset = static_cast<int32_t>(offsetof(CpuState, tlb_ptr));
static_assert(offsetof(CpuState, exec_budget) % 8 == 0 &&
                  offsetof(CpuState, exec_budget) <= 4095U * 8U,
              "CpuState::exec_budget must be 8-byte aligned for single-insn ARM64 ldr/str");
static_assert(offsetof(CpuState, tlb_ptr) % 8 == 0 && offsetof(CpuState, tlb_ptr) <= 4095U * 8U,
              "CpuState::tlb_ptr must be 8-byte aligned for single-insn ARM64 ldr");
static_assert(Arm64Trampoline::kSpillFrameBytes % 16U == 0U &&
                  Arm64Trampoline::kSpillFrameBytes <= 4095U,
              "kSpillFrameBytes must be 16-byte aligned and fit in ARM64 add/sub #imm12");

// Shared static all-invalid SoftTLB table loaded into `x21` whenever
// `cpu.tlb_ptr == nullptr`. Because every tag is `kInvalidTlbTag`, any inline
// SoftTLB lookup misses cleanly into the C++ slow path without needing a null
// check on every guest load or store.
const SoftTlbEntry* NullTlbFallback() noexcept {
    alignas(32) static const std::array<SoftTlbEntry, SoftTlb::kSize> kInvalidTlb{};
    return kInvalidTlb.data();
}

Status MakeAsmError(asmjit::Error err, const char* step) {
    return Status::Errorf(ErrorCode::JIT_ERROR, "Arm64Trampoline: AsmJit error at {} ({})", step,
                          asmjit::DebugUtils::errorAsString(err));
}

}  // namespace

Result<Arm64Trampoline> Arm64Trampoline::Create() {
    auto mem_res = JitMemory::Create(kTrampolineAllocHintBytes);
    if (!mem_res.IsOk()) {
        return mem_res.GetStatus();
    }
    JitMemory memory = std::move(mem_res).Value();

    Status asm_err = Status::Ok();
    auto CheckAsm = [&asm_err](asmjit::Error err, const char* step) {
        if (err != asmjit::kErrorOk && asm_err.IsOk()) {
            asm_err = MakeAsmError(err, step);
        }
    };

    asmjit::CodeHolder code;
    CheckAsm(code.init(asmjit::Environment::host()), "CodeHolder::init");
    if (!asm_err.IsOk()) {
        return asm_err;
    }

    asmjit::a64::Assembler a(&code);
    const asmjit::Label enter_label = a.newLabel();
    const asmjit::Label exit_label = a.newLabel();

    // -------------------------------------------------------------------------
    // `enter_jit(CpuState* cpu /* x0 */, void* tb_entry /* x1 */)`
    // -------------------------------------------------------------------------
    CheckAsm(a.bind(enter_label), "bind(enter_label)");

    // Save AAPCS64 frame record (`x29`, `x30`) and allocate the 96-byte save frame,
    // then chain `x29` directly to `{saved_x29, saved_x30}` for clean unwinding.
    CheckAsm(a.stp(asmjit::a64::x29, asmjit::a64::x30,
                   asmjit::a64::ptr_pre(asmjit::a64::sp, -kSavedFrameBytes)),
             "stp x29, x30");
    CheckAsm(a.mov(asmjit::a64::x29, asmjit::a64::sp), "mov x29, sp");

    // Save callee-saved registers `x19`–`x28` (`x18` is NEVER touched on Darwin).
    CheckAsm(a.stp(asmjit::a64::x19, asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::sp, 16)),
             "stp x19, x20");
    CheckAsm(a.stp(asmjit::a64::x21, asmjit::a64::x22, asmjit::a64::ptr(asmjit::a64::sp, 32)),
             "stp x21, x22");
    CheckAsm(a.stp(asmjit::a64::x23, asmjit::a64::x24, asmjit::a64::ptr(asmjit::a64::sp, 48)),
             "stp x23, x24");
    CheckAsm(a.stp(asmjit::a64::x25, asmjit::a64::x26, asmjit::a64::ptr(asmjit::a64::sp, 64)),
             "stp x25, x26");
    CheckAsm(a.stp(asmjit::a64::x27, asmjit::a64::x28, asmjit::a64::ptr(asmjit::a64::sp, 80)),
             "stp x27, x28");

    // Reserve the fixed 16-byte-aligned spill area `[sp, #0..#504]`.
    CheckAsm(a.sub(asmjit::a64::sp, asmjit::a64::sp, kSpillFrameBytes), "sub sp, spill");

    // Pin `x19 = CpuState*`, load `x20 = cpu->exec_budget`, pin `x21 = non-null
    // SoftTlbEntry*` (falling back to the static all-invalid table when null),
    // and tail-jump to `tb_entry`.
    CheckAsm(a.mov(asmjit::a64::x19, asmjit::a64::x0), "mov x19, x0");
    CheckAsm(a.ldr(asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::x19, kExecBudgetOffset)),
             "ldr x20, exec_budget");
    CheckAsm(a.ldr(asmjit::a64::x21, asmjit::a64::ptr(asmjit::a64::x19, kTlbPtrOffset)),
             "ldr x21, tlb_ptr");
    const asmjit::Label tlb_ready = a.newLabel();
    CheckAsm(a.cbnz(asmjit::a64::x21, tlb_ready), "cbnz x21, tlb_ready");
    const uint64_t fallback_addr = reinterpret_cast<uint64_t>(NullTlbFallback());
    CheckAsm(a.movz(asmjit::a64::x21, static_cast<uint32_t>(fallback_addr & 0xFFFFULL), 0),
             "movz x21 fallback");
    if (((fallback_addr >> 16) & 0xFFFFULL) != 0ULL) {
        CheckAsm(
            a.movk(asmjit::a64::x21, static_cast<uint32_t>((fallback_addr >> 16) & 0xFFFFULL), 16),
            "movk x21 fallback 16");
    }
    if (((fallback_addr >> 32) & 0xFFFFULL) != 0ULL) {
        CheckAsm(
            a.movk(asmjit::a64::x21, static_cast<uint32_t>((fallback_addr >> 32) & 0xFFFFULL), 32),
            "movk x21 fallback 32");
    }
    if (((fallback_addr >> 48) & 0xFFFFULL) != 0ULL) {
        CheckAsm(
            a.movk(asmjit::a64::x21, static_cast<uint32_t>((fallback_addr >> 48) & 0xFFFFULL), 48),
            "movk x21 fallback 48");
    }
    CheckAsm(a.bind(tlb_ready), "bind tlb_ready");
    CheckAsm(a.br(asmjit::a64::x1), "br x1");

    // -------------------------------------------------------------------------
    // `exit_jit` — Shared Epilogue branched to by compiled TBs via `br x16`
    // -------------------------------------------------------------------------
    CheckAsm(a.bind(exit_label), "bind(exit_label)");

    // Flush updated remaining `exec_budget` back into `CpuState`.
    CheckAsm(a.str(asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::x19, kExecBudgetOffset)),
             "str x20, exec_budget");

    // Pop the spill area and restore `x19`–`x30` in reverse order.
    CheckAsm(a.add(asmjit::a64::sp, asmjit::a64::sp, kSpillFrameBytes), "add sp, spill");
    CheckAsm(a.ldp(asmjit::a64::x19, asmjit::a64::x20, asmjit::a64::ptr(asmjit::a64::sp, 16)),
             "ldp x19, x20");
    CheckAsm(a.ldp(asmjit::a64::x21, asmjit::a64::x22, asmjit::a64::ptr(asmjit::a64::sp, 32)),
             "ldp x21, x22");
    CheckAsm(a.ldp(asmjit::a64::x23, asmjit::a64::x24, asmjit::a64::ptr(asmjit::a64::sp, 48)),
             "ldp x23, x24");
    CheckAsm(a.ldp(asmjit::a64::x25, asmjit::a64::x26, asmjit::a64::ptr(asmjit::a64::sp, 64)),
             "ldp x25, x26");
    CheckAsm(a.ldp(asmjit::a64::x27, asmjit::a64::x28, asmjit::a64::ptr(asmjit::a64::sp, 80)),
             "ldp x27, x28");
    CheckAsm(a.ldp(asmjit::a64::x29, asmjit::a64::x30,
                   asmjit::a64::ptr_post(asmjit::a64::sp, kSavedFrameBytes)),
             "ldp x29, x30");
    CheckAsm(a.ret(asmjit::a64::x30), "ret x30");

    CheckAsm(code.flatten(), "CodeHolder::flatten");
    CheckAsm(code.resolveUnresolvedLinks(), "CodeHolder::resolveUnresolvedLinks");
    if (!asm_err.IsOk()) {
        return asm_err;
    }

    const size_t code_size = code.codeSize();
    if (code_size == 0 || code_size > memory.Size()) {
        return Status::Error(ErrorCode::JIT_ERROR,
                             "Arm64Trampoline: generated stub exceeds dedicated JitMemory page");
    }

    CheckAsm(code.relocateToBase(reinterpret_cast<uint64_t>(memory.Base())),
             "CodeHolder::relocateToBase");

    std::vector<uint8_t> buf(code_size);
    CheckAsm(code.copyFlattenedData(buf.data(), code_size), "CodeHolder::copyFlattenedData");
    if (!asm_err.IsOk()) {
        return asm_err;
    }

    {
        JitMemory::WriteScope write_scope;
        std::memcpy(memory.Base(), buf.data(), code_size);
    }
    JitMemory::InvalidateIcache(memory.Base(), code_size);

    void* const enter_addr = memory.Base() + code.labelOffsetFromBase(enter_label);
    void* const exit_addr = memory.Base() + code.labelOffsetFromBase(exit_label);
    return Arm64Trampoline(std::move(memory), enter_addr, exit_addr, code_size);
}

Arm64Trampoline::Arm64Trampoline(Arm64Trampoline&& other) noexcept
    : memory_(std::move(other.memory_)),
      enter_addr_(other.enter_addr_),
      exit_addr_(other.exit_addr_),
      code_size_(other.code_size_) {
    other.enter_addr_ = nullptr;
    other.exit_addr_ = nullptr;
    other.code_size_ = 0;
}

Arm64Trampoline& Arm64Trampoline::operator=(Arm64Trampoline&& other) noexcept {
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

Status Arm64Trampoline::Enter(CpuState& cpu, void* tb_entry) const {
    if (enter_addr_ == nullptr) {
        return Status::Error(ErrorCode::JIT_ERROR,
                             "Arm64Trampoline::Enter: trampoline has been moved from");
    }
    if (tb_entry == nullptr) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "Arm64Trampoline::Enter: tb_entry must not be null");
    }

    // Anchor `slice_start_budget` before entering JIT code so hot TB exits only
    // decrement signed `x20` and lazy `instret` delta is folded once on return
    // (or before cold C-ABI helper calls).
    if (cpu.exec_budget < 0) {
        cpu.exec_budget = 0;
    }
    cpu.slice_start_budget = cpu.exec_budget;

    using EnterFn = void (*)(CpuState*, void*);
    const auto fn = reinterpret_cast<EnterFn>(enter_addr_);
    fn(&cpu, tb_entry);

    if (cpu.slice_start_budget > cpu.exec_budget) {
        // Use unsigned subtraction to avoid signed overflow UB even on synthetic
        // extreme inputs (e.g., `slice_start_budget == INT64_MAX` overshooting < 0).
        const uint64_t delta =
            static_cast<uint64_t>(cpu.slice_start_budget) - static_cast<uint64_t>(cpu.exec_budget);
        cpu.instret += delta;
    }
    if (cpu.exec_budget < 0) {
        cpu.exec_budget = 0;
    }
    cpu.slice_start_budget = cpu.exec_budget;
    return Status::Ok();
}

}  // namespace prism
