// =============================================================================
// core/runtime_helpers.cpp — Unified 4-Arg C-ABI Runtime Helper Implementations
// =============================================================================
//
// Implements all 12 `extern "C"` runtime helpers shared identically between the
// reference `IrInterpreter` and compiled ARM64 JIT slow paths / `CallHelper`
// invocations:
//   - Slow-path memory load/store (`helper_load_slow`, `helper_store_slow`)
//     delegating to `Mmu::{load,store}`, counting SoftTLB misses, and clearing
//     any conflicting LR/SC physical reservation on guest stores.
//   - Zicsr read-modify-write (`helper_csr`) enforcing RISC-V read/write
//     side-effect suppression (`rd == x0` / `rs1 == x0`), exact mid-TB
//     `instret`/`minstret` accounting, and context/IRQ exit barriers.
//   - RV64A atomics (`helper_lr`, `helper_sc`, `helper_amo`) enforcing natural
//     alignment, physical reservation tracking, and Sv39 write permissions.
//   - Synchronous traps and privileged/synchronizing instructions (`helper_trap`,
//     `helper_mret`, `helper_sret`, `helper_sfence_vma`, `helper_fence_i`,
//     `helper_wfi`), setting `cpu->trap_pending` uniformly on all faults and
//     zeroing `cpu->exec_budget` on privilege/context/synchronization exits.
// =============================================================================

#include "core/runtime_helpers.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/stats.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "ir/ir_op.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism {
namespace {

RuntimeEnv* get_env(CpuState* cpu) noexcept {
    return (cpu != nullptr) ? static_cast<RuntimeEnv*>(cpu->machine_ptr) : nullptr;
}

uint64_t raise_trap(CpuState* cpu, const TrapCause& trap, uint64_t pc,
                    uint16_t insns_so_far) noexcept {
    if (cpu != nullptr) {
        cpu->trap_pending = true;
        cpu->pending_trap = trap;
        cpu->pc = pc;
        cpu->instret += insns_so_far;
        cpu->reservation_valid = false;
        cpu->reservation_paddr = 0;
    }
    return 0;
}

// Overflow-safe interval overlap check over `[a_start, a_start + a_len)` and
// `[b_start, b_start + b_len)`.
constexpr bool ranges_overlap(uint64_t a_start, uint64_t a_len, uint64_t b_start,
                              uint64_t b_len) noexcept {
    if (a_len == 0ULL || b_len == 0ULL) {
        return false;
    }
    return (a_start < b_start) ? ((b_start - a_start) < a_len) : ((a_start - b_start) < b_len);
}

void invalidate_reservation_if_overlapping(CpuState& cpu, uint64_t paddr, uint64_t len) noexcept {
    if (!cpu.reservation_valid) {
        return;
    }
    const uint64_t res_base = cpu.reservation_paddr & ~uint64_t{7};
    if (ranges_overlap(paddr, len, res_base, 8ULL)) {
        cpu.reservation_valid = false;
        cpu.reservation_paddr = 0;
    }
}

void invalidate_reservation_for_store(CpuState& cpu, const CsrBank& csrs, Mmu& mmu, uint64_t vaddr,
                                      uint8_t size) {
    if (!cpu.reservation_valid) {
        return;
    }

    const uint64_t page_offset = vaddr & kPageMask;
    if (page_offset + size <= kPageSize) {
        const TranslateResult tr = mmu.translate(cpu, csrs, vaddr, AccessType::Store);
        if (tr.ok) {
            invalidate_reservation_if_overlapping(cpu, tr.paddr, size);
        }
        return;
    }

    const size_t first_len = static_cast<size_t>(kPageSize - page_offset);
    const size_t second_len = size - first_len;
    const TranslateResult tr1 = mmu.translate(cpu, csrs, vaddr, AccessType::Store);
    if (tr1.ok) {
        invalidate_reservation_if_overlapping(cpu, tr1.paddr, first_len);
    }
    const TranslateResult tr2 = mmu.translate(cpu, csrs, vaddr + first_len, AccessType::Store);
    if (tr2.ok) {
        invalidate_reservation_if_overlapping(cpu, tr2.paddr, second_len);
    }
}

template <typename UInt, typename SInt>
bool eval_amo_op(AmoOp op, UInt old_val, UInt src_val, UInt& out_val) noexcept {
    const SInt old_s = static_cast<SInt>(old_val);
    const SInt src_s = static_cast<SInt>(src_val);
    switch (op) {
        case AmoOp::Swap:
            out_val = src_val;
            return true;
        case AmoOp::Add:
            out_val = old_val + src_val;
            return true;
        case AmoOp::Xor:
            out_val = old_val ^ src_val;
            return true;
        case AmoOp::And:
            out_val = old_val & src_val;
            return true;
        case AmoOp::Or:
            out_val = old_val | src_val;
            return true;
        case AmoOp::Min:
            out_val = static_cast<UInt>(std::min(old_s, src_s));
            return true;
        case AmoOp::Max:
            out_val = static_cast<UInt>(std::max(old_s, src_s));
            return true;
        case AmoOp::MinU:
            out_val = std::min(old_val, src_val);
            return true;
        case AmoOp::MaxU:
            out_val = std::max(old_val, src_val);
            return true;
        default:
            return false;
    }
}

bool is_irq_control_csr(uint16_t addr) noexcept {
    switch (addr) {
        case csr::kMie:
        case csr::kSie:
        case csr::kMip:
        case csr::kSip:
        case csr::kMideleg:
            return true;
        default:
            return false;
    }
}

void flush_translation_and_exit_slice(CpuState* cpu, RuntimeEnv* env, bool flush_tlb) {
    if (flush_tlb && env->tlb != nullptr) {
        env->tlb->flush_all();
    }
    if (env->on_flush_vaddr_cache) {
        env->on_flush_vaddr_cache();
    }
    cpu->exec_budget = 0;
}

}  // namespace

extern "C" {

uint64_t helper_load_slow(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a3;
    const uint64_t vaddr = a0;
    const MemWidth width = unpack_mem_width(a1);
    const uint16_t insns = unpack_mem_insns(a1);
    const uint64_t pc = a2;

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::LoadAccessFault, vaddr), pc,
                          insns);
    }

    if (env->stats != nullptr) {
        ++env->stats->tlb_misses;
    }

    uint64_t raw = 0;
    if (!env->mmu->load(*cpu, *env->csrs, vaddr, mem_width_bytes(width), raw)) {
        return raise_trap(cpu, cpu->pending_trap, pc, insns);
    }

    return normalize_load_value(width, raw);
}

uint64_t helper_store_slow(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    const uint64_t vaddr = a0;
    const uint64_t val = a1;
    const MemWidth width = unpack_mem_width(a2);
    const uint16_t insns = unpack_mem_insns(a2);
    const uint64_t pc = a3;

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::StoreAmoAccessFault, vaddr), pc,
                          insns);
    }

    if (env->stats != nullptr) {
        ++env->stats->tlb_misses;
    }

    const uint8_t size = mem_width_bytes(width);
    if (!env->mmu->store(*cpu, *env->csrs, vaddr, size, val)) {
        return raise_trap(cpu, cpu->pending_trap, pc, insns);
    }

    invalidate_reservation_for_store(*cpu, *env->csrs, *env->mmu, vaddr, size);
    return 0;
}

uint64_t helper_csr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    const CsrOp op = unpack_csr_op(a0);
    const uint16_t addr = unpack_csr_addr(a0);
    const RegIdx rd = unpack_csr_rd(a0);
    const RegIdx rs1 = unpack_csr_rs1(a0);
    const uint16_t insns = unpack_csr_insns(a0);
    const uint64_t src_val = a1;
    const uint64_t pc = a2;
    const uint32_t raw = static_cast<uint32_t>(a3);

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    const bool should_read = (op != CsrOp::Write) || (rd != 0U);
    const bool should_write = (op == CsrOp::Write) || (rs1 != 0U);

    // Temporarily advance `cpu->instret` by `insns` so mid-TB reads of `instret` /
    // `minstret` / `cycle` / `mcycle` observe all preceding instructions in the TB.
    const uint64_t base_instret = cpu->instret;
    cpu->instret = base_instret + insns;

    uint64_t old_val = 0;
    if (should_read) {
        const CsrResult res = env->csrs->read(addr, *cpu);
        if (!res.ok) {
            cpu->instret = base_instret;
            return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                              insns);
        }
        old_val = res.value;
    }

    bool context_changed = false;
    if (should_write) {
        uint64_t new_val = src_val;
        if (op == CsrOp::Set) {
            new_val = old_val | src_val;
        } else if (op == CsrOp::Clear) {
            new_val = old_val & ~src_val;
        }

        if (!env->csrs->write(addr, *cpu, new_val, context_changed)) {
            cpu->instret = base_instret;
            return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                              insns);
        }
    }

    if (should_write && addr == csr::kMinstret) {
        // `trans_zicsr` emits `ExitIndirect(..., insns + 1)` immediately after any
        // CSR write; subtract `insns + 1` now so the exit yields exact `new_val`.
        cpu->instret = cpu->instret - (static_cast<uint64_t>(insns) + 1ULL);
    } else {
        cpu->instret = base_instret;
    }

    if (should_write) {
        if (context_changed) {
            const bool tlb_affected =
                (addr == csr::kSatp || addr == csr::kMstatus || addr == csr::kSstatus);
            flush_translation_and_exit_slice(cpu, env, tlb_affected);
        } else if (is_irq_control_csr(addr)) {
            cpu->exec_budget = 0;
        }
    }

    return old_val;
}

uint64_t helper_amo(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    const AmoOp op = unpack_amo_op(a0);
    const MemWidth width = unpack_amo_width(a0);
    const uint16_t insns = unpack_amo_insns(a0);
    const uint64_t vaddr = a1;
    const uint64_t src_val = a2;
    const uint64_t pc = a3;

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::StoreAmoAccessFault, vaddr), pc,
                          insns);
    }

    const uint8_t size = mem_width_bytes(width);
    if (size != 4U && size != 8U) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::StoreAmoAccessFault, vaddr), pc,
                          insns);
    }

    if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
        return raise_trap(
            cpu, TrapCause::exception(ExceptionCode::StoreAmoAddressMisaligned, vaddr), pc, insns);
    }

    // AMOs always require write permission (and set both A and D bits in Sv39).
    const TranslateResult tr = env->mmu->translate(*cpu, *env->csrs, vaddr, AccessType::Store);
    if (!tr.ok) {
        return raise_trap(cpu, tr.fault, pc, insns);
    }

    uint64_t raw_old = 0;
    if (!env->mmu->load(*cpu, *env->csrs, vaddr, size, raw_old)) {
        TrapCause fault = cpu->pending_trap;
        if (fault.code == static_cast<uint64_t>(ExceptionCode::LoadAccessFault)) {
            fault.code = static_cast<uint64_t>(ExceptionCode::StoreAmoAccessFault);
        } else if (fault.code == static_cast<uint64_t>(ExceptionCode::LoadPageFault)) {
            fault.code = static_cast<uint64_t>(ExceptionCode::StoreAmoPageFault);
        }
        return raise_trap(cpu, fault, pc, insns);
    }

    uint64_t new_val = 0;
    uint64_t ret_val = 0;
    if (size == 4U) {
        const uint32_t old32 = static_cast<uint32_t>(raw_old);
        uint32_t new32 = 0;
        if (!eval_amo_op<uint32_t, int32_t>(op, old32, static_cast<uint32_t>(src_val), new32)) {
            return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, 0), pc,
                              insns);
        }
        new_val = new32;
        ret_val = sext32(old32);
    } else {
        if (!eval_amo_op<uint64_t, int64_t>(op, raw_old, src_val, new_val)) {
            return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, 0), pc,
                              insns);
        }
        ret_val = raw_old;
    }

    if (!env->mmu->store(*cpu, *env->csrs, vaddr, size, new_val)) {
        return raise_trap(cpu, cpu->pending_trap, pc, insns);
    }

    invalidate_reservation_if_overlapping(*cpu, tr.paddr, size);
    return ret_val;
}

uint64_t helper_lr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a3;
    const MemWidth width = unpack_amo_width(a0);
    const uint16_t insns = unpack_amo_insns(a0);
    const uint64_t vaddr = a1;
    const uint64_t pc = a2;

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::LoadAccessFault, vaddr), pc,
                          insns);
    }

    const uint8_t size = mem_width_bytes(width);
    if (size != 4U && size != 8U) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::LoadAccessFault, vaddr), pc,
                          insns);
    }

    if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::LoadAddressMisaligned, vaddr),
                          pc, insns);
    }

    const TranslateResult tr = env->mmu->translate(*cpu, *env->csrs, vaddr, AccessType::Load);
    if (!tr.ok) {
        return raise_trap(cpu, tr.fault, pc, insns);
    }

    uint64_t raw = 0;
    if (!env->mmu->load(*cpu, *env->csrs, vaddr, size, raw)) {
        return raise_trap(cpu, cpu->pending_trap, pc, insns);
    }

    cpu->reservation_valid = true;
    cpu->reservation_paddr = tr.paddr;
    return normalize_load_value(width, raw);
}

uint64_t helper_sc(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    const MemWidth width = unpack_amo_width(a0);
    const uint16_t insns = unpack_amo_insns(a0);
    const uint64_t vaddr = a1;
    const uint64_t src_val = a2;
    const uint64_t pc = a3;

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::StoreAmoAccessFault, vaddr), pc,
                          insns);
    }

    const uint8_t size = mem_width_bytes(width);
    if (size != 4U && size != 8U) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::StoreAmoAccessFault, vaddr), pc,
                          insns);
    }

    if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
        return raise_trap(
            cpu, TrapCause::exception(ExceptionCode::StoreAmoAddressMisaligned, vaddr), pc, insns);
    }

    const TranslateResult tr = env->mmu->translate(*cpu, *env->csrs, vaddr, AccessType::Store);
    if (!tr.ok) {
        return raise_trap(cpu, tr.fault, pc, insns);
    }

    const bool reserved = cpu->reservation_valid && (cpu->reservation_paddr == tr.paddr);
    cpu->reservation_valid = false;
    cpu->reservation_paddr = 0;

    if (!reserved) {
        return 1ULL;
    }

    if (!env->mmu->store(*cpu, *env->csrs, vaddr, size, src_val)) {
        return raise_trap(cpu, cpu->pending_trap, pc, insns);
    }

    return 0ULL;
}

uint64_t helper_trap(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    if (cpu == nullptr) {
        return 0;
    }

    const uint64_t cause = (a0 == kTrapCauseEcall) ? (8ULL + static_cast<uint64_t>(cpu->priv)) : a0;
    const uint16_t insns = static_cast<uint16_t>(a3);
    return raise_trap(cpu, TrapCause{false, cause, a1}, a2, insns);
}

uint64_t helper_mret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a3;
    const uint64_t pc = a0;
    const uint16_t insns = static_cast<uint16_t>(a1);
    const uint32_t raw = static_cast<uint32_t>(a2);

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    if (!exec_mret(*cpu, *env->csrs)) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    flush_translation_and_exit_slice(cpu, env, /*flush_tlb=*/true);
    return cpu->pc;
}

uint64_t helper_sret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a3;
    const uint64_t pc = a0;
    const uint16_t insns = static_cast<uint16_t>(a1);
    const uint32_t raw = static_cast<uint32_t>(a2);

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    if (!exec_sret(*cpu, *env->csrs)) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    flush_translation_and_exit_slice(cpu, env, /*flush_tlb=*/true);
    return cpu->pc;
}

uint64_t helper_sfence_vma(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a2;
    const uint64_t vaddr = a0;
    const RegIdx rs1 = unpack_sfence_rs1(a1);
    const uint16_t insns = unpack_sfence_insns(a1);
    const uint32_t raw = unpack_sfence_raw(a1);
    const uint64_t pc = a3;

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    if (!env->csrs->isa().has_supervisor() || cpu->priv == PrivMode::User) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    if (cpu->priv == PrivMode::Supervisor && (env->csrs->mstatus() & csr::kMstatusTvm) != 0ULL) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    if (env->tlb != nullptr) {
        if (rs1 == 0U) {
            env->tlb->flush_all();
        } else {
            env->tlb->flush_vaddr(vaddr);
        }
    }

    flush_translation_and_exit_slice(cpu, env, /*flush_tlb=*/false);
    return 0;
}

uint64_t helper_fence_i(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr) {
        return 0;
    }

    if (env->on_flush_all_tbs) {
        env->on_flush_all_tbs();
    }
    cpu->exec_budget = 0;
    return 0;
}

uint64_t helper_wfi(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    (void)a0;
    const uint64_t pc = a1;
    const uint16_t insns = static_cast<uint16_t>(a2);
    const uint32_t raw = static_cast<uint32_t>(a3);

    RuntimeEnv* env = get_env(cpu);
    if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    if (cpu->priv != PrivMode::Machine && (env->csrs->mstatus() & csr::kMstatusTw) != 0ULL) {
        return raise_trap(cpu, TrapCause::exception(ExceptionCode::IllegalInstruction, raw), pc,
                          insns);
    }

    env->wfi_requested = true;
    cpu->exec_budget = 0;
    return 0;
}

}  // extern "C"

RuntimeHelperTable make_default_runtime_helpers() {
    RuntimeHelperTable table{};
    table.load_slow = &helper_load_slow;
    table.store_slow = &helper_store_slow;
    table.csr = &helper_csr;
    table.amo = &helper_amo;
    table.lr = &helper_lr;
    table.sc = &helper_sc;
    table.trap = &helper_trap;
    table.mret = &helper_mret;
    table.sret = &helper_sret;
    table.sfence_vma = &helper_sfence_vma;
    table.fence_i = &helper_fence_i;
    table.wfi = &helper_wfi;
    return table;
}

}  // namespace prism
