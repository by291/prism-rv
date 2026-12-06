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
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/stats.hpp"
#include "core/trap.hpp"
#include "core/types.hpp"
#include "ir/ir_op.hpp"
#include "mmu/address_space.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism {
namespace {

RuntimeEnv* GetEnv(CpuState* cpu) noexcept {
  return (cpu != nullptr) ? static_cast<RuntimeEnv*>(cpu->machine_ptr) : nullptr;
}

uint64_t RaiseTrap(CpuState* cpu, const TrapCause& trap, uint64_t pc,
                   uint16_t insns_so_far) noexcept {
  if (cpu != nullptr) {
    cpu->trap_pending = true;
    cpu->pending_trap = trap;
    cpu->pc = pc;
    cpu->instret += insns_so_far;
    cpu->reservation_valid = false;
    cpu->reservation_paddr = 0;
    cpu->reservation_value = 0;
    cpu->reservation_size = 0;
  }
  return 0;
}

// Overflow-safe interval overlap check over `[a_start, a_start + a_len)` and
// `[b_start, b_start + b_len)`.
constexpr bool RangesOverlap(uint64_t a_start, uint64_t a_len, uint64_t b_start,
                             uint64_t b_len) noexcept {
  if (a_len == 0ULL || b_len == 0ULL) {
    return false;
  }
  return (a_start < b_start) ? ((b_start - a_start) < a_len) : ((a_start - b_start) < b_len);
}

void InvalidateReservationIfOverlapping(CpuState& cpu, uint64_t paddr, uint64_t len) noexcept {
  if (!cpu.reservation_valid) {
    return;
  }
  const uint64_t res_base = cpu.reservation_paddr & ~uint64_t{7};
  if (RangesOverlap(paddr, len, res_base, 8ULL)) {
    cpu.reservation_valid = false;
    cpu.reservation_paddr = 0;
    cpu.reservation_value = 0;
    cpu.reservation_size = 0;
  }
}

void InvalidateReservationForStore(CpuState& cpu, const CsrBank& csrs, Mmu& mmu, uint64_t vaddr,
                                   uint8_t size) {
  if (!cpu.reservation_valid) {
    return;
  }

  const uint64_t page_offset = vaddr & kPageMask;
  if (page_offset + size <= kPageSize) {
    const TranslateResult tr = mmu.Translate(cpu, csrs, vaddr, AccessType::STORE);
    if (tr.ok) {
      InvalidateReservationIfOverlapping(cpu, tr.paddr, size);
    }
    return;
  }

  const size_t first_len = static_cast<size_t>(kPageSize - page_offset);
  const size_t second_len = size - first_len;
  const TranslateResult tr1 = mmu.Translate(cpu, csrs, vaddr, AccessType::STORE);
  if (tr1.ok) {
    InvalidateReservationIfOverlapping(cpu, tr1.paddr, first_len);
  }
  const TranslateResult tr2 = mmu.Translate(cpu, csrs, vaddr + first_len, AccessType::STORE);
  if (tr2.ok) {
    InvalidateReservationIfOverlapping(cpu, tr2.paddr, second_len);
  }
}

template <typename UInt, typename SInt>
bool EvalAmoOp(AmoOp op, UInt old_val, UInt src_val, UInt& out_val) noexcept {
  const SInt old_s = static_cast<SInt>(old_val);
  const SInt src_s = static_cast<SInt>(src_val);
  switch (op) {
    case AmoOp::SWAP:
      out_val = src_val;
      return true;
    case AmoOp::ADD:
      out_val = old_val + src_val;
      return true;
    case AmoOp::XOR:
      out_val = old_val ^ src_val;
      return true;
    case AmoOp::AND:
      out_val = old_val & src_val;
      return true;
    case AmoOp::OR:
      out_val = old_val | src_val;
      return true;
    case AmoOp::MIN:
      out_val = static_cast<UInt>(std::min(old_s, src_s));
      return true;
    case AmoOp::MAX:
      out_val = static_cast<UInt>(std::max(old_s, src_s));
      return true;
    case AmoOp::MIN_U:
      out_val = std::min(old_val, src_val);
      return true;
    case AmoOp::MAX_U:
      out_val = std::max(old_val, src_val);
      return true;
    default:
      return false;
  }
}

// Executes a true host hardware atomic RMW directly on naturally aligned guest
// DRAM using C++20 `std::atomic_ref<UInt>` (ARM64 LSE `swpal`/`ldaddal`/CAS).
template <typename UInt, typename SInt>
bool ExecDramAtomicAmo(AmoOp op, uint8_t* dram_ptr, UInt src_val, std::memory_order order,
                       UInt& old_out) noexcept {
  std::atomic_ref<UInt> atom(*reinterpret_cast<UInt*>(dram_ptr));
  switch (op) {
    case AmoOp::SWAP:
      old_out = atom.exchange(src_val, order);
      return true;
    case AmoOp::ADD:
      old_out = atom.fetch_add(src_val, order);
      return true;
    case AmoOp::XOR:
      old_out = atom.fetch_xor(src_val, order);
      return true;
    case AmoOp::AND:
      old_out = atom.fetch_and(src_val, order);
      return true;
    case AmoOp::OR:
      old_out = atom.fetch_or(src_val, order);
      return true;
    case AmoOp::MIN:
    case AmoOp::MAX:
    case AmoOp::MIN_U:
    case AmoOp::MAX_U: {
      UInt cur = atom.load(std::memory_order_acquire);
      while (true) {
        UInt next = 0;
        if (!EvalAmoOp<UInt, SInt>(op, cur, src_val, next)) {
          return false;
        }
        if (atom.compare_exchange_weak(cur, next, order, std::memory_order_acquire)) {
          old_out = cur;
          return true;
        }
      }
    }
    default:
      return false;
  }
}

bool IsIrqControlCsr(uint16_t addr) noexcept {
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

void FlushTranslationAndExitSlice(CpuState* cpu, RuntimeEnv* env, bool flush_tlb) {
  if (flush_tlb && env->tlb != nullptr) {
    env->tlb->FlushAll();
  }
  if (env->on_flush_vaddr_cache) {
    env->on_flush_vaddr_cache();
  }
  cpu->exec_budget = 0;
}

}  // namespace

extern "C" {

uint64_t HelperLoadSlow(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a3;
  const uint64_t vaddr = a0;
  const MemWidth width = UnpackMemWidth(a1);
  const uint16_t insns = UnpackMemInsns(a1);
  const uint64_t pc = a2;

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::LOAD_ACCESS_FAULT, vaddr), pc, insns);
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  uint64_t raw = 0;
  if (!env->mmu->Load(*cpu, *env->csrs, vaddr, MemWidthBytes(width), raw)) {
    return RaiseTrap(cpu, cpu->pending_trap, pc, insns);
  }

  return NormalizeLoadValue(width, raw);
}

uint64_t HelperStoreSlow(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  const uint64_t vaddr = a0;
  const uint64_t val = a1;
  const MemWidth width = UnpackMemWidth(a2);
  const uint16_t insns = UnpackMemInsns(a2);
  const uint64_t pc = a3;

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  const uint8_t size = MemWidthBytes(width);
  if (!env->mmu->Store(*cpu, *env->csrs, vaddr, size, val)) {
    return RaiseTrap(cpu, cpu->pending_trap, pc, insns);
  }

  InvalidateReservationForStore(*cpu, *env->csrs, *env->mmu, vaddr, size);
  return 0;
}

uint64_t HelperCsr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  const CsrOp op = UnpackCsrOp(a0);
  const uint16_t addr = UnpackCsrAddr(a0);
  const RegIdx rd = UnpackCsrRd(a0);
  const RegIdx rs1 = UnpackCsrRs1(a0);
  const uint16_t insns = UnpackCsrInsns(a0);
  const uint64_t src_val = a1;
  const uint64_t pc = a2;
  const uint32_t raw = static_cast<uint32_t>(a3);

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  const bool should_read = (op != CsrOp::WRITE) || (rd != 0U);
  const bool should_write = (op == CsrOp::WRITE) || (rs1 != 0U);

  // Temporarily advance `cpu->instret` by `insns` so mid-TB reads of `instret` /
  // `minstret` / `cycle` / `mcycle` observe all preceding instructions in the TB.
  const uint64_t base_instret = cpu->instret;
  cpu->instret = base_instret + insns;

  uint64_t old_val = 0;
  if (should_read) {
    const CsrResult res = env->csrs->Read(addr, *cpu);
    if (!res.ok) {
      cpu->instret = base_instret;
      return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc,
                       insns);
    }
    old_val = res.value;
  }

  bool context_changed = false;
  const uint64_t old_mstatus = env->csrs->Mstatus();
  const bool old_frm_invalid = (((cpu->fcsr >> csr::kFrmShift) & csr::kFrmMask) >= 5ULL);
  if (should_write) {
    // Per RISC-V Privileged Spec §3.1.9, `CSRRS`/`CSRRC` on `mip`/`sip` return
    // the logical-OR of software and hardware lines in `rd`, but the RMW update
    // modifies ONLY the software-writable latch (`SoftwareMip()`), never
    // latching an asserted external PLIC `SEIP` line into software `mip`.
    const uint64_t rmw_base =
        (addr == csr::kMip || addr == csr::kSip) ? env->csrs->SoftwareMip() : old_val;
    uint64_t new_val = src_val;
    if (op == CsrOp::SET) {
      new_val = rmw_base | src_val;
    } else if (op == CsrOp::CLEAR) {
      new_val = rmw_base & ~src_val;
    }

    if (!env->csrs->Write(addr, *cpu, new_val, context_changed)) {
      cpu->instret = base_instret;
      return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc,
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
    if (addr == csr::kMstatus || addr == csr::kSstatus) {
      const uint64_t new_mstatus = env->csrs->Mstatus();
      const uint64_t changed_bits = old_mstatus ^ new_mstatus;
      if ((changed_bits & csr::kMstatusTranslationMask) != 0ULL) {
        // `SUM`, `MXR`, `MPRV`, and `MPP` affect data memory translation only,
        // NEVER instruction fetches. Switching the active 4-bank `SoftTlb`
        // (`USER` / `SUPERVISOR` / `SUPERVISOR_SUM` / `MACHINE`) handles `SUM`,
        // `MPRV`, and `MPP` with ZERO TLB flushes and ZERO vaddr/JumpCache
        // flushes (while `MXR` flushes only the affected Sv39 bank).
        if (env->mmu != nullptr) {
          env->mmu->SyncActiveTlb(*cpu, *env->csrs);
        } else if (env->tlb != nullptr && (changed_bits & csr::kMstatusMxr) != 0ULL) {
          env->tlb->FlushSv39();
        }
        if ((changed_bits & csr::kMstatusFsMask) != 0ULL && env->on_flush_vaddr_cache) {
          env->on_flush_vaddr_cache();
        }
        // Exit the current JIT slice so `Arm64Trampoline::Enter` reloads `x21`
        // from the updated `cpu->tlb_ptr`.
        cpu->exec_budget = 0;
      } else if ((changed_bits & csr::kMstatusFsMask) != 0ULL) {
        // `TbKey::flags` specializes compiled TBs by `mstatus.FS` (`Off`/`Clean`/`Dirty`);
        // flush vaddr/JumpCache bindings without touching `SoftTlb`.
        FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/false);
      } else if ((((~old_mstatus) & new_mstatus & (csr::kMstatusMie | csr::kMstatusSie)) != 0ULL) ||
                 ((changed_bits & (csr::kMstatusTvm | csr::kMstatusTw | csr::kMstatusTsr)) !=
                  0ULL)) {
        // Newly enabled interrupts (`MIE`/`SIE` 0->1) or trap-control
        // bit updates only need a dispatcher re-check, never a TLB flush.
        cpu->exec_budget = 0;
      }
    } else if (addr == csr::kFflags || addr == csr::kFrm || addr == csr::kFcsr) {
      // Writing FP CSRs may transition `mstatus.FS` to `Dirty` or flip `frm_invalid`
      // (`frm >= 5`), both encoded in `TbKey::flags`; flush vaddr/JumpCache only.
      const uint64_t fs_changed = (old_mstatus ^ env->csrs->Mstatus()) & csr::kMstatusFsMask;
      const bool new_frm_invalid = (((cpu->fcsr >> csr::kFrmShift) & csr::kFrmMask) >= 5ULL);
      if (fs_changed != 0ULL || old_frm_invalid != new_frm_invalid) {
        FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/false);
      }
    } else if (context_changed) {
      if (addr == csr::kSatp) {
        if (env->mmu != nullptr) {
          env->mmu->FlushSv39Tlb();
          env->mmu->SyncActiveTlb(*cpu, *env->csrs);
        } else if (env->tlb != nullptr) {
          env->tlb->FlushSv39();
        }
      }
      FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/false);
    } else if (IsIrqControlCsr(addr)) {
      cpu->exec_budget = 0;
    }
  }

  return old_val;
}

uint64_t HelperAmo(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  const AmoOp op = UnpackAmoOp(a0);
  const MemWidth width = UnpackAmoWidth(a0);
  const bool aq = UnpackAmoAq(a0);
  const bool rl = UnpackAmoRl(a0);
  const uint16_t insns = UnpackAmoInsns(a0);
  const uint64_t vaddr = a1;
  const uint64_t src_val = a2;
  const uint64_t pc = a3;

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
  }

  const uint8_t size = MemWidthBytes(width);
  if (size != 4U && size != 8U) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
  }

  if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ADDRESS_MISALIGNED, vaddr),
                     pc, insns);
  }

  // AMOs always require write permission (and set both A and D bits in Sv39).
  const TranslateResult tr = env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::STORE);
  if (!tr.ok) {
    return RaiseTrap(cpu, tr.fault, pc, insns);
  }

  // Fast SMP-safe hardware atomic path directly on naturally aligned guest DRAM.
  if (env->bus != nullptr) {
    if (uint8_t* dram_ptr = env->bus->DramHostPtr(tr.paddr, size)) {
      if ((reinterpret_cast<uintptr_t>(dram_ptr) & (static_cast<uintptr_t>(size) - 1U)) == 0U) {
        const std::memory_order order =
            (aq && rl) ? std::memory_order_seq_cst : std::memory_order_acq_rel;

        uint64_t ret_val = 0;
        if (size == 4U) {
          uint32_t old32 = 0;
          if (!ExecDramAtomicAmo<uint32_t, int32_t>(op, dram_ptr, static_cast<uint32_t>(src_val),
                                                    order, old32)) {
            return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, 0), pc,
                             insns);
          }
          ret_val = Sext32(old32);
        } else {
          uint64_t old64 = 0;
          if (!ExecDramAtomicAmo<uint64_t, int64_t>(op, dram_ptr, src_val, order, old64)) {
            return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, 0), pc,
                             insns);
          }
          ret_val = old64;
        }

        InvalidateReservationIfOverlapping(*cpu, tr.paddr, size);
        // Full fence before checking `IsCodePage` matches `HandleStoreTlbAndSmc`
        // under the C++20 memory model for Dekker SMP SMC coherence.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (env->bus->IsCodePage(tr.paddr) && env->on_code_page_write) {
          env->on_code_page_write(tr.paddr & ~kPageMask);
        }
        return ret_val;
      }
    }
  }

  // Fallback path for MMIO atomics or standalone unit harnesses without `env->bus`.
  std::unique_lock<std::mutex> mmio_lock;
  if (env->mmio_amo_mutex != nullptr) {
    mmio_lock = std::unique_lock<std::mutex>(*env->mmio_amo_mutex);
  }

  uint64_t raw_old = 0;
  if (!env->mmu->Load(*cpu, *env->csrs, vaddr, size, raw_old)) {
    TrapCause fault = cpu->pending_trap;
    if (fault.code == static_cast<uint64_t>(ExceptionCode::LOAD_ACCESS_FAULT)) {
      fault.code = static_cast<uint64_t>(ExceptionCode::STORE_AMO_ACCESS_FAULT);
    } else if (fault.code == static_cast<uint64_t>(ExceptionCode::LOAD_PAGE_FAULT)) {
      fault.code = static_cast<uint64_t>(ExceptionCode::STORE_AMO_PAGE_FAULT);
    }
    return RaiseTrap(cpu, fault, pc, insns);
  }

  uint64_t new_val = 0;
  uint64_t ret_val = 0;
  if (size == 4U) {
    const uint32_t old32 = static_cast<uint32_t>(raw_old);
    uint32_t new32 = 0;
    if (!EvalAmoOp<uint32_t, int32_t>(op, old32, static_cast<uint32_t>(src_val), new32)) {
      return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, 0), pc, insns);
    }
    new_val = new32;
    ret_val = Sext32(old32);
  } else {
    if (!EvalAmoOp<uint64_t, int64_t>(op, raw_old, src_val, new_val)) {
      return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, 0), pc, insns);
    }
    ret_val = raw_old;
  }

  if (!env->mmu->Store(*cpu, *env->csrs, vaddr, size, new_val)) {
    return RaiseTrap(cpu, cpu->pending_trap, pc, insns);
  }

  InvalidateReservationIfOverlapping(*cpu, tr.paddr, size);
  return ret_val;
}

uint64_t HelperLr(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a3;
  const MemWidth width = UnpackAmoWidth(a0);
  const bool aq = UnpackAmoAq(a0);
  const bool rl = UnpackAmoRl(a0);
  const uint16_t insns = UnpackAmoInsns(a0);
  const uint64_t vaddr = a1;
  const uint64_t pc = a2;

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::LOAD_ACCESS_FAULT, vaddr), pc, insns);
  }

  const uint8_t size = MemWidthBytes(width);
  if (size != 4U && size != 8U) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::LOAD_ACCESS_FAULT, vaddr), pc, insns);
  }

  if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::LOAD_ADDRESS_MISALIGNED, vaddr), pc,
                     insns);
  }

  const TranslateResult tr = env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::LOAD);
  if (!tr.ok) {
    return RaiseTrap(cpu, tr.fault, pc, insns);
  }

  uint64_t raw = 0;
  bool loaded_dram = false;
  if (env->bus != nullptr) {
    if (uint8_t* dram_ptr = env->bus->DramHostPtr(tr.paddr, size)) {
      if ((reinterpret_cast<uintptr_t>(dram_ptr) & (static_cast<uintptr_t>(size) - 1U)) == 0U) {
        const std::memory_order order =
            (aq || rl) ? std::memory_order_seq_cst : std::memory_order_acquire;
        if (size == 4U) {
          raw = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(dram_ptr)).load(order);
        } else {
          raw = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(dram_ptr)).load(order);
        }
        loaded_dram = true;
      }
    }
  }

  if (!loaded_dram) {
    if (!env->mmu->Load(*cpu, *env->csrs, vaddr, size, raw)) {
      return RaiseTrap(cpu, cpu->pending_trap, pc, insns);
    }
  }

  cpu->reservation_valid = true;
  cpu->reservation_paddr = tr.paddr;
  cpu->reservation_value = raw;
  cpu->reservation_size = size;
  return NormalizeLoadValue(width, raw);
}

uint64_t HelperSc(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  const MemWidth width = UnpackAmoWidth(a0);
  const bool aq = UnpackAmoAq(a0);
  const bool rl = UnpackAmoRl(a0);
  const uint16_t insns = UnpackAmoInsns(a0);
  const uint64_t vaddr = a1;
  const uint64_t src_val = a2;
  const uint64_t pc = a3;

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
  }

  const uint8_t size = MemWidthBytes(width);
  if (size != 4U && size != 8U) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
  }

  if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ADDRESS_MISALIGNED, vaddr),
                     pc, insns);
  }

  const TranslateResult tr = env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::STORE);
  if (!tr.ok) {
    return RaiseTrap(cpu, tr.fault, pc, insns);
  }

  const bool reserved = cpu->reservation_valid && (cpu->reservation_paddr == tr.paddr) &&
                        (cpu->reservation_size == size);
  const uint64_t expected_val = cpu->reservation_value;
  cpu->reservation_valid = false;
  cpu->reservation_paddr = 0;
  cpu->reservation_value = 0;
  cpu->reservation_size = 0;

  if (!reserved) {
    return 1ULL;
  }

  // QEMU MTTCG-style hardware CAS on guest DRAM: succeeds iff no other hart
  // mutated the reserved word since `lr.w`/`lr.d`.
  if (env->bus != nullptr) {
    if (uint8_t* dram_ptr = env->bus->DramHostPtr(tr.paddr, size)) {
      if ((reinterpret_cast<uintptr_t>(dram_ptr) & (static_cast<uintptr_t>(size) - 1U)) == 0U) {
        const std::memory_order succ =
            (aq || rl) ? std::memory_order_seq_cst : std::memory_order_acq_rel;
        bool cas_ok = false;
        if (size == 4U) {
          uint32_t expected32 = static_cast<uint32_t>(expected_val);
          cas_ok = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(dram_ptr))
                       .compare_exchange_strong(expected32, static_cast<uint32_t>(src_val), succ,
                                                std::memory_order_acquire);
        } else {
          uint64_t expected64 = expected_val;
          cas_ok =
              std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(dram_ptr))
                  .compare_exchange_strong(expected64, src_val, succ, std::memory_order_acquire);
        }

        if (!cas_ok) {
          return 1ULL;
        }

        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (env->bus->IsCodePage(tr.paddr) && env->on_code_page_write) {
          env->on_code_page_write(tr.paddr & ~kPageMask);
        }
        return 0ULL;
      }
    }
  }

  if (!env->mmu->Store(*cpu, *env->csrs, vaddr, size, src_val)) {
    return RaiseTrap(cpu, cpu->pending_trap, pc, insns);
  }

  return 0ULL;
}

uint64_t HelperTrap(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  if (cpu == nullptr) {
    return 0;
  }

  const uint64_t cause = (a0 == kTrapCauseEcall) ? (8ULL + static_cast<uint64_t>(cpu->priv)) : a0;
  const uint16_t insns = static_cast<uint16_t>(a3);
  return RaiseTrap(cpu, TrapCause{false, cause, a1}, a2, insns);
}

uint64_t HelperMret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a3;
  const uint64_t pc = a0;
  const uint16_t insns = static_cast<uint16_t>(a1);
  const uint32_t raw = static_cast<uint32_t>(a2);

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  const PrivMode old_priv = cpu->priv;
  if (!ExecMret(*cpu, *env->csrs)) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  // Switch active 4-bank `SoftTlb` and 3-bank `TbCache` privilege context in
  // O(1) without flushing cached Sv39/M-mode mappings or JumpCaches.
  if (env->mmu != nullptr) {
    env->mmu->SyncActiveTlb(*cpu, *env->csrs);
  }
  if (cpu->priv != old_priv) {
    if (env->on_priv_change) {
      env->on_priv_change(cpu->priv);
    } else if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
  }
  cpu->exec_budget = 0;
  return cpu->pc;
}

uint64_t HelperSret(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a3;
  const uint64_t pc = a0;
  const uint16_t insns = static_cast<uint16_t>(a1);
  const uint32_t raw = static_cast<uint32_t>(a2);

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  const PrivMode old_priv = cpu->priv;
  const uint64_t old_trans = env->csrs->Mstatus() & csr::kMstatusTranslationMask;
  if (!ExecSret(*cpu, *env->csrs)) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  const uint64_t new_trans = env->csrs->Mstatus() & csr::kMstatusTranslationMask;
  if (cpu->priv != old_priv || new_trans != old_trans) {
    if (env->mmu != nullptr) {
      env->mmu->SyncActiveTlb(*cpu, *env->csrs);
    }
    if (cpu->priv != old_priv) {
      if (env->on_priv_change) {
        env->on_priv_change(cpu->priv);
      } else if (env->on_flush_vaddr_cache) {
        env->on_flush_vaddr_cache();
      }
    }
    cpu->exec_budget = 0;
  } else {
    // Same-privilege `sret` (e.g., S->S kernel interrupt return) leaves all
    // virtual mappings intact; only exit the slice so newly enabled IRQs run.
    cpu->exec_budget = 0;
  }
  return cpu->pc;
}

uint64_t HelperSfenceVma(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a2;
  const uint64_t vaddr = a0;
  const RegIdx rs1 = UnpackSfenceRs1(a1);
  const uint16_t insns = UnpackSfenceInsns(a1);
  const uint32_t raw = UnpackSfenceRaw(a1);
  const uint64_t pc = a3;

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  if (!env->csrs->Isa().HasSupervisor() || cpu->priv == PrivMode::USER) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  if (cpu->priv == PrivMode::SUPERVISOR && (env->csrs->Mstatus() & csr::kMstatusTvm) != 0ULL) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  if (rs1 == 0U) {
    if (env->mmu != nullptr) {
      env->mmu->FlushSv39Tlb();
    } else if (env->tlb != nullptr) {
      env->tlb->FlushSv39();
    }
  } else if (env->tlb != nullptr) {
    env->tlb->FlushVaddr(vaddr);
  }

  FlushTranslationAndExitSlice(cpu, env, /*flush_tlb=*/false);
  return 0;
}

uint64_t HelperFenceI(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr) {
    return 0;
  }

  // Ensure prior remote instruction stores are globally visible before
  // re-translating any instruction block on this hart.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (env->on_drain_smc) {
    env->on_drain_smc();
  }
  if (env->on_flush_all_tbs) {
    env->on_flush_all_tbs();
  }
  cpu->exec_budget = 0;
  return 0;
}

uint64_t HelperWfi(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  (void)a0;
  const uint64_t pc = a1;
  const uint16_t insns = static_cast<uint16_t>(a2);
  const uint32_t raw = static_cast<uint32_t>(a3);

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  if (cpu->priv != PrivMode::MACHINE && (env->csrs->Mstatus() & csr::kMstatusTw) != 0ULL) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  env->wfi_requested = true;
  cpu->exec_budget = 0;
  return 0;
}

}  // extern "C"

RuntimeHelperTable MakeDefaultRuntimeHelpers() {
  RuntimeHelperTable table{};
  table.load_slow = &HelperLoadSlow;
  table.store_slow = &HelperStoreSlow;
  table.csr = &HelperCsr;
  table.amo = &HelperAmo;
  table.lr = &HelperLr;
  table.sc = &HelperSc;
  table.trap = &HelperTrap;
  table.mret = &HelperMret;
  table.sret = &HelperSret;
  table.sfence_vma = &HelperSfenceVma;
  table.fence_i = &HelperFenceI;
  table.wfi = &HelperWfi;
  table.fp_arith = &HelperFpArith;
  table.fp_fma = &HelperFpFma;
  table.fp_cmp = &HelperFpCmp;
  table.fp_cvt = &HelperFpCvt;
  table.fp_mark_dirty = &HelperFpMarkDirty;
  return table;
}

}  // namespace prism
