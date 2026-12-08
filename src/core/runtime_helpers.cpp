// =============================================================================
// core/runtime_helpers.cpp — Unified 4-Arg C-ABI Runtime Helper Implementations
// =============================================================================
//
// Implements the core integer, CSR, atomic, and privileged `extern "C"` runtime
// helpers shared identically between the reference `IrInterpreter` and compiled
// ARM64 JIT slow paths / `CALL_HELPER` invocations:
//   - Slow-path memory load/store (`HelperLoadSlow`, `HelperStoreSlow`)
//     delegating to `Mmu::{Load,Store}`, counting SoftTLB misses, clearing any
//     conflicting LR/SC physical reservation, and draining device side effects.
//   - Zicsr read-modify-write (`HelperCsr`) enforcing RISC-V read/write
//     side-effect suppression (`rd == x0` / `rs1 == x0`), exact mid-TB
//     `instret`/`minstret` accounting, and descriptor-driven `ApplyCsrWriteEffects`.
//   - RV64A atomics (`HelperLr`, `HelperSc`, `HelperAmo`) enforcing natural
//     alignment, physical reservation tracking, and Sv39 write permissions.
//   - Synchronous traps and privileged/synchronizing instructions (`HelperTrap`,
//     `HelperMret`, `HelperSret`, `HelperSfenceVma`, `HelperFenceI`, `HelperWfi`),
//     setting `cpu->trap_pending` uniformly on all faults and zeroing
//     `cpu->exec_budget` on privilege/context/synchronization exits.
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

// Resolves the effective data-access privilege mode (`mstatus.MPRV`/`MPP` when
// in M-mode, else `cpu.priv`), matching `Mmu`'s translation privilege rules.
PrivMode EffectiveDataPriv(const CpuState& cpu, const CsrBank& csrs) noexcept {
  if (cpu.priv == PrivMode::MACHINE && (csrs.Mstatus() & csr::kMstatusMprv) != 0ULL) {
    const uint64_t mpp = (csrs.Mstatus() & csr::kMstatusMppMask) >> csr::kMstatusMppShift;
    if (mpp == 0ULL) {
      return PrivMode::USER;
    }
    if (mpp == 1ULL && csrs.Isa().HasSupervisor()) {
      return PrivMode::SUPERVISOR;
    }
  }

  return cpu.priv;
}

// Checks host GDB watchpoints (`Z2`/`Z3`/`Z4`) and architectural `Sdtrig` data
// triggers (`load`/`store`) BEFORE a memory access commits.
//
// Priority matches RISC-V Privileged Spec Table 3.7 (Host GDB > Guest `Sdtrig`
// Load/Store/AMO Address Breakpoint > Address Misaligned > Access/Page Fault):
//   - On host GDB watchpoint hit: sets `env->gdb_watch_hit` and reuses
//     `cpu->trap_pending = true` to abort the TB cleanly with exact `pc` and
//     `instret` while PRESERVING `cpu->reservation_valid` so `sc.w`/`sc.d`
//     succeeds across GDB's remove-step-reinsert cycle.
//   - On guest `Sdtrig` hit: raises architectural `ExceptionCode::BREAKPOINT`
//     (`cause = 3`, `tval = matched_addr`).
bool CheckDataWatchOrTrigger(CpuState* cpu, RuntimeEnv* env, Addr vaddr, uint64_t len, bool is_read,
                             bool is_write, Addr pc, uint16_t insns) noexcept {
  if (!env->suppress_gdb_watchpoints_once && env->gdb_watchpoints != nullptr &&
      !env->gdb_watchpoints->empty()) {
    WatchpointHit hit{};
    if (MatchWatchpoint(*env->gdb_watchpoints, vaddr, len, is_read, is_write, hit)) {
      env->gdb_watch_hit = true;
      env->gdb_watch_info = hit;
      cpu->trap_pending = true;
      cpu->pending_trap = {};
      cpu->pc = pc;
      cpu->instret += insns;
      return true;
    }
  }

  const PrivMode eff_priv = EffectiveDataPriv(*cpu, *env->csrs);
  Addr matched_tval = 0;
  if (env->csrs->MatchDataTrigger(vaddr, len, cpu->priv, eff_priv, is_read, is_write,
                                  matched_tval)) {
    (void)RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::BREAKPOINT, matched_tval), pc, insns);
    return true;
  }

  return false;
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

// Completes synchronous device side effects triggered by an MMIO/slow store on
// the initiating hart's thread: drains any self-targeted SMC invalidation
// (e.g. VirtIO DMA overwriting a compiled code page) and zeros `exec_budget`
// if `SifiveTest` raised `stop_requested`.
void SyncAfterSlowStore(CpuState& cpu, RuntimeEnv& env) {
  if (env.on_drain_smc) {
    env.on_drain_smc();
  }
  if (env.stop_requested != nullptr && env.stop_requested->load(std::memory_order_acquire)) {
    cpu.exec_budget = 0;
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

}  // namespace

void ApplyCsrWriteEffects(uint8_t effects, CpuState& cpu, const CsrBank& csrs, Mmu* mmu,
                          SoftTlb* tlb, const std::function<void()>& on_flush_vaddr_cache) {
  if (effects == csr_effect::kNone) {
    return;
  }

  // 1. Full 4-bank TLB invalidation (`pmpcfg*`/`pmpaddr*` mutations, since
  //    locked PMP rules also constrain M-mode) or 3-bank Sv39/Sv48/Sv57 TLB
  //    invalidation (`satp` / `menvcfg.PBMTE`).
  if ((effects & csr_effect::kFlushAllTlb) != 0U) {
    if (mmu != nullptr) {
      mmu->FlushAllTlb();
    } else if (tlb != nullptr) {
      tlb->FlushAll();
    }
  } else if ((effects & csr_effect::kFlushSv39Tlb) != 0U) {
    if (mmu != nullptr) {
      mmu->FlushSv39Tlb();
    } else if (tlb != nullptr) {
      tlb->FlushSv39();
    }
  }

  // 2. Active 4-bank SoftTLB synchronization (`satp`, `SUM`/`MXR`/`MPRV`/`MPP`).
  //    Switching banks handles `SUM`/`MPRV`/`MPP` with zero TLB flushes, while
  //    `MXR` flushes only the affected Sv39 bank inside `SyncActiveTlb`.
  if ((effects & csr_effect::kSyncTlb) != 0U) {
    if (mmu != nullptr) {
      mmu->SyncActiveTlb(cpu, csrs);
    } else if ((effects & csr_effect::kMxrChanged) != 0U && tlb != nullptr) {
      tlb->FlushSv39();
    }
  }

  // 3. Virtual-address TB & JumpCache invalidation (`satp`, `FS`, `frm_invalid`,
  //    `menvcfg`, `stimecmp`).
  if ((effects & csr_effect::kFlushVaddr) != 0U && on_flush_vaddr_cache) {
    on_flush_vaddr_cache();
  }

  // 4. Slice exit so the execution loop reloads `x21` (`cpu.tlb_ptr`) and
  //    re-evaluates newly enabled pending interrupts or trap controls.
  if ((effects & csr_effect::kExitSlice) != 0U) {
    cpu.exec_budget = 0;
  }
}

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

  const uint8_t size = MemWidthBytes(width);
  if (CheckDataWatchOrTrigger(cpu, env, vaddr, size, /*is_read=*/true, /*is_write=*/false, pc,
                              insns)) {
    return 0;
  }

  uint64_t raw = 0;
  if (!env->mmu->Load(*cpu, *env->csrs, vaddr, size, raw)) {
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
  if (CheckDataWatchOrTrigger(cpu, env, vaddr, size, /*is_read=*/false, /*is_write=*/true, pc,
                              insns)) {
    return 0;
  }

  StorePhysInfo phys_info{};
  StorePhysInfo* phys_out = cpu->reservation_valid ? &phys_info : nullptr;
  if (!env->mmu->Store(*cpu, *env->csrs, vaddr, size, val, phys_out)) {
    return RaiseTrap(cpu, cpu->pending_trap, pc, insns);
  }

  // Reuse the physical slice(s) already translated by `Mmu::Store` to clear
  // any overlapping LR/SC reservation without repeating Sv39 translation.
  if (phys_out != nullptr) {
    if (phys_info.len1 > 0U) {
      InvalidateReservationIfOverlapping(*cpu, phys_info.paddr1, phys_info.len1);
    }
    if (phys_info.len2 > 0U) {
      InvalidateReservationIfOverlapping(*cpu, phys_info.paddr2, phys_info.len2);
    }
  }

  SyncAfterSlowStore(*cpu, *env);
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

  uint8_t write_effects = csr_effect::kNone;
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

    const CsrWriteResult wr = env->csrs->WriteWithEffects(addr, *cpu, new_val);
    if (!wr.ok) {
      cpu->instret = base_instret;
      return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc,
                       insns);
    }
    write_effects = wr.effects;
  }

  if (should_write && addr == csr::kMinstret) {
    // `trans_zicsr` emits `ExitIndirect(..., insns + 1)` immediately after any
    // CSR write; subtract `insns + 1` now so the exit yields exact `new_val`.
    cpu->instret = cpu->instret - (static_cast<uint64_t>(insns) + 1ULL);
  } else {
    cpu->instret = base_instret;
  }

  if (should_write) {
    ApplyCsrWriteEffects(write_effects, *cpu, *env->csrs, env->mmu, env->tlb,
                         env->on_flush_vaddr_cache);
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

  if (CheckDataWatchOrTrigger(cpu, env, vaddr, size, /*is_read=*/true, /*is_write=*/true, pc,
                              insns)) {
    return 0;
  }

  if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ADDRESS_MISALIGNED, vaddr),
                     pc, insns);
  }

  // AMOs always require read+write permission (and set both A and D bits in
  // Sv39/48/57; under base PMP WARL legalization `W=1` implies `R=1`, and
  // passing `size` enforces exact 4/8-byte PMP boundary checks).
  const TranslateResult tr = env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::STORE, size);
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

  // Fallback path for MMIO atomics or standalone unit harnesses without `env->bus`:
  // reuse `tr.paddr` directly via `ReadTranslatedPhys` / `StoreTranslatedPhys`
  // instead of re-translating `vaddr` twice.
  std::unique_lock<std::mutex> mmio_lock;
  if (env->mmio_amo_mutex != nullptr) {
    mmio_lock = std::unique_lock<std::mutex>(*env->mmio_amo_mutex);
  }

  uint64_t raw_old = 0;
  if (!env->mmu->ReadTranslatedPhys(tr.paddr, size, raw_old)) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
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

  if (!env->mmu->StoreTranslatedPhys(*cpu, *env->csrs, vaddr, tr.paddr, size, new_val)) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
  }

  if (mmio_lock.owns_lock()) {
    mmio_lock.unlock();
  }

  InvalidateReservationIfOverlapping(*cpu, tr.paddr, size);
  SyncAfterSlowStore(*cpu, *env);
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

  if (CheckDataWatchOrTrigger(cpu, env, vaddr, size, /*is_read=*/true, /*is_write=*/false, pc,
                              insns)) {
    return 0;
  }

  if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::LOAD_ADDRESS_MISALIGNED, vaddr), pc,
                     insns);
  }

  const TranslateResult tr = env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::LOAD, size);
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
    if (!env->mmu->ReadTranslatedPhys(tr.paddr, size, raw)) {
      return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::LOAD_ACCESS_FAULT, vaddr), pc,
                       insns);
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

  if (CheckDataWatchOrTrigger(cpu, env, vaddr, size, /*is_read=*/false, /*is_write=*/true, pc,
                              insns)) {
    return 0;
  }

  if ((vaddr & (static_cast<uint64_t>(size) - 1ULL)) != 0ULL) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ADDRESS_MISALIGNED, vaddr),
                     pc, insns);
  }

  const TranslateResult tr = env->mmu->Translate(*cpu, *env->csrs, vaddr, AccessType::STORE, size);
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

  if (!env->mmu->StoreTranslatedPhys(*cpu, *env->csrs, vaddr, tr.paddr, size, src_val)) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
  }

  SyncAfterSlowStore(*cpu, *env);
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
  } else if (env->mmu != nullptr) {
    env->mmu->FlushTlbVaddr(vaddr);
  } else if (env->tlb != nullptr) {
    env->tlb->FlushVaddr(vaddr);
  }

  ApplyCsrWriteEffects(csr_effect::kFlushVaddr | csr_effect::kExitSlice, *cpu, *env->csrs, env->mmu,
                       env->tlb, env->on_flush_vaddr_cache);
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
  // re-translating any instruction block on this hart, then drain any queued
  // cross-hart SMC invalidations and serialize the TB slice.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (env->on_drain_smc) {
    env->on_drain_smc();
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

uint64_t HelperCboZero(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  const uint64_t vaddr = a0;
  const uint16_t insns = static_cast<uint16_t>(a1);
  const uint64_t pc = a2;
  const uint64_t raw_tval = a3;

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::STORE_AMO_ACCESS_FAULT, vaddr), pc,
                     insns);
  }

  // Defensive privilege check for direct helper or interpreter callers;
  // normal translated TBs already gate `cbo.zero` via `TbSpecFlags::cboz_enabled`.
  if (!env->csrs->CanExecuteCboZero(cpu->priv)) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw_tval), pc,
                     insns);
  }

  if (env->stats != nullptr) {
    ++env->stats->tlb_misses;
  }

  if (CheckDataWatchOrTrigger(cpu, env, vaddr & ~csr::kCacheBlockMask, csr::kCacheBlockSize,
                              /*is_read=*/false, /*is_write=*/true, pc, insns)) {
    return 0;
  }

  uint64_t paddr_base = 0;
  if (!env->mmu->CboZero(*cpu, *env->csrs, vaddr, &paddr_base)) {
    return RaiseTrap(cpu, cpu->pending_trap, pc, insns);
  }

  // Invalidate any overlapping local LR/SC reservation on the zeroed 64-byte block.
  InvalidateReservationIfOverlapping(*cpu, paddr_base, csr::kCacheBlockSize);
  return 0;
}

uint64_t HelperCboM(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
  const uint64_t vaddr = a0;
  const CboMOp op = UnpackCboMOp(a1);
  const uint16_t insns = UnpackCboMInsns(a1);
  const uint64_t pc = a2;
  const uint32_t raw = static_cast<uint32_t>(a3);

  RuntimeEnv* env = GetEnv(cpu);
  if (cpu == nullptr || env == nullptr || env->mmu == nullptr || env->csrs == nullptr) {
    return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc, insns);
  }

  bool require_write = false;
  if (op == CboMOp::INVAL) {
    const uint8_t inval_mode = env->csrs->EffectiveCboInvalMode(cpu->priv);
    if (inval_mode == 0U) {
      return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc,
                       insns);
    }
    require_write = (inval_mode == csr::kEnvcfgCbieInval);
  } else {
    if (!env->csrs->CanExecuteCboCleanFlush(cpu->priv)) {
      return RaiseTrap(cpu, TrapCause::Exception(ExceptionCode::ILLEGAL_INSTRUCTION, raw), pc,
                       insns);
    }
  }

  if (!env->mmu->CheckCboM(*cpu, *env->csrs, vaddr, require_write)) {
    return RaiseTrap(cpu, cpu->pending_trap, pc, insns);
  }

  // Coherent emulator DRAM has no software D-cache to flush or invalidate.
  return 0;
}

}  // extern "C"

RuntimeHelperTable MakeDefaultRuntimeHelpers() {
  RuntimeHelperTable table{};
  table.load_slow = &HelperLoadSlow;
  table.store_slow = &HelperStoreSlow;
  table.cbo_zero = &HelperCboZero;
  table.cbo_m = &HelperCboM;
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
