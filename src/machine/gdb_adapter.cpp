// =============================================================================
// machine/gdb_adapter.cpp — Single-Hart `GdbTarget` Implementation
// =============================================================================

#include "machine/gdb_adapter.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "machine/execution_engine.hpp"
#include "machine/hart_context.hpp"

namespace prism {
namespace {

void StoreLe64(uint64_t val, std::vector<uint8_t>& out) {
  out.resize(8U);
  for (size_t i = 0; i < 8U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFULL);
  }
}

void StoreLe32(uint32_t val, std::vector<uint8_t>& out) {
  out.resize(4U);
  for (size_t i = 0; i < 4U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFU);
  }
}

uint64_t LoadLe64(std::span<const uint8_t> data) noexcept {
  uint64_t val = 0;
  for (size_t i = 0; i < 8U; ++i) {
    val |= static_cast<uint64_t>(data[i]) << (i * 8U);
  }
  return val;
}

uint32_t LoadLe32(std::span<const uint8_t> data) noexcept {
  uint32_t val = 0;
  for (size_t i = 0; i < 4U; ++i) {
    val |= static_cast<uint32_t>(data[i]) << (i * 8U);
  }
  return val;
}

}  // namespace

MachineGdbAdapter::MachineGdbAdapter(HartContext& hart0, const IsaConfig& isa,
                                     std::function<void()> on_flush_all_jit)
    : hart_(hart0), isa_(isa), on_flush_all_jit_(std::move(on_flush_all_jit)) {
  InitCsrList();
}

void MachineGdbAdapter::InitCsrList() {
  // Derive the published GDB CSR XML table directly from `CsrBank`'s
  // descriptor registry so adding or gating a CSR never requires updating a
  // second hardcoded name table.
  gdb_csr_list_.clear();

  for (const CsrDescriptor& desc : hart_.csrs.Descriptors()) {
    if (desc.name == nullptr || desc.name[0] == '\0') {
      continue;
    }
    if (hart_.csrs.DebugRead(desc.addr, hart_.cpu).ok) {
      gdb_csr_list_.push_back(GdbCsrEntry{desc.addr, desc.name});
    }
  }
}

bool MachineGdbAdapter::ReadReg(uint32_t regnum, std::vector<uint8_t>& out) const {
  if (regnum < kGdbRegCountGpr) {
    StoreLe64(hart_.cpu.gpr[regnum], out);
    return true;
  }

  if (regnum == kGdbRegPc) {
    StoreLe64(hart_.cpu.pc, out);
    return true;
  }

  if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
    if (!isa_.Has(IsaExt::F)) {
      return false;
    }
    const uint64_t raw = hart_.cpu.fpr[regnum - kGdbRegFprBase];
    if (isa_.Has(IsaExt::D)) {
      StoreLe64(raw, out);
    } else {
      StoreLe32(static_cast<uint32_t>(raw), out);
    }
    return true;
  }

  if (regnum == kGdbRegPriv) {
    StoreLe64(static_cast<uint64_t>(hart_.cpu.priv), out);
    return true;
  }

  if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
    const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
    const CsrResult res = hart_.csrs.DebugRead(addr, hart_.cpu);
    if (!res.ok) {
      return false;
    }
    StoreLe64(res.value, out);
    return true;
  }

  return false;
}

bool MachineGdbAdapter::WriteReg(uint32_t regnum, std::span<const uint8_t> data) {
  if (regnum == 0U) {
    return data.size() == 8U;  // `x0` is architecturally hardwired to zero.
  }

  if (regnum < kGdbRegCountGpr) {
    if (data.size() != 8U) {
      return false;
    }
    hart_.cpu.gpr[regnum] = LoadLe64(data);
    return true;
  }

  if (regnum == kGdbRegPc) {
    if (data.size() != 8U) {
      return false;
    }
    hart_.cpu.pc = LoadLe64(data);
    hart_.env.wfi_requested = false;
    return true;
  }

  if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
    if (!isa_.Has(IsaExt::F)) {
      return false;
    }

    const size_t idx = regnum - kGdbRegFprBase;
    if (isa_.Has(IsaExt::D)) {
      if (data.size() != 8U) {
        return false;
      }
      hart_.cpu.fpr[idx] = LoadLe64(data);
    } else {
      if (data.size() != 4U) {
        return false;
      }
      // NaN-box single-precision writes into 64-bit FPR storage.
      hart_.cpu.fpr[idx] = 0xFFFF'FFFF'0000'0000ULL | static_cast<uint64_t>(LoadLe32(data));
    }

    if (hart_.csrs.MarkFsDirty() && hart_.engine != nullptr) {
      hart_.engine->FlushVaddr(hart_);
    }
    return true;
  }

  if (regnum == kGdbRegPriv) {
    if (data.size() != 8U) {
      return false;
    }

    const uint64_t val = LoadLe64(data);
    if (val != static_cast<uint64_t>(PrivMode::USER) &&
        val != static_cast<uint64_t>(PrivMode::SUPERVISOR) &&
        val != static_cast<uint64_t>(PrivMode::MACHINE)) {
      return false;
    }
    if (val == static_cast<uint64_t>(PrivMode::SUPERVISOR) && !isa_.HasSupervisor()) {
      return false;
    }
    if (val == static_cast<uint64_t>(PrivMode::USER) && !isa_.HasUser()) {
      return false;
    }

    hart_.cpu.priv = static_cast<PrivMode>(val);
    hart_.mmu.SyncActiveTlb(hart_.cpu, hart_.csrs);
    if (hart_.engine != nullptr) {
      hart_.engine->SyncPriv(hart_, hart_.cpu.priv);
    }
    return true;
  }

  if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
    if (data.size() != 8U) {
      return false;
    }

    const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
    const CsrWriteResult wr = hart_.csrs.DebugWriteWithEffects(addr, hart_.cpu, LoadLe64(data));
    if (!wr.ok) {
      return false;
    }

    ApplyCsrWriteEffects(wr.effects, hart_.cpu, hart_.csrs, &hart_.mmu, &hart_.tlb, [this]() {
      if (hart_.engine != nullptr) {
        hart_.engine->FlushVaddr(hart_);
      }
    });
    return true;
  }

  return false;
}

bool MachineGdbAdapter::ReadMemory(Addr vaddr, size_t len, std::vector<uint8_t>& out) const {
  out.resize(len);
  if (len == 0U) {
    return true;
  }
  return hart_.mmu.DebugRead(hart_.cpu, hart_.csrs, vaddr, len, out.data());
}

bool MachineGdbAdapter::WriteMemory(Addr vaddr, std::span<const uint8_t> data) {
  if (data.empty()) {
    return true;
  }
  return hart_.mmu.DebugWrite(hart_.cpu, hart_.csrs, vaddr, data.size(), data.data());
}

bool MachineGdbAdapter::AddBreakpoint(Addr vaddr, bool is_hw) {
  auto& specific = is_hw ? hw_breakpoints_ : sw_breakpoints_;
  specific.insert(vaddr);
  const bool newly_added = all_breakpoints_.insert(vaddr).second;
  if (newly_added && on_flush_all_jit_) {
    // Flush cached multi-instruction TBs so no previously compiled block
    // spans across `vaddr` or chains directly into it.
    on_flush_all_jit_();
  }
  return true;
}

bool MachineGdbAdapter::RemoveBreakpoint(Addr vaddr, bool is_hw) {
  auto& specific = is_hw ? hw_breakpoints_ : sw_breakpoints_;
  specific.erase(vaddr);
  if (!sw_breakpoints_.contains(vaddr) && !hw_breakpoints_.contains(vaddr)) {
    if (all_breakpoints_.erase(vaddr) > 0U && on_flush_all_jit_) {
      on_flush_all_jit_();
    }
  }
  return true;
}

void MachineGdbAdapter::ClearAllBreakpoints() {
  const bool had_any = !all_breakpoints_.empty();
  sw_breakpoints_.clear();
  hw_breakpoints_.clear();
  all_breakpoints_.clear();
  if (had_any && on_flush_all_jit_) {
    on_flush_all_jit_();
  }
}

GdbStopReason MachineGdbAdapter::BreakpointStopReason(Addr pc) const noexcept {
  if (sw_breakpoints_.contains(pc)) {
    return GdbStopReason::SW_BREAK;
  }
  if (hw_breakpoints_.contains(pc)) {
    return GdbStopReason::HW_BREAK;
  }
  return GdbStopReason::TRAP;
}

}  // namespace prism
