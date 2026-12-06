// =============================================================================
// core/machine.cpp — Full-System RISC-V Machine & Dispatcher Implementation
// =============================================================================

#include "core/machine.hpp"

#include <poll.h>
#include <signal.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>

#include <fmt/format.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "core/trap.hpp"
#include "debug/disassembler.hpp"
#include "debug/gdb_stub.hpp"
#include "debug/gdb_target.hpp"
#include "ir/ir_interpreter.hpp"
#include "ir/ir_printer.hpp"
#include "loader/elf_loader.hpp"

namespace prism {
namespace {

constexpr uint64_t kDefaultSliceBudget = 4096ULL;
constexpr uint64_t kHtifSliceBudget = 256ULL;
constexpr uint64_t kStdinPollInsnInterval = 65536ULL;
constexpr uint64_t kGdbPollInsnInterval = 65536ULL;
constexpr uint32_t kMaxJitHopsPerSlice = 256U;
constexpr uint64_t kStraddlePageOffset = kPageSize - 2ULL;

volatile std::sig_atomic_t g_sigint_received = 0;

void HandleSigint(int /*signum*/) noexcept {
  g_sigint_received = 1;
}

// RAII terminal guard disabling canonical line buffering & host echo ONLY when
// stdin is an interactive TTY, ensuring piped headless runs never fail ioctls.
class RawTerminalGuard {
 public:
  explicit RawTerminalGuard(bool enable_stdin) {
    if (!enable_stdin || ::isatty(STDIN_FILENO) != 1) {
      return;
    }
    if (::tcgetattr(STDIN_FILENO, &orig_termios_) != 0) {
      return;
    }

    struct termios raw = orig_termios_;
    raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
    raw.c_iflag &= ~static_cast<tcflag_t>(IXON);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) {
      return;
    }

    active_ = true;
    g_sigint_received = 0;

    struct sigaction sa{};
    sa.sa_handler = &HandleSigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    if (::sigaction(SIGINT, &sa, &prev_sigint_) == 0) {
      sigaction_installed_ = true;
    }
  }

  ~RawTerminalGuard() {
    if (sigaction_installed_) {
      ::sigaction(SIGINT, &prev_sigint_, nullptr);
    }
    if (active_) {
      ::tcsetattr(STDIN_FILENO, TCSANOW, &orig_termios_);
    }
  }

  RawTerminalGuard(const RawTerminalGuard&) = delete;
  RawTerminalGuard& operator=(const RawTerminalGuard&) = delete;

  bool Active() const noexcept { return active_; }

 private:
  struct termios orig_termios_{};
  struct sigaction prev_sigint_{};
  bool active_ = false;
  bool sigaction_installed_ = false;
};

void WriteStdoutByte(uint8_t byte) {
  for (;;) {
    const ssize_t n = ::write(STDOUT_FILENO, &byte, 1);
    if (n >= 0 || errno != EINTR) {
      return;
    }
  }
}

Result<size_t> ComputeDramBytes(size_t ram_mb) {
  if (ram_mb == 0U) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MachineConfig::ram_mb must be greater than 0");
  }
  constexpr size_t kBytesPerMb = 1024ULL * 1024ULL;
  if (ram_mb > std::numeric_limits<size_t>::max() / kBytesPerMb) {
    return Status::Error(ErrorCode::OVERFLOW_ERROR,
                         "MachineConfig::ram_mb overflows host address space");
  }
  return ram_mb * kBytesPerMb;
}

uint32_t BuildTbFlags(const CsrBank& csrs, const CpuState& cpu, Addr pc) noexcept {
  const uint32_t satp_active = ((csrs.Satp() >> csr::kSatpModeShift) != 0ULL) ? 1U : 0U;
  const uint32_t straddle = ((pc & kPageMask) == kStraddlePageOffset) ? 2U : 0U;
  const uint32_t fs_state = static_cast<uint32_t>(csrs.FsState()) << 2;
  const uint32_t frm_invalid = ((((cpu.fcsr >> csr::kFrmShift) & csr::kFrmMask) >= 5ULL) ? 1U : 0U)
                               << 4;
  return satp_active | straddle | fs_state | frm_invalid;
}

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

// Bridges `GdbStub` to `Machine`'s CPU, CSRs, side-effect-free MMU, and
// breakpoint sets without exposing `Machine` internals in `gdb_stub.hpp`.
class Machine::GdbAdapter final : public GdbTarget {
 public:
  explicit GdbAdapter(Machine& machine) : machine_(machine) {}

  const IsaConfig& Isa() const noexcept override { return machine_.isa_; }

  std::span<const GdbCsrEntry> CsrList() const noexcept override { return machine_.gdb_csr_list_; }

  bool ReadReg(uint32_t regnum, std::vector<uint8_t>& out) const override {
    if (regnum < kGdbRegCountGpr) {
      StoreLe64(machine_.cpu_.gpr[regnum], out);
      return true;
    }

    if (regnum == kGdbRegPc) {
      StoreLe64(machine_.cpu_.pc, out);
      return true;
    }

    if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
      if (!machine_.isa_.Has(IsaExt::F)) {
        return false;
      }
      const uint64_t raw = machine_.cpu_.fpr[regnum - kGdbRegFprBase];
      if (machine_.isa_.Has(IsaExt::D)) {
        StoreLe64(raw, out);
      } else {
        StoreLe32(static_cast<uint32_t>(raw), out);
      }
      return true;
    }

    if (regnum == kGdbRegPriv) {
      StoreLe64(static_cast<uint64_t>(machine_.cpu_.priv), out);
      return true;
    }

    if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
      const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
      const CsrResult res = machine_.csrs_.DebugRead(addr, machine_.cpu_);
      if (!res.ok) {
        return false;
      }
      StoreLe64(res.value, out);
      return true;
    }

    return false;
  }

  bool WriteReg(uint32_t regnum, std::span<const uint8_t> data) override {
    if (regnum == 0U) {
      return data.size() == 8U;  // `x0` is architecturally hardwired to zero.
    }

    if (regnum < kGdbRegCountGpr) {
      if (data.size() != 8U) {
        return false;
      }
      machine_.cpu_.gpr[regnum] = LoadLe64(data);
      return true;
    }

    if (regnum == kGdbRegPc) {
      if (data.size() != 8U) {
        return false;
      }
      machine_.cpu_.pc = LoadLe64(data);
      machine_.env_.wfi_requested = false;
      return true;
    }

    if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
      if (!machine_.isa_.Has(IsaExt::F)) {
        return false;
      }
      const size_t idx = regnum - kGdbRegFprBase;
      if (machine_.isa_.Has(IsaExt::D)) {
        if (data.size() != 8U) {
          return false;
        }
        machine_.cpu_.fpr[idx] = LoadLe64(data);
      } else {
        if (data.size() != 4U) {
          return false;
        }
        // NaN-box single-precision writes into 64-bit FPR storage.
        machine_.cpu_.fpr[idx] = 0xFFFF'FFFF'0000'0000ULL | static_cast<uint64_t>(LoadLe32(data));
      }
      if (machine_.csrs_.MarkFsDirty()) {
        machine_.FlushVaddrJit();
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
      if (val == static_cast<uint64_t>(PrivMode::SUPERVISOR) && !machine_.isa_.HasSupervisor()) {
        return false;
      }
      if (val == static_cast<uint64_t>(PrivMode::USER) && !machine_.isa_.HasUser()) {
        return false;
      }
      machine_.cpu_.priv = static_cast<PrivMode>(val);
      machine_.tlb_.FlushAll();
      machine_.FlushVaddrJit();
      return true;
    }

    if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
      if (data.size() != 8U) {
        return false;
      }
      const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
      const uint8_t old_fs_state = machine_.csrs_.FsState();
      const bool old_frm_invalid =
          (((machine_.cpu_.fcsr >> csr::kFrmShift) & csr::kFrmMask) >= 5ULL);
      bool context_changed = false;
      if (!machine_.csrs_.DebugWrite(addr, machine_.cpu_, LoadLe64(data), context_changed)) {
        return false;
      }
      const uint8_t new_fs_state = machine_.csrs_.FsState();
      const bool new_frm_invalid =
          (((machine_.cpu_.fcsr >> csr::kFrmShift) & csr::kFrmMask) >= 5ULL);
      if (context_changed) {
        machine_.tlb_.FlushAll();
        machine_.FlushVaddrJit();
      } else if (new_fs_state != old_fs_state || new_frm_invalid != old_frm_invalid) {
        // `TbKey::flags` specializes on `FsState()` and `frm_invalid`, so FP CSR
        // mutations (`fflags`/`frm`/`fcsr`) must invalidate vaddr TB bindings.
        machine_.FlushVaddrJit();
      }
      return true;
    }

    return false;
  }

  bool ReadMemory(Addr vaddr, size_t len, std::vector<uint8_t>& out) const override {
    out.resize(len);
    if (len == 0U) {
      return true;
    }
    return machine_.mmu_.DebugRead(machine_.cpu_, machine_.csrs_, vaddr, len, out.data());
  }

  bool WriteMemory(Addr vaddr, std::span<const uint8_t> data) override {
    if (data.empty()) {
      return true;
    }
    return machine_.mmu_.DebugWrite(machine_.cpu_, machine_.csrs_, vaddr, data.size(), data.data());
  }

  bool AddBreakpoint(Addr vaddr, bool is_hw) override {
    auto& specific = is_hw ? machine_.hw_breakpoints_ : machine_.sw_breakpoints_;
    specific.insert(vaddr);
    const bool newly_added = machine_.all_breakpoints_.insert(vaddr).second;
    if (newly_added) {
      // Flush cached multi-instruction TBs so no previously compiled block
      // spans across `vaddr` or chains directly into it.
      machine_.FlushAllJit();
    }
    return true;
  }

  bool RemoveBreakpoint(Addr vaddr, bool is_hw) override {
    auto& specific = is_hw ? machine_.hw_breakpoints_ : machine_.sw_breakpoints_;
    specific.erase(vaddr);
    if (!machine_.sw_breakpoints_.contains(vaddr) && !machine_.hw_breakpoints_.contains(vaddr)) {
      if (machine_.all_breakpoints_.erase(vaddr) > 0U) {
        machine_.FlushAllJit();
      }
    }
    return true;
  }

  void ClearAllBreakpoints() override {
    const bool had_any = !machine_.all_breakpoints_.empty();
    machine_.sw_breakpoints_.clear();
    machine_.hw_breakpoints_.clear();
    machine_.all_breakpoints_.clear();
    if (had_any) {
      machine_.FlushAllJit();
    }
  }

 private:
  Machine& machine_;
};

Machine::JitState::JitState(Arm64Trampoline tramp, CodeCache cache,
                            const RuntimeHelperTable& helpers, ExecStats* stats,
                            Arm64BackendConfig backend_cfg)
    : trampoline(std::move(tramp)),
      code_cache(std::move(cache)),
      backend(trampoline, helpers, backend_cfg),
      tb_cache(code_cache, backend, stats) {}

Result<std::unique_ptr<Machine::JitState>> Machine::JitState::Create(
    const RuntimeHelperTable& helpers, ExecStats* stats, Arm64BackendConfig backend_cfg) {
  auto trampoline_res = Arm64Trampoline::Create();
  if (!trampoline_res.IsOk()) {
    return trampoline_res.GetStatus();
  }
  auto cache_res = CodeCache::Create();
  if (!cache_res.IsOk()) {
    return cache_res.GetStatus();
  }
  return std::unique_ptr<JitState>(new JitState(std::move(trampoline_res).Value(),
                                                std::move(cache_res).Value(), helpers, stats,
                                                backend_cfg));
}

Machine::Machine(const MachineConfig& cfg, const IsaConfig& isa, AddressSpace bus)
    : cfg_(cfg),
      logger_(std::make_shared<spdlog::logger>(
          "prism-rv", std::make_shared<spdlog::sinks::stderr_color_sink_mt>())),
      isa_(isa),
      bus_(std::move(bus)),
      tlb_(),
      csrs_(isa_),
      helpers_(MakeDefaultRuntimeHelpers()),
      translator_(isa_, helpers_),
      sifive_test_([this](int exit_code) {
        poweroff_requested_ = true;
        poweroff_exit_code_ = exit_code;
        cpu_.exec_budget = 0;
      }),
      uart_(plic_, Uart16550::kDefaultIrq),
      virtio_blk_(bus_, plic_, VirtioBlk::kDefaultIrq,
                  [this](uint64_t paddr) { InvalidateCodePage(paddr); }),
      mmu_(bus_, tlb_, [this](uint64_t paddr) { InvalidateCodePage(paddr); }),
      insns_per_tick_(std::max<uint64_t>(1ULL, cfg_.insns_per_tick)) {}

Result<std::unique_ptr<Machine>> Machine::Create(const MachineConfig& cfg) {
  if (cfg.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MachineConfig::kernel_path must not be empty");
  }

  auto dram_bytes_res = ComputeDramBytes(cfg.ram_mb);
  if (!dram_bytes_res.IsOk()) {
    return dram_bytes_res.GetStatus();
  }

  auto isa_res = IsaConfig::Parse(cfg.isa_str);
  if (!isa_res.IsOk()) {
    return isa_res.GetStatus();
  }

  auto bus_res = AddressSpace::Create(kDramBase, dram_bytes_res.Value());
  if (!bus_res.IsOk()) {
    return bus_res.GetStatus();
  }

  std::unique_ptr<Machine> machine(new Machine(cfg, isa_res.Value(), std::move(bus_res).Value()));

  machine->logger_->set_pattern("%v");
  machine->ConfigureTracing();

  // Wire QEMU `virt` MMIO topology.
  const std::array<Status, 5> mmio_statuses = {
      machine->bus_.RegisterMmio(SifiveTest::kBaseAddr, SifiveTest::kSize, &machine->sifive_test_),
      machine->bus_.RegisterMmio(Clint::kBaseAddr, Clint::kSize, &machine->clint_),
      machine->bus_.RegisterMmio(Plic::kBaseAddr, Plic::kSize, &machine->plic_),
      machine->bus_.RegisterMmio(Uart16550::kBaseAddr, Uart16550::kSize, &machine->uart_),
      machine->bus_.RegisterMmio(VirtioBlk::kBaseAddr, VirtioBlk::kSize, &machine->virtio_blk_),
  };
  for (const Status& st : mmio_statuses) {
    if (!st.IsOk()) {
      return st;
    }
  }

  if (machine->cfg_.uart_tx_callback) {
    machine->uart_.SetTxCallback(machine->cfg_.uart_tx_callback);
  } else {
    machine->uart_.SetTxCallback(&WriteStdoutByte);
  }

  if (!machine->cfg_.disk_path.empty() &&
      !machine->virtio_blk_.AttachImage(machine->cfg_.disk_path)) {
    return Status::Errorf(ErrorCode::IO_ERROR, "Machine: failed to attach VirtIO disk image '{}'",
                          machine->cfg_.disk_path);
  }

  auto loaded_res = LoadElf64(machine->cfg_.kernel_path, machine->bus_);
  if (!loaded_res.IsOk()) {
    return loaded_res.GetStatus();
  }
  const LoadedElf& loaded = loaded_res.Value();
  machine->tohost_addr_ = loaded.tohost_addr;

  if (machine->cfg_.exec_mode == MachineConfig::ExecMode::JIT) {
    const Arm64BackendConfig backend_cfg{
        .enable_inline_stats = machine->cfg_.enable_inline_stats,
    };
    auto jit_res = JitState::Create(machine->helpers_, &machine->stats_, backend_cfg);
    if (!jit_res.IsOk()) {
      return jit_res.GetStatus();
    }
    machine->jit_ = std::move(jit_res).Value();
    machine->cpu_.jump_cache_ptr = machine->jit_->tb_cache.JumpCacheData();
  }

  machine->csrs_.SetMtimeSource([raw = machine.get()]() { return raw->clint_.Mtime(); });

  machine->env_.csrs = &machine->csrs_;
  machine->env_.mmu = &machine->mmu_;
  machine->env_.tlb = &machine->tlb_;
  machine->env_.stats = &machine->stats_;
  machine->env_.on_flush_vaddr_cache = [raw = machine.get()]() { raw->FlushVaddrJit(); };
  // All guest DRAM writes and VirtIO DMA touching compiled code pages eagerly
  // invalidate JIT caches via `on_code_page_write_`, so `fence.i` serializes
  // the TB (`exec_budget = 0`) without flushing `CodeCache` on every `userret`.

  machine->cpu_.pc = loaded.entry_pc;
  machine->cpu_.priv = PrivMode::MACHINE;
  machine->cpu_.mhartid = 0;
  machine->cpu_.tlb_ptr = machine->tlb_.Data();
  machine->cpu_.machine_ptr = &machine->env_;

  if (!machine->cfg_.gdb_listen.empty()) {
    machine->InitGdbCsrList();
    machine->gdb_adapter_ = std::make_unique<GdbAdapter>(*machine);
    auto stub_res =
        GdbStub::Create(machine->cfg_.gdb_listen, *machine->gdb_adapter_, machine->logger_);
    if (!stub_res.IsOk()) {
      return stub_res.GetStatus();
    }
    machine->gdb_stub_ = std::move(stub_res).Value();
  }

  return machine;
}

Machine::~Machine() = default;

uint16_t Machine::GdbBoundPort() const noexcept {
  return gdb_stub_ ? gdb_stub_->BoundPort() : 0U;
}

void Machine::InitGdbCsrList() {
  static constexpr std::array<GdbCsrEntry, 61> kCandidateCsrs{{
      {csr::kFflags, "fflags"},
      {csr::kFrm, "frm"},
      {csr::kFcsr, "fcsr"},
      {csr::kCycle, "cycle"},
      {csr::kTime, "time"},
      {csr::kInstret, "instret"},
      {csr::kSstatus, "sstatus"},
      {csr::kSie, "sie"},
      {csr::kStvec, "stvec"},
      {csr::kScounteren, "scounteren"},
      {csr::kSenvcfg, "senvcfg"},
      {csr::kSscratch, "sscratch"},
      {csr::kSepc, "sepc"},
      {csr::kScause, "scause"},
      {csr::kStval, "stval"},
      {csr::kSip, "sip"},
      {csr::kStimecmp, "stimecmp"},
      {csr::kSatp, "satp"},
      {csr::kMstatus, "mstatus"},
      {csr::kMisa, "misa"},
      {csr::kMedeleg, "medeleg"},
      {csr::kMideleg, "mideleg"},
      {csr::kMie, "mie"},
      {csr::kMtvec, "mtvec"},
      {csr::kMcounteren, "mcounteren"},
      {csr::kMenvcfg, "menvcfg"},
      {csr::kMcountinhibit, "mcountinhibit"},
      {csr::kMscratch, "mscratch"},
      {csr::kMepc, "mepc"},
      {csr::kMcause, "mcause"},
      {csr::kMtval, "mtval"},
      {csr::kMip, "mip"},
      {csr::kPmpcfg0, "pmpcfg0"},
      {csr::kPmpcfg2, "pmpcfg2"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 0U), "pmpaddr0"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 1U), "pmpaddr1"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 2U), "pmpaddr2"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 3U), "pmpaddr3"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 4U), "pmpaddr4"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 5U), "pmpaddr5"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 6U), "pmpaddr6"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 7U), "pmpaddr7"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 8U), "pmpaddr8"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 9U), "pmpaddr9"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 10U), "pmpaddr10"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 11U), "pmpaddr11"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 12U), "pmpaddr12"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 13U), "pmpaddr13"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 14U), "pmpaddr14"},
      {static_cast<uint16_t>(csr::kPmpaddr0 + 15U), "pmpaddr15"},
      {csr::kTselect, "tselect"},
      {csr::kTdata1, "tdata1"},
      {csr::kTdata2, "tdata2"},
      {csr::kTdata3, "tdata3"},
      {csr::kMcycle, "mcycle"},
      {csr::kMinstret, "minstret"},
      {csr::kMvendorid, "mvendorid"},
      {csr::kMarchid, "marchid"},
      {csr::kMimpid, "mimpid"},
      {csr::kMhartid, "mhartid"},
      {csr::kMconfigptr, "mconfigptr"},
  }};

  gdb_csr_list_.clear();
  for (const GdbCsrEntry& entry : kCandidateCsrs) {
    if (csrs_.DebugRead(entry.addr, cpu_).ok) {
      gdb_csr_list_.push_back(entry);
    }
  }
}

GdbStopReason Machine::BreakpointStopReason(Addr pc) const noexcept {
  if (sw_breakpoints_.contains(pc)) {
    return GdbStopReason::SW_BREAK;
  }
  if (hw_breakpoints_.contains(pc)) {
    return GdbStopReason::HW_BREAK;
  }
  return GdbStopReason::TRAP;
}

void Machine::ConfigureTracing() {
  if (cfg_.trace_channels.empty()) {
    return;
  }
  std::stringstream ss(cfg_.trace_channels);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (token == "all") {
      trace_tb_ = true;
      trace_trap_ = true;
      trace_irq_ = true;
    } else if (token == "tb") {
      trace_tb_ = true;
    } else if (token == "trap") {
      trace_trap_ = true;
    } else if (token == "irq") {
      trace_irq_ = true;
    }
  }
}

void Machine::InvalidateCodePage(uint64_t paddr) {
  if (jit_) {
    (void)jit_->tb_cache.InvalidatePhysPage(paddr);
  }

  // Unmark `paddr` so physical pages freed by the OS and reused for data/stack
  // regain native SoftTLB write fast paths on the very next store.
  bus_.UnmarkCodePage(paddr);
  cpu_.exec_budget = 0;
}

void Machine::FlushAllJit() {
  if (jit_) {
    jit_->tb_cache.FlushAll();
    jit_->patch_slot_owners.clear();
  }
  bus_.ClearAllCodePages();
}

void Machine::FlushVaddrJit() {
  if (jit_) {
    jit_->tb_cache.FlushVaddrCache();
  }
}

void Machine::AdvanceClintFromRetired(uint64_t max_expected_delta) {
  uint64_t delta = 0;
  if (cpu_.instret >= last_instret_ && (cpu_.instret - last_instret_) <= max_expected_delta) {
    delta = cpu_.instret - last_instret_;
  } else {
    // Guest wrote `minstret` explicitly during the previous slice; count the
    // instruction itself without letting `clint_` jump or underflow.
    delta = 1ULL;
  }
  last_instret_ = cpu_.instret;
  stats_.guest_insns += delta;

  const uint64_t total = tick_remainder_ + delta;
  const uint64_t ticks = total / insns_per_tick_;
  tick_remainder_ = total % insns_per_tick_;
  if (ticks > 0ULL) {
    clint_.AdvanceTicks(ticks);
  }
}

void Machine::SyncIrqLines() {
  csrs_.SetIrqBits(csr::kIrqMtip, clint_.MtipPending());
  csrs_.SetIrqBits(csr::kIrqMsip, clint_.MsipPending());
  csrs_.SetIrqBits(csr::kIrqMeip, plic_.MeipPending());
  csrs_.SetIrqBits(csr::kIrqSeip, plic_.SeipPending());
}

bool Machine::DeliverPendingIrq() {
  const auto irq = CheckPendingInterrupt(cpu_, csrs_);
  if (!irq.has_value()) {
    return false;
  }

  env_.wfi_requested = false;
  if (trace_irq_) {
    logger_->info("[irq] deliver code={} priv={} pc=0x{:x}", irq->code, PrivModeName(cpu_.priv),
                  cpu_.pc);
  }
  const PrivMode old_priv = cpu_.priv;
  const uint64_t old_trans = csrs_.Mstatus() & csr::kMstatusTranslationMask;
  TakeTrap(cpu_, csrs_, *irq);
  const uint64_t new_trans = csrs_.Mstatus() & csr::kMstatusTranslationMask;
  if (cpu_.priv != old_priv || new_trans != old_trans) {
    tlb_.FlushAll();
    FlushVaddrJit();
  }
  return true;
}

bool Machine::PollStdin(int timeout_ms, bool tty_active) {
  if (!cfg_.enable_stdin || stdin_eof_) {
    return false;
  }

  struct pollfd pfd{};
  pfd.fd = STDIN_FILENO;
  pfd.events = POLLIN;

  const int ready = ::poll(&pfd, 1, timeout_ms);
  if (ready <= 0) {
    return false;
  }

  if ((pfd.revents & (POLLERR | POLLNVAL)) != 0 && (pfd.revents & POLLIN) == 0) {
    stdin_eof_ = true;
    return false;
  }

  if ((pfd.revents & (POLLIN | POLLHUP)) == 0) {
    return false;
  }

  uint8_t buf[64];
  const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));
  if (n == 0) {
    stdin_eof_ = true;
    return false;
  }
  if (n < 0) {
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
      return false;
    }
    stdin_eof_ = true;
    return false;
  }

  for (ssize_t i = 0; i < n; ++i) {
    const uint8_t b = buf[i];
    if (tty_active) {
      if (ctrl_a_pending_) {
        ctrl_a_pending_ = false;
        if (b == 'x' || b == 'X') {
          return true;  // QEMU-style Ctrl-A x exits cleanly.
        }
        if (b == 0x01U) {
          uart_.PushRxByte(0x01U);
          continue;
        }
        uart_.PushRxByte(0x01U);
        uart_.PushRxByte(b);
        continue;
      }
      if (b == 0x01U) {
        ctrl_a_pending_ = true;
        continue;
      }
    }
    uart_.PushRxByte(b);
  }
  return false;
}

bool Machine::HandleWfiIdle(bool tty_active) {
  // Per RISC-V Privileged Spec §3.3.3, any locally-enabled interrupt wakes WFI
  // even when global `mstatus.MIE` / `sstatus.SIE` is cleared.
  if ((csrs_.EffectiveMip() & csrs_.Mie()) != 0ULL) {
    env_.wfi_requested = false;
    return true;
  }

  uint64_t next_timer = std::numeric_limits<uint64_t>::max();
  const uint64_t now = clint_.Mtime();
  if ((csrs_.Mie() & csr::kIrqMtip) != 0ULL && clint_.Mtimecmp() > now) {
    next_timer = std::min(next_timer, clint_.Mtimecmp());
  }
  if (isa_.Has(IsaExt::SSTC) && (csrs_.Menvcfg() & csr::kMenvcfgStce) != 0ULL &&
      (csrs_.Mie() & csr::kIrqStip) != 0ULL && csrs_.Stimecmp() > now) {
    next_timer = std::min(next_timer, csrs_.Stimecmp());
  }

  if (gdb_stub_ != nullptr && gdb_stub_->PollRunning()) {
    // Handle any already-buffered `Ctrl-C` (`0x03`) or pending client accept
    // before sleeping inside `poll()`.
    gdb_wfi_interrupted_ = true;
    env_.wfi_requested = false;
    return true;
  }

  const bool can_poll_stdin = cfg_.enable_stdin && !stdin_eof_;
  const int gdb_fd = gdb_stub_ ? gdb_stub_->PollFd() : -1;
  if (!can_poll_stdin && gdb_fd < 0 && next_timer == std::numeric_limits<uint64_t>::max()) {
    logger_->warn("WFI executed with no enabled timers or stdin source; halting");
    return false;
  }

  if (can_poll_stdin || gdb_fd >= 0) {
    const int timeout_ms = (next_timer == std::numeric_limits<uint64_t>::max()) ? 20 : 2;

    if (gdb_fd >= 0) {
      // Multiplex `stdin` and the GDB socket inside one `poll()` call so
      // `Ctrl-C` (`0x03`) or a late attach breaks out of `WFI` immediately.
      struct pollfd pfds[2]{};
      nfds_t nfds = 0;
      int stdin_idx = -1;
      int gdb_idx = -1;

      if (can_poll_stdin) {
        stdin_idx = static_cast<int>(nfds);
        pfds[nfds].fd = STDIN_FILENO;
        pfds[nfds].events = POLLIN;
        ++nfds;
      }

      gdb_idx = static_cast<int>(nfds);
      pfds[nfds].fd = gdb_fd;
      pfds[nfds].events = POLLIN;
      ++nfds;

      const int ready = ::poll(pfds, nfds, timeout_ms);
      if (ready > 0) {
        if (gdb_idx >= 0 && (pfds[gdb_idx].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
          if (gdb_stub_->PollRunning()) {
            gdb_wfi_interrupted_ = true;
            env_.wfi_requested = false;
            return true;
          }
        }
        if (stdin_idx >= 0 && (pfds[stdin_idx].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
          if (PollStdin(/*timeout_ms=*/0, tty_active)) {
            return false;
          }
        }
      }
    } else if (PollStdin(timeout_ms, tty_active)) {
      return false;
    }

    SyncIrqLines();
    if ((csrs_.EffectiveMip() & csrs_.Mie()) != 0ULL) {
      env_.wfi_requested = false;
      return true;
    }
  }

  if (next_timer != std::numeric_limits<uint64_t>::max()) {
    const uint64_t cur = clint_.Mtime();
    if (next_timer > cur) {
      clint_.AdvanceTicks(next_timer - cur);
    }
    env_.wfi_requested = false;
  }

  return true;
}

void Machine::RaiseImmediateTrap(const TrapCause& trap) {
  if (trace_trap_) {
    logger_->info("[trap] is_irq={} code={} tval=0x{:x} pc=0x{:x} priv={}", trap.is_interrupt,
                  trap.code, trap.tval, cpu_.pc, PrivModeName(cpu_.priv));
  }
  const PrivMode old_priv = cpu_.priv;
  const uint64_t old_trans = csrs_.Mstatus() & csr::kMstatusTranslationMask;
  TakeTrap(cpu_, csrs_, trap);
  const uint64_t new_trans = csrs_.Mstatus() & csr::kMstatusTranslationMask;
  if (cpu_.priv != old_priv || new_trans != old_trans) {
    tlb_.FlushAll();
    FlushVaddrJit();
  }
}

void Machine::RunIrInterpStep(uint32_t max_insns_override) {
  const auto* bps = all_breakpoints_.empty() ? nullptr : &all_breakpoints_;
  const IrBlock block =
      translator_.TranslateBlock(cpu_, csrs_, mmu_, cpu_.pc, bps, max_insns_override);
  if (cfg_.dump_ir) {
    logger_->info("[ir] pc=0x{:x}\n{}", block.start_pc, PrintIr(block));
  }
  if (trace_tb_) {
    logger_->info("[tb] ir-interp pc=0x{:x} priv={} insns={}", block.start_pc,
                  PrivModeName(cpu_.priv), block.guest_insn_count);
  }

  static const IrRuntimeHooks kHooks = []() {
    IrRuntimeHooks h{};
    h.guest_load = [](CpuState& cpu, Addr vaddr, MemWidth width, Addr pc, uint16_t insns,
                      uint64_t& out) -> bool {
      out = HelperLoadSlow(&cpu, vaddr, PackMemArg(width, insns), pc, 0);
      return !cpu.trap_pending;
    };
    h.guest_store = [](CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, Addr pc,
                       uint16_t insns) -> bool {
      (void)HelperStoreSlow(&cpu, vaddr, val, PackMemArg(width, insns), pc);
      return !cpu.trap_pending;
    };
    return h;
  }();

  RunIrBlock(block, cpu_, kHooks);

  if (cpu_.trap_pending) {
    const TrapCause trap = cpu_.pending_trap;
    cpu_.trap_pending = false;
    cpu_.pending_trap = {};
    RaiseImmediateTrap(trap);
  }
}

bool Machine::StepOneInstruction(int& exit_code) {
  // Retires exactly one guest instruction via the shared `Translator` IR and
  // `IrInterpreter` without inserting a throwaway 1-insn TB into `TbCache`.
  RunIrInterpStep(/*max_insns_override=*/1U);
  return SyncAfterSlice(1ULL, exit_code);
}

Result<CompiledTb*> Machine::ResolveTb(Addr pc) {
  if (CompiledTb* hit = jit_->tb_cache.LookupVaddr(pc)) {
    return hit;
  }

  const uint64_t align_mask = isa_.Has(IsaExt::C) ? 1ULL : 3ULL;
  if ((pc & align_mask) != 0ULL) {
    RaiseImmediateTrap(TrapCause::Exception(ExceptionCode::INSTRUCTION_ADDRESS_MISALIGNED, pc));
    return static_cast<CompiledTb*>(nullptr);
  }

  const TranslateResult tr = mmu_.Translate(cpu_, csrs_, pc, AccessType::FETCH);
  if (!tr.ok) {
    RaiseImmediateTrap(tr.fault);
    return static_cast<CompiledTb*>(nullptr);
  }

  std::optional<Addr> straddle_paddr2;
  if ((pc & kPageMask) == kStraddlePageOffset) {
    uint64_t lo16 = 0;
    if (!bus_.ReadPhys(tr.paddr, 2, lo16)) {
      RaiseImmediateTrap(TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc));
      return static_cast<CompiledTb*>(nullptr);
    }
    if ((lo16 & 0x3ULL) == 0x3ULL) {
      const TranslateResult tr2 = mmu_.Translate(cpu_, csrs_, pc + 2ULL, AccessType::FETCH);
      if (!tr2.ok) {
        RaiseImmediateTrap(tr2.fault);
        return static_cast<CompiledTb*>(nullptr);
      }
      if (!bus_.IsPhysMapped(tr2.paddr, 2)) {
        RaiseImmediateTrap(
            TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc + 2ULL));
        return static_cast<CompiledTb*>(nullptr);
      }
      straddle_paddr2 = tr2.paddr;
    }
  } else if (!bus_.IsPhysMapped(tr.paddr, 2)) {
    RaiseImmediateTrap(TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc));
    return static_cast<CompiledTb*>(nullptr);
  }

  const TbKey key{tr.paddr, cpu_.priv, BuildTbFlags(csrs_, cpu_, pc)};
  if (CompiledTb* phys_hit = jit_->tb_cache.LookupPhys(key)) {
    if (phys_hit->start_pc == pc) {
      jit_->tb_cache.BindVaddr(pc, *phys_hit);
      return phys_hit;
    }
  }

  const auto* bps = all_breakpoints_.empty() ? nullptr : &all_breakpoints_;
  const IrBlock block = translator_.TranslateBlock(cpu_, csrs_, mmu_, pc, bps);
  if (cfg_.dump_ir) {
    logger_->info("[ir] pc=0x{:x}\n{}", pc, PrintIr(block));
  }

  auto mark_code_page = [this](Addr paddr) {
    if (!bus_.IsCodePage(paddr)) {
      bus_.MarkCodePage(paddr);
      tlb_.InvalidateAllWriteTags();
    }
  };
  mark_code_page(tr.paddr);
  if (straddle_paddr2.has_value()) {
    mark_code_page(*straddle_paddr2);
  }

  auto compiled_res = jit_->backend.Compile(block, jit_->code_cache);
  if (!compiled_res.IsOk()) {
    return compiled_res.GetStatus();
  }
  CompiledTb compiled = compiled_res.Value();
  if (compiled.entry == nullptr) {
    FlushAllJit();
    mark_code_page(tr.paddr);
    if (straddle_paddr2.has_value()) {
      mark_code_page(*straddle_paddr2);
    }
    compiled_res = jit_->backend.Compile(block, jit_->code_cache);
    if (!compiled_res.IsOk()) {
      return compiled_res.GetStatus();
    }
    compiled = compiled_res.Value();
    if (compiled.entry == nullptr) {
      return Status::Error(ErrorCode::JIT_ERROR,
                           "Machine::ResolveTb: ARM64 CodeCache too small for single TB");
    }
  }

  ++stats_.tbs_compiled;
  if (cfg_.dump_asm) {
    auto asm_res = Disassembler::DisassembleArm64(static_cast<const uint8_t*>(compiled.entry),
                                                  compiled.code_size,
                                                  reinterpret_cast<uint64_t>(compiled.entry));
    if (!asm_res.IsOk()) {
      return asm_res.GetStatus();
    }
    logger_->info("[asm] pc=0x{:x}\n{}", pc, asm_res.Value());
  }

  CompiledTb* const stored =
      jit_->tb_cache.Insert(key, pc, compiled, straddle_paddr2.value_or(kInvalidPhysPage));
  if (stored != nullptr) {
    for (uint8_t slot = 0; slot < 2U; ++slot) {
      if (stored->exit_patch_addrs[slot] != nullptr) {
        jit_->patch_slot_owners[stored->exit_patch_addrs[slot]] = {stored, slot};
      }
    }
  }
  return stored;
}

Status Machine::RunJitSlice(uint64_t slice_budget) {
  const uint64_t capped_budget =
      std::min<uint64_t>(slice_budget, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
  cpu_.exec_budget = static_cast<int64_t>(capped_budget);
  CompiledTb* next_tb = nullptr;

  for (uint32_t hop = 0; hop < kMaxJitHopsPerSlice; ++hop) {
    if (g_sigint_received != 0) {
      break;
    }

    if (!all_breakpoints_.empty() && all_breakpoints_.contains(cpu_.pc)) {
      gdb_hit_bp_ = true;
      break;
    }

    CompiledTb* tb = next_tb;
    next_tb = nullptr;
    if (tb == nullptr) {
      auto tb_res = ResolveTb(cpu_.pc);
      if (!tb_res.IsOk()) {
        return tb_res.GetStatus();
      }
      tb = tb_res.Value();
    }
    if (tb == nullptr) {
      break;
    }

    if (trace_tb_) {
      logger_->info("[tb] jit pc=0x{:x} priv={} insns={}", cpu_.pc, PrivModeName(cpu_.priv),
                    tb->guest_insns);
    }

    const uint64_t flush_gen = jit_->tb_cache.FlushCount();
    const uint64_t vflush_gen = jit_->tb_cache.VaddrFlushCount();
    const uint64_t page_inv_gen = jit_->tb_cache.PageInvalidationCount();
    const Status enter_st = jit_->trampoline.Enter(cpu_, tb->entry);
    if (!enter_st.IsOk()) {
      return enter_st;
    }

    if (cpu_.trap_pending) {
      const TrapCause trap = cpu_.pending_trap;
      cpu_.trap_pending = false;
      cpu_.pending_trap = {};
      RaiseImmediateTrap(trap);
      break;
    }

    if (cpu_.exit_reason == static_cast<uint64_t>(JitExitReason::DIRECT_UNCHAINED) &&
        cpu_.exit_slot_addr != 0ULL) {
      // Stop before fetching/translating `next_pc` when the slice budget is
      // already exhausted so `max_insns`, `tohost`, and pending interrupts run
      // before any speculative fault can fire on `next_pc`.
      if (cpu_.exec_budget <= 0) {
        break;
      }

      if (!all_breakpoints_.empty() && all_breakpoints_.contains(cpu_.next_pc)) {
        // Never compile, cache, or direct-chain a TB starting at a breakpoint PC;
        // return cleanly to the dispatcher so the breakpoint fires before execution.
        gdb_hit_bp_ = true;
        break;
      }

      void* const exit_slot = reinterpret_cast<void*>(cpu_.exit_slot_addr);
      CompiledTb* owner_tb = nullptr;
      uint8_t owner_slot = 0;

      if (jit_->tb_cache.FlushCount() == flush_gen &&
          jit_->tb_cache.VaddrFlushCount() == vflush_gen &&
          jit_->tb_cache.PageInvalidationCount() == page_inv_gen) {
        if (const auto it = jit_->patch_slot_owners.find(exit_slot);
            it != jit_->patch_slot_owners.end()) {
          owner_tb = it->second.first;
          owner_slot = it->second.second;
        }
      }

      auto target_res = ResolveTb(cpu_.next_pc);
      if (!target_res.IsOk()) {
        return target_res.GetStatus();
      }
      CompiledTb* const target_tb = target_res.Value();
      if (target_tb == nullptr) {
        break;
      }

      // Guard against stale `owner_tb` if `trampoline.Enter` or `ResolveTb`
      // triggered a `CodeCache` / `TbCache` flush or page invalidation.
      if (owner_tb != nullptr && !owner_tb->invalidated && !target_tb->invalidated &&
          jit_->tb_cache.FlushCount() == flush_gen &&
          jit_->tb_cache.VaddrFlushCount() == vflush_gen &&
          jit_->tb_cache.PageInvalidationCount() == page_inv_gen) {
        const bool cross_page =
            ((owner_tb->start_pc & ~kPageMask) != (target_tb->start_pc & ~kPageMask)) ||
            ((owner_tb->start_pc & kPageMask) == kStraddlePageOffset) ||
            ((target_tb->start_pc & kPageMask) == kStraddlePageOffset);
        bool should_chain = !cross_page;
        if (cross_page) {
          // Defer cross-page patching until an edge executes multiple times
          // within the same vaddr epoch so single-pass syscalls do not thrash
          // W^X permissions and I-cache invalidation across `sfence.vma`.
          const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
          auto& hot = jit_->cross_page_hot[(slot_val >> 2) & JitState::kCrossPageHotMask];
          if (hot.slot_addr == slot_val && hot.flush_gen == flush_gen &&
              hot.vflush_gen == vflush_gen) {
            ++hot.hits;
          } else {
            hot = {slot_val, flush_gen, vflush_gen, 1U};
          }
          should_chain = (hot.hits >= 4U);
        }
        if (should_chain) {
          const Status chain_st = jit_->tb_cache.Chain(*owner_tb, owner_slot, *target_tb);
          if (!chain_st.IsOk()) {
            return chain_st;
          }
        }
      }

      if (cpu_.exec_budget <= 0) {
        break;
      }
      if (jit_->tb_cache.FlushCount() == flush_gen &&
          jit_->tb_cache.VaddrFlushCount() == vflush_gen &&
          jit_->tb_cache.PageInvalidationCount() == page_inv_gen && !target_tb->invalidated &&
          cpu_.pc == cpu_.next_pc) {
        next_tb = target_tb;
      }
      continue;
    }

    if (cpu_.exit_reason == static_cast<uint64_t>(JitExitReason::INDIRECT_MISS) &&
        cpu_.exec_budget > 0) {
      continue;
    }

    // `BudgetExpired` (including serializing helpers that set `exec_budget = 0`).
    break;
  }

  return Status::Ok();
}

bool Machine::SyncAfterSlice(uint64_t max_expected_delta, int& exit_code) {
  stats_.tlb_hits = cpu_.tlb_hits;
  stats_.indirect_cache_hits = cpu_.indirect_cache_hits;
  AdvanceClintFromRetired(max_expected_delta);

  if (poweroff_requested_) {
    exit_code = poweroff_exit_code_;
    return true;
  }

  if (cfg_.enable_htif && tohost_addr_.has_value()) {
    if (const uint8_t* ptr = bus_.DramHostPtr(*tohost_addr_, sizeof(uint64_t))) {
      uint64_t tohost = 0;
      std::memcpy(&tohost, ptr, sizeof(tohost));
      if (tohost != 0ULL) {
        if (tohost == 1ULL) {
          exit_code = 0;
        } else {
          const int code = static_cast<int>(tohost >> 1);
          exit_code = (code != 0) ? code : 1;
        }
        return true;
      }
    }
  }

  if (cfg_.max_insns > 0ULL && stats_.guest_insns >= cfg_.max_insns) {
    exit_code = 0;
    return true;
  }

  return false;
}

void Machine::PrintStatsSummary() const {
  const double mips = (wall_seconds_ > 0.0)
                          ? (static_cast<double>(stats_.guest_insns) / (wall_seconds_ * 1.0e6))
                          : 0.0;
  fmt::print(stderr,
             "\n--- prism-rv stats ---\n"
             "guest_insns={}\n"
             "wall_sec={:.6f}\n"
             "mips={:.2f}\n"
             "tbs_compiled={}\n"
             "tlb_hits={}\n"
             "tlb_misses={}\n"
             "direct_chain_hits={}\n"
             "indirect_cache_hits={}\n"
             "code_cache_flushes={}\n"
             "page_invalidations={}\n",
             stats_.guest_insns, wall_seconds_, mips, stats_.tbs_compiled, stats_.tlb_hits,
             stats_.tlb_misses, stats_.direct_chain_hits, stats_.indirect_cache_hits,
             stats_.code_cache_flushes, stats_.page_invalidations);
}

Result<int> Machine::Run() {
  g_sigint_received = 0;
  RawTerminalGuard tty_guard(cfg_.enable_stdin);
  const auto t_start = std::chrono::steady_clock::now();

  int exit_code = 0;
  const uint64_t base_slice_budget =
      (cfg_.enable_htif && tohost_addr_.has_value()) ? kHtifSliceBudget : kDefaultSliceBudget;

  bool gdb_stopped = (gdb_stub_ != nullptr && cfg_.gdb_wait);
  GdbStopReason gdb_stop_reason = GdbStopReason::TRAP;
  next_gdb_poll_insns_ = stats_.guest_insns + kGdbPollInsnInterval;

  for (;;) {
    if (g_sigint_received != 0) {
      break;
    }

    if (gdb_stub_ != nullptr) {
      if (gdb_wfi_interrupted_) {
        gdb_wfi_interrupted_ = false;
        gdb_stopped = true;
        gdb_stop_reason = GdbStopReason::INTERRUPT;
      } else if (!gdb_stopped && stats_.guest_insns >= next_gdb_poll_insns_) {
        next_gdb_poll_insns_ = stats_.guest_insns + kGdbPollInsnInterval;
        if (gdb_stub_->PollRunning()) {
          gdb_stopped = true;
          gdb_stop_reason = GdbStopReason::INTERRUPT;
          env_.wfi_requested = false;
        }
      }

      if (gdb_stopped) {
        const GdbAction action = gdb_stub_->ServeUntilResume(
            gdb_stop_reason, exit_code, []() { return g_sigint_received != 0; });
        if (action == GdbAction::KILL) {
          exit_code = 0;
          break;
        }
        if (action == GdbAction::DETACH) {
          gdb_stopped = false;
          next_gdb_poll_insns_ = stats_.guest_insns + kGdbPollInsnInterval;
          continue;
        }
        if (action == GdbAction::STEP) {
          SyncIrqLines();
          if (DeliverPendingIrq()) {
            gdb_stop_reason = GdbStopReason::TRAP;
            continue;
          }
          env_.wfi_requested = false;
          if (StepOneInstruction(exit_code)) {
            gdb_stub_->NotifyExit(exit_code);
            break;
          }
          gdb_stop_reason = GdbStopReason::TRAP;
          continue;
        }
        if (action == GdbAction::CONTINUE) {
          // When resuming directly on an active breakpoint without prior removal,
          // step over instruction #0 once before re-entering full-speed execution.
          if (!all_breakpoints_.empty() && all_breakpoints_.contains(cpu_.pc)) {
            env_.wfi_requested = false;
            if (StepOneInstruction(exit_code)) {
              gdb_stub_->NotifyExit(exit_code);
              break;
            }
          }
          gdb_stopped = false;
          next_gdb_poll_insns_ = stats_.guest_insns + kGdbPollInsnInterval;
        }
      }
    }

    if (cfg_.enable_stdin && !stdin_eof_ && stats_.guest_insns >= next_stdin_poll_insns_) {
      next_stdin_poll_insns_ = stats_.guest_insns + kStdinPollInsnInterval;
      if (PollStdin(/*timeout_ms=*/0, tty_guard.Active())) {
        break;
      }
    }

    SyncIrqLines();
    (void)DeliverPendingIrq();

    if (gdb_stub_ != nullptr && !all_breakpoints_.empty() && all_breakpoints_.contains(cpu_.pc)) {
      gdb_stopped = true;
      gdb_stop_reason = BreakpointStopReason(cpu_.pc);
      continue;
    }

    if (env_.wfi_requested) {
      if (!HandleWfiIdle(tty_guard.Active())) {
        break;
      }
      continue;
    }

    uint64_t slice_budget = base_slice_budget;
    if (cfg_.max_insns > 0ULL) {
      if (stats_.guest_insns >= cfg_.max_insns) {
        break;
      }
      slice_budget = std::min(slice_budget, cfg_.max_insns - stats_.guest_insns);
    }

    if (cfg_.exec_mode == MachineConfig::ExecMode::JIT) {
      gdb_hit_bp_ = false;
      const Status slice_st = RunJitSlice(slice_budget);
      if (!slice_st.IsOk()) {
        return slice_st;
      }
      // One JIT slice may execute up to `slice_budget + max_tb_insns` instructions
      // before the target TB's entry `cmp x20, #0; b.le` check fires.
      if (SyncAfterSlice(slice_budget + translator_.MaxTbInsns(), exit_code)) {
        if (gdb_stub_ != nullptr) {
          gdb_stub_->NotifyExit(exit_code);
        }
        break;
      }
      if (gdb_hit_bp_) {
        gdb_hit_bp_ = false;
        gdb_stopped = true;
        gdb_stop_reason = BreakpointStopReason(cpu_.pc);
      }
    } else {
      RunIrInterpStep();
      if (SyncAfterSlice(translator_.MaxTbInsns(), exit_code)) {
        if (gdb_stub_ != nullptr) {
          gdb_stub_->NotifyExit(exit_code);
        }
        break;
      }
    }
  }

  const auto t_end = std::chrono::steady_clock::now();
  wall_seconds_ = std::chrono::duration<double>(t_end - t_start).count();

  if (cfg_.print_stats) {
    PrintStatsSummary();
  }

  return exit_code;
}

}  // namespace prism
